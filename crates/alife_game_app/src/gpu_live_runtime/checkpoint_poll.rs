//! Exact-population checkpoint transaction polling and terminal admission.

use super::*;

impl GpuManualCheckpointStatus {
    pub(crate) fn disk_full_message(source: &std::io::Error) -> String {
        format!("Disk full. The previous save is unchanged. Free space and retry saving. ({source})")
    }
}

fn capture_failure_error(f: alife_gpu_backend::GpuExactPopulationCaptureFailureV1) -> GameAppShellError {
    GameAppShellError::NeuralBackendUnavailable {
        message: format!(
            "exact population capture generation {} failed during {:?}",
            f.capture_transaction_generation, f.stage
        ),
    }
}

impl GpuLiveBrainRuntime {
    #[cfg(feature = "gpu-tests")]
    pub fn force_pending_capture_decode_failure_for_test(&mut self) {
        let ExactPopulationCheckpointRuntimeWorkV1::Capture { ticket, .. } = &mut self.exact_checkpoint_work else {
            panic!("the test requires a submitted capture");
        };
        ticket.force_decode_identity_failure_for_test();
    }

    pub(super) fn fail_queued_manual_checkpoint(&mut self, error: &GameAppShellError) {
        if let GpuManualCheckpointStatus::Queued { destination, .. } = &self.manual_checkpoint_status {
            self.manual_checkpoint_status =
                GpuManualCheckpointStatus::Failed { destination: destination.clone(), message: error.to_string() };
        }
    }

    fn admit_manual_completion(&mut self, manual: ManualCheckpointCompletionV1) {
        let GpuManualCheckpointStatus::Queued { destination, checkpoint_tick } = &self.manual_checkpoint_status else {
            return;
        };
        // Even a matching destination and tick can refer to a newer request.
        if self.exact_checkpoint_coordinator.manual_pending()
            || self.manual_checkpoint_waiting_for_sleep_journal.is_some()
            || *destination != manual.destination
            || *checkpoint_tick > manual.checkpoint_tick
        {
            return;
        }
        self.manual_checkpoint_status = match manual.copy_error {
            Some(message) => GpuManualCheckpointStatus::Failed { destination: manual.destination, message },
            None => GpuManualCheckpointStatus::Complete {
                destination: manual.destination,
                checkpoint_tick: manual.checkpoint_tick,
            },
        };
    }

    /// A terminal write also strands any manual request queued behind it.
    /// Keep outstanding worker and capture owners until their normal cleanup.
    pub(super) fn fail_checkpoint_publication(&mut self, error: &GameAppShellError) {
        self.fail_queued_manual_checkpoint(error);
        self.manual_checkpoint_precommit = None;
        self.exact_checkpoint_coordinator.fail_stop();
        if matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Idle) {
            self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::Failed;
        }
        self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
    }

    pub(super) fn poll_exact_population_checkpoint(&mut self) -> Result<(), GameAppShellError> {
        self.poll_exact_population_checkpoint_inner().inspect_err(|error| self.fail_checkpoint_publication(error))
    }

    fn retain_checkpoint_report(
        &mut self,
        transaction_id: u64,
        worker: ExactPopulationCheckpointWorkerOwnerV1,
        report: ExactPopulationCheckpointWorkerFinalV1,
        journal_commit: Option<ExactPopulationCheckpointJournalCommitV1>,
    ) {
        if let Err(error) = &report.result {
            // The failure is known even if joining will take another poll.
            self.fail_checkpoint_publication(error);
        }
        self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::Finalizing {
            transaction_id,
            report: ExactCheckpointJoinReport::Finished(report),
            join_handle: worker.into_join_handle(),
            journal_commit,
        };
    }

    fn can_recover_unpublished_manual(&self, transaction_id: u64) -> bool {
        self.exact_checkpoint_coordinator.manual_publication_only() && self.owns_unpublished_manual(transaction_id)
    }

    fn owns_unpublished_manual(&self, transaction_id: u64) -> bool {
        self.manual_checkpoint_precommit.as_ref().is_some_and(|saved| saved.transaction_id == transaction_id)
            && self.checkpoint_durability.is_none()
            && self.pending_exact_sleep_journal_entries.is_empty()
            && self.pending_sleep_journal_entries.is_empty()
            && self.sleep_journal_publication_worker.is_none()
            && !self.checkpoint_waits_for_journal()
            && self.paused_completed_sleep_permit.is_none()
            && self.sleep_journal_neural_authorities.is_empty()
            && self.backend.ensure_neural_actions_available().is_ok()
    }

    fn owns_failed_encoding(&self, failure: &ManualAssetStageFailure) -> bool {
        let Some(saved) = &self.manual_checkpoint_precommit else { return false };
        let Some(owner) = &saved.encoding else { return false };
        let Some(request) = self.exact_checkpoint_coordinator.encoding_request() else { return false };
        let d = &failure.durability;
        let id = &failure.identity;
        self.owns_unpublished_manual(id.transaction_id)
            && self.exact_checkpoint_coordinator.active_identity() == Some(id)
            && owner.identity == *id
            && failure.capture_generation == id.transaction_id
            && failure.population_set_digest == owner.population_set_digest
            && failure.source.kind() == std::io::ErrorKind::StorageFull
            && failure.source.raw_os_error().is_some()
            && owner.destination == request.destination
            && matches!(&self.manual_checkpoint_status, GpuManualCheckpointStatus::Queued { destination, checkpoint_tick }
                if *destination == request.destination && *checkpoint_tick == request.checkpoint_tick)
            && owner.manifest == d.durable_manifest
            && d.store.root() == d.durable_manifest.asset_root()
            && owner.journal_count == d.sleep_journal_entry_count
            && owner.restored_journal == d.pending_restore.rolled_back_journal
            && !d.pending_restore.requires_exact_checkpoint
            && d.legacy_journal_source.is_none()
            && id.expected_base_digest == saved.base.digest.as_str()
            && saved.base.digest == d.published.digest
            && d.published.same_exact_save(&saved.base)
            && d.durable_reference().is_ok_and(|base| {
                base.checkpoint_tick <= id.checkpoint_tick
                    && self.backend.authority().latest_durable_checkpoint() == Some(&base)
            })
            && self.handles.values().copied().eq(saved.handles.iter().copied())
            && self.residents.keys().eq(self.handles.keys())
            && self.world.organism_registry().iter().count() == saved.handles.len()
            && saved.handles.iter().all(|handle| {
                let oid = handle.organism_id();
                self.handles.get(&oid.raw()) == Some(handle)
                    && self.world.organism_registry().get(oid).is_some_and(|r| r.lifecycle().is_alive())
                    && !self.archive_retirement_receipts.contains_key(&oid.raw())
            })
    }

    fn recover_unpublished_manual(
        &mut self,
        transaction_id: u64,
        durability: GpuLiveCheckpointDurability,
        stage_failure: Option<(ExactPopulationCheckpointIdentityV1, std::io::Error)>,
    ) -> Result<(), GameAppShellError> {
        // Recheck after joining. A tick can add an automatic obligation between
        // receiving the report and the worker actually exiting.
        if stage_failure.is_none() && !self.can_recover_unpublished_manual(transaction_id) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let saved = self.manual_checkpoint_precommit.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let GpuManualCheckpointStatus::Queued { destination, checkpoint_tick } = &self.manual_checkpoint_status else {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        };
        if durability.published.digest != saved.base.digest
            || !durability.published.same_exact_save(&saved.base)
            || saved.authorities.keys().any(|id| !self.handles.contains_key(id))
            || saved.captured_edges.iter().any(|(id, edge)| {
                self.pending_recovery_sleep_edges.contains_key(id)
                    || !self.residents.get(id).is_some_and(|r| r.sleep_scheduler.state() == edge.target)
            })
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        if let Some(permit) = &saved.paused_permit {
            permit.validate_restored_provenance()?;
            if permit.published().digest != saved.base.digest
                || !permit.published().same_exact_save(&saved.base)
                || !self.completed_sleep_needs_tick(permit)?
            {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
        }
        // Check current ownership after join and any disk pin. A lock refusal
        // can follow a legitimate retirement since the capture.
        self.backend.validate_exact_population_residents(self.handles.values().copied())?;
        self.backend.ensure_live_device_ready()?;
        let (newer, message) = if let Some((identity, source)) = stage_failure {
            let newer =
                self.exact_checkpoint_coordinator.refuse_manual_encoding(&identity, destination, *checkpoint_tick)?;
            (newer, GpuManualCheckpointStatus::disk_full_message(&source))
        } else {
            self.exact_checkpoint_coordinator.cancel_unpublished_manual(
                transaction_id,
                saved.base.digest.as_str(),
                destination,
                *checkpoint_tick,
            )?;
            (false, "The save lock is busy. The previous save is unchanged. Retry when the lock is released.".into())
        };
        if !newer {
            self.manual_checkpoint_status =
                GpuManualCheckpointStatus::Failed { destination: destination.clone(), message };
        }
        self.sleep_journal_neural_authorities = saved.authorities;
        self.pending_recovery_sleep_edges.extend(saved.captured_edges);
        self.paused_completed_sleep_permit = saved.paused_permit;
        self.exact_checkpoint_transaction_started_at = None;
        self.checkpoint_durability = Some(durability);
        self.activate_owned_checkpoint_reclamation();
        if newer {
            // This is a separate, already queued player request. Capture
            // the current world afresh, never resubmit the rejected bytes.
            self.start_population_checkpoint(ExactCheckpointOrigin::Manual)?;
        }
        Ok(())
    }

    fn poll_exact_population_checkpoint_inner(&mut self) -> Result<(), GameAppShellError> {
        use ExactPopulationCheckpointRuntimeWorkV1 as W;
        use ExactPopulationCheckpointStageV1 as Stage;
        use ExactPopulationCheckpointWorkerEventV1 as Ev;
        let work = std::mem::take(&mut self.exact_checkpoint_work);
        match work {
            W::Idle => Ok(()),
            W::Failed => {
                self.exact_checkpoint_work = W::Failed;
                Err(ScaffoldContractError::NeuralBackendUnavailable.into())
            }
            W::Capture { transaction_id, expected_base_digest, host, context, mut ticket } => {
                if self.exact_checkpoint_coordinator.stage() == Stage::CaptureSubmitted {
                    if let Err(e) = self.exact_checkpoint_coordinator.transition(Stage::MappingPending) {
                        self.retain_failed_exact_checkpoint_capture(transaction_id, ticket, e.into());
                        return Ok(());
                    }
                }
                let poll = match self.backend.poll_exact_population_capture(&mut ticket) {
                    Ok(p) => p,
                    Err(e) => {
                        self.retain_failed_exact_checkpoint_capture(transaction_id, ticket, e.into());
                        return Ok(());
                    }
                };
                match poll {
                    GpuExactPopulationCapturePollV1::Pending => {
                        self.exact_checkpoint_work =
                            W::Capture { transaction_id, expected_base_digest, host, context, ticket };
                        Ok(())
                    }
                    GpuExactPopulationCapturePollV1::Failed(f) => Err(capture_failure_error(f)),
                    GpuExactPopulationCapturePollV1::Ready(capture) => {
                        let ready = (|| -> Result<_, GameAppShellError> {
                            self.exact_checkpoint_coordinator.transition(Stage::CpuBytesReady)?;
                            let active = self
                                .exact_checkpoint_coordinator
                                .active_identity()
                                .cloned()
                                .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
                            if active.transaction_id != transaction_id
                                || active.checkpoint_tick != host.checkpoint_tick
                                || active.expected_base_digest != expected_base_digest
                                || capture.capture_transaction_generation() != transaction_id
                            {
                                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                            }
                            let durability =
                                self.checkpoint_durability.take().ok_or(ScaffoldContractError::MissingPhaseData)?;
                            if let Err(e) = self.exact_checkpoint_coordinator.transition(Stage::Encoding) {
                                self.checkpoint_durability = Some(durability);
                                return Err(e.into());
                            }
                            let cap_gen = capture.capture_transaction_generation();
                            let pop_digest = capture.population_set_digest();
                            let manual = self.manual_checkpoint_precommit.is_some();
                            if let (Some(saved), Some(request)) = (
                                &mut self.manual_checkpoint_precommit,
                                self.exact_checkpoint_coordinator.encoding_request(),
                            ) {
                                if !host.brains.iter().map(|b| b.handle).eq(saved.handles.iter().copied()) {
                                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                                }
                                saved.encoding = Some(ManualEncodingOwner {
                                    identity: active.clone(),
                                    destination: request.destination.clone(),
                                    population_set_digest: pop_digest,
                                    manifest: durability.durable_manifest.clone(),
                                    journal_count: durability.sleep_journal_entry_count,
                                    restored_journal: durability.pending_restore.rolled_back_journal,
                                });
                            }
                            let worker = spawn_exact_population_checkpoint_worker(
                                active.clone(),
                                manual,
                                *host,
                                capture,
                                context,
                                durability,
                                #[cfg(all(test, feature = "gpu-tests"))]
                                self.next_checkpoint_worker_start_gate.take(),
                            );
                            Ok(W::Worker {
                                transaction_id,
                                checkpoint_tick: active.checkpoint_tick,
                                expected_base_digest,
                                capture_transaction_generation: cap_gen,
                                population_set_digest: pop_digest,
                                worker,
                            })
                        })();
                        self.exact_checkpoint_work = ready?;
                        Ok(())
                    }
                }
            }
            W::CaptureFailed { transaction_id, mut ticket, mut error } => {
                match self.backend.poll_exact_population_capture(&mut ticket) {
                    Ok(GpuExactPopulationCapturePollV1::Pending) => {
                        self.exact_checkpoint_work = W::CaptureFailed { transaction_id, ticket, error };
                        Ok(())
                    }
                    Ok(GpuExactPopulationCapturePollV1::Ready(_) | GpuExactPopulationCapturePollV1::Failed(_)) => {
                        self.exact_checkpoint_work = W::Failed;
                        Err(error.take().unwrap_or_else(|| ScaffoldContractError::NeuralBackendUnavailable.into()))
                    }
                    Err(pe) => {
                        self.exact_checkpoint_work = W::Failed;
                        Err(error.take().unwrap_or_else(|| pe.into()))
                    }
                }
            }
            W::Worker {
                transaction_id,
                checkpoint_tick,
                expected_base_digest,
                capture_transaction_generation,
                population_set_digest,
                worker,
            } => match worker.try_recv_event() {
                Ok(None) => {
                    self.exact_checkpoint_work = W::Worker {
                        transaction_id,
                        checkpoint_tick,
                        expected_base_digest,
                        capture_transaction_generation,
                        population_set_digest,
                        worker,
                    };
                    Ok(())
                }
                Err(_) => {
                    self.retain_failed_exact_checkpoint_worker(
                        transaction_id,
                        worker,
                        ScaffoldContractError::NeuralBackendUnavailable.into(),
                    );
                    Ok(())
                }
                Ok(Some(Ev::Final(report))) => {
                    self.retain_checkpoint_report(transaction_id, worker, report, None);
                    Ok(())
                }
                Ok(Some(Ev::AssetStageFull(failure))) => {
                    if failure.identity.transaction_id != transaction_id
                        || failure.identity.checkpoint_tick != checkpoint_tick
                        || failure.identity.expected_base_digest != expected_base_digest
                        || failure.capture_generation != capture_transaction_generation
                        || failure.population_set_digest != population_set_digest
                        || !self.owns_failed_encoding(&failure)
                    {
                        self.retain_failed_exact_checkpoint_worker(
                            transaction_id,
                            worker,
                            ScaffoldContractError::ConsolidationGenerationMismatch.into(),
                        );
                    } else {
                        self.exact_checkpoint_work = W::Finalizing {
                            transaction_id,
                            report: ExactCheckpointJoinReport::AssetStageFull(failure),
                            join_handle: worker.into_join_handle(),
                            journal_commit: None,
                        };
                    }
                    Ok(())
                }
                Ok(Some(Ev::ExactPublished(_) | Ev::LockBlockedBeforeCommit { .. })) => {
                    self.retain_failed_exact_checkpoint_worker(
                        transaction_id,
                        worker,
                        ScaffoldContractError::ConsolidationGenerationMismatch.into(),
                    );
                    Ok(())
                }
                Ok(Some(Ev::ManifestPrepared(prepared))) => {
                    let mismatch = prepared.transaction_id != transaction_id
                        || prepared.checkpoint_tick != checkpoint_tick
                        || prepared.expected_base_digest != expected_base_digest
                        || prepared.capture_transaction_generation != capture_transaction_generation
                        || prepared.population_set_digest != population_set_digest
                        || prepared.prospective_durable_reference.checkpoint_tick != checkpoint_tick;
                    if mismatch {
                        self.retain_failed_exact_checkpoint_worker(
                            transaction_id,
                            worker,
                            ScaffoldContractError::ConsolidationGenerationMismatch.into(),
                        );
                        return Ok(());
                    }
                    if let Err(e) = self.exact_checkpoint_coordinator.transition(Stage::ManifestPrepared) {
                        self.retain_failed_exact_checkpoint_worker(transaction_id, worker, e.into());
                        return Ok(());
                    }
                    let permit = match self
                        .backend
                        .prevalidate_durable_checkpoint(prepared.prospective_durable_reference.clone())
                        .and_then(|permit| {
                            // The snapshot is sealed. Live residents may have changed
                            // during encoding, but device loss must block CommitExact.
                            self.backend.ensure_neural_actions_available()?;
                            self.backend.ensure_live_device_ready()?;
                            Ok(permit)
                        }) {
                        Ok(p) => p,
                        Err(e) => {
                            let surfaced = GameAppShellError::from(e);
                            self.fail_queued_manual_checkpoint(&surfaced);
                            self.retain_failed_exact_checkpoint_worker(
                                transaction_id,
                                worker,
                                ScaffoldContractError::NeuralBackendUnavailable.into(),
                            );
                            return Err(surfaced);
                        }
                    };
                    if worker.try_send_command(ExactPopulationCheckpointWorkerCommandV1::CommitExact).is_err() {
                        self.retain_failed_exact_checkpoint_worker(
                            transaction_id,
                            worker,
                            ScaffoldContractError::NeuralBackendUnavailable.into(),
                        );
                        return Ok(());
                    }
                    self.exact_checkpoint_work = W::CommitWorker { prepared, permit, worker };
                    Ok(())
                }
            },
            W::CommitWorker { prepared, permit, worker } => match worker.try_recv_event() {
                Ok(None) => {
                    self.exact_checkpoint_work = W::CommitWorker { prepared, permit, worker };
                    Ok(())
                }
                Err(_) => {
                    self.retain_failed_exact_checkpoint_worker(
                        prepared.transaction_id,
                        worker,
                        ScaffoldContractError::NeuralBackendUnavailable.into(),
                    );
                    Ok(())
                }
                Ok(Some(Ev::ManifestPrepared(_) | Ev::AssetStageFull(_))) => {
                    self.retain_failed_exact_checkpoint_worker(
                        prepared.transaction_id,
                        worker,
                        ScaffoldContractError::ConsolidationGenerationMismatch.into(),
                    );
                    Ok(())
                }
                Ok(Some(Ev::Final(report))) => {
                    self.retain_checkpoint_report(prepared.transaction_id, worker, report, None);
                    Ok(())
                }
                Ok(Some(Ev::LockBlockedBeforeCommit { transaction_id, durability })) => {
                    if prepared.transaction_id != transaction_id || !self.can_recover_unpublished_manual(transaction_id)
                    {
                        self.retain_checkpoint_report(
                            prepared.transaction_id,
                            worker,
                            ExactPopulationCheckpointWorkerFinalV1 {
                                durability,
                                result: Err(GameAppShellError::InvalidProductionFrontend {
                                    message: "Required checkpoint publication lock unavailable".into(),
                                }),
                                manual_completion: None,
                            },
                            None,
                        );
                    } else {
                        self.exact_checkpoint_work = W::Finalizing {
                            transaction_id,
                            report: ExactCheckpointJoinReport::LockBlockedBeforeCommit(durability),
                            join_handle: worker.into_join_handle(),
                            journal_commit: None,
                        };
                    }
                    Ok(())
                }
                Ok(Some(Ev::ExactPublished(success))) => {
                    self.manual_checkpoint_precommit = None;
                    let tx = prepared.transaction_id;
                    let valid = success.transaction_id == tx
                        && success.checkpoint_tick == prepared.checkpoint_tick
                        && success.expected_base_digest == prepared.expected_base_digest
                        && success.capture_transaction_generation == prepared.capture_transaction_generation
                        && success.population_set_digest == prepared.population_set_digest
                        && success.durable_reference == prepared.prospective_durable_reference
                        && success.exact_neural_captures == prepared.exact_neural_captures
                        && success.captured_journal_authorities == prepared.captured_journal_authorities;
                    if !valid {
                        self.retain_failed_exact_checkpoint_worker(
                            tx,
                            worker,
                            ScaffoldContractError::ConsolidationGenerationMismatch.into(),
                        );
                        return Ok(());
                    }
                    for stage in [Stage::CasCommitted, Stage::ReloadValidated] {
                        if let Err(e) = self.exact_checkpoint_coordinator.transition(stage) {
                            self.retain_failed_exact_checkpoint_worker(tx, worker, e.into());
                            return Ok(());
                        }
                    }
                    self.backend.install_prevalidated_durable_checkpoint(permit);
                    self.performance_metrics.sleep_exact_neural_capture_organisms = self
                        .performance_metrics
                        .sleep_exact_neural_capture_organisms
                        .saturating_add(success.exact_neural_captures);
                    if let Err(e) = self.exact_checkpoint_coordinator.transition(Stage::DurablePermitInstalled) {
                        self.retain_failed_exact_checkpoint_worker(tx, worker, e.into());
                        return Ok(());
                    }
                    let permit = DurableCompletedCheckpointPermitV1::Captured(success);
                    let has_completed = permit.published().save.creatures.iter().any(|c| {
                        c.gpu_brain
                            .as_ref()
                            .is_some_and(|b| matches!(b.sleep.consolidation, ConsolidationState::Completed { .. }))
                    });
                    if has_completed {
                        self.exact_checkpoint_work = W::AwaitingJournal { permit, worker };
                        self.promote_durable_completed_sleep_batch(&[])?;
                    } else {
                        let (writes, auths) = match self.take_exact_checkpoint_journal_writes(&permit) {
                            Ok(w) => w,
                            Err(e) => {
                                self.retain_failed_exact_checkpoint_worker(tx, worker, e);
                                return Ok(());
                            }
                        };
                        let _ = self.dispatch_finalize_exact_worker(tx, worker, writes, auths, false);
                    }
                    Ok(())
                }
            },
            W::AwaitingJournal { permit, worker } => {
                self.exact_checkpoint_work = W::AwaitingJournal { permit, worker };
                self.promote_durable_completed_sleep_batch(&[])
            }
            W::JournalWorker { transaction_id, worker, journal_commit } => match worker.try_recv_event() {
                Ok(None) => {
                    self.exact_checkpoint_work = W::JournalWorker { transaction_id, worker, journal_commit };
                    Ok(())
                }
                Err(_) => {
                    self.retain_failed_exact_checkpoint_worker(
                        transaction_id,
                        worker,
                        ScaffoldContractError::NeuralBackendUnavailable.into(),
                    );
                    Ok(())
                }
                Ok(Some(
                    Ev::ManifestPrepared(_)
                    | Ev::ExactPublished(_)
                    | Ev::LockBlockedBeforeCommit { .. }
                    | Ev::AssetStageFull(_),
                )) => {
                    self.retain_failed_exact_checkpoint_worker(
                        transaction_id,
                        worker,
                        ScaffoldContractError::ConsolidationGenerationMismatch.into(),
                    );
                    Ok(())
                }
                Ok(Some(Ev::Final(report))) => {
                    self.retain_checkpoint_report(transaction_id, worker, report, journal_commit);
                    Ok(())
                }
            },
            W::FailedJoining { transaction_id, mut failed } => match failed.poll() {
                FailedExactPopulationCheckpointWorkerJoinPollV1::Pending => {
                    self.exact_checkpoint_work = W::FailedJoining { transaction_id, failed };
                    Ok(())
                }
                FailedExactPopulationCheckpointWorkerJoinPollV1::Ready { error, worker_panicked } => {
                    self.exact_checkpoint_work = W::Failed;
                    Err(if worker_panicked { ScaffoldContractError::NeuralBackendUnavailable.into() } else { error })
                }
            },
            W::Finalizing { transaction_id, report, join_handle, journal_commit } => {
                if !join_handle.is_finished() {
                    self.exact_checkpoint_work = W::Finalizing { transaction_id, report, join_handle, journal_commit };
                    return Ok(());
                }
                if join_handle.join().is_err() {
                    return Err(ScaffoldContractError::NeuralBackendUnavailable.into());
                }
                let report = match report {
                    ExactCheckpointJoinReport::Finished(report) => report,
                    ExactCheckpointJoinReport::LockBlockedBeforeCommit(durability) => {
                        return self.recover_unpublished_manual(transaction_id, durability, None);
                    }
                    ExactCheckpointJoinReport::AssetStageFull(failure) => {
                        if transaction_id != failure.identity.transaction_id
                            || journal_commit.is_some()
                            || !self.owns_failed_encoding(&failure)
                        {
                            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                        }
                        let ManualAssetStageFailure { identity, source, durability, .. } = *failure;
                        let _pin = durability.durable_manifest.pin_unpublished_manual_base(
                            &durability.published,
                            durability.sleep_journal_entry_count,
                            durability.pending_restore.rolled_back_journal,
                        )?;
                        return self.recover_unpublished_manual(transaction_id, durability, Some((identity, source)));
                    }
                };
                self.checkpoint_durability = Some(report.durability);
                report.result?;
                self.activate_owned_checkpoint_reclamation();
                self.admit_legacy_journal_promotion()?;
                if let Some(jc) = journal_commit {
                    if jc.contains_completed_promotion {
                        self.performance_metrics.sleep_promotion_publish_calls =
                            self.performance_metrics.sleep_promotion_publish_calls.saturating_add(1);
                    }
                    let mut refreshed = Vec::with_capacity(jc.authorities.len());
                    for (raw, _) in &jc.authorities {
                        let Some(handle) = self.handles.get(raw).copied() else {
                            let active = self
                                .exact_checkpoint_coordinator
                                .active_identity()
                                .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
                            self.validate_checkpoint_retirement(OrganismId(*raw), active.checkpoint_tick)?;
                            continue;
                        };
                        let auth = capture_sleep_journal_neural_authority(&mut self.backend, handle)?;
                        refreshed.push((*raw, auth));
                    }
                    self.sleep_journal_neural_authorities.extend(refreshed);
                    self.performance_metrics.sleep_compact_journal_organisms =
                        self.performance_metrics.sleep_compact_journal_organisms.saturating_add(jc.entry_count);
                }
                if !self.pending_exact_sleep_journal_entries.is_empty() {
                    let d = self.checkpoint_durability.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
                    let _ = self
                        .exact_checkpoint_coordinator
                        .request_exact(self.world.tick(), d.published.digest.as_str().to_string())?;
                }
                self.exact_checkpoint_coordinator.transition(Stage::Complete)?;
                let follow_up = self.exact_checkpoint_coordinator.finish()?;
                self.performance_metrics.exact_checkpoint_transactions_completed =
                    self.performance_metrics.exact_checkpoint_transactions_completed.saturating_add(1);
                self.performance_metrics.exact_checkpoint_transaction_wall_ns = self
                    .performance_metrics
                    .exact_checkpoint_transaction_wall_ns
                    .saturating_add(self.exact_checkpoint_transaction_started_at.take().map_or(0, elapsed_ns));
                self.exact_checkpoint_work = W::Idle;
                if !self.pending_sleep_journal_entries.is_empty() {
                    let pending = std::mem::take(&mut self.pending_sleep_journal_entries);
                    self.start_sleep_journal_publication(pending)?;
                }
                if let Some(origin) = follow_up {
                    self.start_population_checkpoint(origin)?;
                }
                if let Some(manual) = report.manual_completion {
                    self.admit_manual_completion(manual);
                }
                Ok(())
            }
        }
    }
}
