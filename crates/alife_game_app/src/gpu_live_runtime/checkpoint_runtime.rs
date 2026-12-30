//! Durable checkpoint attachment, capture, journal publication, and shutdown coordination.

use super::*;

pub(super) type ExactCheckpointJournalWritesV1 =
    (Vec<ExactPopulationCheckpointJournalPromotionV1>, Vec<(u64, SleepJournalNeuralAuthority)>);

enum CompletedSleepAction<'a> {
    Drain,
    Promote(&'a [(OrganismId, SleepState)]),
}

fn durable_world_snapshots_match(
    mut base: alife_world::persistence::WorldSaveState,
    normalized: &alife_world::persistence::WorldSaveState,
) -> bool {
    if base.organism_records.is_some()
        && base.external_actor_ids.is_none()
        && normalized.external_actor_ids.as_ref().is_some_and(Vec::is_empty)
    {
        // Only normalize the retired input. Publish the actual live projection.
        base.external_actor_ids = Some(Vec::new());
    }
    *normalized == base
}

fn invalid_frontend(msg: &str) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.to_string() }
}

fn open_durability(save_path: &Path, asset_root: &Path) -> Result<GpuLiveCheckpointDurability, GameAppShellError> {
    let (mut durable_manifest, published) = GpuDurableSaveManifest::open_loaded(save_path, asset_root)?;
    let _ = durable_manifest.try_claim_owned_reclamation();
    let store = GpuCheckpointAssetStore::new(durable_manifest.asset_root().to_path_buf())?;
    let sleep_journal_entry_count = durable_manifest.published_journal_len(&published)?;
    Ok(GpuLiveCheckpointDurability {
        store,
        durable_manifest,
        published,
        sleep_journal_entry_count,
        pending_restore: Default::default(),
        legacy_journal_source: None,
    })
}

impl GpuLiveCheckpointDurability {
    // After publication only an independent copy may fail without stopping the live writer.
    // Reopen the exact generation and journal on the worker before allowing
    // another request. A conflict or an uncertain commit is always terminal.
    pub(super) fn manual_copy_failure_is_recoverable(
        &self,
        destination: &Path,
        error: &alife_runtime::GpuRuntimeError,
    ) -> bool {
        use alife_runtime::GpuRuntimeError;
        let live = self.durable_manifest.save_path();
        if matches!(
            error,
            GpuRuntimeError::GpuCheckpointManifestConflict { .. }
                | GpuRuntimeError::GpuCheckpointAuthorityPostCommitValidation { rollback_verified: false, .. }
        ) || destination == live
            || std::fs::canonicalize(destination).is_ok_and(|path| path == live)
        {
            return false;
        }
        self.durable_manifest.load().is_ok_and(|current| {
            current.digest == self.published.digest
                && current.same_exact_save(&self.published)
                && self
                    .durable_manifest
                    .load_sleep_transaction_journal(&current)
                    .is_ok_and(|journal| journal.entries.len() == self.sleep_journal_entry_count)
        })
    }
}

impl GpuLiveBrainRuntime {
    /// Offline cohorts must not age while a completed sleep cycle waits on disk.
    /// The normal tick still owns the durable permit and commits the cycle.
    #[cfg(any(feature = "foundation-training", feature = "gpu-tests", feature = "world-epoch"))]
    pub fn survivor_tick_outcome(&mut self) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        self.survivor_device_tick(SleepProgress::Device)
    }

    /// Opt into voluntary entry for this offline tick, including the ordinary
    /// checkpoint hold when a completed cycle is waiting for publication.
    #[cfg(any(feature = "foundation-training", feature = "gpu-tests", feature = "world-epoch"))]
    pub fn survivor_tick_outcome_with_rest_onset_v1(&mut self) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        self.survivor_device_tick(SleepProgress::DeviceWithRestOnsetV1)
    }

    #[cfg(any(feature = "foundation-training", feature = "gpu-tests", feature = "world-epoch"))]
    fn survivor_device_tick(&mut self, progress: SleepProgress<'_>) -> Result<GpuLiveTickOutcome, GameAppShellError> {
        if self.residents.values().any(|resident| {
            matches!(resident.sleep_scheduler.state().consolidation, ConsolidationState::Completed { .. })
        }) {
            self.poll_sleep_journal_publication()?;
            self.poll_exact_population_checkpoint()?;
            if self.exact_checkpoint_coordinator.is_active()
                && !matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { .. })
            {
                return Ok(GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending));
            }
        }
        self.timed_device_tick(progress)
    }

    #[cfg(feature = "foundation-training")]
    pub fn foundation_training_capture_metrics(&self) -> alife_gpu_backend::GpuTrainingCaptureMetrics {
        self.backend.training_capture_metrics()
    }

    fn sleep_journal_pending_capacity(&self) -> Result<usize, ScaffoldContractError> {
        self.prospective_sleep_journal_capacity(self.handles.len())
    }

    fn prospective_sleep_journal_capacity(&self, population: usize) -> Result<usize, ScaffoldContractError> {
        let capacity = self.sleep_journal_capacity.prospective(population)?;
        #[cfg(all(test, feature = "gpu-tests"))]
        if let Some(ov) = self.sleep_journal_capacity_override {
            return Ok(ov);
        }
        Ok(capacity)
    }

    pub(super) fn prospective_live_organism_ids(&self) -> BTreeSet<u64> {
        self.world
            .organism_registry()
            .iter()
            .filter(|r| {
                r.lifecycle().is_alive()
                    && self
                        .world
                        .entity(r.world_entity_id())
                        .is_some_and(|obj| obj.organism_id == Some(r.organism_id()))
            })
            .map(|r| r.organism_id().raw())
            .collect()
    }

    /// A paused drain returns the durability lease even if no gameplay tick
    /// has consumed the Completed permit yet. Reopen its journal writer only
    /// for gameplay, retaining the original capture and rollback evidence.
    fn resume_paused_completed_sleep(
        &mut self,
        permit: DurableCompletedCheckpointPermitV1,
    ) -> Result<(), GameAppShellError> {
        permit.validate_restored_provenance()?;
        let durability = self.checkpoint_durability.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?;
        if durability.published.digest != permit.published().digest
            || !durability.published.same_exact_save(permit.published())
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        // Coalescing compares the original transaction's base. A capture
        // replaced that base, whereas a restored recommit started from it.
        let expected_base_digest = match &permit {
            DurableCompletedCheckpointPermitV1::Captured(success) => success.expected_base_digest.clone(),
            DurableCompletedCheckpointPermitV1::Restored(restored) => restored.published.digest.as_str().to_string(),
        };
        self.exact_checkpoint_coordinator.resume_completed_sleep_permit(
            permit.transaction_id(),
            permit.checkpoint_tick(),
            expected_base_digest,
        )?;
        self.exact_checkpoint_transaction_started_at = self.performance_measurement_enabled.then(Instant::now);
        self.performance_metrics.exact_checkpoint_transactions_started =
            self.performance_metrics.exact_checkpoint_transactions_started.saturating_add(1);
        let durability = self.checkpoint_durability.take().expect("validated durability lease");
        let worker = spawn_exact_population_checkpoint_recommit_worker(durability);
        self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, worker };
        Ok(())
    }

    pub(super) fn preflight_sleep_journal_tick(
        &mut self,
    ) -> Result<Option<GpuLiveNoProgressReason>, GameAppShellError> {
        if self.paused_completed_sleep_permit.is_some() && !self.persistence_idle_for_shutdown() {
            // Play can be pressed before the paused writer has returned its lease.
            return Ok(Some(GpuLiveNoProgressReason::CheckpointPublicationPending));
        }
        if let Some(permit) = self.paused_completed_sleep_permit.take() {
            if let Err(error) = self.resume_paused_completed_sleep(*permit) {
                self.fail_checkpoint_publication(&error);
                return Err(error);
            }
        }
        let pop = self.prospective_live_organism_ids().len();
        let reserve = validate_sleep_journal_population(pop, self.backend.runtime_profile().max_hot_brains)?;
        let cap = self.prospective_sleep_journal_capacity(pop)?;
        if self.exact_checkpoint_accepts_journal_entries() {
            let has_permit =
                matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { .. });
            return Ok((!exact_sleep_journal_tick_fits(
                self.pending_exact_sleep_journal_entries.len(),
                reserve,
                cap,
                has_permit,
            )?)
            .then_some(GpuLiveNoProgressReason::CheckpointPublicationPending));
        }
        if let Some(d) = &self.checkpoint_durability {
            let durable_cap = alife_runtime::GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES;
            #[cfg(all(test, feature = "gpu-tests"))]
            let durable_cap = self.sleep_journal_durable_capacity_override.unwrap_or(durable_cap);
            let in_flight = self.sleep_journal_publication_worker.as_ref().map_or(0, |w| w.incremental_entry_count);
            // The candidate has now been admitted and Play was requested.
            // Use the same exact capture and edge accounting as a rollover.
            // A manual save while paused may already have satisfied this.
            let rollover = ordinary_sleep_journal_requires_rollover(
                d.active_sleep_journal_entry_count(),
                in_flight,
                self.pending_sleep_journal_entries.len(),
                reserve,
                durable_cap,
            )?;
            if rollover || d.pending_restore.requires_exact_checkpoint {
                self.request_exact_population_checkpoint()?;
                return Ok(Some(GpuLiveNoProgressReason::CheckpointPublicationPending));
            }
        }
        let req = self
            .pending_sleep_journal_entries
            .len()
            .checked_add(reserve)
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
        if req > cap {
            if self.sleep_journal_publication_worker.is_none() {
                return Err(ScaffoldContractError::MissingPhaseData.into());
            }
            return Ok(Some(GpuLiveNoProgressReason::CheckpointPublicationPending));
        }
        Ok(None)
    }

    pub fn attach_durable_checkpoint_boundary(
        &mut self,
        save_path: impl AsRef<Path>,
        asset_root: impl AsRef<Path>,
        mut base: PortableSaveFile,
    ) -> Result<(), GameAppShellError> {
        if self.checkpoint_durability.is_some() {
            return Err(invalid_frontend("GPU runtime already has a durable save boundary"));
        }
        validate_replacement_policy(
            base.config.brain_policy.policy,
            base.deterministic_seed,
            base.config.brain_class,
            self.deterministic_seed,
            self.brain_class,
        )?;
        let base_world = base.restore_headless_world()?;
        if base.deterministic_seed != self.deterministic_seed
            || base.config.deterministic_seed != self.deterministic_seed
            || base_world.seed() != self.world.seed()
            || base_world.tick() != self.world.tick()
        {
            return Err(invalid_frontend(
                "durable checkpoint base seed or tick does not match the canonical live world",
            ));
        }
        let live_ids: BTreeSet<_> = self.handles.keys().copied().collect();
        let saved_ids: BTreeSet<_> = base.creatures.iter().map(|c| c.organism_id.raw()).collect();
        if saved_ids != live_ids || saved_ids.len() != base.creatures.len() {
            return Err(invalid_frontend("durable checkpoint base does not cover the live GPU residents"));
        }
        if base.creatures.iter().any(|c| c.brain_class != self.brain_class) {
            return Err(invalid_frontend("durable checkpoint base contains an incompatible brain class"));
        }
        // Compare the old snapshot with the exact validated projection we are about to publish.
        // On mismatch this local save is discarded before any writes or runtime changes.
        let previous = base.exchange_headless_world_snapshot(&self.world)?;
        if !durable_world_snapshots_match(previous, &base.world) {
            return Err(invalid_frontend("durable checkpoint base does not match the canonical live world"));
        }
        let mut appearances = CreatureAppearanceCache::default();
        appearances.seed_saved(&base.creatures)?;
        let store = GpuCheckpointAssetStore::new(std::fs::canonicalize(asset_root.as_ref())?)?;
        let (mut durable_manifest, published) =
            GpuDurableSaveManifest::publish_snapshot_loaded(save_path.as_ref(), asset_root.as_ref(), &base)?;
        let _ = durable_manifest.try_claim_owned_reclamation();
        let durability = GpuLiveCheckpointDurability {
            store,
            durable_manifest,
            published,
            sleep_journal_entry_count: 0,
            pending_restore: Default::default(),
            legacy_journal_source: None,
        };
        self.backend.note_durable_checkpoint(durability.durable_reference()?)?;
        self.appearances = appearances;
        self.canonical_save_id = Some(durability.published.save.save_id.clone());
        self.checkpoint_durability = Some(durability);
        Ok(())
    }

    pub fn capture_portable_checkpoint(&mut self) -> Result<PortableSaveFile, GameAppShellError> {
        self.backend.ensure_neural_actions_available()?;
        self.flush_sleep_journal_publication_blocking()?;
        let started = self.performance_measurement_enabled.then(Instant::now);
        let before = self.backend.mutable_slot_readback_metrics();
        let durability = self
            .checkpoint_durability
            .take()
            .ok_or_else(|| invalid_frontend("GPU runtime has no durable save boundary"))?;
        let base = durability.published.save.clone();
        let store = durability.store.clone();
        let result = self.capture_checkpointed_save(base, &store).map(|(save, _)| save);
        self.checkpoint_durability = Some(durability);
        let after = self.backend.mutable_slot_readback_metrics();
        let pm = &mut self.performance_metrics;
        pm.checkpoint_capture_calls = pm.checkpoint_capture_calls.saturating_add(1);
        record_optional_elapsed_ns(&mut pm.checkpoint_capture_wall_ns, started);
        pm.checkpoint_snapshot_calls =
            pm.checkpoint_snapshot_calls.saturating_add(after.calls.saturating_sub(before.calls));
        pm.checkpoint_snapshot_bytes =
            pm.checkpoint_snapshot_bytes.saturating_add(after.bytes.saturating_sub(before.bytes));
        if self.performance_measurement_enabled {
            pm.checkpoint_snapshot_poll_wait_ns = pm
                .checkpoint_snapshot_poll_wait_ns
                .saturating_add(after.poll_wait_ns.saturating_sub(before.poll_wait_ns));
            pm.checkpoint_snapshot_map_receive_wait_ns = pm
                .checkpoint_snapshot_map_receive_wait_ns
                .saturating_add(after.map_receive_wait_ns.saturating_sub(before.map_receive_wait_ns));
        }
        result
    }

    pub(crate) fn rebind_durable_checkpoint_boundary(
        &mut self,
        save_path: impl AsRef<Path>,
        asset_root: impl AsRef<Path>,
        expected: &PortableSaveFile,
    ) -> Result<(), GameAppShellError> {
        let candidate = open_durability(save_path.as_ref(), asset_root.as_ref())?;
        if candidate.published.save != *expected {
            return Err(invalid_frontend("rebound GPU checkpoint boundary differs from the exact save"));
        }
        self.backend.note_durable_checkpoint(candidate.durable_reference()?)?;
        self.canonical_save_id = Some(candidate.published.save.save_id.clone());
        if expected.world.tick == self.world.tick()
            && self.handles.iter().all(|(raw, h)| {
                expected
                    .creatures
                    .iter()
                    .find(|c| c.organism_id.raw() == *raw)
                    .and_then(|c| c.gpu_brain.as_ref())
                    .is_some_and(|b| b.phenotype_hash == h.phenotype_hash())
            })
        {
            self.live_policy_exact_base_required = false;
        }
        self.checkpoint_durability = Some(candidate);
        self.activate_owned_checkpoint_reclamation();
        Ok(())
    }

    // Merge the previous population with the ordered live handles once for both
    // direct and asynchronous captures. Reject unknown or duplicate owners
    // before any brain assets are written.
    fn prepare_checkpoint_save(&self, replacement: &mut PortableSaveFile) -> Result<(), GameAppShellError> {
        let tick = self.world.tick();
        let mut existing = std::mem::take(&mut replacement.creatures);
        existing.retain(|c| !self.archive_retirement_receipts.contains_key(&c.organism_id.raw()));
        existing.sort_unstable_by_key(|c| c.organism_id.raw());
        let mut previous = existing.into_iter().peekable();
        replacement.creatures.reserve(self.handles.len());
        for (&raw, handle) in &self.handles {
            let oid = OrganismId(raw);
            if handle.organism_id() != oid {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
            let record =
                self.world.organism_registry().get(oid).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let resident = self.residents.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let bio = record.biochemistry();
            if resident.homeostasis != bio.homeostasis
                || resident.homeostasis.tick != tick
                || resident.development.age_ticks != record.age_at(tick)?
            {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            let mut summary = if let Some(saved) = previous.next_if(|c| c.organism_id == oid) {
                saved
            } else {
                let appearance = self
                    .appearances
                    .get(oid, record.genome().id)
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                checkpoint_creature_save_state(appearance, record, resident, self.brain_class)?
            };
            if summary.brain_class != self.brain_class {
                return Err(ScaffoldContractError::PhenotypeCompile.into());
            }
            summary.development_tick = bio.development.last_update_tick;
            summary.mind.tick = bio.tick;
            summary.mind.homeostasis = bio.homeostasis;
            summary.mind.sleep_state_label = gpu_sleep_state_label(resident.sleep_scheduler.state());
            replacement.creatures.push(summary);
        }
        if previous.next().is_some() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        replacement.replace_headless_world_snapshot(&self.world)?;
        Ok(())
    }

    pub(super) fn capture_checkpointed_save(
        &mut self,
        mut replacement: PortableSaveFile,
        store: &GpuCheckpointAssetStore,
    ) -> Result<(PortableSaveFile, u64), GameAppShellError> {
        self.prepare_checkpoint_save(&mut replacement)?;
        let mut manifest_entries = Vec::new();
        for creature in &mut replacement.creatures {
            let write = self.checkpoint_brain(creature.organism_id, store)?;
            manifest_entries.extend(write.manifest_entries);
            creature.gpu_brain = Some(write.save_state);
        }
        alife_runtime::retain_current_gpu_checkpoint_manifest_entries(&mut replacement);
        merge_gpu_checkpoint_manifest_entries(&mut replacement.assets, manifest_entries)?;
        replacement.validate_with_asset_root(store.root())?;
        Ok((replacement, self.handles.len() as u64))
    }

    pub(super) fn freeze_exact_population_host_snapshot(
        &self,
        mut replacement: PortableSaveFile,
    ) -> Result<ExactPopulationHostSnapshotV1, GameAppShellError> {
        let tick = self.world.tick();
        self.prepare_checkpoint_save(&mut replacement)?;
        let mut brains = Vec::with_capacity(self.handles.len());
        for (&raw, &handle) in &self.handles {
            let oid = OrganismId(raw);
            let resident = self.residents.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            brains.push(ExactBrainHostSnapshotV1 {
                handle,
                phenotype: resident.phenotype.clone(),
                compiler_inputs: resident.compiler_inputs.clone(),
                sleep: resident.sleep_scheduler.state(),
                memory: self.memories.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?.clone(),
                topology: self.topologies.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?.clone(),
                tracked_objects: self.world.tracked_objects().save_state(oid)?,
                language_grounding: resident.language_grounding.clone(),
                life_statistics: resident.life_statistics.clone(),
                legacy_nano512_compatibility_receipt: resident.legacy_nano512_compatibility_receipt.clone(),
                retained_learning: self.retained_learning.get(&raw).map(|r| ExactRetainedLearningHostSnapshotV1 {
                    sealed_patch: r.sealed_patch.clone(),
                    neural_receptors: r.neural_receptors.clone(),
                    attempts: r.attempts,
                    last_error_code: r.last_error.slug(),
                }),
                exact_cognitive_state: self.exact_cognitive_host_snapshot_with_prior(oid, resident, tick)?,
            });
        }
        Ok(ExactPopulationHostSnapshotV1 {
            checkpoint_tick: tick,
            replacement,
            brains,
            restored_replay_patches: self.restored_replay_patches.clone(),
            sealed_patches: self.sealed_patches.clone(),
            last_sealed_patches: self.last_sealed_patches.clone(),
        })
    }

    pub(super) fn start_sleep_journal_publication(
        &mut self,
        entries: Vec<GpuSleepTransactionJournalEntryV2>,
    ) -> Result<(), GameAppShellError> {
        if entries.is_empty() {
            return Ok(());
        }
        if self.sleep_journal_publication_worker.is_some() || self.checkpoint_durability.is_none() {
            let cap = self.sleep_journal_pending_capacity()?;
            append_bounded_sleep_journal_entries(&mut self.pending_sleep_journal_entries, entries, cap)?;
            self.post_irreversible_gpu_commit_fail_stop_armed = true;
            self.performance_metrics.sleep_journal_pending_entries_peak = self
                .performance_metrics
                .sleep_journal_pending_entries_peak
                .max(u64::try_from(self.pending_sleep_journal_entries.len()).unwrap_or(u64::MAX));
            return Ok(());
        }
        let durability = self.checkpoint_durability.as_ref().cloned().ok_or(ScaffoldContractError::MissingPhaseData)?;
        self.post_irreversible_gpu_commit_fail_stop_armed = true;
        self.sleep_journal_publication_worker = Some(spawn_sleep_journal_publication_worker(
            durability,
            entries,
            self.performance_measurement_enabled,
            #[cfg(all(test, feature = "gpu-tests"))]
            self.next_checkpoint_worker_start_gate.take(),
        ));
        self.performance_metrics.sleep_journal_worker_starts =
            self.performance_metrics.sleep_journal_worker_starts.saturating_add(1);
        Ok(())
    }

    pub(super) fn exact_checkpoint_accepts_journal_entries(&self) -> bool {
        use ExactPopulationCheckpointRuntimeWorkV1 as W;
        matches!(
            self.exact_checkpoint_work,
            W::Capture { .. }
                | W::Worker { .. }
                | W::CommitWorker { .. }
                | W::AwaitingJournal { .. }
                | W::JournalWorker { .. }
                | W::Finalizing { .. }
        )
    }

    pub(super) fn checkpoint_waits_for_journal(&self) -> bool {
        self.exact_checkpoint_waiting_for_sleep_journal || self.manual_checkpoint_waiting_for_sleep_journal.is_some()
    }

    pub(super) fn resume_exact_checkpoint_after_sleep_journal_drain(&mut self) -> Result<(), GameAppShellError> {
        if self.sleep_journal_publication_worker.is_some()
            || !self.pending_sleep_journal_entries.is_empty()
            || !self.checkpoint_waits_for_journal()
        {
            return Ok(());
        }
        if let Some(dest) = self.manual_checkpoint_waiting_for_sleep_journal.take() {
            // A simultaneous automatic request still requires this publication.
            let result = self.request_manual_checkpoint(dest);
            self.exact_checkpoint_waiting_for_sleep_journal = false;
            result.inspect_err(|error| self.fail_queued_manual_checkpoint(error))?;
        } else {
            self.exact_checkpoint_waiting_for_sleep_journal = false;
            self.request_exact_population_checkpoint()?;
        }
        Ok(())
    }

    pub(super) fn poll_sleep_journal_publication(&mut self) -> Result<(), GameAppShellError> {
        let started = self.performance_measurement_enabled.then(Instant::now);
        self.performance_metrics.sleep_journal_worker_poll_calls =
            self.performance_metrics.sleep_journal_worker_poll_calls.saturating_add(1);
        let Some(mut worker) = self.sleep_journal_publication_worker.take() else {
            self.resume_exact_checkpoint_after_sleep_journal_drain()?;
            self.performance_metrics.sleep_journal_worker_poll_wall_ns = self
                .performance_metrics
                .sleep_journal_worker_poll_wall_ns
                .saturating_add(started.map_or(0, elapsed_ns));
            return Ok(());
        };
        match worker.poll() {
            SleepJournalPublicationWorkerPollV1::Pending => self.sleep_journal_publication_worker = Some(worker),
            SleepJournalPublicationWorkerPollV1::Panicked => {
                self.performance_metrics.sleep_journal_worker_failures =
                    self.performance_metrics.sleep_journal_worker_failures.saturating_add(1);
                let error = ScaffoldContractError::NeuralBackendUnavailable.into();
                self.fail_checkpoint_publication(&error);
                return Err(error);
            }
            SleepJournalPublicationWorkerPollV1::Ready(final_res) => {
                self.admit_sleep_journal_publication(final_res)?;
                if !self.pending_sleep_journal_entries.is_empty() {
                    let pending = std::mem::take(&mut self.pending_sleep_journal_entries);
                    self.start_sleep_journal_publication(pending)?;
                } else {
                    self.resume_exact_checkpoint_after_sleep_journal_drain()?;
                }
            }
        }
        self.performance_metrics.sleep_journal_worker_poll_wall_ns =
            self.performance_metrics.sleep_journal_worker_poll_wall_ns.saturating_add(started.map_or(0, elapsed_ns));
        Ok(())
    }

    /// A direct save can use different whitespace or omitted defaults. Its first
    /// journal CAS stores the canonical encoding. Only that specific transfer
    /// may change the backend's exact reference without a new neural capture.
    pub(super) fn admit_legacy_journal_promotion(&mut self) -> Result<(), GameAppShellError> {
        let d = self.checkpoint_durability.as_mut().ok_or(ScaffoldContractError::MissingPhaseData)?;
        let Some(source) = d.legacy_journal_source.as_ref() else { return Ok(()) };
        let prior = GpuLiveCheckpointDurability::durable_reference_for(&source.save, source.digest.as_str())?;
        if source.authority_generation().is_some()
            || d.published.authority_generation() != Some(1)
            || !source.same_exact_save(&d.published)
            || source.exact_save_anchor_digest()?.0 != d.published.digest.as_str()
            || self.backend.authority().latest_durable_checkpoint() != Some(&prior)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        self.backend.note_durable_checkpoint(d.durable_reference()?)?;
        d.legacy_journal_source = None;
        Ok(())
    }

    pub(super) fn admit_sleep_journal_publication(
        &mut self,
        final_res: SleepJournalPublicationWorkerFinalV1,
    ) -> Result<(), GameAppShellError> {
        self.performance_metrics.sleep_journal_worker_wall_ns =
            self.performance_metrics.sleep_journal_worker_wall_ns.saturating_add(final_res.worker_wall_ns);
        let (published, timing) = match final_res.result {
            Ok(r) => r,
            Err(e) => {
                self.performance_metrics.sleep_journal_worker_failures =
                    self.performance_metrics.sleep_journal_worker_failures.saturating_add(1);
                self.fail_checkpoint_publication(&e);
                return Err(e);
            }
        };
        let Some(d) = self.checkpoint_durability.as_mut() else {
            let error = ScaffoldContractError::MissingPhaseData.into();
            self.fail_checkpoint_publication(&error);
            return Err(error);
        };
        let expected_gen = final_res.expected_base_generation.map_or(Some(1), |g| g.checked_add(1));
        let entry_count = usize::try_from(final_res.entry_count)
            .ok()
            .and_then(|c| d.active_sleep_journal_entry_count().checked_add(c))
            .filter(|&c| c <= alife_runtime::GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES);
        let Some(entry_count) = entry_count.filter(|count| {
            d.published.digest.as_str() == final_res.expected_base_digest
                && d.published.authority_generation() == final_res.expected_base_generation
                && published.authority_generation() == expected_gen
                && d.published.same_exact_save(&published)
                && d.durable_manifest.published_journal_len(&published).is_ok_and(|actual| actual == *count)
        }) else {
            let error = ScaffoldContractError::ConsolidationGenerationMismatch.into();
            self.fail_checkpoint_publication(&error);
            return Err(error);
        };
        d.adopt_published_journal(published, entry_count);
        self.admit_legacy_journal_promotion().inspect_err(|error| self.fail_checkpoint_publication(error))?;
        self.record_sleep_journal_publication_timing(timing);
        self.performance_metrics.sleep_journal_worker_completions =
            self.performance_metrics.sleep_journal_worker_completions.saturating_add(1);
        self.performance_metrics.sleep_compact_journal_organisms =
            self.performance_metrics.sleep_compact_journal_organisms.saturating_add(final_res.entry_count);
        Ok(())
    }

    /// Block the calling experiment until the publisher returns the exact
    /// checkpoint slot. Never advance a tick while waiting for the disk.
    #[cfg(any(feature = "gpu-tests", feature = "hot-weight-workbench"))]
    pub(crate) fn finish_checkpoint_publication(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<(), GameAppShellError> {
        let start = Instant::now();
        loop {
            // Failure stops new work immediately, but a capture or worker can
            // still own the original error. Drain only that retained failure
            // so callers get the cause and the lease is released before return.
            use ExactPopulationCheckpointRuntimeWorkV1 as Work;
            let draining_error = match &self.exact_checkpoint_work {
                Work::CaptureFailed { .. } | Work::FailedJoining { .. } => true,
                Work::Finalizing { report: ExactCheckpointJoinReport::Finished(report), .. } => report.result.is_err(),
                _ => false,
            };
            if (self.persistence_failed_for_shutdown() && !draining_error) || start.elapsed() >= timeout {
                return Err(invalid_frontend(&format!(
                    "Could not finish checkpoint publication: {}",
                    self.persistence_shutdown_diagnostics()
                )));
            }
            if self.persistence_idle_for_shutdown() {
                return Ok(());
            }
            self.poll_persistence_for_shutdown()?;
            if !self.persistence_idle_for_shutdown() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    pub(crate) fn persistence_idle_for_shutdown(&self) -> bool {
        self.sleep_journal_publication_worker.is_none()
            && self.pending_sleep_journal_entries.is_empty()
            && !self.checkpoint_waits_for_journal()
            && !self.exact_checkpoint_coordinator.is_active()
            && matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Idle)
    }

    pub(crate) fn persistence_failed_for_shutdown(&self) -> bool {
        self.exact_checkpoint_coordinator.stage() == ExactPopulationCheckpointStageV1::Failed
            || matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Failed)
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn persistence_terminal_for_shutdown(&self) -> bool {
        self.persistence_idle_for_shutdown() || self.persistence_failed_for_shutdown()
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn persistence_shutdown_diagnostics(&self) -> String {
        format!(
            "checkpoint={:?}; sleep_worker_active={}; pending_sleep_entries={}; exact_waiting_for_sleep_journal={}; manual_waiting={}",
            self.exact_checkpoint_performance_state(),
            self.sleep_journal_publication_worker.is_some(),
            self.pending_sleep_journal_entries.len(),
            self.exact_checkpoint_waiting_for_sleep_journal,
            self.manual_checkpoint_waiting_for_sleep_journal.is_some()
        )
    }

    #[cfg_attr(not(feature = "bevy-app"), allow(dead_code))]
    pub(crate) fn poll_persistence_for_shutdown(&mut self) -> Result<(), GameAppShellError> {
        if self.persistence_failed_for_shutdown() {
            // A retained ticket or join can still need cleanup. Never start
            // queued journal or manual work against a failed publication.
            return self.poll_exact_population_checkpoint();
        }
        if self.sleep_journal_publication_worker.is_none()
            && self.checkpoint_durability.is_some()
            && !self.exact_checkpoint_coordinator.is_active()
            && !self.pending_sleep_journal_entries.is_empty()
        {
            let pending = std::mem::take(&mut self.pending_sleep_journal_entries);
            self.start_sleep_journal_publication(pending)?;
        }
        self.poll_sleep_journal_publication()?;
        self.poll_exact_population_checkpoint()?;
        if matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { .. }) {
            self.finalize_awaiting_exact_checkpoint(CompletedSleepAction::Drain)?;
        }
        Ok(())
    }

    pub(super) fn flush_sleep_journal_publication_blocking(&mut self) -> Result<(), GameAppShellError> {
        loop {
            if let Some(worker) = self.sleep_journal_publication_worker.take() {
                let res = worker
                    .finish()
                    .map_err(|_| GameAppShellError::from(ScaffoldContractError::NeuralBackendUnavailable))
                    .inspect_err(|error| self.fail_checkpoint_publication(error))?;
                self.admit_sleep_journal_publication(res)?;
            }
            if self.pending_sleep_journal_entries.is_empty() {
                return Ok(());
            }
            if self.checkpoint_durability.is_none() {
                return Err(ScaffoldContractError::MissingPhaseData.into());
            }
            let pending = std::mem::take(&mut self.pending_sleep_journal_entries);
            self.start_sleep_journal_publication(pending)?;
        }
    }

    pub(super) fn request_exact_population_checkpoint(&mut self) -> Result<(), GameAppShellError> {
        self.start_population_checkpoint(ExactCheckpointOrigin::Automatic)
    }

    pub(super) fn start_population_checkpoint(
        &mut self,
        origin: ExactCheckpointOrigin,
    ) -> Result<(), GameAppShellError> {
        self.backend.ensure_neural_actions_available()?;
        if let Some(active) = self.exact_checkpoint_coordinator.active_identity() {
            let digest = active.expected_base_digest.clone();
            let _ = self.exact_checkpoint_coordinator.request_exact(self.world.tick(), digest)?;
            self.post_irreversible_gpu_commit_fail_stop_armed = true;
            return Ok(());
        }
        if self.sleep_journal_publication_worker.is_some() || !self.pending_sleep_journal_entries.is_empty() {
            self.exact_checkpoint_waiting_for_sleep_journal = true;
            return Ok(());
        }
        let Some(durability) = self.checkpoint_durability.as_ref() else { return Ok(()) };
        let tick = self.world.tick();
        let expected_base_digest = durability.published.digest.as_str().to_string();
        let transaction_id = match origin {
            ExactCheckpointOrigin::Manual => {
                self.exact_checkpoint_coordinator.start_manual_capture(tick, expected_base_digest.clone())?
            }
            ExactCheckpointOrigin::Automatic => {
                let ExactCheckpointRequestDispositionV1::Started { transaction_id } =
                    self.exact_checkpoint_coordinator.request_exact(tick, expected_base_digest.clone())?
                else {
                    return Ok(());
                };
                transaction_id
            }
        };
        self.exact_checkpoint_transaction_started_at = self.performance_measurement_enabled.then(Instant::now);
        self.performance_metrics.exact_checkpoint_transactions_started =
            self.performance_metrics.exact_checkpoint_transactions_started.saturating_add(1);
        let result = (|| {
            let base =
                self.checkpoint_durability.as_ref().ok_or(ScaffoldContractError::MissingPhaseData)?.published.clone();
            let host = self.freeze_exact_population_host_snapshot(base.save.clone())?;
            let cap = BrainCapacityClass::production_for_id(self.brain_class.default_class_id())?;
            let context = GpuExactCheckpointTransactionContextV1::capture(self.backend.backend(), &cap)?;
            let handles: Vec<_> = self.handles.values().copied().collect();
            self.post_irreversible_gpu_commit_fail_stop_armed = true;
            let ticket = self.backend.submit_exact_population_capture(tick, transaction_id, &handles)?;
            let paused_permit = self.paused_completed_sleep_permit.take();
            let authorities = std::mem::take(&mut self.sleep_journal_neural_authorities);
            self.manual_checkpoint_precommit =
                (origin == ExactCheckpointOrigin::Manual).then_some(ManualCheckpointPrecommit {
                    transaction_id,
                    handles,
                    encoding: None,
                    base,
                    paused_permit,
                    authorities,
                    captured_edges: Vec::new(),
                });
            let captured_edges: Vec<_> = host
                .brains
                .iter()
                .filter_map(|b| {
                    let raw = b.handle.organism_id().raw();
                    self.pending_recovery_sleep_edges.get(&raw).filter(|e| e.target == b.sleep).map(|_| raw)
                })
                .collect();
            self.performance_metrics.sleep_checkpoint_capture_calls =
                self.performance_metrics.sleep_checkpoint_capture_calls.saturating_add(1);
            self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::Capture {
                transaction_id,
                expected_base_digest,
                host: Box::new(host),
                context,
                ticket,
            };
            for raw in captured_edges {
                if let Some(edge) = self.pending_recovery_sleep_edges.remove(&raw) {
                    if let Some(saved) = &mut self.manual_checkpoint_precommit {
                        saved.captured_edges.push((raw, edge));
                    }
                }
            }
            Ok::<_, GameAppShellError>(())
        })();
        result.inspect_err(|error| self.fail_checkpoint_publication(error))
    }

    pub(super) fn queue_exact_checkpoint_journal_entries(
        &mut self,
        entries: Vec<GpuSleepTransactionJournalEntryV2>,
    ) -> Result<(), GameAppShellError> {
        if !self.exact_checkpoint_coordinator.is_active() {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let admitted: Vec<_> = entries
            .iter()
            .filter_map(|e| {
                let raw = e.organism_id.raw();
                self.pending_recovery_sleep_edges
                    .get(&raw)
                    .filter(|edge| edge.source == e.source && edge.target == e.target)
                    .map(|_| raw)
            })
            .collect();
        let cap = self.sleep_journal_pending_capacity()?;
        append_bounded_sleep_journal_entries(&mut self.pending_exact_sleep_journal_entries, entries, cap)?;
        self.post_irreversible_gpu_commit_fail_stop_armed = true;
        for raw in admitted {
            self.pending_recovery_sleep_edges.remove(&raw);
        }
        Ok(())
    }

    pub(super) fn take_exact_checkpoint_journal_writes(
        &mut self,
        permit: &DurableCompletedCheckpointPermitV1,
    ) -> Result<ExactCheckpointJournalWritesV1, GameAppShellError> {
        let mut captured_targets = BTreeMap::new();
        let mut latest_transition = permit.checkpoint_tick();
        for entry in &self.pending_exact_sleep_journal_entries {
            if entry.transition_tick <= permit.checkpoint_tick() {
                captured_targets.insert(entry.organism_id.raw(), entry.target);
            } else {
                latest_transition = latest_transition.max(entry.transition_tick);
            }
        }
        for (raw, expected) in captured_targets {
            let captured = permit
                .published()
                .save
                .creatures
                .iter()
                .find(|c| c.organism_id.raw() == raw)
                .and_then(|c| c.gpu_brain.as_ref())
                .map(|b| b.sleep)
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            if !captured_sleep_covers_queued_target(expected, captured) {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
        }
        if latest_transition > permit.checkpoint_tick() {
            // A restored Completed promotion runs before the world advances.
            // Its peer's new submission belongs to the next tick, so it must
            // not coalesce with the restored permit we are about to release.
            let _ = self.exact_checkpoint_coordinator.request_exact(
                self.world.tick().max(latest_transition),
                permit.published().digest.as_str().to_string(),
            )?;
        }
        self.pending_exact_sleep_journal_entries.clear();
        Ok((Vec::new(), Vec::new()))
    }

    pub(super) fn retain_failed_exact_checkpoint_worker(
        &mut self,
        transaction_id: u64,
        worker: ExactPopulationCheckpointWorkerOwnerV1,
        error: GameAppShellError,
    ) {
        self.fail_checkpoint_publication(&error);
        self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::FailedJoining {
            transaction_id,
            failed: worker.abort_and_retain(error),
        };
    }

    pub(super) fn retain_failed_exact_checkpoint_capture(
        &mut self,
        transaction_id: u64,
        ticket: GpuExactPopulationCaptureTicketV1,
        error: GameAppShellError,
    ) {
        self.fail_checkpoint_publication(&error);
        self.exact_checkpoint_work =
            ExactPopulationCheckpointRuntimeWorkV1::CaptureFailed { transaction_id, ticket, error: Some(error) };
    }

    // A missing sleeper is only accounted for once its archive transaction
    // and removal both completed after this exact capture.
    pub(super) fn validate_checkpoint_retirement(
        &self,
        id: OrganismId,
        checkpoint_tick: Tick,
    ) -> Result<(), ScaffoldContractError> {
        let receipt = self.archive_retirement_receipt(id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        receipt.validate_contract()?;
        if receipt.organism_id != id
            || receipt.death_tick < checkpoint_tick
            || receipt.death_tick > self.world.tick()
            || self.handles.contains_key(&id.raw())
            || self.residents.contains_key(&id.raw())
            || self.world.organism_registry().get(id).is_some()
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        Ok(())
    }

    pub(super) fn completed_sleep_needs_tick(
        &self,
        permit: &DurableCompletedCheckpointPermitV1,
    ) -> Result<bool, ScaffoldContractError> {
        let mut live = false;
        for creature in &permit.published().save.creatures {
            let Some(brain) = &creature.gpu_brain else { continue };
            if !matches!(brain.sleep.consolidation, ConsolidationState::Completed { .. }) {
                continue;
            }
            let id = creature.organism_id;
            let raw = id.raw();
            let Some(handle) = self.handles.get(&raw) else {
                self.validate_checkpoint_retirement(id, permit.checkpoint_tick())?;
                continue;
            };
            if handle.organism_id() != id || self.world.organism_registry().get(id).is_none() {
                return Err(ScaffoldContractError::BrainOwnershipMismatch);
            }
            let resident = self.residents.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            if resident.sleep_scheduler.state() != brain.sleep {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
            }
            live = true;
        }
        Ok(live)
    }

    /// Arrange death between worker submission and admission in GPU regressions.
    /// Reconciliation still owns the archive receipt, GPU scrub and follow-up.
    #[cfg(feature = "gpu-tests")]
    pub fn retire_completed_sleeper_for_test(&mut self, id: OrganismId) -> Result<(), GameAppShellError> {
        if !matches!(self.sleep_state_for_test(id)?.consolidation, ConsolidationState::Completed { .. }) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        let mut record = self.world.organism_registry().get(id).cloned().ok_or(ScaffoldContractError::InvalidId)?;
        record.mark_dead(self.world.tick()).map_err(|_| ScaffoldContractError::InvalidId)?;
        self.world.replace_organism_record_exact(record)?;
        self.reconcile_population()
    }

    pub(super) fn promote_durable_completed_sleep_batch(
        &mut self,
        promotions: &[(OrganismId, SleepState)],
    ) -> Result<(), GameAppShellError> {
        if promotions.is_empty()
            && !matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { .. })
        {
            return Ok(());
        }
        self.finalize_awaiting_exact_checkpoint(CompletedSleepAction::Promote(promotions))
    }

    pub(super) fn dispatch_finalize_exact_worker(
        &mut self,
        transaction_id: u64,
        worker: ExactPopulationCheckpointWorkerOwnerV1,
        promotions: Vec<ExactPopulationCheckpointJournalPromotionV1>,
        authorities: Vec<(u64, SleepJournalNeuralAuthority)>,
        contains_completed_promotion: bool,
    ) -> Result<(), GameAppShellError> {
        let entry_count = u64::try_from(promotions.len()).unwrap_or(u64::MAX);
        let ready = self.exact_checkpoint_coordinator.take_pending_manual_after_durable_permit().and_then(|manual| {
            self.exact_checkpoint_coordinator
                .transition(ExactPopulationCheckpointStageV1::DeferredJournalPublishing)?;
            Ok(manual)
        });
        let manual = match ready {
            Ok(manual) => manual,
            Err(error) => {
                self.retain_failed_exact_checkpoint_worker(
                    transaction_id,
                    worker,
                    ScaffoldContractError::NeuralBackendUnavailable.into(),
                );
                return Err(error.into());
            }
        };
        if worker.try_send_command(ExactPopulationCheckpointWorkerCommandV1::Finalize { promotions, manual }).is_err() {
            self.retain_failed_exact_checkpoint_worker(
                transaction_id,
                worker,
                ScaffoldContractError::NeuralBackendUnavailable.into(),
            );
            return Err(ScaffoldContractError::NeuralBackendUnavailable.into());
        }
        self.exact_checkpoint_work = ExactPopulationCheckpointRuntimeWorkV1::JournalWorker {
            transaction_id,
            worker,
            journal_commit: Some(ExactPopulationCheckpointJournalCommitV1 {
                authorities,
                entry_count,
                contains_completed_promotion,
            }),
        };
        Ok(())
    }

    fn finalize_awaiting_exact_checkpoint(
        &mut self,
        action: CompletedSleepAction<'_>,
    ) -> Result<(), GameAppShellError> {
        let work = std::mem::take(&mut self.exact_checkpoint_work);
        let ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, worker } = work else {
            self.exact_checkpoint_work = work;
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        };
        let tx = permit.transaction_id();
        if let Err(e) = permit.validate_restored_provenance() {
            self.retain_failed_exact_checkpoint_worker(
                tx,
                worker,
                ScaffoldContractError::ConsolidationGenerationMismatch.into(),
            );
            return Err(e.into());
        }
        let (promotions, draining) = match action {
            CompletedSleepAction::Drain => (&[][..], true),
            CompletedSleepAction::Promote(batch) => (batch, false),
        };
        let park = if promotions.is_empty() {
            match self.completed_sleep_needs_tick(&permit) {
                Ok(true) if !draining => {
                    // A living sleeper still owns this permit. A poll must not
                    // consume it before the ordinary staged GPU commit.
                    self.exact_checkpoint_work =
                        ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, worker };
                    return Ok(());
                }
                Ok(live) => live,
                Err(error) => {
                    let surfaced = GameAppShellError::from(error);
                    self.fail_queued_manual_checkpoint(&surfaced);
                    self.retain_failed_exact_checkpoint_worker(
                        tx,
                        worker,
                        ScaffoldContractError::BrainOwnershipMismatch.into(),
                    );
                    return Err(surfaced);
                }
            }
        } else {
            false
        };
        let (mut worker_promotions, queued_auths) = match self.take_exact_checkpoint_journal_writes(&permit) {
            Ok(w) => w,
            Err(e) => {
                self.retain_failed_exact_checkpoint_worker(tx, worker, e);
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
        };
        if !promotions.is_empty() {
            self.performance_metrics.sleep_promotion_calls =
                self.performance_metrics.sleep_promotion_calls.saturating_add(1);
        }
        let prepared = (|| {
            let mut ordered = promotions.to_vec();
            ordered.sort_unstable_by_key(|(oid, _)| oid.raw());
            if ordered.windows(2).any(|p| p[0].0 == p[1].0) {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            let base = &permit.published().save;
            let mut authorities: BTreeMap<_, _> = queued_auths.into_iter().collect();
            for (oid, committed_sleep) in ordered {
                let completed = base
                    .creatures
                    .iter()
                    .find(|c| c.organism_id == oid)
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                    .gpu_brain
                    .as_ref()
                    .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
                let promoted = completed.promoted_completed_sleep_state()?;
                if promoted.sleep != committed_sleep || promoted.checkpoint_tick != base.world.tick {
                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
                }
                let res = self.residents.get(&oid.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                let auth = permit
                    .captured_journal_authorities()
                    .get(&oid.raw())
                    .cloned()
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                let entry = GpuSleepTransactionJournalEntryV2::try_new(
                    oid,
                    Tick::new(completed.checkpoint_tick.raw().saturating_add(1)),
                    completed.sleep,
                    committed_sleep,
                )?;
                worker_promotions.push(ExactPopulationCheckpointJournalPromotionV1 {
                    entry,
                    authority: auth.clone(),
                    phenotype: (*res.phenotype).clone(),
                });
                authorities.insert(oid.raw(), auth);
            }
            worker_promotions.sort_unstable_by_key(|w| {
                (w.entry.organism_id.raw(), w.entry.transition_tick.raw(), w.entry.transition_ordinal)
            });
            Ok::<_, GameAppShellError>((worker_promotions, authorities.into_iter().collect::<Vec<_>>()))
        })();
        let (worker_promotions, authorities) = match prepared {
            Ok(p) => p,
            Err(e) => {
                self.retain_failed_exact_checkpoint_worker(
                    tx,
                    worker,
                    ScaffoldContractError::NeuralBackendUnavailable.into(),
                );
                return Err(e);
            }
        };
        self.dispatch_finalize_exact_worker(tx, worker, worker_promotions, authorities, !promotions.is_empty())?;
        if park {
            self.paused_completed_sleep_permit = Some(Box::new(permit));
        }
        Ok(())
    }
}

#[cfg(test)]
mod projection_tests {
    use super::durable_world_snapshots_match;
    use alife_core::{BrainScaleTier, OrganismId, Vec3f};
    use alife_world::{AssetManifest, HeadlessScenarioBuilder, PortableSaveFile, RuntimeConfig};

    #[test]
    fn checkpoint_exchange_compares_the_saved_world_and_requires_the_same_seed() {
        let scene = |seed| HeadlessScenarioBuilder::new(seed).food("pear", Vec3f::ZERO, 0.25).build().unwrap();
        let live = scene(29);
        let mut save = PortableSaveFile::from_headless_world(
            "phase3-new-game-29",
            &live,
            RuntimeConfig::deterministic_default(29, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            vec![],
        )
        .unwrap();
        let canonical = save.clone();
        save.world.disable_age_death = !save.world.disable_age_death;
        let stale = save.clone();
        assert!(save.exchange_headless_world_snapshot(&scene(31)).is_err());
        assert_eq!(save, stale);
        let previous = save.exchange_headless_world_snapshot(&live).unwrap();
        assert_eq!(previous, stale.world);
        assert!(!durable_world_snapshots_match(previous, &save.world));
        assert_eq!(save, canonical);

        // The one historical exception is a missing empty external-actor list
        // in a world with organism records. No actor or other difference can hide in it.
        let mut current = save.world;
        current.organism_records = Some(vec![]);
        current.external_actor_ids = Some(vec![]);
        let mut legacy = current.clone();
        legacy.external_actor_ids = None;
        assert!(durable_world_snapshots_match(legacy.clone(), &current));
        assert!(!durable_world_snapshots_match(current.clone(), &legacy));
        current.external_actor_ids = Some(vec![OrganismId(1)]);
        assert!(!durable_world_snapshots_match(legacy.clone(), &current));
        current.external_actor_ids = Some(vec![]);
        current.disable_age_death = !current.disable_age_death;
        assert!(!durable_world_snapshots_match(legacy.clone(), &current));
        current.disable_age_death = legacy.disable_age_death;
        current.organism_records = None;
        legacy.organism_records = None;
        assert!(!durable_world_snapshots_match(legacy, &current));
    }
}
