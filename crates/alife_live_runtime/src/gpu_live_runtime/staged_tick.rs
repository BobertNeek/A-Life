//! One staged authoritative world and GPU cognition tick.

use super::*;
use alife_core::ContractError::{BrainOwnershipMismatch, ConsolidationGenerationMismatch, InvalidDecisionEvidence};
use alife_core::ContractResult;

fn extract_neural_receptors(
    world: &HeadlessWorld,
    resident: &ResidentCognition,
    raw: u64,
    tick_before: Tick,
) -> ContractResult<(NeuralReceptorFrame, alife_core::NeuralReceptorEffects)> {
    let org = world.organism_registry().get(OrganismId(raw)).ok_or(BrainOwnershipMismatch)?;
    let receptors = org.biochemistry().neural_receptor_frame(org.phenotype())?;
    bail_if!(receptors.source_tick != tick_before, InvalidDecisionEvidence);
    let effects = resident.neural_receptors.effects_for(&resident.phenotype, &receptors)?;
    Ok((receptors, effects))
}

fn build_captured_live_preparation(
    handle: GpuBrainHandle,
    world_entity_id: WorldEntityId,
    resident: &ResidentCognition,
    draft: alife_core::PerceptionFrameDraft,
    candidate_binding: Option<alife_world::GroundedCandidateBinding>,
    neural_receptors: NeuralReceptorFrame,
    receptor_effects: alife_core::NeuralReceptorEffects,
    audited_cognition: bool,
) -> CapturedLivePreparation {
    let alias_evidence =
        alife_runtime::canonical_preparation::bound_alias_evidence(&draft, &resident.language_grounding);
    CapturedLivePreparation {
        handle,
        world_entity_id,
        input: CapturedCpuPreparation {
            forecast_enabled: true,
            approximate_cache: (!audited_cognition && alias_evidence.is_empty())
                .then(|| resident.approximate_cache.clone()),
            canonical: CanonicalPreparationInput {
                lookahead_enabled: false,
                alias_evidence,
                draft,
                candidate_binding,
                sequence_id: ExperienceSequenceId(resident.next_sequence),
                homeostasis: resident.homeostasis,
                hysteresis: resident.attention_hysteresis,
                policy: attention_selection_policy_for(&resident.phenotype),
                context_limits: alife_runtime::canonical_preparation::ActiveContextLimits::for_brain(
                    &resident.phenotype,
                ),
                neural_receptors,
                receptor_effects,
            },
        },
    }
}

impl GpuLiveBrainRuntime {
    fn clear_last_tick_receipts(&mut self) {
        self.last_learning_receipts.clear();
        self.last_gpu_authority_receipts.clear();
        self.last_activity_work_receipts.clear();
        self.last_memory_recall_receipts.clear();
        self.last_memory_update_receipts.clear();
        self.last_memory_compaction_receipts.clear();
        self.last_topology_observations.clear();
        self.last_post_seal_learning_failures.clear();
    }

    pub(super) fn tick_with_sleep_progress_staged(
        &mut self,
        progress: &mut SleepProgress<'_>,
    ) -> crate::AppResult<Vec<LiveBrainTickSummary>> {
        #[cfg(feature = "hot-weight-workbench")]
        self.training.terminal_biology.clear();
        let measure = self.performance_measurement_enabled;
        let preamble_started = measure.then(Instant::now);
        self.retire_dead_organisms()?;
        self.reconcile_population()?;
        self.retain_live_last_sealed_patches();
        // Restored history can be shared with rollback and checkpoint workers until a retirement or sleep commit.
        let live = |p: &ExperiencePatch| self.handles.contains_key(&p.header().organism_id.raw());
        if !self.restored_replay_patches.iter().all(live) {
            std::sync::Arc::make_mut(&mut self.restored_replay_patches).retain(live);
        }
        self.clear_last_tick_receipts();
        if self.handles.is_empty() {
            self.promote_durable_completed_sleep_batch(&[])?;
            self.world.try_advance_tick()?;
            return Ok(Vec::new());
        }

        #[cfg(feature = "bevy-app")]
        let gate = self.gpu_compute_priority_gate();
        #[cfg(feature = "bevy-app")]
        let inference = gate.reserve_inference(self.handles.len());
        let tick_before = self.world.tick();
        let tick_after = Tick::new(tick_before.raw().saturating_add(1));
        let checkpoint_active = self.exact_checkpoint_coordinator.is_active();
        let durable_completed_sleep_permits: BTreeMap<u64, SleepState> = match &self.exact_checkpoint_work {
            ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, .. } => {
                permit.validate_restored_provenance()?;
                permit
                    .published()
                    .save
                    .creatures
                    .iter()
                    .filter_map(|c| {
                        let b = c.gpu_brain.as_ref()?;
                        matches!(b.sleep.consolidation, ConsolidationState::Completed { .. })
                            .then_some((c.organism_id.raw(), b.sleep))
                    })
                    .collect()
            }
            _ => BTreeMap::new(),
        };
        let completed_sleep_states: Vec<_> = self
            .residents
            .iter()
            .filter_map(|(&raw, r)| {
                let sleep = r.sleep_scheduler.state();
                durable_completed_sleep_permits
                    .get(&raw)
                    .is_some_and(|d| *d == sleep)
                    .then_some((OrganismId(raw), sleep))
            })
            .collect();
        let mut prepared_memory_commits = BTreeMap::new();
        for (oid, sleep) in completed_sleep_states {
            let prepared = self.prepare_memory_compaction_at_sleep_commit(oid, sleep)?;
            if prepared_memory_commits.insert(oid.raw(), prepared).is_some() {
                return Err(ConsolidationGenerationMismatch.into());
            }
        }

        let homeostatic_parameters = self.homeostatic_parameters;
        let mut batch = Vec::with_capacity(self.handles.len());
        let mut summaries_by_organism = BTreeMap::new();
        let mut scheduled_body_events = BTreeMap::new();
        let mut sleeping_body_contacts = BTreeSet::new();
        let mut persist_exact_sleep_boundary = false;
        let mut sleep_journal_entries = Vec::new();
        let mut journaled_recovery_edges = Vec::new();
        let mut sleep_journal_neural_authority_updates = BTreeMap::new();
        let mut completed_promotions = Vec::new();
        let scheduled_handles = self
            .handles
            .iter()
            .map(|(&raw, &handle)| {
                let oid = OrganismId(raw);
                let rec = self.world.organism_registry().get(oid).ok_or(BrainOwnershipMismatch)?;
                let wid = rec.world_entity_id();
                let obj = self.world.entity(wid).ok_or(BrainOwnershipMismatch)?;
                if obj.kind != WorldObjectKind::Agent || obj.organism_id != Some(oid) {
                    return Err(BrainOwnershipMismatch);
                }
                Ok::<_, ContractError>((raw, handle, wid))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let available_threads = thread::available_parallelism().map_or(1, usize::from);
        let workers = preparation_worker_count(scheduled_handles.len(), available_threads);
        let audited_cognition = self.uses_audited_cognition();
        let mut pending_grounded = Vec::with_capacity(if workers > 1 { scheduled_handles.len() } else { 0 });
        let mut captured_rows = Vec::with_capacity(if workers > 1 { scheduled_handles.len() } else { 0 });
        let index_started = measure.then(Instant::now);
        let perception_index = self.world.build_perception_batch_index()?;
        bump(&mut self.performance_metrics.perception_index_wall_ns, index_started.map_or(0, elapsed_ns));
        let mut perception_timing = alife_world::HeadlessPerceptionTiming::default();
        bump(&mut self.performance_metrics.tick_preamble_wall_ns, preamble_started.map_or(0, elapsed_ns));

        let preparation_started = measure.then(Instant::now);
        let (mut sleep_elig_ns, mut grounded_perc_ns, mut cpu_prep_wall_ns, mut cp_pub_ns) =
            (0_u64, 0_u64, 0_u64, 0_u64);
        let (
            mut grounded_organisms,
            mut grounded_parallel_batches,
            mut cpu_prep_organisms,
            mut cpu_prep_parallel_batches,
        ) = (0_u64, 0_u64, 0_u64, 0_u64);
        let mut sleep_timing = SleepPreparationTiming::default();
        let mut cpu_timing = cpu_preparation::CpuPreparationTiming::default();

        let mut collection = CpuPreparationCollection {
            batch: &mut batch,
            summaries: &mut summaries_by_organism,
            tick_before,
            tick_after,
            timing: &mut cpu_timing,
            measure,
        };
        for (raw, handle, world_entity_id) in scheduled_handles {
            let sleep_t0 = measure.then(Instant::now);
            let retained_learning_pending = self.retry_retained_learning(OrganismId(raw), tick_before)?;
            let recovery_edge = self.pending_recovery_sleep_edges.get(&raw).copied();
            let (brain_atp, sleep_before, phase_before, waiting_permit) = {
                let record = self.world.organism_registry().get(OrganismId(raw)).ok_or(BrainOwnershipMismatch)?;
                let resident = self.residents.get_mut(&raw).ok_or(BrainOwnershipMismatch)?;
                synchronize_resident_from_record(resident, record, tick_before)?;
                self.backend.set_developmental_plasticity(
                    handle,
                    &resident.development,
                    resident.compiler_inputs.genome().plasticity_parameters(),
                )?;
                let sb = resident.sleep_scheduler.state();
                let wp = matches!(sb.consolidation, ConsolidationState::Completed { .. })
                    && !durable_completed_sleep_permits.get(&raw).is_some_and(|d| *d == sb);
                (record.biochemistry().homeostasis.drives.brain_atp, sb, sb.phase, wp)
            };
            match brain_atp_world_tick_mode(phase_before, self.schedule_sleep, waiting_permit) {
                BrainAtpWorldTickMode::Charge { .. } if self.schedule_sleep => {
                    self.backend.bind_world_brain_atp_tick(handle, tick_before.raw(), brain_atp)?;
                }
                BrainAtpWorldTickMode::Charge { recover } => {
                    self.backend.charge_world_brain_atp_tick(handle, tick_before.raw(), recover)?;
                }
                BrainAtpWorldTickMode::DurabilityHold => {
                    self.backend.hold_world_brain_atp_tick(handle, tick_before.raw())?;
                }
            }
            if self.schedule_sleep
                && phase_before == SleepPhase::Awake
                && !retained_learning_pending
                && !self.backend.next_bounded_activity_is_affordable(handle)?
            {
                self.residents
                    .get_mut(&raw)
                    .ok_or(BrainOwnershipMismatch)?
                    .sleep_scheduler
                    .force_recovery_sleep(tick_before)?;
            }
            let resident = self.residents.get_mut(&raw).ok_or(BrainOwnershipMismatch)?;
            let sleep_event = if self.schedule_sleep && !waiting_permit {
                let record = self.world.organism_record_mut(OrganismId(raw)).ok_or(BrainOwnershipMismatch)?;
                let sleep_config = sleep_consolidation_config_for(&resident.phenotype)?;
                let mut routed_driver = RoutedGpuSleepDriver {
                    authoritative: AuthoritativeGpuSleepDriver {
                        backend: &mut self.backend,
                        handle,
                        sleep_config: Some(sleep_config),
                        context: Some(AuthoritativeSleepContext {
                            memory: self.memories.get_mut(&raw).ok_or(BrainOwnershipMismatch)?,
                            predictor: &mut resident.predictor,
                            topology: self.topologies.get_mut(&raw).ok_or(BrainOwnershipMismatch)?,
                            restored_replay_patches: &self.restored_replay_patches,
                            sealed_patches: &self.sealed_patches,
                            last_sealed_patches: &self.last_sealed_patches,
                        }),
                        replay_evidence_before_commit: None,
                        last_sleep_work: Some(&mut resident.last_sleep_work),
                        fail_stop_armed: Some(&mut self.post_irreversible_gpu_commit_fail_stop_armed),
                    },
                    progress,
                    timing: &mut sleep_timing,
                    measure,
                };
                let event = resident.sleep_scheduler.scheduled_tick_with_rest_onset_v1(
                    record,
                    homeostatic_parameters,
                    tick_before,
                    &mut routed_driver,
                    false,
                    None,
                )?;
                if event.sleep_work_units > 0 {
                    let sleep_work = resident.last_sleep_work.as_ref().ok_or(ContractError::MissingPhaseData)?;
                    let cw = sleep_cognitive_work_receipt(sleep_work)?;
                    resident.last_cognitive_work = cw;
                    apply_cognitive_work_cost(&mut self.world, OrganismId(raw), cw, self.cognitive_work_cost_policy)?;
                }
                event
            } else {
                if !self.schedule_sleep && phase_before != SleepPhase::Awake {
                    return Err(ContractError::MissingPhaseData.into());
                }
                let cycle_id = if self.schedule_sleep && sleep_before.active_cycle_id != 0 {
                    sleep_before.active_cycle_id
                } else {
                    sleep_before.last_consolidated_cycle_id
                };
                GpuSleepScheduleEvent {
                    tick: tick_before,
                    phase: phase_before,
                    cycle_id,
                    transition: None,
                    consolidation_kind_raw: sleep_before.consolidation.kind_raw(),
                    motor_eligible: motor_eligible(phase_before),
                    sleep_work_units: 0,
                    phase_receipt: SleepPhaseReceipt {
                        phase: phase_before,
                        cycle_id,
                        tick: tick_before,
                        due_work: SleepWorkDue::empty(),
                        work_units: 0,
                        cumulative_work_units: 0,
                        sealed: false,
                    },
                }
            };
            let sleep_after = resident.sleep_scheduler.state();
            bump(&mut sleep_elig_ns, sleep_t0.map_or(0, elapsed_ns));
            if sleep_recovery_body_event_due(phase_before, waiting_permit) {
                scheduled_body_events.insert(raw, BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() });
            }

            let cp_t0 = measure.then(Instant::now);
            let journal_start = sleep_journal_entries.len();
            if let Some(edge) = recovery_edge {
                bail_if!(edge.target != sleep_before, ConsolidationGenerationMismatch.into());
                sleep_journal_entries.push(GpuSleepTransactionJournalEntryV2::try_new(
                    OrganismId(raw),
                    tick_after,
                    edge.source,
                    edge.target,
                )?);
                if !checkpoint_active {
                    sleep_journal_neural_authority_updates
                        .insert(raw, capture_sleep_journal_neural_authority(&mut self.backend, handle)?);
                }
                journaled_recovery_edges.push(raw);
            }
            if sleep_after != sleep_before {
                let mut sync_journal_authority = |refresh: bool| -> ContractResult<()> {
                    if checkpoint_active {
                        return Ok(());
                    }
                    if refresh {
                        sleep_journal_neural_authority_updates
                            .insert(raw, capture_sleep_journal_neural_authority(&mut self.backend, handle)?);
                    } else if let Some(exp) = sleep_journal_neural_authority_updates
                        .get(&raw)
                        .or_else(|| self.sleep_journal_neural_authorities.get(&raw))
                    {
                        validate_sleep_journal_neural_authority(&mut self.backend, handle, exp)?;
                    }
                    Ok(())
                };
                match (sleep_before.consolidation, sleep_after.consolidation) {
                    (ConsolidationState::Completed { .. }, ConsolidationState::Committed { .. }) => {
                        completed_promotions.push((OrganismId(raw), sleep_after));
                    }
                    (ConsolidationState::Submitted { .. }, ConsolidationState::Completed { .. }) => {
                        persist_exact_sleep_boundary = true;
                    }
                    (ConsolidationState::None, ConsolidationState::Pending { .. })
                    | (ConsolidationState::Pending { .. }, ConsolidationState::Prepared { .. })
                    | (ConsolidationState::Prepared { .. }, ConsolidationState::Submitted { .. })
                    | (ConsolidationState::Submitted { .. }, ConsolidationState::Submitted { .. })
                    | (ConsolidationState::Committed { .. }, ConsolidationState::Committed { .. })
                    | (ConsolidationState::Committed { .. }, ConsolidationState::None)
                    | (ConsolidationState::None, ConsolidationState::None) => {
                        let entering_pending = matches!(
                            (sleep_before.consolidation, sleep_after.consolidation),
                            (ConsolidationState::None, ConsolidationState::Pending { .. })
                        );
                        let refresh = entering_pending
                            || (matches!(
                                (sleep_before.consolidation, sleep_after.consolidation),
                                (ConsolidationState::None, ConsolidationState::None)
                            ) && sleep_before.phase == SleepPhase::Awake);
                        sync_journal_authority(refresh)?;
                        if entering_pending
                            && sleep_before.phase != SleepPhase::Consolidating
                            && sleep_after.phase == SleepPhase::Consolidating
                        {
                            let mid = SleepState { consolidation: ConsolidationState::None, ..sleep_after };
                            sleep_journal_entries.push(GpuSleepTransactionJournalEntryV2::try_new_with_ordinal(
                                OrganismId(raw),
                                tick_after,
                                0,
                                sleep_before,
                                mid,
                            )?);
                            sleep_journal_entries.push(GpuSleepTransactionJournalEntryV2::try_new_with_ordinal(
                                OrganismId(raw),
                                tick_after,
                                1,
                                mid,
                                sleep_after,
                            )?);
                        } else {
                            sleep_journal_entries.push(GpuSleepTransactionJournalEntryV2::try_new(
                                OrganismId(raw),
                                tick_after,
                                sleep_before,
                                sleep_after,
                            )?);
                        }
                    }
                    _ => return Err(ConsolidationGenerationMismatch.into()),
                }
            }
            if recovery_edge.is_some() {
                for (ord, entry) in sleep_journal_entries[journal_start..].iter_mut().enumerate() {
                    let ord = u8::try_from(ord).map_err(|_| ConsolidationGenerationMismatch)?;
                    *entry = GpuSleepTransactionJournalEntryV2::try_new_with_ordinal(
                        entry.organism_id,
                        entry.transition_tick,
                        ord,
                        entry.source,
                        entry.target,
                    )?;
                }
            }
            bump(&mut cp_pub_ns, cp_t0.map_or(0, elapsed_ns));

            if sleeping_body_contact_due(phase_before, sleep_event.phase) {
                sleeping_body_contacts.insert(raw);
            }
            let remains_dispatchable = phase_before == SleepPhase::Awake
                && sleep_event.phase == SleepPhase::Awake
                && sleep_event.transition.is_none();
            if !remains_dispatchable || retained_learning_pending {
                let summary = if retained_learning_pending && sleep_event.phase == SleepPhase::Awake {
                    Self::retained_learning_summary(OrganismId(raw), tick_before, tick_after, self.sealed_patch_count)
                } else {
                    Self::sleeping_tick_summary(OrganismId(raw), tick_before, tick_after, self.sealed_patch_count)
                };
                collection.summaries.insert(raw, summary);
                continue;
            }
            if workers > 1 {
                pending_grounded.push((raw, handle, world_entity_id));
                continue;
            }

            let mut stage = "receptors";
            grounded_organisms = grounded_organisms.saturating_add(1);
            let gp_t0 = measure.then(Instant::now);
            let preparation = (|| -> ContractResult<CapturedLivePreparation> {
                let (neural_receptors, receptor_effects) =
                    extract_neural_receptors(&self.world, resident, raw, tick_before)?;
                stage = "grounded draft";
                let (draft, candidate_binding) = if measure {
                    self.world.perception_frame_draft_profiled(
                        OrganismId(raw),
                        tick_before,
                        self.sensor_profile,
                        resident.homeostasis,
                        &perception_index,
                        &mut perception_timing,
                    )?
                } else {
                    self.world.perception_frame_draft_indexed_with_bindings(
                        OrganismId(raw),
                        tick_before,
                        self.sensor_profile,
                        resident.homeostasis,
                        &perception_index,
                    )?
                };
                Ok(build_captured_live_preparation(
                    handle,
                    world_entity_id,
                    resident,
                    draft,
                    candidate_binding,
                    neural_receptors,
                    receptor_effects,
                    audited_cognition,
                ))
            })();
            bump(&mut grounded_perc_ns, gp_t0.map_or(0, elapsed_ns));
            match preparation {
                Ok(captured) => {
                    cpu_prep_organisms = cpu_prep_organisms.saturating_add(1);
                    let cpu_t0 = measure.then(Instant::now);
                    let slot = self.capture_cpu_slot(&captured);
                    let mut outcome = self.cpu_job(&captured, &slot).prepare(measure)?;
                    readmit_preparation(self, &captured, slot, &mut outcome);
                    collect_preparation(self, captured, outcome, &mut collection)?;
                    bump(&mut cpu_prep_wall_ns, cpu_t0.map_or(0, elapsed_ns));
                }
                Err(error) => collection.record_failure(self, raw, stage, error),
            }
        }
        if !pending_grounded.is_empty() {
            let gp_t0 = measure.then(Instant::now);
            let gp_workers = preparation_worker_count(pending_grounded.len(), available_threads);
            grounded_organisms =
                grounded_organisms.saturating_add(u64::try_from(pending_grounded.len()).unwrap_or(u64::MAX));
            if cpu_preparation::will_run_parallel_map(pending_grounded.len(), gp_workers) {
                grounded_parallel_batches = grounded_parallel_batches.saturating_add(1);
            }
            let (world_ref, residents_ref, sensor_profile, perception_index_ref) =
                (&self.world, &self.residents, self.sensor_profile, &perception_index);
            let stage_grounded =
                |&(raw, handle, world_entity_id): &(u64, GpuBrainHandle, WorldEntityId),
                 timing: Option<&mut alife_world::HeadlessPerceptionTiming>| {
                    let mut stage = "receptors";
                    let res = (|| -> ContractResult<_> {
                        let resident = residents_ref.get(&raw).ok_or(BrainOwnershipMismatch)?;
                        let (neural_receptors, receptor_effects) =
                            extract_neural_receptors(world_ref, resident, raw, tick_before)?;
                        stage = "grounded draft";
                        let staged = world_ref.perception_frame_draft_readonly(
                            OrganismId(raw),
                            tick_before,
                            sensor_profile,
                            resident.homeostasis,
                            perception_index_ref,
                            timing,
                        )?;
                        Ok((staged, neural_receptors, receptor_effects))
                    })();
                    (raw, handle, world_entity_id, stage, res)
                };
            let staged_results = if measure {
                cpu_preparation::run_parallel_map_with_chunk_local(
                    &pending_grounded,
                    gp_workers,
                    |row, local: &mut alife_world::HeadlessPerceptionTiming| stage_grounded(row, Some(local)),
                    |local| perception_timing.accumulate(&local),
                )
            } else {
                cpu_preparation::run_parallel_map(&pending_grounded, gp_workers, |row| stage_grounded(row, None))
            };
            for (raw, handle, world_entity_id, stage, result) in staged_results {
                match result {
                    Ok((staged, neural_receptors, receptor_effects)) => {
                        let (draft, candidate_binding) = self.world.commit_staged_perception_draft(staged);
                        let resident = self.residents.get(&raw).ok_or(BrainOwnershipMismatch)?;
                        captured_rows.push(build_captured_live_preparation(
                            handle,
                            world_entity_id,
                            resident,
                            draft,
                            candidate_binding,
                            neural_receptors,
                            receptor_effects,
                            audited_cognition,
                        ));
                    }
                    Err(error) => collection.record_failure(self, raw, stage, error),
                }
            }
            bump(&mut grounded_perc_ns, gp_t0.map_or(0, elapsed_ns));
        }
        if !captured_rows.is_empty() {
            let cpu_t0 = measure.then(Instant::now);
            let workers = preparation_worker_count(captured_rows.len(), available_threads);
            cpu_prep_organisms =
                cpu_prep_organisms.saturating_add(u64::try_from(captured_rows.len()).unwrap_or(u64::MAX));
            if cpu_preparation::will_run_parallel_cpu_rows(captured_rows.len(), workers) {
                cpu_prep_parallel_batches = cpu_prep_parallel_batches.saturating_add(1);
            }
            let slots: Vec<_> = captured_rows.iter().map(|r| self.capture_cpu_slot(r)).collect();
            let jobs: Vec<_> = captured_rows.iter().zip(&slots).map(|(r, slot)| self.cpu_job(r, slot)).collect();
            let mut outcomes = prepare_cpu_rows(&jobs, workers, measure)?;
            bail_if!(outcomes.len() != captured_rows.len(), InvalidDecisionEvidence.into());
            for ((row, slot), outcome) in captured_rows.iter().zip(slots).zip(&mut outcomes) {
                readmit_preparation(self, row, slot, outcome);
            }
            for (captured, outcome) in captured_rows.into_iter().zip(outcomes) {
                collect_preparation(self, captured, outcome, &mut collection)?;
            }
            bump(&mut cpu_prep_wall_ns, cpu_t0.map_or(0, elapsed_ns));
        }

        let pm = &mut self.performance_metrics;
        bump(&mut pm.perception_grounded_organisms, grounded_organisms);
        bump(&mut pm.perception_grounded_parallel_batches, grounded_parallel_batches);
        bump(&mut pm.preparation_cpu_organisms, cpu_prep_organisms);
        bump(&mut pm.preparation_cpu_parallel_batches, cpu_prep_parallel_batches);
        if measure {
            for (dst, val) in [
                (&mut pm.perception_visibility_task_ns, perception_timing.visibility_ns),
                (&mut pm.candidate_enumeration_task_ns, perception_timing.candidates_ns),
                (&mut pm.perception_terrain_vision_task_ns, perception_timing.terrain_vision_ns),
                (&mut pm.perception_sleep_preparation_wall_ns, preparation_started.map_or(0, elapsed_ns)),
                (&mut pm.preparation_sleep_eligibility_replay_wall_ns, sleep_elig_ns),
                (&mut pm.preparation_sleep_phase_data_wall_ns, sleep_timing.phase_data_wall_ns),
                (&mut pm.preparation_sleep_replay_progress_wall_ns, sleep_timing.replay_progress_wall_ns),
                (&mut pm.preparation_sleep_consolidation_wall_ns, sleep_timing.consolidation_wall_ns),
                (&mut pm.preparation_grounded_perception_wall_ns, grounded_perc_ns),
                (&mut pm.preparation_cpu_wall_ns, cpu_prep_wall_ns),
                (&mut pm.preparation_episodic_retrieval_task_ns, cpu_timing.episodic_retrieval_task_ns),
                (&mut pm.preparation_attention_context_task_ns, cpu_timing.attention_context_task_ns),
                (&mut pm.preparation_topology_concept_task_ns, cpu_timing.topology_concept_task_ns),
                (&mut pm.preparation_baseline_recall_task_ns, cpu_timing.baseline_recall_task_ns),
                (&mut pm.preparation_baseline_context_task_ns, cpu_timing.baseline_context_task_ns),
                (
                    &mut pm.preparation_baseline_attention_evidence_task_ns,
                    cpu_timing.baseline_attention_evidence_task_ns,
                ),
                (&mut pm.preparation_routed_recall_task_ns, cpu_timing.routed_recall_task_ns),
                (&mut pm.preparation_routed_context_task_ns, cpu_timing.routed_context_task_ns),
                (&mut pm.preparation_cognitive_projection_task_ns, cpu_timing.cognitive_projection_task_ns),
                (&mut pm.preparation_routed_finalize_task_ns, cpu_timing.routed_finalize_task_ns),
                (&mut pm.preparation_routed_validate_task_ns, cpu_timing.routed_validate_task_ns),
                (&mut pm.preparation_gpu_upload_task_ns, cpu_timing.gpu_upload_task_ns),
                (&mut pm.preparation_checkpoint_publication_wall_ns, cp_pub_ns),
            ] {
                bump(dst, val);
            }
        }

        if !completed_promotions.is_empty()
            && self.exact_checkpoint_accepts_journal_entries()
            && !sleep_journal_entries.is_empty()
        {
            self.queue_exact_checkpoint_journal_entries(std::mem::take(&mut sleep_journal_entries))?;
            journaled_recovery_edges.clear();
        }

        let sleep_promo_t0 = measure.then(Instant::now);
        let mut memory_commits = Vec::with_capacity(completed_promotions.len());
        for (oid, committed) in &completed_promotions {
            let ConsolidationState::Committed { cycle_id, .. } = committed.consolidation else {
                return Err(ConsolidationGenerationMismatch.into());
            };
            let (mem, receipt) = prepared_memory_commits.remove(&oid.raw()).ok_or(ConsolidationGenerationMismatch)?;
            if cycle_id == 0 || receipt.identity.organism_id_raw != oid.raw() || receipt.identity.cycle_id != cycle_id {
                return Err(ConsolidationGenerationMismatch.into());
            }
            memory_commits.push((*oid, mem, receipt));
        }
        if let Err(error) = self.promote_durable_completed_sleep_batch(&completed_promotions) {
            self.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
            return Err(error);
        }
        self.post_irreversible_gpu_commit_fail_stop_armed |= !completed_promotions.is_empty();
        for (oid, mem, receipt) in memory_commits {
            let prev = self.memories.insert(oid.raw(), mem);
            debug_assert!(prev.is_some());
            self.last_memory_compaction_receipts.push(receipt);
            if self.restored_replay_patches.iter().any(|p| p.header().organism_id == oid) {
                std::sync::Arc::make_mut(&mut self.restored_replay_patches).retain(|p| p.header().organism_id != oid);
            }
        }
        bump(&mut self.performance_metrics.sleep_promotion_wall_ns, sleep_promo_t0.map_or(0, elapsed_ns));

        let awake_summaries = if batch.is_empty() {
            #[cfg(feature = "bevy-app")]
            drop(inference);
            self.record_gpu_tick_metrics(&[])?;
            Vec::new()
        } else {
            let rows_t0 = measure.then(Instant::now);
            let memory_inputs = batch
                .iter()
                .map(|(p, upload)| {
                    if audited_cognition {
                        GpuClosedLoopMemoryTickInput::try_new(p.handle, &p.frame, upload)
                    } else {
                        GpuClosedLoopMemoryTickInput::try_new_runtime(p.handle, &p.frame, upload)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| GameAppShellError::frontend(format!("neural input preparation failed: {e}")))?;
            bump(&mut self.performance_metrics.neural_input_rows_wall_ns, rows_t0.map_or(0, elapsed_ns));
            let val_t0 = measure.then(Instant::now);
            let memory_batch = GpuClosedLoopMemoryBatchInput::try_new(memory_inputs)?;
            bump(&mut self.performance_metrics.neural_input_batch_validation_wall_ns, val_t0.map_or(0, elapsed_ns));
            let inference_rows = u64::try_from(batch.len()).unwrap_or(u64::MAX);
            let inf_t0 = measure.then(Instant::now);
            let submit_before = measure.then(|| self.backend.inference_submit_wall_ns());
            #[cfg(not(feature = "hot-weight-workbench"))]
            let gpu_ticks = self
                .backend
                .tick_memory_batch(&memory_batch)
                .map_err(|e| GameAppShellError::frontend(format!("neural execution failed: {e}")))?;
            #[cfg(feature = "hot-weight-workbench")]
            let gpu_ticks = if let Some(sampling) = self.training.sampling {
                let count = u32::try_from(batch.len()).map_err(|_| InvalidDecisionEvidence)?;
                let next_counter = sampling.counter.checked_add(count).ok_or(InvalidDecisionEvidence)?;
                let configs: Vec<_> = (0..batch.len())
                    .map(|i| alife_gpu_backend::GpuTrainingSamplingConfig {
                        counter: sampling.counter + i as u32,
                        ..sampling
                    })
                    .collect();
                self.training.sampling.as_mut().expect("training enabled").counter = next_counter;
                self.backend.tick_memory_batch_training(&memory_batch, &configs)?
            } else {
                self.backend.tick_memory_batch(&memory_batch)?
            };
            #[cfg(feature = "bevy-app")]
            drop(inference);
            self.performance_metrics.inference_batches = self.performance_metrics.inference_batches.saturating_add(1);
            bump(&mut self.performance_metrics.inference_rows, inference_rows);
            bump(&mut self.performance_metrics.inference_transaction_wall_ns, inf_t0.map_or(0, elapsed_ns));
            if let Some(before) = submit_before {
                let elapsed = self.backend.inference_submit_wall_ns().saturating_sub(before);
                bump(&mut self.performance_metrics.inference_submit_wall_ns, elapsed);
            }
            bail_if!(gpu_ticks.len() != batch.len(), InvalidDecisionEvidence.into());
            self.record_gpu_tick_metrics(&gpu_ticks)?;
            let rows = batch.into_iter().zip(gpu_ticks).map(|((frame, _), tick)| (frame, tick));
            self.process_selection_batch(rows)
                .map_err(|e| GameAppShellError::frontend(format!("selected action processing failed: {e}")))?
        };
        for s in awake_summaries {
            summaries_by_organism.insert(s.organism_id.raw(), s);
        }
        bail_if!(summaries_by_organism.len() != self.handles.len(), InvalidDecisionEvidence.into());

        let auth_t = advance_and_synchronize_authority(
            &mut self.world,
            &mut self.residents,
            tick_after,
            &scheduled_body_events,
            &sleeping_body_contacts,
            measure,
        )?;
        if measure {
            bump(&mut self.performance_metrics.world_authority_advance_wall_ns, auth_t.world_advance_ns);
            bump(&mut self.performance_metrics.world_ecology_wall_ns, auth_t.ecology_ns);
            bump(&mut self.performance_metrics.resident_synchronize_wall_ns, auth_t.resident_synchronize_ns);
        }

        let passive_t0 = measure.then(Instant::now);
        self.observe_passive_tick(tick_before, tick_after)?;
        bump(&mut self.performance_metrics.passive_observation_wall_ns, passive_t0.map_or(0, elapsed_ns));

        let rec_t0 = measure.then(Instant::now);
        self.reconcile_population()?;
        summaries_by_organism.retain(|raw, _| self.handles.contains_key(raw));
        sleep_journal_entries.retain(|e| self.handles.contains_key(&e.organism_id.raw()));
        bump(&mut self.performance_metrics.population_reconcile_wall_ns, rec_t0.map_or(0, elapsed_ns));

        self.finish_tick_sleep_persistence(
            persist_exact_sleep_boundary,
            sleep_journal_entries,
            sleep_journal_neural_authority_updates,
            journaled_recovery_edges,
            measure,
        )?;
        Ok(summaries_by_organism.into_values().collect())
    }

    fn finish_tick_sleep_persistence(
        &mut self,
        persist_exact_sleep_boundary: bool,
        sleep_journal_entries: Vec<GpuSleepTransactionJournalEntryV2>,
        mut sleep_journal_neural_authority_updates: BTreeMap<u64, SleepJournalNeuralAuthority>,
        mut journaled_recovery_edges: Vec<u64>,
        measure: bool,
    ) -> crate::AppResult<()> {
        if persist_exact_sleep_boundary {
            let sp_t0 = measure.then(Instant::now);
            self.request_exact_population_checkpoint()?;
            if self.exact_checkpoint_accepts_journal_entries() && !sleep_journal_entries.is_empty() {
                self.queue_exact_checkpoint_journal_entries(sleep_journal_entries)?;
                journaled_recovery_edges.clear();
            } else if !sleep_journal_entries.is_empty() {
                self.enqueue_sleep_journal_publication(
                    sleep_journal_entries,
                    sleep_journal_neural_authority_updates,
                    measure,
                )?;
            }
            bump(&mut self.performance_metrics.sleep_persistence_wall_ns, sp_t0.map_or(0, elapsed_ns));
        } else if !sleep_journal_entries.is_empty() {
            if self.exact_checkpoint_accepts_journal_entries() {
                self.queue_exact_checkpoint_journal_entries(sleep_journal_entries)?;
                return Ok(());
            }
            let sp_t0 = measure.then(Instant::now);
            let durability = self.checkpoint_durability.take();
            let val = (|| -> crate::AppResult<()> {
                for entry in &sleep_journal_entries {
                    let raw = entry.organism_id.raw();
                    if sleep_journal_neural_authority_updates.contains_key(&raw)
                        || self.sleep_journal_neural_authorities.contains_key(&raw)
                    {
                        continue;
                    }
                    let d = durability.as_ref().ok_or(ContractError::MissingPhaseData)?;
                    let handle = *self.handles.get(&raw).ok_or(BrainOwnershipMismatch)?;
                    let res = self.residents.get(&raw).ok_or(BrainOwnershipMismatch)?;
                    let exact_base = d
                        .published
                        .save
                        .creatures
                        .iter()
                        .find(|c| c.organism_id == entry.organism_id)
                        .and_then(|c| c.gpu_brain.as_ref())
                        .ok_or(ConsolidationGenerationMismatch)?;
                    d.store.validate_compact_neural_reuse(
                        &mut self.backend,
                        &d.published.save.assets,
                        exact_base,
                        handle,
                        &res.phenotype,
                    )?;
                    sleep_journal_neural_authority_updates
                        .insert(raw, capture_sleep_journal_neural_authority(&mut self.backend, handle)?);
                }
                Ok(())
            })();
            self.checkpoint_durability = durability;
            val?;
            self.performance_metrics.sleep_persistence_calls =
                self.performance_metrics.sleep_persistence_calls.saturating_add(1);
            self.enqueue_sleep_journal_publication(
                sleep_journal_entries,
                sleep_journal_neural_authority_updates,
                measure,
            )?;
            bump(&mut self.performance_metrics.sleep_persistence_wall_ns, sp_t0.map_or(0, elapsed_ns));
        }
        for raw in journaled_recovery_edges {
            self.pending_recovery_sleep_edges.remove(&raw);
        }
        Ok(())
    }

    fn enqueue_sleep_journal_publication(
        &mut self,
        entries: Vec<GpuSleepTransactionJournalEntryV2>,
        authority_updates: BTreeMap<u64, SleepJournalNeuralAuthority>,
        measure: bool,
    ) -> crate::AppResult<()> {
        self.sleep_journal_neural_authorities.extend(authority_updates);
        let enq_t0 = measure.then(Instant::now);
        self.start_sleep_journal_publication(entries)?;
        bump(&mut self.performance_metrics.sleep_journal_update_thread_enqueue_wall_ns, enq_t0.map_or(0, elapsed_ns));
        Ok(())
    }

    fn capture_cpu_slot(&mut self, row: &CapturedLivePreparation) -> ContractResult<alife_gpu_backend::GpuBrainSlot> {
        let draft = &row.input.canonical.draft;
        self.backend.memory_context_slot(row.handle, draft.organism_id(), draft.sensor_profile())
    }

    fn cpu_job<'a>(
        &'a self,
        row: &'a CapturedLivePreparation,
        slot: &'a Result<alife_gpu_backend::GpuBrainSlot, ContractError>,
    ) -> CpuPreparationJob<'a> {
        let raw = row.input.canonical.draft.organism_id().raw();
        CpuPreparationJob {
            input: &row.input,
            slot: slot.as_ref().ok(),
            memory: self.memories.get(&raw),
            topology: self.topologies.get(&raw).map(std::sync::Arc::as_ref),
            predictor: self.residents.get(&raw).map(|res| &res.predictor),
        }
    }
}

fn readmit_preparation(
    runtime: &mut GpuLiveBrainRuntime,
    row: &CapturedLivePreparation,
    slot: Result<alife_gpu_backend::GpuBrainSlot, ContractError>,
    outcome: &mut CpuPreparationOutcome,
) {
    match (slot, &outcome.result) {
        (Err(error), _) if outcome.stage == "GPU memory upload" => outcome.result = Err(error),
        (Ok(slot), Ok(prepared)) => {
            let live = runtime.backend.memory_context_slot(
                row.handle,
                prepared.frame.organism_id(),
                prepared.frame.sensor_profile(),
            );
            if let Err(error) = live.and_then(|l| if l == slot { Ok(()) } else { Err(BrainOwnershipMismatch) }) {
                outcome.stage = "GPU memory re-admission";
                outcome.result = Err(error);
            }
        }
        _ => {}
    }
}

struct CpuPreparationCollection<'a> {
    batch: &'a mut Vec<InferenceRow>,
    summaries: &'a mut BTreeMap<u64, LiveBrainTickSummary>,
    tick_before: Tick,
    tick_after: Tick,
    timing: &'a mut cpu_preparation::CpuPreparationTiming,
    measure: bool,
}

impl CpuPreparationCollection<'_> {
    fn record_failure(&mut self, runtime: &mut GpuLiveBrainRuntime, raw: u64, stage: &str, error: ContractError) {
        if std::env::var_os("ALIFE_FOUNDATION_PROFILE").is_some() {
            eprintln!("foundation perception preparation failed at {:?} in {stage}: {error:?}", self.tick_before);
        }
        self.summaries.insert(
            raw,
            GpuLiveBrainRuntime::preparation_failure_summary(
                OrganismId(raw),
                self.tick_before,
                self.tick_after,
                runtime.sealed_patch_count,
            ),
        );
    }
}

fn collect_preparation(
    runtime: &mut GpuLiveBrainRuntime,
    captured: CapturedLivePreparation,
    outcome: CpuPreparationOutcome,
    col: &mut CpuPreparationCollection<'_>,
) -> ContractResult<()> {
    let raw = captured.input.canonical.draft.organism_id().raw();
    if outcome.result.is_ok() {
        if let Some(cache) = outcome.approximate_cache {
            runtime.residents.get_mut(&raw).ok_or(BrainOwnershipMismatch)?.approximate_cache = cache;
        }
    }
    if let Some(hysteresis) = outcome.hysteresis {
        runtime.residents.get_mut(&raw).ok_or(BrainOwnershipMismatch)?.attention_hysteresis = hysteresis;
    }
    if col.measure {
        col.timing.accumulate(&outcome.timing);
    }
    match outcome.result {
        Ok(p) => col.batch.push((
            PreparedGpuBrainFrame {
                handle: captured.handle,
                world_entity_id: captured.world_entity_id,
                frame: p.frame,
                memory_recall: p.memory_recall,
                neural_receptors: captured.input.canonical.neural_receptors,
                receptor_effects: captured.input.canonical.receptor_effects,
            },
            p.memory_upload,
        )),
        Err(error) => col.record_failure(runtime, raw, outcome.stage, error),
    }
    Ok(())
}
