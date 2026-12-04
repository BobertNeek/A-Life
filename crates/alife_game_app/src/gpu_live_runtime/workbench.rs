//! Shares the awake world authority and canonical cognition preparation with
//! the live runtime while keeping independent room state out of production.
use super::*;
use alife_gpu_backend::{
    GpuTrainingSamplingConfig, GpuTypedCutSnapshot, PreselectedGpuAdapter, WorkbenchOutcomeBinding,
    WorkbenchPlasticity, WorkbenchPressureControl, WorkbenchTickInput,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone)]
pub(crate) struct WorkbenchRoom {
    pub world: HeadlessWorld,
    pub actor: OrganismId,
    pub sampling: GpuTrainingSamplingConfig,
    sensor_profile: SensorProfile,
    residents: BTreeMap<u64, ResidentCognition>,
    memory: MemorySidecarState,
    topology: TopologySidecar,
    pub private_prior_resume: Option<Vec<u8>>,
    pub biochemical_atp: bool,
}

pub(crate) struct DecisionEvidenceRow {
    pub tick: u64,
    pub behavior: alife_gpu_backend::GpuTrainingRolloutReceipt,
    pub candidates: Vec<alife_core::ActionCandidate>,
    pub patch: ExperiencePatch,
    pub activation: Option<alife_gpu_backend::WorkbenchActivation>,
    pub brain_atp_q16: u32,
    pub microsteps: u8,
}

impl GpuLiveBrainRuntime {
    pub(crate) fn restore_workbench_audited_continuous_wake(
        backend: GpuClosedLoopBackend,
        directory: &Path,
        sampling: GpuTrainingSamplingConfig,
    ) -> Result<Self> {
        let save_path = directory.join("world.json");
        let asset_root = directory.join("world-assets");
        let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root)?;
        let journal = durable.load_sleep_transaction_journal(&loaded)?;
        let save = &loaded.save;
        validate_workbench_save_envelope(save, save.deterministic_seed)?;
        if !journal.entries.is_empty() {
            return Err("workbench requires an empty sleep journal".into());
        }
        let world = save.restore_headless_world()?;
        let store = GpuCheckpointAssetStore::new(asset_root)?;
        let checkpoint = save.creatures[0]
            .gpu_brain
            .clone()
            .ok_or("GPU state missing")?;
        let mut options = GpuLiveRuntimeConstructionOptions::causal_acceptance();
        options.training_sampling = Some(sampling);
        options.force_dormant_prior = true;
        options.preserve_disabled_prior_resume = true;
        let mut runtime = Self::restore_with_checkpoint_options(
            backend,
            world,
            save.deterministic_seed,
            BrainScaleTier::Standard2048,
            &store,
            &save.assets,
            &[checkpoint],
            options,
        )?;
        runtime.canonical_save_id = Some(save.save_id.clone());
        runtime.appearances.seed_saved(&save.creatures)?;
        runtime.rebind_durable_checkpoint_boundary(&save_path, store.root(), save)?;
        Ok(runtime)
    }

    pub(crate) fn workbench_import_cut(
        &mut self,
        actor: OrganismId,
    ) -> Result<(WorkbenchRoom, GpuTypedCutSnapshot)> {
        let raw = actor.raw();
        let handle = *self.handles.get(&raw).ok_or("GPU handle missing")?;
        let gpu = self
            .backend
            .capture_portable_typed_cut_from_production(handle, self.world.tick())?;
        let private_prior_resume = self
            .semantic_prior
            .as_ref()
            .map(|prior| prior.snapshot(raw))
            .transpose()?
            .flatten();
        let room = WorkbenchRoom {
            private_prior_resume,
            biochemical_atp: false,
            world: self.world.clone(),
            actor,
            sampling: self.training_sampling.ok_or("training sampler missing")?,
            sensor_profile: self.sensor_profile,
            residents: self.residents.clone(),
            memory: self.memories.get(&raw).ok_or("memory missing")?.clone(),
            topology: self.topologies.get(&raw).ok_or("topology missing")?.clone(),
        };
        Ok((room, gpu))
    }

    #[allow(dead_code)]
    pub(crate) fn verify_workbench_export_topology(
        &self,
        actor: OrganismId,
        phenotype: &alife_core::BrainPhenotype,
        source: &GpuTypedCutSnapshot,
        branches: &alife_core::DendriticBranchSet,
    ) -> Result<()> {
        self.verify_workbench_export_topology_vnext(
            actor,
            phenotype,
            source,
            branches,
            &source.topology.v11_checkpoint.vnext_config,
            &source.topology.v11_checkpoint.vnext_sparse_edges,
        )
    }

    pub(crate) fn verify_workbench_export_topology_vnext(
        &self,
        actor: OrganismId,
        phenotype: &alife_core::BrainPhenotype,
        source: &GpuTypedCutSnapshot,
        branches: &alife_core::DendriticBranchSet,
        vnext_config: &alife_core::VNextNeuralConfig,
        vnext_sparse_edges: &[alife_gpu_backend::GpuV11SparseEdge],
    ) -> Result<()> {
        let handle = *self.handles.get(&actor.raw()).ok_or("GPU handle missing")?;
        self.backend
            .verify_resident_live_topology_against_expected_vnext(
                handle,
                phenotype,
                &source.topology.v11_checkpoint,
                branches,
                vnext_config,
                vnext_sparse_edges,
            )?;
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn set_workbench_export_branches(
        &mut self,
        actor: OrganismId,
        branches: &alife_core::DendriticBranchSet,
    ) -> Result<()> {
        self.set_workbench_export_vnext(actor, branches, None, None)
    }

    pub(crate) fn set_workbench_export_vnext(
        &mut self,
        actor: OrganismId,
        branches: &alife_core::DendriticBranchSet,
        vnext_config: Option<&alife_core::VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[alife_gpu_backend::GpuV11SparseEdge]>,
    ) -> Result<()> {
        let handle = *self.handles.get(&actor.raw()).ok_or("GPU handle missing")?;
        self.backend
            .set_v11_vnext_for_workbench_export(handle, branches, vnext_config, vnext_sparse_edges)?;
        Ok(())
    }

    pub(crate) fn step_workbench_cold_verify(
        &mut self,
        pressure: WorkbenchPressureControl,
    ) -> Result<DecisionEvidenceRow> {
        self.backend
            .set_controlled_pressure_for_workbench_parity(Some(pressure));
        self.tick()?;
        let mut steps = self.take_foundation_training_steps();
        if steps.len() != 1 {
            return Err("cold verification did not execute exactly one decision".into());
        }
        let step = steps.pop().expect("one decision checked");
        let [work] = self.last_activity_work_receipts() else {
            return Err("cold verification requires a single native work receipt".into());
        };
        if work.tick != step.frame.tick().raw() {
            return Err("cold verification work tick differs from the decision".into());
        }
        Ok(DecisionEvidenceRow {
            tick: step.frame.tick().raw(),
            brain_atp_q16: work.atp_before_q16,
            microsteps: u8::try_from(work.counters.microsteps)?,
            candidates: step.frame.candidates().to_vec(),
            behavior: step.behavior,
            patch: step.patch,
            activation: None,
        })
    }
}

pub(crate) fn validate_workbench_save_envelope(save: &PortableSaveFile, seed: u64) -> Result<()> {
    if save.creatures.len() != 1
        || save.deterministic_seed != seed
        || save.config.deterministic_seed != seed
        || save.config.brain_class != BrainScaleTier::Standard2048
        || save.config.brain_policy.policy != alife_core::PolicyBackend::NeuralClosedLoopGpu
    {
        return Err("workbench requires a single saved N2048 GPU life with matching seed".into());
    }
    let creature = &save.creatures[0];
    let brain = creature
        .gpu_brain
        .as_ref()
        .ok_or("saved GPU brain missing")?;
    if creature.brain_class != BrainScaleTier::Standard2048
        || brain.sleep.phase != SleepPhase::Awake
        || brain.sleep.consolidation != ConsolidationState::None
        || brain.live_structural_topology.is_none()
        || brain.exact_cognitive_state.is_none()
        || brain.pending_eligibility.is_some()
        || brain.pending_experience_transaction.is_some()
        || brain.memory.retained_learning.is_some()
    {
        return Err("workbench requires an awake, quiescent v6 GPU checkpoint".into());
    }
    if brain.learning_transaction_generation == u64::MAX
        || brain.active_weight_generation == u64::MAX
        || brain.throttle_replay.next_sequence_cursor == u64::MAX
        || save.world.tick.raw() == u64::MAX
        || brain
            .throttle_replay
            .last_world_atp_tick
            .is_some_and(|last| {
                last != save.world.tick.raw() && last.checked_add(1) != Some(save.world.tick.raw())
            })
    {
        return Err(
            "saved cognition has no first-tick counter headroom or has a stale ATP cursor".into(),
        );
    }
    Ok(())
}

impl WorkbenchRoom {
    pub fn alive(&self) -> bool {
        self.world
            .organism_registry()
            .get(self.actor)
            .is_some_and(|record| record.lifecycle().is_alive())
    }

    pub fn install_policy(
        &mut self,
        inputs: &PhenotypeCompilerInputs,
        phenotype: &alife_core::BrainPhenotype,
    ) -> Result<()> {
        let resident = self
            .residents
            .get_mut(&self.actor.raw())
            .ok_or("resident missing")?;
        if resident.compiler_inputs.as_ref() != inputs {
            resident.compiler_inputs = std::sync::Arc::new(inputs.clone());
            resident.phenotype = std::sync::Arc::new(phenotype.clone());
            resident.neural_receptors = ResidentNeuralReceptors::compile(phenotype)?;
            resident.approximate_cache = Default::default();
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        backend: &mut GpuClosedLoopBackend,
        handle: GpuBrainHandle,
    ) -> Result<PreparedGpuBrainFrame> {
        let tick = self.world.tick();
        let record = self
            .world
            .organism_registry()
            .get(self.actor)
            .ok_or("actor missing")?;
        let world_entity_id = record.world_entity_id();
        let resident = self
            .residents
            .get_mut(&self.actor.raw())
            .ok_or("resident missing")?;
        synchronize_resident_from_record(resident, record, tick)?;
        let parameters = resident.compiler_inputs.genome().plasticity_parameters();
        if self.biochemical_atp {
            backend.prepare_workbench_biochemical_tick(
                handle,
                tick,
                &resident.development,
                parameters,
                record.biochemistry().homeostasis.drives.brain_atp,
            )?;
        } else {
            backend.prepare_workbench_world_tick(
                handle,
                tick,
                &resident.development,
                parameters,
            )?;
        }
        let neural_receptors = record
            .biochemistry()
            .neural_receptor_frame(record.phenotype())?;
        let receptor_effects = resident
            .neural_receptors
            .effects_for(&resident.phenotype, &neural_receptors)?;
        let index = self.world.build_perception_batch_index()?;
        let (draft, candidate_binding) = self.world.perception_frame_draft_indexed_with_bindings(
            self.actor,
            tick,
            self.sensor_profile,
            resident.homeostasis,
            &index,
        )?;
        let captured = cpu_preparation::CapturedCpuPreparation {
            forecast_enabled: true,
            lookahead_enabled: false,
            alias_evidence: alife_runtime::canonical_preparation::bound_alias_evidence(&draft, &resident.language_grounding),
            approximate_cache: None,
            draft,
            candidate_binding,
            sequence_id: ExperienceSequenceId(resident.next_sequence),
            homeostasis: resident.homeostasis,
            hysteresis: resident.attention_hysteresis,
            policy: attention_selection_policy_for(&resident.phenotype),
            neural_receptors,
            receptor_effects,
        };
        let slot = backend.memory_context_slot(handle, self.actor, self.sensor_profile)?;
        let mut prepared = prepare_cpu_rows(
            &[CpuPreparationJob {
                input: &captured,
                slot: Some(&slot),
                memory: Some(&self.memory),
                topology: Some(&self.topology),
                predictor: Some(&resident.predictor),
            }],
            1,
            false,
        )?;
        let outcome = prepared.pop().ok_or("CPU preparation returned no row")?;
        let row = outcome.result?;
        if let Some(hysteresis) = outcome.hysteresis {
            resident.attention_hysteresis = hysteresis;
        }
        Ok(PreparedGpuBrainFrame {
            handle,
            world_entity_id,
            frame: row.frame,
            memory_recall: row.memory_recall,
            memory_upload: row.memory_upload,
            neural_receptors: captured.neural_receptors,
            receptor_effects: captured.receptor_effects,
        })
    }

    fn seal(
        &mut self,
        backend: &GpuClosedLoopBackend,
        prepared: PreparedGpuBrainFrame,
        tick: GpuClosedLoopTick,
        token: &alife_gpu_backend::WorkbenchRowToken,
    ) -> Result<DecisionEvidenceRow> {
        let behavior = tick
            .training_rollout
            .clone()
            .ok_or("GPU sampler evidence missing")?;
        let candidates = prepared.frame.candidates().to_vec();
        let brain_atp_q16 = tick.pressure.brain_atp_fraction_q16;
        let microsteps = tick.throttle.microsteps;
        let row = GpuLiveBrainRuntime::prepare_selection_core(
            &self.residents,
            backend.hardware_receipt().generation,
            prepared,
            tick,
        )?;
        let tick = row.frame.tick().raw();
        let sealed = seal_prepared_selection_core(
            &mut self.world,
            &mut self.residents,
            0,
            GpuLiveRuntimeConstructionOptions::causal_acceptance().cognitive_work_cost_policy,
            false,
            WorldMutationRollback::EnclosingStagedTick,
            PreparedSealInput {
                organism_id: self.actor,
                world_entity_id: row.world_entity_id,
                frame: row.frame,
                memory: row.memory_recall.receipt().clone(),
                social_recognition: row.memory_recall.recognized_social_emission(),
                sequence_id: row.sequence_id,
                outcome_tick: row.outcome_tick,
                cognitive_context: row
                    .memory_recall
                    .cognitive_context()
                    .cloned()
                    .ok_or("cognitive context missing")?,
                work: row.work,
                v11_work: row.v11_work,
                pre_action: row.pre_action,
                decision: row.decision.with_workbench_row_seal(token.row_seal()),
                motor_bundle: row.motor_bundle,
                frozen_prediction: row.frozen_prediction,
            },
        )?;
        Ok(DecisionEvidenceRow {
            tick,
            behavior,
            candidates,
            patch: sealed.patch,
            activation: None,
            brain_atp_q16,
            microsteps,
        })
    }

    fn finish(
        &mut self,
        patch: &ExperiencePatch,
        receipt: alife_gpu_backend::GpuAuthorityReceiptV1,
        throttled: bool,
    ) -> Result<()> {
        let tick = patch.outcome().outcome_tick;
        self.memory.observe_sealed_patch(patch)?;
        self.topology.observe_sealed_patch(patch);
        self.topology.advance_lifecycle(tick)?;
        let mut authority = CanonicalDigestBuilder::new(b"alife.live-brain-authority.v4");
        for word in receipt
            .receipt_digest()
            .into_iter()
            .chain(self.topology.diagnostics().canonical_digest)
        {
            authority.write_u64(word);
        }
        let mut record = self
            .world
            .organism_registry()
            .get(self.actor)
            .cloned()
            .ok_or("actor missing")?;
        record.seal_cognitive_subsystems(
            tick,
            authority.finish256(),
            self.memory.compaction_checkpoint().active_digest,
        )?;
        self.world.replace_organism_record_exact(record)?;
        advance_and_synchronize_authority(
            &mut self.world,
            &mut self.residents,
            tick,
            &BTreeMap::new(),
            &BTreeSet::new(),
        )?;
        let resident = self
            .residents
            .get_mut(&self.actor.raw())
            .ok_or("resident missing")?;
        let displacement = patch.outcome().physical.displacement;
        let distance = (displacement.x * displacement.x
            + displacement.y * displacement.y
            + displacement.z * displacement.z)
            .sqrt()
            .clamp(0.0, 1.0);
        resident.life_statistics.observe_sealed_patch(patch)?;
        resident
            .life_statistics
            .observe(PassiveLifeEvent::SurvivalTick {
                tick,
                regime: EnvironmentalRegime::Unknown,
                energy_q16: unit_f32_to_q16(resident.homeostasis.drives.brain_atp),
                movement_distance_q16: unit_f32_to_q16(distance),
                gpu_dispatched: true,
                gpu_throttled: throttled,
            })?;
        Ok(())
    }

    fn parity_sidecars(
        &self,
    ) -> Result<(
        alife_core::PortableMemoryBankAssetV2,
        alife_core::PortableTopologySidecarAssetV1,
    )> {
        let mut memory = self.memory.export_active_bank()?;
        memory.active_bank_digest = [0; 4];
        memory.canonical_digest = [0; 4];
        for record in &mut memory.records {
            record.canonical_digest = [0; 4];
        }
        let mut topology = self.topology.export_portable()?;
        topology.map_digest = [0; 4];
        topology.canonical_digest = [0; 4];
        topology.last_observed_key_digest = [0; 4];
        Ok((memory, topology))
    }
}

pub(crate) fn tick_rooms(
    backend: &mut GpuClosedLoopBackend,
    rooms: &mut [&mut WorkbenchRoom],
    handles: &[GpuBrainHandle],
    revision: u64,
    pressure: WorkbenchPressureControl,
    plasticity: WorkbenchPlasticity,
    capture_activations: bool,
) -> Result<Vec<DecisionEvidenceRow>> {
    if rooms.is_empty() || rooms.len() != handles.len() {
        return Err("invalid workbench wave".into());
    }
    let prepared = rooms
        .iter_mut()
        .zip(handles)
        .map(|(room, &handle)| room.prepare(backend, handle))
        .collect::<Result<Vec<_>>>()?;
    let inputs = rooms
        .iter()
        .zip(&prepared)
        .enumerate()
        .map(|(index, (room, frame))| {
            Ok(WorkbenchTickInput {
                tick_input: GpuClosedLoopMemoryTickInput::try_new(
                    frame.handle,
                    &frame.frame,
                    &frame.memory_upload,
                )?,
                neural_receptors: &frame.neural_receptors,
                sampling: room.sampling,
                room_index: index,
                eval_revision: revision,
                expected_sequence_id: ExperienceSequenceId(
                    room.residents[&room.actor.raw()].next_sequence,
                ),
                expected_outcome_tick: Tick(
                    frame
                        .frame
                        .tick()
                        .raw()
                        .checked_add(1)
                        .ok_or(ScaffoldContractError::NonMonotonicTick)?,
                ),
            })
        })
        .collect::<std::result::Result<Vec<_>, ScaffoldContractError>>()?;
    let ticks = backend.tick_workbench_batch(&inputs, pressure)?;
    let activations = if capture_activations {
        backend.capture_slot_activations_batch(
            &ticks.iter().map(|(_, token)| token).collect::<Vec<_>>(),
        )?
    } else {
        Vec::new()
    };
    let mut bound: Vec<WorkbenchOutcomeBinding> = Vec::with_capacity(rooms.len());
    let mut evidence = Vec::with_capacity(rooms.len());
    let mut throttled = Vec::with_capacity(rooms.len());
    for (index, (((room, frame), &handle), (tick, token))) in rooms
        .iter_mut()
        .zip(prepared)
        .zip(handles)
        .zip(ticks)
        .enumerate()
    {
        if token.handle() != handle
            || token.room_index() != index
            || token.eval_revision() != revision
        {
            return Err("inference row identity changed".into());
        }
        room.sampling.counter = room
            .sampling
            .counter
            .checked_add(1)
            .ok_or("sampler exhausted")?;
        throttled.push(
            tick.work.counters.microsteps
                < u32::from(
                    room.residents[&room.actor.raw()]
                        .phenotype
                        .microstep_count(),
                ),
        );
        let row = room.seal(backend, frame, tick, &token)?;
        if matches!(plasticity, WorkbenchPlasticity::Active) {
            let record = room
                .world
                .organism_registry()
                .get(room.actor)
                .ok_or("actor missing")?;
            let development = learning_development_at(record, row.patch.outcome().outcome_tick)?;
            let resident = &room.residents[&room.actor.raw()];
            backend.bind_workbench_learning_development(
                handle,
                &development,
                resident.compiler_inputs.genome().plasticity_parameters(),
            )?;
        }
        bound.push(backend.bind_workbench_sealed_outcome(
            token,
            index,
            handle,
            row.patch.clone(),
        )?);
        evidence.push(row);
    }
    for (row, activation) in evidence.iter_mut().zip(activations) {
        row.activation = Some(activation);
    }
    let receipts = backend.apply_workbench_outcome_batch(bound, plasticity)?;
    for (((room, row), receipt), throttled) in
        rooms.iter_mut().zip(&evidence).zip(receipts).zip(throttled)
    {
        room.finish(&row.patch, receipt, throttled)?;
    }
    Ok(evidence)
}

pub(crate) fn preflight_workbench_restore(
    store: &GpuCheckpointAssetStore,
    save: &PortableSaveFile,
    brain: &GpuBrainSaveState,
    adapter: &PreselectedGpuAdapter,
    expected_sampling: GpuTrainingSamplingConfig,
) -> Result<()> {
    let profile = alife_gpu_backend::GpuRuntimeProfile::production_v1();
    let provenance = alife_runtime::backend_provenance_from_receipt_and_budget(
        adapter.hardware_preview(),
        adapter.runtime_budget(),
        &BrainCapacityClass::n2048(),
    )?;
    let checked = store.validate_portable_restore_closure_device_free(
        &save.assets,
        brain,
        &provenance,
        &profile,
        &alife_core::BrainActivityPolicyV1::production_v1(),
    )?;
    let sampling = checked
        .exact
        .private_training_sampling
        .as_ref()
        .ok_or("saved private sampler missing")?;
    if live_policy::decode_sampling(sampling)? != expected_sampling {
        return Err("saved private sampler differs from training authority".into());
    }
    let mut world = save.restore_headless_world()?;
    let record = world
        .organism_registry()
        .get(brain.organism_id)
        .ok_or("saved organism missing")?;
    if !record.lifecycle().is_alive() {
        return Err("workbench requires a living organism".into());
    }
    let authority = restore_resident_authority_from_record(
        record,
        brain.organism_id,
        record.world_entity_id(),
        world.tick(),
        BrainScaleTier::Standard2048,
        brain.sensor_profile.profile()?,
        Some(ResidentCheckpointMetadata {
            organism_id: brain.organism_id,
            phenotype_hash: brain.phenotype_hash,
            capacity_class_id: brain.capacity_class_id,
            checkpoint_tick: brain.checkpoint_tick,
            phenotype: &checked.phenotype,
            compiler_inputs: &checked.compiler_inputs,
            legacy_nano512_compatibility_receipt: brain
                .legacy_nano512_compatibility_receipt
                .as_ref(),
        }),
    )?;
    ResidentNeuralReceptors::compile(&authority.phenotype)?;
    GpuSleepScheduler::restore(
        sleep_consolidation_config_for(&checked.phenotype)?,
        checked.exact.sleep_state,
    )?;
    if let Some(bytes) = &checked.exact.private_semantic_prior {
        semantic_prior::RuntimeSemanticPrior::disabled_dormant().restore_life_preserving_disabled(
            brain.organism_id.raw(),
            world.tick().raw(),
            bytes,
        )?;
    }
    world.restore_tracked_object_states(vec![brain.tracked_objects.clone()])?;
    Ok(())
}

impl GpuLiveBrainRuntime {
    pub(crate) fn workbench_pressure(
        &self,
        completed_gpu_time_ns: u64,
    ) -> WorkbenchPressureControl {
        WorkbenchPressureControl {
            completed_gpu_time_ns,
            logical_heap_used_bytes: self.backend.admission_receipt().logical_committed_bytes,
            logical_heap_capacity_bytes: self
                .backend
                .runtime_budget()
                .logical_neural_heap_budget_bytes,
        }
    }

    pub(crate) fn set_stage_gpu_time(&mut self, time_ns: u64) {
        let pressure = self.workbench_pressure(time_ns);
        self.backend
            .set_controlled_pressure_for_workbench_parity(Some(pressure));
    }
}

impl WorkbenchRoom {
    pub(crate) fn has_heard_tokens(&self) -> Result<bool> {
        let resident = self
            .residents
            .get(&self.actor.raw())
            .ok_or("saved resident missing")?;
        let mut world = self.world.clone();
        let index = world.build_perception_batch_index()?;
        let draft = world.perception_frame_draft_indexed(
            self.actor,
            world.tick(),
            self.sensor_profile,
            resident.homeostasis,
            &index,
        )?;
        Ok(draft
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .any(Option::is_some))
    }

    pub(crate) fn parity_differences(&self, other: &Self) -> Result<Vec<&'static str>> {
        let actor = |room: &WorkbenchRoom| {
            room.world
                .organism_registry()
                .get(room.actor)
                .map(|record| {
                    let biology = record.biochemistry();
                    (biology.body, biology.homeostasis)
                })
        };
        let speech = |room: &WorkbenchRoom| {
            room.world
                .audible_utterances()
                .into_iter()
                .filter(|u| u.source_kind == UtteranceSourceKind::Creature)
                .map(|u| u.tokens)
                .collect::<Vec<_>>()
        };
        let poses = |room: &WorkbenchRoom| {
            room.world
                .object_snapshots()
                .into_iter()
                .map(|object| {
                    let pose = [
                        object.position.x,
                        object.position.y,
                        object.position.z,
                        object.body_yaw,
                        object.head_yaw,
                    ]
                    .map(f32::to_bits);
                    (object.id, pose, object.carried_by, object.consumed)
                })
                .collect::<Vec<_>>()
        };
        let (memory, topology) = self.parity_sidecars()?;
        let (other_memory, other_topology) = other.parity_sidecars()?;
        Ok([
            (self.alive() == other.alive(), "survival"),
            (self.world.tick() == other.world.tick(), "world tick"),
            (poses(self) == poses(other), "world poses and ownership"),
            (
                serde_json::to_vec(&actor(self))? == serde_json::to_vec(&actor(other))?,
                "biochemistry",
            ),
            (speech(self) == speech(other), "creature speech"),
            (
                self.private_prior_resume == other.private_prior_resume,
                "suspended semantic prior",
            ),
            (memory == other_memory, "memory"),
            (topology == other_topology, "topology"),
        ]
        .into_iter()
        .filter_map(|(matches, field)| (!matches).then_some(field))
        .collect())
    }
}

impl DecisionEvidenceRow {
    pub(crate) fn parity_differences(&self, other: &Self) -> Vec<&'static str> {
        let identities = |row: &Self| {
            row.candidates
                .iter()
                .map(|c| (c.action_id, c.kind, c.family, c.target.entity))
                .collect::<Vec<_>>()
        };
        [
            (self.tick == other.tick, "decision tick"),
            (
                self.behavior.representative_index == other.behavior.representative_index,
                "representative",
            ),
            (
                self.behavior.motor_indices == other.behavior.motor_indices,
                "motor selections",
            ),
            (
                self.behavior.representative_mask == other.behavior.representative_mask,
                "representative mask",
            ),
            (
                self.behavior.motor_masks == other.behavior.motor_masks,
                "motor masks",
            ),
            (
                alife_core::weights_bits_equal(&self.behavior.logits, &other.behavior.logits),
                "logits",
            ),
            (
                identities(self) == identities(other),
                "candidate identities",
            ),
        ]
        .into_iter()
        .filter_map(|(matches, field)| (!matches).then_some(field))
        .collect()
    }
}

#[cfg(all(test, feature = "gpu-tests"))]
pub(crate) fn produce_workbench_fixture(
    backend: GpuClosedLoopBackend,
    root: &Path,
) -> Result<std::path::PathBuf> {
    use alife_training::{
        AdamWConfig, CheckpointSeedsV1, CurrentTrainingCheckpointV1, FoundationTrainerCheckpoint,
        FoundationTrainingBackendV1, FoundationTrainingHandoffV1, PpoValueHeadCheckpoint,
        SameIndividualProgressV1, StageTrainableMask,
    };
    let (plan, _) = live_policy::tests::transition_fixture();
    let seed = 0x2048_0F03;
    let mut config = alife_world::CanonicalNewGameConfig::phase3(seed, 1)?;
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = SensorProfile::GroundedObjectSlotsV1;
    let mut game = alife_world::create_canonical_new_game_with_n2048_candidate(
        &config,
        plan.compiler_inputs.n2048_candidate_asset().unwrap(),
    )?;
    crate::foundation_training::ground_foundation_training_world(&mut game.world)?;
    let actor = plan.organism_id;
    let mut options = GpuLiveRuntimeConstructionOptions::causal_acceptance();
    options.force_dormant_prior = true;
    options.preserve_disabled_prior_resume = true;
    options.training_sampling = Some(GpuTrainingSamplingConfig {
        seed: 419,
        counter: 3,
        temperature: 0.75,
        demonstrator: None,
    });
    let mut runtime = GpuLiveBrainRuntime::new_profiled_with_parameters_and_archive(
        backend,
        game.world,
        seed,
        config.brain_class,
        config.sensor_profile,
        options,
        None,
    )?;
    let mut runtime_config = RuntimeConfig::deterministic_default(seed, config.brain_class);
    runtime_config.features.gpu_backend_enabled = true;
    let base = PortableSaveFile::from_headless_world(
        "workbench-disposable-fixture",
        runtime.world(),
        runtime_config,
        AssetManifest::empty(),
        game.creatures,
    )?;
    let assets = root.join("world-assets");
    std::fs::create_dir(&assets)?;
    let save_path = root.join("world.json");
    runtime.attach_durable_checkpoint_boundary(&save_path, &assets, base)?;
    let inputs = runtime.live_foundation_compiler_inputs(actor)?.clone();
    let asset = inputs.n2048_candidate_asset().unwrap();
    let transition =
        alife_core::N2048LivePolicyTransition::adopt_existing_policy(&inputs, 7, asset.clone())?;
    let exact = runtime.capture_portable_checkpoint()?;
    GpuDurableSaveManifest::publish_snapshot(&save_path, &assets, &exact)?;
    runtime.rebind_durable_checkpoint_boundary(&save_path, &assets, &exact)?;
    runtime.install_live_foundation_policy(actor, &transition)?;
    for _ in 0..3 {
        runtime.tick()?;
    }
    let tick = runtime.world.tick().raw();
    let sample = runtime.training_sampling.unwrap();
    let exact = runtime.capture_portable_checkpoint()?;
    GpuDurableSaveManifest::publish_snapshot(&save_path, &assets, &exact)?;
    drop(runtime);

    let life = crate::foundation_training_cycle::current::life::capture(root)?;
    let phenotype = transition.previous_phenotype();
    let count = phenotype.synapses().len();
    let actor_head = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: phenotype.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: 3,
        config: AdamWConfig::default(),
        stage_mask: StageTrainableMask::from_synapse_indices(phenotype, &[1])?,
        weights: phenotype
            .synapses()
            .iter()
            .map(|s| s.genetic_weight())
            .collect(),
        first_moment: vec![0.0; count],
        second_moment: vec![0.0; count],
        update_ages: vec![0; count],
    };
    let value = PpoValueHeadCheckpoint {
        feature_count: phenotype.neuron_count(),
        optimizer_step: 3,
        parameters: vec![0.0; (phenotype.neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(7),
    };
    let origin = FoundationTrainingBackendV1::NativeCpu;
    let seeds = CheckpointSeedsV1 {
        historical_freshness: "unknown".into(),
        excluded_ranges: vec![[seed, seed + 1]],
        pending_range: None,
    };
    let base = CurrentTrainingCheckpointV1 {
        schema_version: 1,
        seed,
        founder_seed_base: seed,
        seeds: seeds.clone(),
        handoff: FoundationTrainingHandoffV1::new(
            origin,
            7,
            inputs.clone(),
            actor_head.clone(),
            value.clone(),
        )?,
        life: Some(life.clone()),
        same_individual: None,
        terminal_disposition: None,
        training_attempt_origin: None,
        new_life_origin: None,
    };
    let mut actor_head = actor_head;
    actor_head.phenotype_hash = transition.next_phenotype().phenotype_hash();
    let marked = base.same_individual_successor(
        &base.encode()?,
        FoundationTrainingHandoffV1::new_same_individual(
            origin,
            7,
            transition.next_inputs().clone(),
            actor_head,
            value,
        )?,
        life,
        SameIndividualProgressV1 {
            session_nonce: seed + 1,
            organism_id: actor.raw(),
            session_start_world_tick: tick,
            world_tick: tick,
            trained_rows: 0,
            completed_updates: 0,
            sampling_temperature: sample.temperature,
        },
        seeds,
    )?;
    let path = root.join("fixture.alife-checkpoint");
    std::fs::write(&path, marked.encode()?)?;
    Ok(path)
}
