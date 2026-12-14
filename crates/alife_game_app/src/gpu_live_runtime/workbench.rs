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

pub(crate) struct WorkbenchReplayTickCapture {
    pub encoded_inputs: Vec<f32>,
    pub projection_gain: f32,
    pub local_threshold_shift: f32,
    pub enabled_route_ids: Vec<u16>,
    pub innate_biases: Vec<f32>,
}

pub(crate) struct DecisionEvidenceRow {
    pub tick: u64,
    pub behavior: alife_gpu_backend::GpuTrainingRolloutReceipt,
    pub candidates: Vec<alife_core::ActionCandidate>,
    pub patch: ExperiencePatch,
    pub activation: Option<alife_gpu_backend::WorkbenchActivation>,
    pub replay_capture: Option<WorkbenchReplayTickCapture>,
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
            topology: (**self.topologies.get(&raw).ok_or("topology missing")?).clone(),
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
        self.backend.set_v11_vnext_for_workbench_export(
            handle,
            branches,
            vnext_config,
            vnext_sparse_edges,
        )?;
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
            replay_capture: None,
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

    pub fn install_policy_arc(
        &mut self,
        inputs: &std::sync::Arc<PhenotypeCompilerInputs>,
        phenotype: &std::sync::Arc<alife_core::BrainPhenotype>,
    ) -> Result<()> {
        let resident = self
            .residents
            .get_mut(&self.actor.raw())
            .ok_or("resident missing")?;
        if std::sync::Arc::ptr_eq(&resident.compiler_inputs, inputs) {
            return Ok(());
        }
        if resident.compiler_inputs.as_ref() == inputs.as_ref() {
            resident.compiler_inputs = std::sync::Arc::clone(inputs);
            resident.phenotype = std::sync::Arc::clone(phenotype);
            return Ok(());
        }
        resident.compiler_inputs = std::sync::Arc::clone(inputs);
        resident.phenotype = std::sync::Arc::clone(phenotype);
        resident.neural_receptors = ResidentNeuralReceptors::compile(phenotype)?;
        resident.approximate_cache = Default::default();
        Ok(())
    }

    fn prepare_backend_step(
        &mut self,
        backend: &mut GpuClosedLoopBackend,
        handle: GpuBrainHandle,
    ) -> Result<alife_gpu_backend::GpuBrainSlot> {
        let tick = self.world.tick();
        let record = self
            .world
            .organism_registry()
            .get(self.actor)
            .ok_or("actor missing")?;
        let resident = self
            .residents
            .get_mut(&self.actor.raw())
            .ok_or("resident missing")?;
        let prof = workbench_profile_enabled();
        let tp0 = prof.then(std::time::Instant::now);
        synchronize_resident_from_record(resident, record, tick)?;
        let tp1 = prof.then(std::time::Instant::now);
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
        let slot = backend.memory_context_slot(handle, self.actor, self.sensor_profile)?;
        if let (Some(tp0), Some(tp1)) = (tp0, tp1) {
            let p = &WORKBENCH_PROFILE;
            p.prep_sync_ns.fetch_add(
                tp1.duration_since(tp0).as_nanos() as u64,
                AtomicOrdering::Relaxed,
            );
            p.prep_bio_ns
                .fetch_add(tp1.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
        }
        Ok(slot)
    }

    fn prepare_cpu_step(
        &mut self,
        handle: GpuBrainHandle,
        slot: alife_gpu_backend::GpuBrainSlot,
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
        let prof = workbench_profile_enabled();
        let tp2 = prof.then(std::time::Instant::now);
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
        let tp3 = prof.then(std::time::Instant::now);
        let captured = cpu_preparation::CapturedCpuPreparation {
            forecast_enabled: true,
            lookahead_enabled: false,
            alias_evidence: alife_runtime::canonical_preparation::bound_alias_evidence(
                &draft,
                &resident.language_grounding,
            ),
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
        if let (Some(tp2), Some(tp3)) = (tp2, tp3) {
            let p = &WORKBENCH_PROFILE;
            p.prep_perc_ns.fetch_add(
                tp3.duration_since(tp2).as_nanos() as u64,
                AtomicOrdering::Relaxed,
            );
            p.prep_mem_ns
                .fetch_add(tp3.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
        }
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

    fn seal_with_generation(
        &mut self,
        hw_generation: u64,
        prepared: PreparedGpuBrainFrame,
        tick: GpuClosedLoopTick,
        token: &alife_gpu_backend::WorkbenchRowToken,
        capture_replay: bool,
    ) -> Result<DecisionEvidenceRow> {
        let behavior = tick
            .training_rollout
            .clone()
            .ok_or("GPU sampler evidence missing")?;
        let candidates = prepared.frame.candidates().to_vec();
        let brain_atp_q16 = tick.pressure.brain_atp_fraction_q16;
        let microsteps = tick.throttle.microsteps;
        let replay_capture = if capture_replay {
            let effects = prepared
                .memory_upload
                .neural_receptor_effects()
                .ok_or("neural receptor effects missing for replay capture")?;
            let phenotype = &self.residents[&self.actor.raw()].phenotype;
            let drives = prepared.frame.homeostasis().drives;
            let mut innate_biases = Vec::with_capacity(candidates.len());
            for candidate in &candidates {
                let bias = phenotype
                    .candidate_decoder()
                    .families()
                    .iter()
                    .find(|family| family.family() == candidate.family)
                    .ok_or("candidate decoder family missing for replay capture")?
                    .innate_contribution(drives, candidate.features);
                innate_biases.push(bias);
            }
            Some(WorkbenchReplayTickCapture {
                encoded_inputs: Vec::new(),
                projection_gain: effects.projection_gain,
                local_threshold_shift: effects.local_threshold_shift,
                enabled_route_ids: tick.throttle.enabled_route_ids.clone(),
                innate_biases,
            })
        } else {
            None
        };
        let row = GpuLiveBrainRuntime::prepare_selection_core(
            &self.residents,
            hw_generation,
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
                cognitive_context_digest: None,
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
            replay_capture,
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
        let prof = workbench_profile_enabled();
        let tf0 = prof.then(std::time::Instant::now);
        let tick = patch.outcome().outcome_tick;
        self.memory.observe_sealed_patch_runtime(patch)?;
        let tf1 = prof.then(std::time::Instant::now);
        self.topology
            .observe_sealed_patch_and_advance_lifecycle(patch, tick)?;
        let tf2 = prof.then(std::time::Instant::now);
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
        let tf3 = prof.then(std::time::Instant::now);
        advance_and_synchronize_authority(
            &mut self.world,
            &mut self.residents,
            tick,
            &BTreeMap::new(),
            &BTreeSet::new(),
        )?;
        if let (Some(tf0), Some(tf1), Some(tf2), Some(tf3)) = (tf0, tf1, tf2, tf3) {
            let p = &WORKBENCH_PROFILE;
            p.fin_mem_ns.fetch_add(
                tf1.duration_since(tf0).as_nanos() as u64,
                AtomicOrdering::Relaxed,
            );
            p.fin_topo_ns.fetch_add(
                tf2.duration_since(tf1).as_nanos() as u64,
                AtomicOrdering::Relaxed,
            );
            p.fin_seal_ns.fetch_add(
                tf3.duration_since(tf2).as_nanos() as u64,
                AtomicOrdering::Relaxed,
            );
            p.fin_world_ns
                .fetch_add(tf3.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
        }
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
        resident
            .life_statistics
            .observe_sealed_patch_runtime(patch)?;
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

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

pub(crate) struct WorkbenchProfileCounters {
    pub calls: AtomicU64,
    pub rooms_ticked: AtomicU64,
    pub before_tick_ns: AtomicU64,
    pub prepare_ns: AtomicU64,
    pub prep_sync_ns: AtomicU64,
    pub prep_bio_ns: AtomicU64,
    pub prep_perc_ns: AtomicU64,
    pub prep_mem_ns: AtomicU64,
    pub gpu_tick_ns: AtomicU64,
    pub gpu_inner_wall_ns: AtomicU64,
    pub seal_ns: AtomicU64,
    pub bind_ns: AtomicU64,
    pub gpu_apply_ns: AtomicU64,
    pub finish_ns: AtomicU64,
    pub fin_mem_ns: AtomicU64,
    pub fin_topo_ns: AtomicU64,
    pub fin_seal_ns: AtomicU64,
    pub fin_world_ns: AtomicU64,
    pub after_tick_ns: AtomicU64,
    pub json_write_ns: AtomicU64,
}

pub(crate) static WORKBENCH_PROFILE: WorkbenchProfileCounters = WorkbenchProfileCounters {
    calls: AtomicU64::new(0),
    rooms_ticked: AtomicU64::new(0),
    before_tick_ns: AtomicU64::new(0),
    prepare_ns: AtomicU64::new(0),
    prep_sync_ns: AtomicU64::new(0),
    prep_bio_ns: AtomicU64::new(0),
    prep_perc_ns: AtomicU64::new(0),
    prep_mem_ns: AtomicU64::new(0),
    gpu_tick_ns: AtomicU64::new(0),
    gpu_inner_wall_ns: AtomicU64::new(0),
    seal_ns: AtomicU64::new(0),
    bind_ns: AtomicU64::new(0),
    gpu_apply_ns: AtomicU64::new(0),
    finish_ns: AtomicU64::new(0),
    fin_mem_ns: AtomicU64::new(0),
    fin_topo_ns: AtomicU64::new(0),
    fin_seal_ns: AtomicU64::new(0),
    fin_world_ns: AtomicU64::new(0),
    after_tick_ns: AtomicU64::new(0),
    json_write_ns: AtomicU64::new(0),
};

pub(crate) fn workbench_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ALIFE_PROFILE").ok().as_deref() == Some("1"))
}

pub(crate) fn dump_workbench_profile() {
    if !workbench_profile_enabled() {
        return;
    }
    let p = &WORKBENCH_PROFILE;
    let calls = p.calls.load(AtomicOrdering::Relaxed);
    let rooms = p.rooms_ticked.load(AtomicOrdering::Relaxed);
    let rows = [
        (
            "before_tick",
            p.before_tick_ns.load(AtomicOrdering::Relaxed),
        ),
        ("room_prepare", p.prepare_ns.load(AtomicOrdering::Relaxed)),
        (
            "gpu_tick_batch",
            p.gpu_tick_ns.load(AtomicOrdering::Relaxed),
        ),
        ("room_seal_cpu", p.seal_ns.load(AtomicOrdering::Relaxed)),
        ("bind_outcome", p.bind_ns.load(AtomicOrdering::Relaxed)),
        (
            "gpu_apply_batch",
            p.gpu_apply_ns.load(AtomicOrdering::Relaxed),
        ),
        ("room_finish", p.finish_ns.load(AtomicOrdering::Relaxed)),
        (
            "after_tick_json",
            p.after_tick_ns.load(AtomicOrdering::Relaxed),
        ),
        (
            "rpc_json_write",
            p.json_write_ns.load(AtomicOrdering::Relaxed),
        ),
    ];
    let tot: u64 = rows.iter().map(|(_, v)| *v).sum();
    eprintln!(
        "=== ALIFE_PROFILE (waves={calls}, room_ticks={rooms}, total={:.2} ms) ===",
        tot as f64 / 1e6
    );
    for (name, ns) in rows {
        let pct = if tot > 0 {
            100.0 * (ns as f64) / (tot as f64)
        } else {
            0.0
        };
        let us_per_rt = if rooms > 0 {
            (ns as f64) / 1e3 / (rooms as f64)
        } else {
            0.0
        };
        eprintln!(
            "  {name:18}: {:9.2} ms ({:5.1}%)  [{:6.1} us/room-tick]",
            ns as f64 / 1e6,
            pct,
            us_per_rt
        );
    }
    eprintln!(
        "  -- prepare split  : sync={:.1}ms bio={:.1}ms perc={:.1}ms mem={:.1}ms",
        p.prep_sync_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
        p.prep_bio_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
        p.prep_perc_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
        p.prep_mem_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
    );
    eprintln!(
        "  -- gpu_inner_wall : {:.1}ms (actual tick_inputs_with_selector_diagnostic_capture)",
        p.gpu_inner_wall_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
    );
    eprintln!(
        "  -- finish  split  : mem={:.1}ms topo={:.1}ms seal={:.1}ms world={:.1}ms",
        p.fin_mem_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
        p.fin_topo_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
        p.fin_seal_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
        p.fin_world_ns.load(AtomicOrdering::Relaxed) as f64 / 1e6,
    );
}

fn workbench_cpu_threads(n_rooms: usize) -> usize {
    if n_rooms <= 1 {
        return 1;
    }
    static MAX_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *MAX_THREADS.get_or_init(|| {
        std::env::var("ALIFE_WORKBENCH_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(8)
            })
            .max(1)
    });
    cap.min(n_rooms)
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
    tick_rooms_with_replay(
        backend,
        rooms,
        handles,
        revision,
        pressure,
        plasticity,
        capture_activations,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tick_rooms_with_replay(
    backend: &mut GpuClosedLoopBackend,
    rooms: &mut [&mut WorkbenchRoom],
    handles: &[GpuBrainHandle],
    revision: u64,
    pressure: WorkbenchPressureControl,
    plasticity: WorkbenchPlasticity,
    capture_activations: bool,
    capture_replay: bool,
) -> Result<Vec<DecisionEvidenceRow>> {
    if rooms.is_empty() || rooms.len() != handles.len() {
        return Err("invalid workbench wave".into());
    }
    let prof = workbench_profile_enabled();
    let n_threads = workbench_cpu_threads(rooms.len());
    let t0 = prof.then(std::time::Instant::now);
    let slots = rooms
        .iter_mut()
        .zip(handles)
        .map(|(room, &handle)| room.prepare_backend_step(backend, handle))
        .collect::<Result<Vec<_>>>()?;
    let prepared = if n_threads <= 1 {
        rooms
            .iter_mut()
            .zip(handles)
            .zip(slots)
            .map(|((room, &handle), slot)| room.prepare_cpu_step(handle, slot))
            .collect::<Result<Vec<_>>>()?
    } else {
        let n_rooms = rooms.len();
        let chunk_sz = n_rooms.div_ceil(n_threads);
        let mut slot_opts: Vec<Option<alife_gpu_backend::GpuBrainSlot>> =
            slots.into_iter().map(Some).collect();
        std::thread::scope(|scope| {
            let mut futs = Vec::with_capacity(n_threads);
            let mut room_chunks = rooms.chunks_mut(chunk_sz);
            let mut handle_chunks = handles.chunks(chunk_sz);
            let mut slot_chunks = slot_opts.chunks_mut(chunk_sz);
            while let (Some(rc), Some(hc), Some(sc)) =
                (room_chunks.next(), handle_chunks.next(), slot_chunks.next())
            {
                futs.push(scope.spawn(move || {
                    rc.iter_mut()
                        .zip(hc)
                        .zip(sc.iter_mut())
                        .map(|((room, &handle), slot_opt)| {
                            room.prepare_cpu_step(handle, slot_opt.take().expect("slot"))
                                .map_err(|e| e.to_string())
                        })
                        .collect::<std::result::Result<Vec<_>, String>>()
                }));
            }
            let mut all = Vec::with_capacity(n_rooms);
            for f in futs {
                all.extend(f.join().map_err(|_| "prepare worker panicked")??);
            }
            Ok::<_, Box<dyn std::error::Error>>(all)
        })?
    };
    let inputs = rooms
        .iter()
        .zip(&prepared)
        .enumerate()
        .map(|(index, (room, frame))| {
            Ok(WorkbenchTickInput {
                tick_input: GpuClosedLoopMemoryTickInput::try_new_runtime(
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
    let t1 = prof.then(std::time::Instant::now);
    let gpu_ns_before = backend.workbench_submission_telemetry().gpu_wall_ns;
    let ticks = backend.tick_workbench_batch(&inputs, pressure)?;
    let gpu_ns_delta = backend
        .workbench_submission_telemetry()
        .gpu_wall_ns
        .saturating_sub(gpu_ns_before);
    let activations = if capture_activations {
        backend.capture_slot_activations_batch(
            &ticks.iter().map(|(_, token)| token).collect::<Vec<_>>(),
        )?
    } else {
        Vec::new()
    };
    let encoded_inputs_batch = if capture_replay {
        backend.capture_slot_encoded_inputs_batch(
            &ticks.iter().map(|(_, token)| token).collect::<Vec<_>>(),
        )?
    } else {
        Vec::new()
    };
    let t2 = prof.then(std::time::Instant::now);
    let hw_generation = backend.hardware_receipt().generation;
    let mut throttled = Vec::with_capacity(rooms.len());
    let mut tokens = Vec::with_capacity(rooms.len());
    let mut raw_ticks = Vec::with_capacity(rooms.len());
    for (index, ((room, &handle), (tick, token))) in
        rooms.iter_mut().zip(handles).zip(ticks).enumerate()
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
        raw_ticks.push(tick);
        tokens.push(token);
    }
    let ts_all = prof.then(std::time::Instant::now);
    let mut evidence = if n_threads <= 1 {
        rooms
            .iter_mut()
            .zip(prepared)
            .zip(raw_ticks)
            .zip(&tokens)
            .map(|(((room, frame), tick), token)| {
                room.seal_with_generation(hw_generation, frame, tick, token, capture_replay)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        let n_rooms = rooms.len();
        let chunk_sz = n_rooms.div_ceil(n_threads);
        let mut frame_opts: Vec<Option<PreparedGpuBrainFrame>> =
            prepared.into_iter().map(Some).collect();
        let mut tick_opts: Vec<Option<GpuClosedLoopTick>> =
            raw_ticks.into_iter().map(Some).collect();
        std::thread::scope(|scope| {
            let mut futs = Vec::with_capacity(n_threads);
            let mut rc_it = rooms.chunks_mut(chunk_sz);
            let mut fc_it = frame_opts.chunks_mut(chunk_sz);
            let mut tc_it = tick_opts.chunks_mut(chunk_sz);
            let mut tok_it = tokens.chunks(chunk_sz);
            while let (Some(rc), Some(fc), Some(tc), Some(tokc)) =
                (rc_it.next(), fc_it.next(), tc_it.next(), tok_it.next())
            {
                futs.push(scope.spawn(move || {
                    rc.iter_mut()
                        .zip(fc.iter_mut())
                        .zip(tc.iter_mut())
                        .zip(tokc)
                        .map(|(((room, f_opt), t_opt), token)| {
                            room.seal_with_generation(
                                hw_generation,
                                f_opt.take().expect("frame"),
                                t_opt.take().expect("tick"),
                                token,
                                capture_replay,
                            )
                            .map_err(|e| e.to_string())
                        })
                        .collect::<std::result::Result<Vec<_>, String>>()
                }));
            }
            let mut all = Vec::with_capacity(n_rooms);
            for f in futs {
                all.extend(f.join().map_err(|_| "seal worker panicked")??);
            }
            Ok::<_, Box<dyn std::error::Error>>(all)
        })?
    };
    let tb_all = prof.then(std::time::Instant::now);
    let mut bound: Vec<WorkbenchOutcomeBinding> = Vec::with_capacity(rooms.len());
    for (index, (((room, &handle), row), token)) in rooms
        .iter()
        .zip(handles)
        .zip(&evidence)
        .zip(tokens)
        .enumerate()
    {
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
    }
    for (row, activation) in evidence.iter_mut().zip(activations) {
        row.activation = Some(activation);
    }
    for (row, encoded_inputs) in evidence.iter_mut().zip(encoded_inputs_batch) {
        if let Some(capture) = row.replay_capture.as_mut() {
            capture.encoded_inputs = encoded_inputs;
        }
    }
    let t3 = prof.then(std::time::Instant::now);
    let receipts = backend.apply_workbench_outcome_batch(bound, plasticity)?;
    let t4 = prof.then(std::time::Instant::now);
    if n_threads <= 1 {
        for (((room, row), receipt), throttled) in
            rooms.iter_mut().zip(&evidence).zip(receipts).zip(throttled)
        {
            room.finish(&row.patch, receipt, throttled)?;
        }
    } else {
        let chunk_sz = rooms.len().div_ceil(n_threads);
        let mut rec_opts: Vec<Option<alife_gpu_backend::GpuAuthorityReceiptV1>> =
            receipts.into_iter().map(Some).collect();
        std::thread::scope(|scope| {
            let mut futs = Vec::with_capacity(n_threads);
            let mut rc_it = rooms.chunks_mut(chunk_sz);
            let mut ev_it = evidence.chunks(chunk_sz);
            let mut rec_it = rec_opts.chunks_mut(chunk_sz);
            let mut th_it = throttled.chunks(chunk_sz);
            while let (Some(rc), Some(evc), Some(recc), Some(thc)) =
                (rc_it.next(), ev_it.next(), rec_it.next(), th_it.next())
            {
                futs.push(scope.spawn(move || {
                    for (((room, row), rec_opt), &thr) in
                        rc.iter_mut().zip(evc).zip(recc.iter_mut()).zip(thc)
                    {
                        room.finish(&row.patch, rec_opt.take().expect("receipt"), thr)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok::<_, String>(())
                }));
            }
            for f in futs {
                f.join().map_err(|_| "finish worker panicked")??;
            }
            Ok::<_, Box<dyn std::error::Error>>(())
        })?;
    }
    if let (Some(t0), Some(t1), Some(t2), Some(ts_all), Some(tb_all), Some(t3), Some(t4)) =
        (t0, t1, t2, ts_all, tb_all, t3, t4)
    {
        let p = &WORKBENCH_PROFILE;
        p.calls.fetch_add(1, AtomicOrdering::Relaxed);
        p.rooms_ticked
            .fetch_add(rooms.len() as u64, AtomicOrdering::Relaxed);
        p.prepare_ns.fetch_add(
            t1.duration_since(t0).as_nanos() as u64,
            AtomicOrdering::Relaxed,
        );
        p.gpu_tick_ns.fetch_add(
            t2.duration_since(t1).as_nanos() as u64,
            AtomicOrdering::Relaxed,
        );
        p.gpu_inner_wall_ns
            .fetch_add(gpu_ns_delta, AtomicOrdering::Relaxed);
        p.seal_ns.fetch_add(
            tb_all.duration_since(ts_all).as_nanos() as u64,
            AtomicOrdering::Relaxed,
        );
        p.bind_ns.fetch_add(
            t3.duration_since(tb_all).as_nanos() as u64,
            AtomicOrdering::Relaxed,
        );
        p.gpu_apply_ns.fetch_add(
            t4.duration_since(t3).as_nanos() as u64,
            AtomicOrdering::Relaxed,
        );
        p.finish_ns
            .fetch_add(t4.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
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
