//! Shares the awake world authority and canonical cognition preparation with
//! the live runtime while keeping independent room state out of production.
use super::*;
use alife_gpu_backend::{
    GpuTrainingSamplingConfig, GpuTypedCutSnapshot, PreselectedGpuAdapter, WorkbenchPlasticity,
    WorkbenchPressureControl, WorkbenchTickInput,
};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Duration;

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
        let checkpoint = save.creatures[0].gpu_brain.clone().ok_or("GPU state missing")?;
        let mut options = GpuLiveRuntimeConstructionOptions::causal_acceptance();
        // Align cognitive work energy billing with WorkbenchRoom::seal_with_generation
        // (production_v2 disables cognitive work energy debits) so export_checkpoint
        // cold verification matches workbench evaluation bit-for-bit in biochemistry.
        options.cognitive_work_cost_policy = GpuLiveRuntimeConstructionOptions::production().cognitive_work_cost_policy;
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

    pub(crate) fn workbench_import_cut(&mut self, actor: OrganismId) -> Result<(WorkbenchRoom, GpuTypedCutSnapshot)> {
        let raw = actor.raw();
        let handle = *self.handles.get(&raw).ok_or("GPU handle missing")?;
        let gpu = self.backend.capture_portable_typed_cut_from_production(handle, self.world.tick())?;
        let private_prior_resume = self.semantic_prior.as_ref().map(|p| p.snapshot(raw)).transpose()?.flatten();
        Ok((
            WorkbenchRoom {
                private_prior_resume,
                biochemical_atp: false,
                world: self.world.clone(),
                actor,
                sampling: self.training.sampling.ok_or("training sampler missing")?,
                sensor_profile: self.sensor_profile,
                residents: self.residents.clone(),
                memory: self.memories.get(&raw).ok_or("memory missing")?.clone(),
                topology: (**self.topologies.get(&raw).ok_or("topology missing")?).clone(),
            },
            gpu,
        ))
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
        self.backend.verify_resident_live_topology_against_expected_vnext(
            handle,
            phenotype,
            &source.topology.v11_checkpoint,
            branches,
            vnext_config,
            vnext_sparse_edges,
        )?;
        Ok(())
    }

    pub(crate) fn set_workbench_export_vnext(
        &mut self,
        actor: OrganismId,
        branches: &alife_core::DendriticBranchSet,
        vnext_config: Option<&alife_core::VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[alife_gpu_backend::GpuV11SparseEdge]>,
    ) -> Result<()> {
        let handle = *self.handles.get(&actor.raw()).ok_or("GPU handle missing")?;
        self.backend.set_v11_vnext_for_workbench_export(handle, branches, vnext_config, vnext_sparse_edges)?;
        Ok(())
    }

    pub(crate) fn step_workbench_cold_verify(
        &mut self,
        pressure: WorkbenchPressureControl,
    ) -> Result<DecisionEvidenceRow> {
        self.backend.set_controlled_pressure_for_workbench_parity(Some(pressure));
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

    pub(crate) fn workbench_pressure(&self, completed_gpu_time_ns: u64) -> WorkbenchPressureControl {
        WorkbenchPressureControl {
            completed_gpu_time_ns,
            logical_heap_used_bytes: self.backend.admission_receipt().logical_committed_bytes,
            logical_heap_capacity_bytes: self.backend.runtime_budget().logical_neural_heap_budget_bytes,
        }
    }

    pub(crate) fn set_stage_gpu_time(&mut self, time_ns: u64) {
        let p = self.workbench_pressure(time_ns);
        self.backend.set_controlled_pressure_for_workbench_parity(Some(p));
    }

    pub(crate) fn set_controlled_gpu_pressure(
        &mut self,
        completed_gpu_time_ns: u64,
        logical_heap_used_bytes: u64,
        logical_heap_capacity_bytes: u64,
    ) {
        self.backend.set_controlled_pressure_for_workbench_parity(Some(WorkbenchPressureControl {
            completed_gpu_time_ns,
            logical_heap_used_bytes,
            logical_heap_capacity_bytes,
        }));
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
    let brain = creature.gpu_brain.as_ref().ok_or("saved GPU brain missing")?;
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
            .is_some_and(|l| l != save.world.tick.raw() && l.checked_add(1) != Some(save.world.tick.raw()))
    {
        return Err("saved cognition has no first-tick counter headroom or has a stale ATP cursor".into());
    }
    Ok(())
}

impl WorkbenchRoom {
    pub fn alive(&self) -> bool {
        self.world.organism_registry().get(self.actor).is_some_and(|r| r.lifecycle().is_alive())
    }

    pub fn install_policy(
        &mut self,
        inputs: &PhenotypeCompilerInputs,
        phenotype: &alife_core::BrainPhenotype,
    ) -> Result<()> {
        let res = self.residents.get_mut(&self.actor.raw()).ok_or("resident missing")?;
        if res.compiler_inputs.as_ref() != inputs {
            res.compiler_inputs = std::sync::Arc::new(inputs.clone());
            res.phenotype = std::sync::Arc::new(phenotype.clone());
            res.neural_receptors = ResidentNeuralReceptors::compile(phenotype)?;
            res.approximate_cache = Default::default();
        }
        Ok(())
    }

    pub fn install_policy_arc(
        &mut self,
        inputs: &std::sync::Arc<PhenotypeCompilerInputs>,
        phenotype: &std::sync::Arc<alife_core::BrainPhenotype>,
    ) -> Result<()> {
        let res = self.residents.get_mut(&self.actor.raw()).ok_or("resident missing")?;
        if std::sync::Arc::ptr_eq(&res.compiler_inputs, inputs) {
            return Ok(());
        }
        let same = res.compiler_inputs.as_ref() == inputs.as_ref();
        res.compiler_inputs = std::sync::Arc::clone(inputs);
        res.phenotype = std::sync::Arc::clone(phenotype);
        if !same {
            res.neural_receptors = ResidentNeuralReceptors::compile(phenotype)?;
            res.approximate_cache = Default::default();
        }
        Ok(())
    }

    fn prepare_backend_step(
        &mut self,
        backend: &mut GpuClosedLoopBackend,
        handle: GpuBrainHandle,
    ) -> Result<alife_gpu_backend::GpuBrainSlot> {
        let tick = self.world.tick();
        let record = self.world.organism_registry().get(self.actor).ok_or("actor missing")?;
        let res = self.residents.get_mut(&self.actor.raw()).ok_or("resident missing")?;
        let prof = workbench_profile_enabled();
        let tp0 = prof.then(Instant::now);
        synchronize_resident_from_record(res, record, tick)?;
        let tp1 = prof.then(Instant::now);
        let params = res.compiler_inputs.genome().plasticity_parameters();
        if self.biochemical_atp {
            backend.prepare_workbench_biochemical_tick(
                handle,
                tick,
                &res.development,
                params,
                record.biochemistry().homeostasis.drives.brain_atp,
            )?;
        } else {
            backend.prepare_workbench_world_tick(handle, tick, &res.development, params)?;
        }
        let slot = backend.memory_context_slot(handle, self.actor, self.sensor_profile)?;
        if let (Some(tp0), Some(tp1)) = (tp0, tp1) {
            add_atomic_ns(&WORKBENCH_PROFILE.prep_sync_ns, tp1.duration_since(tp0));
            add_atomic_ns(&WORKBENCH_PROFILE.prep_bio_ns, tp1.elapsed());
        }
        Ok(slot)
    }

    fn prepare_cpu_step(
        &mut self,
        handle: GpuBrainHandle,
        slot: alife_gpu_backend::GpuBrainSlot,
    ) -> Result<InferenceRow> {
        let tick = self.world.tick();
        let record = self.world.organism_registry().get(self.actor).ok_or("actor missing")?;
        let world_entity_id = record.world_entity_id();
        let res = self.residents.get_mut(&self.actor.raw()).ok_or("resident missing")?;
        let prof = workbench_profile_enabled();
        let tp2 = prof.then(Instant::now);
        let neural_receptors = record.biochemistry().neural_receptor_frame(record.phenotype())?;
        let receptor_effects = res.neural_receptors.effects_for(&res.phenotype, &neural_receptors)?;
        let index = self.world.build_perception_batch_index()?;
        let (draft, candidate_binding) = self.world.perception_frame_draft_indexed_with_bindings(
            self.actor,
            tick,
            self.sensor_profile,
            res.homeostasis,
            &index,
        )?;
        let tp3 = prof.then(Instant::now);
        let captured = cpu_preparation::CapturedCpuPreparation {
            forecast_enabled: true,
            approximate_cache: None,
            canonical: CanonicalPreparationInput {
                lookahead_enabled: false,
                alias_evidence: alife_runtime::canonical_preparation::bound_alias_evidence(
                    &draft,
                    &res.language_grounding,
                ),
                draft,
                candidate_binding,
                sequence_id: ExperienceSequenceId(res.next_sequence),
                homeostasis: res.homeostasis,
                hysteresis: res.attention_hysteresis,
                policy: attention_selection_policy_for(&res.phenotype),
                context_limits: alife_runtime::canonical_preparation::ActiveContextLimits::for_brain(&res.phenotype),
                neural_receptors,
                receptor_effects,
            },
        };
        let outcome = CpuPreparationJob {
            input: &captured,
            slot: Some(&slot),
            memory: Some(&self.memory),
            topology: Some(&self.topology),
            predictor: Some(&res.predictor),
        }
        .prepare(false)?;
        if let (Some(tp2), Some(tp3)) = (tp2, tp3) {
            add_atomic_ns(&WORKBENCH_PROFILE.prep_perc_ns, tp3.duration_since(tp2));
            add_atomic_ns(&WORKBENCH_PROFILE.prep_mem_ns, tp3.elapsed());
        }
        let row = outcome.result?;
        if let Some(h) = outcome.hysteresis {
            res.attention_hysteresis = h;
        }
        Ok((
            PreparedGpuBrainFrame {
                handle,
                world_entity_id,
                frame: row.frame,
                memory_recall: row.memory_recall,
                neural_receptors: captured.canonical.neural_receptors,
                receptor_effects: captured.canonical.receptor_effects,
            },
            row.memory_upload,
        ))
    }

    fn seal_with_generation(
        &mut self,
        hw_generation: u64,
        (prepared, upload): InferenceRow,
        mut tick: GpuClosedLoopTick,
        token: &alife_gpu_backend::WorkbenchRowToken,
        capture_replay: bool,
    ) -> Result<DecisionEvidenceRow> {
        let behavior = tick.training_rollout.take().ok_or("GPU sampler evidence missing")?;
        let candidates = prepared.frame.candidates().to_vec();
        let (brain_atp_q16, microsteps) = (tick.pressure.brain_atp_fraction_q16, tick.throttle.microsteps);
        let replay_capture = if capture_replay {
            let effects =
                upload.neural_receptor_effects().ok_or("neural receptor effects missing for replay capture")?;
            let pheno = &self.residents[&self.actor.raw()].phenotype;
            let drives = prepared.frame.homeostasis().drives;
            let innate_biases = candidates
                .iter()
                .map(|c| {
                    pheno
                        .candidate_decoder()
                        .families()
                        .iter()
                        .find(|f| f.family() == c.family)
                        .ok_or("candidate decoder family missing for replay capture")
                        .map(|f| f.innate_contribution(drives, c.features))
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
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
        let row = GpuLiveBrainRuntime::prepare_selection_core(&self.residents, hw_generation, prepared, tick)?;
        let tick = row.frame.tick().raw();
        let sealed = seal_prepared_selection_core(
            &mut self.world,
            &mut self.residents,
            0,
            GpuLiveRuntimeConstructionOptions::production().cognitive_work_cost_policy,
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
                cognitive_context: row.memory_recall.cognitive_context().cloned().ok_or("cognitive context missing")?,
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
        let tf0 = prof.then(Instant::now);
        let tick = patch.outcome().outcome_tick;
        self.memory.observe_sealed_patch_runtime(patch)?;
        let tf1 = prof.then(Instant::now);
        self.topology.observe_sealed_patch_and_advance_lifecycle(patch, tick)?;
        let tf2 = prof.then(Instant::now);
        let mut authority = CanonicalDigestBuilder::new(b"alife.live-brain-authority.v4");
        for w in receipt.receipt_digest().into_iter().chain(self.topology.diagnostics().canonical_digest) {
            authority.write_u64(w);
        }
        let mut record = self.world.organism_registry().get(self.actor).cloned().ok_or("actor missing")?;
        record.seal_cognitive_subsystems(
            tick,
            authority.finish256(),
            self.memory.compaction_checkpoint().active_digest,
        )?;
        self.world.replace_organism_record_exact(record)?;
        let tf3 = prof.then(Instant::now);
        advance_and_synchronize_authority(
            &mut self.world,
            &mut self.residents,
            tick,
            &BTreeMap::new(),
            &BTreeSet::new(),
            false,
        )?;
        if let (Some(tf0), Some(tf1), Some(tf2), Some(tf3)) = (tf0, tf1, tf2, tf3) {
            add_atomic_ns(&WORKBENCH_PROFILE.fin_mem_ns, tf1.duration_since(tf0));
            add_atomic_ns(&WORKBENCH_PROFILE.fin_topo_ns, tf2.duration_since(tf1));
            add_atomic_ns(&WORKBENCH_PROFILE.fin_seal_ns, tf3.duration_since(tf2));
            add_atomic_ns(&WORKBENCH_PROFILE.fin_world_ns, tf3.elapsed());
        }
        let res = self.residents.get_mut(&self.actor.raw()).ok_or("resident missing")?;
        let d = patch.outcome().physical.displacement;
        let dist = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt().clamp(0.0, 1.0);
        res.life_statistics.observe_sealed_patch_runtime(patch)?;
        res.life_statistics.observe(PassiveLifeEvent::SurvivalTick {
            tick,
            regime: EnvironmentalRegime::Unknown,
            energy_q16: unit_f32_to_q16(res.homeostasis.drives.brain_atp),
            movement_distance_q16: unit_f32_to_q16(dist),
            gpu_dispatched: true,
            gpu_throttled: throttled,
        })?;
        Ok(())
    }

    fn parity_sidecars(
        &self,
    ) -> Result<(alife_core::PortableMemoryBankAssetV2, alife_core::PortableTopologySidecarAssetV1)> {
        let mut mem = self.memory.export_active_bank()?;
        mem.active_bank_digest = [0; 4];
        mem.canonical_digest = [0; 4];
        for r in &mut mem.records {
            r.canonical_digest = [0; 4];
        }
        let mut topo = self.topology.export_portable()?;
        topo.map_digest = [0; 4];
        topo.canonical_digest = [0; 4];
        topo.last_observed_key_digest = [0; 4];
        Ok((mem, topo))
    }

    pub(crate) fn has_heard_tokens(&self) -> Result<bool> {
        let res = self.residents.get(&self.actor.raw()).ok_or("saved resident missing")?;
        let mut world = self.world.clone();
        let index = world.build_perception_batch_index()?;
        let draft = world.perception_frame_draft_indexed(
            self.actor,
            world.tick(),
            self.sensor_profile,
            res.homeostasis,
            &index,
        )?;
        Ok(draft.sensory().language_context.heard_tokens.iter().any(Option::is_some))
    }

    pub(crate) fn parity_differences(&self, other: &Self) -> Result<Vec<&'static str>> {
        let actor = |r: &Self| {
            r.world.organism_registry().get(r.actor).map(|rec| {
                let b = rec.biochemistry();
                (b.body, b.homeostasis)
            })
        };
        let speech = |r: &Self| {
            r.world
                .audible_utterances()
                .into_iter()
                .filter(|u| u.source_kind == UtteranceSourceKind::Creature)
                .map(|u| u.tokens)
                .collect::<Vec<_>>()
        };
        let poses = |r: &Self| {
            r.world
                .object_snapshots()
                .into_iter()
                .map(|o| {
                    (
                        o.id,
                        [o.position.x, o.position.y, o.position.z, o.body_yaw, o.head_yaw].map(f32::to_bits),
                        o.carried_by,
                        o.consumed,
                    )
                })
                .collect::<Vec<_>>()
        };
        let ((m1, t1), (m2, t2)) = (self.parity_sidecars()?, other.parity_sidecars()?);
        Ok([
            (self.alive() == other.alive(), "survival"),
            (self.world.tick() == other.world.tick(), "world tick"),
            (poses(self) == poses(other), "world poses and ownership"),
            (serde_json::to_vec(&actor(self))? == serde_json::to_vec(&actor(other))?, "biochemistry"),
            (speech(self) == speech(other), "creature speech"),
            (self.private_prior_resume == other.private_prior_resume, "suspended semantic prior"),
            (m1 == m2, "memory"),
            (t1 == t2, "topology"),
        ]
        .into_iter()
        .filter_map(|(ok, f)| (!ok).then_some(f))
        .collect())
    }
}

impl DecisionEvidenceRow {
    pub(crate) fn parity_differences(&self, other: &Self) -> Vec<&'static str> {
        let ids = |r: &Self| {
            r.candidates.iter().map(|c| (c.action_id, c.kind, c.family, c.target.entity)).collect::<Vec<_>>()
        };
        [
            (self.tick == other.tick, "decision tick"),
            (self.behavior.representative_index == other.behavior.representative_index, "representative"),
            (self.behavior.motor_indices == other.behavior.motor_indices, "motor selections"),
            (self.behavior.representative_mask == other.behavior.representative_mask, "representative mask"),
            (self.behavior.motor_masks == other.behavior.motor_masks, "motor masks"),
            (alife_core::weights_bits_equal(&self.behavior.logits, &other.behavior.logits), "logits"),
            (ids(self) == ids(other), "candidate identities"),
        ]
        .into_iter()
        .filter_map(|(ok, f)| (!ok).then_some(f))
        .collect()
    }
}

#[inline]
fn add_atomic_ns(dst: &AtomicU64, dt: Duration) {
    dst.fetch_add(dt.as_nanos() as u64, AtomicOrdering::Relaxed);
}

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
    let load = |a: &AtomicU64| a.load(AtomicOrdering::Relaxed);
    let (calls, rooms) = (load(&p.calls), load(&p.rooms_ticked));
    let rows = [
        ("before_tick", load(&p.before_tick_ns)),
        ("room_prepare", load(&p.prepare_ns)),
        ("gpu_tick_batch", load(&p.gpu_tick_ns)),
        ("room_seal_cpu", load(&p.seal_ns)),
        ("bind_outcome", load(&p.bind_ns)),
        ("gpu_apply_batch", load(&p.gpu_apply_ns)),
        ("room_finish", load(&p.finish_ns)),
        ("after_tick_json", load(&p.after_tick_ns)),
        ("rpc_json_write", load(&p.json_write_ns)),
    ];
    let tot: u64 = rows.iter().map(|(_, v)| *v).sum();
    eprintln!("=== ALIFE_PROFILE (waves={calls}, room_ticks={rooms}, total={:.2} ms) ===", tot as f64 / 1e6);
    for (name, ns) in rows {
        let pct = if tot > 0 { 100.0 * (ns as f64) / (tot as f64) } else { 0.0 };
        let us = if rooms > 0 { (ns as f64) / 1e3 / (rooms as f64) } else { 0.0 };
        eprintln!("  {name:18}: {:9.2} ms ({:5.1}%)  [{:6.1} us/room-tick]", ns as f64 / 1e6, pct, us);
    }
    eprintln!(
        "  -- prepare split  : sync={:.1}ms bio={:.1}ms perc={:.1}ms mem={:.1}ms",
        load(&p.prep_sync_ns) as f64 / 1e6,
        load(&p.prep_bio_ns) as f64 / 1e6,
        load(&p.prep_perc_ns) as f64 / 1e6,
        load(&p.prep_mem_ns) as f64 / 1e6
    );
    eprintln!(
        "  -- gpu_inner_wall : {:.1}ms (actual tick_inputs_with_selector_diagnostic_capture)",
        load(&p.gpu_inner_wall_ns) as f64 / 1e6
    );
    eprintln!(
        "  -- finish  split  : mem={:.1}ms topo={:.1}ms seal={:.1}ms world={:.1}ms",
        load(&p.fin_mem_ns) as f64 / 1e6,
        load(&p.fin_topo_ns) as f64 / 1e6,
        load(&p.fin_seal_ns) as f64 / 1e6,
        load(&p.fin_world_ns) as f64 / 1e6
    );
}

fn workbench_cpu_threads(n_rooms: usize) -> usize {
    if n_rooms <= 1 {
        return 1;
    }
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *MAX.get_or_init(|| {
        std::env::var("ALIFE_WORKBENCH_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8))
            .max(1)
    });
    cap.min(n_rooms)
}

fn par_rooms<A: Send, T: Send>(
    n_threads: usize,
    rooms: &mut [&mut WorkbenchRoom],
    args: Vec<A>,
    worker_name: &'static str,
    f: impl Fn(&mut WorkbenchRoom, A) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    if args.len() != rooms.len() {
        return Err(format!("{worker_name} argument count does not match room count").into());
    }
    let Some(pool) = cpu_preparation::worker_pool(n_threads.min(rooms.len())) else {
        return rooms.iter_mut().zip(args).map(|(r, a)| f(r, a)).collect();
    };
    let grain = rooms.len().div_ceil(n_threads);
    let f = &f;
    // Indexed collection preserves room order and makes the first error
    // independent of the order in which workers complete.
    let rows = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| {
            rooms
                .par_iter_mut()
                .zip(args)
                .with_min_len(grain)
                .map(|(room, arg)| f(room, arg).map_err(|error| error.to_string()))
                .collect::<Vec<_>>()
        })
    }))
    .map_err(|_| format!("{worker_name} worker panicked"))?;
    Ok(rows.into_iter().collect::<std::result::Result<_, _>>()?)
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
    let t0 = prof.then(Instant::now);
    let slots =
        rooms.iter_mut().zip(handles).map(|(r, &h)| r.prepare_backend_step(backend, h)).collect::<Result<Vec<_>>>()?;
    let prepared =
        par_rooms(n_threads, rooms, handles.iter().copied().zip(slots).collect(), "prepare", |r, (h, s)| {
            r.prepare_cpu_step(h, s)
        })?;
    let inputs = rooms
        .iter()
        .zip(&prepared)
        .enumerate()
        .map(|(index, (room, (frame, upload)))| {
            Ok(WorkbenchTickInput {
                tick_input: GpuClosedLoopMemoryTickInput::try_new_runtime(frame.handle, &frame.frame, upload)?,
                neural_receptors: &frame.neural_receptors,
                sampling: room.sampling,
                room_index: index,
                eval_revision: revision,
                expected_sequence_id: ExperienceSequenceId(room.residents[&room.actor.raw()].next_sequence),
                expected_outcome_tick: Tick(
                    frame.frame.tick().raw().checked_add(1).ok_or(ScaffoldContractError::NonMonotonicTick)?,
                ),
            })
        })
        .collect::<std::result::Result<Vec<_>, ScaffoldContractError>>()?;

    let t1 = prof.then(Instant::now);
    let gpu_ns_before = backend.workbench_submission_telemetry().gpu_wall_ns;
    let ticks = backend.tick_workbench_batch(&inputs, pressure)?;
    let gpu_ns_delta = backend.workbench_submission_telemetry().gpu_wall_ns.saturating_sub(gpu_ns_before);
    let token_refs: Vec<_> =
        if capture_activations || capture_replay { ticks.iter().map(|(_, t)| t).collect() } else { Vec::new() };
    let activations =
        if capture_activations { backend.capture_slot_activations_batch(&token_refs)? } else { Vec::new() };
    let encoded_inputs_batch =
        if capture_replay { backend.capture_slot_encoded_inputs_batch(&token_refs)? } else { Vec::new() };
    let t2 = prof.then(Instant::now);

    let hw_gen = backend.hardware_receipt().generation;
    let (mut throttled, mut tokens, mut raw_ticks) =
        (Vec::with_capacity(rooms.len()), Vec::with_capacity(rooms.len()), Vec::with_capacity(rooms.len()));
    for (i, ((room, &h), (tick, tok))) in rooms.iter_mut().zip(handles).zip(ticks).enumerate() {
        if tok.handle() != h || tok.room_index() != i || tok.eval_revision() != revision {
            return Err("inference row identity changed".into());
        }
        room.sampling.counter = room.sampling.counter.checked_add(1).ok_or("sampler exhausted")?;
        throttled.push(
            tick.work.counters.microsteps < u32::from(room.residents[&room.actor.raw()].phenotype.microstep_count()),
        );
        raw_ticks.push(tick);
        tokens.push(tok);
    }
    let ts_all = prof.then(Instant::now);
    let seal_args: Vec<_> = prepared.into_iter().zip(raw_ticks).zip(&tokens).collect();
    let mut evidence = par_rooms(n_threads, rooms, seal_args, "seal", |r, ((frame, tick), tok)| {
        r.seal_with_generation(hw_gen, frame, tick, tok, capture_replay)
    })?;
    let tb_all = prof.then(Instant::now);

    let mut bound = Vec::with_capacity(rooms.len());
    for (i, (((room, &h), row), tok)) in rooms.iter().zip(handles).zip(&evidence).zip(tokens).enumerate() {
        if matches!(plasticity, WorkbenchPlasticity::Active) {
            let rec = room.world.organism_registry().get(room.actor).ok_or("actor missing")?;
            let dev = learning_development_at(rec, row.patch.outcome().outcome_tick)?;
            backend.bind_workbench_learning_development(
                h,
                &dev,
                room.residents[&room.actor.raw()].compiler_inputs.genome().plasticity_parameters(),
            )?;
        }
        bound.push(backend.bind_workbench_sealed_outcome(tok, i, h, row.patch.clone())?);
    }
    for (row, act) in evidence.iter_mut().zip(activations) {
        row.activation = Some(act);
    }
    for (row, enc) in evidence.iter_mut().zip(encoded_inputs_batch) {
        if let Some(cap) = row.replay_capture.as_mut() {
            cap.encoded_inputs = enc;
        }
    }
    let t3 = prof.then(Instant::now);
    let receipts = backend.apply_workbench_outcome_batch(bound, plasticity)?;
    let t4 = prof.then(Instant::now);

    let finish_args: Vec<_> = evidence.iter().zip(receipts).zip(throttled).collect();
    par_rooms(n_threads, rooms, finish_args, "finish", |r, ((row, rec), thr)| r.finish(&row.patch, rec, thr))?;

    if let (Some(t0), Some(t1), Some(t2), Some(ts), Some(tb), Some(t3), Some(t4)) = (t0, t1, t2, ts_all, tb_all, t3, t4)
    {
        let p = &WORKBENCH_PROFILE;
        p.calls.fetch_add(1, AtomicOrdering::Relaxed);
        p.rooms_ticked.fetch_add(rooms.len() as u64, AtomicOrdering::Relaxed);
        add_atomic_ns(&p.prepare_ns, t1.duration_since(t0));
        add_atomic_ns(&p.gpu_tick_ns, t2.duration_since(t1));
        p.gpu_inner_wall_ns.fetch_add(gpu_ns_delta, AtomicOrdering::Relaxed);
        add_atomic_ns(&p.seal_ns, tb.duration_since(ts));
        add_atomic_ns(&p.bind_ns, t3.duration_since(tb));
        add_atomic_ns(&p.gpu_apply_ns, t4.duration_since(t3));
        add_atomic_ns(&p.finish_ns, t4.elapsed());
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
        &alife_core::BrainActivityPolicyV1::production_current(),
    )?;
    let sampling = checked.exact.private_training_sampling.as_ref().ok_or("saved private sampler missing")?;
    if live_policy::decode_sampling(sampling)? != expected_sampling {
        return Err("saved private sampler differs from training authority".into());
    }
    let mut world = save.restore_headless_world()?;
    let record = world.organism_registry().get(brain.organism_id).ok_or("saved organism missing")?;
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
            legacy_nano512_compatibility_receipt: brain.legacy_nano512_compatibility_receipt.as_ref(),
        }),
    )?;
    ResidentNeuralReceptors::compile(&authority.phenotype)?;
    GpuSleepScheduler::restore(sleep_consolidation_config_for(&checked.phenotype)?, checked.exact.sleep_state)?;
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

#[cfg(all(test, feature = "gpu-tests"))]
pub(crate) fn produce_workbench_fixture(backend: GpuClosedLoopBackend, root: &Path) -> Result<std::path::PathBuf> {
    use alife_training::{
        AdamWConfig, CheckpointSeedsV1, CurrentTrainingCheckpointV1, FoundationTrainerCheckpoint,
        FoundationTrainingBackendV1, FoundationTrainingHandoffV1, PpoValueHeadCheckpoint, SameIndividualProgressV1,
        StageTrainableMask,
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
    options.training_sampling =
        Some(GpuTrainingSamplingConfig { seed: 419, counter: 3, temperature: 0.75, demonstrator: None });
    let mut runtime = GpuLiveBrainRuntime::new_profiled_with_parameters_and_archive(
        backend,
        game.world,
        seed,
        config.brain_class,
        config.sensor_profile,
        options,
        None,
    )?;
    let mut rc = RuntimeConfig::deterministic_default(seed, config.brain_class);
    rc.features.gpu_backend_enabled = true;
    let base = PortableSaveFile::from_headless_world(
        "workbench-disposable-fixture",
        runtime.world(),
        rc,
        AssetManifest::empty(),
        game.creatures,
    )?;
    let (assets, save_path) = (root.join("world-assets"), root.join("world.json"));
    std::fs::create_dir(&assets)?;
    runtime.attach_durable_checkpoint_boundary(&save_path, &assets, base)?;
    let inputs = runtime.live_foundation_compiler_inputs(actor)?.clone();
    let asset = inputs.n2048_candidate_asset().unwrap();
    let transition = alife_core::N2048LivePolicyTransition::adopt_existing_policy(&inputs, 7, asset.clone())?;
    let exact = runtime.capture_portable_checkpoint()?;
    GpuDurableSaveManifest::publish_snapshot(&save_path, &assets, &exact)?;
    runtime.rebind_durable_checkpoint_boundary(&save_path, &assets, &exact)?;
    runtime.install_live_foundation_policy(actor, &transition)?;
    for _ in 0..3 {
        runtime.tick()?;
    }
    let (tick, sample) = (runtime.world.tick().raw(), runtime.training.sampling.unwrap());
    let exact = runtime.capture_portable_checkpoint()?;
    GpuDurableSaveManifest::publish_snapshot(&save_path, &assets, &exact)?;
    drop(runtime);

    let life = crate::foundation_training_cycle::current::life::capture(root)?;
    let pheno = transition.previous_phenotype();
    let count = pheno.synapses().len();
    let mut actor_head = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: pheno.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: 3,
        config: AdamWConfig::default(),
        stage_mask: StageTrainableMask::from_synapse_indices(pheno, &[1])?,
        weights: pheno.synapses().iter().map(|s| s.genetic_weight()).collect(),
        first_moment: vec![0.0; count],
        second_moment: vec![0.0; count],
        update_ages: vec![0; count],
    };
    let value = PpoValueHeadCheckpoint {
        feature_count: pheno.neuron_count(),
        optimizer_step: 3,
        parameters: vec![0.0; (pheno.neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(7),
    };
    let origin = FoundationTrainingBackendV1::NativeCpu;
    let seeds = CheckpointSeedsV1 {
        historical_freshness: "unknown".into(),
        excluded_ranges: vec![[seed, seed + 1]],
        pending_range: None,
    };
    let base_cp = CurrentTrainingCheckpointV1 {
        schema_version: 1,
        seed,
        founder_seed_base: seed,
        seeds: seeds.clone(),
        handoff: FoundationTrainingHandoffV1::new(origin, 7, inputs.clone(), actor_head.clone(), value.clone())?,
        life: Some(life.clone()),
        same_individual: None,
        terminal_disposition: None,
        training_attempt_origin: None,
        new_life_origin: None,
    };
    actor_head.phenotype_hash = transition.next_phenotype().phenotype_hash();
    let marked = base_cp.same_individual_successor(
        &base_cp.encode()?,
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
