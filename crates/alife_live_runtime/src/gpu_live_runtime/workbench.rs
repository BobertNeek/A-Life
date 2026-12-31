//! Shares awake world authority and canonical cognition preparation with the
//! live runtime while keeping independent workbench room state out of production.
use super::*;
use alife_gpu_backend::{
    GpuTrainingSamplingConfig, GpuTypedCutSnapshot, PreselectedGpuAdapter, WorkbenchPlasticity,
    WorkbenchPressureControl, WorkbenchTickInput,
};
use rayon::prelude::*;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone)]
pub struct WorkbenchRoom {
    pub world: HeadlessWorld,
    pub actor: OrganismId,
    pub sampling: GpuTrainingSamplingConfig,
    sensor_profile: SensorProfile,
    residents: BTreeMap<u64, ResidentCognition>,
    memory: MemorySidecarState,
    topology: TopologySidecar,
    pub biochemical_atp: bool,
}

pub struct DecisionEvidenceRow {
    pub tick: u64,
    pub behavior: alife_gpu_backend::GpuTrainingRolloutReceipt,
    pub candidates: Vec<alife_core::ActionCandidate>,
    pub patch: ExperiencePatch,
    pub activation: Option<alife_gpu_backend::WorkbenchActivation>,
    pub brain_atp_q16: u32,
    pub microsteps: u8,
}

impl GpuLiveBrainRuntime {
    pub fn restore_workbench_audited_continuous_wake(
        backend: GpuClosedLoopBackend,
        directory: &Path,
        sampling: GpuTrainingSamplingConfig,
    ) -> Result<Self> {
        let (save_path, asset_root) = (directory.join("world.json"), directory.join("world-assets"));
        let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root)?;
        let journal = durable.load_sleep_transaction_journal(&loaded)?;
        let save = &loaded.save;
        validate_workbench_save_envelope(save, save.deterministic_seed)?;
        bail_if!(!journal.entries.is_empty(), "workbench requires an empty sleep journal".into());
        let world = save.restore_headless_world()?;
        let store = GpuCheckpointAssetStore::new(asset_root)?;
        let checkpoint = save.creatures[0].gpu_brain.clone().ok_or("GPU state missing")?;
        let mut runtime = Self::restore_with_checkpoint_options(
            backend,
            world,
            save.deterministic_seed,
            BrainScaleTier::Standard2048,
            &store,
            &save.assets,
            &[checkpoint],
            GpuLiveRuntimeConstructionOptions::workbench(sampling),
        )?;
        runtime.canonical_save_id = Some(save.save_id.clone());
        runtime.appearances.seed_saved(&save.creatures)?;
        runtime.rebind_durable_checkpoint_boundary(&save_path, store.root(), save)?;
        Ok(runtime)
    }

    pub fn workbench_import_cut(&mut self, actor: OrganismId) -> Result<(WorkbenchRoom, GpuTypedCutSnapshot)> {
        let raw = actor.raw();
        let handle = *self.handles.get(&raw).ok_or("GPU handle missing")?;
        let gpu = self.backend.capture_portable_typed_cut_from_production(handle, self.world.tick())?;
        Ok((
            WorkbenchRoom {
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

    pub fn workbench_pressure(&self, completed_gpu_time_ns: u64) -> WorkbenchPressureControl {
        WorkbenchPressureControl {
            completed_gpu_time_ns,
            logical_heap_used_bytes: self.backend.admission_receipt().logical_committed_bytes,
            logical_heap_capacity_bytes: self.backend.runtime_budget().logical_neural_heap_budget_bytes,
        }
    }
}

pub fn validate_workbench_save_envelope(save: &PortableSaveFile, seed: u64) -> Result<()> {
    bail_if!(
        save.creatures.len() != 1
            || save.deterministic_seed != seed
            || save.config.deterministic_seed != seed
            || save.config.brain_class != BrainScaleTier::Standard2048
            || save.config.brain_policy.policy != alife_core::PolicyBackend::NeuralClosedLoopGpu,
        "workbench requires a single saved N2048 GPU life with matching seed".into()
    );
    let creature = &save.creatures[0];
    let brain = creature.gpu_brain.as_ref().ok_or("saved GPU brain missing")?;
    bail_if!(
        creature.brain_class != BrainScaleTier::Standard2048
            || brain.sleep.phase != SleepPhase::Awake
            || brain.sleep.consolidation != ConsolidationState::None
            || brain.live_structural_topology.is_none()
            || brain.exact_cognitive_state.is_none()
            || brain.pending_eligibility.is_some()
            || brain.pending_experience_transaction.is_some()
            || brain.memory.retained_learning.is_some(),
        "workbench requires an awake, quiescent v6 GPU checkpoint".into()
    );
    bail_if!(
        brain.learning_transaction_generation == u64::MAX
            || brain.active_weight_generation == u64::MAX
            || brain.throttle_replay.next_sequence_cursor == u64::MAX
            || save.world.tick.raw() == u64::MAX
            || brain
                .throttle_replay
                .last_world_atp_tick
                .is_some_and(|l| l != save.world.tick.raw() && l.checked_add(1) != Some(save.world.tick.raw())),
        "saved cognition has no first-tick counter headroom or has a stale ATP cursor".into()
    );
    Ok(())
}

impl WorkbenchRoom {
    pub fn alive(&self) -> bool {
        self.world.organism_registry().get(self.actor).is_some_and(|r| r.lifecycle().is_alive())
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
        synchronize_resident_from_record(res, record, tick)?;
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
        Ok(backend.memory_context_slot(handle, self.actor, self.sensor_profile)?)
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
        (prepared, _upload): InferenceRow,
        mut tick: GpuClosedLoopTick,
        token: &alife_gpu_backend::WorkbenchRowToken,
    ) -> Result<DecisionEvidenceRow> {
        let behavior = tick.training_rollout.take().ok_or("GPU sampler evidence missing")?;
        let candidates = prepared.frame.candidates().to_vec();
        let (brain_atp_q16, microsteps) = (tick.pressure.brain_atp_fraction_q16, tick.throttle.microsteps);
        let row = GpuLiveBrainRuntime::prepare_selection_core(&self.residents, hw_generation, prepared, tick)?;
        let tick = row.frame.tick().raw();
        let sealed = seal_selection_in_world(
            &mut MotorSealWorld::Single(&mut self.world),
            &mut self.residents,
            0,
            GpuLiveRuntimeConstructionOptions::production().cognitive_work_cost_policy,
            false,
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
        self.memory.observe_sealed_patch_runtime(patch)?;
        self.topology.observe_sealed_patch_and_advance_lifecycle(patch, tick)?;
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
        advance_and_synchronize_authority(
            &mut self.world,
            &mut self.residents,
            tick,
            &BTreeMap::new(),
            &BTreeSet::new(),
            false,
        )?;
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

    pub fn has_heard_tokens(&self) -> Result<bool> {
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
    bail_if!(args.len() != rooms.len(), format!("{worker_name} argument count does not match room count").into());
    let Some(pool) = cpu_preparation::worker_pool(n_threads.min(rooms.len())) else {
        return rooms.iter_mut().zip(args).map(|(r, a)| f(r, a)).collect();
    };
    let grain = rooms.len().div_ceil(n_threads);
    let f = &f;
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

pub fn tick_rooms(
    backend: &mut GpuClosedLoopBackend,
    rooms: &mut [&mut WorkbenchRoom],
    handles: &[GpuBrainHandle],
    revision: u64,
    pressure: WorkbenchPressureControl,
    plasticity: WorkbenchPlasticity,
    capture_activations: bool,
) -> Result<Vec<DecisionEvidenceRow>> {
    bail_if!(rooms.is_empty() || rooms.len() != handles.len(), "invalid workbench wave".into());
    let n_threads = workbench_cpu_threads(rooms.len());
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
                    frame.frame.tick().raw().checked_add(1).ok_or(ContractError::NonMonotonicTick)?,
                ),
            })
        })
        .collect::<std::result::Result<Vec<_>, ContractError>>()?;

    let ticks = backend.tick_workbench_batch(&inputs, pressure)?;
    let activations = if capture_activations {
        let token_refs: Vec<_> = ticks.iter().map(|(_, t)| t).collect();
        backend.capture_slot_activations_batch(&token_refs)?
    } else {
        Vec::new()
    };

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
    let seal_args: Vec<_> = prepared.into_iter().zip(raw_ticks).zip(&tokens).collect();
    let mut evidence = par_rooms(n_threads, rooms, seal_args, "seal", |r, ((frame, tick), tok)| {
        r.seal_with_generation(hw_gen, frame, tick, tok)
    })?;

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
    let receipts = backend.apply_workbench_outcome_batch(bound, plasticity)?;
    let finish_args: Vec<_> = evidence.iter().zip(receipts).zip(throttled).collect();
    par_rooms(n_threads, rooms, finish_args, "finish", |r, ((row, rec), thr)| r.finish(&row.patch, rec, thr))?;
    Ok(evidence)
}

pub fn preflight_workbench_restore(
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
    bail_if!(!record.lifecycle().is_alive(), "workbench requires a living organism".into());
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
    world.restore_tracked_object_states(vec![brain.tracked_objects.clone()])?;
    Ok(())
}
