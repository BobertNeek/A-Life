//! Native GPU-authoritative WGSL `vNext` BPTT + PPO bridge inside `hot_weight_workbench`.
use super::*;
use alife_gpu_backend::{
    closed_loop_buffers::GpuPhenotypeUpload, GpuTrainingRolloutReceipt, GpuTrainingSamplingConfig,
};
use alife_training::{
    train_recurrent_ppo_batched, AdamWConfig, FoundationTrainer, FoundationTrainerCheckpoint, PpoBatch, PpoBoundary,
    PpoConfig, PpoJointAction, PpoTrainingState, PpoTrainingWindow, PpoTransition, PpoValueHeadCheckpoint,
    StageTrainableMask, TrainingFrozenSynapse, TrainingInitialState, TrainingReplayCandidate, TrainingReplayTick,
    TrainingSequence, VNextReplayContext,
};

const MAX_CACHED_PPO_ROLLOUTS: usize = 8;

struct PpoRollbackSnapshot {
    actor: FoundationTrainerCheckpoint,
    value: PpoValueHeadCheckpoint,
    policy: Arc<Policy>,
    policy_version: u64,
}

struct CachedPpoRoom {
    room_id: String,
    sequence: TrainingSequence,
    vnext_context: VNextReplayContext,
    actions: Vec<PpoJointAction>,
    live_logits: Vec<Vec<f32>>,
    alive_at_end: bool,
}

struct CachedPpoRollout {
    policy_version: u64,
    temperature: f32,
    rooms: Vec<CachedPpoRoom>,
}

pub(super) struct PpoSessionState {
    trainer: FoundationTrainer,
    trainer_phenotype_hash: alife_core::PhenotypeHash,
    value_state: PpoTrainingState,
    base_weights: Vec<f32>,
    mask_trainable_count: usize,
    policy_version: u64,
    rollouts: BTreeMap<String, CachedPpoRollout>,
    rollback: Option<PpoRollbackSnapshot>,
}

macro_rules! fn_defaults {
    ($($name:ident : $ty:ty = $val:expr),* $(,)?) => { $(fn $name() -> $ty { $val })* };
}
fn_defaults! {
    default_ppo_temperature: f32 = 1.0, default_ppo_epochs: u32 = 2,
    default_clip_ratio: f32 = 0.2, default_target_kl: f32 = 0.025,
    default_entropy_coeff: f32 = 0.005, default_value_coeff: f32 = 0.5,
    default_discount_hl: f32 = 12.0, default_gae_hl: f32 = 6.0,
    default_center_adv: bool = true, default_effective_batch: usize = 4, default_true: bool = true,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PpoInitArgs {
    pub expected_revision: DecimalU64,
    pub framework_mask_path: Option<PathBuf>,
    #[serde(default)]
    pub learning_rate: Option<f32>,
    #[serde(default)]
    pub weight_decay: Option<f32>,
    #[serde(default)]
    pub gradient_clip: Option<f32>,
    #[serde(default = "default_true")]
    pub unlock_approach_steer: bool,
    #[serde(default)]
    pub reset_if_initialized: bool,
}

#[derive(Debug, Serialize)]
pub struct PpoInitResult {
    revision: DecimalU64,
    policy_version: DecimalU64,
    total_synapses: usize,
    trainable_synapses: usize,
    locked_synapses: usize,
    vnext_enabled: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PpoCollectArgs {
    pub cut_id: String,
    pub rollout_id: String,
    pub room_ids: Option<Vec<String>>,
    pub max_decisions: usize,
    pub max_world_ticks: usize,
    #[serde(default = "default_ppo_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub sample_seed: u32,
    pub controlled_gpu_time_ns: Option<DecimalU64>,
    #[serde(default)]
    pub include_decision_traces: bool,
}

#[derive(Debug, Serialize)]
pub struct PpoCollectResult {
    rollout_id: String,
    policy_version: DecimalU64,
    temperature: f32,
    captured_rooms: usize,
    captured_steps: usize,
    evaluation: EvaluateResult,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PpoUpdateArgs {
    pub rollout_id: String,
    /// Per-room scalar reward per decision step (`len == captured_steps_for_room`).
    pub rewards_by_room: BTreeMap<String, Vec<f32>>,
    #[serde(default = "default_ppo_epochs")]
    pub epochs: u32,
    #[serde(default = "default_clip_ratio")]
    pub clip_ratio: f32,
    #[serde(default = "default_target_kl")]
    pub target_kl: f32,
    #[serde(default = "default_entropy_coeff")]
    pub entropy_coefficient: f32,
    #[serde(default = "default_value_coeff")]
    pub value_coefficient: f32,
    #[serde(default = "default_discount_hl")]
    pub discount_half_life_seconds: f32,
    #[serde(default = "default_gae_hl")]
    pub gae_half_life_seconds: f32,
    #[serde(default = "default_center_adv")]
    pub center_advantages: bool,
    #[serde(default = "default_effective_batch")]
    pub effective_batch_size: usize,
    #[serde(default)]
    pub learning_rate: Option<f32>,
    #[serde(default)]
    pub weight_decay: Option<f32>,
    #[serde(default)]
    pub value_learning_rate: Option<f32>,
    #[serde(default = "default_true")]
    pub discard_rollout: bool,
}

#[derive(Debug, Serialize)]
pub struct PpoUpdateResult {
    pub batch_b: usize,
    revision: DecimalU64,
    policy_version: DecimalU64,
    completed_epochs: u32,
    stopped_for_kl: bool,
    mean_kl_before_updates: Vec<f32>,
    actor_optimizer_step: u32,
    value_optimizer_step: u32,
    changed_weights: usize,
    max_abs_delta_from_base: f32,
    mean_return: f32,
}

#[derive(Debug, Serialize)]
pub struct PpoRollbackResult {
    revision: DecimalU64,
    policy_version: DecimalU64,
    actor_optimizer_step: u32,
    value_optimizer_step: u32,
}

fn ppo_init_result(s: &Session, pv: u64, trainable: usize) -> PpoInitResult {
    let total = s.current.phenotype.synapses().len();
    PpoInitResult {
        revision: DecimalU64(s.revision),
        policy_version: DecimalU64(pv),
        total_synapses: total,
        trainable_synapses: trainable,
        locked_synapses: total.saturating_sub(trainable),
        vnext_enabled: s.current.vnext_config.is_enabled() || !s.current.vnext_sparse_edges.is_empty(),
    }
}

fn build_joint_action(b: &GpuTrainingRolloutReceipt) -> Result<PpoJointAction> {
    let count =
        u16::try_from(b.forced_motor_slots.len()).map_err(|_| Error::request("PPO candidate count overflow"))?;
    let act = PpoJointAction {
        candidate_count: count,
        representative_mask: b.representative_mask,
        motor_masks: b.motor_masks,
        representative: b.representative_index,
        forced_slots: b.forced_motor_slots.iter().copied().map(Some).collect(),
        motor_candidates: b.motor_indices.map(|i| (i != u16::MAX).then_some(i)),
        old_joint_log_probability: req(b.on_policy_log_probability())?,
        temperature: b.sampling.temperature,
    };
    req(act.validate(b.sampling.temperature))?;
    Ok(act)
}

fn extract_weight_offsets(
    run: &scenario::RoomRun,
    trainer_phenotype: &BrainPhenotype,
    upload: &GpuPhenotypeUpload,
    life_w: &[u32],
    fast_w: &[u32],
) -> Result<(Vec<f32>, Vec<TrainingFrozenSynapse>)> {
    let base_n = trainer_phenotype.synapses().len();
    if life_w.len() < base_n || fast_w.len() != life_w.len() {
        return Err(Error::request("cut snapshot weight bank length mismatch").room(&run.id));
    }
    let topo = &run.gpu.topology;
    let (mut slots, mut frozen) = (Vec::new(), Vec::new());
    if life_w.len() > base_n {
        for target in 0..topo.neuron_count {
            let (b, e) =
                (topo.target_offsets[target as usize] as usize, topo.target_offsets[target as usize + 1] as usize);
            for c in b..e {
                let ab = topo.alpha_bits[c];
                if ab != (-0.0_f32).to_bits() {
                    continue;
                }
                let route = topo.route_indices[c];
                let proj = &trainer_phenotype.projections()[route as usize];
                let eff_w = f32::from_bits(topo.genetic_weight_bits[c])
                    + f32::from_bits(life_w[c])
                    + f32::from_bits(ab) * f32::from_bits(fast_w[c]);
                slots.push(c);
                frozen.push(TrainingFrozenSynapse {
                    source: topo.source_indices[c],
                    target,
                    route,
                    cadence: u32::from(proj.update_cadence().raw()),
                    effective_weight: eff_w,
                });
            }
        }
        if slots.len() != life_w.len() - base_n {
            return Err(Error::request(format!(
                "live structural synapse count mismatch: found {} vs expected {}",
                slots.len(),
                life_w.len() - base_n
            ))
            .room(&run.id));
        }
    }
    let genetic_slots = (!slots.is_empty())
        .then(|| -> Result<Vec<usize>> {
            let mut idx = Vec::with_capacity(base_n);
            let mut added = slots.iter().copied().peekable();
            for slot in 0..life_w.len() {
                if added.peek() == Some(&slot) {
                    added.next();
                } else {
                    idx.push(slot);
                }
            }
            if idx.len() != base_n || added.next().is_some() {
                return Err(Error::request("incomplete live structural slot mapping").room(&run.id));
            }
            Ok(idx)
        })
        .transpose()?;
    let offsets = trainer_phenotype
        .synapses()
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let local = upload.canonical_to_local_synapse[i] as usize;
            let slot = genetic_slots.as_ref().map_or(local, |idx| idx[local]);
            f32::from_bits(life_w[slot]) + s.alpha() * f32::from_bits(fast_w[slot])
        })
        .collect();
    Ok((offsets, frozen))
}

fn build_room_replay(
    run: &scenario::RoomRun,
    policy: &Policy,
    trainer_phenotype: &BrainPhenotype,
    trainer_phenotype_hash: alife_core::PhenotypeHash,
    upload: &GpuPhenotypeUpload,
) -> Result<CachedPpoRoom> {
    if run.replay_rows.is_empty() {
        return Err(Error::request("PPO room captured zero decision steps").room(&run.id));
    }
    let n = policy.phenotype.neuron_count() as usize;
    let parts = run.gpu.checkpoint.clone().into_parts();
    let act_bits = if parts.active_activation_side == 0 { &parts.activation_a_bits } else { &parts.activation_b_bits };
    if act_bits.len() != n || parts.neuron_homeostasis_bits.len() != n * 2 {
        return Err(Error::request("cut snapshot activation/homeostasis width mismatch").room(&run.id));
    }
    let activations: Vec<f32> = act_bits.iter().copied().map(f32::from_bits).collect();
    let (mut activity_ema, mut metabolic_load) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for pair in parts.neuron_homeostasis_bits.as_chunks::<2>().0 {
        activity_ema.push(f32::from_bits(pair[0]));
        metabolic_load.push(f32::from_bits(pair[1]));
    }
    let (life_w, fast_w) = if parts.active_weight_bank == 0 {
        (&parts.lifetime_bank_0_bits, &parts.fast_bank_0_bits)
    } else {
        (&parts.lifetime_bank_1_bits, &parts.fast_bank_1_bits)
    };
    let (offsets, frozen) = extract_weight_offsets(run, trainer_phenotype, upload, life_w, fast_w)?;
    let initial =
        TrainingInitialState { activations, activity_ema, metabolic_load, dendrites: policy.branches.clone() };
    let vnext_context = VNextReplayContext {
        config: policy.vnext_config,
        sparse_edges: policy.vnext_sparse_edges.iter().map(|e| (e.source, e.target, e.weight)).collect(),
        initial_kv_scratchpad: run.gpu.topology.v11_checkpoint.vnext_kv_scratchpad.clone(),
    };
    let (route_count, len) = (policy.phenotype.projections().len(), run.replay_rows.len());
    let (mut ticks, mut actions, mut live_logits) =
        (Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len));
    for row in &run.replay_rows {
        let mut enabled_routes = vec![false; route_count];
        for &rid in &row.capture.enabled_route_ids {
            if let Some(slot) = enabled_routes.get_mut(usize::from(rid)) {
                *slot = true;
            }
        }
        let stride = row.behavior.decoder_input_stride;
        if row.candidate_families.len() != row.capture.innate_biases.len()
            || row.behavior.decoder_inputs.len() != row.candidate_families.len() * stride
            || stride > 54
        {
            return Err(Error::request("captured decoder input shape mismatch").room(&run.id));
        }
        let candidates = row
            .candidate_families
            .iter()
            .zip(&row.capture.innate_biases)
            .enumerate()
            .map(|(ci, (&family, &innate_bias))| {
                let mut decoder_inputs = [0.0f32; 54];
                decoder_inputs[..stride].copy_from_slice(&row.behavior.decoder_inputs[ci * stride..(ci + 1) * stride]);
                TrainingReplayCandidate { memory_readout: None, family, decoder_inputs, innate_bias }
            })
            .collect();
        ticks.push(TrainingReplayTick {
            encoded_inputs: row.capture.encoded_inputs.clone(),
            projection_gain: row.capture.projection_gain,
            local_threshold_shift: row.capture.local_threshold_shift,
            microstep_count: u32::from(row.microsteps),
            enabled_routes,
            effective_weight_offsets: offsets.clone(),
            structural_synapses: frozen.clone(),
            candidates,
        });
        actions.push(build_joint_action(&row.behavior)?);
        live_logits.push(row.behavior.logits.clone());
    }
    let sequence = TrainingSequence {
        phenotype_hash: trainer_phenotype_hash,
        initial,
        ticks,
        burn_in_ticks: 0,
        memory_candidate_gain: trainer_phenotype
            .candidate_decoder()
            .memory_channel()
            .map_or(0.0, |p| p.max_candidate_gain()),
    };
    sequence
        .validate_for_vnext(trainer_phenotype, Some(&vnext_context))
        .map_err(|e| Error::request(format!("vNext sequence validation failed: {e}")).room(&run.id))?;
    Ok(CachedPpoRoom {
        room_id: run.id.clone(),
        sequence,
        vnext_context,
        actions,
        live_logits,
        alive_at_end: run.room.alive(),
    })
}

fn logit_parity_diagnostic(
    trainer: &mut FoundationTrainer,
    rooms: &[CachedPpoRoom],
    err: impl std::fmt::Display,
) -> Error {
    let mut diag = format!("WGSL vNext PPO cohort failed: {err}");
    for room in rooms {
        let _ = trainer.set_vnext_context(Some(room.vnext_context.clone()));
        if let Ok(eval) = trainer.evaluate_replay(&room.sequence) {
            let (mut worst_t, mut worst_d) = (0usize, 0.0_f32);
            for (t, (rep, live)) in eval.candidate_logits.iter().zip(&room.live_logits).enumerate() {
                for (&a, &b) in rep.iter().zip(live) {
                    let d = (a - b).abs();
                    if d > worst_d {
                        (worst_d, worst_t) = (d, t);
                    }
                }
            }
            diag.push_str(&format!(" | room={} worst_logit_d={worst_d:.5}@t{worst_t}", room.room_id));
        }
    }
    Error::request(diag)
}

impl HotWeightWorkbench {
    pub fn ppo_init(&mut self, args: PpoInitArgs) -> Result<PpoInitResult> {
        let s = self.session_mut()?;
        s.expect_revision(args.expected_revision)?;
        if let Some(ppo) = s.ppo.as_ref().filter(|_| !args.reset_if_initialized) {
            return Ok(ppo_init_result(s, ppo.policy_version, ppo.mask_trainable_count));
        }
        let phenotype = Arc::clone(&s.current.phenotype);
        let mask = if let Some(path) = &args.framework_mask_path {
            let raw = fs::read_to_string(path)?;
            StageTrainableMask::from_framework_mask_json_with_options(&phenotype, &raw, args.unlock_approach_steer)
                .map_err(|e| Error::request(format!("invalid framework mask JSON: {e}")))?
        } else {
            req(StageTrainableMask::all(&phenotype))?
        };
        let trainable = mask.trainable_count();
        let stage = s.base.inputs.n2048_candidate_asset().expect("marked asset").manifest().training_stage();
        let asset = req(FoundationWeightAsset::from_trained_weights(&phenotype, s.current.weights_vec(), stage))?;
        let mut adamw = AdamWConfig::default();
        if let Some(lr) = args.learning_rate {
            adamw.learning_rate = lr;
        }
        if let Some(wd) = args.weight_decay {
            adamw.weight_decay = wd;
        }
        if let Some(gc) = args.gradient_clip {
            adamw.gradient_clip = gc;
        }
        req(adamw.validate())?;
        let staging = s.open_production_backend(s.profile, "backend_lost")?;
        let ts = alife_runtime::GpuAuthoritativeSession::new(staging, alife_runtime::GpuSessionConsumerKind::Training);
        let hash = phenotype.phenotype_hash();
        let trainer = FoundationTrainer::from_session(ts, (*phenotype).clone(), asset, mask, adamw)
            .map_err(|e| Error::request(format!("FoundationTrainer init failed: {e}")))?;
        let pv = s.source.handoff.policy_version.saturating_add(1);
        s.ppo = Some(PpoSessionState {
            trainer,
            trainer_phenotype_hash: hash,
            value_state: PpoTrainingState::default(),
            base_weights: s.base.weights_vec(),
            mask_trainable_count: trainable,
            policy_version: pv,
            rollouts: BTreeMap::new(),
            rollback: None,
        });
        Ok(ppo_init_result(s, pv, trainable))
    }

    pub fn ppo_collect(&mut self, args: PpoCollectArgs) -> Result<PpoCollectResult> {
        let ok = (1..=MAX_DECISIONS).contains(&args.max_decisions)
            && (1..=8192).contains(&args.max_world_ticks)
            && args.temperature.is_finite()
            && (0.01..=16.0).contains(&args.temperature)
            && !args.rollout_id.is_empty();
        ensure(ok, "invalid ppo_collect arguments")?;
        let s = self.session_mut()?;
        let (pv, hash) = {
            let ppo = s.ppo.as_ref().ok_or_else(|| Error::request("call ppo_init before ppo_collect"))?;
            (ppo.policy_version, ppo.trainer_phenotype_hash)
        };
        let (cut, selected) = s.select_cut_rooms(&args.cut_id, &args.room_ids)?;
        let (prior, current) = (Arc::clone(&cut.policy), Arc::clone(&s.current));
        let mut runs = collect_runs(cut, &selected, false);
        let before = s.backend_mut()?.workbench_submission_telemetry();
        for (idx, run) in runs.iter_mut().enumerate() {
            let seed = args.sample_seed.wrapping_add((idx as u32).wrapping_mul(0x9e37_79b9))
                ^ (pv as u32).wrapping_mul(0x85eb_ca6b);
            run.room.sampling =
                GpuTrainingSamplingConfig { seed, counter: 0, temperature: args.temperature, demonstrator: None };
        }
        s.unpin()?;
        let cfg = WaveStepCfg {
            revision: s.revision,
            pressure: s.pressure(args.controlled_gpu_time_ns),
            plasticity: WorkbenchPlasticity::Frozen,
            emit: true,
            capture_activations: false,
            capture_replay: true,
        };
        s.run_unpinned_waves(&mut runs, &prior, &current, args.max_decisions.min(args.max_world_ticks), cfg)?;
        let tp = &s.base.phenotype;
        let upload = req(GpuPhenotypeUpload::try_from(tp.as_ref()))?;
        let (mut cached, mut steps) = (Vec::with_capacity(runs.len()), 0usize);
        for run in &runs {
            let cr = build_room_replay(run, &current, tp, hash, &upload)?;
            steps += cr.actions.len();
            cached.push(cr);
        }
        let outcomes = collect_outcomes(runs, args.include_decision_traces, false)?;
        let after = s.backend_mut()?.workbench_submission_telemetry();
        let ppo = s.ppo.as_mut().expect("checked");
        while ppo.rollouts.len() >= MAX_CACHED_PPO_ROLLOUTS {
            if let Some(oldest) = ppo.rollouts.keys().next().cloned() {
                ppo.rollouts.remove(&oldest);
            }
        }
        ppo.rollouts.insert(
            args.rollout_id.clone(),
            CachedPpoRollout { policy_version: pv, temperature: args.temperature, rooms: cached },
        );
        let captured_rooms = outcomes.len();
        let evaluation = s.build_evaluate_result(
            args.cut_id,
            WorkbenchPlasticity::Frozen,
            (false, false),
            outcomes,
            (before, after),
        );
        Ok(PpoCollectResult {
            rollout_id: args.rollout_id,
            policy_version: DecimalU64(pv),
            temperature: args.temperature,
            captured_rooms,
            captured_steps: steps,
            evaluation,
        })
    }

    pub fn ppo_update(&mut self, args: PpoUpdateArgs) -> Result<PpoUpdateResult> {
        let s = self.session_mut()?;
        let cur_policy = Arc::clone(&s.current);
        let ppo = s.ppo.as_mut().ok_or_else(|| Error::request("call ppo_init before ppo_update"))?;
        let discarded;
        let rollout = if args.discard_rollout {
            discarded = ppo.rollouts.remove(&args.rollout_id);
            discarded.as_ref()
        } else {
            ppo.rollouts.get(&args.rollout_id)
        }
        .ok_or_else(|| Error::request("unknown PPO rollout_id"))?;
        ensure(
            rollout.policy_version == ppo.policy_version,
            "stale PPO rollout policy_version does not match current trainer",
        )?;
        req(ppo.trainer.set_step_hyperparameters(args.learning_rate, args.weight_decay))?;
        let mut value_opt = AdamWConfig::default();
        if let Some(vlr) = args.value_learning_rate {
            value_opt.learning_rate = vlr;
        }
        let ppo_cfg = PpoConfig {
            clip_ratio: args.clip_ratio,
            epochs: args.epochs,
            target_kl: args.target_kl,
            entropy_coefficient: args.entropy_coefficient,
            value_coefficient: args.value_coefficient,
            discount_half_life_seconds: args.discount_half_life_seconds,
            gae_half_life_seconds: args.gae_half_life_seconds,
            temperature: rollout.temperature,
            value_optimizer: value_opt,
        };
        req(ppo_cfg.validate())?;
        let pre_actor = req(ppo.trainer.checkpoint())?;
        let pre_value = ppo.value_state.checkpoint(ppo.trainer.session()).ok();
        let dt = 1.0_f32 / (alife_world::WORLD_TICKS_PER_SECOND as f32).max(1.0);
        let selected: Vec<_> = rollout
            .rooms
            .iter()
            .enumerate()
            .filter_map(|(i, r)| args.rewards_by_room.get(&r.room_id).map(|rew| (i, r, rew)))
            .collect();
        let Some((_, first, _)) = selected.first() else {
            return Err(Error::request("rewards_by_room matched zero collected rooms"));
        };
        for (_, room, rewards) in &selected {
            if rewards.len() != room.actions.len() || rewards.is_empty() {
                return Err(Error::request(format!(
                    "reward length {} != captured steps {} for room {}",
                    rewards.len(),
                    room.actions.len(),
                    room.room_id
                )));
            }
            if rewards.iter().any(|r| !r.is_finite()) {
                return Err(Error::request("non-finite PPO reward").room(&room.room_id));
            }
        }
        // Rollout shares the policy's vNext topology; each room supplies its own opening KV state.
        let mut ctx = first.vnext_context.clone();
        ctx.initial_kv_scratchpad.clear();
        req(ppo.trainer.set_vnext_context(Some(ctx)))?;
        let seqs: Vec<_> = selected.iter().map(|(_, r, _)| &r.sequence).collect();
        let kvs: Vec<_> = selected.iter().map(|(_, r, _)| r.vnext_context.initial_kv_scratchpad.as_slice()).collect();
        let eff_batch = args.effective_batch_size.max(1).min(selected.len());
        let replay_w = req(ppo.trainer.replay_batch_size(&seqs, eff_batch))?;
        let mut frozen_vals = Vec::new();
        for (sq, kv) in seqs.chunks(replay_w).zip(kvs.chunks(replay_w)) {
            let vals = ppo
                .value_state
                .predict_values_batch(&mut ppo.trainer, sq, kv)
                .map_err(|e| Error::request(format!("GPU value prediction failed: {e}")))?;
            frozen_vals.extend(vals);
        }
        let (mut transitions, mut spans) = (Vec::new(), Vec::new());
        let mut rem = frozen_vals.as_slice();
        for (ti, room, rewards) in selected {
            let (vals, rest) = rem
                .split_at_checked(room.actions.len())
                .ok_or_else(|| Error::request("value prediction length mismatch"))?;
            rem = rest;
            let (start, last) = (transitions.len(), room.actions.len() - 1);
            for (si, ((act, &reward), &val)) in room.actions.iter().zip(rewards).zip(vals).enumerate() {
                let (boundary, next_value) = if si != last {
                    (PpoBoundary::Continuing, vals[si + 1])
                } else if !room.alive_at_end {
                    (PpoBoundary::Terminated, 0.0)
                } else {
                    (PpoBoundary::Truncated, val)
                };
                transitions.push(PpoTransition {
                    policy_version: rollout.policy_version,
                    trajectory_id: ti as u64,
                    step: si as u64,
                    action: act.clone(),
                    reward,
                    old_value: val,
                    next_value,
                    elapsed_seconds: dt,
                    boundary,
                });
            }
            spans.push((ti, start..transitions.len()));
        }
        ensure(rem.is_empty(), "value prediction length mismatch")?;
        let mut batch = req(PpoBatch::from_rollout(rollout.policy_version, transitions, ppo_cfg))?;
        if args.center_advantages {
            req(batch.center_actor_advantages())?;
        }
        let mean_return = batch.returns().iter().copied().sum::<f32>() / (batch.returns().len().max(1) as f32);
        let windows: Vec<_> = spans
            .into_iter()
            .map(|(ti, span)| {
                let room = &rollout.rooms[ti];
                Ok(PpoTrainingWindow {
                    sequence: room.sequence.clone(),
                    batch: req(batch.window(span))?,
                    auxiliary: None,
                    speech_targets: vec![None; room.sequence.ticks.len()],
                })
            })
            .collect::<Result<_>>()?;
        let pre_value = match pre_value {
            Some(c) => c,
            None => req(ppo.value_state.checkpoint(ppo.trainer.session()))?,
        };
        let receipt = train_recurrent_ppo_batched(
            &mut ppo.trainer,
            &mut ppo.value_state,
            &windows,
            eff_batch,
            &kvs,
            replay_w,
            ppo_cfg,
            rollout.policy_version,
        )
        .map_err(|e| logit_parity_diagnostic(&mut ppo.trainer, &rollout.rooms, e))?;
        let post = req(ppo.trainer.checkpoint())?;
        let (mut edits, mut max_delta) = (Vec::new(), 0.0_f32);
        for (i, (&bw, &nw)) in ppo.base_weights.iter().zip(&post.weights).enumerate() {
            if bw.to_bits() != nw.to_bits() {
                max_delta = max_delta.max((nw - bw).abs());
                edits.push(SynapseWeightEdit { index: i as u32, old_bits: bw.to_bits(), new_bits: nw.to_bits() });
            }
        }
        let changed_weights = edits.len();
        ppo.rollback = Some(PpoRollbackSnapshot {
            actor: pre_actor,
            value: pre_value,
            policy: Arc::clone(&cur_policy),
            policy_version: ppo.policy_version,
        });
        ppo.policy_version = ppo.policy_version.saturating_add(1);
        let new_pv = ppo.policy_version;
        let (inputs, phenotype) = s.compile_calibrated_policy(post.weights, false)?;
        let pr = s.commit_policy(Arc::new(Policy {
            inputs,
            phenotype,
            branches: cur_policy.branches.clone(),
            vnext_config: cur_policy.vnext_config,
            vnext_sparse_edges: cur_policy.vnext_sparse_edges.clone(),
            edits,
            scope: WeightEditScope::RecurrentAndDecoder,
            guardrails: cur_policy.guardrails,
        }))?;
        Ok(PpoUpdateResult {
            batch_b: replay_w,
            revision: pr.revision,
            policy_version: DecimalU64(new_pv),
            completed_epochs: receipt.completed_epochs,
            stopped_for_kl: receipt.stopped_for_kl,
            mean_kl_before_updates: receipt.mean_kl_before_updates,
            actor_optimizer_step: receipt.actor_optimizer_step,
            value_optimizer_step: receipt.value_optimizer_step,
            changed_weights,
            max_abs_delta_from_base: max_delta,
            mean_return,
        })
    }

    pub fn ppo_rollback(&mut self) -> Result<PpoRollbackResult> {
        let s = self.session_mut()?;
        let snap = s
            .ppo
            .as_mut()
            .ok_or_else(|| Error::request("call ppo_init before ppo_rollback"))?
            .rollback
            .take()
            .ok_or_else(|| Error::request("no PPO update available to roll back"))?;
        let ppo = s.ppo.as_mut().expect("checked");
        req(ppo.trainer.restore_checkpoint(&snap.actor))?;
        let value_step = snap.value.optimizer_step;
        ppo.value_state = req(PpoTrainingState::from_checkpoint(snap.value))?;
        ppo.policy_version = snap.policy_version;
        let actor_step = ppo.trainer.optimizer_step();
        let pr = s.commit_policy(snap.policy)?;
        Ok(PpoRollbackResult {
            revision: pr.revision,
            policy_version: DecimalU64(snap.policy_version),
            actor_optimizer_step: actor_step,
            value_optimizer_step: value_step,
        })
    }
}
