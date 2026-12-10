//! Native GPU-authoritative WGSL `vNext` BPTT + PPO bridge inside `hot_weight_workbench`.
//!
//! Enables exact-gradient PPO over the full unprotected plastic reserve (`>100,000` recurrent
//! and decoder synapses simultaneously) while strictly locking all protected R62 framework
//! neurons/synapses via `StageTrainableMask::from_framework_mask_json` and preserving all
//! `vNext` dendritic branches, sparse cross-lobe edges, silent inner speech, lexical mirror,
//! and multi-tick KV scratchpad dynamics bit-identically.
//!
//! RPC lifecycle:
//! 1. `ppo_init`: Opens a matching `Training` GPU session, parses `qualia.framework_mask.v1`,
//!    and initializes persistent `FoundationTrainer` + `PpoTrainingState`.
//! 2. `ppo_collect`: Runs a captured Crucible v2 cut with stochastic `temperature` + `seed`
//!    and zero-disk in-RAM replay capture (`encoded_inputs`, `GpuTrainingRolloutReceipt`,
//!    `VNextReplayContext`), caching the exact `TrainingSequence`s under `rollout_id`
//!    and returning the standard `EvaluateResult` rooms JSON for Crucible grading.
//! 3. `ppo_update`: Accepts per-room step rewards (`rewards_by_room`), computes GPU value
//!    predictions + GAE, runs `train_recurrent_ppo_cohort` with full WGSL `vNext`
//!    BPTT (including built-in `< 1e-3` forward log-prob parity check!), commits
//!    the updated weights into `Session.current`, and snapshots rollback state.
//! 4. `ppo_rollback`: Restores pre-update `FoundationTrainer` + `PpoTrainingState` + `Session.current`
//!    if Tier-0a/0b Self-Antigen Gate rejects the update.

use super::*;
use crate::gpu_live_runtime::workbench::tick_rooms_with_replay;
use alife_core::SynapseWeightEdit;
use alife_gpu_backend::{
    closed_loop_buffers::GpuPhenotypeUpload, GpuTrainingRolloutReceipt, GpuTrainingSamplingConfig,
};
use alife_training::{
    train_recurrent_ppo_batched, AdamWConfig, FoundationTrainer, FoundationTrainerCheckpoint,
    PpoBatch, PpoBoundary, PpoConfig, PpoJointAction, PpoTrainingState, PpoTrainingWindow,
    PpoTransition, PpoValueHeadCheckpoint, StageTrainableMask, TrainingFrozenSynapse,
    TrainingInitialState, TrainingReplayCandidate, TrainingReplayTick, TrainingSequence,
    VNextReplayContext,
};

const MAX_CACHED_PPO_ROLLOUTS: usize = 8;

pub(super) struct PpoRollbackSnapshot {
    actor: FoundationTrainerCheckpoint,
    value: PpoValueHeadCheckpoint,
    policy: Arc<Policy>,
    policy_version: u64,
}

pub(super) struct CachedPpoRoom {
    room_id: String,
    sequence: TrainingSequence,
    vnext_context: VNextReplayContext,
    actions: Vec<PpoJointAction>,
    live_logits: Vec<Vec<f32>>,
    alive_at_end: bool,
}

pub(super) struct CachedPpoRollout {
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

fn default_ppo_temperature() -> f32 {
    1.0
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

fn default_ppo_epochs() -> u32 {
    2
}
fn default_clip_ratio() -> f32 {
    0.2
}
fn default_target_kl() -> f32 {
    0.025
}
fn default_entropy_coeff() -> f32 {
    0.005
}
fn default_value_coeff() -> f32 {
    0.5
}
fn default_discount_hl() -> f32 {
    12.0
}
fn default_gae_hl() -> f32 {
    6.0
}
fn default_center_adv() -> bool {
    true
}
fn default_effective_batch() -> usize {
    4
}
fn default_true() -> bool {
    true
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

fn build_joint_action(behavior: &GpuTrainingRolloutReceipt) -> Result<PpoJointAction> {
    let count = u16::try_from(behavior.forced_motor_slots.len())
        .map_err(|_| Error::request("PPO candidate count overflow"))?;
    let old_logp = behavior
        .on_policy_log_probability()
        .map_err(Error::request)?;
    let action = PpoJointAction {
        candidate_count: count,
        representative_mask: behavior.representative_mask,
        motor_masks: behavior.motor_masks,
        representative: behavior.representative_index,
        forced_slots: behavior
            .forced_motor_slots
            .iter()
            .copied()
            .map(Some)
            .collect(),
        motor_candidates: behavior.motor_indices.map(|i| (i != u16::MAX).then_some(i)),
        old_joint_log_probability: old_logp,
        temperature: behavior.sampling.temperature,
    };
    action
        .validate(behavior.sampling.temperature)
        .map_err(Error::request)?;
    Ok(action)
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
    let phenotype = &policy.phenotype;
    let n = phenotype.neuron_count() as usize;
    let parts = run.gpu.checkpoint.clone().into_parts();
    let act_bits = if parts.active_activation_side == 0 {
        &parts.activation_a_bits
    } else {
        &parts.activation_b_bits
    };
    if act_bits.len() != n || parts.neuron_homeostasis_bits.len() != n * 2 {
        return Err(
            Error::request("cut snapshot activation/homeostasis width mismatch").room(&run.id),
        );
    }
    let activations: Vec<f32> = act_bits.iter().copied().map(f32::from_bits).collect();
    let mut activity_ema = Vec::with_capacity(n);
    let mut metabolic_load = Vec::with_capacity(n);
    for pair in parts.neuron_homeostasis_bits.chunks_exact(2) {
        activity_ema.push(f32::from_bits(pair[0]));
        metabolic_load.push(f32::from_bits(pair[1]));
    }
    let (lifetime_words, fast_words) = if parts.active_weight_bank == 0 {
        (&parts.lifetime_bank_0_bits, &parts.fast_bank_0_bits)
    } else {
        (&parts.lifetime_bank_1_bits, &parts.fast_bank_1_bits)
    };
    let base_syn_count = trainer_phenotype.synapses().len();
    if lifetime_words.len() < base_syn_count || fast_words.len() != lifetime_words.len() {
        return Err(Error::request("cut snapshot weight bank length mismatch").room(&run.id));
    }
    let topo = &run.gpu.topology;
    let mut structural_slots: Vec<usize> = Vec::new();
    let mut structural_synapses: Vec<TrainingFrozenSynapse> = Vec::new();
    if lifetime_words.len() > base_syn_count {
        for target in 0..topo.neuron_count {
            let begin = topo.target_offsets[target as usize] as usize;
            let end = topo.target_offsets[target as usize + 1] as usize;
            for cursor in begin..end {
                let alpha_bits = topo.alpha_bits[cursor];
                if alpha_bits != (-0.0_f32).to_bits() {
                    continue;
                }
                let route = topo.route_indices[cursor];
                let projection = &trainer_phenotype.projections()[route as usize];
                let genetic_weight = f32::from_bits(topo.genetic_weight_bits[cursor]);
                let alpha = f32::from_bits(alpha_bits);
                let eff_w = genetic_weight
                    + f32::from_bits(lifetime_words[cursor])
                    + alpha * f32::from_bits(fast_words[cursor]);
                structural_slots.push(cursor);
                structural_synapses.push(TrainingFrozenSynapse {
                    source: topo.source_indices[cursor],
                    target,
                    route,
                    cadence: u32::from(projection.update_cadence().raw()),
                    effective_weight: eff_w,
                });
            }
        }
        if structural_slots.len() != lifetime_words.len() - base_syn_count {
            return Err(Error::request(format!(
                "live structural synapse count mismatch: found {} vs expected {}",
                structural_slots.len(),
                lifetime_words.len() - base_syn_count
            ))
            .room(&run.id));
        }
    }
    let genetic_slot_indices: Option<Vec<usize>> = if structural_slots.is_empty() {
        None
    } else {
        let mut indices = Vec::with_capacity(base_syn_count);
        let mut added = structural_slots.iter().copied().peekable();
        for slot in 0..lifetime_words.len() {
            if added.peek().is_some_and(|&s| s == slot) {
                added.next();
            } else {
                indices.push(slot);
            }
        }
        if indices.len() != base_syn_count || added.next().is_some() {
            return Err(Error::request("incomplete live structural slot mapping").room(&run.id));
        }
        Some(indices)
    };
    let effective_weight_offsets: Vec<f32> = match &genetic_slot_indices {
        None => trainer_phenotype
            .synapses()
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let slot = upload.canonical_to_local_synapse[i] as usize;
                f32::from_bits(lifetime_words[slot]) + s.alpha() * f32::from_bits(fast_words[slot])
            })
            .collect(),
        Some(indices) => trainer_phenotype
            .synapses()
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let local = upload.canonical_to_local_synapse[i] as usize;
                let slot = indices[local];
                f32::from_bits(lifetime_words[slot]) + s.alpha() * f32::from_bits(fast_words[slot])
            })
            .collect(),
    };

    let initial = TrainingInitialState {
        activations,
        activity_ema,
        metabolic_load,
        dendrites: policy.branches.clone(),
    };

    let vnext_context = VNextReplayContext {
        config: policy.vnext_config,
        sparse_edges: policy
            .vnext_sparse_edges
            .iter()
            .map(|e| (e.source, e.target, e.weight))
            .collect(),
        initial_kv_scratchpad: run.gpu.topology.v11_checkpoint.vnext_kv_scratchpad.clone(),
    };

    let route_count = phenotype.projections().len();
    let mut ticks = Vec::with_capacity(run.replay_rows.len());
    let mut actions = Vec::with_capacity(run.replay_rows.len());
    let mut live_logits = Vec::with_capacity(run.replay_rows.len());

    for row in &run.replay_rows {
        let mut enabled_routes = vec![false; route_count];
        for &route_id in &row.capture.enabled_route_ids {
            if let Some(slot) = enabled_routes.get_mut(usize::from(route_id)) {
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
        let mut candidates = Vec::with_capacity(row.candidate_families.len());
        for (c_idx, (&family, &innate_bias)) in row
            .candidate_families
            .iter()
            .zip(&row.capture.innate_biases)
            .enumerate()
        {
            let slice = &row.behavior.decoder_inputs[c_idx * stride..(c_idx + 1) * stride];
            let mut decoder_inputs = [0.0f32; 54];
            decoder_inputs[..stride].copy_from_slice(slice);
            candidates.push(TrainingReplayCandidate {
                memory_readout: None,
                family,
                decoder_inputs,
                innate_bias,
            });
        }
        ticks.push(TrainingReplayTick {
            encoded_inputs: row.capture.encoded_inputs.clone(),
            projection_gain: row.capture.projection_gain,
            local_threshold_shift: row.capture.local_threshold_shift,
            microstep_count: u32::from(row.microsteps),
            enabled_routes,
            effective_weight_offsets: effective_weight_offsets.clone(),
            structural_synapses: structural_synapses.clone(),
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
        .map_err(|e| {
            Error::request(format!("vNext sequence validation failed: {e}")).room(&run.id)
        })?;

    Ok(CachedPpoRoom {
        room_id: run.id.clone(),
        sequence,
        vnext_context,
        actions,
        live_logits,
        alive_at_end: run.room.alive(),
    })
}

impl HotWeightWorkbench {
    pub fn ppo_init(&mut self, args: PpoInitArgs) -> Result<PpoInitResult> {
        let session = self.session_mut()?;
        session.expect_revision(args.expected_revision)?;
        if let Some(ppo) = session.ppo.as_ref().filter(|_| !args.reset_if_initialized) {
            let total = session.current.phenotype.synapses().len();
            return Ok(PpoInitResult {
                revision: DecimalU64(session.revision),
                policy_version: DecimalU64(ppo.policy_version),
                total_synapses: total,
                trainable_synapses: ppo.mask_trainable_count,
                locked_synapses: total.saturating_sub(ppo.mask_trainable_count),
                vnext_enabled: session.current.vnext_config.is_enabled()
                    || !session.current.vnext_sparse_edges.is_empty(),
            });
        }

        let phenotype = session.current.phenotype.clone();
        let total = phenotype.synapses().len();
        let mask = if let Some(mask_path) = &args.framework_mask_path {
            let raw = fs::read_to_string(mask_path)?;
            StageTrainableMask::from_framework_mask_json_with_options(
                &phenotype,
                &raw,
                args.unlock_approach_steer,
            )
            .map_err(|e| Error::request(format!("invalid framework mask JSON: {e}")))?
        } else {
            StageTrainableMask::from_synapse_indices(
                &phenotype,
                &(0..total as u32).collect::<Vec<_>>(),
            )
            .map_err(Error::request)?
        };
        let trainable_count = mask.trainable_count();
        let current_weights: Vec<f32> = phenotype
            .synapses()
            .iter()
            .map(|s| s.genetic_weight())
            .collect();
        let stage = session
            .base
            .inputs
            .n2048_candidate_asset()
            .expect("marked asset")
            .manifest()
            .training_stage();
        let asset =
            FoundationWeightAsset::from_trained_weights(&phenotype, current_weights.clone(), stage)
                .map_err(Error::request)?;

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
        adamw.validate().map_err(Error::request)?;

        let selected =
            GpuClosedLoopBackend::preselect_matching_adapter(session.profile, &session.selector)
                .map_err(|e| Error::new("backend_lost", e))?;
        let staging = GpuClosedLoopBackend::new_production_from_preselected_adapter(
            selected,
            session.profile,
        )
        .map_err(|e| Error::new("backend_lost", e))?;
        let train_session = alife_runtime::GpuAuthoritativeSession::new(
            staging,
            alife_runtime::GpuSessionConsumerKind::Training,
        );
        let trainer_phenotype_hash = phenotype.phenotype_hash();
        let trainer = FoundationTrainer::from_session(
            train_session,
            (*phenotype).clone(),
            asset,
            mask,
            adamw,
        )
        .map_err(|e| Error::request(format!("FoundationTrainer init failed: {e}")))?;

        let base_weights: Vec<f32> = session
            .base
            .phenotype
            .synapses()
            .iter()
            .map(|s| s.genetic_weight())
            .collect();
        let policy_version = session.source.handoff.policy_version.saturating_add(1);
        let vnext_enabled = session.current.vnext_config.is_enabled()
            || !session.current.vnext_sparse_edges.is_empty();

        session.ppo = Some(PpoSessionState {
            trainer,
            trainer_phenotype_hash,
            value_state: PpoTrainingState::default(),
            base_weights,
            mask_trainable_count: trainable_count,
            policy_version,
            rollouts: BTreeMap::new(),
            rollback: None,
        });

        Ok(PpoInitResult {
            revision: DecimalU64(session.revision),
            policy_version: DecimalU64(policy_version),
            total_synapses: total,
            trainable_synapses: trainable_count,
            locked_synapses: total.saturating_sub(trainable_count),
            vnext_enabled,
        })
    }

    pub fn ppo_collect(&mut self, args: PpoCollectArgs) -> Result<PpoCollectResult> {
        if !(1..=MAX_DECISIONS).contains(&args.max_decisions)
            || !(1..=8192).contains(&args.max_world_ticks)
            || !args.temperature.is_finite()
            || !(0.01..=16.0).contains(&args.temperature)
            || args.rollout_id.is_empty()
        {
            return Err(Error::request("invalid ppo_collect arguments"));
        }
        let session = self.session_mut()?;
        let (policy_version, trainer_phenotype_hash) = {
            let ppo = session
                .ppo
                .as_ref()
                .ok_or_else(|| Error::request("call ppo_init before ppo_collect"))?;
            (ppo.policy_version, ppo.trainer_phenotype_hash)
        };
        let cut = session
            .cuts
            .get(&args.cut_id)
            .ok_or_else(|| Error::request("unknown cut ID"))?;
        let selected: BTreeSet<_> = args.room_ids.iter().flatten().cloned().collect();
        if args
            .room_ids
            .as_ref()
            .is_some_and(|ids| ids.is_empty() || ids.len() != selected.len())
            || selected
                .iter()
                .any(|id| !cut.rooms.iter().any(|room| room.spec.room_id == *id))
        {
            return Err(Error::request(
                "room IDs must identify a unique nonempty subset",
            ));
        }

        let prior = cut.policy.clone();
        let current = session.current.clone();
        let revision = session.revision;
        let slots = session.admitted_slots;
        let pressure = session.pressure(args.controlled_gpu_time_ns);
        let mut runs: Vec<_> = cut
            .rooms
            .iter()
            .filter(|room| selected.is_empty() || selected.contains(&room.spec.room_id))
            .map(scenario::RoomCut::run)
            .collect();
        let before = session.backend_mut()?.workbench_submission_telemetry();

        // Install stochastic sampling config on each room for on-policy PPO exploration!
        for (idx, run) in runs.iter_mut().enumerate() {
            let room_seed = args
                .sample_seed
                .wrapping_add((idx as u32).wrapping_mul(0x9e37_79b9))
                ^ (policy_version as u32).wrapping_mul(0x85eb_ca6b);
            run.room.sampling = GpuTrainingSamplingConfig {
                seed: room_seed,
                counter: 0,
                temperature: args.temperature,
                demonstrator: None,
            };
        }

        session.unpin()?;
        let run_result = (|| {
            let backend = session.backend_mut()?;
            for wave in runs.chunks_mut(slots) {
                let handles = admit_wave(backend, wave, &prior, &current)?;
                let wave_res = (|| {
                    for _ in 0..args.max_decisions.min(args.max_world_ticks) {
                        let mut active = Vec::new();
                        let mut active_handles = Vec::new();
                        for (run, &handle) in wave.iter_mut().zip(&handles) {
                            if run.room.alive() {
                                run.before_tick(true)?;
                                active.push(run);
                                active_handles.push(handle);
                            }
                        }
                        if active.is_empty() {
                            break;
                        }
                        let mut rooms: Vec<_> = active.iter_mut().map(|r| &mut r.room).collect();
                        let evidence = tick_rooms_with_replay(
                            backend,
                            &mut rooms,
                            &active_handles,
                            revision,
                            pressure,
                            WorkbenchPlasticity::Frozen,
                            false,
                            true,
                        )
                        .map_err(room_error)?;
                        for (run, row) in active.into_iter().zip(evidence) {
                            run.after_tick(row)?;
                        }
                    }
                    Ok(())
                })();
                finish_wave(backend, &handles, wave_res)?;
            }
            Ok(())
        })();
        session.track_backend_failure(run_result)?;

        let trainer_phenotype = &session.base.phenotype;
        let upload =
            GpuPhenotypeUpload::try_from(trainer_phenotype.as_ref()).map_err(Error::request)?;
        let mut cached_rooms = Vec::with_capacity(runs.len());
        let mut total_steps = 0usize;
        for run in &runs {
            let cr = build_room_replay(
                run,
                &current,
                trainer_phenotype,
                trainer_phenotype_hash,
                &upload,
            )?;
            total_steps += cr.actions.len();
            cached_rooms.push(cr);
        }

        let outcomes: Vec<_> = runs
            .into_iter()
            .map(|run| run.outcome(args.include_decision_traces, false))
            .collect::<Result<_>>()?;
        let after = session.backend_mut()?.workbench_submission_telemetry();
        let passed_count = outcomes.iter().filter(|r| r.passed).count();

        let ppo = session.ppo.as_mut().expect("checked");
        while ppo.rollouts.len() >= MAX_CACHED_PPO_ROLLOUTS {
            if let Some(oldest) = ppo.rollouts.keys().next().cloned() {
                ppo.rollouts.remove(&oldest);
            }
        }
        ppo.rollouts.insert(
            args.rollout_id.clone(),
            CachedPpoRollout {
                policy_version,
                temperature: args.temperature,
                rooms: cached_rooms,
            },
        );

        let captured_rooms = outcomes.len();
        let evaluation = EvaluateResult {
            cut_id: args.cut_id,
            revision: DecimalU64(revision),
            plasticity_mode: WorkbenchPlasticity::Frozen,
            admitted_wave_slots: slots,
            wave_count: captured_rooms.div_ceil(slots),
            pinned_same_slot: false,
            reused_source_slots_across_cuts: false,
            all_passed: passed_count == captured_rooms,
            passed_count,
            total_rooms: captured_rooms,
            rooms: outcomes,
            measured_gpu_wall_ns: DecimalU64(after.gpu_wall_ns.saturating_sub(before.gpu_wall_ns)),
            submission_telemetry: SubmissionTelemetry::since(after, before),
            memory_accounting: session.memory_accounting(),
        };

        Ok(PpoCollectResult {
            rollout_id: args.rollout_id,
            policy_version: DecimalU64(policy_version),
            temperature: args.temperature,
            captured_rooms,
            captured_steps: total_steps,
            evaluation,
        })
    }

    pub fn ppo_update(&mut self, args: PpoUpdateArgs) -> Result<PpoUpdateResult> {
        let session = self.session_mut()?;
        let current_policy = session.current.clone();
        let ppo = session
            .ppo
            .as_mut()
            .ok_or_else(|| Error::request("call ppo_init before ppo_update"))?;
        let rollout = if args.discard_rollout {
            ppo.rollouts.remove(&args.rollout_id)
        } else {
            ppo.rollouts
                .get(&args.rollout_id)
                .map(|r| CachedPpoRollout {
                    policy_version: r.policy_version,
                    temperature: r.temperature,
                    rooms: r
                        .rooms
                        .iter()
                        .map(|cr| CachedPpoRoom {
                            room_id: cr.room_id.clone(),
                            sequence: cr.sequence.clone(),
                            vnext_context: cr.vnext_context.clone(),
                            actions: cr.actions.clone(),
                            live_logits: cr.live_logits.clone(),
                            alive_at_end: cr.alive_at_end,
                        })
                        .collect(),
                })
        }
        .ok_or_else(|| Error::request("unknown PPO rollout_id"))?;

        if rollout.policy_version != ppo.policy_version {
            return Err(Error::request(
                "stale PPO rollout policy_version does not match current trainer",
            ));
        }

        ppo.trainer
            .set_step_hyperparameters(args.learning_rate, args.weight_decay)
            .map_err(Error::request)?;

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
        ppo_cfg.validate().map_err(Error::request)?;

        // Snapshot exact pre-update actor + value + policy state for instant rollback!
        let pre_actor_ckpt = ppo.trainer.checkpoint().map_err(Error::request)?;
        let pre_value_ckpt = ppo.value_state.checkpoint(ppo.trainer.session()).ok();

        let dt_seconds = 1.0_f32 / (alife_world::WORLD_TICKS_PER_SECOND as f32).max(1.0);
        let mut windows = Vec::new();
        let mut all_transitions = Vec::new();
        let mut room_spans = Vec::new();

        let selected = rollout
            .rooms
            .iter()
            .enumerate()
            .filter_map(|(index, room)| {
                args.rewards_by_room
                    .get(&room.room_id)
                    .map(|rewards| (index, room, rewards))
            })
            .collect::<Vec<_>>();
        let Some((_, first, _)) = selected.first() else {
            return Err(Error::request(
                "rewards_by_room matched zero collected rooms",
            ));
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

        // The rollout shares the policy's vNext topology. Each room supplies
        // its own opening KV state to both value prediction and PPO.
        let mut context = first.vnext_context.clone();
        context.initial_kv_scratchpad.clear();
        ppo.trainer
            .set_vnext_context(Some(context))
            .map_err(Error::request)?;
        let sequences = selected
            .iter()
            .map(|(_, room, _)| &room.sequence)
            .collect::<Vec<_>>();
        let initial_kvs = selected
            .iter()
            .map(|(_, room, _)| room.vnext_context.initial_kv_scratchpad.as_slice())
            .collect::<Vec<_>>();
        let eff_batch = args.effective_batch_size.max(1).min(selected.len());
        let replay_width = ppo
            .trainer
            .replay_batch_size(&sequences, eff_batch)
            .map_err(Error::request)?;
        let mut frozen_values = Vec::new();
        for (sequences, kvs) in sequences
            .chunks(replay_width)
            .zip(initial_kvs.chunks(replay_width))
        {
            let values = ppo
                .value_state
                .predict_values_batch(&mut ppo.trainer, sequences, kvs)
                .map_err(|e| Error::request(format!("GPU value prediction failed: {e}")))?;
            frozen_values.extend(values);
        }
        let mut remaining_values = frozen_values.as_slice();
        for (traj_idx, room, rewards) in selected {
            let (values, remaining) = remaining_values
                .split_at_checked(room.actions.len())
                .ok_or_else(|| Error::request("value prediction length mismatch"))?;
            remaining_values = remaining;
            let start = all_transitions.len();
            let last_i = room.actions.len() - 1;
            for (step_idx, ((action, &reward), &val)) in
                room.actions.iter().zip(rewards).zip(values).enumerate()
            {
                let is_last = step_idx == last_i;
                let (boundary, next_value) = if !is_last {
                    (PpoBoundary::Continuing, values[step_idx + 1])
                } else if !room.alive_at_end {
                    (PpoBoundary::Terminated, 0.0)
                } else {
                    (PpoBoundary::Truncated, val)
                };
                all_transitions.push(PpoTransition {
                    policy_version: rollout.policy_version,
                    trajectory_id: traj_idx as u64,
                    step: step_idx as u64,
                    action: action.clone(),
                    reward,
                    old_value: val,
                    next_value,
                    elapsed_seconds: dt_seconds,
                    boundary,
                });
            }
            let end = all_transitions.len();
            room_spans.push((traj_idx, start..end));
        }

        if !remaining_values.is_empty() {
            return Err(Error::request("value prediction length mismatch"));
        }

        let mut full_batch =
            PpoBatch::from_rollout(rollout.policy_version, all_transitions, ppo_cfg)
                .map_err(Error::request)?;
        if args.center_advantages {
            full_batch
                .center_actor_advantages()
                .map_err(Error::request)?;
        }
        let mean_return = full_batch.returns().iter().copied().sum::<f32>()
            / (full_batch.returns().len().max(1) as f32);

        for (traj_idx, span) in room_spans {
            let room = &rollout.rooms[traj_idx];
            windows.push(PpoTrainingWindow {
                sequence: room.sequence.clone(),
                batch: full_batch.window(span).map_err(Error::request)?,
                auxiliary: None,
                speech_targets: vec![None; room.sequence.ticks.len()],
            });
        }

        // Capture value checkpoint AFTER value_state is prepared if it wasn't initialized yet
        let pre_value_ckpt = match pre_value_ckpt {
            Some(c) => c,
            None => ppo
                .value_state
                .checkpoint(ppo.trainer.session())
                .map_err(Error::request)?,
        };

        let receipt = match train_recurrent_ppo_batched(
            &mut ppo.trainer,
            &mut ppo.value_state,
            &windows,
            eff_batch,
            &initial_kvs,
            replay_width,
            ppo_cfg,
            rollout.policy_version,
        ) {
            Ok(r) => r,
            Err(e) => {
                let mut diag = format!("WGSL vNext PPO cohort failed: {e}");
                for room in &rollout.rooms {
                    let _ = ppo
                        .trainer
                        .set_vnext_context(Some(room.vnext_context.clone()));
                    if let Ok(eval) = ppo.trainer.evaluate_replay(&room.sequence) {
                        let mut worst_t = 0usize;
                        let mut worst_d = 0.0_f32;
                        for (t, (rep, live)) in eval
                            .candidate_logits
                            .iter()
                            .zip(&room.live_logits)
                            .enumerate()
                        {
                            for (&a, &b) in rep.iter().zip(live) {
                                let d = (a - b).abs();
                                if d > worst_d {
                                    worst_d = d;
                                    worst_t = t;
                                }
                            }
                        }
                        diag.push_str(&format!(
                            " | room={} worst_logit_d={worst_d:.5}@t{worst_t}",
                            room.room_id,
                        ));
                    }
                }
                return Err(Error::request(diag));
            }
        };

        let post_ckpt = ppo.trainer.checkpoint().map_err(Error::request)?;
        let mut edits = Vec::new();
        let mut max_abs_delta = 0.0_f32;
        for (syn_idx, (&base_w, &new_w)) in
            ppo.base_weights.iter().zip(&post_ckpt.weights).enumerate()
        {
            if base_w.to_bits() != new_w.to_bits() {
                let d = (new_w - base_w).abs();
                if d > max_abs_delta {
                    max_abs_delta = d;
                }
                edits.push(SynapseWeightEdit {
                    index: syn_idx as u32,
                    old_bits: base_w.to_bits(),
                    new_bits: new_w.to_bits(),
                });
            }
        }
        let changed_weights = edits.len();

        ppo.rollback = Some(PpoRollbackSnapshot {
            actor: pre_actor_ckpt,
            value: pre_value_ckpt,
            policy: current_policy.clone(),
            policy_version: ppo.policy_version,
        });
        ppo.policy_version = ppo.policy_version.saturating_add(1);
        let new_policy_version = ppo.policy_version;

        // Commit updated genetic weights directly into Session.current (preserving all vNext branches/edges!)
        let stage = session
            .base
            .inputs
            .n2048_candidate_asset()
            .expect("marked asset")
            .manifest()
            .training_stage();
        let asset = FoundationWeightAsset::from_trained_weights(
            &session.base.phenotype,
            post_ckpt.weights,
            stage,
        )
        .map_err(Error::request)?;
        let transition = N2048LivePolicyTransition::calibrate_existing_policy(
            &session.base.inputs,
            session.source.handoff.policy_version,
            asset,
        )
        .map_err(Error::request)?;
        let next_policy = Arc::new(Policy {
            inputs: Arc::new(transition.next_inputs().clone()),
            phenotype: Arc::new(transition.next_phenotype().clone()),
            branches: current_policy.branches.clone(),
            vnext_config: current_policy.vnext_config,
            vnext_sparse_edges: current_policy.vnext_sparse_edges.clone(),
            edits,
            scope: WeightEditScope::RecurrentAndDecoder,
            guardrails: current_policy.guardrails,
        });
        let patch_res = session.commit_policy(next_policy)?;

        Ok(PpoUpdateResult {
            batch_b: replay_width,
            revision: patch_res.revision,
            policy_version: DecimalU64(new_policy_version),
            completed_epochs: receipt.completed_epochs,
            stopped_for_kl: receipt.stopped_for_kl,
            mean_kl_before_updates: receipt.mean_kl_before_updates,
            actor_optimizer_step: receipt.actor_optimizer_step,
            value_optimizer_step: receipt.value_optimizer_step,
            changed_weights,
            max_abs_delta_from_base: max_abs_delta,
            mean_return,
        })
    }

    pub fn ppo_rollback(&mut self) -> Result<PpoRollbackResult> {
        let session = self.session_mut()?;
        let snap = session
            .ppo
            .as_mut()
            .ok_or_else(|| Error::request("call ppo_init before ppo_rollback"))?
            .rollback
            .take()
            .ok_or_else(|| Error::request("no PPO update available to roll back"))?;
        let ppo = session.ppo.as_mut().expect("checked");
        ppo.trainer
            .restore_checkpoint(&snap.actor)
            .map_err(Error::request)?;
        let value_step = snap.value.optimizer_step;
        ppo.value_state = PpoTrainingState::from_checkpoint(snap.value).map_err(Error::request)?;
        ppo.policy_version = snap.policy_version;
        let actor_step = ppo.trainer.optimizer_step();
        let restored_pv = snap.policy_version;
        let patch_res = session.commit_policy(snap.policy)?;
        Ok(PpoRollbackResult {
            revision: patch_res.revision,
            policy_version: DecimalU64(restored_pv),
            actor_optimizer_step: actor_step,
            value_optimizer_step: value_step,
        })
    }
}
