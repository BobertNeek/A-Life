//! Collect through the game runtime, update actor/value state, and validate continuation.

use alife_training::native_receipt::sha256_file;
use std::{path::Path, time::Instant};

use alife_core::{
    BiochemistryState, BrainCapacityClass, BrainGenome, BrainPhenotype, BrainScaleTier, CreaturePhenotype,
    DevelopmentState, ExperiencePatch, FoundationWeightAsset, MeasuredPhysiologyTransition, OrganismId,
    PhenotypeCompiler, ScaffoldContractError, SensorProfile, TrainingStageManifest,
};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile, GpuTrainingSamplingConfig};
use alife_storage as st;
use alife_training::{
    train_recurrent_ppo_cohort, train_recurrent_ppo_cohort_with_windows, AdamWConfig, FoundationTrainer,
    FoundationTrainerCheckpoint, ImitationTarget, PpoBatch, PpoBoundary, PpoConfig, PpoJointAction, PpoTrainingState,
    PpoTrainingWindow, PpoTransition, PpoUpdateReceipt, PpoValueHeadCheckpoint, ReplaySpeechTarget, StageTrainableMask,
};
use serde_json::{json, Value};

use crate::foundation_training::{self as ft, teacher_step_consumed as consumed};
use crate::{
    foundation_replay_source, initial_n2048_care_asset, load_foundation_replay_window, verify_foundation_replay_step,
    FoundationReplayBudget, FoundationReplayRecordRef, FoundationReplaySource, FoundationReplayWriter,
    FoundationTeacherLesson, FoundationWarmupReceipt, GpuDurableSaveManifest, GpuLiveBrainRuntime,
};

mod ppo_diagnostics;
mod replay_window_cache;
use replay_window_cache::{PpoWindowHandle, PpoWindowSnapshotCache};
mod stage_timing;
use stage_timing::CycleStageTiming;
mod causal_collection;
pub use causal_collection::{FoundationCausalCaptureMetrics, FoundationCausalCollectionMetrics};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const BIOLOGICAL_OBJECTIVE_VERSION: u16 = 2;
fn legacy_objective_version() -> u16 {
    1
}
fn default_sampling_temperature() -> f32 {
    1.0
}

mod retained_direct_weights;
pub use retained_direct_weights::DirectWeightEditRequest;
pub(crate) mod retained_navigation_tasks;
pub use retained_navigation_tasks::{TaskKind as RetainedNavigationTaskKind, TaskSpec as RetainedNavigationTaskSpec};
#[cfg(feature = "hot-weight-workbench")]
mod qualia_lifecycle;
#[cfg(feature = "hot-weight-workbench")]
mod qualia_population;
#[cfg(feature = "hot-weight-workbench")]
mod qualia_stage;
mod saved_life_retention;
#[cfg(feature = "hot-weight-workbench")]
pub use qualia_population::{run_qualia_population, run_qualia_population_with_backend};
#[cfg(feature = "hot-weight-workbench")]
pub use qualia_stage::{run_qualia_stage, run_qualia_stage_with_backend};
pub use saved_life_retention::{evaluate_saved_life_retention, SavedLifeRetentionRequest};

mod critic_residual;
mod group;
pub use group::*;
mod portable_handoff;
pub use portable_handoff::*;
pub(crate) mod current;
pub use current::*;
mod resident;
pub use resident::*;
pub(crate) mod continuous_world;

fn n2048() -> BrainCapacityClass {
    BrainCapacityClass::n2048()
}
fn ensure(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
fn read_json<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    Ok(serde_json::from_slice(&std::fs::read(p)?)?)
}
fn write_json_pretty<T: serde::Serialize>(p: impl AsRef<Path>, v: &T) -> Result<()> {
    st::write(p, serde_json::to_vec_pretty(v)?)?;
    Ok(())
}
fn read_foundation_asset(p: &Path) -> Result<FoundationWeightAsset> {
    Ok(FoundationWeightAsset::decode_canonical(&std::fs::read(p)?)?)
}
fn weights_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn publish_live_snapshot(rt: &mut GpuLiveBrainRuntime, save: &Path, assets: &Path, verify: bool) -> Result<()> {
    let exact = rt.capture_portable_checkpoint()?;
    let pub_s = GpuDurableSaveManifest::publish_snapshot(save, assets, &exact)?;
    ensure(!verify || pub_s.save == exact, "cycle exact checkpoint changed during publication")?;
    rt.rebind_durable_checkpoint_boundary(save, assets, &exact)?;
    Ok(())
}
fn segment_spans(refs: &[FoundationReplayRecordRef], limit: usize) -> Vec<(usize, usize, usize)> {
    let (mut spans, mut s) = (Vec::new(), 0);
    while s < limit {
        let seg = refs[s].segment;
        let e = refs[s..limit].iter().position(|r| r.segment != seg).map_or(limit, |o| s + o);
        for st in (s..e).step_by(256) {
            spans.push((st.saturating_sub(128).max(s), st, (st + 256).min(e)));
        }
        s = e;
    }
    spans
}
fn discounted_gap_value(
    before: BiochemistryState,
    after: BiochemistryState,
    gap_ticks: u64,
    hl: f32,
    body: &CreaturePhenotype,
) -> Result<f32> {
    let gap = MeasuredPhysiologyTransition::new(before, after)?;
    let secs = gap_ticks as f64 / f64::from(alife_world::WORLD_TICKS_PER_SECOND);
    let d = (-std::f64::consts::LN_2 * secs / f64::from(hl)).exp() as f32;
    Ok(training_biological_value(&gap, body)? * d)
}
fn mod_reward(patch: &ExperiencePatch, before: &BiochemistryState, body: &CreaturePhenotype) -> Result<f32> {
    let rec = before.neural_receptor_frame(body)?;
    let m = alife_core::OutcomeCreditPacket::from_sealed_patch(patch)?.with_biochemical_receptors(&rec)?.modulator();
    Ok(training_receptor_profile(body).project(&m.frame())?)
}
struct RolloutReplayCtx<'a> {
    dir: &'a Path,
    refs: &'a [FoundationReplayRecordRef],
    train_rows: usize,
    source: &'a FoundationReplaySource,
    phenotype: &'a BrainPhenotype,
    body: &'a CreaturePhenotype,
    budget: FoundationReplayBudget,
    half_life: f32,
}
struct RolloutValues {
    values: Vec<f32>,
    rewards: Vec<(PpoJointAction, f32)>,
    prev_after: Option<BiochemistryState>,
    gap_total: f32,
}

fn collect_rollout_values(
    ctx: &RolloutReplayCtx<'_>,
    tr: &mut FoundationTrainer,
    val: &mut PpoTrainingState,
    mut expected_val_cp: Option<Vec<u8>>,
    mut on_patch: impl FnMut(&ExperiencePatch, &MeasuredPhysiologyTransition) -> Result<()>,
) -> Result<RolloutValues> {
    let mut values = Vec::with_capacity(ctx.refs.len());
    let mut rewards: Vec<(PpoJointAction, f32)> = Vec::with_capacity(ctx.train_rows);
    let (mut prev_after, mut gap_total, mut seg_s) = (None, 0.0_f32, 0);
    while seg_s < ctx.refs.len() {
        let seg = ctx.refs[seg_s].segment;
        let seg_e = ctx.refs[seg_s..].iter().position(|r| r.segment != seg).map_or(ctx.refs.len(), |o| seg_s + o);
        for (chunk, slice) in ctx.refs[seg_s..seg_e].chunks(512).enumerate() {
            let win = load_foundation_replay_window(ctx.dir, slice, 0, ctx.source, ctx.phenotype, ctx.budget)?;
            values.extend(val.predict_values(tr, &win.sequence)?);
            if let Some(exp) = expected_val_cp.take() {
                ensure(
                    serde_json::to_vec(&val.checkpoint(tr.session())?)? == exp,
                    "restored value weights/optimizer state changed before training",
                )?;
            }
            for (row, (beh, patch)) in win.behavior.iter().zip(&win.patches).enumerate() {
                let idx = seg_s + chunk * 512 + row;
                let phys =
                    patch.outcome().measured_physiology.ok_or("sealed training patch has no measured physiology")?;
                if idx > 0 && ctx.refs[idx].tick > ctx.refs[idx - 1].tick + 1 {
                    let prev = prev_after.ok_or("sleep gap has no prior physiology")?;
                    let dt = ctx.refs[idx].tick - ctx.refs[idx - 1].tick - 1;
                    let delayed = discounted_gap_value(prev, phys.before, dt, ctx.half_life, ctx.body)?;
                    rewards[idx - 1].1 = (rewards[idx - 1].1 + delayed).clamp(-1.0, 1.0);
                    gap_total += delayed;
                }
                prev_after = Some(phys.after);
                if idx == ctx.train_rows {
                    break;
                }
                on_patch(patch, &phys)?;
                rewards.push((joint_action(beh)?, mod_reward(patch, &phys.before, ctx.body)?));
            }
        }
        seg_s = seg_e;
    }
    ensure(values.len() == ctx.refs.len(), "GPU value prediction count does not match decisions")?;
    ensure(rewards.len() == ctx.train_rows, "PPO action/reward count does not match training decisions")?;
    Ok(RolloutValues { values, rewards, prev_after, gap_total })
}
fn train_ppo_with_cache(
    ctx: &RolloutReplayCtx<'_>,
    tr: &mut FoundationTrainer,
    val: &mut PpoTrainingState,
    batch: &PpoBatch,
    ppo: PpoConfig,
    policy_version: u64,
    mut targets: impl FnMut(
        usize,
        usize,
        usize,
        usize,
    ) -> (Vec<Option<ReplaySpeechTarget>>, Option<(Vec<ImitationTarget>, f32)>),
) -> Result<PpoUpdateReceipt> {
    let spans = segment_spans(ctx.refs, ctx.train_rows);
    let mut cached = PpoWindowSnapshotCache::new(spans.len());
    Ok(train_recurrent_ppo_cohort_with_windows(
        tr,
        val,
        spans.len(),
        8,
        |i| {
            if let Some(hit) = cached.get(i, ctx.budget)? {
                return Ok(hit);
            }
            let (burn, s, e) = spans[i];
            let rep = load_foundation_replay_window(
                ctx.dir,
                &ctx.refs[burn..e],
                s - burn,
                ctx.source,
                ctx.phenotype,
                ctx.budget,
            )
            .map_err(|err| {
                eprintln!("PPO replay {}: {err}", ctx.dir.display());
                alife_training::TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
            })?;
            let (speech_targets, auxiliary) = targets(burn, s, e, rep.sequence.ticks.len());
            let w = PpoTrainingWindow { speech_targets, sequence: rep.sequence, batch: batch.window(s..e)?, auxiliary };
            cached.retain(i, &w, ctx.budget);
            Ok(PpoWindowHandle::Owned(w))
        },
        PpoConfig { value_coefficient: 0.0, ..ppo },
        policy_version,
    )?)
}
fn new_game_cfg(seed: u64, founder: u64, profile: SensorProfile) -> Result<alife_world::CanonicalNewGameConfig> {
    let mut c = alife_world::CanonicalNewGameConfig::phase3(seed, 1)?;
    c.brain_class = BrainScaleTier::Standard2048;
    c.founder_seed_base = founder;
    c.sensor_profile = profile;
    Ok(c)
}
fn founder_genome_and_dev(
    seed: u64,
    founder: u64,
    profile: SensorProfile,
    asset: &FoundationWeightAsset,
) -> Result<(BrainGenome, DevelopmentState)> {
    let cfg = new_game_cfg(seed, founder, profile)?;
    let game = alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, asset)?;
    let rec = game.world.organism_registry().iter().next().ok_or("source founder missing")?;
    let g = rec.phenotype().brain_genome.clone();
    let d = crate::gpu_live_runtime::foundation_construction_development(
        &g,
        &n2048(),
        &rec.phenotype().development_state_at(alife_core::Tick::ZERO)?,
    )?;
    Ok((g, d))
}
fn rebind_to_profile(
    g: &BrainGenome,
    d: &DevelopmentState,
    profile: SensorProfile,
    src: &FoundationWeightAsset,
) -> Result<(FoundationWeightAsset, BrainPhenotype)> {
    ensure(
        !profile.uses_gaze_motion() && !src.manifest().sensor_profile().uses_gaze_motion(),
        "motion founders require fresh training and cannot use the legacy terrain transfer",
    )?;
    let tpl = PhenotypeCompiler::compile_testing_procedural_baseline(g, &n2048(), d, profile)?;
    let asset =
        FoundationWeightAsset::from_trained_weights(&tpl, src.weights().to_vec(), src.manifest().training_stage())?;
    let (next, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g.clone(), d.clone(), asset.clone())?;
    Ok((asset, next))
}

fn cycle_ppo_config(temperature: f32) -> Result<PpoConfig> {
    ensure(
        temperature.is_finite() && (0.0001..=128.0).contains(&temperature),
        "cycle sampling temperature must be finite in 0.0001..=128",
    )?;
    let c = PpoConfig { temperature, ..PpoConfig::default() };
    c.validate()?;
    Ok(c)
}
fn cycle_sampling_config(seed: u64, policy: u64, temperature: f32) -> Result<GpuTrainingSamplingConfig> {
    let c = GpuTrainingSamplingConfig {
        seed: (seed as u32) ^ (policy as u32).wrapping_mul(0x9e37_79b9),
        counter: 0,
        temperature: cycle_ppo_config(temperature)?.temperature,
        demonstrator: None,
    };
    c.validate()?;
    Ok(c)
}
fn next_cohort_run_id(seed: u64) -> String {
    format!("n2048-cycle-next-{}", u128::from(seed) + 1)
}
fn validate_objective_continuation(src: u16, preserve: Option<u16>) -> Result<Option<u16>> {
    if src == BIOLOGICAL_OBJECTIVE_VERSION && preserve.is_none() {
        return Ok(None);
    }
    if src == legacy_objective_version() && BIOLOGICAL_OBJECTIVE_VERSION == 2 && preserve == Some(src) {
        return Ok(Some(src));
    }
    Err(format!("objective continuation blocked: source version {src}, current version {BIOLOGICAL_OBJECTIVE_VERSION}; a supported older objective requires an explicit --preserve-objective-state-from matching its receipt").into())
}
fn initial_actor_checkpoint_bytes(
    restored: Option<&FoundationTrainerCheckpoint>,
    capture: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let b = capture()?;
    if let Some(cp) = restored {
        ensure(b == serde_json::to_vec(cp)?, "restored actor weights/optimizer state changed before training")?;
    }
    Ok(b)
}
fn training_receptor_profile(p: &CreaturePhenotype) -> alife_core::PlasticityReceptorProfile {
    let g = p.brain_genome.plasticity_parameters();
    g.action_candidate_credit_profile().map_or_else(|| g.receptor_profile(), |x| x.receptor_profile())
}
fn training_biological_value(tr: &MeasuredPhysiologyTransition, p: &CreaturePhenotype) -> Result<f32> {
    let rec = tr.before.neural_receptor_frame(p)?;
    let s = alife_core::NeuromodulatorSample::from_components(
        0.0,
        tr.aversive_value(),
        tr.homeostatic_improvement(),
        0.0,
        0.0,
    )?
    .with_biochemical_receptors(&rec)?;
    Ok(training_receptor_profile(p).project(&s.frame())?)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationCycleReceipt {
    #[serde(default)]
    pub critic_objective_version: u16,
    #[serde(default)]
    pub critic_residual_update_sha256: Option<String>,
    #[serde(default = "legacy_objective_version")]
    pub biological_objective_version: u16,
    #[serde(default)]
    pub objective_state_reset: bool,
    #[serde(default)]
    pub objective_transition_from: Option<u16>,
    #[serde(default = "default_sampling_temperature")]
    pub sampling_temperature: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_advantage_centering_mean: Option<f64>,
    #[serde(default)]
    pub acquisition_rehearsal: Option<crate::FoundationAcquisitionRehearsalReceipt>,
    #[serde(default)]
    pub archived_success_replay: Option<crate::ArchivedSuccessReplayReceipt>,
    pub seed: u64,
    #[serde(default)]
    pub founder_seed_base: u64,
    pub policy_version: u64,
    pub training_ticks: usize,
    #[serde(default)]
    pub requested_training_ticks: usize,
    #[serde(default)]
    pub terminal_death_tick: Option<u64>,
    #[serde(default)]
    pub delayed_food_gate_passed: bool,
    #[serde(default)]
    pub world_ticks_elapsed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub causal_collection: Option<FoundationCausalCollectionMetrics>,
    #[serde(default)]
    pub consumed_events: u64,
    #[serde(default)]
    pub blocked_actions: u64,
    #[serde(default)]
    pub collision_actions: u64,
    #[serde(default)]
    pub avoid_actions: u64,
    #[serde(default)]
    pub rest_recovery_actions: u64,
    #[serde(default)]
    pub food_available_world_tick: Option<u64>,
    #[serde(default)]
    pub lesson: Option<FoundationTeacherLesson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_need_initialization: Option<crate::FoundationFoodNeedInitialization>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_relocation: Option<crate::FoundationFoodRelocationReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feeding_food: Option<crate::FoundationFeedingFoodReceipt>,
    #[serde(default)]
    pub first_consumed_world_tick: Option<u64>,
    #[serde(default)]
    pub food_available_elapsed_seconds: Option<f64>,
    #[serde(default)]
    pub first_consumed_elapsed_seconds: Option<f64>,
    #[serde(default)]
    pub initial_energy: f32,
    #[serde(default)]
    pub minimum_energy: f32,
    #[serde(default)]
    pub final_energy: f32,
    #[serde(default)]
    pub sleep_gap_reward_total: f32,
    #[serde(default)]
    pub semantic_prior: Option<crate::gpu_live_runtime::SemanticPriorMetrics>,
    #[serde(default)]
    pub speech_target_rows: usize,
    #[serde(default)]
    pub teacher_cue_frames: usize,
    #[serde(default)]
    pub teacher_cue_tokens: Vec<u16>,
    #[serde(default)]
    pub held_food_setup: Option<ft::FoundationHeldFoodSetup>,
    #[serde(default)]
    pub reachable_food_setup: Option<crate::FoundationGrabFoodSetup>,
    #[serde(default)]
    pub grab_food_setup: Option<crate::FoundationGrabFoodSetup>,
    #[serde(default)]
    pub grab_food_acquisitions: Vec<crate::FoundationGrabAcquisition>,
    #[serde(default)]
    pub trained_grab_food_acquisitions: usize,
    #[serde(default)]
    pub prepared_grab_food_opportunities: usize,
    #[serde(default)]
    pub grab_food_curriculum_version: Option<u16>,
    #[serde(default)]
    pub curriculum_reward_rows: Vec<crate::FoundationCurriculumRewardRow>,
    #[serde(default)]
    pub curriculum_reward_total: f32,
    #[serde(default)]
    pub held_food_consumption_events: usize,
    #[serde(default)]
    pub trained_held_food_consumption_events: usize,
    #[serde(default)]
    pub prepared_held_food_opportunities: usize,
    #[serde(default)]
    pub prepared_reachable_food_opportunities: usize,
    #[serde(default)]
    pub captured_replay_rows: usize,
    #[serde(default)]
    pub trained_replay_rows: usize,
    #[serde(default)]
    pub bootstrap_replay_rows: usize,
    #[serde(default)]
    pub actor_optimizer_updates: u32,
    #[serde(default)]
    pub value_optimizer_updates: u32,
    pub collection_seconds: f64,
    pub update_seconds: f64,
    pub old_asset_digest: String,
    pub new_asset_digest: String,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
    pub completed_epochs: u32,
    pub next_cohort_tick_captured: bool,
    pub next_cohort_optimizer_rebound: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ppo_rollout_diagnostics_sha256: Option<String>,
}

fn digest(asset: &FoundationWeightAsset) -> String {
    asset.digest().to_string()
}
pub(crate) fn cycle_replay_dose(captured: usize, trained: usize, meals: &[usize]) -> Result<(usize, usize)> {
    let boot = captured.checked_sub(trained).ok_or("trained replay row count exceeds captured rows")?;
    ensure(
        boot <= 1 && !meals.iter().any(|r| *r >= captured) && !meals.windows(2).any(|w| w[0] >= w[1]),
        "cycle replay dose has inconsistent bootstrap or meal row evidence",
    )?;
    Ok((boot, meals.iter().filter(|r| **r < trained).count()))
}
pub(crate) fn validate_cycle_optimizer_handoff(
    r: &FoundationCycleReceipt,
    a: &FoundationWeightAsset,
    actor: &FoundationTrainerCheckpoint,
    val: &PpoValueHeadCheckpoint,
) -> Result<()> {
    ensure(
        r.next_cohort_optimizer_rebound && r.next_cohort_tick_captured,
        "previous cycle is not an exact sealed cohort handoff",
    )?;
    ensure(
        actor.source_foundation_digest == a.digest()
            && actor.optimizer_step == r.actor_optimizer_step
            && val.optimizer_step == r.value_optimizer_step
            && weights_equal(&actor.weights, a.weights())
            && val.last_updated_policy_version == Some(r.policy_version),
        "previous optimizer/value checkpoint does not match exported actor",
    )
}

struct SealedCycleContinuation {
    asset: FoundationWeightAsset,
    policy_version: u64,
    founder_seed_base: u64,
    actor: FoundationTrainerCheckpoint,
    value: PpoValueHeadCheckpoint,
    objective_transition_from: Option<u16>,
}

fn load_cycle_continuation(prev: &Path, preserve: Option<u16>) -> Result<SealedCycleContinuation> {
    if prev.is_file() {
        ensure(preserve.is_none(), "current checkpoint requires no objective transition")?;
        let cp = read_current_training_checkpoint(prev)?;
        cp.require_fresh_cohort_continuation()?;
        ensure(
            cp.same_individual.is_none(),
            "same-individual Current requires resident-continuous; a fresh cohort would reset its private world",
        )?;
        let a = cp.handoff.admit()?;
        return Ok(SealedCycleContinuation {
            asset: a.foundation,
            policy_version: a.policy_version.checked_add(1).ok_or("policy overflow")?,
            founder_seed_base: cp.founder_seed_base,
            actor: a.actor,
            value: a.value,
            objective_transition_from: None,
        });
    }
    let r: FoundationCycleReceipt = read_json(&prev.join("cycle.json"))?;
    let obj_from = validate_objective_continuation(r.biological_objective_version, preserve)?;
    let asset = read_foundation_asset(&prev.join("trained.alife-foundation"))?;
    if prev.join("terrain-continuation.json").is_file() {
        validate_terrain_continuation_package(prev, preserve)?;
    } else {
        ensure(digest(&asset) == r.new_asset_digest, "previous exported asset does not match its receipt")?;
    }
    let (actor, value) =
        (read_json(&prev.join("actor-checkpoint.json"))?, read_json(&prev.join("value-checkpoint.json"))?);
    crate::foundation_critic_correction::validate_cycle_optimizer_handoff_at(prev, &r, &asset, &actor, &value)?;
    Ok(SealedCycleContinuation {
        asset,
        policy_version: r.policy_version.checked_add(1).ok_or("policy version overflow")?,
        founder_seed_base: if r.founder_seed_base == 0 { r.seed } else { r.founder_seed_base },
        actor,
        value,
        objective_transition_from: obj_from,
    })
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationTerrainContinuationReceipt {
    pub schema_version: u16,
    pub source_directory: std::path::PathBuf,
    pub source_file_blake3: std::collections::BTreeMap<String, String>,
    pub source_asset_digest: String,
    pub target_asset_digest: String,
    pub target_phenotype_hash: alife_core::PhenotypeHash,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
    pub biological_objective_version: u16,
    pub preserved_weight_count: usize,
    pub optimizer_reset: bool,
    pub value_state_reset: bool,
    pub personal_lifetime_restored: bool,
    #[serde(default)]
    pub legacy_source_export: Option<std::path::PathBuf>,
    #[serde(default)]
    pub terrain_template: Option<std::path::PathBuf>,
    #[serde(default)]
    pub source_phenotype_blake3: Option<String>,
    #[serde(default)]
    pub explicit_interface_changes: Vec<String>,
}

fn prepare_legacy_terrain_binding(
    src: &FoundationWeightAsset,
    actor: &FoundationTrainerCheckpoint,
    legacy: &Path,
    tpl_dir: &Path,
    seed: u64,
    founder: u64,
) -> Result<(FoundationWeightAsset, BrainPhenotype, Vec<String>)> {
    let (exp, old): (Value, Value) =
        (read_json(&legacy.join("export.json"))?, read_json(&legacy.join("source-phenotype.json"))?);
    ensure(
        exp["producer_commit"] == "d4eb7892c8263e980314828f4273c271acab6a41"
            && exp["actor_identity_verified"] == true
            && exp["actor_phenotype_hash"] == serde_json::to_value(actor.phenotype_hash)?
            && old["phenotype_hash"] == exp["actor_phenotype_hash"]
            && exp["source_asset_digest"] == serde_json::to_value(src.digest())?,
        "legacy terrain export does not authenticate the original actor",
    )?;
    let tpl = read_foundation_asset(&tpl_dir.join("trained.alife-foundation"))?;
    ensure(
        tpl.manifest().sensor_profile() == SensorProfile::GroundedTerrainVisionV1
            && weights_equal(tpl.weights(), src.weights()),
        "terrain metadata template lacks the exact established trained weights",
    )?;
    let (g, d) = founder_genome_and_dev(seed, founder, tpl.manifest().sensor_profile(), &tpl)
        .map_err(|e| format!("trained terrain template admission: {e}"))?;
    let (compiled, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g.clone(), d.clone(), tpl)?;
    let target = FoundationWeightAsset::from_trained_weights(
        &compiled,
        src.weights().to_vec(),
        src.manifest().training_stage(),
    )?;
    let (next, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, d, target.clone())?;
    let new: Value = serde_json::from_slice(&serde_json::to_vec(&next)?)?;
    let old_syn = old["synapses"].as_array().ok_or("legacy synapses missing")?;
    let new_syn = new["synapses"].as_array().ok_or("terrain synapses missing")?;
    let old_rec = old["plasticity_receptors"].as_array().ok_or("legacy receptors missing")?;
    let new_rec = new["plasticity_receptors"].as_array().ok_or("terrain receptors missing")?;
    ensure(old_syn.len() == new_syn.len(), "legacy terrain continuation changed synapse count")?;
    let (mut rebind, mut readouts) = (std::collections::BTreeSet::new(), 0usize);
    for (i, (a, b)) in old_syn.iter().zip(new_syn).enumerate() {
        let (ai, bi) = (
            a["receptor_index"].as_u64().ok_or("legacy receptor index missing")? as usize,
            b["receptor_index"].as_u64().ok_or("terrain receptor index missing")? as usize,
        );
        let (ap, bp) = (
            old_rec.get(ai).ok_or("legacy receptor index out of bounds")?,
            new_rec.get(bi).ok_or("terrain receptor index out of bounds")?,
        );
        if ap != bp {
            let mut want = ap.clone();
            want["receptor_profile"] = json!([0.0, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5]);
            let ok = ap["receptor_profile"] == json!([0.2, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5])
                && want == *bp
                && matches!(
                    a["kind"]["Decoder"]["head"].as_str(),
                    Some("ActionCandidate" | "MemoryContext" | "CognitiveContext")
                );
            if !ok {
                return Err(format!("legacy terrain continuation changed resolved receptor at synapse {i} ({ai} -> {bi}): source {ap}; target {bp}").into());
            }
            readouts += 1;
        }
        let (mut a2, mut b2) = (a.clone(), b.clone());
        a2.as_object_mut().ok_or("legacy synapse invalid")?.remove("receptor_index");
        b2.as_object_mut().ok_or("terrain synapse invalid")?.remove("receptor_index");
        if a2 != b2 {
            return Err(format!(
                "legacy terrain continuation changed synapse coordinate {i}: source {a2}; target {b2}"
            )
            .into());
        }
        if ai != bi {
            rebind.insert((ai, bi));
        }
    }
    const FIELDS: &[&str] = &[
        "language_codebook",
        "brain_class_id",
        "neuron_count",
        "microstep_count",
        "lobe_layout",
        "projections",
        "neuron_dynamics",
        "cognitive_architecture",
        "replay_capture_plan",
        "sleep_consolidation_plan",
        "persistent_address_map",
        "route_abi_digest",
        "plasticity_abi_digest",
        "budgets",
        "speech_decoder",
        "memory_decoder",
    ];
    for &f in FIELDS {
        if old[f] != new[f] {
            if let (Some(a), Some(b)) = (old[f].as_array(), new[f].as_array()) {
                if let Some(idx) = a.iter().zip(b).position(|(x, y)| x != y) {
                    return Err(format!("legacy terrain continuation changed ordered neural field {f} index {idx}: source {}; target {}", a[idx], b[idx]).into());
                }
            }
            return Err(format!("legacy terrain continuation changed ordered neural field {f}").into());
        }
    }
    let old_ass = old["sensor_encoder"]["assignments"].as_array().ok_or("legacy encoder missing")?;
    let new_ass = new["sensor_encoder"]["assignments"].as_array().ok_or("terrain encoder missing")?;
    let changed: Vec<_> = old_ass.iter().filter(|a| !new_ass.contains(a)).collect();
    ensure(
        changed.iter().all(|a| matches!(a["source_group"].as_str(), Some("SensoryChannel" | "Body" | "Homeostasis"))),
        "legacy terrain continuation changed an encoder binding outside the documented physical input coverage repair",
    )?;
    let mut changes = vec![
        "sensor_profile: grounded_object_slots_v1 -> grounded_terrain_vision_v1".to_owned(),
        "new hearing/private-prior encoder ports".to_owned(),
    ];
    if !changed.is_empty() {
        changes.push(format!("current physical input coverage from merged 163457ca replaces {} old sensory/body/homeostasis bindings; learned neural/critic coordinates retained, pre-update policy behavior may change", changed.len()));
    }
    changes.push(format!("source_sensor_encoder_assignments={}", serde_json::to_string(old_ass)?));
    changes.push(format!("target_sensor_encoder_assignments={}", serde_json::to_string(new_ass)?));
    if readouts != 0 {
        changes.push(format!("current SignedChoiceReadouts from merged 163457ca: surprise coefficient 0.2 -> 0.0 on {readouts} action/memory/cognitive readout synapses; all other receptor parameters and accumulated learned/optimizer state retained"));
    }
    for (oi, ni) in rebind {
        changes.push(format!("receptor table index {oi} -> {ni}; identical resolved parameters, synapse ordinals and optimizer arrays retained"));
    }
    if old["plasticity_plan_digest"] != new["plasticity_plan_digest"] {
        changes.push("plasticity plan digest rebound after full per-synapse receptor validation and the explicit current credit transition".to_owned());
    }
    let (mut od, mut nd) = (old["decoder"].clone(), new["decoder"].clone());
    for dec in [&mut od, &mut nd] {
        dec.as_object_mut().ok_or("decoder missing")?.remove("canonical_digest");
        for fam in dec["families"].as_array_mut().ok_or("decoder families missing")? {
            let obj = fam.as_object_mut().ok_or("decoder family missing")?;
            for k in
                ["innate_drive_mask", "innate_gain", "innate_cue_lane", "innate_cue_inverted", "innate_requires_reach"]
            {
                obj.remove(k);
            }
        }
    }
    ensure(od == nd, "legacy terrain continuation changed action readout coordinates or bias")?;
    if old["decoder"] != new["decoder"] {
        changes.push(
            "current gene-compiled innate decoder dispositions; learned readout coordinates and bias retained"
                .to_owned(),
        );
    }
    Ok((target, next, changes))
}

fn verify_terrain_coordinates(a: &BrainPhenotype, b: &BrainPhenotype) -> Result<()> {
    ensure(
        a.sensor_profile() == SensorProfile::GroundedObjectSlotsV1
            && b.sensor_profile() == SensorProfile::GroundedTerrainVisionV1
            && alife_training::same_training_coordinates(a, b)
            && a.synapses()
                .iter()
                .zip(b.synapses())
                .all(|(x, y)| x.genetic_weight().to_bits() == y.genetic_weight().to_bits()),
        "terrain continuation changed neural, synapse or ordered critic coordinates",
    )?;
    let (oa, na) = (a.sensor_encoder().assignments(), b.sensor_encoder().assignments());
    ensure(
        oa.iter().all(|x| na.contains(x))
            && na.iter().all(|x| {
                oa.contains(x)
                    || matches!(
                        x.source_group(),
                        alife_core::SensorEncoderSourceGroup::HeardLanguage
                            | alife_core::SensorEncoderSourceGroup::SemanticPrior
                    )
            }),
        "terrain continuation changed existing encoder coordinates",
    )
}

fn prepare_terrain_continuation(
    prev: &Path,
    preserve: Option<u16>,
    legacy: Option<&Path>,
    tpl: Option<&Path>,
) -> Result<(
    FoundationWeightAsset,
    FoundationTrainerCheckpoint,
    PpoValueHeadCheckpoint,
    FoundationTerrainContinuationReceipt,
)> {
    ensure(
        !prev.join("terrain-continuation.json").exists(),
        "terrain continuation requires the original sealed cycle, not another transfer",
    )?;
    let sealed = load_cycle_continuation(prev, preserve)?;
    let orig: FoundationCycleReceipt = read_json(&prev.join("cycle.json"))?;
    let src = sealed.asset;
    ensure(
        src.manifest().sensor_profile() == SensorProfile::GroundedObjectSlotsV1,
        "terrain continuation requires a grounded-object checkpoint",
    )?;
    let (target, next, old_hash, changes) = if let (Some(l), Some(t)) = (legacy, tpl) {
        let (target, next, changes) =
            prepare_legacy_terrain_binding(&src, &sealed.actor, l, t, orig.seed, sealed.founder_seed_base)?;
        (target, next, sealed.actor.phenotype_hash, changes)
    } else {
        ensure(
            legacy.is_none() && tpl.is_none(),
            "legacy continuation requires both authenticated export and trained terrain template",
        )?;
        let (g, d) =
            founder_genome_and_dev(orig.seed, sealed.founder_seed_base, src.manifest().sensor_profile(), &src)?;
        let (old, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g.clone(), d.clone(), src.clone())?;
        let (target, next) = rebind_to_profile(&g, &d, SensorProfile::GroundedTerrainVisionV1, &src)?;
        verify_terrain_coordinates(&old, &next)?;
        (target, next, old.phenotype_hash(), Vec::new())
    };
    let (mut actor, n) = (sealed.actor, src.weights().len());
    actor.config.validate()?;
    actor.stage_mask.validate_for(&next).map_err(|_| "terrain continuation source stage mask is malformed")?;
    ensure(
        actor.schema_version == 2
            && actor.phenotype_hash == old_hash
            && actor.first_moment.len() == n
            && actor.second_moment.len() == n
            && actor.update_ages.len() == n
            && actor.weights.iter().chain(&actor.first_moment).chain(&actor.second_moment).all(|v| v.is_finite())
            && actor.second_moment.iter().all(|v| *v >= 0.0)
            && actor
                .update_ages
                .iter()
                .zip(&actor.first_moment)
                .zip(&actor.second_moment)
                .all(|((age, m), v)| *age <= actor.optimizer_step && (*age != 0 || (*m == 0.0 && *v == 0.0)))
            && sealed.value.feature_count == next.neuron_count(),
        "terrain continuation source actor or ordered value features are incompatible",
    )?;
    PpoTrainingState::from_checkpoint(sealed.value.clone())?;
    actor.phenotype_hash = next.phenotype_hash();
    actor.source_foundation_digest = target.digest();
    let blake = |p: std::path::PathBuf| -> Result<String> { Ok(blake3::hash(&std::fs::read(p)?).to_hex().to_string()) };
    let source_file_blake3 =
        ["cycle.json", "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"]
            .iter()
            .map(|name| Ok(((*name).to_owned(), blake(prev.join(name))?)))
            .collect::<Result<_>>()?;
    let receipt = FoundationTerrainContinuationReceipt {
        schema_version: 1,
        source_directory: prev.canonicalize()?,
        source_file_blake3,
        source_asset_digest: digest(&src),
        target_asset_digest: digest(&target),
        target_phenotype_hash: next.phenotype_hash(),
        actor_optimizer_step: actor.optimizer_step,
        value_optimizer_step: sealed.value.optimizer_step,
        biological_objective_version: orig.biological_objective_version,
        preserved_weight_count: n,
        optimizer_reset: false,
        value_state_reset: false,
        personal_lifetime_restored: false,
        legacy_source_export: legacy.map(Path::canonicalize).transpose()?,
        terrain_template: tpl.map(Path::canonicalize).transpose()?,
        source_phenotype_blake3: legacy.map(|p| blake(p.join("source-phenotype.json"))).transpose()?,
        explicit_interface_changes: changes,
    };
    Ok((target, actor, sealed.value, receipt))
}

pub fn continue_foundation_to_terrain(
    previous: &Path,
    output: &Path,
    preserve_from: Option<u16>,
) -> Result<FoundationTerrainContinuationReceipt> {
    continue_foundation_to_terrain_with_legacy(previous, output, preserve_from, None, None)
}
pub fn continue_foundation_to_terrain_with_legacy(
    previous: &Path,
    output: &Path,
    preserve_from: Option<u16>,
    legacy: Option<&Path>,
    terrain_template: Option<&Path>,
) -> Result<FoundationTerrainContinuationReceipt> {
    let (asset, actor, _, receipt) = prepare_terrain_continuation(previous, preserve_from, legacy, terrain_template)?;
    crate::foundation_training_output::in_new_directory(
        output,
        || {
            st::write(output.join("trained.alife-foundation"), asset.encode_canonical()?)?;
            st::write(output.join("actor-checkpoint.json"), serde_json::to_vec(&actor)?)?;
            for n in ["cycle.json", "value-checkpoint.json"] {
                st::copy(previous.join(n), output.join(n))?;
            }
            let cycle: FoundationCycleReceipt = read_json(&previous.join("cycle.json"))?;
            if cycle.critic_residual_update_sha256.is_some() {
                let n = crate::foundation_critic_correction::RESIDUAL_UPDATE;
                st::copy(previous.join(n), output.join(n))?;
            }
            write_json_pretty(output.join("terrain-continuation.json"), &receipt)
        },
        |e| {
            let _ = st::write(output.join("failure.txt"), e.to_string());
        },
    )?;
    Ok(receipt)
}

fn validate_terrain_continuation_package(dir: &Path, preserve: Option<u16>) -> Result<()> {
    let r: FoundationTerrainContinuationReceipt = read_json(&dir.join("terrain-continuation.json"))?;
    for (n, exp) in &r.source_file_blake3 {
        ensure(
            matches!(
                n.as_str(),
                "cycle.json" | "trained.alife-foundation" | "actor-checkpoint.json" | "value-checkpoint.json"
            ) && blake3::hash(&std::fs::read(r.source_directory.join(n))?).to_hex().as_str() == exp,
            "terrain continuation source file changed",
        )?;
    }
    let (asset, actor, _, exp) = prepare_terrain_continuation(
        &r.source_directory,
        preserve,
        r.legacy_source_export.as_deref(),
        r.terrain_template.as_deref(),
    )?;
    let saved_actor: FoundationTrainerCheckpoint = read_json(&dir.join("actor-checkpoint.json"))?;
    ensure(
        serde_json::to_vec(&r)? == serde_json::to_vec(&exp)?
            && std::fs::read(dir.join("cycle.json"))? == std::fs::read(r.source_directory.join("cycle.json"))?
            && std::fs::read(dir.join("value-checkpoint.json"))?
                == std::fs::read(r.source_directory.join("value-checkpoint.json"))?
            && asset.encode_canonical()? == std::fs::read(dir.join("trained.alife-foundation"))?
            && serde_json::to_vec(&actor)? == serde_json::to_vec(&saved_actor)?,
        "terrain continuation package changed learned state or provenance",
    )
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationAdaptationReceipt {
    pub source_directory: std::path::PathBuf,
    pub source_asset_digest: String,
    pub adapted_asset_digest: String,
    pub founder_seed_base: u64,
    pub policy_version: u64,
    pub preserved_weight_count: usize,
    pub optimizer_reset: bool,
    pub founder_biology_calibration: u16,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationFounderRefreshReceipt {
    pub schema_version: u16,
    pub source_asset_digest: String,
    pub target_asset_digest: String,
    pub source_decoder_digest: [u64; 4],
    pub target_decoder_digest: [u64; 4],
    pub source_compiler_inputs_digest: Option<[u64; 4]>,
    pub target_compiler_inputs_digest: [u64; 4],
    pub founder_seed_base: u64,
    pub preserved_neuron_count: u32,
    pub preserved_weight_count: usize,
    pub optimizer_reset: bool,
    pub value_state_reset: bool,
    pub promoted: bool,
    #[serde(default)]
    pub source_weight_only: bool,
    #[serde(default)]
    pub source_optimizer_reset: bool,
    #[serde(default)]
    pub metadata_rebuilt: bool,
    #[serde(default)]
    pub source_policy_version: u64,
    #[serde(default)]
    pub target_policy_version: u64,
    #[serde(default)]
    pub preserved_address_map_digest: Option<alife_core::Blake3Digest>,
}

const TERRAIN_REBIND_SOURCE_DIGEST: &str = "b83c0a689fd6c672c4826dd06f9ea4463587c840139579b2b3c063c91028dab4";
const TERRAIN_REBIND_SOURCE_PARENT_DIGEST: &str = "8a10a0a5eb350f4a24f1c9535e4e4b8f1e10240da905a32a9b0c1b5a0719c6d9";

pub fn refresh_terrain_founder(previous: &Path, output: &Path) -> Result<FoundationFounderRefreshReceipt> {
    let r: FoundationAdaptationReceipt = read_json(&previous.join("adaptation.json"))?;
    let src = read_foundation_asset(&previous.join("trained.alife-foundation"))?;
    let (target, adaptation, refresh) = prepare_terrain_founder_refresh(previous, &r, &src)?;
    let (ab, adb, rfb) =
        (target.encode_canonical()?, serde_json::to_vec_pretty(&adaptation)?, serde_json::to_vec_pretty(&refresh)?);
    std::fs::create_dir(output)?;
    st::write(output.join("trained.alife-foundation"), ab)?;
    st::write(output.join("adaptation.json"), adb)?;
    st::write(output.join("founder-refresh.json"), rfb)?;
    Ok(refresh)
}

fn prepare_terrain_founder_refresh(
    prev: &Path,
    r: &FoundationAdaptationReceipt,
    src: &FoundationWeightAsset,
) -> Result<(FoundationWeightAsset, FoundationAdaptationReceipt, FoundationFounderRefreshReceipt)> {
    let (cap, profile) = (n2048(), SensorProfile::GroundedTerrainVisionV1);
    ensure(
        r.founder_seed_base == 539_363_617
            && r.policy_version == 530
            && r.founder_biology_calibration == 2
            && r.optimizer_reset
            && r.preserved_weight_count == 32_768
            && src.weights().len() == 32_768
            && src.manifest().capacity_class_id() == cap.id()
            && src.manifest().sensor_profile() == profile
            && r.source_asset_digest == TERRAIN_REBIND_SOURCE_PARENT_DIGEST
            && r.adapted_asset_digest == TERRAIN_REBIND_SOURCE_DIGEST
            && digest(src) == r.adapted_asset_digest
            && !src.manifest().promotion_receipt().is_promoted(),
        "founder rebind requires the sealed weight-only terrain v2 source",
    )?;
    for e in std::fs::read_dir(prev)? {
        let e = e?;
        ensure(
            e.file_type()?.is_file()
                && matches!(
                    e.file_name().to_str(),
                    Some("trained.alife-foundation" | "adaptation.json" | "founder-refresh.json" | "README.md")
                ),
            "founder rebind rejects mutable checkpoints or extra package files",
        )?;
    }
    let rev: FoundationFounderRefreshReceipt = read_json(&prev.join("founder-refresh.json"))?;
    ensure(
        rev.schema_version == 1
            && rev.source_asset_digest == TERRAIN_REBIND_SOURCE_PARENT_DIGEST
            && rev.target_asset_digest == TERRAIN_REBIND_SOURCE_DIGEST
            && rev.target_decoder_digest == src.manifest().action_decoder_digest()
            && rev.founder_seed_base == r.founder_seed_base
            && rev.preserved_neuron_count == 2_048
            && rev.preserved_weight_count == src.weights().len()
            && rev.optimizer_reset
            && rev.value_state_reset
            && !rev.promoted,
        "founder rebind source revision receipt is not sealed",
    )?;
    let (g, d) = founder_genome_and_dev(r.founder_seed_base, r.founder_seed_base, profile, src)?;
    let target = PhenotypeCompiler::compile_testing_procedural_baseline(&g, &cap, &d, profile)?;
    let binding = alife_core::FoundationAbiBinding::canonical_for_capacity(&cap)?;
    let m = src.manifest();
    ensure(
        target.lobe_layout() == &alife_core::N2048FoundationLayoutV1::lobe_layout()
            && m.layout_digest() == binding.layout_digest()
            && m.route_abi_digest() == target.route_abi_digest()
            && m.plasticity_abi_digest() == target.plasticity_abi_digest()
            && m.address_map_digest() == target.persistent_address_map().digest()
            && m.weight_asset() == src.asset_ref()
            && m.weight_asset().weight_count() as usize == target.synapses().len()
            && target.neuron_count() == 2_048
            && target.synapses().len() == src.weights().len(),
        "founder rebind would change frozen N2048 coordinates or weight binding",
    )?;
    let revised = FoundationWeightAsset::from_trained_weights(&target, src.weights().to_vec(), m.training_stage())?;
    let (admitted, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, d, revised.clone())?;
    let restored: alife_core::PhenotypeCompilerInputs = serde_json::from_slice(&serde_json::to_vec(&inputs)?)?;
    ensure(
        restored == inputs
            && PhenotypeCompiler::compile_validated(&restored, &cap)? == admitted
            && !revised.manifest().promotion_receipt().is_promoted()
            && admitted.synapses().iter().zip(src.weights()).all(|(s, w)| s.genetic_weight().to_bits() == w.to_bits())
            && weights_equal(revised.weights(), src.weights()),
        "founder revision failed exact weight or compiler-resume acceptance",
    )?;
    let (src_d, tgt_d, next_pol) =
        (digest(src), digest(&revised), r.policy_version.checked_add(1).ok_or("policy version overflow")?);
    let refresh = FoundationFounderRefreshReceipt {
        schema_version: 2,
        source_asset_digest: src_d.clone(),
        target_asset_digest: tgt_d.clone(),
        source_decoder_digest: m.action_decoder_digest(),
        target_decoder_digest: admitted.candidate_decoder().canonical_digest(),
        source_compiler_inputs_digest: None,
        target_compiler_inputs_digest: inputs.canonical_digest(),
        founder_seed_base: r.founder_seed_base,
        preserved_neuron_count: admitted.neuron_count(),
        preserved_weight_count: src.weights().len(),
        optimizer_reset: false,
        value_state_reset: false,
        promoted: false,
        source_weight_only: true,
        source_optimizer_reset: r.optimizer_reset,
        metadata_rebuilt: true,
        source_policy_version: r.policy_version,
        target_policy_version: next_pol,
        preserved_address_map_digest: Some(admitted.persistent_address_map().digest()),
    };
    let adaptation = FoundationAdaptationReceipt {
        source_directory: prev.to_path_buf(),
        source_asset_digest: src_d,
        adapted_asset_digest: tgt_d,
        founder_seed_base: r.founder_seed_base,
        policy_version: next_pol,
        preserved_weight_count: src.weights().len(),
        optimizer_reset: r.optimizer_reset,
        founder_biology_calibration: r.founder_biology_calibration,
    };
    Ok((revised, adaptation, refresh))
}

pub fn adapt_foundation_to_terrain(previous: &Path, output: &Path) -> Result<FoundationAdaptationReceipt> {
    let r: FoundationCycleReceipt = read_json(&previous.join("cycle.json"))?;
    let src = read_foundation_asset(&previous.join("trained.alife-foundation"))?;
    ensure(
        r.next_cohort_optimizer_rebound
            && digest(&src) == r.new_asset_digest
            && src.manifest().sensor_profile() == SensorProfile::GroundedObjectSlotsV1,
        "adaptation requires a sealed grounded-object source cohort",
    )?;
    let founder = if r.founder_seed_base == 0 { r.seed } else { r.founder_seed_base };
    let (g, d) = founder_genome_and_dev(r.seed, founder, SensorProfile::GroundedObjectSlotsV1, &src)?;
    let (old, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g.clone(), d.clone(), src.clone())?;
    let tgt = PhenotypeCompiler::compile_testing_procedural_baseline(
        &g,
        &n2048(),
        &d,
        SensorProfile::GroundedTerrainVisionV1,
    )?;
    ensure(
        old.persistent_address_map().digest() == tgt.persistent_address_map().digest()
            && old.synapses().len() == tgt.synapses().len()
            && old.synapses().iter().zip(tgt.synapses()).all(|(a, b)| {
                (a.source(), a.target(), a.route_index(), a.kind())
                    == (b.source(), b.target(), b.route_index(), b.kind())
            }),
        "terrain adaptation changed inherited synapse coordinates",
    )?;
    let adapted =
        FoundationWeightAsset::from_trained_weights(&tgt, src.weights().to_vec(), src.manifest().training_stage())?;
    ensure(weights_equal(adapted.weights(), src.weights()), "terrain adaptation changed inherited weight bits")?;
    let cfg = new_game_cfg(r.seed, founder, SensorProfile::GroundedTerrainVisionV1)?;
    alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, &adapted)?;
    let res = FoundationAdaptationReceipt {
        source_directory: previous.to_path_buf(),
        source_asset_digest: digest(&src),
        adapted_asset_digest: digest(&adapted),
        founder_seed_base: founder,
        policy_version: r.policy_version.checked_add(1).ok_or("policy version overflow")?,
        preserved_weight_count: src.weights().len(),
        optimizer_reset: true,
        founder_biology_calibration: 2,
    };
    std::fs::create_dir(output)?;
    st::write(output.join("trained.alife-foundation"), adapted.encode_canonical()?)?;
    write_json_pretty(output.join("adaptation.json"), &res)?;
    Ok(res)
}

fn organism_energy(rt: &GpuLiveBrainRuntime, id: OrganismId) -> Result<f32> {
    Ok(rt.world().organism_registry().get(id).ok_or("training organism missing from world")?.biochemistry().body.energy)
}
fn joint_action(b: &alife_gpu_backend::GpuTrainingRolloutReceipt) -> Result<PpoJointAction> {
    let a = PpoJointAction {
        candidate_count: u16::try_from(b.forced_motor_slots.len())?,
        representative_mask: b.representative_mask,
        motor_masks: b.motor_masks,
        representative: b.representative_index,
        forced_slots: b.forced_motor_slots.iter().copied().map(Some).collect(),
        motor_candidates: b.motor_indices.map(|i| (i != u16::MAX).then_some(i)),
        old_joint_log_probability: b.on_policy_log_probability()?,
        temperature: b.sampling.temperature,
    };
    a.validate(b.sampling.temperature)?;
    Ok(a)
}

struct CycleSpec<'a> {
    seed: u64,
    training_ticks: usize,
    previous: Option<&'a Path>,
    fresh_sensor_profile: Option<SensorProfile>,
    food_available_world_tick: Option<u64>,
    lesson: Option<FoundationTeacherLesson>,
    preserve_objective_from: Option<u16>,
    sampling_temperature: f32,
    rehearsal_epochs: u32,
    archived_replay: Option<(&'a Path, u32)>,
    center_actor_advantages: bool,
    capture_only: bool,
    capture_source: Option<&'a Path>,
    preserve_final_life: bool,
    food_need_condition: crate::FoundationFoodNeedCondition,
    retain_resident: bool,
}
impl CycleSpec<'_> {
    fn new(seed: u64, training_ticks: usize) -> Self {
        Self {
            seed,
            training_ticks,
            previous: None,
            fresh_sensor_profile: None,
            food_available_world_tick: None,
            lesson: None,
            preserve_objective_from: None,
            sampling_temperature: default_sampling_temperature(),
            rehearsal_epochs: 0,
            archived_replay: None,
            center_actor_advantages: false,
            capture_only: false,
            capture_source: None,
            preserve_final_life: false,
            food_need_condition: crate::FoundationFoodNeedCondition::default(),
            retain_resident: false,
        }
    }
}

pub fn run_foundation_training_cycle(
    output: &Path,
    seed: u64,
    training_ticks: usize,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(output, CycleSpec::new(seed, training_ticks))
}
/// Start a procedural founder under a chosen sensor contract. Continuation
/// always obtains its profile from the authenticated checkpoint instead.
pub fn run_fresh_foundation_training_cycle(
    output: &Path,
    seed: u64,
    training_ticks: usize,
    profile: SensorProfile,
    lesson: Option<FoundationTeacherLesson>,
    food_available_world_tick: Option<u64>,
) -> Result<FoundationCycleReceipt> {
    ensure(lesson.is_none() || food_available_world_tick.is_none(), "food delay and lesson cannot be combined")?;
    run_cycle_with_spec(
        output,
        CycleSpec {
            fresh_sensor_profile: Some(profile),
            lesson,
            food_available_world_tick,
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn run_foundation_training_cycle_with_food_delay(
    output: &Path,
    seed: u64,
    training_ticks: usize,
    food_available_world_tick: u64,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(
        output,
        CycleSpec {
            food_available_world_tick: Some(food_available_world_tick),
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_training_cycle(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(output, CycleSpec { previous: Some(previous), ..CycleSpec::new(seed, training_ticks) })
}
pub fn resume_foundation_training_cycle_with_food_delay(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    food_available_world_tick: u64,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            food_available_world_tick: Some(food_available_world_tick),
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn run_foundation_training_cycle_with_lesson(
    previous: Option<&Path>,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    lesson: FoundationTeacherLesson,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(output, CycleSpec { previous, lesson: Some(lesson), ..CycleSpec::new(seed, training_ticks) })
}
pub fn resume_foundation_training_cycle_with_food_need(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    lesson: FoundationTeacherLesson,
    sampling_temperature: f32,
    food_need_condition: crate::FoundationFoodNeedCondition,
) -> Result<FoundationCycleReceipt> {
    food_need_condition.validate_lesson(Some(lesson))?;
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson: Some(lesson),
            sampling_temperature,
            food_need_condition,
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_training_cycle_with_final_private_life(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    lesson: FoundationTeacherLesson,
    sampling_temperature: f32,
    food_need_condition: crate::FoundationFoodNeedCondition,
) -> Result<FoundationCycleReceipt> {
    food_need_condition.validate_lesson(Some(lesson))?;
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson: Some(lesson),
            sampling_temperature,
            food_need_condition,
            preserve_final_life: true,
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_training_cycle_with_lesson_temperature(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    lesson: FoundationTeacherLesson,
    sampling_temperature: f32,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson: Some(lesson),
            sampling_temperature,
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_grab_cycle_with_centered_actor_advantages(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    sampling_temperature: f32,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson: Some(FoundationTeacherLesson::GrabFood),
            sampling_temperature,
            center_actor_advantages: true,
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_grab_cycle_with_acquisition_rehearsal(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    sampling_temperature: f32,
    rehearsal_epochs: u32,
) -> Result<FoundationCycleReceipt> {
    crate::foundation_acquisition_rehearsal::validate_rehearsal_epochs(rehearsal_epochs)?;
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson: Some(FoundationTeacherLesson::GrabFood),
            sampling_temperature,
            rehearsal_epochs,
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_grab_cycle_with_archived_success_replay(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    sampling_temperature: f32,
    manifest: &Path,
    epochs: u32,
) -> Result<FoundationCycleReceipt> {
    let archive: crate::ArchivedSuccessManifest =
        serde_json::from_slice(&crate::foundation_archived_success_replay::read_archive_bytes(manifest)?)?;
    crate::foundation_archived_success_replay::validate_archive_request(&archive, epochs)?;
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson: Some(FoundationTeacherLesson::GrabFood),
            sampling_temperature,
            archived_replay: Some((manifest, epochs)),
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn resume_foundation_training_cycle_with_objective_transition(
    previous: &Path,
    output: &Path,
    seed: u64,
    training_ticks: usize,
    source_objective_version: u16,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<FoundationCycleReceipt> {
    run_cycle_with_spec(
        output,
        CycleSpec {
            previous: Some(previous),
            lesson,
            preserve_objective_from: Some(source_objective_version),
            ..CycleSpec::new(seed, training_ticks)
        },
    )
}
pub fn capture_foundation_critic_trajectory(
    previous: &Path,
    output: &Path,
    seed: u64,
    decisions: usize,
    sampling_temperature: f32,
) -> Result<Value> {
    ensure(
        (16..=2048).contains(&decisions) && previous.join("cycle.json").is_file(),
        "critic capture needs a sealed checkpoint and 16..=2048 decisions",
    )?;
    let timing = CycleStageTiming::from_environment(
        || json!({"purpose":"critic_capture_only","seed":seed,"requested_decisions":decisions,"sampling_temperature":sampling_temperature}),
    );
    let spec = CycleSpec {
        previous: Some(previous),
        lesson: Some(FoundationTeacherLesson::GrabFood),
        sampling_temperature,
        capture_only: true,
        ..CycleSpec::new(seed, decisions)
    };
    let res = run_foundation_training_cycle_profiled(output, spec, &timing).and_then(|o| match o {
        FoundationCycleOutcome::CriticCapture(r) => Ok(r),
        FoundationCycleOutcome::Trained(_) => Err("critic capture unexpectedly trained actor".into()),
        FoundationCycleOutcome::Resident(_) => Err("critic capture unexpectedly retained a learner".into()),
    });
    timing.finish(res.as_ref().err().map(|e| e.as_ref()));
    res
}

fn run_cycle_with_spec(output: &Path, spec: CycleSpec<'_>) -> Result<FoundationCycleReceipt> {
    let timing = CycleStageTiming::from_environment(|| {
        json!({"source_head_declared":std::env::var("ALIFE_PHASE31_SOURCE_HEAD").ok(),
            "binary_sha256_declared":std::env::var("ALIFE_FOUNDATION_PROFILE_BINARY_SHA256").ok(),
            "executable":std::env::current_exe().ok().map(|p| p.to_string_lossy().into_owned()),
            "package_version":env!("CARGO_PKG_VERSION"),"debug_assertions":cfg!(debug_assertions),
            "target_os":std::env::consts::OS,"target_arch":std::env::consts::ARCH,
            "seed":spec.seed,"requested_decisions":spec.training_ticks,"sampling_temperature":spec.sampling_temperature,
            "lesson":spec.lesson,"food_need_condition":spec.food_need_condition,"continuation_requested":spec.previous.is_some(),
            "preserve_final_private_life_requested":spec.preserve_final_life,"rehearsal_epochs":spec.rehearsal_epochs,
            "archived_replay_epochs":spec.archived_replay.map(|(_, e)| e)})
    });
    let res = run_foundation_training_cycle_profiled(output, spec, &timing).and_then(|o| match o {
        FoundationCycleOutcome::Trained(r) => Ok(*r),
        FoundationCycleOutcome::CriticCapture(_) => Err("unexpected critic capture in training".into()),
        FoundationCycleOutcome::Resident(_) => Err("unexpected resident learner in ordinary training".into()),
    });
    timing.finish(res.as_ref().err().map(|e| e.as_ref()));
    res
}

enum FoundationCycleOutcome {
    Trained(Box<FoundationCycleReceipt>),
    CriticCapture(Value),
    Resident(Box<resident::ResidentEpisode>),
}

fn is_unambiguous_cycle_dir(p: &Path) -> bool {
    p.join("cycle.json").is_file() && !p.join("adaptation.json").is_file() && !p.join("warmup.json").is_file()
}

fn admit_cycle_source(spec: &CycleSpec<'_>) -> Result<AdmittedCycleState> {
    ensure(
        spec.previous.is_none() || spec.fresh_sensor_profile.is_none(),
        "cannot override a checkpoint's sensor profile",
    )?;
    let (mut reset, mut trans_from) = (false, None);
    let (asset, pol, actor, value, founder) = if let Some(prev) = spec.previous {
        if prev.join("adaptation.json").is_file() {
            let r: FoundationAdaptationReceipt = read_json(&prev.join("adaptation.json"))?;
            let a = read_foundation_asset(&prev.join("trained.alife-foundation"))?;
            ensure(
                digest(&a) == r.adapted_asset_digest
                    && r.optimizer_reset
                    && r.founder_biology_calibration == 2
                    && a.manifest().sensor_profile() == SensorProfile::GroundedTerrainVisionV1
                    && r.preserved_weight_count == a.weights().len(),
                "invalid explicit terrain adaptation handoff",
            )?;
            reset = true;
            (a, r.policy_version, None, None, r.founder_seed_base)
        } else if prev.join("warmup.json").is_file() {
            let r: FoundationWarmupReceipt = read_json(&prev.join("warmup.json"))?;
            ensure(
                r.next_cohort_optimizer_rebound
                    && r.demonstration_count != 0
                    && r.category_counts.iter().sum::<usize>() == r.demonstration_count,
                "previous warm-up is not a balanced sealed handoff",
            )?;
            let a = read_foundation_asset(&prev.join("trained.alife-foundation"))?;
            ensure(digest(&a) == r.trained_asset_digest, "warm-up exported asset does not match its receipt")?;
            let act: FoundationTrainerCheckpoint = read_json(&prev.join("actor-checkpoint.json"))?;
            let val: PpoValueHeadCheckpoint = read_json(&prev.join("value-checkpoint.json"))?;
            ensure(
                act.source_foundation_digest == a.digest()
                    && act.optimizer_step == r.actor_optimizer_step
                    && weights_equal(&act.weights, a.weights())
                    && val.last_updated_policy_version.is_none()
                    && val.optimizer_step == 0,
                "warm-up optimizer/value checkpoint does not match actor",
            )?;
            (a, 1, Some(act), Some(val), r.founder_seed_base)
        } else {
            let c = load_cycle_continuation(prev, spec.preserve_objective_from)?;
            trans_from = c.objective_transition_from;
            (c.asset, c.policy_version, Some(c.actor), Some(c.value), c.founder_seed_base)
        }
    } else {
        let asset = match spec.fresh_sensor_profile {
            Some(profile) => crate::initial_n2048_care_asset_for_profile(spec.seed, profile)?,
            None => initial_n2048_care_asset(spec.seed)?,
        };
        (asset, 0, None, None, spec.seed)
    };
    ensure(
        spec.lesson.is_none() || asset.manifest().sensor_profile().uses_terrain_vision_v1_layout(),
        "navigation curriculum requires explicit --adapt-terrain before resuming an old founder",
    )?;
    Ok(AdmittedCycleState {
        asset,
        policy_version: pol,
        restored_actor: actor,
        restored_value: value,
        founder_seed_base: founder,
        objective_state_reset: reset,
        objective_transition_from: trans_from,
        resident: None,
    })
}

fn run_foundation_training_cycle_profiled(
    output: &Path,
    mut spec: CycleSpec<'_>,
    timing: &CycleStageTiming,
) -> Result<FoundationCycleOutcome> {
    spec.food_need_condition.validate_lesson(spec.lesson)?;
    let prev = spec.previous;
    ensure(
        !spec.preserve_final_life
            || (!spec.capture_only
                && prev.is_some_and(|p| {
                    p.is_file()
                        || (p.is_dir()
                            && p.join("cycle.json").is_file()
                            && !p.join("adaptation.json").exists()
                            && !p.join("warmup.json").exists())
                })),
        "final private-life capture requires an existing current file or sealed directory continuation",
    )?;
    spec.preserve_final_life |= prev.is_some_and(Path::is_file);
    let adm_st = timing.stage("source_admission");
    cycle_ppo_config(spec.sampling_temperature)?;
    let reloc = spec.lesson == Some(FoundationTeacherLesson::RelocatedFood);
    ensure(
        !reloc || spec.food_available_world_tick.is_none(),
        "relocated-food lesson cannot be combined with a delayed-food placement gate",
    )?;
    ensure(
        !reloc || (1..=2048).contains(&spec.training_ticks),
        "relocated-food collection requires 1..=2048 training decisions",
    )?;
    ensure(
        !prev.is_some_and(|p| {
            ["cycle.json", "adaptation.json", "warmup.json"].iter().filter(|n| p.join(n).is_file()).count() > 1
        }),
        "source has ambiguous training continuation receipts",
    )?;
    let is_grab = spec.lesson == Some(FoundationTeacherLesson::GrabFood) && prev.is_some_and(is_unambiguous_cycle_dir);
    ensure(
        !spec.center_actor_advantages
            || (!spec.capture_only
                && spec.rehearsal_epochs == 0
                && spec.archived_replay.is_none()
                && spec.preserve_objective_from.is_none()
                && spec.food_available_world_tick.is_none()
                && is_grab),
        "actor advantage centering requires a sealed GrabFood continuation without other overrides",
    )?;
    if spec.rehearsal_epochs != 0 || spec.archived_replay.is_some() {
        if spec.rehearsal_epochs != 0 {
            crate::foundation_acquisition_rehearsal::validate_rehearsal_epochs(spec.rehearsal_epochs)?;
        }
        ensure(is_grab, "acquisition rehearsal requires an existing sealed GrabFood continuation")?;
    }
    ensure(
        spec.seed != 0 && (1..=36_000).contains(&spec.training_ticks),
        "cycle needs a nonzero seed and 1..=36000 training ticks",
    )?;
    ensure(spec.food_available_world_tick != Some(0), "food availability tick must be positive")?;
    ensure(
        !(spec.food_available_world_tick.is_some() && spec.lesson.is_some()),
        "a delayed food gate cannot be combined with a lesson layout",
    )?;
    ensure(
        spec.preserve_objective_from.is_none() || prev.is_some_and(is_unambiguous_cycle_dir),
        "objective transition requires an unambiguous sealed existing cycle",
    )?;
    let admitted = admit_cycle_source(&spec)?;
    adm_st.finish();
    spec.capture_source = spec.capture_only.then_some(prev).flatten();
    crate::foundation_training_output::in_new_directory(
        output,
        || {
            timing.own_output(output);
            run_foundation_training_cycle_in_owned_output(output, &spec, admitted, timing)
        },
        |e| {
            record_cycle_failure(output, e, spec.seed, spec.training_ticks, spec.food_available_world_tick, spec.lesson)
        },
    )
}

fn record_cycle_failure(
    output: &Path,
    err: &dyn std::error::Error,
    seed: u64,
    ticks: usize,
    delay: Option<u64>,
    lesson: Option<FoundationTeacherLesson>,
) {
    let _ = write_json_pretty(
        output.join("failure.json"),
        &json!({"error":err.to_string(),"seed":seed,"requested_waking_decisions":ticks,"food_available_world_tick":delay,"lesson":lesson}),
    );
}

struct AdmittedCycleState {
    asset: FoundationWeightAsset,
    policy_version: u64,
    restored_actor: Option<FoundationTrainerCheckpoint>,
    restored_value: Option<PpoValueHeadCheckpoint>,
    founder_seed_base: u64,
    objective_state_reset: bool,
    objective_transition_from: Option<u16>,
    resident: Option<resident::ResidentLearner>,
}

fn poll_terminal_biology(
    rt: &mut GpuLiveBrainRuntime,
    id: OrganismId,
    min_e: Option<&mut f32>,
) -> Result<(Option<BiochemistryState>, Option<u64>)> {
    if let Some(rec) = rt.world().organism_registry().get(id) {
        if let Some(me) = min_e {
            *me = me.min(rec.biochemistry().body.energy);
        }
        return Ok((
            (!rec.lifecycle().is_alive()).then_some(*rec.biochemistry()),
            rec.lifecycle().death_tick().map(|t| t.raw()),
        ));
    }
    let dt = rt
        .archive_retirement_receipt(id)
        .ok_or("cycle organism missing without an archived retirement")?
        .death_tick
        .raw();
    let bio = rt.take_foundation_terminal_biology(id).ok_or("archived death lacks the world-owned terminal biology")?;
    ensure(bio.tick.raw() == dt, "archived death tick disagrees with terminal biology")?;
    if let Some(me) = min_e {
        *me = me.min(bio.body.energy);
    }
    Ok((Some(bio), Some(dt)))
}

struct CaptureReceiptCtx<'a> {
    output: &'a Path,
    previous: &'a Path,
    spec: &'a CycleSpec<'a>,
    policy: u64,
    founder: u64,
    actor_before: u32,
    value_before: u32,
    source: &'a FoundationReplaySource,
    phenotype: &'a BrainPhenotype,
    ppo: PpoConfig,
    refs: &'a [FoundationReplayRecordRef],
    transitions: &'a [PpoTransition],
    features: Vec<Vec<f32>>,
    death_tick: Option<u64>,
    world_ticks: u64,
    coll_secs: f64,
    energies: [f32; 3],
    gap_reward: f32,
    curr_rows: &'a [crate::FoundationCurriculumRewardRow],
    grab_acqs: &'a [crate::FoundationGrabAcquisition],
}

fn write_critic_capture(
    c: CaptureReceiptCtx<'_>,
    tr: &mut FoundationTrainer,
    val: &mut PpoTrainingState,
    init_cp: &[u8],
) -> Result<Value> {
    let n = c.transitions.len();
    ensure(
        c.features.len() == c.refs.len()
            && c.features
                .iter()
                .all(|r| r.len() == c.phenotype.neuron_count() as usize && r.iter().all(|v| v.is_finite()))
            && serde_json::to_vec(&tr.checkpoint()?)? == init_cp,
        "critic capture changed actor or has malformed GPU features",
    )?;
    let saved_v: PpoValueHeadCheckpoint = read_json(&c.previous.join("value-checkpoint.json"))?;
    ensure(val.checkpoint(tr.session())? == saved_v, "critic capture changed value/Adam state")?;
    let fbytes: Vec<u8> = c.features.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    st::write(c.output.join("critic-features.f32le"), &fbytes)?;
    let mut src_files = serde_json::Map::new();
    for f in ["cycle.json", "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"] {
        src_files.insert(f.into(), json!(sha256_file(c.previous.join(f))?));
    }
    for f in ["actor-checkpoint.json", "value-checkpoint.json"] {
        st::copy(c.previous.join(f), c.output.join(f))?;
    }
    let rows: Vec<_> = c.transitions.iter().enumerate().map(|(i, t)| {
        let term = t.boundary == PpoBoundary::Terminated;
        let g = if term { 0.0 } else { (-std::f64::consts::LN_2 * f64::from(t.elapsed_seconds) / f64::from(c.ppo.discount_half_life_seconds)).exp() };
        json!({"row":i,"current":i,"next":if term {i} else {i+1},"decision_tick":c.refs[i].tick,"next_decision_tick":c.refs.get(i+1).map(|r| r.tick),
            "reward":t.reward,"elapsed_seconds":t.elapsed_seconds,"gamma":g,"discount":g,
            "boundary":if term {"Terminated"} else if i+1==n {"Truncated"} else {"Continuing"},"current_value":t.old_value,"next_value":t.next_value})
    }).collect();
    let rec = json!({"schema":1,"purpose":"critic_capture_only","sealed_training_cycle":false,"seed":c.spec.seed,
        "policy_version":c.policy,"collection_policy_version":c.policy,"actor_policy":saved_v.last_updated_policy_version,
        "source_actor_policy_version":saved_v.last_updated_policy_version,"source":c.source,"source_checkpoint":c.previous,
        "source_file_sha256":src_files,"founder_seed_base":c.founder,"sampling_temperature":c.spec.sampling_temperature,
        "biological_objective_version":BIOLOGICAL_OBJECTIVE_VERSION,"actor_optimizer_step":c.actor_before,"value_optimizer_step":c.value_before,
        "actor_optimizer_updates":0,"value_optimizer_updates":0,"actor_and_Adam_unchanged":true,"critic_and_Adam_unchanged":true,
        "normal_production_biology_and_lifetime_learning":true,"age_death_policy_matches_existing_training":true,
        "requested_decisions":c.spec.training_ticks,"transition_count":n,"captured_feature_rows":c.features.len(),"feature_states":c.features.len(),
        "feature_count":c.phenotype.neuron_count(),"feature_file":"critic-features.f32le","features_file":"critic-features.f32le",
        "features_encoding":"row_major_f32_little_endian","features_sha256":alife_training::native_receipt::sha256(&fbytes),
        "features_authority":"production_GPU_after_inference_active_activation_bank",
        "discount_half_life_seconds":c.ppo.discount_half_life_seconds,"gae_half_life_seconds":c.ppo.gae_half_life_seconds,
        "terminal_death_tick":c.death_tick,"world_ticks_elapsed":c.world_ticks,"collection_seconds":c.coll_secs,
        "initial_energy":c.energies[0],"minimum_energy":c.energies[1],"final_energy":c.energies[2],
        "sleep_gap_reward_total":c.gap_reward,"curriculum_reward_rows":c.curr_rows,"grab_food_acquisitions":c.grab_acqs,
        "rows":rows,"transitions":rows,"truncation_semantics":"actual_next_state_continuation; only_confirmed_death_zeroes_bootstrap"});
    write_json_pretty(c.output.join("critic-capture.json"), &rec)?;
    st::write(c.output.join("phase.txt"), "critic-capture-complete-no-optimizer-update")?;
    Ok(rec)
}

fn run_foundation_training_cycle_in_owned_output(
    output: &Path,
    spec: &CycleSpec<'_>,
    admitted: AdmittedCycleState,
    timing: &CycleStageTiming,
) -> Result<FoundationCycleOutcome> {
    let (seed, ticks, delay, lesson) = (spec.seed, spec.training_ticks, spec.food_available_world_tick, spec.lesson);
    let capture_only = spec.capture_source.is_some();
    let AdmittedCycleState {
        asset,
        policy_version: pol,
        restored_actor,
        restored_value,
        founder_seed_base: founder,
        objective_state_reset,
        objective_transition_from,
        resident,
    } = admitted;
    ensure(
        resident.is_none() || (spec.retain_resident && !capture_only),
        "resident learner cannot enter a capture-only or ordinary cycle",
    )?;
    st::write(output.join("initial.alife-foundation"), asset.encode_canonical()?)?;
    st::write(output.join("phase.txt"), "source-written")?;

    let w_st = timing.stage("world_lesson_setup");
    let cfg = new_game_cfg(seed, founder, asset.manifest().sensor_profile())?;
    let mut game = alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, &asset)?;
    ft::ground_foundation_training_world(&mut game.world)?;
    game.world.set_age_death_disabled_for_new_game(true)?;
    let mut scenario = if lesson.is_some() {
        Some(ft::configure_foundation_scenario_with_food_need(
            &mut game.world,
            seed,
            lesson,
            None,
            true,
            spec.food_need_condition,
        )?)
    } else {
        None
    };
    if let Some(s) = &mut scenario {
        s.repeat_vocabulary = lesson != Some(FoundationTeacherLesson::VocabularyProduction);
    }
    let reloc = if lesson == Some(FoundationTeacherLesson::RelocatedFood) {
        Some(ft::relocated_food::RelocatedFoodCollector::new(
            &game.world,
            scenario.as_ref().ok_or("relocated-food scenario missing")?,
            seed,
        )?)
    } else {
        None
    };
    let mut creatures = game.creatures;
    for c in &mut creatures {
        let b = game
            .world
            .organism_registry()
            .get(c.organism_id)
            .ok_or("scenario founder is missing from the world")?
            .biochemistry();
        (c.development_tick, c.mind.tick, c.mind.homeostasis) = (b.development.last_update_tick, b.tick, b.homeostasis);
    }
    w_st.finish();

    let b_st = timing.stage("backend_runtime_setup");
    let backend = match &resident {
        Some(l) => l.trainer.session().backend().new_staging_like_live()?,
        None => GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?,
    };
    let mut rt = GpuLiveBrainRuntime::new_profiled_foundation_training(
        backend,
        game.world,
        seed,
        BrainScaleTier::Standard2048,
        cfg.sensor_profile,
        alife_archive::LineageLibraryConfig::profile_default(output.join("lineage")),
        format!("n2048-cycle-{seed}"),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
        cycle_sampling_config(seed, pol, spec.sampling_temperature)?,
    )?;
    b_st.finish();
    let delayed_food = if delay.is_some() {
        let id = rt.world().entity_id("food-01").ok_or("training world is missing its food resource")?;
        let orig = rt.world().entity(id).ok_or("training food resource is missing")?.position;
        Some((id, orig, rt.move_player_food(id, alife_core::Vec3f::new(390.0, 0.0, 340.0))?))
    } else {
        None
    };
    let pos = |label| -> Result<[f32; 3]> {
        let e = rt.world().entity_id(label).ok_or("scenario object is missing")?;
        Ok(rt.world().entity(e).ok_or("scenario object is missing")?.position.to_array())
    };
    write_json_pretty(
        output.join("scenario.json"),
        &json!({"world_seed":seed,"founder_seed_base":founder,"food_available_world_tick":delay,
        "sensor_profile":cfg.sensor_profile,"gate_closed_world_tick":scenario.as_ref().and_then(|s| s.closing_gate).map(|_| 2),
        "gate_closed_position":scenario.as_ref().and_then(|s| s.closing_gate).map(|(_, p)| p.to_array()),"lesson":lesson,
        "maze_walls":scenario.as_ref().map(|s| s.maze_walls.iter().map(|(i,p)| (i.raw(),p.to_array())).collect::<Vec<_>>()),
        "vocabulary_token":scenario.as_ref().and_then(|s| s.vocabulary_token),"teacher_cue_tokens":scenario.as_ref().map(|s| &s.teacher_cue_tokens),
        "teacher_cue_kind":"contextual_request_not_completed_action_narration",
        "food_need_initialization":scenario.as_ref().and_then(|s| s.food_need_initialization.as_ref()),
        "held_food_setup":scenario.as_ref().and_then(|s| s.held_food_setup.as_ref()),
        "reachable_food_setup":scenario.as_ref().and_then(|s| s.reachable_food_setup.as_ref()),
        "grab_food_setup":scenario.as_ref().and_then(|s| s.grab_food_setup.as_ref()),
        "vocabulary_target":scenario.as_ref().and_then(|s| s.vocabulary_target).map(|i| i.raw()),
        "food_position":pos("food-01")?,"blocker_position":pos("obstacle-01")?,"waypoint_position":pos("obstacle-02")?,"hazard_position":pos("hazard-01")?,
        "food_hidden_position":delayed_food.map(|(_,_,p)| p.to_array()),"food_original_position":delayed_food.map(|(_,p,_)| p.to_array()),"age_death_disabled":true}),
    )?;

    let d_st = timing.stage("initial_durable_boundary");
    let (asset_root, save_path) = (output.join("world-assets"), output.join("world.json"));
    std::fs::create_dir(&asset_root)?;
    let mut rt_cfg = alife_world::RuntimeConfig::deterministic_default(seed, BrainScaleTier::Standard2048);
    rt_cfg.features.gpu_backend_enabled = true;
    let base = alife_world::PortableSaveFile::from_headless_world(
        format!("n2048-cycle-{seed}"),
        rt.world(),
        rt_cfg,
        alife_world::AssetManifest::empty(),
        creatures,
    )?;
    base.validate_with_asset_root(&asset_root)?;
    rt.attach_durable_checkpoint_boundary(&save_path, &asset_root, base)?;
    publish_live_snapshot(&mut rt, &save_path, &asset_root, true)?;
    d_st.finish();
    if timing.enabled() {
        rt.set_performance_measurement_enabled(true);
    }
    st::write(output.join("phase.txt"), "runtime-admitted")?;

    let org_id = rt.world().organism_registry().iter().next().ok_or("new training world has no founder")?.organism_id();
    let init_e = organism_energy(&rt, org_id)?;
    let body = rt.world().organism_registry().get(org_id).ok_or("training founder is missing")?.phenotype().clone();
    let (mut min_e, mut cue_frames) = (init_e, 0);
    struct FoodCapture {
        feeding: Option<crate::FoundationFeedingFoodReceipt>,
        relocation: Option<ft::relocated_food::RelocatedFoodCollector>,
        consumed: u64,
    }
    let mut held_rows = Vec::new();
    let feeding = scenario
        .as_ref()
        .filter(|_| lesson == Some(FoundationTeacherLesson::Feeding))
        .map(|s| crate::FoundationFeedingFoodReceipt::new(org_id, s.food));
    let mut food = FoodCapture { feeding, relocation: reloc, consumed: 0 };
    let (mut grab_acqs, mut grab_gate) = (Vec::new(), crate::foundation_grab_food::GrabRewardGate::default());
    let grab_setup = scenario.as_ref().and_then(|s| s.grab_food_setup.as_ref());
    let care_sub = scenario.as_ref().and_then(|s| s.care_food_subject());
    let (mut first_cons_tick, mut avail_secs, mut first_cons_secs, mut food_hidden) =
        (None, None, None, delayed_food.is_some());

    let c_st = timing.stage("collection");
    let f_st = timing.stage("first_priming_tick_capture");
    let (started, mut tick_secs, mut append_secs) = (Instant::now(), 0.0_f64, 0.0_f64);
    let t0 = Instant::now();
    if let Some(s) = &scenario {
        crate::close_foundation_navigation_gate(&mut rt, s)?;
    }
    ft::prime_foundation_lesson_prior(&mut rt, lesson)?;
    let rel_b = food.relocation.as_mut().map(|c| c.before_step(rt.world_mut())).transpose()?;
    let care_b = care_sub.and_then(|s| s.ownership(rt.world()));
    let grab_b = grab_setup.and_then(|s| crate::foundation_grab_food::food_ownership(rt.world(), s.target));
    let feed_b = food.feeding.as_ref().map(|f| f.before_step(rt.world()));
    let (ctrl_start, ctrl_cap_b, ctrl_t0, mut no_prog) =
        (rt.world().tick().raw(), rt.foundation_training_capture_metrics(), Instant::now(), 0_u64);
    let summaries = rt.tick().map_err(|e| {
        let _ = write_json_pretty(output.join("runtime-performance-failed.json"), &rt.performance_metrics());
        format!("cycle production tick 0: {e}")
    })?;
    tick_secs += t0.elapsed().as_secs_f64();
    let mut first = rt.take_foundation_training_steps();
    ensure(first.len() == 1, &format!("cycle tick 0: expected one waking decision, got {}", first.len()))?;
    ensure(first[0].frame.organism_id() == org_id, "first training capture belongs to a different organism")?;
    let mut observe_step = |food: &mut FoodCapture,
                            world: &alife_world::HeadlessWorld,
                            step: &crate::FoundationTrainingStep,
                            sums: &[crate::LiveBrainTickSummary],
                            row: usize,
                            fb,
                            rb,
                            gb,
                            cb: Option<crate::FoodOwnershipSnapshot>,
                            hidden: bool|
     -> Result<()> {
        if let (Some(f), Some(b)) = (food.feeding.as_mut(), fb) {
            f.observe_step(world, b, step)?;
        }
        if let (Some(c), Some(b)) = (food.relocation.as_mut(), rb) {
            c.observe_step(world, b, step, sums)?;
        }
        if let Some(s) = grab_setup {
            if let Some(a) = crate::foundation_grab_food::observe_grab_acquisition(s, gb, world, step, row)? {
                grab_gate.observe(row);
                grab_acqs.push(a);
            }
        }
        let (h, ch) = scenario.as_ref().map_or((false, false), |s| {
            (
                ft::heard_foundation_teacher_cue(&step.frame, &s.teacher_cue_tokens),
                care_sub.is_some_and(|sub| sub.step_consumed(step, cb)),
            )
        });
        cue_frames += usize::from(h);
        if ch {
            held_rows.push(row);
        }
        if consumed(step) {
            ensure(!hidden, "food was consumed before the scenario made it available")?;
            food.consumed += 1;
            if first_cons_tick.is_none() {
                first_cons_tick = Some(step.patch.outcome().outcome_tick.raw());
                first_cons_secs = Some(started.elapsed().as_secs_f64());
            }
        }
        Ok(())
    };
    observe_step(&mut food, rt.world(), &first[0], &summaries, 0, feed_b, rel_b, grab_b, care_b, food_hidden)?;
    drop(summaries);
    min_e = min_e.min(
        first[0]
            .patch
            .outcome()
            .measured_physiology
            .ok_or("first sealed training patch has no measured physiology")?
            .after
            .body
            .energy,
    );
    if food_hidden && rt.world().tick().raw() >= delay.unwrap_or(u64::MAX) {
        ensure(food.consumed == 0, "food was consumed before the scenario made it available")?;
        let (fid, orig, _) = delayed_food.ok_or("missing delayed food")?;
        rt.move_player_food(fid, orig)?;
        (food_hidden, avail_secs) = (false, Some(started.elapsed().as_secs_f64()));
    }
    st::write(output.join("phase.txt"), "first-capture")?;
    ft::validate_foundation_lesson_prior(&rt, output, lesson)?;
    f_st.finish();

    let tr_st = timing.stage("trainer_construction_restore");
    let pheno = first[0].before.phenotype.as_ref().clone();
    let (mut tr, carried_val) = if let Some(mut l) = resident {
        l.trainer.rebind_for_next_cohort(pheno.clone(), asset.clone())?;
        (l.trainer, Some(l.value))
    } else {
        let mask = match &restored_actor {
            Some(cp) => cp.stage_mask.clone(),
            None => StageTrainableMask::all(&pheno)?,
        };
        let sess = alife_runtime::GpuAuthoritativeSession::new(
            rt.new_staging_like_live()?,
            alife_runtime::GpuSessionConsumerKind::Training,
        );
        let mut t = FoundationTrainer::from_session(sess, pheno.clone(), asset.clone(), mask, AdamWConfig::default())?;
        if let Some(cp) = &restored_actor {
            t.restore_checkpoint(cp)?;
        }
        (t, None)
    };
    tr_st.finish();
    let ia_st = timing.stage("initial_actor_checkpoint_capture");
    let init_cp =
        initial_actor_checkpoint_bytes(restored_actor.as_ref(), || Ok(serde_json::to_vec(&tr.checkpoint()?)?))?;
    ia_st.finish();

    let rc_st = timing.stage("remaining_collection");
    let actor_before = tr.optimizer_step();
    let source = foundation_replay_source(&pheno, &asset, pol, &init_cp)?;
    let (budget, replay_dir) = (FoundationReplayBudget::default(), output.join("replay"));
    let mut writer = FoundationReplayWriter::new(&replay_dir, source.clone(), pheno.clone(), &asset, budget)?;
    st::write(output.join("phase.txt"), "replay-writer-ready")?;
    budget.check_additional((ticks as u64 + 1) * u64::from(pheno.neuron_count()) * 4)?;
    let (mut refs, mut features, mut speech_targets) =
        (Vec::with_capacity(ticks + 1), Vec::with_capacity(ticks + 1), Vec::with_capacity(ticks + 1));
    let speech_lbl = |fr: &alife_core::PerceptionFrame,
                      prev: Option<&ExperiencePatch>,
                      act: Option<&crate::gpu_live_runtime::FoundationActivityEvidence>| {
        ft::grounded_speech_label(
            fr,
            scenario.as_ref().and_then(|s| s.vocabulary_token),
            scenario.as_ref().and_then(|s| s.vocabulary_noun),
            scenario.as_ref().and_then(|s| s.vocabulary_target),
            prev,
            act,
            lesson == Some(FoundationTeacherLesson::VocabularyProduction),
        )
    };
    let ap0 = Instant::now();
    speech_targets.push(speech_lbl(&first[0].frame, None, None));
    features.push(ft::snapshot_activation(&first[0].after_inference)?);
    refs.push(writer.append(&first[0])?);
    let (mut last_sp, mut last_sa) = {
        let step = first.pop().expect("checked waking decision");
        (step.patch, step.activity_evidence)
    };
    append_secs += ap0.elapsed().as_secs_f64();
    let (mut gap, (mut term_bio, mut death_tick)) = (false, poll_terminal_biology(&mut rt, org_id, None)?);
    let (mut stalled_since, mut last_stall) = (Instant::now(), None);
    let tick_lim = ticks.checked_mul(8).and_then(|n| n.checked_add(4_096)).ok_or("cycle world-tick limit overflow")?;
    while refs.len() <= ticks && term_bio.is_none() {
        budget.check_additional(64 * 1024 * 1024)?;
        let before = rt.world().tick().raw();
        ensure((before as usize) < tick_lim, "cycle reached its world-tick limit before enough waking decisions")?;
        let ts = Instant::now();
        if let Some(s) = &scenario {
            crate::close_foundation_navigation_gate(&mut rt, s)?;
        }
        if matches!(
            lesson,
            Some(
                FoundationTeacherLesson::EatHeldFood
                    | FoundationTeacherLesson::EatReachableFood
                    | FoundationTeacherLesson::GrabFood
            )
        ) {
            ft::prime_foundation_lesson_prior(&mut rt, lesson)?;
        }
        let rel_b = food.relocation.as_mut().map(|c| c.before_step(rt.world_mut())).transpose()?;
        let care_b = care_sub.and_then(|s| s.ownership(rt.world()));
        let grab_b = grab_setup.and_then(|s| crate::foundation_grab_food::food_ownership(rt.world(), s.target));
        let feed_b = food.feeding.as_ref().map(|f| f.before_step(rt.world()));
        let tick_out = rt.tick_outcome().map_err(|e| {
            let _ = write_json_pretty(output.join("runtime-performance-failed.json"), &rt.performance_metrics());
            format!("cycle production tick after {before}: {e}")
        })?;
        tick_secs += ts.elapsed().as_secs_f64();
        let after = rt.world().tick().raw();
        if after != before && after % 64 == 0 {
            st::write(
                output.join("phase.txt"),
                format!("collecting world_tick={after} waking_records={}", refs.len()),
            )?;
            write_json_pretty(
                output.join("progress.json"),
                &json!({"world_tick":after,"waking_records":refs.len(),
                "biology":rt.world().organism_registry().get(org_id).map(|r| r.biochemistry()),
                "checkpoint":rt.exact_checkpoint_performance_state(),"retained_learning":format!("{:?}", rt.retained_learning_recovery(org_id)),
                "tick_outcome":format!("{tick_out:?}"),"preparation_errors":format!("{:?}", rt.last_memory_preparation_errors()),
                "authority":format!("{:?}", rt.authority_telemetry())}),
            )?;
        }
        if after == before {
            no_prog += 1;
            let reason = format!("{tick_out:?}");
            if last_stall.as_ref() != Some(&reason) {
                write_json_pretty(
                    output.join("stall.json"),
                    &json!({"world_tick":before,"reason":reason,"performance":rt.performance_metrics(),
                    "checkpoint":rt.exact_checkpoint_performance_state(),"biology":rt.world().organism_registry().get(org_id).map(|r| r.biochemistry())}),
                )?;
                last_stall = Some(reason);
            }
            ensure(
                stalled_since.elapsed().as_secs() <= 300,
                &format!("cycle made no world progress for five minutes: {last_stall:?}"),
            )?;
            std::thread::yield_now();
            continue;
        }
        ensure(after == before + 1, "cycle world advanced by more than one tick")?;
        let (tb, dt) = poll_terminal_biology(&mut rt, org_id, Some(&mut min_e))?;
        if tb.is_some() {
            (term_bio, death_tick) = (tb, dt);
        }
        let was_hidden = food_hidden;
        if term_bio.is_none() && food_hidden && after >= delay.unwrap_or(u64::MAX) {
            ensure(food.consumed == 0, "food was consumed before the scenario made it available")?;
            let (fid, orig, _) = delayed_food.ok_or("missing delayed food")?;
            rt.move_player_food(fid, orig)?;
            (food_hidden, avail_secs) = (false, Some(started.elapsed().as_secs_f64()));
        }
        (stalled_since, last_stall) = (Instant::now(), None);
        let mut cap = rt.take_foundation_training_steps();
        if cap.is_empty() {
            ensure(
                rt.last_memory_preparation_errors().is_empty(),
                &format!(
                    "cycle perception preparation failed at world tick {after}: {:?}",
                    rt.last_memory_preparation_errors()
                ),
            )?;
            if term_bio.is_some() {
                break;
            }
            gap = true;
            continue;
        }
        ensure(cap.len() == 1, &format!("cycle world tick {after}: expected at most one decision"))?;
        let sums = match &tick_out {
            crate::GpuLiveTickOutcome::Progressed(s) => s.as_slice(),
            crate::GpuLiveTickOutcome::NoProgress(_) => &[],
        };
        observe_step(&mut food, rt.world(), &cap[0], sums, refs.len(), feed_b, rel_b, grab_b, care_b, was_hidden)?;
        if gap {
            verify_foundation_replay_step(&mut tr, &cap[0])?;
            writer.start_segment()?;
            gap = false;
        }
        let ap = Instant::now();
        speech_targets.push(speech_lbl(&cap[0].frame, Some(&last_sp), last_sa.as_ref()));
        features.push(ft::snapshot_activation(&cap[0].after_inference)?);
        refs.push(writer.append(&cap[0])?);
        let step = cap.pop().expect("checked waking decision");
        (last_sp, last_sa) = (step.patch, step.activity_evidence);
        append_secs += ap.elapsed().as_secs_f64();
        if term_bio.is_some() {
            break;
        }
    }
    let causal_collection = FoundationCausalCollectionMetrics::measure(
        ctrl_start,
        rt.world().tick().raw(),
        ctrl_t0.elapsed().as_secs_f64(),
        refs.len(),
        no_prog,
        ctrl_cap_b,
        rt.foundation_training_capture_metrics(),
    )?;
    ft::validate_foundation_lesson_prior(&rt, output, lesson)?;
    let coll_secs = started.elapsed().as_secs_f64();
    rc_st.finish();
    c_st.finish();

    let train_rows = refs.len() - usize::from(term_bio.is_none());
    let (boot_rows, trained_held_ev) = cycle_replay_dose(refs.len(), train_rows, &held_rows)?;
    ensure(train_rows != 0, "cycle has no complete training transition")?;
    let food_relocation = food.relocation.map(|c| c.finish(train_rows)).transpose()?;
    let feeding_food = food.feeding.map(|f| f.finish(train_rows)).transpose()?;
    timing.annotate(|| {
        json!({"actual_decisions":train_rows,"captured_replay_rows":refs.len(),"terminal_death_tick":death_tick,
            "replay_segment_count":1 + refs.windows(2).filter(|r| r[0].segment != r[1].segment).count(),
            "uncaptured_world_ticks_between_rows":refs.windows(2).map(|r| r[1].tick.saturating_sub(r[0].tick).saturating_sub(1)).sum::<u64>(),
            "legacy_collection_counters_nested_do_not_sum_with_collection":{"production_tick_seconds":tick_secs,"replay_append_seconds":append_secs}})
    });
    let gate_passed = delay.is_some_and(|a| {
        term_bio.is_none() && !food_hidden && first_cons_tick.is_some_and(|m| m > a) && avail_secs.is_some()
    });
    let world_ticks = rt.world().tick().raw();
    let final_e = match term_bio {
        Some(b) => b.body.energy,
        None => organism_energy(&rt, org_id)?,
    };
    write_json_pretty(
        output.join("timing.json"),
        &json!({"production_tick_seconds":tick_secs,"replay_append_seconds":append_secs,"collection_total_seconds":coll_secs}),
    )?;
    write_json_pretty(output.join("runtime-performance.json"), &rt.performance_metrics())?;
    st::write(output.join("phase.txt"), "collection-complete")?;
    if spec.preserve_final_life {
        publish_live_snapshot(&mut rt, &save_path, &asset_root, false)?;
    }
    st::write(output.join("replay-manifest.json"), serde_json::to_vec(&refs)?)?;

    let t_st = timing.stage("old_value_and_rollout_target_preparation");
    let (mut val, val_before, exp_val_cp) = if let Some(v) = carried_val {
        let cp = v.checkpoint(tr.session())?;
        let age = cp.optimizer_step;
        (v, age, Some(serde_json::to_vec(&cp)?))
    } else {
        let age = restored_value.as_ref().map_or(0, |c| c.optimizer_step);
        let exp = restored_value.as_ref().map(serde_json::to_vec).transpose()?;
        (restored_value.map_or_else(|| Ok(PpoTrainingState::default()), PpoTrainingState::from_checkpoint)?, age, exp)
    };
    let ppo = cycle_ppo_config(spec.sampling_temperature)?;
    let (mut blocked_n, mut coll_n, mut avoid_n, mut rest_n) = (0_u64, 0_u64, 0_u64, 0_u64);
    let rctx = RolloutReplayCtx {
        dir: &replay_dir,
        refs: &refs,
        train_rows,
        source: &source,
        phenotype: &pheno,
        body: &body,
        budget,
        half_life: ppo.discount_half_life_seconds,
    };
    let RolloutValues { values, rewards: mut ar, prev_after, mut gap_total } =
        collect_rollout_values(&rctx, &mut tr, &mut val, exp_val_cp, |patch, phys| {
            let out = patch.outcome();
            let (mut blk, mut col) = (false, false);
            for c in std::iter::once(out.physical.contact)
                .chain(out.joint.iter().flat_map(|j| j.channel_outcomes.iter().map(|ch| ch.physical.contact)))
            {
                blk |= c == alife_core::PhysicalContactKind::Blocked;
                col |= c == alife_core::PhysicalContactKind::Collision;
            }
            blocked_n += u64::from(blk);
            coll_n += u64::from(col);
            let fam = patch.decision().neural_evidence()?.action_family;
            avoid_n += u64::from(fam == alife_core::CandidateActionFamily::Avoid);
            rest_n += u64::from(
                fam == alife_core::CandidateActionFamily::Rest
                    && phys.after.homeostasis.drives.fatigue <= phys.before.homeostasis.drives.fatigue - 0.02,
            );
            Ok(())
        })?;
    if let Some(term) = term_bio {
        let before = prev_after.ok_or("terminal life has no sealed physiology")?;
        let d = discounted_gap_value(
            before,
            term,
            term.tick.raw() - before.tick.raw(),
            ppo.discount_half_life_seconds,
            &body,
        )?;
        let last = &mut ar.last_mut().ok_or("terminal life has no trainable action")?.1;
        *last = (*last + d).clamp(-1.0, 1.0);
        gap_total += d;
    }
    let mut curr_rows = Vec::new();
    if grab_setup.is_some() {
        for (row, (_, rew)) in ar.iter_mut().enumerate() {
            let c = crate::foundation_grab_food::curriculum_reward_row(row, *rew, grab_gate.reward(row, train_rows))?;
            *rew = c.combined_reward;
            curr_rows.push(c);
        }
    }
    let curr_total = curr_rows.iter().map(|r| r.curriculum_reward).sum();
    let trained_grabs = grab_acqs.iter().filter(|e| e.row < train_rows).count();
    let transitions: Vec<_> = ar
        .into_iter()
        .enumerate()
        .map(|(i, (action, reward))| -> Result<PpoTransition> {
            let term = death_tick.is_some() && i + 1 == train_rows;
            let end = if term { death_tick.ok_or("missing terminal death tick")? } else { refs[i + 1].tick };
            Ok(PpoTransition {
                policy_version: pol,
                trajectory_id: seed,
                step: i as u64,
                action,
                reward,
                old_value: values[i],
                next_value: if term { 0.0 } else { values[i + 1] },
                elapsed_seconds: (end - refs[i].tick) as f32 / 20.0,
                boundary: if term {
                    PpoBoundary::Terminated
                } else if i + 1 == train_rows {
                    PpoBoundary::Truncated
                } else {
                    PpoBoundary::Continuing
                },
            })
        })
        .collect::<Result<_>>()?;
    if capture_only {
        let rec = write_critic_capture(
            CaptureReceiptCtx {
                output,
                previous: spec.capture_source.ok_or("critic capture missing sealed source")?,
                spec,
                policy: pol,
                founder,
                actor_before,
                value_before: val_before,
                source: &source,
                phenotype: &pheno,
                ppo,
                refs: &refs,
                transitions: &transitions,
                features,
                death_tick,
                world_ticks,
                coll_secs,
                energies: [init_e, min_e, final_e],
                gap_reward: gap_total,
                curr_rows: &curr_rows,
                grab_acqs: &grab_acqs,
            },
            &mut tr,
            &mut val,
            &init_cp,
        )?;
        t_st.finish();
        return Ok(FoundationCycleOutcome::CriticCapture(rec));
    }

    let mut batch = PpoBatch::from_rollout(pol, transitions, ppo)?;
    let centering_mean = if spec.center_actor_advantages { Some(batch.center_actor_advantages()?) } else { None };
    let ppo_diag_sha = ppo_diagnostics::write_if_enabled(
        std::env::var_os("ALIFE_PPO_DIAGNOSTICS").as_deref() == Some(std::ffi::OsStr::new("1")),
        output,
        &batch,
        ppo,
        &refs,
        || {
            json!({"source":source,"seed":seed,"value_optimizer_step_before":val_before,"terminal_death_tick":death_tick,
            "bootstrap_decision_tick":refs.get(train_rows).map(|r| r.tick),"bootstrap_value":values.get(train_rows),
            "critic_objective_version":critic_residual::OBJECTIVE_VERSION,"critic_objective":"full_sampled_one_step_bellman_residual",
            "GAE_returns_are_actor_credit_only":true})
        },
    )?;
    t_st.finish();

    let u_st = timing.stage("update");
    let p_st = timing.stage("ppo");
    let u0 = Instant::now();
    let mut update = train_ppo_with_cache(&rctx, &mut tr, &mut val, &batch, ppo, pol, |burn, s, e, _| {
        (speech_targets[burn..e].iter().enumerate().map(|(i, t)| if i < s - burn { None } else { *t }).collect(), None)
    })?;
    let critic_updates =
        update.actor_optimizer_step.checked_sub(actor_before).ok_or("actor optimizer step regressed")?;
    let (res_cp, res_rec) = critic_residual::train(
        tr.session(),
        val.checkpoint(tr.session())?,
        &features,
        batch.transitions(),
        ppo,
        critic_updates,
        pol,
    )?;
    update.value_optimizer_step = res_cp.optimizer_step;
    val = PpoTrainingState::from_checkpoint(res_cp)?;
    let res_bytes = serde_json::to_vec_pretty(&res_rec)?;
    let res_sha = { alife_training::native_receipt::sha256(&res_bytes) };
    st::write(output.join("critic-residual-update.json"), res_bytes)?;
    p_st.finish();
    let acquisition_rehearsal = if spec.rehearsal_epochs != 0 {
        let s = timing.stage("acquisition_rehearsal");
        st::write(output.join("phase.txt"), "acquisition-rehearsal")?;
        let ev = grab_acqs.iter().find(|e| e.row < train_rows && grab_gate.reward(e.row, train_rows) > 0.0);
        let r = crate::foundation_acquisition_rehearsal::rehearse_acquisition(
            &mut tr,
            &mut val,
            spec.rehearsal_epochs,
            ev,
            crate::foundation_acquisition_rehearsal::AcquisitionRehearsalContext {
                directory: &replay_dir,
                references: &refs,
                train_rows,
                source: &source,
                phenotype: &pheno,
                budget,
            },
        )?;
        s.finish();
        Some(r)
    } else {
        None
    };
    let archived_success_replay = if let Some((man, epochs)) = spec.archived_replay {
        let s = timing.stage("archived_success_replay");
        st::write(output.join("phase.txt"), "archived-success-replay")?;
        let r = crate::foundation_archived_success_replay::rehearse_archived_successes(
            &mut tr, &mut val, man, epochs, founder, &pheno, pol,
        )?;
        s.finish();
        Some(r)
    } else {
        None
    };
    let final_actor_step = tr.optimizer_step();
    st::write(output.join("phase.txt"), "update-complete")?;
    let update_secs = u0.elapsed().as_secs_f64();
    u_st.finish();

    let e_st = timing.stage("export_write_redecode");
    let trained = tr.export_candidate(TrainingStageManifest::new(
        1,
        1,
        u16::try_from(pol.checked_add(1).ok_or("stage overflow")?)?,
    ))?;
    st::write(output.join("trained.alife-foundation"), trained.encode_canonical()?)?;
    let next_cfg = new_game_cfg(seed, founder, trained.manifest().sensor_profile())?;
    let admitted_asset = read_foundation_asset(&output.join("trained.alife-foundation"))?;
    ensure(admitted_asset.digest() == trained.digest(), "exported asset digest changed on disk")?;
    e_st.finish();

    let n_st = timing.stage("next_cohort_construction_decision");
    let mut next_game = alife_world::create_canonical_new_game_with_n2048_candidate(&next_cfg, &admitted_asset)?;
    ft::ground_foundation_training_world(&mut next_game.world)?;
    next_game.world.set_age_death_disabled_for_new_game(true)?;
    let mut next_rt = GpuLiveBrainRuntime::new_profiled_foundation_training(
        rt.new_staging_like_live()?,
        next_game.world,
        seed,
        BrainScaleTier::Standard2048,
        next_cfg.sensor_profile,
        alife_archive::LineageLibraryConfig::profile_default(output.join("next-lineage")),
        next_cohort_run_id(seed),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
        cycle_sampling_config(seed, pol.wrapping_add(1), spec.sampling_temperature)?,
    )?;
    next_rt.tick()?;
    let next_steps = next_rt.take_foundation_training_steps();
    let next_captured = next_steps.len() == 1;
    ensure(next_captured, "trained asset next cohort did not produce a decision")?;
    n_st.finish();

    let rb_st = timing.stage("trainer_rebind");
    let res_asset = spec.retain_resident.then(|| admitted_asset.clone());
    tr.rebind_for_next_cohort(next_steps[0].before.phenotype.as_ref().clone(), admitted_asset)?;
    rb_st.finish();
    if !spec.retain_resident {
        let s = timing.stage("final_actor_capture_write");
        st::write(output.join("actor-checkpoint.json"), serde_json::to_vec(&tr.checkpoint()?)?)?;
        s.finish();
        let s = timing.stage("final_value_capture_write");
        st::write(output.join("value-checkpoint.json"), serde_json::to_vec(&val.checkpoint(tr.session())?)?)?;
        s.finish();
    }
    st::write(output.join("phase.txt"), "next-cohort-admitted")?;
    let receipt = FoundationCycleReceipt {
        critic_objective_version: critic_residual::OBJECTIVE_VERSION,
        critic_residual_update_sha256: Some(res_sha),
        biological_objective_version: BIOLOGICAL_OBJECTIVE_VERSION,
        objective_state_reset,
        objective_transition_from,
        sampling_temperature: spec.sampling_temperature,
        actor_advantage_centering_mean: centering_mean,
        acquisition_rehearsal,
        archived_success_replay,
        seed,
        founder_seed_base: founder,
        policy_version: pol,
        training_ticks: train_rows,
        requested_training_ticks: ticks,
        terminal_death_tick: death_tick,
        delayed_food_gate_passed: gate_passed,
        world_ticks_elapsed: world_ticks,
        causal_collection: Some(causal_collection),
        consumed_events: food.consumed,
        blocked_actions: blocked_n,
        collision_actions: coll_n,
        avoid_actions: avoid_n,
        rest_recovery_actions: rest_n,
        food_available_world_tick: delay,
        lesson,
        food_need_initialization: scenario.as_ref().and_then(|s| s.food_need_initialization.clone()),
        food_relocation,
        feeding_food,
        first_consumed_world_tick: first_cons_tick,
        food_available_elapsed_seconds: avail_secs,
        first_consumed_elapsed_seconds: first_cons_secs,
        initial_energy: init_e,
        minimum_energy: min_e,
        final_energy: final_e,
        sleep_gap_reward_total: gap_total,
        semantic_prior: rt.semantic_prior_metrics().cloned(),
        speech_target_rows: speech_targets[..train_rows].iter().flatten().count(),
        teacher_cue_frames: cue_frames,
        teacher_cue_tokens: scenario.as_ref().map_or_else(Vec::new, |s| s.teacher_cue_tokens.clone()),
        held_food_setup: scenario.as_ref().and_then(|s| s.held_food_setup.clone()),
        reachable_food_setup: scenario.as_ref().and_then(|s| s.reachable_food_setup.clone()),
        grab_food_setup: grab_setup.cloned(),
        grab_food_acquisitions: grab_acqs,
        trained_grab_food_acquisitions: trained_grabs,
        prepared_grab_food_opportunities: usize::from(grab_setup.is_some()),
        grab_food_curriculum_version: grab_setup.map(|_| crate::foundation_grab_food::GRAB_FOOD_CURRICULUM_VERSION),
        curriculum_reward_rows: curr_rows,
        curriculum_reward_total: curr_total,
        held_food_consumption_events: held_rows.len(),
        trained_held_food_consumption_events: trained_held_ev,
        prepared_held_food_opportunities: usize::from(scenario.as_ref().is_some_and(|s| s.held_food_setup.is_some())),
        prepared_reachable_food_opportunities: usize::from(
            scenario.as_ref().is_some_and(|s| s.reachable_food_setup.is_some()),
        ),
        captured_replay_rows: refs.len(),
        trained_replay_rows: train_rows,
        bootstrap_replay_rows: boot_rows,
        actor_optimizer_updates: final_actor_step
            .checked_sub(actor_before)
            .ok_or("cycle actor optimizer step regressed")?,
        value_optimizer_updates: update
            .value_optimizer_step
            .checked_sub(val_before)
            .ok_or("cycle value optimizer step regressed")?,
        collection_seconds: coll_secs,
        update_seconds: update_secs,
        old_asset_digest: digest(&asset),
        new_asset_digest: digest(&trained),
        actor_optimizer_step: final_actor_step,
        value_optimizer_step: update.value_optimizer_step,
        completed_epochs: update.completed_epochs,
        next_cohort_tick_captured: next_captured,
        next_cohort_optimizer_rebound: true,
        ppo_rollout_diagnostics_sha256: ppo_diag_sha,
    };
    let r_st = timing.stage("final_receipt_write");
    write_json_pretty(
        output.join(if spec.retain_resident { "provisional-cycle.json" } else { "cycle.json" }),
        &receipt,
    )?;
    r_st.finish();
    if spec.retain_resident {
        Ok(FoundationCycleOutcome::Resident(Box::new(resident::ResidentEpisode {
            learner: resident::ResidentLearner {
                trainer: tr,
                value: val,
                asset: res_asset.ok_or("resident asset missing")?,
                next_policy: pol.checked_add(1).ok_or("policy overflow")?,
                founder_seed_base: founder,
            },
            receipt,
        })))
    } else {
        Ok(FoundationCycleOutcome::Trained(Box::new(receipt)))
    }
}

#[cfg(test)]
mod founder_refresh_tests {
    use super::*;

    #[test]
    fn motion_rejects_legacy_weight_transfer_in_both_directions() {
        let seed = 77_777;
        let legacy = SensorProfile::GroundedTerrainVisionV1;
        let motion = SensorProfile::GroundedTerrainMotionV3;
        for (from, to) in [(legacy, motion), (motion, legacy)] {
            let source = crate::initial_n2048_care_asset_for_profile(seed, from).unwrap();
            let (genome, development) = founder_genome_and_dev(seed, seed, from, &source).unwrap();
            assert!(rebind_to_profile(&genome, &development, to, &source).is_err());
            assert!(
                PhenotypeCompiler::compile_from_foundation_asset(&genome, &n2048(), &development, to, &source).is_err()
            );
            if from == motion {
                let archived =
                    PhenotypeCompiler::compile_from_foundation_asset(&genome, &n2048(), &development, from, &source)
                        .unwrap();
                let (original, _) =
                    PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, source).unwrap();
                assert_eq!(archived.phenotype_hash(), original.phenotype_hash());
                assert_eq!(archived.compiler_inputs_digest(), original.compiler_inputs_digest());
            }
        }
    }

    fn sealed_source() -> (std::path::PathBuf, FoundationAdaptationReceipt, FoundationWeightAsset) {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/terrain-care-n2048-v2");
        (
            d.clone(),
            read_json(&d.join("adaptation.json")).unwrap(),
            read_foundation_asset(&d.join("trained.alife-foundation")).unwrap(),
        )
    }

    fn cycle_handoff(
    ) -> (FoundationCycleReceipt, FoundationWeightAsset, FoundationTrainerCheckpoint, PpoValueHeadCheckpoint) {
        let (dir, sr, src) = sealed_source();
        let (asset, ad, _) = prepare_terrain_founder_refresh(&dir, &sr, &src).unwrap();
        let (g, d) = founder_genome_and_dev(
            ad.founder_seed_base,
            ad.founder_seed_base,
            asset.manifest().sensor_profile(),
            &asset,
        )
        .unwrap();
        let (ph, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, d, asset.clone()).unwrap();
        let receipt = serde_json::from_value(json!({"biological_objective_version":BIOLOGICAL_OBJECTIVE_VERSION,"seed":17,
            "founder_seed_base":ad.founder_seed_base,"policy_version":4,"training_ticks":32,"collection_seconds":1.0,"update_seconds":1.0,
            "old_asset_digest":digest(&asset),"new_asset_digest":digest(&asset),"actor_optimizer_step":7,"value_optimizer_step":5,
            "completed_epochs":1,"next_cohort_tick_captured":true,"next_cohort_optimizer_rebound":true})).unwrap();
        let mask = StageTrainableMask::recurrent_only(&ph).unwrap();
        let ages: Vec<_> = (0..asset.weights().len()).map(|i| if mask.is_trainable(i) { 7 } else { 0 }).collect();
        let actor = FoundationTrainerCheckpoint {
            schema_version: 2,
            phenotype_hash: ph.phenotype_hash(),
            source_foundation_digest: asset.digest(),
            optimizer_step: 7,
            config: AdamWConfig::default(),
            stage_mask: mask,
            weights: asset.weights().to_vec(),
            first_moment: ages.iter().map(|a| if *a > 0 { 0.1 } else { 0.0 }).collect(),
            second_moment: ages.iter().map(|a| if *a > 0 { 0.01 } else { 0.0 }).collect(),
            update_ages: ages,
        };
        let w = ph.neuron_count() as usize + 1;
        let value = PpoValueHeadCheckpoint {
            feature_count: ph.neuron_count(),
            optimizer_step: 5,
            last_updated_policy_version: Some(4),
            parameters: [vec![0.2; w], vec![0.1; w], vec![0.01; w]].concat(),
        };
        (receipt, asset, actor, value)
    }

    #[test]
    fn cycle_handoff_preserves_valid_learned_optimizer_state() {
        let (r, a, actor, val) = cycle_handoff();
        let (oa, ov) = (actor.clone(), val.clone());
        let actor = serde_json::from_slice(&serde_json::to_vec(&actor).unwrap()).unwrap();
        let val = serde_json::from_slice(&serde_json::to_vec(&val).unwrap()).unwrap();
        validate_cycle_optimizer_handoff(&r, &a, &actor, &val).unwrap();
        assert_eq!(actor, oa);
        assert_eq!(val, ov);
        PpoTrainingState::from_checkpoint(ov).unwrap();
    }

    #[test]
    fn terrain_continuation_preserves_full_heads_and_rejects_tampering() {
        for residual in [false, true] {
            let (mut r, terrain, mut actor, val) = cycle_handoff();
            let rb = b"{\"optimizer_updates\":2}";
            if residual {
                r.critic_residual_update_sha256 = Some(alife_training::native_receipt::sha256(rb));
            }
            let (g, d) =
                founder_genome_and_dev(r.seed, r.founder_seed_base, terrain.manifest().sensor_profile(), &terrain)
                    .unwrap();
            let (src, old) = rebind_to_profile(&g, &d, SensorProfile::GroundedObjectSlotsV1, &terrain).unwrap();
            (actor.phenotype_hash, actor.source_foundation_digest, r.new_asset_digest) =
                (old.phenotype_hash(), src.digest(), digest(&src));
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let root = std::env::temp_dir().join(format!("alife-terrain-continuation-{}-{nonce}", std::process::id()));
            let (orig, out) = (root.join("original"), root.join("continued"));
            std::fs::create_dir_all(&orig).unwrap();
            let mut files = vec![
                ("cycle.json", serde_json::to_vec(&r).unwrap()),
                ("trained.alife-foundation", src.encode_canonical().unwrap()),
                ("actor-checkpoint.json", serde_json::to_vec(&actor).unwrap()),
                ("value-checkpoint.json", serde_json::to_vec(&val).unwrap()),
            ];
            if residual {
                files.push((crate::foundation_critic_correction::RESIDUAL_UPDATE, rb.to_vec()));
            }
            for (n, b) in &files {
                st::write(orig.join(n), b).unwrap();
            }
            let conv = continue_foundation_to_terrain(&orig, &out, None).unwrap();
            assert!(!conv.optimizer_reset && !conv.value_state_reset);
            let mut rest = load_cycle_continuation(&out, None).unwrap();
            (rest.actor.phenotype_hash, rest.actor.source_foundation_digest) =
                (actor.phenotype_hash, actor.source_foundation_digest);
            assert_eq!((rest.actor, rest.value), (actor, val));
            let side = out.join(crate::foundation_critic_correction::RESIDUAL_UPDATE);
            if residual {
                assert_eq!(std::fs::read(&side).unwrap(), rb);
                st::remove_file(&side).unwrap();
                assert!(load_cycle_continuation(&out, None).is_err());
                st::write(&side, b"tampered terrain evidence").unwrap();
                assert!(load_cycle_continuation(&out, None).is_err());
                st::write(&side, rb).unwrap();
                assert!(load_cycle_continuation(&out, None).is_ok());
            } else {
                assert!(!side.exists());
            }
            for n in ["cycle.json", "value-checkpoint.json"] {
                assert_eq!(std::fs::read(out.join(n)).unwrap(), std::fs::read(orig.join(n)).unwrap());
            }
            let mut bad: FoundationTrainerCheckpoint = read_json(&out.join("actor-checkpoint.json")).unwrap();
            bad.first_moment[0] += 0.125;
            st::write(out.join("actor-checkpoint.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(load_cycle_continuation(&out, None).is_err());
            for (n, b) in &files {
                assert_eq!(std::fs::read(orig.join(n)).unwrap(), *b);
            }
            st::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn cycle_handoff_rejects_optimizer_age_changes_with_identical_actor_weights() {
        let (r, a, actor, val) = cycle_handoff();
        for s in [0, 6, 8, u32::MAX] {
            let mut x = actor.clone();
            x.optimizer_step = s;
            assert!(validate_cycle_optimizer_handoff(&r, &a, &x, &val).is_err());
        }
        for s in [0, 4, 6] {
            let mut x = val.clone();
            x.optimizer_step = s;
            assert!(validate_cycle_optimizer_handoff(&r, &a, &actor, &x).is_err());
        }
    }

    #[test]
    fn n2048_terrain_founder_refresh_preserves_weights_and_strict_resume() {
        let (dir, r, src) = sealed_source();
        let orig = std::fs::read(dir.join("trained.alife-foundation")).unwrap();
        let (rev, ad, rf) = prepare_terrain_founder_refresh(&dir, &r, &src).unwrap();
        assert_eq!(src.encode_canonical().unwrap(), orig);
        assert_eq!(std::fs::read(dir.join("trained.alife-foundation")).unwrap(), orig);
        assert_eq!(
            (&rf.source_asset_digest, &rf.target_asset_digest),
            (&r.adapted_asset_digest, &ad.adapted_asset_digest)
        );
        assert_ne!(rf.source_asset_digest, rf.target_asset_digest);
        assert_ne!(rf.source_decoder_digest, rf.target_decoder_digest);
        assert_eq!((rf.preserved_neuron_count, rf.preserved_weight_count), (2_048, 32_768));
        assert!(
            !rf.optimizer_reset
                && !rf.value_state_reset
                && !rf.promoted
                && rf.source_weight_only
                && rf.source_optimizer_reset
                && rf.metadata_rebuilt
        );
        assert_eq!(
            (rf.schema_version, rf.source_compiler_inputs_digest, rf.source_policy_version, rf.target_policy_version),
            (2, None, 530, 531)
        );
        assert_eq!(rf.preserved_address_map_digest, Some(src.manifest().address_map_digest()));
        let (sm, rm) = (src.manifest(), rev.manifest());
        assert_eq!(
            (sm.layout_digest(), sm.route_abi_digest(), sm.plasticity_abi_digest(), sm.address_map_digest()),
            (rm.layout_digest(), rm.route_abi_digest(), rm.plasticity_abi_digest(), rm.address_map_digest())
        );
        assert!(weights_equal(src.weights(), rev.weights()));
        assert_eq!(FoundationWeightAsset::decode_canonical(&rev.encode_canonical().unwrap()).unwrap(), rev);
        assert!(prepare_terrain_founder_refresh(&dir, &ad, &rev).is_err());

        // New Game loads the shipped file. Check it and its receipts against a
        // fresh, strictly admitted revision of the sealed source on every platform.
        let shipped = dir.with_file_name("terrain-care-n2048-v3");
        assert_eq!(std::fs::read(shipped.join("trained.alife-foundation")).unwrap(), rev.encode_canonical().unwrap());
        let receipt: serde_json::Value = read_json(&shipped.join("founder-refresh.json")).unwrap();
        assert_eq!(receipt, serde_json::to_value(rf).unwrap());
        let adaptation: serde_json::Value = read_json(&shipped.join("adaptation.json")).unwrap();
        let mut expected = ad;
        expected.source_directory = "assets/founders/terrain-care-n2048-v2".into();
        assert_eq!(adaptation, serde_json::to_value(expected).unwrap());
    }
}
