//! Opt-in, bounded saved-life observation. No offline optimizer is constructed.
use super::*;
use crate::foundation_training::food_outcome::{ownership, FoodOutcomeObservation};
use crate::gpu_live_runtime::{FoundationTrainingStep, SemanticPriorMetrics};
use crate::{FoundationFoodOutcome, GpuCheckpointAssetStore};
use alife_core::{BiochemistryState, MeasuredPhysiologyTransition, OrganismId, UtteranceSourceKind, Validate};
use alife_training::{
    CheckpointSeedsV1, CurrentTrainingCheckpointV1, FoundationContinuationKindV1, SameIndividualProgressV1,
    MAX_CURRENT_CHECKPOINT_BYTES,
};
use alife_world::{HeadlessWorld, WorldObjectKind, WORLD_TICKS_PER_SECOND};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_TRACE_BYTES: usize = 16 * 1024 * 1024;

macro_rules! check {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err($m.into());
        }
    };
}

fn merge(dst: &mut Value, src: Value) {
    if let (Some(d), Value::Object(s)) = (dst.as_object_mut(), src) {
        d.extend(s);
    }
}
fn now() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn is_alive(w: &HeadlessWorld, id: OrganismId) -> bool {
    w.organism_registry().get(id).is_some_and(|r| r.lifecycle().is_alive())
}
type Pose = Option<(alife_core::Vec3f, f32)>;
fn pose(w: &HeadlessWorld, id: OrganismId) -> Pose {
    w.organism_registry().get(id).and_then(|r| w.entity(r.world_entity_id())).map(|o| (o.position, o.body_yaw))
}
fn write_new_storage(path: &Path, bytes: &[u8]) -> Result<()> {
    let file = fs::OpenOptions::new().create_new(true).write(true).open(path)?;
    let sync = file.try_clone()?;
    let mut w = alife_storage::writer(path, file)?;
    w.write_all(bytes)?;
    w.flush()?;
    sync.sync_all()?;
    Ok(())
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedLifeRetentionRequest {
    pub schema: u16,
    /// Assessment identity only; never changes the saved sampling seed or stream.
    pub evaluation_nonce: u64,
    /// Explicit public near-food task setup, identical to the retained PPO placement-only mode.
    #[serde(default, skip_serializing_if = "retention_false")]
    pub cue_free_food_placement: bool,
    #[serde(default)]
    pub direct_weights: Option<DirectWeightEditRequest>,
    #[serde(default)]
    pub navigation_task: Option<RetainedNavigationTaskSpec>,
    pub max_decisions: usize,
    pub max_world_ticks: u64,
    pub deadline_unix_seconds: u64,
    /// Persistence-only finalization, at most120 seconds beyond collection. No extra biological steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalization_deadline_unix_seconds: Option<u64>,
    pub max_output_bytes: u64,
}
fn retention_false(v: &bool) -> bool {
    !*v
}
impl SavedLifeRetentionRequest {
    pub fn validate(&self, now: u64) -> Result<()> {
        if let Some(task) = self.navigation_task {
            task.validate()?;
        }
        check!(self.navigation_task.is_none() || self.max_decisions > 0, "navigation task requires biological steps");
        let ok = self.schema == 2
            && self.evaluation_nonce != 0
            && !(self.cue_free_food_placement && (self.max_decisions == 0 || self.navigation_task.is_some()))
            && ((self.max_decisions == 0 && self.max_world_ticks == 0)
                || ((1..=256).contains(&self.max_decisions) && (1..=8192).contains(&self.max_world_ticks)))
            && !self
                .finalization_deadline_unix_seconds
                .is_some_and(|d| d < self.deadline_unix_seconds || d > self.deadline_unix_seconds.saturating_add(120))
            && self.deadline_unix_seconds > now
            && self.deadline_unix_seconds <= now.saturating_add(600)
            && (64 * 1024 * 1024..=8 * 1024 * 1024 * 1024).contains(&self.max_output_bytes);
        check!(ok, "invalid saved-life retention bounds");
        Ok(())
    }
}

#[derive(Debug, Default, serde::Serialize)]
struct TeacherCues {
    object_ids: Vec<u64>,
    passive_teacher_object_ids: Vec<u64>,
    utterances: usize,
}
impl TeacherCues {
    fn observe(w: &HeadlessWorld) -> Self {
        let objs = w.object_snapshots();
        Self {
            object_ids: objs.iter().filter(|o| o.teacher_channel.is_some()).map(|o| o.id.raw()).collect(),
            passive_teacher_object_ids: objs
                .iter()
                .filter(|o| o.teacher_channel.is_none() && o.label == "nursery-teacher")
                .map(|o| o.id.raw())
                .collect(),
            utterances: w.audible_utterances().iter().filter(|u| u.source_kind == UtteranceSourceKind::Teacher).count(),
        }
    }
    fn clear(&self) -> bool {
        self.object_ids.is_empty() && self.utterances == 0
    }
}

fn prior_off(m: Option<&SemanticPriorMetrics>) -> bool {
    m.is_none_or(|m| {
        m.backend == "off" && m.requests == 0 && m.delivered_frames == 0 && m.decision_frames_with_prior == 0
    })
}
fn prior_matches(rt: &GpuLiveBrainRuntime, prior_backend: Option<&str>) -> bool {
    let m = rt.semantic_prior_metrics();
    match prior_backend {
        Some("recorded") => {
            m.is_some_and(|m| m.backend == "recorded" && m.recorded_bank_digest.is_some() && m.requests == 0)
        }
        Some(b) => m.is_some_and(|m| m.backend == b),
        None => prior_off(m),
    }
}
fn physiology(t: &MeasuredPhysiologyTransition) -> Value {
    let st = |s: &BiochemistryState| {
        json!({"tick":s.tick.raw(),"energy":s.body.energy,"health":s.body.health,
            "injury":s.body.injury,"hunger":s.homeostasis.drives.hunger,
            "pain":s.homeostasis.drives.pain,"sleeping":s.body.sleeping})
    };
    json!({"authority":"sealed measured_physiology","before":st(&t.before),"after":st(&t.after),
        "energy_delta":t.energy_delta,"pain_delta":t.pain_delta,"homeostatic_delta":t.homeostatic_delta})
}

fn observation_seeds(base: &CurrentTrainingCheckpointV1, nonce: u64) -> Result<CheckpointSeedsV1> {
    base.require_training_session_nonce(nonce)?;
    if base.same_individual.as_ref().is_some_and(|tag| {
        tag.progress.session_nonce == nonce
            && base.seeds.contains(nonce)
            && !base.seeds.pending_range.is_some_and(|[a, b]| a <= nonce && nonce <= b)
    }) {
        return Ok(base.seeds.clone());
    }
    check!(
        nonce != base.seed && !base.seeds.contains(nonce),
        "retention assessment nonce must be fresh and distinct from the world seed"
    );
    let mut seeds = base.seeds.clone();
    let pending = seeds.pending_range.take();
    seeds.reserve(nonce, nonce)?;
    seeds.consume(nonce)?;
    seeds.pending_range = pending;
    seeds.validate()?;
    Ok(seeds)
}

struct EndpointSpec<'a> {
    baseline: &'a CurrentTrainingCheckpointV1,
    baseline_bytes: &'a [u8],
    life: &'a Path,
    save_path: &'a Path,
    assets: &'a Path,
    output: &'a Path,
    organism: OrganismId,
    start_tick: u64,
    nonce: u64,
    temperature: f32,
    request_sha256: &'a str,
    finalization_deadline: u64,
}

fn preserve_endpoint(rt: &mut GpuLiveBrainRuntime, s: &EndpointSpec<'_>, seeds: CheckpointSeedsV1) -> Result<Value> {
    let final_tick = rt.world().tick();
    rt.quiesce_live_foundation_checkpoint(s.finalization_deadline)?;
    check!(rt.world().tick() == final_tick, "persistence-only finalization advanced the world");
    let exact = rt.capture_portable_checkpoint()?;
    let published = GpuDurableSaveManifest::publish_snapshot(s.save_path, s.assets, &exact)?;
    check!(published.save == exact, "retention final save publication changed state");
    rt.rebind_durable_checkpoint_boundary(s.save_path, s.assets, &exact)?;
    let mut handoff = s.baseline.handoff.clone();
    handoff.continuation = FoundationContinuationKindV1::SameIndividual;
    let mut ckpt = seal_same_individual_training_checkpoint(
        s.baseline,
        s.baseline_bytes,
        handoff,
        s.life,
        SameIndividualProgressV1 {
            session_nonce: s.nonce,
            organism_id: s.organism.raw(),
            session_start_world_tick: s.start_tick,
            world_tick: rt.world().tick().raw(),
            trained_rows: 0,
            completed_updates: 0,
            sampling_temperature: s.temperature,
        },
        seeds,
    )?;
    check!(
        ckpt.handoff.actor == s.baseline.handoff.actor && ckpt.handoff.value == s.baseline.handoff.value,
        "retention final endpoint changed frozen actor/value Adam"
    );
    let alive = is_alive(rt.world(), s.organism);
    if !alive {
        ckpt = ckpt.with_terminal_disposition(
            &digest(s.baseline_bytes),
            s.request_sha256,
            s.nonce,
            json!({"kind":"continuous-terminal-v1","terminal":true,"session_nonce":s.nonce,
                "source_world_seed":rt.world().seed(),"organism_id":s.organism.raw(),
                "world_tick":rt.world().tick().raw(),"terminal_death_tick":null,
                "observation_scope":"frozen-head-retention"}),
        )?;
    }
    let zero_step = if rt.world().tick().raw() == s.start_tick {
        let b = s.baseline.life.as_ref().ok_or("retention baseline life missing")?;
        let a = ckpt.life.as_ref().ok_or("retention endpoint life missing")?;
        Some(json!({
            "world_json_byteequal":b.world_json == a.world_json,
            "sleep_journal_byteequal":b.sleep_journal_json == a.sleep_journal_json,
            "private_asset_closure_byteequal":b.assets_base64 == a.assets_base64,
            "saved_sampling_equal":s.baseline.saved_training_sampling()? == ckpt.saved_training_sampling()?,
            "scope":"Any false field requires explicit compatibility review before biological evaluation"
        }))
    } else {
        None
    };
    let bytes = ckpt.encode()?;
    let path = s.output.join("final.alife-checkpoint");
    write_new_storage(&path, &bytes)?;
    check!(read_current_training_checkpoint(&path)? == ckpt, "retention final Current readback differs");
    Ok(json!({
        "path":"final.alife-checkpoint","sha256":digest(&bytes),"world_tick":rt.world().tick().raw(),
        "same_individual":true,"actor_value_Adam_unchanged":true,"offline_trained_rows":0,"offline_updates":0,
        "private_world_memory_neural_and_sampling_preserved":true,"living_continuation":alive,
        "persistence_only_checkpoint_quiesced":true,"finalization_deadline_unix_seconds":s.finalization_deadline,
        "source_current_sha256":digest(s.baseline_bytes),"zero_step_equality":zero_step
    }))
}

fn zero_step_preservation_valid(ep: &Value) -> bool {
    let Some(eq) = ep.get("zero_step_equality").filter(|v| !v.is_null()) else {
        return true;
    };
    ["world_json_byteequal", "sleep_journal_byteequal", "private_asset_closure_byteequal", "saved_sampling_equal"]
        .iter()
        .all(|f| eq.get(*f).and_then(Value::as_bool) == Some(true))
}

fn build_full_row(
    rows: usize,
    id: OrganismId,
    ticks: (alife_core::Tick, alife_core::Tick),
    poses: (Pose, Pose),
    step: &FoundationTrainingStep,
    measured: &MeasuredPhysiologyTransition,
    food: (Vec<Value>, Vec<Value>, Vec<u64>, bool),
) -> Result<Value> {
    let (before_tick, after_tick) = ticks;
    let (before_pose, after_pose) = poses;
    let (events, food_ownership, carried_after, heard) = food;
    let snap = &step.after_inference;
    let act = crate::foundation_training::snapshot_activation(snap)?;
    let dec = snap.phenotype.candidate_decoder();
    let m0 = usize::try_from(dec.motor_start()).map_err(|_| "retention motor start conversion overflow")?;
    let m1 = m0.checked_add(usize::from(dec.motor_width())).ok_or("retention motor range overflow")?;
    let m_act = act.get(m0..m1).ok_or("retention motor range outside captured activation bank")?;
    let ch = &step.patch.pre_action().perception().sensory().channels;
    Ok(json!({
        "row":rows,"organism":id.raw(),"decision_tick":before_tick.raw(),"outcome_tick":after_tick.raw(),
        "frame_digest":step.frame.frame_digest(),"selected_action":step.patch.decision().selected_action,
        "selected_bundle":step.patch.selected_bundle(),"physical":step.patch.outcome().physical,
        "joint_physical":step.patch.outcome().joint,"physiology":physiology(measured),
        "food_events":events,"teacher_heard":heard,
        "observer_sealed_sensory":{"schema_version":1,"source":"sealed_patch.pre_action.perception.sensory.channels",
            "visual_affordance":ch.visual_affordance,"smell_chemistry":ch.smell_chemistry},
        "observer_food_ownership":{"schema_version":1,"scope":"food_entities_present_before_tick",
            "decision_tick":before_tick.raw(),"outcome_tick":after_tick.raw(),
            "learner_carried_food_ids_after":carried_after,"entities":food_ownership},
        "on_policy_log_probability":step.behavior.on_policy_log_probability()?,
        "observer_policy_diagnostics":{"schema_version":1,"behavior":&step.behavior,"candidates":step.frame.candidates(),
            "motor_snapshot":{"source":"after_inference_active_activation_bank","motor_start":dec.motor_start(),
                "motor_width":dec.motor_width(),"activations":m_act,"tick":snap.tick,
                "active_activation_side":snap.active_activation_side,
                "logical_dispatch_generation":snap.logical_dispatch_generation,
                "active_weight_generation":snap.active_weight_generation,"active_weight_bank":snap.active_weight_bank}},
        "cognitive_work":step.patch.cognitive_work(),"full_outcome":step.patch.outcome(),
        "observer_pose_before":before_pose,"observer_pose_after":after_pose,
        "observer_diagnostics_not_biologically_charged":true
    }))
}

/// Restore the exact admitted living individual and its saved sampling stream.
pub fn evaluate_saved_life_retention(
    source: &Path,
    output: &Path,
    request: SavedLifeRetentionRequest,
) -> Result<Value> {
    evaluate_with_observer(source, output, request, None)
}

pub(crate) trait StageObserver {
    #[cfg(feature = "hot-weight-workbench")]
    fn controlled_gpu_time_ns(&self) -> Option<u64> {
        None
    }
    fn semantic_prior_backend(&self) -> Option<&'static str>;
    fn real_time_cadence(&self) -> bool;
    fn observe_recall_sources(&self) -> bool;
    fn sleep_structural_edits_enabled(&self) -> bool;
    fn sleep_reserve_recruitment(&self) -> bool;
    fn candidate_forecasts_enabled(&self) -> bool;
    fn candidate_lookahead_enabled(&self) -> bool;
    fn open(&mut self, world: &mut HeadlessWorld, actor: OrganismId) -> Result<Value>;
    fn before(&mut self, world: &mut HeadlessWorld) -> Result<()>;
    fn after(&mut self, runtime: &GpuLiveBrainRuntime, step: Option<&FoundationTrainingStep>) -> Result<()>;
    fn finish(&mut self) -> Result<Value>;
}

pub(crate) fn evaluate_with_observer(
    source: &Path,
    output: &Path,
    request: SavedLifeRetentionRequest,
    observer: Option<&mut dyn StageObserver>,
) -> Result<Value> {
    evaluate_with_observer_and_backend(source, output, request, observer, None)
}

pub(crate) fn evaluate_with_observer_and_backend(
    source: &Path,
    output: &Path,
    request: SavedLifeRetentionRequest,
    mut observer: Option<&mut dyn StageObserver>,
    precreated_backend: Option<GpuClosedLoopBackend>,
) -> Result<Value> {
    request.validate(now()?)?;
    let prior_backend = observer.as_deref().and_then(StageObserver::semantic_prior_backend);
    let real_time = observer.as_deref().is_some_and(StageObserver::real_time_cadence);
    let tick_dur = Duration::from_secs(1) / WORLD_TICKS_PER_SECOND;
    let env_backend = std::env::var("ALIFE_SLM_PRIOR_BACKEND").ok();
    let disabled = std::env::var("ALIFE_SLM_PRIOR").ok().as_deref() == Some("off");
    if let Some(b) = prior_backend {
        if disabled || env_backend.as_deref() != Some(b) {
            return Err(format!("semantic probe requires ALIFE_SLM_PRIOR_BACKEND={b}").into());
        }
    } else {
        check!(
            disabled && env_backend.as_deref() == Some("off"),
            "saved-life retention requires ALIFE_SLM_PRIOR=off and ALIFE_SLM_PRIOR_BACKEND=off"
        );
    }
    let output = resolve_current_training_destination(source, output)?;
    let source = source.canonicalize()?;
    let meta = fs::metadata(&source)?;
    check!(
        meta.is_file() && meta.len() <= MAX_CURRENT_CHECKPOINT_BYTES,
        "saved-life retention requires a bounded Current file"
    );
    let original = fs::read(&source)?;
    let source_sha = digest(&original);
    fs::create_dir(&output)?;
    let budget = alife_storage::OutputBudget::register(&output, request.max_output_bytes)?;
    let headroom = budget.reserve(
        (original.len() as u64)
            .checked_mul(2)
            .and_then(|n| n.checked_add(1024 * 1024))
            .ok_or("retention endpoint size overflow")?,
    )?;
    let _validation = current::validation_scope(&output)?;
    alife_storage::write(output.join("request.json"), serde_json::to_vec_pretty(&request)?)?;
    let mut baseline = read_current_training_checkpoint(&source)?;
    let mut baseline_bytes = original.clone();
    baseline.require_living_continuation()?;
    let mut actor_sha = digest(&serde_json::to_vec(&baseline.handoff.actor)?);
    let value_sha = digest(&serde_json::to_vec(&baseline.handoff.value)?);
    let life = output.join("life");
    materialize_current_training_life(&baseline, &life)?;
    let (save_path, assets) = (life.join("world.json"), life.join("world-assets"));
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &assets)?;
    let world = loaded.save.restore_headless_world()?;
    let id = {
        let res: Vec<_> = world.organism_registry().iter().collect();
        check!(
            res.len() == 1 && res[0].lifecycle().is_alive(),
            "retention requires exactly one living saved individual"
        );
        res[0].organism_id()
    };
    let source_tick = world.tick().raw();
    check!(world.seed() == baseline.seed, "retention source world seed mismatch");
    let cues = TeacherCues::observe(&world);
    let mut receipt = json!({
        "schema":2,"kind":"saved-life-retention-v2","request":request,"source":source,
        "source_sha256":source_sha,"source_world_tick":source_tick,"organism_id":id.raw(),
        "policy_version":baseline.handoff.policy_version,"actor_sha256":actor_sha,"value_sha256":value_sha,
        "actor_optimizer_step":baseline.handoff.actor.optimizer_step,
        "value_optimizer_step":baseline.handoff.value.optimizer_step,
        "offline_actor_updates":0,"offline_value_updates":0,"offline_optimizer_constructed":false,
        "ordinary_private_learning_active":true,"prior_enabled":false,"new_teacher_cues_emitted_by_evaluator":0,
        "teacher_emission_scope":"No emitter is constructed; current-world channels, utterances and actual hearing are audited independently",
        "existing_teacher_cues":cues,"qualified":false,"future_teacher_emitter_constructed":false
    });
    if !cues.clear() {
        merge(
            &mut receipt,
            json!({"status":"rejected_existing_teacher_cues_before_gpu",
            "neural_execution":false,"source_unchanged":fs::read(&source)? == original}),
        );
        drop(headroom);
        alife_storage::write(output.join("retention.json"), serde_json::to_vec_pretty(&receipt)?)?;
        return Ok(receipt);
    }
    let endpoint_seeds = observation_seeds(&baseline, request.evaluation_nonce)?;
    let temperature =
        baseline.saved_training_sampling()?.ok_or("retention source lacks exact saved sampling")?.temperature;
    check!(now()? < request.deadline_unix_seconds, "retention deadline before GPU restore");
    let world_seed = world.seed();
    let store = GpuCheckpointAssetStore::new(&assets)?;
    let ckpts: Vec<_> = loaded.save.creatures.iter().filter_map(|c| c.gpu_brain.clone()).collect();
    let backend = match precreated_backend {
        Some(b) => b,
        None => GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?,
    };
    receipt["hardware"] = serde_json::to_value(backend.hardware_receipt())?;
    let restore = if prior_backend.is_some() {
        GpuLiveBrainRuntime::restore_foundation_rehearsal
    } else {
        GpuLiveBrainRuntime::restore_foundation_observation
    };
    let mut rt = restore(
        backend,
        world,
        world_seed,
        BrainScaleTier::Standard2048,
        &store,
        &loaded.save.assets,
        &ckpts,
        cycle_sampling_config(world_seed, baseline.handoff.policy_version, 1.0)?,
    )?;
    rt.rebind_durable_checkpoint_boundary(&save_path, &assets, &loaded.save)?;
    if request.cue_free_food_placement {
        receipt["public_task_setup"] =
            super::continuous_world::prepare_cue_free_food_placement_with_receipt(rt.world_mut(), id)?.1;
    }
    check!(
        rt.foundation_training_sampling_was_restored(id),
        "retention refuses an invented replacement sampling stream"
    );
    check!(
        rt.live_foundation_compiler_inputs(id)? == &baseline.handoff.compiler_inputs,
        "saved private policy differs from Current; retention will not adopt or replace it"
    );
    if !prior_matches(&rt, prior_backend) {
        let e = rt
            .semantic_prior_metrics()
            .and_then(|m| m.last_error.as_deref())
            .unwrap_or("retention prior differs from the declared stage mode");
        return Err(e.to_owned().into());
    }
    if let Some(edit) = &request.direct_weights {
        let (next, bytes, cal) = retained_direct_weights::install_and_seal_direct_weights(
            &mut rt,
            &baseline,
            &baseline_bytes,
            &life,
            &save_path,
            &assets,
            &output,
            id,
            edit,
            request.deadline_unix_seconds,
        )?;
        baseline = next;
        baseline_bytes = bytes;
        actor_sha = digest(&serde_json::to_vec(&baseline.handoff.actor)?);
        merge(&mut receipt, json!({"direct_weight_calibration": cal, "calibrated_actor_sha256": actor_sha}));
    }
    let mut task =
        request.navigation_task.map(|s| retained_navigation_tasks::configure(rt.world_mut(), id, s)).transpose()?;
    receipt["navigation_task_setup"] = serde_json::to_value(&task)?;
    receipt["sampling_before"] = serde_json::to_value(rt.foundation_training_sampling_state())?;
    if let Some(stage) = observer.as_deref_mut() {
        rt.capture_foundation_recall_sources(stage.observe_recall_sources());
        rt.set_saved_life_structural_edits(stage.sleep_structural_edits_enabled());
        rt.set_saved_life_reserve_structural_edits(stage.sleep_reserve_recruitment());
        rt.set_saved_life_candidate_forecasts(stage.candidate_forecasts_enabled());
        rt.set_saved_life_candidate_lookahead(stage.candidate_lookahead_enabled());
        receipt["kind"] = json!("qualia-v3-native-stage");
        receipt["stage"] = stage.open(rt.world_mut(), id)?;
    }
    let rows_path = output.join("rows.jsonl");
    let rows_file = fs::OpenOptions::new().create_new(true).write(true).open(&rows_path)?;
    let sync_rows = rows_file.try_clone()?;
    let mut rows_w = alife_storage::writer(&rows_path, rows_file)?;
    let (mut rows_hash, mut rows_bytes, mut rows, mut calls, mut meals) = (Sha256::new(), 0usize, 0usize, 0u64, 0usize);
    let (mut cue_free, mut error) = (true, None);
    let mut outcomes = BTreeMap::<u64, FoundationFoodOutcome>::new();
    let max_calls = request.max_world_ticks.saturating_mul(4096).saturating_add(4096);
    let stop = loop {
        let iter_start = real_time.then(Instant::now);
        if !is_alive(rt.world(), id) {
            break "natural_death";
        }
        if rows == request.max_decisions {
            break if request.max_decisions == 0 { "restore_only" } else { "decision_limit" };
        }
        if now()? >= request.deadline_unix_seconds {
            break "deadline";
        }
        if rt.world().tick().raw().saturating_sub(source_tick) >= request.max_world_ticks {
            break "world_tick_limit";
        }
        if calls >= max_calls {
            break "control_call_limit";
        }
        if !TeacherCues::observe(rt.world()).clear() {
            cue_free = false;
            break "teacher_cue_observed";
        }
        if let Some(stage) = observer.as_deref_mut() {
            stage.before(rt.world_mut())?;
        }
        let t0 = rt.world().tick();
        let p0 = pose(rt.world(), id);
        let foods: BTreeMap<_, _> = rt
            .world()
            .object_snapshots()
            .into_iter()
            .filter(|o| o.kind == WorldObjectKind::Food)
            .map(|o| (o.id.raw(), (o.id, ownership(rt.world(), o.id), o.nutrition, o.hazard_pain)))
            .collect();
        check!(foods.len() <= 1024, "retention food observation bound exceeded");
        calls += 1;
        #[cfg(feature = "hot-weight-workbench")]
        if let Some(ns) = observer.as_deref().and_then(StageObserver::controlled_gpu_time_ns) {
            rt.set_stage_gpu_time(ns);
        }
        let tick_err = rt.tick_outcome().err().map(|e| e.to_string());
        let t1 = rt.world().tick();
        let p1 = pose(rt.world(), id);
        let mut steps = rt.take_foundation_training_steps();
        let canonical = if t1 == t0 {
            steps.is_empty()
        } else {
            steps.len() <= 1 && t1.raw() == t0.raw().checked_add(1).ok_or("retention tick overflow")?
        };
        check!(canonical, "retention observed a non-canonical tick/row boundary");
        if t1 != t0 {
            if let Some(stage) = observer.as_deref_mut() {
                stage.after(&rt, steps.last())?;
            }
            if let Some(st) = &mut task {
                let obs = retained_navigation_tasks::advance_after_actual_tick(
                    rt.world_mut(),
                    id,
                    st,
                    steps.last().map(|s| &s.patch),
                )?;
                receipt["navigation_task_result"] = serde_json::to_value(obs)?;
            }
        }
        if let Some(step) = steps.pop() {
            check!(step.frame.organism_id() == id && step.frame.tick() == t0, "retention row identity mismatch");
            step.patch.validate_contract()?;
            let measured = step.patch.outcome().measured_physiology.ok_or("retention row lacks sealed physiology")?;
            let heard = step
                .frame
                .sensory()
                .language_context
                .heard_tokens
                .iter()
                .flatten()
                .any(|h| h.source_kind == UtteranceSourceKind::Teacher);
            cue_free &= !heard && TeacherCues::observe(rt.world()).clear();
            let (mut events, mut f_own, mut carried) = (Vec::new(), Vec::with_capacity(foods.len()), Vec::new());
            for (raw, (target, before, nut, pain)) in &foods {
                let obs = FoodOutcomeObservation {
                    organism: id,
                    target: *target,
                    decision_tick: t0,
                    outcome_tick: t1,
                    before: *before,
                    after: ownership(rt.world(), *target),
                };
                f_own.push(json!({"target": raw, "before": obs.before, "after": obs.after}));
                if obs.after.is_some_and(|o| o.owner == Some(id) && !o.consumed) {
                    carried.push(*raw);
                }
                check!(obs.matches_step(&step), "retention food/row identity mismatch");
                let out_c = outcomes.entry(*raw).or_insert_with(|| FoundationFoodOutcome::new(id, *target));
                let prev_c = out_c.consumption_events;
                let ev = out_c.observe(obs, &step.patch);
                if ev.acquisition.is_some() || out_c.consumption_events != prev_c {
                    meals += usize::from(ev.nourished);
                    events.push(json!({"target":raw,"before":before,"after":obs.after,"nutrition_before":nut,
                        "hazard_pain_before":pain,"acquired":ev.acquisition.is_some(),
                        "consumed":out_c.consumption_events != prev_c,"nourished":ev.nourished}));
                }
            }
            let row = if observer.is_some() {
                json!({"row":rows,"organism":id.raw(),"decision_tick":t0.raw(),"outcome_tick":t1.raw(),
                    "food_events":events,"teacher_heard":heard})
            } else {
                build_full_row(rows, id, (t0, t1), (p0, p1), &step, &measured, (events, f_own, carried, heard))?
            };
            let mut bytes = serde_json::to_vec(&row)?;
            bytes.push(b'\n');
            rows_bytes = rows_bytes.checked_add(bytes.len()).ok_or("retention trace size overflow")?;
            check!(rows_bytes <= MAX_TRACE_BYTES, "retention trace byte bound exceeded");
            rows_w.write_all(&bytes)?;
            rows_w.flush()?;
            rows_hash.update(&bytes);
            rows += 1;
        }
        if let Some(e) = tick_err {
            error = Some(e);
            break "runtime_error";
        }
        if !rt.last_memory_preparation_errors().is_empty() || !rt.last_post_seal_learning_failures().is_empty() {
            error = Some("ordinary sealed private learning rejected".into());
            break "private_learning_error";
        }
        if !cue_free {
            break "teacher_cue_observed";
        }
        if !prior_matches(&rt, prior_backend) {
            error = Some("prior differs from the declared stage mode".into());
            break "prior_error";
        }
        if t1 == t0 {
            std::thread::sleep(Duration::from_millis(1));
        } else if let Some(s) = iter_start {
            std::thread::sleep(tick_dur.saturating_sub(s.elapsed()));
        }
    };
    if let Some(stage) = observer {
        receipt["interval_evidence"] = stage.finish()?;
    }
    rows_w.flush()?;
    sync_rows.sync_all()?;
    drop(rows_w);
    let alive = is_alive(rt.world(), id);
    let mut base_unchanged = alive && rt.live_foundation_compiler_inputs(id)? == &baseline.handoff.compiler_inputs;
    let prior_valid = prior_matches(&rt, prior_backend);
    let prior_was_off = prior_off(rt.semantic_prior_metrics());
    let prior_metrics = serde_json::to_value(rt.semantic_prior_metrics())?;
    let sampling_after = serde_json::to_value(rt.foundation_training_sampling_state())?;
    let world_ticks = rt.world().tick().raw().saturating_sub(source_tick);
    let unchanged = fs::read(&source)? == original
        && actor_sha == digest(&serde_json::to_vec(&baseline.handoff.actor)?)
        && value_sha == digest(&serde_json::to_vec(&baseline.handoff.value)?);
    drop(headroom);
    let req_digest = if let Some(st) = receipt.get("stage") {
        digest(&serde_json::to_vec(&(&request, &st["recipe"], &receipt["interval_evidence"]))?)
    } else {
        digest(&serde_json::to_vec(&request)?)
    };
    let ep = preserve_endpoint(
        &mut rt,
        &EndpointSpec {
            baseline: &baseline,
            baseline_bytes: &baseline_bytes,
            life: &life,
            save_path: &save_path,
            assets: &assets,
            output: &output,
            organism: id,
            start_tick: source_tick,
            nonce: request.evaluation_nonce,
            temperature,
            request_sha256: &req_digest,
            finalization_deadline: request.finalization_deadline_unix_seconds.unwrap_or(request.deadline_unix_seconds),
        },
        endpoint_seeds,
    );
    let ep_ok = ep.as_ref().is_ok_and(zero_step_preservation_valid);
    if !alive && ep_ok {
        base_unchanged = true;
    }
    let cov = matches!(stop, "decision_limit" | "world_tick_limit" | "natural_death" | "restore_only");
    let valid = error.is_none() && base_unchanged && prior_valid && unchanged && cue_free && ep_ok;
    let qual = cov && valid;
    merge(
        &mut receipt,
        json!({
            "status":"finished","stop_reason":stop,"error":error,"gpu_restored":true,
            "neural_execution":calls > 0,"captured_decisions":rows,"world_ticks":world_ticks,
            "control_calls":calls,"alive":alive,"cue_free":cue_free,"source_unchanged":unchanged,
            "saved_policy_base_unchanged":base_unchanged,"prior_remained_off":prior_was_off,
            "prior_metrics":prior_metrics,"sampling_after":sampling_after,"nourished_meals":meals,
            "food_outcomes":outcomes.values().collect::<Vec<_>>(),"rows_file":"rows.jsonl",
            "rows_sha256":format!("{:x}", rows_hash.finalize()),"coverage_complete":cov,
            "measurement_valid":valid,"qualified":qual,"retention_demonstrated":qual && alive && meals > 0,
            "retention_scope":"Frozen-head native observation after optional direct-weight edit; moving prey is moving-food proxy; single-layout outcomes are not generalization"
        }),
    );
    if let Some(b) = prior_backend {
        receipt["prior_mode"] = json!(b);
    }
    match ep {
        Ok(v) => receipt["final_endpoint"] = v,
        Err(e) => receipt["final_endpoint_error"] = json!(e.to_string()),
    }
    alife_storage::write(output.join("retention.json"), serde_json::to_vec_pretty(&receipt)?)?;
    Ok(receipt)
}
