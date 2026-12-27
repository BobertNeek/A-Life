//! One restored individual/world with bounded frozen-policy PPO windows.
use super::*;
mod food_provenance;
mod runtime_profile;
use crate::foundation_training::{
    food_outcome, prime_foundation_lesson_prior, relocate_unheld_foundation_food as relocate_food, snapshot_activation,
    CohortReplayWriter, FoundationReplayWorker,
};
use alife_core::{N2048LivePolicyTransition, Vec3f, WorldEntityId};
use alife_training::{
    CurrentTrainingCheckpointV1, FoundationTrainingBackendV1, FoundationTrainingHandoffV1, ImitationExample,
    SameIndividualProgressV1,
};
use alife_world::{
    HeadlessActionIds as Act, HeadlessWorld, WorldObject, WorldObjectKind, WORLD_TICKS_PER_SECOND as TPS,
};
use food_provenance::{FoodMealProvenance, MealProvenanceSummary};
pub(super) use runtime_profile::{RuntimeProfile, MAX_PROFILE_BYTES};
use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};

fn now() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}

fn prepare_live_work_directory(work: &Path) -> Result<std::path::PathBuf> {
    let parent = work.parent().ok_or("continuous work lacks an owned parent")?;
    ensure(
        work.file_name() == Some(std::ffi::OsStr::new("live"))
            && parent.file_name() == Some(std::ffi::OsStr::new(".run")),
        "continuous work must be the owned .run/live child",
    )?;
    let meta = std::fs::symlink_metadata(parent)?;
    #[cfg(windows)]
    let alias = {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    };
    #[cfg(not(windows))]
    let alias = meta.file_type().is_symlink();
    ensure(meta.is_dir() && !alias, "continuous work parent must be a real owned directory")?;
    match std::fs::symlink_metadata(work) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
        Ok(_) => return Err("continuous work already exists; preserving it".into()),
    }
    let budget = st::budget_for(parent)?.ok_or("continuous work requires the Native aggregate output budget")?;
    ensure(st::budget_for(work)?.as_ref() == Some(&budget), "continuous work is outside its parent's output budget")?;
    std::fs::create_dir(work)?;
    Ok(work.join("live"))
}

fn continuous_update_version(policy: u64, value_version: Option<u64>) -> Result<u64> {
    ensure(
        value_version == Some(policy),
        &format!("continuous value version mismatch: policy {policy}, value {value_version:?}"),
    )?;
    policy.checked_add(1).ok_or_else(|| "policy version overflow".into())
}

fn care_world_observation(world: &HeadlessWorld, id: OrganismId) -> Value {
    let Some(rec) = world.organism_registry().get(id) else { return json!({"organism_present": false}) };
    let (bio, pos) = (rec.biochemistry(), world.entity(rec.world_entity_id()).map(|e| e.position));
    let food: Vec<_> = world
        .object_snapshots()
        .into_iter()
        .filter(|o| o.kind == WorldObjectKind::Food)
        .map(|o| {
            let d = pos.map(|p| {
                ((p.x - o.position.x).powi(2) + (p.y - o.position.y).powi(2) + (p.z - o.position.z).powi(2)).sqrt()
            });
            json!({"id":o.id.raw(),"consumed":o.consumed,"carried_by":o.carried_by.map(|u| u.raw()),
            "nutrition":o.nutrition,"hazard_pain":o.hazard_pain,"geometric_distance":d})
        })
        .collect();
    json!({"organism_present":true,"world_tick":world.tick().raw(),"energy":bio.body.energy,"health":bio.body.health,
        "injury":bio.body.injury,"sleeping":bio.body.sleeping,"hunger":bio.homeostasis.drives.hunger,
        "fatigue":bio.homeostasis.drives.fatigue,"pain":bio.homeostasis.drives.pain,"food":food})
}

#[derive(Default)]
struct CareRowEvidence {
    food_candidate: bool,
    food_approach: bool,
    food_eat: bool,
    food_grab: bool,
    bundle_missing: bool,
    teacher_food_token_heard: bool,
    score_trace: Option<Value>,
}
struct ContinuousFoodEvidence {
    target: WorldEntityId,
    outcome: crate::FoundationFoodOutcome,
    provenance: FoodMealProvenance,
}

fn care_row_evidence(
    step: &crate::FoundationTrainingStep,
    food: &BTreeMap<u64, ContinuousFoodEvidence>,
    trace: bool,
) -> CareRowEvidence {
    let mut ev = CareRowEvidence {
        food_candidate: step
            .frame
            .candidates()
            .iter()
            .any(|c| c.target.entity.is_some_and(|t| food.contains_key(&t.raw()))),
        bundle_missing: step.patch.selected_bundle().is_none(),
        teacher_food_token_heard: step.frame.sensory().language_context.heard_tokens.iter().flatten().any(|h| {
            h.source_kind == alife_core::UtteranceSourceKind::Teacher
                && h.addressee == Some(step.frame.organism_id())
                && matches!(h.token_id, 1 | 8)
        }),
        ..CareRowEvidence::default()
    };
    if let Some(bundle) = step.patch.selected_bundle() {
        for c in &bundle.channels {
            if c.target.and_then(|t| t.entity).is_some_and(|t| food.contains_key(&t.raw())) {
                ev.food_approach |= c.primitive == Act::APPROACH;
                ev.food_eat |= c.primitive == Act::EAT;
                ev.food_grab |= c.primitive == Act::GRAB;
            }
        }
    }
    if trace && ev.food_candidate {
        let cs: Vec<_> = step.frame.candidates().iter().zip(&step.behavior.logits)
            .map(|(c, l)| json!({"index":c.candidate_index,"action":c.action_id.raw(),"target":c.target.entity.map(|i| i.raw()),"logit":l}))
            .collect();
        ev.score_trace =
            Some(json!({"tick":step.frame.tick().raw(),"representative_index":step.behavior.representative_index,
            "representative_mask":step.behavior.representative_mask,"motor_masks":step.behavior.motor_masks,
            "motor_indices":step.behavior.motor_indices,"candidate_count":step.frame.candidates().len(),
            "logit_count":step.behavior.logits.len(),"candidates":cs}));
    }
    ev
}

fn care_row_summary(rows: &[CareRowEvidence]) -> Value {
    let n = |f: fn(&CareRowEvidence) -> bool| rows.iter().filter(|r| f(r)).count();
    json!({"trained_rows":rows.len(),"food_candidate_rows":n(|r| r.food_candidate),
        "food_approach_command_rows":n(|r| r.food_approach),"food_eat_command_rows":n(|r| r.food_eat),
        "food_grab_command_rows":n(|r| r.food_grab),"missing_bundle_rows":n(|r| r.bundle_missing),
        "teacher_food_token_heard_rows":n(|r| r.teacher_food_token_heard),
        "scope":"candidate presence and selected commands, not visibility, reachability or execution"})
}

fn safe_food_imitation_target(
    frame: &alife_core::PerceptionFrame,
    act: &PpoJointAction,
    avail: &[WorldEntityId],
) -> Result<ImitationTarget> {
    let mask = frame.candidates().iter().enumerate().fold(0u32, |m, (i, c)| {
        let ok = i < 32
            && c.action_id == Act::EAT
            && matches!(c.observation, alife_core::CandidateObservationRef::ObjectSlot(_))
            && c.target.entity.is_some_and(|id| avail.contains(&id))
            && act.representative_mask & (1u32 << i) != 0
            && act.forced_slots.get(i) == Some(&Some(2));
        if ok {
            m | (1u32 << i)
        } else {
            m
        }
    });
    if mask == 0 {
        return Ok(ImitationTarget::unlabeled());
    }
    let mut target = ImitationTarget::unlabeled();
    target.motors[2] = Some(mask);
    ImitationExample {
        candidate_count: act.candidate_count,
        representative_mask: act.representative_mask,
        motor_masks: act.motor_masks,
        forced_slots: act.forced_slots.clone(),
        target: target.clone(),
    }
    .validate()?;
    Ok(target)
}

fn care_food_ready(f: &WorldObject) -> bool {
    f.kind == WorldObjectKind::Food
        && !f.consumed
        && f.carried_by.is_none()
        && f.nutrition > 0.0
        && f.hazard_pain == 0.0
}
fn care_food_is_offered_in_trial(t: &mut HeadlessWorld, id: OrganismId, food: WorldEntityId) -> bool {
    let Some(r) = t.organism_registry().get(id) else { return false };
    let (h, tick) = (r.biochemistry().homeostasis, t.tick());
    // Preserve the existing terrain trial for all earlier founder types.
    let profile = match &r.genome().n2048_foundation_candidate {
        Some(asset) if asset.manifest().sensor_profile().uses_gaze_motion() => SensorProfile::GroundedTerrainMotionV3,
        _ => SensorProfile::GroundedTerrainVisionV1,
    };
    t.perception_frame(id, tick, profile, h)
        .is_ok_and(|f| f.candidates().iter().any(|c| c.action_id == Act::EAT && c.target.entity == Some(food)))
}
fn care_food_is_offered(w: &HeadlessWorld, id: OrganismId, food: WorldEntityId) -> bool {
    care_food_is_offered_in_trial(&mut w.clone(), id, food)
}
fn care_food_position_in_gaze(w: &HeadlessWorld, id: OrganismId) -> Option<Vec3f> {
    let food = w.entity_id("food-01")?;
    let body = w.entity(w.organism_registry().get(id)?.world_entity_id())?;
    if !w.entity(food).is_some_and(care_food_ready) {
        return None;
    }
    let gaze = body.body_yaw + body.head_yaw;
    for d in [1.0_f32, 0.5, 0.1, 0.0] {
        for off in [0.0_f32, 0.35, -0.35, 0.7, -0.7] {
            let yaw = gaze + off;
            let want = Vec3f::new(body.position.x + d * yaw.cos(), body.position.y, body.position.z + d * yaw.sin());
            let pos = match w.terrain() {
                Some(t) => match t.resolve_move(body.position, want) {
                    Some(p) => p,
                    None => continue,
                },
                None => want,
            };
            let (dx, dz) = (pos.x - body.position.x, pos.z - body.position.z);
            let lsq = dx * dx + dz * dz;
            let blocked = w.object_snapshots().iter().any(|o| {
                if o.kind != WorldObjectKind::Obstacle || o.consumed {
                    return false;
                }
                let t = if lsq > 0.0 {
                    (((o.position.x - body.position.x) * dx + (o.position.z - body.position.z) * dz) / lsq)
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (o.position.x - (body.position.x + dx * t)).hypot(o.position.z - (body.position.z + dz * t)) <= o.radius
            });
            if blocked {
                continue;
            }
            let mut trial = w.clone();
            if matches!(relocate_food(&mut trial, food, pos), Ok(true))
                && care_food_is_offered_in_trial(&mut trial, id, food)
            {
                return Some(pos);
            }
        }
    }
    None
}

pub(super) struct ContinuousCareAssistance {
    pub(super) food: WorldEntityId,
    start_tick: u64,
}
pub(super) fn prepare_care_assistance(w: &mut HeadlessWorld, id: OrganismId) -> Result<ContinuousCareAssistance> {
    let pos = care_food_position_in_gaze(w, id).ok_or("no walkable care placement in gaze")?;
    let food = w.entity_id("food-01").ok_or("care food missing")?;
    ensure(
        w.entity(food).is_some_and(care_food_ready) && relocate_food(w, food, pos)?,
        "care food is unavailable for placement",
    )?;
    Ok(ContinuousCareAssistance { food, start_tick: w.tick().raw() })
}

fn cue_free_food_position_in_gaze(w: &HeadlessWorld, id: OrganismId, food: WorldEntityId) -> Option<Vec3f> {
    let body = w.entity(w.organism_registry().get(id)?.world_entity_id())?;
    let gaze = body.body_yaw + body.head_yaw;
    for h in [0.0_f32, 0.2, 0.4, 0.6] {
        for d in [1.2_f32, 1.0, 0.8, 0.6, 0.4, 0.2] {
            if d.hypot(h) > 1.25 {
                continue;
            }
            for off in [0.0_f32, 0.35, -0.35, 0.7, -0.7] {
                let yaw = gaze + off;
                let want =
                    Vec3f::new(body.position.x + d * yaw.cos(), body.position.y + h, body.position.z + d * yaw.sin());
                if w.terrain().is_some_and(|t| !t.walkable(want.x, want.z)) {
                    continue;
                }
                let mut trial = w.clone();
                if matches!(relocate_food(&mut trial, food, want), Ok(true))
                    && trial.safe_food_eat_is_available(id, food)
                    && care_food_is_offered_in_trial(&mut trial, id, food)
                {
                    return Some(want);
                }
            }
        }
    }
    None
}

#[cfg(feature = "hot-weight-workbench")]
pub(crate) fn workbench_cue_free_food(world: &mut HeadlessWorld, actor: OrganismId) -> Result<WorldEntityId> {
    Ok(prepare_cue_free_food_placement(world, actor)?.food)
}

pub(super) fn prepare_cue_free_food_placement(
    world: &mut HeadlessWorld,
    id: OrganismId,
) -> Result<ContinuousCareAssistance> {
    let mut trial = world.clone();
    let src_id = trial.entity_id("food-01").ok_or("cue-free source food missing")?;
    let src = trial.entity(src_id).ok_or("cue-free source food missing")?.clone();
    ensure(
        src.kind == WorldObjectKind::Food && src.nutrition > 0.0 && src.hazard_pain == 0.0 && src.carried_by.is_none(),
        "cue-free source is not safe unheld food",
    )?;
    let food = if src.consumed {
        let fresh = trial.editor_spawn_object(alife_world::WorldEditorSpawnSpec {
            label: format!("cue-free-food-opportunity-{}", trial.tick().raw()),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: src.position,
            nutrition: src.nutrition,
            hazard_pain: src.hazard_pain,
            radius: src.radius,
            token_id: src.token_id,
        })?;
        trial.set_grounded_physical_properties(fresh, src.grounded_physical)?;
        fresh
    } else {
        src_id
    };
    let pos = cue_free_food_position_in_gaze(&trial, id, food).ok_or("no native cue-free food placement")?;
    ensure(relocate_food(&mut trial, food, pos)?, "cue-free food placement refused")?;
    ensure(trial.safe_food_eat_is_available(id, food), "cue-free near-food placement has no native Eat opportunity")?;
    let care = ContinuousCareAssistance { food, start_tick: trial.tick().raw() };
    *world = trial;
    Ok(care)
}

pub(super) fn prepare_cue_free_food_placement_with_receipt(
    world: &mut HeadlessWorld,
    id: OrganismId,
) -> Result<(ContinuousCareAssistance, Value)> {
    let snap = |w: &HeadlessWorld| {
        w.object_snapshots().into_iter().map(alife_world::WorldObjectSaveState::from).collect::<Vec<_>>()
    };
    let (before, src_id) = (snap(world), world.entity_id("food-01").ok_or("cue-free source food missing")?);
    let placed = prepare_cue_free_food_placement(world, id)?;
    let receipt = json!({"kind":"cue-free-near-food-placement-v1","source_food":src_id.raw(),"food_target":placed.food.raw(),
        "fresh_opportunity":placed.food != src_id,"objects_before":before,"objects_after":snap(world),"world_tick":world.tick().raw(),
        "forced_action":false,"teacher_cues_emitted":0,"native_safe_eat_available":true,"private_or_body_reset":false,"reward_override":false});
    Ok((placed, receipt))
}

fn expose_care_cue(w: &mut HeadlessWorld, id: OrganismId, care: &ContinuousCareAssistance) -> Result<bool> {
    let pos = w.entity(care.food).ok_or("care cue food missing")?.position;
    let sub = w
        .organism_entity_ids()
        .into_iter()
        .find(|(o, _)| *o == id)
        .and_then(|(_, e)| w.entity(e))
        .ok_or("care cue subject missing")?;
    let sp = sub.position;
    let sep = sub.radius + w.entity_id("nursery-teacher").and_then(|t| w.entity(t)).map_or(0.75, |t| t.radius);
    let preserve = w.entity(care.food).is_some_and(care_food_ready) && care_food_is_offered(w, id, care.food);
    let tokens =
        [8, 1].into_iter().map(alife_core::LanguageTokenId::new).collect::<std::result::Result<Vec<_>, _>>()?;
    let chosen = [(0.0_f32, 2.0_f32), (2.0, 0.0), (-2.0, 0.0), (0.0, -2.0)]
        .into_iter()
        .map(|(x, z)| Vec3f::new(pos.x + x, pos.y, pos.z + z))
        .filter(|c| (c.x - sp.x).hypot(c.z - sp.z) >= sep && w.terrain().is_none_or(|t| t.walkable(c.x, c.z)))
        .find_map(|c| {
            if !preserve {
                return Some(Ok(c));
            }
            let mut trial = w.clone();
            match alife_world::speak_in_world(&mut trial, id, c, tokens.clone()) {
                Err(e) => Some(Err(e)),
                Ok(_) if care_food_is_offered_in_trial(&mut trial, id, care.food) => Some(Ok(c)),
                Ok(_) => None,
            }
        })
        .transpose()?;
    let Some(tpos) = chosen else { return Ok(false) };
    alife_world::speak_in_world(w, id, tpos, tokens)?;
    Ok(true)
}

fn repair_overlapping_care_teacher(w: &mut HeadlessWorld, id: OrganismId) -> Result<Option<bool>> {
    let Some(s) = w.organism_registry().get(id).and_then(|r| w.entity(r.world_entity_id())) else { return Ok(None) };
    let Some(t) = w.entity_id("nursery-teacher").and_then(|t| w.entity(t)) else { return Ok(None) };
    if (t.position.x - s.position.x).hypot(t.position.z - s.position.z) >= t.radius + s.radius {
        return Ok(None);
    }
    let Some(food) = w.entity_id("food-01").filter(|&f| w.entity(f).is_some_and(care_food_ready)) else {
        return Ok(None);
    };
    let care = ContinuousCareAssistance { food, start_tick: w.tick().raw() };
    Ok(Some(expose_care_cue(w, id, &care)?))
}

fn care_cue_due(tick: u64, start: u64, avail: bool, last: Option<u64>) -> bool {
    avail && tick.saturating_sub(start).is_multiple_of(24) && last != Some(tick)
}
fn care_food_is_far(w: &HeadlessWorld, id: OrganismId, food: WorldEntityId) -> bool {
    let (Some(s), Some(t)) = (
        w.organism_registry().get(id).and_then(|r| w.entity(r.world_entity_id())),
        w.entity(food).filter(|f| care_food_ready(f)),
    ) else {
        return false;
    };
    (s.position.x - t.position.x).hypot(s.position.z - t.position.z) > 4.0
}
fn alive(rt: &GpuLiveBrainRuntime, id: OrganismId) -> bool {
    rt.world().organism_registry().get(id).is_some_and(|r| r.lifecycle().is_alive())
}

pub(super) fn observed_terminal_event(
    rt: &GpuLiveBrainRuntime,
    id: OrganismId,
    nonce: u64,
    seed: u64,
) -> Option<Value> {
    if alive(rt, id) {
        return None;
    }
    let death = rt
        .world()
        .organism_registry()
        .get(id)
        .and_then(|r| r.lifecycle().death_tick())
        .map(|t| t.raw())
        .or_else(|| rt.archive_retirement_receipt(id).map(|r| r.death_tick.raw()));
    let bio = rt.foundation_terminal_biology(id)
        .or_else(|| rt.world().organism_registry().get(id).map(|r| *r.biochemistry()))
        .map(|b| json!({"tick":b.tick.raw(),"energy":b.body.energy,"health":b.body.health,"injury":b.body.injury,
            "hunger":b.homeostasis.drives.hunger,"fatigue":b.homeostasis.drives.fatigue,"pain":b.homeostasis.drives.pain}));
    Some(json!({"kind":"continuous-terminal-v1","terminal":true,"session_nonce":nonce,"source_world_seed":seed,
        "organism_id":id.raw(),"world_tick":rt.world().tick().raw(),"world_ticks_per_second":TPS,
        "terminal_death_tick":death,"final_biology":bio}))
}

pub(super) fn record_terminal_then<T>(
    ev: Value,
    on_update: &mut impl FnMut(Value) -> Result<()>,
    post: impl FnOnce() -> Result<T>,
) -> Result<T> {
    on_update(ev)?;
    post()
}

fn compact_prior(rt: &GpuLiveBrainRuntime, cues: u64) -> Value {
    rt.semantic_prior_metrics().map_or(Value::Null, |m| {
        json!({"backend":m.backend,"provider_identity":m.provider_identity,"decision_frames":m.decision_frames,
            "decision_frames_with_prior":m.decision_frames_with_prior,"decision_frames_without_prior":m.decision_frames_without_prior,
            "delivered_frames":m.delivered_frames,"failures":m.failures,"last_error":m.last_error,
            "teacher_cues_injected":cues,"teacher_cues_emitted":cues})
    })
}

pub(crate) fn advance_legacy_policy_sleep(
    rt: &mut GpuLiveBrainRuntime,
    id: OrganismId,
    nonce: u64,
    seed: u64,
    deadline: u64,
    on_update: &mut impl FnMut(Value) -> Result<()>,
) -> Result<Value> {
    let (began, first_tick) = (Instant::now(), rt.world().tick().raw());
    let (mut cap_rows, mut no_prog, mut last_prog) = (0u64, 0u64, Instant::now());
    rt.quiesce_live_foundation_checkpoint(deadline)?;
    while rt.foundation_training_policy_install_blocked_by_sleep(id)? {
        ensure(
            now()? < deadline,
            "legacy sleep did not reach an install boundary before collection cutoff; old state was not reset",
        )?;
        let before = rt.world().tick();
        prime_foundation_lesson_prior(rt, None)?;
        let tick = rt.tick_outcome();
        if let Some(ev) = observed_terminal_event(rt, id, nonce, seed) {
            on_update(ev)?;
            return Err("legacy individual died while naturally completing old-policy sleep".into());
        }
        tick?;
        let steps = rt.take_foundation_training_steps();
        let after = rt.world().tick();
        if after == before {
            ensure(steps.is_empty(), "legacy sleep returned training rows without a committed world tick")?;
            no_prog += 1;
            ensure(last_prog.elapsed().as_secs() <= 300, "legacy sleep made no world progress for five minutes")?;
            continue;
        }
        ensure(
            after.raw() == before.raw().checked_add(1).ok_or("world tick overflow")?
                && steps.len() <= 1
                && steps.iter().all(|s| s.frame.organism_id() == id && s.frame.tick() == before)
                && rt.last_memory_preparation_errors().is_empty()
                && rt.last_post_seal_learning_failures().is_empty(),
            "legacy sleep progression violated the ordinary sealed-tick contract",
        )?;
        cap_rows += steps.len() as u64;
        last_prog = Instant::now();
    }
    rt.quiesce_live_foundation_policy_boundary(id, deadline)?;
    let ev = json!({"kind":"continuous-legacy-sleep-progress-v1","session_nonce":nonce,"source_world_seed":seed,
        "organism_id":id.raw(),"first_world_tick":first_tick,"world_tick":rt.world().tick().raw(),
        "unique_world_ticks":rt.world().tick().raw().checked_sub(first_tick),"captured_old_policy_rows_not_trained":cap_rows,
        "ppo_updates":0,"no_progress_control_calls":no_prog,"wall_seconds":began.elapsed().as_secs_f64(),"sleep_reset":false,"forced_wake":false});
    on_update(ev.clone())?;
    Ok(ev)
}

#[derive(Default)]
struct CareTracker {
    food: BTreeMap<u64, ContinuousFoodEvidence>,
    scenario: Option<ContinuousCareAssistance>,
    cue_emissions: u64,
    cue_deferrals: u64,
    food_repositions: u64,
    initial_placements: u64,
    last_cue_tick: Option<u64>,
    last_food_token_heard: Option<u64>,
    captured_provenance: MealProvenanceSummary,
    trained_provenance: MealProvenanceSummary,
}

impl CareTracker {
    fn sync_food(&mut self, w: &HeadlessWorld, id: OrganismId) {
        for o in w.object_snapshots().into_iter().filter(|o| o.kind == WorldObjectKind::Food) {
            self.food.entry(o.id.raw()).or_insert_with(|| ContinuousFoodEvidence {
                target: o.id,
                outcome: crate::FoundationFoodOutcome::new(id, o.id),
                provenance: FoodMealProvenance::default(),
            });
        }
    }
    fn try_reposition(
        &mut self,
        rt: &mut GpuLiveBrainRuntime,
        id: OrganismId,
        nonce: u64,
        trig: Option<(&str, &str)>,
        on_u: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        let Some(sc) = &self.scenario else { return Ok(()) };
        let before = care_world_observation(rt.world(), id);
        let moved = match care_food_position_in_gaze(rt.world(), id) {
            Some(pos) => relocate_food(rt.world_mut(), sc.food, pos)?,
            None => false,
        };
        if !moved {
            return Ok(());
        }
        let tick = rt.world().tick().raw();
        self.food_repositions += 1;
        if let Some(ev) = self.food.get_mut(&sc.food.raw()) {
            ev.provenance.repositioned(tick);
        } else if trig.is_some() {
            return Err("care food not observed".into());
        }
        let mut msg = json!({"kind":"continuous-care-reposition-v1","session_nonce":nonce,"world_tick":tick,
            "food_target":sc.food.raw(),"mode":"training_assistance_in_gaze","before":before,
            "after":care_world_observation(rt.world(), id),"forced_action":false,"reward_override":false,"biology_override":false});
        if let Some((t, r)) = trig {
            (msg["trigger"], msg["reason"]) = (json!(t), json!(r));
        }
        on_u(msg)
    }
    fn step(
        &mut self,
        rt: &mut GpuLiveBrainRuntime,
        id: OrganismId,
        nonce: u64,
        on_u: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        if self.scenario.is_none() {
            let tick = rt.world().tick().raw();
            if care_cue_due(tick, 0, true, self.last_cue_tick) {
                if let Some(emitted) = repair_overlapping_care_teacher(rt.world_mut(), id)? {
                    if emitted {
                        self.cue_emissions += 1;
                        if let Some(ev) = rt.world().entity_id("food-01").and_then(|t| self.food.get_mut(&t.raw())) {
                            ev.provenance.cue_emitted(tick);
                        }
                    } else {
                        self.cue_deferrals += 1;
                    }
                    self.last_cue_tick = Some(tick);
                    on_u(json!({"kind":"continuous-care-teacher-recovery-v1","session_nonce":nonce,"world_tick":tick,
                        "cue_emitted":emitted,"reason":"teacher_overlaps_learner","forced_action":false,"reward_override":false,"biology_override":false}))?;
                }
            }
            let ready = rt.world().entity_id("food-01").and_then(|t| rt.world().entity(t)).is_some_and(care_food_ready)
                && care_food_position_in_gaze(rt.world(), id).is_some();
            if ready {
                let sc = prepare_care_assistance(rt.world_mut(), id)?;
                self.initial_placements += 1;
                let tick = rt.world().tick().raw();
                self.food.get_mut(&sc.food.raw()).ok_or("care food not observed")?.provenance.repositioned(tick);
                on_u(json!({"kind":"continuous-care-assistance-v1","session_nonce":nonce,"world_tick":tick,
                    "mode":"ordinary_feeding_scene_and_spatial_eat_food_cues","food_target":sc.food.raw(),
                    "reward_override":false,"biology_override":false,"forced_action":false,"state":care_world_observation(rt.world(), id)}))?;
                self.scenario = Some(sc);
            }
        }
        if let Some(sc) = self.scenario.as_ref() {
            let (fid, start, tick) = (sc.food, sc.start_tick, rt.world().tick().raw());
            let avail = rt.world().entity(fid).is_some_and(|f| !f.consumed);
            if care_cue_due(tick, start, avail, self.last_cue_tick) {
                let far = care_food_is_far(rt.world(), id, fid);
                let not_off =
                    rt.world().entity(fid).is_some_and(care_food_ready) && !care_food_is_offered(rt.world(), id, fid);
                if far || not_off {
                    self.try_reposition(
                        rt,
                        id,
                        nonce,
                        Some(("periodic_cue", if far { "outside_range" } else { "not_offered" })),
                        on_u,
                    )?;
                }
                let sc = self.scenario.as_ref().expect("care scenario present");
                let emitted = expose_care_cue(rt.world_mut(), id, sc)
                    .map_err(|e| format!("continuous care cue failed at world tick {tick}: {e}"))?;
                if emitted {
                    self.cue_emissions += 1;
                    self.food.get_mut(&fid.raw()).ok_or("care food not observed")?.provenance.cue_emitted(tick);
                } else {
                    self.cue_deferrals += 1;
                }
                self.last_cue_tick = Some(tick);
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_same_individual_world(
    base: &CurrentTrainingCheckpointV1,
    nonce: u64,
    req: &super::ResidentContinuousRequest,
    work: &Path,
    mut on_snapshot: impl FnMut(FoundationTrainingHandoffV1, &Path, SameIndividualProgressV1) -> Result<()>,
    mut on_update: impl FnMut(Value) -> Result<()>,
    profile: &mut RuntimeProfile,
) -> Result<Value> {
    base.validate()?;
    base.require_living_continuation()?;
    let started = Instant::now();
    let life = prepare_live_work_directory(work)?;
    materialize_current_training_life(base, &life)?;
    let (save_path, assets) = (life.join("world.json"), life.join("world-assets"));
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &assets)?;
    let world = loaded.save.restore_headless_world()?;
    let residents: Vec<_> = world.organism_registry().iter().collect();
    ensure(
        residents.len() == 1 && residents[0].lifecycle().is_alive(),
        "same-individual training requires exactly one living saved organism; no resurrection",
    )?;
    let (id, body, wseed) = (residents[0].organism_id(), residents[0].phenotype().clone(), world.seed());
    ensure(wseed == base.seed, "saved world seed differs from admitted Current")?;
    let (start_tick, init_pol) = (world.tick().raw(), base.handoff.policy_version);
    let samp = cycle_sampling_config(nonce, init_pol, req.sampling_temperature)?;
    let store = crate::GpuCheckpointAssetStore::new(&assets)?;
    let cps: Vec<_> = loaded.save.creatures.iter().filter_map(|c| c.gpu_brain.clone()).collect();
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let hw = backend.hardware_receipt().clone();
    let restore = if req.preserve_disabled_prior_history {
        GpuLiveBrainRuntime::restore_foundation_observation
    } else {
        GpuLiveBrainRuntime::restore_foundation_rehearsal
    };
    let mut rt = restore(backend, world, wseed, BrainScaleTier::Standard2048, &store, &loaded.save.assets, &cps, samp)?;
    rt.rebind_durable_checkpoint_boundary(&save_path, &assets, &loaded.save)?;
    rt.attach_lineage_archive(
        alife_archive::LineageLibraryConfig::profile_default(work.join("lineage")),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    let samp_restored = rt.foundation_training_sampling_was_restored(id);
    let ppo = cycle_ppo_config(rt.foundation_training_sampling_state().ok_or("training sampler absent")?.temperature)?;
    let sess = alife_runtime::GpuAuthoritativeSession::new(
        rt.new_staging_like_live()?,
        alife_runtime::GpuSessionConsumerKind::Training,
    );
    let (mut tr, mut val) = base.handoff.clone().into_gpu_training_session(sess)?;
    let mut asset =
        base.handoff.compiler_inputs.n2048_candidate_asset().ok_or("admitted Current has no foundation asset")?.clone();
    let mut pol = init_pol;
    let inputs = rt.live_foundation_compiler_inputs(id)?.clone();
    let legacy_sleep = match inputs.live_policy() {
        Some(m) if m.policy_version == pol && inputs == base.handoff.compiler_inputs => Value::Null,
        Some(_) => return Err("saved live policy is not the admitted global policy".into()),
        None => {
            ensure(
                !req.cue_free_food_placement,
                "matched cue-free training requires an admitted live policy, not legacy sleep/adoption",
            )?;
            let prog = advance_legacy_policy_sleep(
                &mut rt,
                id,
                nonce,
                wseed,
                req.collection_cutoff_unix_seconds.min(req.finalization_deadline_unix_seconds),
                &mut on_update,
            )?;
            let trans = N2048LivePolicyTransition::adopt_existing_policy(
                rt.live_foundation_compiler_inputs(id)?,
                pol,
                asset.clone(),
            )?;
            rt.install_live_foundation_policy(id, &trans)?;
            tr.rebind_for_next_cohort(trans.next_phenotype().clone(), asset.clone())?;
            prog
        }
    };
    let samp = rt.foundation_training_sampling_state().ok_or("training sampler absent after legacy sleep")?;
    let coll_start = rt.world().tick().raw();
    rt.set_performance_measurement_enabled(true);
    profile.begin(coll_start, id.raw(), wseed, || rt.performance_metrics());
    let result = (|| -> Result<Value> {
        let (mut trained_rows, mut updates, mut saved_rows, mut saved_upd, mut saved_tick, mut saved_pol) =
            (0u64, 0u64, 0u64, 0u64, start_tick, init_pol);
        let (mut snap_s, mut coll_s, mut ppo_s, mut ins_s, mut seal_s, mut wait_s) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut np_tot, mut cap_tot, mut gen_tot, mut nour_tot) = (0u64, 0u64, 0u64, 0u64);
        let init_cap_m = rt.foundation_training_capture_metrics();
        let (mut stop, mut death_tick, mut care) = ("decision_horizon", None, CareTracker::default());
        if req.cue_free_food_placement {
            let (sc, setup) = prepare_cue_free_food_placement_with_receipt(rt.world_mut(), id)?;
            let mut ev = ContinuousFoodEvidence {
                target: sc.food,
                outcome: crate::FoundationFoodOutcome::new(id, sc.food),
                provenance: FoodMealProvenance::default(),
            };
            ev.provenance.repositioned(rt.world().tick().raw());
            care.food.insert(sc.food.raw(), ev);
            care.initial_placements = 1;
            care.scenario = Some(sc);
            on_update(setup)?;
        }
        let trace_scores = std::env::var("ALIFE_CARE_SCORE_TRACE").is_ok_and(|v| v == "1");
        let restore_s = started.elapsed().as_secs_f64();
        let samp_stream = if samp_restored { "restored_exact_private_stream" } else { "declared_new_legacy_stream" };
        on_update(
            json!({"kind":"continuous-started-v1","session_nonce":nonce,"source_world_seed":wseed,"organism_id":id.raw(),
            "policy_version":pol,"session_start_world_tick":start_tick,"world_tick":coll_start,"world_ticks_per_second":TPS,
            "legacy_sleep_progress":legacy_sleep,"safe_food_imitation_coefficient":req.safe_food_imitation_coefficient,
            "care_assistance_requested":req.care_assistance,"food_meal_provenance_scope":food_provenance::SCOPE,"hardware":hw,
            "sampling_stream":samp_stream,"sampling_temperature":samp.temperature,"sampling_seed":samp.seed,"sampling_counter":samp.counter,
            "actor_optimizer_step":tr.optimizer_step(),"value_optimizer_step":val.checkpoint(tr.session())?.optimizer_step}),
        )?;
        let mut worker = FoundationReplayWorker::new()?;
        let mut do_snap = |rt: &mut GpuLiveBrainRuntime,
                           tr: &FoundationTrainer,
                           val: &PpoTrainingState,
                           pol: u64,
                           tr_rows: u64,
                           upd: u64|
         -> Result<(f64, u64)> {
            let t = Instant::now();
            rt.quiesce_live_foundation_checkpoint(req.finalization_deadline_unix_seconds)?;
            publish_live_snapshot(rt, &save_path, &assets, false)?;
            let tick = rt.world().tick().raw();
            let h = FoundationTrainingHandoffV1::new_same_individual(
                FoundationTrainingBackendV1::NativeGpu,
                pol,
                rt.live_foundation_compiler_inputs(id)?.clone(),
                tr.checkpoint()?,
                val.checkpoint(tr.session())?,
            )?;
            on_snapshot(
                h,
                &life,
                SameIndividualProgressV1 {
                    session_nonce: nonce,
                    organism_id: id.raw(),
                    session_start_world_tick: start_tick,
                    world_tick: tick,
                    trained_rows: tr_rows,
                    completed_updates: upd,
                    sampling_temperature: samp.temperature,
                },
            )?;
            Ok((t.elapsed().as_secs_f64(), tick))
        };
        let untrained_ev = |cap_n,
                            stop,
                            causal: &FoundationCausalCollectionMetrics,
                            gen_n,
                            links: &[(usize, food_provenance::MealLink)],
                            pol,
                            prior| {
            json!({"kind":"continuous-untrained-window-v1","session_nonce":nonce,"captured_rows":cap_n,"trained_rows":0,
                "stop_reason":stop,"causal_collection":causal,"generic_consumed_events":gen_n,"exact_nourished_meals":links.len(),
                "food_meal_provenance_captured":MealProvenanceSummary::rows(links, cap_n),"food_meal_provenance_scope":food_provenance::SCOPE,
                "policy_version":pol,"semantic_prior":prior})
        };
        while trained_rows < req.total_trained_decisions as u64 {
            if now()? >= req.collection_cutoff_unix_seconds {
                stop = "collection_cutoff";
                break;
            }
            ensure(
                now()? < req.finalization_deadline_unix_seconds,
                "native finalization deadline reached before snapshot",
            )?;
            let wanted = req.decisions_per_update.min((req.total_trained_decisions as u64 - trained_rows) as usize);
            let win_root = work.join(format!("window-{updates:08}"));
            let rep_dir = win_root.join("individual");
            let pheno =
                alife_training::compile_validated_n2048_cached(rt.live_foundation_compiler_inputs(id)?, &n2048())?;
            let (actor_b, val_cp) = (tr.optimizer_step(), val.checkpoint(tr.session())?);
            let (val_b, upd_ver) =
                (val_cp.optimizer_step, continuous_update_version(pol, val_cp.last_updated_policy_version)?);
            let source = foundation_replay_source(&pheno, &asset, pol, &serde_json::to_vec(&tr.checkpoint()?)?)?;
            let budget = FoundationReplayBudget::default();
            worker.start(
                FoundationReplayWriter::new(&rep_dir, source.clone(), pheno.clone(), &asset, budget)?,
                CohortReplayWriter::new(&win_root, source.clone())?,
            )?;
            let (mut cap_rows, mut last_t) = (0usize, None::<u64>);
            let (mut feats, mut gen_rows, mut links, mut care_rows, mut sf_targets) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let care_before = care_world_observation(rt.world(), id);
            if req.care_assistance {
                if let Some(sc) = &care.scenario {
                    let far = care_before["food"].as_array().is_some_and(|fs| {
                        fs.iter().any(|f| {
                            f["id"].as_u64() == Some(sc.food.raw())
                                && f["geometric_distance"].as_f64().is_some_and(|d| d > 4.0)
                        })
                    });
                    if far && rt.world().entity(sc.food).is_some_and(care_food_ready) {
                        care.try_reposition(&mut rt, id, nonce, None, &mut on_update)?;
                    }
                }
            }
            care.sync_food(rt.world(), id);
            prime_foundation_lesson_prior(&mut rt, None)?;
            let (coll_t0, first_tick, cap_b) =
                (Instant::now(), rt.world().tick().raw(), rt.foundation_training_capture_metrics());
            let (mut no_prog, mut stalled, mut first_call, mut term_obs) = (0u64, Instant::now(), true, false);
            let t_lim = (wanted as u64)
                .checked_mul(8)
                .and_then(|n| n.checked_add(4096))
                .ok_or("continuous collection tick bound overflow")?;
            loop {
                worker.check()?;
                if now()? >= req.collection_cutoff_unix_seconds {
                    stop = "collection_cutoff";
                    break;
                }
                if rt.world().tick().raw().saturating_sub(first_tick) >= t_lim {
                    stop = "world_tick_guard";
                    break;
                }
                if req.care_assistance {
                    care.step(&mut rt, id, nonce, &mut on_update)?;
                }
                let bt = rt.world().tick();
                let avail_sf: Vec<_> = if req.safe_food_imitation_coefficient > 0.0 {
                    rt.world()
                        .object_snapshots()
                        .into_iter()
                        .filter(|o| rt.world().safe_food_eat_is_available(id, o.id))
                        .map(|o| o.id)
                        .collect()
                } else {
                    Vec::new()
                };
                let b_food: BTreeMap<_, _> =
                    care.food.iter().map(|(&r, e)| (r, food_outcome::ownership(rt.world(), e.target))).collect();
                if !first_call {
                    prime_foundation_lesson_prior(&mut rt, None)?;
                }
                first_call = false;
                let tres = rt.tick_outcome().map_err(|e| format!("continuous runtime tick {} failed: {e}", bt.raw()));
                if let Some(ev) = observed_terminal_event(&rt, id, nonce, wseed) {
                    (stop, death_tick, term_obs) = ("natural_death", ev["terminal_death_tick"].as_u64(), true);
                    record_terminal_then(ev, &mut on_update, || {
                        tres?;
                        Ok(())
                    })?;
                } else {
                    tres?;
                }
                let mut steps = rt.take_foundation_training_steps();
                if rt.world().tick() == bt {
                    ensure(steps.is_empty(), "uncommitted world tick returned training rows")?;
                    if term_obs {
                        break;
                    }
                    no_prog += 1;
                    ensure(stalled.elapsed().as_secs() <= 300, "same-world runtime made no progress for five minutes")?;
                    continue;
                }
                ensure(
                    rt.world().tick().raw() == bt.raw().checked_add(1).ok_or("world tick overflow")?
                        && steps.len() <= 1,
                    "same-individual collector observed unexpected tick/population",
                )?;
                stalled = Instant::now();
                ensure(
                    rt.last_memory_preparation_errors().is_empty() && rt.last_post_seal_learning_failures().is_empty(),
                    "canonical memory preparation or sealed learning was rejected",
                )?;
                if let Some(step) = steps.pop() {
                    ensure(
                        step.frame.organism_id() == id && step.frame.tick() == bt,
                        "continuous row belongs to a different individual/tick",
                    )?;
                    let gap = last_t.is_some_and(|t| t + 1 != step.frame.tick().raw());
                    if cap_rows == 0 || gap {
                        verify_foundation_replay_step(&mut tr, &step)?;
                    }
                    if consumed(&step) {
                        gen_rows.push(cap_rows);
                    }
                    if req.safe_food_imitation_coefficient > 0.0 {
                        sf_targets.push(safe_food_imitation_target(
                            &step.frame,
                            &joint_action(&step.behavior)?,
                            &avail_sf,
                        )?);
                    }
                    let crow = care_row_evidence(&step, &care.food, trace_scores);
                    if crow.teacher_food_token_heard {
                        care.last_food_token_heard = Some(bt.raw());
                    }
                    care_rows.push(crow);
                    for (raw, ev) in &mut care.food {
                        let obs = food_outcome::FoodOutcomeObservation {
                            organism: id,
                            target: ev.target,
                            decision_tick: bt,
                            outcome_tick: rt.world().tick(),
                            before: b_food[raw],
                            after: food_outcome::ownership(rt.world(), ev.target),
                        };
                        ensure(obs.matches_step(&step), "continuous food/row identity mismatch")?;
                        let events = ev.outcome.observe(obs, &step.patch);
                        if let Some(meal) = ev.provenance.observe(obs, events, care.last_food_token_heard) {
                            links.push((cap_rows, meal));
                            care.captured_provenance.observe(meal);
                        }
                    }
                    feats.push(snapshot_activation(&step.after_inference)?);
                    let ct = step.frame.tick().raw();
                    worker.append(step, gap)?;
                    (cap_rows, last_t) = (cap_rows + 1, Some(ct));
                }
                if term_obs || cap_rows > wanted {
                    break;
                }
            }
            let care_after = care_world_observation(rt.world(), id);
            let causal = FoundationCausalCollectionMetrics::measure(
                first_tick,
                rt.world().tick().raw(),
                coll_t0.elapsed().as_secs_f64(),
                cap_rows,
                no_prog,
                cap_b,
                rt.foundation_training_capture_metrics(),
            )?;
            (coll_s, np_tot, cap_tot, gen_tot, nour_tot) = (
                coll_s + causal.collection_wall_seconds,
                np_tot + no_prog,
                cap_tot + cap_rows as u64,
                gen_tot + gen_rows.len() as u64,
                nour_tot + links.len() as u64,
            );
            if term_obs {
                worker.discard()?;
                st::remove_dir_all(&win_root)?;
                on_update(untrained_ev(
                    cap_rows,
                    stop,
                    &causal,
                    gen_rows.len(),
                    &links,
                    pol,
                    compact_prior(&rt, care.cue_emissions),
                ))?;
                break;
            }
            let rows = cap_rows.saturating_sub(1).min(wanted);
            if rows == 0 {
                worker.discard()?;
                st::remove_dir_all(&win_root)?;
                break;
            }
            let seal_t = Instant::now();
            let fin = worker.finish()?;
            let (refs, replay) = (fin.references, fin.commit);
            ensure(refs.len() == cap_rows, "background replay lost captured rows")?;
            seal_s += seal_t.elapsed().as_secs_f64();
            let wait_t = Instant::now();
            rt.quiesce_live_foundation_checkpoint(req.finalization_deadline_unix_seconds)?;
            wait_s += wait_t.elapsed().as_secs_f64();
            if rt.foundation_training_policy_install_blocked_by_sleep(id)? {
                stop = "sleep_consolidation_install_deferred";
                st::remove_dir_all(&win_root)?;
                on_update(untrained_ev(
                    refs.len(),
                    stop,
                    &causal,
                    gen_rows.len(),
                    &links,
                    pol,
                    compact_prior(&rt, care.cue_emissions),
                ))?;
                break;
            }
            rt.ensure_live_foundation_policy_boundary(id)?;
            let ppo_t = Instant::now();
            let rctx = RolloutReplayCtx {
                dir: &rep_dir,
                refs: &refs,
                train_rows: rows,
                source: &source,
                phenotype: &pheno,
                body: &body,
                budget,
                half_life: ppo.discount_half_life_seconds,
            };
            let RolloutValues { values, rewards, .. } =
                collect_rollout_values(&rctx, &mut tr, &mut val, None, |_, _| Ok(()))?;
            ensure(
                req.safe_food_imitation_coefficient == 0.0 || sf_targets.len() == refs.len(),
                "continuous sparse label/capture length mismatch",
            )?;
            let transitions = rewards
                .into_iter()
                .enumerate()
                .map(|(i, (action, reward))| PpoTransition {
                    policy_version: upd_ver,
                    trajectory_id: nonce,
                    step: i as u64,
                    action,
                    reward,
                    old_value: values[i],
                    next_value: values[i + 1],
                    elapsed_seconds: (refs[i + 1].tick - refs[i].tick) as f32 / TPS as f32,
                    boundary: if i + 1 == rows { PpoBoundary::Truncated } else { PpoBoundary::Continuing },
                })
                .collect();
            let batch =
                PpoBatch::from_rollout(upd_ver, transitions, ppo).map_err(|e| format!("continuous PPO batch: {e}"))?;
            let update = train_ppo_with_cache(&rctx, &mut tr, &mut val, &batch, ppo, upd_ver, |_, s, e, len| {
                (
                    vec![None; len],
                    (req.safe_food_imitation_coefficient > 0.0)
                        .then(|| (sf_targets[s..e].to_vec(), req.safe_food_imitation_coefficient)),
                )
            })
            .map_err(|e| format!("continuous PPO training: collection policy {pol}, update version {upd_ver}: {e}"))?;
            let actor_upd = update.actor_optimizer_step.checked_sub(actor_b).ok_or("actor age regressed")?;
            ensure(actor_upd != 0, "continuous PPO accepted no actor update; recent live work remains unsnapshotted")?;
            let (critic, _) = critic_residual::train(
                tr.session(),
                val.checkpoint(tr.session())?,
                &feats,
                batch.transitions(),
                ppo,
                actor_upd,
                upd_ver,
            )?;
            val = PpoTrainingState::from_checkpoint(critic)?;
            let ppo_dt = ppo_t.elapsed().as_secs_f64();
            ppo_s += ppo_dt;
            let ins_t = Instant::now();
            let trained = tr.export_candidate(asset.manifest().training_stage())?;
            let trans =
                N2048LivePolicyTransition::prepare(rt.live_foundation_compiler_inputs(id)?, pol, trained.clone())?;
            let ins = rt.install_live_foundation_policy(id, &trans)?;
            tr.rebind_for_next_cohort(trans.next_phenotype().clone(), trained.clone())?;
            (asset, pol) = (trained, upd_ver);
            trained_rows = trained_rows.checked_add(rows as u64).ok_or("trained-row overflow")?;
            updates += 1;
            let val_age = val.checkpoint(tr.session())?.optimizer_step;
            let val_upd = val_age.checked_sub(val_b).ok_or("value age regressed")?;
            let ins_dt = ins_t.elapsed().as_secs_f64();
            ins_s += ins_dt;
            for &(_, meal) in links.iter().filter(|(r, _)| *r < rows) {
                care.trained_provenance.observe(meal);
            }
            let mut ev = json!({"kind":"continuous-update-v1","session_nonce":nonce,"source_world_seed":wseed,"organism_id":id.raw(),
                "update":updates,"policy_before":pol-1,"policy_after":pol,"trained_rows":rows,"session_trained_rows":trained_rows,
                "captured_replay_rows":refs.len(),"bootstrap_replay_rows":1,"actor_optimizer_step":tr.optimizer_step(),
                "value_optimizer_step":val_age,"actor_optimizer_updates":actor_upd,"value_optimizer_updates":val_upd,
                "completed_epochs":update.completed_epochs,"stopped_for_kl":update.stopped_for_kl,"causal_collection":causal,
                "ppo_seconds":ppo_dt,"install_seconds":ins_dt,"mutable_words_written_during_install":ins.mutable_words_written,
                "generic_consumed_events":gen_rows.len(),"trained_generic_consumed_events":gen_rows.iter().filter(|r| **r<rows).count(),
                "exact_nourished_meals":links.len(),"trained_exact_nourished_meals":links.iter().filter(|(r,_)| *r<rows).count(),
                "food_meal_provenance_captured":MealProvenanceSummary::rows(&links, refs.len()),
                "food_meal_provenance_trained":MealProvenanceSummary::rows(&links, rows),"food_meal_provenance_scope":food_provenance::SCOPE,
                "food_evidence_scope":"exact existing food entities observed at this window start; regrowth of same entity is ordinary ecology",
                "safe_food_labeled_training_rows":sf_targets.iter().take(rows).filter(|t| t.is_labeled()).count(),
                "observed_food_entity_count":care.food.len(),"semantic_prior":compact_prior(&rt, care.cue_emissions),
                "safe_food_imitation_coefficient":req.safe_food_imitation_coefficient,"care_assistance_requested":req.care_assistance,
                "care_assistance_active":req.care_assistance && care.scenario.is_some(),"cue_free_food_placement_requested":req.cue_free_food_placement,
                "cue_free_food_placement_active":req.cue_free_food_placement && care.scenario.is_some(),
                "preserve_disabled_prior_history":req.preserve_disabled_prior_history,"care_cue_emissions":care.cue_emissions,
                "care_cue_deferrals":care.cue_deferrals,"care_food_repositions":care.food_repositions,
                "care_initial_food_placements":care.initial_placements,"care_before":care_before,"care_after":care_after,
                "care_training_rows":care_row_summary(&care_rows[..rows]),
                "food_outcomes_cumulative_including_bootstrap":care.food.values().map(|e| &e.outcome).collect::<Vec<_>>(),
                "replay_bundle_bytes":replay.bundle_bytes,"replay_data_sync_calls":replay.data_sync_calls});
            if trace_scores {
                ev["care_score_trace"] =
                    json!(care_rows[..rows].iter().filter_map(|r| r.score_trace.as_ref()).collect::<Vec<_>>());
            }
            st::remove_dir_all(&win_root)?;
            on_update(ev)?;
            if updates.is_multiple_of(req.snapshot_every_updates as u64) {
                ensure(now()? < req.finalization_deadline_unix_seconds, "deadline before periodic snapshot")?;
                let (dt, tick) = do_snap(&mut rt, &tr, &val, pol, trained_rows, updates)?;
                snap_s += dt;
                (saved_rows, saved_upd, saved_tick, saved_pol) = (trained_rows, updates, tick, pol);
            }
            if stop != "decision_horizon" {
                break;
            }
        }
        if alive(&rt, id) && now()? < req.finalization_deadline_unix_seconds {
            let (dt, tick) = do_snap(&mut rt, &tr, &val, pol, trained_rows, updates)?;
            snap_s += dt;
            (saved_rows, saved_upd, saved_tick, saved_pol) = (trained_rows, updates, tick, pol);
        } else if alive(&rt, id) {
            stop = "finalization_deadline_unsaved_suffix";
        }
        let end_tick = rt.world().tick().raw();
        let causal_collection = FoundationCausalCollectionMetrics::measure(
            coll_start,
            end_tick,
            coll_s,
            usize::try_from(cap_tot)?,
            np_tot,
            init_cap_m,
            rt.foundation_training_capture_metrics(),
        )?;
        Ok(json!({"schema":1,"kind":"continuous-world-finished-v1","session_nonce":nonce,"source_world_seed":wseed,
            "organism_id":id.raw(),"world_ticks_per_second":TPS,"hardware":hw,"session_start_world_tick":start_tick,
            "world_tick":end_tick,"unique_world_ticks":end_tick.checked_sub(start_tick),"policy_version":pol,
            "actor_optimizer_step":tr.optimizer_step(),"value_optimizer_step":val.checkpoint(tr.session())?.optimizer_step,
            "trained_rows":trained_rows,"completed_updates":updates,"captured_rows":cap_tot,
            "untrained_captured_rows_including_bootstrap":cap_tot-trained_rows,"saved_trained_rows":saved_rows,
            "saved_completed_updates":saved_upd,"saved_world_tick":saved_tick,"saved_policy_version":saved_pol,
            "unsaved_trained_rows":trained_rows-saved_rows,"unsaved_world_ticks":end_tick.saturating_sub(saved_tick),
            "stop_reason":stop,"terminal":!alive(&rt,id),"terminal_death_tick":death_tick,"sampling_stream":samp_stream,
            "sampling_temperature":samp.temperature,"generic_consumed_events":gen_tot,"exact_nourished_meals":nour_tot,
            "food_meal_provenance_captured":care.captured_provenance,"food_meal_provenance_trained":care.trained_provenance,
            "food_meal_provenance_scope":food_provenance::SCOPE,"semantic_prior":compact_prior(&rt, care.cue_emissions),
            "safe_food_imitation_coefficient":req.safe_food_imitation_coefficient,"care_assistance_requested":req.care_assistance,
            "care_assistance_active":req.care_assistance && care.scenario.is_some(),"cue_free_food_placement_requested":req.cue_free_food_placement,
            "cue_free_food_placement_active":req.cue_free_food_placement && care.scenario.is_some(),
            "preserve_disabled_prior_history":req.preserve_disabled_prior_history,"care_cue_emissions":care.cue_emissions,
            "care_cue_deferrals":care.cue_deferrals,"care_food_repositions":care.food_repositions,
            "care_initial_food_placements":care.initial_placements,"snapshot_seconds":snap_s,"producer_seconds":started.elapsed().as_secs_f64(),
            "collection_seconds":coll_s,"ppo_seconds":ppo_s,"install_seconds":ins_s,"restore_seconds":restore_s,
            "replay_seal_seconds":seal_s,"boundary_wait_seconds":wait_s,"legacy_sleep_progress":legacy_sleep,"causal_collection":causal_collection}))
    })();
    profile.complete(rt.world().tick().raw(), result.is_ok(), || rt.performance_metrics());
    result
}
