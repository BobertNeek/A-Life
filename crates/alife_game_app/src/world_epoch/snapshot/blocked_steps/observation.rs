//! Offboard observations only. World positions and food classification are
//! descriptive. Nothing here is passed to perception, recall or selection.
//!
//! Per resident, `physical` starts at restore or hatch. `followup` starts at
//! the first ordinary continuation tick or a later hatch. Each uses its own
//! initial pose. A missing period means no exposure in that part of the run.
//! Time bounds run from the first pre-action tick to the last outcome tick.
//! Feeding milestones use outcome ticks, with decision ticks in the records.
mod feeding;
mod movement;
#[cfg(test)]
mod tests;

use super::{check, LiveBrainTickSummary, Result, Runtime};
use alife_core::{
    experience::ChannelPhysicalOutcome, ChannelCommand, ExperiencePatch, MotorChannel, OrganismId, PhysicalContactKind,
    SleepPhase, Vec3f,
};
use alife_world::{
    ActionPhase, DayPhase, FoodStage, FoodVariety, HeadlessActionIds as Id, HeadlessWorld, WorldObjectKind,
    WorldOrganismRecord,
};
use feeding::{Feeding, Food, Intake};
use movement::{Accepted, Coverage, Movement, Tail};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
};

#[derive(Clone, Copy, Serialize)]
pub(super) struct Body {
    age_ticks: u64,
    hunger: f32,
    temperature_stress: f32,
    energy: f32,
    health: f32,
    sleeping: bool,
    scheduled_sleep: bool,
    position: Vec3f,
    yaw: f32,
}

impl Body {
    fn read(world: &HeadlessWorld, record: &WorldOrganismRecord) -> Self {
        let bio = record.biochemistry();
        let obj = world.entity(record.world_entity_id()).expect("missing world body");
        Self {
            age_ticks: bio.development.age_ticks.raw(),
            hunger: bio.homeostasis.drives.hunger,
            temperature_stress: bio.homeostasis.drives.temperature_stress,
            energy: bio.body.energy,
            health: bio.body.health,
            sleeping: bio.body.sleeping,
            scheduled_sleep: record.sleep_phase() != SleepPhase::Awake,
            position: obj.position,
            yaw: obj.body_yaw,
        }
    }
}

fn distance(a: Vec3f, b: Vec3f) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

// Only the current tick crosses this boundary. The two summaries use the
// same sealed observations but different origins and exposure windows.
struct Choice {
    blocked: bool,
    accepted: Option<Accepted>,
    intake: Intake,
}

#[derive(Serialize)]
struct Period {
    start_tick: u64,
    end_tick: u64,
    start_position: Vec3f,
    coverage: Coverage,
    movement: Movement,
    last_128: Tail,
    feeding: Feeding,
}

impl Default for Period {
    fn default() -> Self {
        Self::new(0, Vec3f::ZERO)
    }
}

impl Period {
    fn new(tick: u64, start_position: Vec3f) -> Self {
        Self {
            start_tick: tick,
            end_tick: tick,
            start_position,
            coverage: Coverage::default(),
            movement: Movement::new(),
            last_128: Tail::default(),
            feeding: Feeding::default(),
        }
    }

    fn record(&mut self, before: Body, after: Option<Body>, night: Option<bool>, choice: Option<&Choice>) {
        let tick = self.end_tick;
        self.end_tick += 1;
        let prior = self.coverage;
        self.coverage.observe(before, night);
        let pose = after.map(|body| distance(self.start_position, body.position));
        let shift = after.map(|body| distance(before.position, body.position));
        let own = choice.and_then(|c| c.accepted).filter(|a| a.distance_m > 0.);
        self.movement.pose(pose, shift, own.is_some());
        // A bite and the first displacement in a single motor bundle are
        // contemporaneous. Only a previous sealed move counts as earlier.
        self.feeding.observe(self.end_tick, choice.map(|c| &c.intake), self.movement.last_displacement, own);
        if let Some(c) = choice {
            self.movement.seal(self.end_tick, pose, c);
            self.last_128.push(tick, c, prior, self.coverage);
        }
    }
}

// Descriptive subsets of a physical outcome, never recall eligibility.
// A multi-command step may also have contacted an entity.
#[derive(Default)]
struct ForwardObservation {
    blocked: bool,
    multi_channel: bool,
    with_entity: bool,
    single_no_entity: bool,
}

fn forward_observation(
    commands: &[ChannelCommand],
    locomotion: Option<&ChannelPhysicalOutcome>,
    outcomes: usize,
) -> ForwardObservation {
    let Some(c) = locomotion.filter(|c| {
        c.channel == MotorChannel::Locomotion
            && c.execution_evidence
                .is_some_and(|e| !e.succeeded && e.primitive == Id::STEP_FORWARD && e.command_target.is_none())
            && c.physical.contact == PhysicalContactKind::Blocked
            && c.physical.displacement == Vec3f::ZERO
    }) else {
        return ForwardObservation::default();
    };
    let with_entity = c.physical.target_entity.is_some();
    let single_no_entity = !with_entity
        && outcomes == 1
        && matches!(commands, [request] if request.channel == MotorChannel::Locomotion
            && request.primitive == Id::STEP_FORWARD && request.target.is_none());
    ForwardObservation {
        blocked: true,
        multi_channel: commands.len() > 1 || outcomes > 1,
        with_entity,
        single_no_entity,
    }
}

#[derive(Default, Serialize)]
struct Margins {
    samples: u64,
    min: Option<f64>,
    max: Option<f64>,
}

impl Margins {
    fn observe(&mut self, value: &Value) {
        if let Some(v) = value.as_f64() {
            self.samples += 1;
            self.min = Some(v.min(self.min.unwrap_or(v)));
            self.max = Some(v.max(self.max.unwrap_or(v)));
        }
    }
}

#[derive(Default, Serialize)]
struct Prefix {
    decisions: u64,
    forward_offered: u64,
    forward_tracked: u64,
    terrain_probe_records: u64,
    forward_support_samples: u64,
    forward_support_positive: u64,
    peak_forward_support: Option<f64>,
    selector_forward_samples: u64,
    selector_forward_positive: u64,
    forward_upload_mismatches: u64,
    slot_step_forward: u64,
    slot_step_with_positive_support: u64,
    global_margin: Margins,
    move_margin: Margins,
    slot_differs_from_local_rank: u64,
}

impl Prefix {
    fn record(&mut self, row: &Value) {
        self.decisions += 1;
        let step = &row["forward"];
        self.forward_offered += u64::from(!step.is_null());
        self.forward_tracked += u64::from(!step["tracked"].is_null());
        self.terrain_probe_records += u64::from(!row["terrain_recall_probe"].is_null());
        if let Some(support) = step["support"].as_f64() {
            self.forward_support_samples += 1;
            self.forward_support_positive += u64::from(support > 0.);
            self.peak_forward_support = Some(self.peak_forward_support.unwrap_or(support).max(support));
        }
        if let Some(support) = step["selector_support"].as_f64() {
            self.selector_forward_samples += 1;
            self.selector_forward_positive += u64::from(support > 0.);
            self.forward_upload_mismatches += u64::from(step["upload_matches"] == false);
            self.slot_step_with_positive_support +=
                u64::from(support > 0. && row["slot_action"] == Id::STEP_FORWARD.raw());
        }
        self.slot_step_forward += u64::from(row["slot_action"] == Id::STEP_FORWARD.raw());
        self.global_margin.observe(&row["all"]["winning_margin"]);
        let moves = &row["moves"];
        self.move_margin.observe(&moves["winning_margin"]);
        self.slot_differs_from_local_rank +=
            u64::from(moves["winner"].is_number() && moves["winner"] != moves["reconstructed_best"]);
    }
}

#[derive(Default, Serialize)]
struct Life {
    first_tick: u64,
    hatched_during_sample: bool,
    initial: Option<Body>,
    last_alive: Option<Body>,
    death_tick: Option<u64>,
    right_censored_at_tick: Option<u64>,
    last_measured_age_ticks: Option<u64>,
    resident_ticks: u64,
    physical_sleep_ticks: u64,
    first_physical_sleep_onset: Option<u64>,
    first_scheduled_sleep_onset: Option<u64>,
    peak_hunger: f32,
    peak_temperature_stress: f32,
    closest_edible_m: Option<f32>,
    world_path_m: f64,
    body_turn_radians: f64,
    first_body_turn: Option<u64>,
    sealed: u64,
    primary_step_forward: u64,
    requested_locomotion: BTreeMap<u32, u64>,
    executed_locomotion: BTreeMap<u32, u64>,
    missing_locomotion_evidence: u64,
    failed_locomotion: u64,
    consecutive_failed_locomotion: u64,
    max_consecutive_failed_locomotion: u64,
    blocked_targetless_forward: u64,
    blocked_forward_multi_channel: u64,
    blocked_forward_with_entity: u64,
    blocked_forward_single_channel_no_entity: u64,
    consecutive_blocked_forward: u64,
    max_consecutive_blocked_forward: u64,
    locomotion_distance_m: f64,
    first_locomotion_displacement: Option<u64>,
    turn_commands: u64,
    successful_turns: u64,
    peak_frustration_delta: f32,
    summed_frustration_delta: f64,
    food_odor_frames: u64,
    positive_food_band_slot_frames: u64,
    eat_candidate_frames: u64,
    eat_attempts: u64,
    eat_failures: BTreeMap<String, u64>,
    consumed: u64,
    first_consumed: Option<u64>,
    consumed_with_positive_nutrition: u64,
    consumed_with_energy_gain: u64,
    consumed_with_hunger_relief: u64,
    nutrition_input: f64,
    prefix: Prefix,
    // The whole observed life, including the prefix, and the ordinary
    // continuation alone. No continuation is fabricated for a prefix death.
    physical: Period,
    followup: Option<Period>,
}

impl Life {
    fn new(tick: u64, body: Body, hatched_during_sample: bool) -> Self {
        Self {
            first_tick: tick,
            hatched_during_sample,
            right_censored_at_tick: Some(tick),
            initial: Some(body),
            last_alive: Some(body),
            physical: Period::new(tick, body.position),
            peak_hunger: body.hunger,
            peak_temperature_stress: body.temperature_stress,
            ..Self::default()
        }
    }

    fn observe_periods(
        &mut self,
        prior: Body,
        after: Option<Body>,
        night: Option<bool>,
        choice: Option<&Choice>,
        followup: bool,
    ) {
        if followup {
            let continuation = self.followup.get_or_insert_with(|| {
                let mut period = Period::new(self.physical.end_tick, prior.position);
                // A preceding observed bite is known even across the cut.
                // Movement and subsequent milestones start again at the cut.
                period.feeding = self.physical.feeding.continuation();
                period
            });
            continuation.record(prior, after, night, choice);
        }
        self.physical.record(prior, after, night, choice);
    }

    fn body(&mut self, tick: u64, before: Body, after: Option<Body>, nearest: Option<f32>) {
        self.resident_ticks += 1;
        self.right_censored_at_tick = after.map(|_| tick + 1);
        self.physical_sleep_ticks += u64::from(before.sleeping);
        if let Some(d) = nearest {
            self.closest_edible_m = Some(d.min(self.closest_edible_m.unwrap_or(d)));
        }
        let Some(after) = after else {
            self.death_tick = Some(tick + 1);
            return;
        };
        self.last_alive = Some(after);
        self.peak_hunger = self.peak_hunger.max(after.hunger);
        self.peak_temperature_stress = self.peak_temperature_stress.max(after.temperature_stress);
        if !before.sleeping && after.sleeping {
            self.first_physical_sleep_onset.get_or_insert(tick + 1);
        }
        if !before.scheduled_sleep && after.scheduled_sleep {
            self.first_scheduled_sleep_onset.get_or_insert(tick + 1);
        }
        self.world_path_m += f64::from(distance(before.position, after.position));
        let yaw = after.yaw - before.yaw;
        let turned = yaw.sin().atan2(yaw.cos()).abs();
        if turned > 0. {
            self.first_body_turn.get_or_insert(tick + 1);
            self.body_turn_radians += f64::from(turned);
        }
    }

    // Streaks are consecutive sealed decisions, independent of the number
    // of sleep or scheduler ticks between them. A different choice ends one.
    fn decision(
        &mut self,
        p: &ExperiencePatch,
        row: &LiveBrainTickSummary,
        food: &[Food],
        detailed: bool,
    ) -> Result<(Option<Value>, Choice)> {
        self.sealed += 1;
        let tick = p.header().world_tick.raw();
        let frame = p.pre_action().perception();
        let primary = &p.decision().selected_action;
        self.primary_step_forward += u64::from(primary.action_id == Id::STEP_FORWARD);
        let frustration = p.outcome().frustration_delta.raw();
        self.summed_frustration_delta += f64::from(frustration);
        self.peak_frustration_delta = self.peak_frustration_delta.max(frustration);
        let bundle = p.selected_bundle().ok_or("missing gameplay motor bundle")?;
        let outcomes = &p.outcome().joint.as_ref().ok_or("missing joint outcome")?.channel_outcomes;
        let request = bundle.channels.iter().find(|c| c.channel == MotorChannel::Locomotion);
        if let Some(command) = request {
            *self.requested_locomotion.entry(command.primitive.raw()).or_default() += 1;
        }
        let is_turn = |primitive| matches!(primitive, Id::TURN_LEFT | Id::TURN_RIGHT);
        self.turn_commands += u64::from(bundle.channels.iter().any(|c| is_turn(c.primitive)));
        self.successful_turns += u64::from(
            outcomes.iter().any(|c| c.execution_evidence.is_some_and(|e| is_turn(e.primitive) && e.succeeded)),
        );
        let locomotion = outcomes.iter().find(|c| c.channel == MotorChannel::Locomotion);
        let execution = locomotion.and_then(|c| c.execution_evidence);
        self.missing_locomotion_evidence += u64::from(request.is_some() && execution.is_none());
        if let Some(ev) = execution {
            *self.executed_locomotion.entry(ev.primitive.raw()).or_default() += 1;
        }
        let failed = execution.is_some_and(|e| !e.succeeded && e.primitive != Id::NO_LOCOMOTION);
        let ForwardObservation { blocked, multi_channel, with_entity, single_no_entity } =
            forward_observation(&bundle.channels, locomotion, outcomes.len());
        self.failed_locomotion += u64::from(failed);
        self.consecutive_failed_locomotion = if failed { self.consecutive_failed_locomotion + 1 } else { 0 };
        self.max_consecutive_failed_locomotion =
            self.max_consecutive_failed_locomotion.max(self.consecutive_failed_locomotion);
        self.blocked_targetless_forward += u64::from(blocked);
        self.blocked_forward_multi_channel += u64::from(multi_channel);
        self.blocked_forward_with_entity += u64::from(with_entity);
        self.blocked_forward_single_channel_no_entity += u64::from(single_no_entity);
        self.consecutive_blocked_forward = if blocked { self.consecutive_blocked_forward + 1 } else { 0 };
        self.max_consecutive_blocked_forward =
            self.max_consecutive_blocked_forward.max(self.consecutive_blocked_forward);
        if let Some(c) = locomotion {
            let moved = distance(c.physical.displacement, Vec3f::ZERO);
            self.locomotion_distance_m += f64::from(moved);
            if moved > 0. {
                self.first_locomotion_displacement.get_or_insert(tick + 1);
            }
        }

        // Grounded component 1 positive is the food odor band. It is a local
        // cue, not an oracle for which source is edible, nearby or reachable.
        let odor = &frame.sensory().channels.smell_chemistry[4..6];
        let slots = frame.grounded_object_slots().iter().filter(|s| s.chemical[1] > 0. && s.confidence.raw() > 0.);
        self.food_odor_frames += u64::from(odor.iter().any(|&x| x > 0.));
        self.positive_food_band_slot_frames += u64::from(slots.clone().next().is_some());
        let eat = row
            .motor_execution
            .as_ref()
            .and_then(|m| m.channel_receipts.iter().find(|c| c.command.primitive == Id::EAT));
        let intake = Intake::read(p, eat, outcomes, food);
        let offered = intake.offers > 0;
        self.eat_candidate_frames += u64::from(offered);
        let consumed = eat
            .is_some_and(|c| c.phase == ActionPhase::Completed && c.physical.contact == PhysicalContactKind::Consumed);
        let nutrition = outcomes
            .iter()
            .filter_map(|c| c.execution_evidence)
            .find(|e| e.primitive == Id::EAT)
            .map(|e| e.body_inputs.nutrition);
        let biology = p.outcome().measured_physiology.as_ref();
        if let Some(b) = biology {
            self.last_measured_age_ticks = Some(b.after.development.age_ticks.raw());
        }
        let energy_delta = intake.joint_energy_delta;
        let hunger_delta = intake.joint_hunger_delta;
        if let Some(bite) = eat {
            self.eat_attempts += 1;
            if let Some(why) = &bite.eat_failure {
                *self.eat_failures.entry(format!("{why:?}")).or_default() += 1;
            }
            if consumed {
                self.consumed += 1;
                self.first_consumed.get_or_insert(tick + 1);
                self.consumed_with_positive_nutrition += u64::from(nutrition.is_some_and(|n| n > 0.));
                self.nutrition_input += f64::from(nutrition.unwrap_or(0.));
                // Joint body changes are contemporaneous, not assigned to the
                // bite as counterfactual credit for an individual channel.
                self.consumed_with_energy_gain += u64::from(energy_delta.is_some_and(|x| x > 0.));
                self.consumed_with_hunger_relief += u64::from(hunger_delta.is_some_and(|x| x < 0.));
            }
        }
        let choice = Choice { blocked, accepted: Accepted::read(request, locomotion), intake };
        let detail = detailed.then(|| json!({
            "sequence":p.header().sequence_id.raw(),"profile":frame.sensor_profile(),
            "sealed_hunger":frame.homeostasis().drives.hunger,
            "sealed_temperature_stress":frame.homeostasis().drives.temperature_stress,
            "primary":primary.action_id.raw(), "frustration_delta":frustration,
            "requested":bundle.channels.iter().map(|c|(c.channel,c.primitive.raw(),&c.target)).collect::<Vec<_>>(),
            "world":outcomes, "failed_locomotion":failed, "blocked_targetless_forward":blocked,
            "blocked_forward_multi_channel":multi_channel,"blocked_forward_with_entity":with_entity,
            "blocked_forward_single_channel_no_entity":single_no_entity,
            "failed_streak":self.consecutive_failed_locomotion,"blocked_streak":self.consecutive_blocked_forward,
            "food_odor":odor, "positive_food_band_slots":slots.map(|s|(s.slot_index,s.bearing,s.distance,s.chemical[1],s.confidence)).collect::<Vec<_>>(),
            "eat_offered":offered, "eat_attempted":eat.is_some(), "consumed":consumed,"nutrition_input":nutrition,
            "eat_failure":eat.and_then(|c|c.eat_failure.as_ref()).map(|why|format!("{why:?}")),
            "joint_energy_delta":energy_delta,"joint_hunger_delta":hunger_delta,
        }));
        Ok((detail, choice))
    }
}

pub(super) struct Before {
    residents: BTreeMap<u64, (Body, Option<f32>)>,
    night: Option<bool>,
    food: Vec<Food>,
}

#[derive(Default, Serialize)]
#[serde(transparent)]
pub(super) struct Study(BTreeMap<u64, Life>);

impl Study {
    // The checkpoint lists are ID-sorted. Test both boundaries so a final
    // hatch, a terminal decision or a silent disappearance cannot go missing.
    pub(super) fn verify_windows(
        &self,
        start: u64,
        end: u64,
        initial: &[(u64, String)],
        remaining: &[(u64, String)],
    ) -> Result<()> {
        let starters = self.0.iter().filter(|(_, life)| !life.hatched_during_sample).map(|(&id, _)| id);
        let survivors = self.0.iter().filter(|(_, life)| life.death_tick.is_none()).map(|(&id, _)| id);
        check(starters.eq(initial.iter().map(|r| r.0)), "starting cohort differs from checkpoint")?;
        check(survivors.eq(remaining.iter().map(|r| r.0)), "censored cohort differs from checkpoint")?;
        for life in self.0.values() {
            let stop = life.death_tick.unwrap_or(end);
            check(
                life.first_tick >= start
                    && (life.first_tick > start) == life.hatched_during_sample
                    && stop <= end
                    && stop.checked_sub(life.first_tick) == Some(life.resident_ticks)
                    && life.right_censored_at_tick == life.death_tick.is_none().then_some(end)
                    && life.sealed <= life.resident_ticks
                    && life.prefix.decisions <= life.sealed,
                "inconsistent resident observation window",
            )?;
            let followup = life.followup.as_ref();
            check(
                life.physical.start_tick == life.first_tick
                    && life.physical.end_tick == stop
                    && life.physical.coverage.world_ticks == life.resident_ticks
                    && life.physical.movement.sealed() == life.sealed
                    && life.physical.feeding.totals() == (life.eat_candidate_frames, life.eat_attempts, life.consumed)
                    && followup.map_or(0, |p| p.movement.sealed()) == life.sealed - life.prefix.decisions
                    && followup.is_none_or(|p| {
                        p.start_tick >= life.first_tick
                            && p.end_tick == stop
                            && stop.checked_sub(p.start_tick) == Some(p.coverage.world_ticks)
                    }),
                "physical chronology disagrees with resident or sealed decision totals",
            )?;
        }
        Ok(())
    }

    pub(super) fn before(&self, rt: &Runtime) -> Before {
        let world = rt.world();
        // Same positive, non-spoiled food inventory as World Epoch. Distances
        // are straight-line center distances, irrespective of reachability.
        let mut food = Vec::new();
        let mut edible = Vec::new();
        for o in world.object_snapshot_map().values().filter(|o| o.kind == WorldObjectKind::Food && !o.consumed) {
            let stock = world.island_food(o.id);
            // Look up the actual target after execution using its pre-action
            // contents. The world may already have consumed or spoiled it.
            food.push(Food::read(o, stock));
            if o.hazard_pain <= 0.
                && o.nutrition > 0.
                && stock.is_none_or(|f| {
                    !matches!(f.stage, FoodStage::Spoiled | FoodStage::Composted)
                        && !matches!(f.variety, FoodVariety::SpoiledFood | FoodVariety::VenomPuffShroom)
                })
            {
                edible.push(o.position);
            }
        }
        let residents = world
            .organism_registry()
            .iter()
            .map(|record| {
                let body = Body::read(world, record);
                let nearest = edible.iter().map(|&p| distance(body.position, p)).reduce(f32::min);
                (record.organism_id().raw(), (body, nearest))
            })
            .collect();
        Before { residents, night: world.island_climate().map(|c| c.phase() == DayPhase::Night), food }
    }

    pub(super) fn after(
        &mut self,
        rt: &Runtime,
        before: Before,
        rows: &[LiveBrainTickSummary],
        mut captured: Option<BTreeMap<u64, Value>>,
        mut raw: Option<&mut BufWriter<File>>,
    ) -> Result<()> {
        let world = rt.world();
        let tick = world.tick().raw() - 1;
        let mut sealed = 0;
        let followup = captured.is_none();
        for (id, (prior, nearest)) in before.residents {
            let life = self.0.entry(id).or_insert_with(|| Life::new(tick, prior, false));
            check(life.right_censored_at_tick == Some(tick), "missing or reused resident interval")?;
            let after = world.organism_registry().get(OrganismId(id)).map(|r| Body::read(world, r));
            life.body(tick, prior, after, nearest);
            let retiring = rt.epoch_final_ticks.iter().find(|t| t.summary.organism_id.raw() == id);
            let row = retiring.map(|t| &t.summary).or_else(|| rows.iter().find(|r| r.organism_id.raw() == id));
            let native = captured.as_mut().and_then(|map| map.remove(&id));
            let (decision, choice) = if let Some(row) = row.filter(|r| r.patch_sealed) {
                let p = retiring
                    .and_then(|t| t.patch.as_ref())
                    .or_else(|| rt.last_sealed_patches().iter().find(|p| p.header().organism_id.raw() == id))
                    .ok_or("missing sealed decision")?;
                check(
                    p.header().organism_id.raw() == id
                        && Some(p.header().sequence_id.raw()) == row.patch_sequence_id
                        && p.header().world_tick.raw() == tick
                        && p.outcome().outcome_tick == world.tick(),
                    "stale or misattributed decision",
                )?;
                if captured.is_some() {
                    let evidence = native.as_ref().ok_or("missing native selection")?;
                    check(
                        evidence["tick"] == tick
                            && evidence["id"] == id
                            && evidence["frame"] == json!(p.pre_action().perception().frame_digest())
                            && evidence["global"] == p.decision().neural_evidence()?.candidate_index,
                        "unmatched selector evidence",
                    )?;
                    life.prefix.record(evidence);
                }
                sealed += 1;
                let (detail, choice) = life.decision(p, row, &before.food, raw.is_some())?;
                (detail, Some(choice))
            } else {
                check(native.is_none(), "unsealed native selection")?;
                (None, None)
            };
            life.observe_periods(prior, after, before.night, choice.as_ref(), followup);
            if let Some(writer) = raw.as_mut() {
                let record = json!({"id":id,"tick":tick,"before":prior,"after":after,
                    "nearest_edible_m":nearest,"selector":native,"decision":decision});
                serde_json::to_writer(&mut **writer, &record)?;
                writer.write_all(b"\n")?;
            }
        }
        check(
            sealed == rt.last_gpu_authority_receipts().len() && captured.is_none_or(|m| m.is_empty()),
            "unaccounted dispatch or sealed decision",
        )?;
        // Include even a hatch on the last tick, without inventing a decision.
        for record in world.organism_registry().iter() {
            self.0.entry(record.organism_id().raw()).or_insert_with(|| {
                let body = Body::read(world, record);
                let mut life = Life::new(tick + 1, body, true);
                if followup {
                    life.followup = Some(Period::new(tick + 1, body.position));
                }
                life
            });
        }
        Ok(())
    }
}

#[test]
fn multi_command_and_entity_blocks_are_observed_separately() -> Result<()> {
    use alife_core::{
        BodyEventDelta, Confidence, DurationTicks, ExecutedChannelEvidenceV1, Intensity, NormalizedScalar,
        PhysicalActionOutcome, WorldEntityId,
    };
    let step = ChannelCommand::new(
        MotorChannel::Locomotion,
        Id::STEP_FORWARD,
        None,
        Vec3f::ZERO,
        Intensity::new(1.)?,
        DurationTicks::new(1),
        0.,
        Confidence::new(1.)?,
        0,
    )?;
    let turn = ChannelCommand { channel: MotorChannel::Orientation, primitive: Id::TURN_LEFT, ..step.clone() };
    let commands = [step, turn];
    let mut outcome = ChannelPhysicalOutcome::new(
        MotorChannel::Locomotion,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Blocked,
            displacement: Vec3f::ZERO,
            collision_normal: None,
            target_entity: None,
            energy_cost: NormalizedScalar::new(0.04)?,
        },
    )?;
    let solo = &commands[..1];
    assert!(!forward_observation(solo, Some(&outcome), 1).blocked);
    outcome = outcome.with_execution_evidence(ExecutedChannelEvidenceV1::new(
        Id::STEP_FORWARD,
        None,
        false,
        BodyEventDelta::zero(),
    )?)?;
    let single = forward_observation(solo, Some(&outcome), 1);
    assert!(single.blocked && single.single_no_entity && !single.multi_channel && !single.with_entity);
    let joint = forward_observation(&commands, Some(&outcome), 2);
    assert!(joint.blocked && joint.multi_channel && !joint.single_no_entity && !joint.with_entity);
    outcome.physical.target_entity = Some(WorldEntityId(42));
    let entity = forward_observation(solo, Some(&outcome), 1);
    assert!(entity.blocked && entity.with_entity && !entity.single_no_entity && !entity.multi_channel);
    let both = forward_observation(&commands, Some(&outcome), 2);
    assert!(both.blocked && both.multi_channel && both.with_entity && !both.single_no_entity);
    Ok(())
}

#[test]
fn hatch_at_cut_and_death_have_distinct_observation_windows() {
    let body = Body {
        age_ticks: 0,
        hunger: 0.,
        temperature_stress: 0.,
        energy: 1.,
        health: 1.,
        sleeping: false,
        scheduled_sleep: false,
        position: Vec3f::ZERO,
        yaw: 0.,
    };
    let life = Life::new(90, body, true);
    assert!(life.hatched_during_sample);
    assert_eq!((life.resident_ticks, life.right_censored_at_tick, life.death_tick), (0, Some(90), None));
    let hatch = [(1, String::from("resident"))];
    let mut study = Study::default();
    study.0.insert(1, life);
    assert!(study.verify_windows(89, 90, &[], &hatch).is_ok());
    assert!(study.verify_windows(89, 90, &hatch, &hatch).is_err());
    assert!(study.verify_windows(89, 90, &[], &[]).is_err());
    let life = study.0.get_mut(&1).unwrap();
    life.body(90, body, Some(body), None);
    life.observe_periods(body, Some(body), None, None, true);
    assert_eq!((life.resident_ticks, life.right_censored_at_tick, life.death_tick), (1, Some(91), None));
    life.body(91, body, None, None);
    life.observe_periods(body, None, None, None, true);
    assert_eq!((life.resident_ticks, life.right_censored_at_tick, life.death_tick), (2, None, Some(92)));
    let followup = json!(life.followup);
    assert_eq!(followup["coverage"]["world_ticks"], 2);
    assert_eq!(followup["last_128"]["sealed"], 0);
    assert!(followup["last_128"]["start_tick"].is_null());
    assert!(followup["feeding"]["last_bite"].is_null());
    assert!(followup["movement"]["first_displacement"].is_null());
    assert!(study.verify_windows(89, 100, &[], &[]).is_ok());
    assert!(study.verify_windows(89, 100, &[], &hatch).is_err());
}

#[test]
fn probe_coverage_does_not_require_a_forward_candidate_or_signal_application() {
    let mut prefix = Prefix::default();
    prefix.record(&json!({"forward":null, "terrain_recall_probe":{"applied":false}}));
    prefix.record(&json!({"forward":{"support":0.5}, "terrain_recall_probe":null}));
    assert_eq!((prefix.decisions, prefix.terrain_probe_records, prefix.forward_offered), (2, 1, 1));
    assert_eq!(prefix.forward_support_positive, 1);
}
