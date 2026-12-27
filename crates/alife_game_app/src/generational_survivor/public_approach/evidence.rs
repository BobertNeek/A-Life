//! Read-only accounting. A locomotion receipt moves the observer. Carrying a
//! pear, another animal moving it, or a replacement fruit cannot earn approach.
use super::{
    layout::{horizontal, offered, Opening, Station, Target},
    proof::{self, check},
    *,
};
use crate::LiveBrainTickSummary;
use alife_core::{BiochemistryState, ExperiencePatch, MotorChannel, PhysicalContactKind, SleepPhase};
use alife_world::{ActionPhase, EatFailureReason, GripTransferKind};

#[derive(Clone, Copy, Serialize)]
struct Body {
    energy: f32,
    hunger: f32,
    health: f32,
}
impl From<&BiochemistryState> for Body {
    fn from(b: &BiochemistryState) -> Self {
        Self { energy: b.body.energy, hunger: b.homeostasis.drives.hunger, health: b.body.health }
    }
}

pub(super) struct Before {
    at: Vec3f,
    yaw: f32,
    body: Body,
    loose: [bool; 2],
}

#[derive(Default, Serialize)]
struct Route {
    exposed_ticks: u64,
    offered_ticks: u64,
    approach_commands: u64,
    closing_approach_steps: u64,
    first_closing_tick: Option<u64>,
    first_targeted_closing_tick: Option<u64>,
    first_reach_tick: Option<u64>,
    first_acquisition_tick: Option<u64>,
    first_site_acquisition_tick: Option<u64>,
    first_bite_tick: Option<u64>,
    first_unavailable_tick: Option<u64>,
    toward: f64,
    away: f64,
    min_horizontal_range: Option<f32>,
    eat_attempts: u64,
    grab_attempts: u64,
}

impl Route {
    // Measure both ends of the step against the same pre-action point. An
    // initially stationary target that leaves the site closes the window.
    fn movement(&mut self, tick: u64, from: Vec3f, own_step: Vec3f, site: Vec3f, approach: bool) -> f32 {
        let end = Vec3f::new(from.x + own_step.x, from.y + own_step.y, from.z + own_step.z);
        let range = horizontal(end, site);
        let initial = horizontal(from, site);
        let gain = initial - range;
        self.min_horizontal_range = Some(self.min_horizontal_range.unwrap_or(f32::INFINITY).min(initial).min(range));
        self.toward += f64::from(gain.max(0.));
        self.away += f64::from((-gain).max(0.));
        self.approach_commands += u64::from(approach);
        if gain > 0. {
            self.first_closing_tick.get_or_insert(tick);
            self.closing_approach_steps += u64::from(approach);
            if approach {
                self.first_targeted_closing_tick.get_or_insert(tick);
            }
        }
        gain
    }
}

#[derive(Serialize)]
struct FailedEat {
    first_tick: u64,
    last_tick: u64,
    first_sequence: u64,
    last_sequence: u64,
    target: Option<WorldEntityId>,
    reason: &'static str,
}

#[derive(Default, Serialize)]
struct Life {
    start: Option<Body>,
    end: Option<Body>,
    observed_ticks: u64,
    hungry_ticks: u64,
    sleep_ticks: u64,
    sleep_bouts: u64,
    slept_after_feeding_tick: Option<u64>,
    fed_after_sleep_tick: Option<u64>,
    #[serde(skip)]
    sleeping: bool,
    sealed: u64,
    joint_commands: BTreeMap<u32, u64>,
    food: Route,
    distractor: Route,
    moving_ticks: u64,
    path_xz: f64,
    forward_xz: f64,
    lateral_xz: f64,
    first_decision: Option<Value>,
    first_motion: Option<Value>,
    final_position: Option<Vec3f>,
    acquisitions: u64,
    grab_attempts: u64,
    failed_grabs: u64,
    eat_pickups: u64,
    eat_attempts: u64,
    failed_eat_attempts: u64,
    failed_by_reason: BTreeMap<&'static str, u64>,
    failures: Vec<FailedEat>,
    preparations: u64,
    consumed_bites: u64,
    nourishing_bites: u64,
    nourishing_food_ids: BTreeSet<u64>,
    first_bite_tick: Option<u64>,
    first_nutrition_tick: Option<u64>,
    second_distinct_food_tick: Option<u64>,
    last_bite_tick: Option<u64>,
    nutrition: f64,
    bite_interval_energy_change: f64,
    bite_interval_hunger_relief: f64,
}

impl Life {
    fn reconciles(&self, totals: &super::super::IndividualSurvival) -> bool {
        let mut by_reason = BTreeMap::new();
        let (mut last_tick, mut last_sequence) = (0, 0);
        for run in &self.failures {
            if run.first_tick <= last_tick
                || run.first_sequence <= last_sequence
                || run.last_tick < run.first_tick
                || run.last_sequence < run.first_sequence
                || run.last_tick - run.first_tick != run.last_sequence - run.first_sequence
                || run.last_sequence > self.sealed
            {
                return false;
            }
            *by_reason.entry(run.reason).or_insert(0u64) += run.last_tick - run.first_tick + 1;
            (last_tick, last_sequence) = (run.last_tick, run.last_sequence);
        }
        by_reason == self.failed_by_reason
            && by_reason.len() == totals.eat_failure_counts.len()
            && by_reason.iter().all(|(&k, n)| totals.eat_failure_counts.get(k) == Some(n))
            && by_reason.values().sum::<u64>() == self.failed_eat_attempts
            && totals.failed_eat_attempts == self.failed_eat_attempts
            && totals.eat_pickups == self.eat_pickups
            && totals.meals == self.consumed_bites
            && totals.first_meal_tick == self.first_bite_tick
            && totals.last_meal_tick == self.last_bite_tick
            && self.failed_eat_attempts + self.preparations + self.consumed_bites == self.eat_attempts
    }

    fn failure(&mut self, tick: u64, sequence: u64, target: Option<WorldEntityId>, reason: EatFailureReason) {
        let reason = reason.as_str();
        self.failed_eat_attempts += 1;
        *self.failed_by_reason.entry(reason).or_default() += 1;
        if let Some(run) = self.failures.last_mut().filter(|r| {
            r.target == target && r.reason == reason && r.last_tick + 1 == tick && r.last_sequence + 1 == sequence
        }) {
            run.last_tick = tick;
            run.last_sequence = sequence;
        } else {
            self.failures.push(FailedEat {
                first_tick: tick,
                last_tick: tick,
                first_sequence: sequence,
                last_sequence: sequence,
                target,
                reason,
            });
        }
    }

    fn bite(&mut self, tick: u64, target: WorldEntityId, nutrition: f32, change: f32, relief: f32) {
        self.consumed_bites += 1;
        self.first_bite_tick.get_or_insert(tick);
        self.last_bite_tick = Some(tick);
        self.nutrition += f64::from(nutrition);
        self.bite_interval_energy_change += f64::from(change);
        self.bite_interval_hunger_relief += f64::from(relief);
        if nutrition > 0. {
            self.nourishing_bites += 1;
            self.first_nutrition_tick.get_or_insert(tick);
            self.nourishing_food_ids.insert(target.raw());
            if self.nourishing_food_ids.len() >= 2 {
                self.second_distinct_food_tick.get_or_insert(tick);
            }
            if self.slept_after_feeding_tick.is_some_and(|s| s < tick) {
                self.fed_after_sleep_tick.get_or_insert(tick);
            }
        }
    }

    fn interval(&mut self, tick: u64, start: Body, end: Body, sleeping: bool) {
        self.start.get_or_insert(start);
        self.end = Some(end);
        self.observed_ticks += 1;
        self.hungry_ticks += u64::from(start.hunger > 0.15);
        self.sleep_ticks += u64::from(sleeping);
        self.sleep_bouts += u64::from(sleeping && !self.sleeping);
        if sleeping && self.first_nutrition_tick.is_some_and(|t| t < tick) {
            self.slept_after_feeding_tick.get_or_insert(tick);
        }
        self.sleeping = sleeping;
    }

    fn action(
        &mut self,
        row: &LiveBrainTickSummary,
        patch: &ExperiencePatch,
        start: &Before,
        station: Option<&Station>,
        events: &mut Vec<Value>,
    ) -> Result<()> {
        let id = row.organism_id.raw();
        let tick = patch.outcome().outcome_tick.raw();
        let seq = patch.header().sequence_id.raw();
        self.sealed += 1;
        check(seq == self.sealed, "Gap or duplicate in this life's sealed history")?;
        let motor = row.motor_execution.as_ref().ok_or("Missing motor trace")?;
        let joint = patch.outcome().joint.as_ref().ok_or("Missing sealed joint outcome")?;
        if seq == 1 {
            let frame = patch.pre_action().perception();
            let cues = if let Some(s) = station {
                check(tick == 1 && frame.body() == s.observer, "First neural decision used a stale starting pose")?;
                for goal in [s.food, s.distractor] {
                    check(
                        frame
                            .candidates()
                            .iter()
                            .filter(|c| c.target.entity == Some(goal.id))
                            .all(|c| c.target.position == Some(goal.position)),
                        "First neural decision used a stale target position",
                    )?;
                }
                let profile = PROFILES.iter().position(|&p| p == frame.sensor_profile()).ok_or("Wrong ABI")?;
                let pair = layout::pair_slots(
                    frame.grounded_object_slots(),
                    frame.candidates(),
                    s.slots_v1_v3[profile],
                    [s.food.id, s.distractor.id],
                )
                .ok_or("Real first decision lacks motionless, legible alternatives")?;
                Some(pair.map(|s| {
                    json!({"slot":s.slot_index,"bearing":s.bearing,"distance":s.distance,
                    "confidence":s.confidence.raw(),"chemical":s.chemical})
                }))
            } else {
                None
            };
            let commands: Vec<_> =
                motor.requested_channels.iter().map(|c| (c.primitive.raw(), c.target.and_then(|t| t.entity))).collect();
            self.first_decision = Some(json!({"tick":tick,"base":frame.base_digest(),"frame":frame.frame_digest(),
                "commands":commands,"pair_cues":cues}));
        }
        let locomotion = motor.channel_receipts.iter().find(|r| r.command.channel == MotorChannel::Locomotion);
        let displacement = locomotion.map_or(Vec3f::ZERO, |c| c.physical.displacement);
        let length = horizontal(displacement, Vec3f::ZERO);
        if length > 0. {
            self.moving_ticks += 1;
            self.path_xz += f64::from(length);
            let (sin, cos) = start.yaw.sin_cos();
            self.forward_xz += f64::from(displacement.x * cos + displacement.z * sin);
            self.lateral_xz += f64::from(displacement.z * cos - displacement.x * sin);
            if self.first_motion.is_none() {
                let c = &locomotion.ok_or("Missing displacement source")?.command;
                self.first_motion = Some(json!({"tick":tick,"seq":seq,"position":start.at,"yaw":start.yaw,
                    "primitive":c.primitive.raw(),"target":c.target.and_then(|t|t.entity),"direction":c.direction,
                    "displacement":displacement}));
            }
        }
        if let Some(s) = station {
            let candidates = patch.pre_action().perception().candidates();
            for (i, (route, goal)) in
                [(&mut self.food, s.food), (&mut self.distractor, s.distractor)].into_iter().enumerate()
            {
                let visible = offered(candidates, goal.id);
                if !start.loose[i] || route.first_unavailable_tick.is_some() {
                    continue;
                }
                route.exposed_ticks += 1;
                route.offered_ticks += u64::from(visible);
                let approach = locomotion.is_some_and(|r| {
                    r.command.primitive == Action::APPROACH && r.command.target.and_then(|t| t.entity) == Some(goal.id)
                });
                route.movement(tick, start.at, displacement, goal.position, approach);
            }
        }

        for r in &motor.channel_receipts {
            let command = &r.command;
            let target = command.target.and_then(|t| t.entity);
            *self.joint_commands.entry(command.primitive.raw()).or_default() += 1;
            if command.primitive == Action::GRAB {
                self.grab_attempts += 1;
                self.failed_grabs += u64::from(r.phase == ActionPhase::Attempt);
            }
            if let Some(s) = station {
                for (goal, route) in [(s.food, &mut self.food), (s.distractor, &mut self.distractor)] {
                    if target == Some(goal.id) {
                        route.eat_attempts += u64::from(command.primitive == Action::EAT);
                        route.grab_attempts += u64::from(command.primitive == Action::GRAB);
                    }
                }
            }
            for g in r.grip_transfers.iter().filter(|g| g.kind == GripTransferKind::Acquired) {
                check(g.new_owner == Some(row.organism_id), "Pickup owner mismatch")?;
                self.acquisitions += 1;
                self.eat_pickups += u64::from(command.primitive == Action::EAT);
                if let Some(s) = station {
                    for (goal, route) in [(s.food, &mut self.food), (s.distractor, &mut self.distractor)] {
                        if goal.id == g.object {
                            route.first_acquisition_tick.get_or_insert(tick);
                            if g.previous_owner.is_none()
                                && g.previous_position == goal.position
                                && route.first_unavailable_tick.is_none()
                            {
                                route.first_reach_tick.get_or_insert(tick);
                                route.first_site_acquisition_tick.get_or_insert(tick);
                            }
                        }
                    }
                }
                events.push(json!({"kind":"acquired","id":id,"tick":tick,"seq":seq,"object":g.object,
                    "primitive":command.primitive.raw(),"from":g.previous_position,"to":g.new_position,
                    "previous_owner":g.previous_owner,"observer":start.at,"step":displacement}));
            }
            if command.primitive != Action::EAT {
                continue;
            }
            self.eat_attempts += 1;
            let executed = joint
                .channel_outcomes
                .iter()
                .find(|c| c.channel == command.channel)
                .and_then(|ch| ch.execution_evidence.as_ref())
                .ok_or("Missing sealed EAT evidence")?;
            match r.phase {
                ActionPhase::Attempt => {
                    check(
                        !executed.succeeded && r.physical.contact != PhysicalContactKind::Consumed,
                        "Ambiguous failed EAT",
                    )?;
                    self.failure(tick, seq, target, r.eat_failure.unwrap_or(EatFailureReason::Other));
                }
                ActionPhase::Preparation => {
                    self.preparations += 1;
                    events.push(json!({"kind":"preparation","id":id,"tick":tick,"seq":seq,"object":target}));
                }
                ActionPhase::Completed => {
                    let food = target.ok_or("Missing bite target")?;
                    check(
                        executed.succeeded
                            && r.physical.contact == PhysicalContactKind::Consumed
                            && r.physical.target_entity == Some(food),
                        "Completed EAT lacks verified consumption",
                    )?;
                    let m = patch.outcome().measured_physiology.as_ref().ok_or("Missing bite physiology")?;
                    let before = Body::from(&m.before);
                    let after = Body::from(&m.after);
                    let relief = before.hunger - after.hunger;
                    let change = after.energy - before.energy;
                    let nutrition = executed.body_inputs.nutrition;
                    self.bite(tick, food, nutrition, change, relief);
                    if station.is_some_and(|s| s.food.id == food) {
                        self.food.first_bite_tick.get_or_insert(tick);
                    }
                    events.push(json!({"kind":"bite","id":id,"tick":tick,"seq":seq,"object":food,
                        "nutrition":nutrition,"energy_input":executed.body_inputs.energy,
                        "before":before,"after":after,"energy_change":change,"hunger_relief":relief,
                        "representative":row.selected_action_id.map(|a|a.raw()),"step":displacement,
                        "last_bite":r.grip_transfers.iter().any(|g|g.object==food && g.kind==GripTransferKind::Consumed)}));
                }
            }
        }
        Ok(())
    }
}

fn available(world: &HeadlessWorld, target: Target) -> bool {
    world.entity(target.id).is_some_and(|o| {
        o.position == target.position
            && !o.consumed
            && o.carried_by.is_none()
            && (o.kind != WorldObjectKind::Food || is_edible_food(world, o))
    })
}

pub(super) struct Audit {
    stations: BTreeMap<u64, Station>,
    lives: BTreeMap<u64, Life>,
    events: Vec<Value>,
    profile: SensorProfile,
    history: blake3::Hasher,
    behavior: blake3::Hasher,
    throttle_levels: BTreeMap<u8, u64>,
    commits: u64,
    terminal_rows: u64,
}

impl Audit {
    pub fn new(opening: &Opening, profile: SensorProfile) -> Self {
        let mut history = blake3::Hasher::new();
        history.update(SCHEMA.as_bytes()).update(opening.geometry_blake3.as_bytes());
        Self {
            stations: opening.stations.iter().cloned().map(|s| (s.id.raw(), s)).collect(),
            lives: opening.stations.iter().map(|s| (s.id.raw(), Life::default())).collect(),
            profile,
            history,
            behavior: blake3::Hasher::new(),
            throttle_levels: BTreeMap::new(),
            events: vec![],
            commits: 0,
            terminal_rows: 0,
        }
    }

    pub fn before(&self, world: &HeadlessWorld) -> Result<BTreeMap<u64, Before>> {
        let mut frame = BTreeMap::new();
        for record in world.organism_registry().iter().filter(|r| r.lifecycle().is_alive()) {
            let id = record.organism_id().raw();
            let body = world.entity(record.world_entity_id()).ok_or("Missing live body")?;
            let loose = self
                .stations
                .get(&id)
                .map_or([false; 2], |s| [available(world, s.food), available(world, s.distractor)]);
            frame.insert(
                id,
                Before { at: body.position, yaw: body.body_yaw, loose, body: Body::from(record.biochemistry()) },
            );
        }
        Ok(frame)
    }

    pub fn observe(
        &mut self,
        rt: &GpuLiveBrainRuntime,
        rows: &[LiveBrainTickSummary],
        mut before: BTreeMap<u64, Before>,
        tick: u64,
    ) -> Result<()> {
        let world = rt.live_world();
        let patches = proof::current(rt, rows, tick, self.profile, &mut self.history, &mut self.behavior)?;
        for dispatch in rt.last_throttle_decisions() {
            *self.throttle_levels.entry(dispatch.level.raw()).or_default() += 1;
        }
        self.commits += patches.len() as u64;
        self.terminal_rows += rt.epoch_final_ticks.len() as u64;
        for row in rows {
            let oid = row.organism_id;
            let id = oid.raw();
            let start = before.remove(&id).ok_or("Duplicate or unadmitted summary")?;
            let life = self.lives.get_mut(&id).ok_or("Missing life history")?;
            let station = self.stations.get(&id);
            if let Some(p) = patches.get(&id) {
                life.action(row, p, &start, station, &mut self.events)?;
            } else if tick == 1 {
                return Err("No opening decision".into());
            }
            if let Some(record) = world.organism_registry().get(oid).filter(|r| r.lifecycle().is_alive()) {
                let body = world.entity(record.world_entity_id()).ok_or("Missing post-action body")?;
                life.final_position = Some(body.position);
                life.interval(
                    tick,
                    start.body,
                    record.biochemistry().into(),
                    record.sleep_phase() != SleepPhase::Awake || record.biochemistry().body.sleeping,
                );
                if let Some(s) = station {
                    for (t, route) in [(s.food, &mut life.food), (s.distractor, &mut life.distractor)] {
                        if !available(world, t) {
                            route.first_unavailable_tick.get_or_insert(tick);
                        }
                        if route.first_unavailable_tick.is_none()
                            && world.can_acquire_with_grab(oid, t.id)
                            && (t.id != s.food.id || world.safe_food_eat_is_available(oid, t.id))
                        {
                            route.first_reach_tick.get_or_insert(tick);
                        }
                    }
                }
            } else {
                let bio = rt.foundation_terminal_biology(oid).ok_or("Missing terminal biology")?;
                check(
                    bio.tick.raw() == tick && rt.archive_retirement_receipt(oid).is_some(),
                    "Unarchived or mistimed death",
                )?;
                let last =
                    rt.epoch_final_ticks.iter().find(|t| t.summary.organism_id == oid).ok_or("Missing terminal row")?;
                life.interval(
                    tick,
                    start.body,
                    (&bio).into(),
                    last.sleep.phase != SleepPhase::Awake || bio.body.sleeping,
                );
                life.final_position = None;
                self.events.push(json!({"kind":"death","id":id,"tick":tick,"sealed":row.patch_sealed,"body":life.end}));
            }
        }
        check(before.is_empty(), "Live subject missing from the progressed tick")?;
        for r in world.organism_registry().iter().filter(|r| r.birth_tick().raw() == tick) {
            let id = r.organism_id().raw();
            check(self.lives.insert(id, Life::default()).is_none(), "Duplicate hatch")?;
            self.events.push(json!({"kind":"hatch","id":id,"tick":tick,"lineage":r.genome().lineage_id.0}));
        }
        Ok(())
    }

    pub fn close(
        self,
        rt: &mut GpuLiveBrainRuntime,
        tracker: &CohortTracker,
        ticks: u64,
    ) -> Result<(Value, Vec<Value>, Value)> {
        check(
            rt.persistence_idle_for_shutdown()
                && !rt.persistence_failed_for_shutdown()
                && tracker.runtime_errors.is_empty()
                && rt.sealed_patch_count() as u64 == self.commits,
            "Unclosed publication or inconsistent patch count",
        )?;
        let mut founders = vec![];
        let mut offspring = vec![];
        let mut private = vec![];
        let mut survivors = vec![];
        for (&raw, life) in &self.lives {
            let id = OrganismId(raw);
            let bio = tracker.organisms.get(&raw).ok_or("Missing lifetime")?;
            let counts = tracker.individuals.get(&raw).ok_or("Missing feeding counts")?;
            let alive = bio.death_tick.is_none();
            check(
                life.observed_ticks == bio.death_tick.unwrap_or(ticks) - bio.birth_tick
                    && life.reconciles(counts)
                    && !counts.premature_reproductive_drive
                    && rt.retained_learning_recovery(id).is_none(),
                "Lifetime, feeding or development accounting mismatch",
            )?;
            if alive {
                survivors.push(id);
                let inventory = rt.qualia_private_inventory(id)?;
                check(
                    inventory["pending_eligibility"] == false
                        && inventory["has_retained_sampler"] == false
                        && inventory["next_sequence"] == life.sealed + 1,
                    "Unclosed pending state or sequence history",
                )?;
                private.push(inventory);
            }
            let mut record = serde_json::to_value(life)?;
            record["id"] = json!(raw);
            record["birth_tick"] = json!(bio.birth_tick);
            record["death_tick"] = json!(bio.death_tick);
            record["alive"] = json!(alive);
            record["right_censored"] = json!(alive);
            record["death_cause"] = json!(bio.cause_of_death.map(|c| format!("{c:?}")));
            record["matured"] = json!(bio.matured_adult);
            if self.stations.contains_key(&raw) {
                founders.push(record)
            } else {
                offspring.push(record)
            }
        }
        check(
            founders.len() == 4
                && self.lives.len() == tracker.organisms.len()
                && survivors == rt.resident_organism_ids()
                && self.terminal_rows as usize + survivors.len() == self.lives.len()
                && self.lives.values().map(|l| l.sealed).sum::<u64>() == self.commits,
            "Population or terminal histories do not reconcile",
        )?;
        let closure = json!({
            "final_world":rt.live_world().canonical_signature_digest()?, "live_inventory":private,
            "final_climate":rt.live_world().island_climate(),
            "sealed":self.commits, "learning_receipts":self.commits,"history_blake3":self.history.finalize().to_hex().to_string(),
            "behavior_blake3":self.behavior.finalize().to_hex().to_string(),"throttle_levels":self.throttle_levels,
            "terminal_rows":self.terminal_rows,"extinct_at_tick":tracker.extinct_at_tick,
            "conceptions":tracker.conceptions, "eggs_laid":tracker.eggs_laid,"eggs_hatched":tracker.eggs_hatched,
            "eggs_pending":rt.live_world().island_dressing_state().map_or(0,|d|d.eggs.len()),
            "offspring":offspring,"pending_eligibility":0,"pending_publication":false,
        });
        Ok((Value::Array(founders), self.events, closure))
    }
}

#[test]
fn motion_toward_a_site_is_distinct_from_command_and_pickup() {
    let from = Vec3f::new(0., 0., 0.);
    let site = Vec3f::new(3., 0., 0.);
    let mut path = Route::default();
    assert_eq!(path.movement(1, from, Vec3f::ZERO, site, true), 0.);
    assert_eq!(path.first_closing_tick, None);
    path.movement(2, from, Vec3f::new(-0.5, 0., 0.), site, false);
    assert_eq!(path.first_closing_tick, None);
    assert_eq!(path.min_horizontal_range, Some(3.));
    path.movement(3, from, Vec3f::new(0.5, 0., 0.), site, false);
    assert_eq!(path.first_closing_tick, Some(3));
    assert_eq!(path.closing_approach_steps, 0);
    assert_eq!(path.first_targeted_closing_tick, None);
    path.movement(4, from, Vec3f::new(1., 0., 0.), site, true);
    assert_eq!(path.first_targeted_closing_tick, Some(4));
    assert_eq!((path.toward, path.away), (1.5, 0.5));
    assert_eq!((path.approach_commands, path.closing_approach_steps), (2, 1));
    assert_eq!((path.first_acquisition_tick, path.first_reach_tick), (None, None));
}

#[test]
fn failed_attempt_runs_keep_gaps_targets_and_causes() {
    let mut life = Life::default();
    for (t, seq, target) in [(1, 1, 5), (2, 2, 5), (4, 3, 5), (5, 4, 6)] {
        life.failure(t, seq, Some(WorldEntityId(target)), EatFailureReason::FoodOutOfReach);
    }
    life.failure(6, 5, Some(WorldEntityId(6)), EatFailureReason::TargetConsumed);
    assert_eq!(life.failures.len(), 4);
    assert_eq!(life.failures[0].last_tick, 2);
    assert_eq!(life.failed_eat_attempts, 5);
    assert_eq!(life.failures.iter().map(|r| r.last_tick - r.first_tick + 1).sum::<u64>(), 5);
    assert_eq!(life.failed_by_reason[EatFailureReason::FoodOutOfReach.as_str()], 4);
    assert_eq!(life.consumed_bites, 0);
    life.sealed = 5;
    life.eat_attempts = 5;
    let totals = super::super::IndividualSurvival {
        failed_eat_attempts: 5,
        eat_failure_counts: life.failed_by_reason.iter().map(|(k, &n)| ((*k).to_owned(), n)).collect(),
        ..Default::default()
    };
    assert!(life.reconciles(&totals));
    life.failures[0].last_sequence = 1;
    assert!(!life.reconciles(&totals));
    life.failures[0].last_sequence = 2;
    life.failures[1].first_tick = 2;
    assert!(!life.reconciles(&totals));
}

#[test]
fn repeated_feeding_requires_a_second_nourishing_object_in_the_same_life() {
    let mut a = Life::default();
    let mut b = Life::default();
    let body = Body { energy: 0.6, hunger: 0.5, health: 1. };
    a.bite(1, WorldEntityId(5), 0.125, 0.0625, 0.125);
    a.bite(2, WorldEntityId(5), 0.125, 0.0625, 0.125);
    a.interval(3, body, body, true);
    b.bite(4, WorldEntityId(6), 0.25, 0.125, 0.125);
    a.bite(5, WorldEntityId(7), 0., -0.0625, -0.125);
    assert_eq!((a.second_distinct_food_tick, a.fed_after_sleep_tick, b.fed_after_sleep_tick), (None, None, None));
    a.bite(6, WorldEntityId(8), 0.25, 0.125, 0.125);
    assert_eq!(a.second_distinct_food_tick, Some(6));
    assert_eq!(a.fed_after_sleep_tick, Some(6));
    assert_eq!((a.consumed_bites, a.nourishing_bites), (4, 3));
    assert_eq!((a.nutrition, a.bite_interval_energy_change, a.bite_interval_hunger_relief), (0.5, 0.1875, 0.25));
}
