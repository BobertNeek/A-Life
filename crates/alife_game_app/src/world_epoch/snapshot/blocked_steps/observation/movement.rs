//! World pose changes and accepted channel displacement are independent
//! measurements. A successful partial step can end in a collision.
use super::{distance, Body, ChannelCommand, ChannelPhysicalOutcome, Choice, Id, MotorChannel, Vec3f};
use serde::{Serialize, Serializer};
use std::collections::VecDeque;

const WINDOW: usize = 128;

#[derive(Clone, Copy, Serialize)]
pub(super) struct Accepted {
    pub(super) action: u32,
    pub(super) command_target: Option<u64>,
    pub(super) distance_m: f32,
}

impl Accepted {
    pub(super) fn read(request: Option<&ChannelCommand>, outcome: Option<&ChannelPhysicalOutcome>) -> Option<Self> {
        let command = request?;
        let outcome = outcome?;
        let execution = outcome.execution_evidence?;
        if command.channel != MotorChannel::Locomotion
            || outcome.channel != command.channel
            || command.primitive == Id::NO_LOCOMOTION
            || execution.primitive != command.primitive
            || execution.command_target != command.target.and_then(|target| target.entity)
            || !execution.succeeded
        {
            return None;
        }
        Some(Self {
            action: execution.primitive.raw(),
            command_target: execution.command_target.map(|e| e.raw()),
            distance_m: distance(outcome.physical.displacement, Vec3f::ZERO),
        })
    }
}

// Pre-tick world observations include gaps with no decision. The actual
// island phase includes its configured start offset.
#[derive(Default, Clone, Copy, Serialize)]
pub(super) struct Coverage {
    pub(super) world_ticks: u64,
    climate_ticks: u64,
    night_ticks: u64,
    night_spans: u64,
    physical_sleep_ticks: u64,
    scheduled_sleep_ticks: u64,
    physical_sleep_at_night_ticks: u64,
    #[serde(skip)]
    night: bool,
}

impl Coverage {
    pub(super) fn observe(&mut self, body: Body, night: Option<bool>) {
        self.world_ticks += 1;
        self.climate_ticks += u64::from(night.is_some());
        let dark = night == Some(true);
        self.night_spans += u64::from(dark && !self.night);
        self.night = dark;
        self.night_ticks += u64::from(dark);
        self.physical_sleep_ticks += u64::from(body.sleeping);
        self.scheduled_sleep_ticks += u64::from(body.scheduled_sleep);
        self.physical_sleep_at_night_ticks += u64::from(dark && body.sleeping);
    }

    fn since(self, before: Self, starts_inside_night: bool) -> Self {
        Self {
            world_ticks: self.world_ticks - before.world_ticks,
            climate_ticks: self.climate_ticks - before.climate_ticks,
            night_ticks: self.night_ticks - before.night_ticks,
            night_spans: self.night_spans - before.night_spans + u64::from(starts_inside_night),
            physical_sleep_ticks: self.physical_sleep_ticks - before.physical_sleep_ticks,
            scheduled_sleep_ticks: self.scheduled_sleep_ticks - before.scheduled_sleep_ticks,
            physical_sleep_at_night_ticks: self.physical_sleep_at_night_ticks - before.physical_sleep_at_night_ticks,
            night: self.night,
        }
    }
}

#[derive(Default, Serialize)]
struct Counts {
    sealed: u64,
    blocked_targetless_forward: u64,
    consecutive_blocked_forward: u64,
    max_consecutive_blocked_forward: u64,
    accepted_locomotion: u64,
    distance_m: f64,
    displacements: u64,
    displacements_ge_0_01_m: u64,
    consecutive_displacements: u64,
    max_consecutive_displacements: u64,
}

impl Counts {
    fn push(&mut self, blocked: bool, accepted_m: Option<f32>) {
        self.sealed += 1;
        self.blocked_targetless_forward += u64::from(blocked);
        self.consecutive_blocked_forward = if blocked { self.consecutive_blocked_forward + 1 } else { 0 };
        self.max_consecutive_blocked_forward =
            self.max_consecutive_blocked_forward.max(self.consecutive_blocked_forward);
        self.accepted_locomotion += u64::from(accepted_m.is_some());
        let m = accepted_m.unwrap_or(0.);
        self.distance_m += f64::from(m);
        self.displacements += u64::from(m > 0.);
        self.displacements_ge_0_01_m += u64::from(m >= 0.01);
        self.consecutive_displacements = if m > 0. { self.consecutive_displacements + 1 } else { 0 };
        self.max_consecutive_displacements = self.max_consecutive_displacements.max(self.consecutive_displacements);
    }
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Displacement {
    outcome_tick: u64,
    sealed_index: u64,
    action: u32,
    command_target: Option<u64>,
    distance_m: f32,
    from_initial_m: Option<f32>,
}

#[derive(Serialize)]
struct ReturnToBlock {
    outcome_tick: u64,
    ticks_since_move: u64,
    sealed_since_move: u64,
    next_sealed_decision: bool,
    intervening_displacements: u64,
    from_initial_m: Option<f32>,
}

#[derive(Serialize)]
struct Position {
    outcome_tick: u64,
    from_initial_m: Option<f32>,
}

#[derive(Default, Serialize)]
pub(super) struct Movement {
    #[serde(flatten)]
    counts: Counts,
    max_from_initial_m: f32,
    final_from_initial_m: Option<f32>,
    last_alive_from_initial_m: f32,
    world_shift_without_accepted_move_ticks: u64,
    world_shift_without_accepted_move_m: f64,
    first_displacement: Option<Displacement>,
    first_forward_step: Option<Displacement>,
    pub(super) last_displacement: Option<Displacement>,
    first_block_after_displacement: Option<ReturnToBlock>,
    next_128_after_first_displacement: Counts,
    at_128_after_first_displacement: Option<Position>,
    at_128_after_first_forward_step: Option<Position>,
}

impl Movement {
    pub(super) fn new() -> Self {
        Self { final_from_initial_m: Some(0.), ..Self::default() }
    }

    pub(super) fn sealed(&self) -> u64 {
        self.counts.sealed
    }

    pub(super) fn pose(&mut self, from_initial: Option<f32>, shift: Option<f32>, moved: bool) {
        // A terminal decision may have a channel receipt but no surviving
        // world pose. Never project a final position using that receipt.
        self.final_from_initial_m = from_initial;
        if let Some(m) = from_initial {
            self.last_alive_from_initial_m = m;
            self.max_from_initial_m = self.max_from_initial_m.max(m);
        }
        // Include gaps and missing execution evidence without attributing
        // the pose shift to the animal or to a particular outside force.
        if let Some(m) = shift.filter(|m| !moved && *m > 0.) {
            self.world_shift_without_accepted_move_ticks += 1;
            self.world_shift_without_accepted_move_m += f64::from(m);
        }
    }

    pub(super) fn seal(&mut self, outcome_tick: u64, from_initial_m: Option<f32>, choice: &Choice) {
        let accepted_m = choice.accepted.map(|a| a.distance_m);
        self.counts.push(choice.blocked, accepted_m);
        let sealed_index = self.counts.sealed;
        if let Some(first) = self.first_displacement {
            let elapsed = sealed_index - first.sealed_index;
            if elapsed <= WINDOW as u64 {
                self.next_128_after_first_displacement.push(choice.blocked, accepted_m);
                if elapsed == WINDOW as u64 {
                    self.at_128_after_first_displacement = Some(Position { outcome_tick, from_initial_m });
                }
            }
            if choice.blocked && self.first_block_after_displacement.is_none() {
                self.first_block_after_displacement = Some(ReturnToBlock {
                    outcome_tick,
                    ticks_since_move: outcome_tick - first.outcome_tick,
                    sealed_since_move: elapsed,
                    next_sealed_decision: elapsed == 1,
                    intervening_displacements: self.counts.displacements - 1,
                    from_initial_m,
                });
            }
        }
        // An Approach or Flee can be the first displacement. Also keep the
        // literal STEP_FORWARD anchor without excluding other locomotion.
        if self.first_forward_step.is_some_and(|step| sealed_index - step.sealed_index == WINDOW as u64) {
            self.at_128_after_first_forward_step = Some(Position { outcome_tick, from_initial_m });
        }
        if let Some(a) = choice.accepted.filter(|a| a.distance_m > 0.) {
            let movement = Displacement {
                outcome_tick,
                sealed_index,
                action: a.action,
                command_target: a.command_target,
                distance_m: a.distance_m,
                from_initial_m,
            };
            self.first_displacement.get_or_insert(movement);
            if a.action == Id::STEP_FORWARD.raw() {
                self.first_forward_step.get_or_insert(movement);
            }
            self.last_displacement = Some(movement);
        }
    }
}

// Retain only the last 128 choices and scalar exposure counters, never the
// patch, perception frame or body. Recompute streaks inside the clipped tail.
struct Point {
    tick: u64,
    blocked: bool,
    accepted_m: Option<f32>,
    before: Coverage,
    inside_night: bool,
}

#[derive(Default)]
pub(super) struct Tail {
    points: VecDeque<Point>,
    end: Coverage,
}

impl Tail {
    pub(super) fn push(&mut self, tick: u64, choice: &Choice, before: Coverage, after: Coverage) {
        if self.points.len() == WINDOW {
            self.points.pop_front();
        }
        self.points.push_back(Point {
            tick,
            blocked: choice.blocked,
            accepted_m: choice.accepted.map(|a| a.distance_m),
            before,
            inside_night: before.night && after.night,
        });
        self.end = after;
    }
}

impl Serialize for Tail {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Summary {
            start_tick: Option<u64>,
            end_tick: Option<u64>,
            coverage: Coverage,
            #[serde(flatten)]
            counts: Counts,
        }
        let mut counts = Counts::default();
        for point in &self.points {
            counts.push(point.blocked, point.accepted_m);
        }
        let first = self.points.front();
        Summary {
            start_tick: first.map(|p| p.tick),
            end_tick: self.points.back().map(|p| p.tick + 1),
            coverage: first.map_or_else(Coverage::default, |p| self.end.since(p.before, p.inside_night)),
            counts,
        }
        .serialize(serializer)
    }
}
