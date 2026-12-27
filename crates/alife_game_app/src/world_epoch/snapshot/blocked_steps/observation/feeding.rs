//! Temporal associations only. Nutrition and damage belong to a matched
//! ingestion channel. Energy and hunger are measured over the joint action.
use super::{
    movement::{Accepted, Displacement},
    ActionPhase, BTreeMap, ChannelPhysicalOutcome, ExperiencePatch, FoodStage, FoodVariety, Id, PhysicalContactKind,
};
use alife_core::ActionCandidate;
use alife_world::{EatFailureReason, HeadlessMotorChannelReceipt, IslandFood, WorldObject};
use serde::Serialize;

// Ephemeral pre-action labels. Negative taste, physical damage and low
// nutrition are separate observations and need not coincide.
#[derive(Clone, Copy, Serialize)]
pub(super) struct Food {
    pub(super) id: u64,
    pub(super) variety: Option<FoodVariety>,
    pub(super) stage: Option<FoodStage>,
    pub(super) signed_taste: f32,
    pub(super) hazard_pain: f32,
    pub(super) carried_by: Option<u64>,
}

impl Food {
    pub(super) fn read(o: &WorldObject, stock: Option<IslandFood>) -> Self {
        Self {
            id: o.id.raw(),
            variety: stock.map(|f| f.visible_variety()),
            stage: stock.map(|f| f.stage),
            signed_taste: o.grounded_physical.chemical[2],
            hazard_pain: o.hazard_pain,
            carried_by: o.carried_by.map(|id| id.raw()),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Attempt {
    phase: &'static str,
    failure: Option<EatFailureReason>,
    target: Option<u64>,
    target_offered: bool,
    consumed: bool,
    physical_target: Option<u64>,
    food_before: Option<Food>,
    nutrition_input: Option<f32>,
    damage_input: Option<f32>,
}

impl Attempt {
    pub(super) fn read(
        receipt: &HeadlessMotorChannelReceipt,
        outcomes: &[ChannelPhysicalOutcome],
        candidates: &[ActionCandidate],
        food: &[Food],
    ) -> Self {
        let target = receipt.command.target.and_then(|t| t.entity);
        let physical = receipt.physical.target_entity;
        let consumed = receipt.command.primitive == Id::EAT
            && receipt.phase == ActionPhase::Completed
            && receipt.physical.contact == PhysicalContactKind::Consumed;
        // Never borrow a different channel's nourishment or treat a grasp,
        // a failed attempt or an unidentified receipt as a measured dose.
        let matched = outcomes.iter().find_map(|c| {
            let e = c.execution_evidence?;
            (consumed
                && target.is_some()
                && physical == target
                && c.channel == receipt.command.channel
                && c.physical == receipt.physical
                && e.primitive == Id::EAT
                && e.command_target == target
                && e.succeeded)
                .then_some(e.body_inputs)
        });
        Self {
            phase: match receipt.phase {
                ActionPhase::Attempt => "attempt",
                ActionPhase::Preparation => "preparation",
                ActionPhase::Completed => "completed",
            },
            failure: receipt.eat_failure,
            target: target.map(|id| id.raw()),
            target_offered: target.is_some()
                && candidates.iter().any(|c| c.action_id == Id::EAT && c.target.entity == target),
            consumed,
            physical_target: physical.map(|id| id.raw()),
            food_before: (if consumed { physical } else { target })
                .and_then(|id| food.iter().find(|f| f.id == id.raw()).copied()),
            nutrition_input: matched.map(|b| b.nutrition),
            damage_input: matched.map(|b| b.damage),
        }
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub(super) struct Intake {
    pub(super) offers: usize,
    pub(super) first_offered_target: Option<u64>,
    pub(super) attempt: Option<Attempt>,
    pub(super) sealed_hunger_before: f32,
    pub(super) measured_hunger_before: Option<f32>,
    pub(super) measured_hunger_after: Option<f32>,
    pub(super) joint_energy_delta: Option<f32>,
    pub(super) joint_hunger_delta: Option<f32>,
}

impl Intake {
    pub(super) fn read(
        patch: &ExperiencePatch,
        eat: Option<&HeadlessMotorChannelReceipt>,
        outcomes: &[ChannelPhysicalOutcome],
        food: &[Food],
    ) -> Self {
        let frame = patch.pre_action().perception();
        let candidates = frame.candidates();
        let offers = candidates.iter().filter(|c| c.action_id == Id::EAT);
        let biology = patch.outcome().measured_physiology.as_ref();
        Self {
            first_offered_target: offers.clone().next().and_then(|c| c.target.entity).map(|id| id.raw()),
            offers: offers.count(),
            attempt: eat.map(|r| Attempt::read(r, outcomes, candidates, food)),
            sealed_hunger_before: frame.homeostasis().drives.hunger,
            measured_hunger_before: biology.map(|b| b.before.homeostasis.drives.hunger),
            measured_hunger_after: biology.map(|b| b.after.homeostasis.drives.hunger),
            joint_energy_delta: biology.map(|b| b.after.body.energy - b.before.body.energy),
            joint_hunger_delta: biology.map(|b| b.after.homeostasis.drives.hunger - b.before.homeostasis.drives.hunger),
        }
    }
}

#[derive(Default, Serialize)]
struct Counts {
    offered_frames: u64,
    attempts: u64,
    bites: u64,
    missing_matched_dose: u64,
    positive_nutrition: u64,
    energy_gain: u64,
    hunger_relief: u64,
    all_three: u64,
    negative_taste: u64,
    ingestion_damage: u64,
    after_observed_hunger_rise: u64,
    different_target_from_previous_bite: u64,
}

impl Counts {
    fn observe(&mut self, input: &Intake, previous: Option<PreviousBite>) {
        self.offered_frames += u64::from(input.offers > 0);
        let Some(attempt) = input.attempt else { return };
        self.attempts += 1;
        if !attempt.consumed {
            return;
        }
        self.bites += 1;
        let positive = attempt.nutrition_input.is_some_and(|n| n > 0.);
        let gain = input.joint_energy_delta.is_some_and(|d| d > 0.);
        let relief = input.joint_hunger_delta.is_some_and(|d| d < 0.);
        self.missing_matched_dose += u64::from(attempt.nutrition_input.is_none());
        self.positive_nutrition += u64::from(positive);
        self.energy_gain += u64::from(gain);
        self.hunger_relief += u64::from(relief);
        self.all_three += u64::from(positive && gain && relief);
        self.negative_taste += u64::from(attempt.food_before.is_some_and(|f| f.signed_taste < 0.));
        self.ingestion_damage += u64::from(attempt.damage_input.is_some_and(|d| d > 0.));
        self.after_observed_hunger_rise +=
            u64::from(previous.is_some_and(|p| p.first_hunger_rise_decision_tick.is_some()));
        self.different_target_from_previous_bite +=
            u64::from(previous.and_then(|p| p.target).zip(attempt.physical_target).is_some_and(|(a, b)| a != b));
    }
}

// The restored runtime does not expose the last pre-sample meal. Leave it
// unknown until a physical bite is observed. Preserve this across the cut.
#[derive(Clone, Copy, Serialize)]
struct PreviousBite {
    outcome_tick: u64,
    target: Option<u64>,
    // Retain the preceding bite's measured consequences even if the full
    // event falls outside the fixed set of milestones.
    nutrition_input: Option<f32>,
    damage_input: Option<f32>,
    signed_taste: Option<f32>,
    joint_energy_delta: Option<f32>,
    joint_hunger_delta: Option<f32>,
    measured_hunger_after: Option<f32>,
    ticks_since_bite: u64,
    first_hunger_rise_decision_tick: Option<u64>,
    peak_sealed_hunger_since: Option<f32>,
}

#[derive(Serialize)]
struct Event {
    decision_tick: u64,
    #[serde(flatten)]
    intake: Intake,
    earlier_displacement: Option<Displacement>,
    simultaneous_displacement: Option<Accepted>,
    previous_bite: Option<PreviousBite>,
}

// Keys are outcome ticks like Life.first_consumed. Overlapping firsts share
// one record. At most one non-milestone record (the latest bite) survives.
#[derive(Default, Serialize)]
pub(super) struct Feeding {
    all: Counts,
    after_first_displacement: Counts,
    bites_on_first_displacement: u64,
    first_offer_tick: Option<u64>,
    first_attempt_tick: Option<u64>,
    first_bite_tick: Option<u64>,
    first_negative_taste_tick: Option<u64>,
    first_ingestion_damage_tick: Option<u64>,
    first_offer_after_move_tick: Option<u64>,
    first_attempt_after_move_tick: Option<u64>,
    first_bite_after_move_tick: Option<u64>,
    next_bite_after_move_tick: Option<u64>,
    first_positive_nutrition_after_move_tick: Option<u64>,
    first_all_three_after_move_tick: Option<u64>,
    next_all_three_after_move_tick: Option<u64>,
    first_bite_after_hunger_rise_tick: Option<u64>,
    first_bite_after_move_and_hunger_rise_tick: Option<u64>,
    last_bite: Option<PreviousBite>,
    last_sealed_outcome_tick: Option<u64>,
    last_sealed_hunger_before: Option<f32>,
    last_measured_hunger_after: Option<f32>,
    events_by_outcome_tick: BTreeMap<u64, Event>,
    #[serde(skip)]
    replaceable_last: Option<u64>,
}

impl Feeding {
    pub(super) fn totals(&self) -> (u64, u64, u64) {
        (self.all.offered_frames, self.all.attempts, self.all.bites)
    }

    pub(super) fn continuation(&self) -> Self {
        Self { last_bite: self.last_bite, ..Self::default() }
    }

    pub(super) fn observe(
        &mut self,
        tick: u64,
        input: Option<&Intake>,
        earlier: Option<Displacement>,
        own: Option<Accepted>,
    ) {
        if let Some(last) = &mut self.last_bite {
            last.ticks_since_bite = tick - last.outcome_tick;
        }
        let Some(input) = input else { return };
        self.last_sealed_outcome_tick = Some(tick);
        self.last_sealed_hunger_before = Some(input.sealed_hunger_before);
        self.last_measured_hunger_after = input.measured_hunger_after;
        if let Some(last) = &mut self.last_bite {
            let h = input.sealed_hunger_before;
            last.peak_sealed_hunger_since = Some(last.peak_sealed_hunger_since.map_or(h, |peak| peak.max(h)));
            if last.measured_hunger_after.is_some_and(|after| h > after) {
                last.first_hunger_rise_decision_tick.get_or_insert(tick - 1);
            }
        }
        if input.offers == 0 && input.attempt.is_none() {
            return;
        }
        let bite = input.attempt.filter(|a| a.consumed);
        self.all.observe(input, self.last_bite);
        let after = earlier.is_some();
        if after {
            self.after_first_displacement.observe(input, self.last_bite);
        } else if own.is_some() && bite.is_some() {
            self.bites_on_first_displacement += 1;
        }
        let rise = self.last_bite.is_some_and(|p| p.first_hunger_rise_decision_tick.is_some());
        // A simultaneous bite can be neither the first meal nor a later one
        // after movement. Keep that single event at the first movement tick.
        let mut keep = !after && own.is_some() && bite.is_some();
        let mut first = |slot: &mut Option<u64>, event: bool| {
            if event && slot.is_none() {
                *slot = Some(tick);
                keep = true;
            }
        };
        first(&mut self.first_offer_tick, input.offers > 0);
        first(&mut self.first_attempt_tick, input.attempt.is_some());
        first(&mut self.first_bite_tick, bite.is_some());
        first(&mut self.first_negative_taste_tick, self.all.negative_taste > 0);
        first(&mut self.first_ingestion_damage_tick, self.all.ingestion_damage > 0);
        first(&mut self.first_offer_after_move_tick, after && input.offers > 0);
        first(&mut self.first_attempt_after_move_tick, after && input.attempt.is_some());
        first(&mut self.first_bite_after_move_tick, after && bite.is_some());
        first(&mut self.next_bite_after_move_tick, self.after_first_displacement.bites == 2);
        first(&mut self.first_positive_nutrition_after_move_tick, self.after_first_displacement.positive_nutrition > 0);
        first(&mut self.first_all_three_after_move_tick, self.after_first_displacement.all_three > 0);
        first(&mut self.next_all_three_after_move_tick, self.after_first_displacement.all_three == 2);
        first(&mut self.first_bite_after_hunger_rise_tick, rise && bite.is_some());
        first(&mut self.first_bite_after_move_and_hunger_rise_tick, after && rise && bite.is_some());
        if keep || bite.is_some() {
            self.events_by_outcome_tick.insert(
                tick,
                Event {
                    decision_tick: tick - 1,
                    intake: *input,
                    earlier_displacement: earlier,
                    simultaneous_displacement: own,
                    previous_bite: self.last_bite,
                },
            );
        }
        if let Some(bite) = bite {
            if let Some(old) = self.replaceable_last.take() {
                self.events_by_outcome_tick.remove(&old);
            }
            self.replaceable_last = (!keep).then_some(tick);
            self.last_bite = Some(PreviousBite {
                outcome_tick: tick,
                target: bite.physical_target,
                nutrition_input: bite.nutrition_input,
                damage_input: bite.damage_input,
                signed_taste: bite.food_before.map(|f| f.signed_taste),
                joint_energy_delta: input.joint_energy_delta,
                joint_hunger_delta: input.joint_hunger_delta,
                measured_hunger_after: input.measured_hunger_after,
                ticks_since_bite: 0,
                first_hunger_rise_decision_tick: None,
                peak_sealed_hunger_since: None,
            });
        }
    }
}
