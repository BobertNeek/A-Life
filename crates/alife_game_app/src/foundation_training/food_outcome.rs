//! Exact-target measured food evidence for care acceptance, never a reward bonus.
use alife_core::{
    ExperiencePatch, MotorChannel, OrganismId, PhysicalContactKind, Tick, WorldEntityId,
};

/// Observed events within this probe. Care completion uses nourished meals;
/// this record never supplies curriculum reward.
/// A successful explicit-Grab probe can stop before any meal is observed.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodOutcome {
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub explicit_grab_acquisition_events: usize,
    pub ordinary_acquisition_events: usize,
    pub consumption_events: usize,
    pub nourished_meal_events: usize,
}

/// Passive Feeding cycle evidence. Absence on historical cycles means unknown.
/// Row indices separate actual training meals from the captured bootstrap row.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFeedingFoodReceipt {
    pub food_outcome: FoundationFoodOutcome,
    pub nourished_meal_rows: Vec<usize>,
    pub captured_rows: usize,
    pub trained_rows: usize,
}

impl FoundationFeedingFoodReceipt {
    pub(crate) fn new(organism: OrganismId, target: WorldEntityId) -> Self {
        Self {
            food_outcome: FoundationFoodOutcome::new(organism, target),
            nourished_meal_rows: Vec::new(),
            captured_rows: 0,
            trained_rows: 0,
        }
    }

    pub(crate) fn before_step(
        &self,
        world: &alife_world::HeadlessWorld,
    ) -> (Tick, Option<FoodOwnershipSnapshot>) {
        (world.tick(), ownership(world, self.food_outcome.target))
    }

    pub(crate) fn observe_step(
        &mut self,
        world: &alife_world::HeadlessWorld,
        before: (Tick, Option<FoodOwnershipSnapshot>),
        step: &crate::FoundationTrainingStep,
    ) -> super::Result<()> {
        let observation = FoodOutcomeObservation {
            organism: self.food_outcome.organism,
            target: self.food_outcome.target,
            decision_tick: before.0,
            outcome_tick: world.tick(),
            before: before.1,
            after: ownership(world, self.food_outcome.target),
        };
        self.observe_row(observation, &step.frame, &step.behavior, &step.patch)
    }

    fn observe_row(
        &mut self,
        observation: FoodOutcomeObservation,
        frame: &alife_core::PerceptionFrame,
        behavior: &alife_gpu_backend::GpuTrainingRolloutReceipt,
        patch: &ExperiencePatch,
    ) -> super::Result<()> {
        if !observation.matches_row(frame, behavior, patch) {
            return Err("feeding food capture identity mismatch".into());
        }
        let meals_before = self.food_outcome.nourished_meal_events;
        self.food_outcome.observe(observation, patch);
        if self.food_outcome.nourished_meal_events > meals_before {
            self.nourished_meal_rows.push(self.captured_rows);
        }
        self.captured_rows += 1;
        Ok(())
    }

    pub(crate) fn finish(mut self, trained_rows: usize) -> super::Result<Self> {
        crate::foundation_training_cycle::cycle_replay_dose(
            self.captured_rows,
            trained_rows,
            &self.nourished_meal_rows,
        )?;
        self.trained_rows = trained_rows;
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoodOwnershipSnapshot {
    pub owner: Option<OrganismId>,
    pub consumed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FoodAcquisitionKind {
    Eat,
    Grab,
}

/// Derived from the same exact-target predicates as the public counters.
/// This is passive telemetry, not a new success or learning signal.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct FoodOutcomeEvents {
    pub acquisition: Option<FoodAcquisitionKind>,
    pub nourished: bool,
}

pub(crate) fn ownership(
    world: &alife_world::HeadlessWorld,
    target: WorldEntityId,
) -> Option<FoodOwnershipSnapshot> {
    world.entity(target).map(|food| FoodOwnershipSnapshot {
        owner: food.carried_by,
        consumed: food.consumed,
    })
}

/// Tiny CPU-map copies bracketing the actual tick, retained only for captured rows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FoodOutcomeObservation {
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub decision_tick: Tick,
    pub outcome_tick: Tick,
    pub before: Option<FoodOwnershipSnapshot>,
    pub after: Option<FoodOwnershipSnapshot>,
}

impl FoodOutcomeObservation {
    pub fn held_before(self) -> Option<bool> {
        self.before
            .map(|food| food.owner == Some(self.organism) && !food.consumed)
    }

    fn matches_patch(self, patch: &ExperiencePatch) -> bool {
        let frame = patch.pre_action().perception();
        let decision = patch.decision();
        let outcome = patch.outcome();
        patch.header().phase == alife_core::ExperiencePatchPhase::Sealed
            && patch.header().organism_id == self.organism
            && frame.organism_id() == self.organism
            && decision.organism_id == self.organism
            && decision.selected_action.organism_id == self.organism
            && outcome.organism_id == self.organism
            && frame.tick() == self.decision_tick
            && patch.header().world_tick == self.decision_tick
            && decision.decision_tick == self.decision_tick
            && outcome.outcome_tick == self.outcome_tick
            && self.outcome_tick.raw() == self.decision_tick.raw().saturating_add(1)
            && patch.header().sequence_id == decision.sequence_id
            && decision.sequence_id == outcome.sequence_id
            && patch.selected_bundle().is_none_or(|bundle| {
                bundle.organism_id == self.organism
                    && bundle.sequence_id == decision.sequence_id
                    && bundle.tick == self.decision_tick
            })
    }

    pub fn matches_step(self, step: &crate::FoundationTrainingStep) -> bool {
        self.matches_row(&step.frame, &step.behavior, &step.patch)
    }

    pub(crate) fn matches_row(
        self,
        frame: &alife_core::PerceptionFrame,
        behavior: &alife_gpu_backend::GpuTrainingRolloutReceipt,
        patch: &ExperiencePatch,
    ) -> bool {
        self.matches_patch(patch)
            && frame.organism_id() == self.organism
            && frame.tick() == self.decision_tick
            && behavior.organism_id == self.organism.raw()
            && behavior.tick == self.decision_tick.raw()
            && behavior.frame_digest == frame.frame_digest()
            && patch.pre_action().perception().frame_digest() == frame.frame_digest()
            && patch.decision().neural_evidence().is_ok_and(|evidence| {
                evidence.frame_digest == frame.frame_digest()
                    && evidence.dispatch_generation == behavior.dispatch_generation
            })
    }

    pub fn decorate_trace(self, trace: &mut serde_json::Value) {
        trace["lesson_target"] = serde_json::json!(self.target);
        trace["lesson_target_ownership_before_decision"] = serde_json::json!(self.before);
        trace["lesson_target_ownership_after_outcome"] = serde_json::json!(self.after);
    }
}

impl FoundationFoodOutcome {
    pub(crate) fn new(organism: OrganismId, target: WorldEntityId) -> Self {
        Self {
            organism,
            target,
            explicit_grab_acquisition_events: 0,
            ordinary_acquisition_events: 0,
            consumption_events: 0,
            nourished_meal_events: 0,
        }
    }

    // The collector additionally checks the captured GPU row identity. CPU
    // regressions call this with honestly sealed CPU patches, never fake GPU steps.
    pub(crate) fn observe(
        &mut self,
        observation: FoodOutcomeObservation,
        patch: &ExperiencePatch,
    ) -> FoodOutcomeEvents {
        if self.organism != observation.organism
            || self.target != observation.target
            || !observation.matches_patch(patch)
        {
            return FoodOutcomeEvents::default();
        }
        self.observe_selected(observation, patch.decision(), patch.outcome())
    }

    fn observe_selected(
        &mut self,
        observation: FoodOutcomeObservation,
        decision: &alife_core::DecisionSnapshot,
        outcome: &alife_core::PostActionOutcome,
    ) -> FoodOutcomeEvents {
        let mut events = FoodOutcomeEvents::default();
        let touch = |physical: &alife_core::PhysicalActionOutcome| {
            physical.target_entity == Some(self.target)
                && physical.contact == PhysicalContactKind::Touch
        };
        let selected_acquisition = if let Some(bundle) = decision.selected_bundle.as_ref() {
            bundle
                .channels
                .iter()
                .find(|command| {
                    command.channel == MotorChannel::Manipulation
                        && matches!(
                            command.primitive,
                            alife_world::HeadlessActionIds::EAT
                                | alife_world::HeadlessActionIds::GRAB
                        )
                        && command.target.and_then(|target| target.entity) == Some(self.target)
                        && outcome.joint.as_ref().is_some_and(|joint| {
                            joint.channel_outcomes.iter().any(|channel| {
                                channel.channel == command.channel && touch(&channel.physical)
                            })
                        })
                })
                .map(|command| command.primitive)
        } else {
            (matches!(
                decision.selected_action.action_id,
                alife_world::HeadlessActionIds::EAT | alife_world::HeadlessActionIds::GRAB
            ) && decision.selected_action.target_entity == Some(self.target)
                && touch(&outcome.physical))
            .then_some(decision.selected_action.action_id)
        };
        if observation.before
            == Some(FoodOwnershipSnapshot {
                owner: None,
                consumed: false,
            })
            && observation.after
                == Some(FoodOwnershipSnapshot {
                    owner: Some(self.organism),
                    consumed: false,
                })
            && selected_acquisition.is_some()
        {
            self.ordinary_acquisition_events += 1;
            events.acquisition = Some(
                if selected_acquisition == Some(alife_world::HeadlessActionIds::EAT) {
                    FoodAcquisitionKind::Eat
                } else {
                    FoodAcquisitionKind::Grab
                },
            );
        }
        if observation.after.is_some_and(|food| food.consumed)
            && super::selected_eat_consumed(
                &decision.selected_action,
                decision.selected_bundle.as_ref(),
                outcome,
                self.target,
            )
        {
            self.consumption_events += 1;
            if super::held_food_action_consumed(
                &decision.selected_action,
                decision.selected_bundle.as_ref(),
                outcome,
                self.target,
                observation.held_before() == Some(true),
            ) {
                self.nourished_meal_events += 1;
                events.nourished = true;
            }
        }
        events
    }
}
