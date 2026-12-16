//! Exact-target measured food evidence for care acceptance, never a reward bonus.
use alife_core::{
    DecisionSnapshot, ExperiencePatch, ExperiencePatchPhase, MotorChannel as Chan, OrganismId, PerceptionFrame,
    PhysicalActionOutcome, PhysicalContactKind as Ct, PostActionOutcome, Tick, WorldEntityId,
};
use alife_gpu_backend::GpuTrainingRolloutReceipt as Rollout;
use alife_world::{HeadlessActionIds as Id, HeadlessWorld};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodOutcome {
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub explicit_grab_acquisition_events: usize,
    pub ordinary_acquisition_events: usize,
    pub consumption_events: usize,
    pub nourished_meal_events: usize,
}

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

    pub(crate) fn before_step(&self, w: &HeadlessWorld) -> (Tick, Option<FoodOwnershipSnapshot>) {
        (w.tick(), ownership(w, self.food_outcome.target))
    }

    pub(crate) fn observe_step(
        &mut self,
        w: &HeadlessWorld,
        before: (Tick, Option<FoodOwnershipSnapshot>),
        s: &crate::FoundationTrainingStep,
    ) -> super::Result<()> {
        let obs = FoodOutcomeObservation {
            organism: self.food_outcome.organism,
            target: self.food_outcome.target,
            decision_tick: before.0,
            outcome_tick: w.tick(),
            before: before.1,
            after: ownership(w, self.food_outcome.target),
        };
        super::chk(obs.matches_row(&s.frame, &s.behavior, &s.patch), "feeding food capture identity mismatch")?;
        let meals = self.food_outcome.nourished_meal_events;
        self.food_outcome.observe(obs, &s.patch);
        if self.food_outcome.nourished_meal_events > meals {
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

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct FoodOutcomeEvents {
    pub acquisition: Option<FoodAcquisitionKind>,
    pub nourished: bool,
}

pub(crate) fn ownership(w: &HeadlessWorld, t: WorldEntityId) -> Option<FoodOwnershipSnapshot> {
    w.entity(t).map(|f| FoodOwnershipSnapshot { owner: f.carried_by, consumed: f.consumed })
}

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
        self.before.map(|f| f.owner == Some(self.organism) && !f.consumed)
    }

    fn matches_patch(self, p: &ExperiencePatch) -> bool {
        let (f, d, o, h) = (p.pre_action().perception(), p.decision(), p.outcome(), p.header());
        let orgs = [h.organism_id, f.organism_id(), d.organism_id, d.selected_action.organism_id, o.organism_id];
        h.phase == ExperiencePatchPhase::Sealed
            && orgs.into_iter().all(|id| id == self.organism)
            && [f.tick(), h.world_tick, d.decision_tick].into_iter().all(|t| t == self.decision_tick)
            && o.outcome_tick == self.outcome_tick
            && self.outcome_tick.raw() == self.decision_tick.raw().saturating_add(1)
            && h.sequence_id == d.sequence_id
            && d.sequence_id == o.sequence_id
            && p.selected_bundle().is_none_or(|b| {
                b.organism_id == self.organism && b.sequence_id == d.sequence_id && b.tick == self.decision_tick
            })
    }

    pub fn matches_step(self, step: &crate::FoundationTrainingStep) -> bool {
        self.matches_row(&step.frame, &step.behavior, &step.patch)
    }

    pub(crate) fn matches_row(self, f: &PerceptionFrame, b: &Rollout, p: &ExperiencePatch) -> bool {
        let d = f.frame_digest();
        self.matches_patch(p)
            && f.organism_id() == self.organism
            && f.tick() == self.decision_tick
            && b.organism_id == self.organism.raw()
            && b.tick == self.decision_tick.raw()
            && b.frame_digest == d
            && p.pre_action().perception().frame_digest() == d
            && p.decision()
                .neural_evidence()
                .is_ok_and(|e| e.frame_digest == d && e.dispatch_generation == b.dispatch_generation)
    }

    pub fn decorate_trace(self, trace: &mut Value) {
        trace["lesson_target"] = json!(self.target);
        trace["lesson_target_ownership_before_decision"] = json!(self.before);
        trace["lesson_target_ownership_after_outcome"] = json!(self.after);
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

    pub(crate) fn observe(&mut self, obs: FoodOutcomeObservation, p: &ExperiencePatch) -> FoodOutcomeEvents {
        if self.organism != obs.organism || self.target != obs.target || !obs.matches_patch(p) {
            return FoodOutcomeEvents::default();
        }
        self.observe_selected(obs, p.decision(), p.outcome())
    }

    fn observe_selected(
        &mut self,
        obs: FoodOutcomeObservation,
        d: &DecisionSnapshot,
        o: &PostActionOutcome,
    ) -> FoodOutcomeEvents {
        let mut ev = FoodOutcomeEvents::default();
        let touch = |p: &PhysicalActionOutcome| p.target_entity == Some(self.target) && p.contact == Ct::Touch;
        let acq = if let Some(b) = d.selected_bundle.as_ref() {
            b.channels
                .iter()
                .find(|c| {
                    c.channel == Chan::Manipulation
                        && matches!(c.primitive, Id::EAT | Id::GRAB)
                        && c.target.and_then(|t| t.entity) == Some(self.target)
                        && o.joint.as_ref().is_some_and(|j| {
                            j.channel_outcomes.iter().any(|ch| ch.channel == c.channel && touch(&ch.physical))
                        })
                })
                .map(|c| c.primitive)
        } else {
            (matches!(d.selected_action.action_id, Id::EAT | Id::GRAB)
                && d.selected_action.target_entity == Some(self.target)
                && touch(&o.physical))
            .then_some(d.selected_action.action_id)
        };
        let unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: false });
        let held = Some(FoodOwnershipSnapshot { owner: Some(self.organism), consumed: false });
        if obs.before == unheld && obs.after == held && acq.is_some() {
            self.ordinary_acquisition_events += 1;
            ev.acquisition =
                Some(if acq == Some(Id::EAT) { FoodAcquisitionKind::Eat } else { FoodAcquisitionKind::Grab });
        }
        let bnd = d.selected_bundle.as_ref();
        if obs.after.is_some_and(|f| f.consumed)
            && super::selected_eat_consumed(&d.selected_action, bnd, o, self.target)
        {
            self.consumption_events += 1;
            if super::held_food_action_consumed(
                &d.selected_action,
                bnd,
                o,
                self.target,
                obs.held_before() == Some(true),
            ) {
                self.nourished_meal_events += 1;
                ev.nourished = true;
            }
        }
        ev
    }
}
