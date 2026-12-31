//! Exact-target food evidence for N2048 survival benchmark rooms.
use alife_core::{
    ActionId, DecisionSnapshot, ExperiencePatch, ExperiencePatchPhase, MeasuredPhysiologyTransition,
    MotorChannel as Chan, OrganismId, PhysicalActionOutcome, PhysicalContactKind as Ct, PostActionOutcome, Tick,
    WorldEntityId,
};
use alife_world::{HeadlessActionIds as Id, HeadlessWorld};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodOutcome {
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub explicit_grab_acquisition_events: usize,
    pub ordinary_acquisition_events: usize,
    pub consumption_events: usize,
    pub nourished_meal_events: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoodOwnershipSnapshot {
    pub owner: Option<OrganismId>,
    pub consumed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoodAcquisitionKind {
    Eat,
    Grab,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FoodOutcomeEvents {
    pub acquisition: Option<FoodAcquisitionKind>,
    pub nourished: bool,
}

pub fn ownership(w: &HeadlessWorld, t: WorldEntityId) -> Option<FoodOwnershipSnapshot> {
    w.entity(t).map(|f| FoodOwnershipSnapshot { owner: f.carried_by, consumed: f.consumed })
}

#[derive(Debug, Clone, Copy)]
pub struct FoodOutcomeObservation {
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub decision_tick: Tick,
    pub outcome_tick: Tick,
    pub before: Option<FoodOwnershipSnapshot>,
    pub after: Option<FoodOwnershipSnapshot>,
}

impl FoodOutcomeObservation {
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
}

fn held_food_body_benefit(t: MeasuredPhysiologyTransition) -> bool {
    (t.after.body.energy > t.before.body.energy
        || t.after.homeostasis.drives.hunger < t.before.homeostasis.drives.hunger)
        && t.after.body.health >= t.before.body.health
        && t.after.body.injury <= t.before.body.injury
        && t.after.homeostasis.drives.pain <= t.before.homeostasis.drives.pain
}

fn manipulation_contact(
    d: &DecisionSnapshot,
    o: &PostActionOutcome,
    primitive: ActionId,
    target: WorldEntityId,
    contact: Ct,
) -> bool {
    let hit = |p: &PhysicalActionOutcome| p.contact == contact && p.target_entity == Some(target);
    if let Some(b) = d.selected_bundle.as_ref() {
        b.channels.iter().any(|c| {
            c.channel == Chan::Manipulation
                && c.primitive == primitive
                && c.target.and_then(|x| x.entity) == Some(target)
                && o.joint
                    .as_ref()
                    .is_some_and(|j| j.channel_outcomes.iter().any(|ch| ch.channel == c.channel && hit(&ch.physical)))
        })
    } else {
        d.selected_action.action_id == primitive && d.selected_action.target_entity == Some(target) && hit(&o.physical)
    }
}

impl FoundationFoodOutcome {
    pub fn new(organism: OrganismId, target: WorldEntityId) -> Self {
        Self {
            organism,
            target,
            explicit_grab_acquisition_events: 0,
            ordinary_acquisition_events: 0,
            consumption_events: 0,
            nourished_meal_events: 0,
        }
    }

    pub fn observe(&mut self, obs: FoodOutcomeObservation, p: &ExperiencePatch) -> FoodOutcomeEvents {
        if self.organism != obs.organism || self.target != obs.target || !obs.matches_patch(p) {
            return FoodOutcomeEvents::default();
        }
        let (d, o) = (p.decision(), p.outcome());
        let mut ev = FoodOutcomeEvents::default();
        let eat_consumed = manipulation_contact(d, o, Id::EAT, self.target, Ct::Consumed);
        let grab_touch = manipulation_contact(d, o, Id::GRAB, self.target, Ct::Touch);
        let unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: false });
        let held = Some(FoodOwnershipSnapshot { owner: Some(self.organism), consumed: false });
        let consumed_unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: true });
        if obs.before == unheld && (obs.after == held || obs.after == consumed_unheld) && eat_consumed {
            self.ordinary_acquisition_events += 1;
            ev.acquisition = Some(FoodAcquisitionKind::Eat);
        } else if obs.before == unheld && obs.after == held && grab_touch {
            self.ordinary_acquisition_events += 1;
            ev.acquisition = Some(FoodAcquisitionKind::Grab);
        }
        if (obs.before == unheld || obs.before == held)
            && (obs.after == consumed_unheld || obs.after == held)
            && eat_consumed
        {
            self.consumption_events += 1;
            if o.measured_physiology.is_some_and(held_food_body_benefit) {
                self.nourished_meal_events += 1;
                ev.nourished = true;
            }
        }
        ev
    }
}
