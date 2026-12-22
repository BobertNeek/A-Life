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
        let grab_touch = if let Some(b) = d.selected_bundle.as_ref() {
            b.channels.iter().any(|c| {
                c.channel == Chan::Manipulation
                    && c.primitive == Id::GRAB
                    && c.target.and_then(|t| t.entity) == Some(self.target)
                    && o.joint
                        .as_ref()
                        .is_some_and(|j| j.channel_outcomes.iter().any(|ch| ch.channel == c.channel && touch(&ch.physical)))
            })
        } else {
            d.selected_action.action_id == Id::GRAB
                && d.selected_action.target_entity == Some(self.target)
                && touch(&o.physical)
        };
        let bnd = d.selected_bundle.as_ref();
        let eat_consumed = super::selected_eat_consumed(&d.selected_action, bnd, o, self.target);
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
        let legal_before = obs.before == unheld || obs.before == held;
        let legal_after = obs.after == consumed_unheld || obs.after == held;
        if legal_before && legal_after && eat_consumed {
            self.consumption_events += 1;
            if super::food_eat_action_nourished(&d.selected_action, bnd, o, self.target) {
                self.nourished_meal_events += 1;
                ev.nourished = true;
            }
        }
        ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::experience::ChannelPhysicalOutcome;
    use alife_core::{
        ActionTarget, BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainClassSpec, BrainScaleTier,
        ChannelCommand, CognitiveContextFrame, CognitiveWorkReceipt, Confidence, CreatureGenome, DevelopmentState,
        DurationTicks, ExecutedChannelEvidenceV1, ExperiencePatch, ExperienceSequenceId, FoundationGeneticIdentity,
        HomeostaticDelta, Intensity, JointMotorCondition, JointPhysicalOutcome, MeasuredPhysiologyTransition,
        MemoryExpectancySnapshot, MotorCommandBundle, NormalizedScalar, PostActionOutcome, PreActionSnapshot,
        PredictionTargetReceipt, SemanticStateVector, SensorProfile, SignedValence, Vec3f, WeightSplitContract,
    };
    use alife_world::{HeadlessScenarioBuilder, WorldOrganismRecord};

    fn sealed_patch(
        org: OrganismId,
        target: WorldEntityId,
        primitive: alife_core::ActionId,
        contact: Ct,
        nutrition: f32,
        damage: f32,
        tick: u64,
    ) -> ExperiencePatch {
        let mut world = HeadlessScenarioBuilder::new(88_001)
            .agent("a", org, Vec3f::ZERO)
            .food("f", Vec3f::new(0.5, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let agent = world.entity_id("a").unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            88_001,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let mut bio_before = BiochemistryState::new(&phenotype, Tick::new(tick)).unwrap();
        // Ensure energy < 1 so eating produces measurable physiological benefit.
        bio_before.body.set_energy(0.6).unwrap();
        let record = WorldOrganismRecord::new(org, agent, genome, phenotype.clone(), bio_before, Tick::ZERO).unwrap();
        world.register_organism_record(record).unwrap();
        let frame = world
            .perception_frame(org, Tick::new(tick), SensorProfile::GroundedObjectSlotsV1, bio_before.homeostasis)
            .unwrap();
        let seq = ExperienceSequenceId(tick + 1);
        let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
        let brain_genome = phenotype.brain_genome.clone();
        let pre = PreActionSnapshot::from_heuristic_frame(
            seq,
            frame,
            spec.clone(),
            brain_genome.clone(),
            DevelopmentState::new(brain_genome.id, Tick::new(tick), NormalizedScalar::new(0.5).unwrap()),
            WeightSplitContract::for_brain_class(
                spec.id,
                spec.max_active_synapses,
                spec.max_active_microtiles,
                brain_genome.genetic_prior_seed,
            )
            .unwrap(),
            MemoryExpectancySnapshot::neutral(),
        )
        .unwrap();
        let ch = ChannelCommand::new(
            Chan::Manipulation,
            primitive,
            Some(ActionTarget::new(Some(target), None)),
            Vec3f::ZERO,
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            0.0,
            Confidence::new(1.0).unwrap(),
            0,
        )
        .unwrap();
        let bundle = MotorCommandBundle::new(org, seq, Tick::new(tick), vec![ch]).unwrap();
        let energy = (nutrition * 0.5 - damage * 0.25 - 0.03).clamp(-1.0, 1.0);
        let body_event = BodyEventDelta { energy, nutrition, damage, ..BodyEventDelta::zero() };
        let bio_after = bio_before.advance(Tick::new(tick + 1), body_event, &phenotype).unwrap();
        let physical = PhysicalActionOutcome {
            contact,
            target_entity: Some(target),
            displacement: Vec3f::ZERO,
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.06).unwrap(),
        };
        let joint = JointPhysicalOutcome::new(physical, Vec::new())
            .unwrap()
            .with_channel_outcomes(vec![ChannelPhysicalOutcome::new(Chan::Manipulation, physical)
                .unwrap()
                .with_execution_evidence(
                    ExecutedChannelEvidenceV1::new(primitive, Some(target), true, body_event).unwrap(),
                )
                .unwrap()])
            .unwrap();
        let work = CognitiveWorkReceipt::from_counters(1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0).unwrap();
        let prediction = PredictionTargetReceipt::for_successor(
            org,
            seq,
            primitive,
            Tick::new(tick),
            [1, 2, 3, 4],
            SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
            JointMotorCondition::from_bundle(&bundle).unwrap(),
            SemanticStateVector::new(vec![0.2, 0.8]).unwrap(),
        )
        .unwrap();
        let context = CognitiveContextFrame::empty(org, seq, Tick::new(tick)).unwrap();
        let outcome = PostActionOutcome::new(
            org,
            seq,
            Tick::new(tick + 1),
            true,
            physical,
            HomeostaticDelta::zero(),
            SignedValence::ZERO,
            NormalizedScalar::ZERO,
            NormalizedScalar::new(damage).unwrap(),
            SignedValence::new(energy).unwrap(),
            NormalizedScalar::ZERO,
        )
        .unwrap()
        .with_measured_physiology(MeasuredPhysiologyTransition::new(bio_before, bio_after).unwrap())
        .unwrap()
        .with_v12_joint(joint, work)
        .unwrap();
        ExperiencePatch::new_v12(pre, bundle, outcome, prediction, work, context).unwrap()
    }

    #[test]
    fn single_step_eat_records_simultaneous_eat_acquisition_and_meal_without_grab_credit() {
        let (org, target) = (OrganismId(1), WorldEntityId(2));
        let unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: false });
        let consumed = Some(FoodOwnershipSnapshot { owner: None, consumed: true });
        let patch = sealed_patch(org, target, Id::EAT, Ct::Consumed, 0.6, 0.0, 0);
        let mut outcome = FoundationFoodOutcome::new(org, target);
        let ev = outcome.observe(
            FoodOutcomeObservation {
                organism: org,
                target,
                decision_tick: Tick(0),
                outcome_tick: Tick(1),
                before: unheld,
                after: consumed,
            },
            &patch,
        );
        assert_eq!(ev.acquisition, Some(FoodAcquisitionKind::Eat));
        assert!(ev.nourished);
        assert_eq!(outcome.explicit_grab_acquisition_events, 0);
        assert_eq!(outcome.ordinary_acquisition_events, 1);
        assert_eq!(outcome.consumption_events, 1);
        assert_eq!(outcome.nourished_meal_events, 1);
    }

    #[test]
    fn multi_bite_eat_acquires_once_and_nourishes_on_each_bite() {
        let (org, target) = (OrganismId(1), WorldEntityId(2));
        let unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: false });
        let held = Some(FoodOwnershipSnapshot { owner: Some(org), consumed: false });
        let consumed = Some(FoodOwnershipSnapshot { owner: None, consumed: true });
        let mut outcome = FoundationFoodOutcome::new(org, target);
        // Bite 1: unheld -> held (acquires AND nourishes).
        let p0 = sealed_patch(org, target, Id::EAT, Ct::Consumed, 0.28, 0.0, 0);
        let ev0 = outcome.observe(
            FoodOutcomeObservation {
                organism: org,
                target,
                decision_tick: Tick(0),
                outcome_tick: Tick(1),
                before: unheld,
                after: held,
            },
            &p0,
        );
        assert_eq!(ev0.acquisition, Some(FoodAcquisitionKind::Eat));
        assert!(ev0.nourished);
        // Bite 2: held -> held (no second acquisition, nourishes).
        let p1 = sealed_patch(org, target, Id::EAT, Ct::Consumed, 0.28, 0.0, 1);
        let ev1 = outcome.observe(
            FoodOutcomeObservation {
                organism: org,
                target,
                decision_tick: Tick(1),
                outcome_tick: Tick(2),
                before: held,
                after: held,
            },
            &p1,
        );
        assert_eq!(ev1.acquisition, None);
        assert!(ev1.nourished);
        // Bite 3: held -> consumed (final bite, no second acquisition, nourishes).
        let p2 = sealed_patch(org, target, Id::EAT, Ct::Consumed, 0.28, 0.0, 2);
        let ev2 = outcome.observe(
            FoodOutcomeObservation {
                organism: org,
                target,
                decision_tick: Tick(2),
                outcome_tick: Tick(3),
                before: held,
                after: consumed,
            },
            &p2,
        );
        assert_eq!(ev2.acquisition, None);
        assert!(ev2.nourished);
        assert_eq!(outcome.explicit_grab_acquisition_events, 0);
        assert_eq!(outcome.ordinary_acquisition_events, 1);
        assert_eq!(outcome.consumption_events, 3);
        assert_eq!(outcome.nourished_meal_events, 3);
    }

    #[test]
    fn explicit_grab_records_grab_acquisition_only_and_toxic_eat_is_not_nourished() {
        let (org, target) = (OrganismId(1), WorldEntityId(2));
        let unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: false });
        let held = Some(FoodOwnershipSnapshot { owner: Some(org), consumed: false });
        let consumed = Some(FoodOwnershipSnapshot { owner: None, consumed: true });
        let mut grab_out = FoundationFoodOutcome::new(org, target);
        let grab_patch = sealed_patch(org, target, Id::GRAB, Ct::Touch, 0.0, 0.0, 0);
        let grab_ev = grab_out.observe(
            FoodOutcomeObservation {
                organism: org,
                target,
                decision_tick: Tick(0),
                outcome_tick: Tick(1),
                before: unheld,
                after: held,
            },
            &grab_patch,
        );
        assert_eq!(grab_ev.acquisition, Some(FoodAcquisitionKind::Grab));
        assert!(!grab_ev.nourished);
        assert_eq!(grab_out.ordinary_acquisition_events, 1);
        assert_eq!(grab_out.consumption_events, 0);
        assert_eq!(grab_out.nourished_meal_events, 0);

        let mut toxic_out = FoundationFoodOutcome::new(org, target);
        let toxic_patch = sealed_patch(org, target, Id::EAT, Ct::Consumed, 0.15, 0.2, 0);
        let toxic_ev = toxic_out.observe(
            FoodOutcomeObservation {
                organism: org,
                target,
                decision_tick: Tick(0),
                outcome_tick: Tick(1),
                before: unheld,
                after: consumed,
            },
            &toxic_patch,
        );
        assert_eq!(toxic_ev.acquisition, Some(FoodAcquisitionKind::Eat));
        assert!(!toxic_ev.nourished);
        assert_eq!(toxic_out.ordinary_acquisition_events, 1);
        assert_eq!(toxic_out.consumption_events, 1);
        assert_eq!(toxic_out.nourished_meal_events, 0);
    }
}
