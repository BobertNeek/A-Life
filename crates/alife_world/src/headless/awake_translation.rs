//! Explicit shared-time contact actuator factor.
use super::translation_budget::TranslationIntervalBudget;
use super::*;
use alife_core::ContractError::InvalidDecisionEvidence;
use alife_core::ContractResult;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranslationTimeMetric {
    #[default]
    Spatial,
    GroundPlane,
}

impl TranslationTimeMetric {
    pub(super) fn path_length(self, d: Vec3f) -> f32 {
        match self {
            Self::Spatial => distance(Vec3f::ZERO, d),
            Self::GroundPlane => d.x.hypot(d.z),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VoluntaryTimeProvenance {
    #[default]
    NoTranslation,
    InitialPreemption,
    FullInterval,
    GoalArrival,
    ZeroSpeed,
    BlockedAttempt,
    SweptContact,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PlannedTranslationTime {
    pub(super) duration: f32,
    provenance: VoluntaryTimeProvenance,
}
impl PlannedTranslationTime {
    pub(super) fn full(speed: f32) -> Self {
        if speed > 0.0 {
            Self { duration: 1.0, provenance: VoluntaryTimeProvenance::FullInterval }
        } else {
            Self { duration: 0.0, provenance: VoluntaryTimeProvenance::ZeroSpeed }
        }
    }
    pub(super) fn toward(relative: Vec3f, speed: f32, metric: TranslationTimeMetric) -> Self {
        if speed <= 0.0 {
            return Self::full(speed);
        }
        let len = metric.path_length(relative);
        if len >= speed {
            Self::full(speed)
        } else {
            Self { duration: len / speed, provenance: VoluntaryTimeProvenance::GoalArrival }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AwakeTranslationIntervalReceipt {
    pub voluntary: HeadlessMotorTransactionReceipt,
    pub withdrawal: Option<ContactWithdrawalReceipt>,
    pub actual_displacement: Vec3f,
    pub allocated_translation_time: f32,
    pub translation_time_metric: TranslationTimeMetric,
    pub voluntary_time_allocated: f32,
    pub planned_voluntary_time: f32,
    pub voluntary_time_provenance: VoluntaryTimeProvenance,
    pub reflex_time_allocated: f32,
    pub reflex_budget_exhausted: bool,
    pub exhausted_late_no_effect: bool,
    pub voluntary_execution_altered: bool,
    pub reflex_path: f32,
    pub voluntary_path: f32,
    pub voluntary_translation_energy: f32,
}

#[derive(Default)]
pub(super) struct AwakeTranslationState {
    pub(super) withdrawal: Option<ContactWithdrawalReceipt>,
    budget: Option<TranslationIntervalBudget>,
    voluntary_path: f32,
    voluntary_translation_energy: f32,
    capacity: Option<f32>,
    gain: f32,
    time_metric: TranslationTimeMetric,
    voluntary_time: f32,
    planned_time: Option<PlannedTranslationTime>,
    planned_step: f32,
    voluntary_time_provenance: VoluntaryTimeProvenance,
    reflex_time: f32,
    late_response: bool,
    exhausted_late_no_effect: bool,
    voluntary_execution_altered: bool,
}

pub(super) struct SweptContactPlan {
    pub(super) position: Vec3f,
    pub(super) sources: Vec<WorldEntityId>,
    duration: f32,
}

fn is_translation_action(command: &ActionCommand) -> bool {
    matches!(
        classify_action(command),
        HeadlessAction::StepForward | HeadlessAction::Move | HeadlessAction::Approach | HeadlessAction::Flee
    )
}

impl AwakeTranslationState {
    fn reflex_speed(&self) -> f32 {
        MOVE_STEP * self.capacity.unwrap_or(1.0).clamp(0.0, 1.0) * self.gain
    }
    pub(super) fn begin(
        &mut self,
        world: &mut HeadlessWorld,
        organism: OrganismId,
        entity: WorldEntityId,
        capacity: Option<f32>,
        embodiment: &EmbodimentState,
    ) -> ContractResult<()> {
        let physical_capacity = capacity.unwrap_or(1.0).clamp(0.0, 1.0);
        let gain = embodiment.effector_gain(EffectorCapability::Translation).clamp(0.0, 1.0);
        self.time_metric =
            if world.terrain.is_some() { TranslationTimeMetric::GroundPlane } else { TranslationTimeMetric::Spatial };
        self.capacity = capacity;
        self.gain = gain;
        let mut budget = TranslationIntervalBudget::new(MOVE_STEP * physical_capacity)?;
        self.withdrawal = world.apply_contact_withdrawal(organism, entity, capacity, gain, 0.0)?;
        if let Some(reflex) = &self.withdrawal {
            self.voluntary_execution_altered = true;
            self.voluntary_time_provenance = VoluntaryTimeProvenance::InitialPreemption;
            self.reflex_time = 1.0;
            budget.consume(self.reflex_speed(), 1.0, self.time_metric.path_length(reflex.displacement))?;
        }
        self.budget = Some(budget);
        Ok(())
    }
    pub(super) fn swept_contact_plan(
        &self,
        world: &HeadlessWorld,
        command: &ActionCommand,
        own: WorldEntityId,
        start: Vec3f,
        end: Vec3f,
    ) -> ContractResult<Option<SweptContactPlan>> {
        let Some(terrain) = &world.terrain else {
            return Ok(self.linear_swept_contact_plan(world, command, own, start, end));
        };
        if terrain.surface().height(start.x, start.z) != Some(start.y) {
            return Ok(self.linear_swept_contact_plan(world, command, own, start, end));
        }
        let segments = terrain.grounded_move_segments(start, end).ok_or(InvalidDecisionEvidence)?;
        if segments.iter().all(|s| s.start[1] == f64::from(start.y) && s.end[1] == f64::from(start.y)) {
            return Ok(self.linear_swept_contact_plan(world, command, own, start, end));
        }
        let hazards: Vec<_> = world
            .objects
            .values()
            .filter(|o| {
                o.id != own
                    && !o.consumed
                    && o.carried_by != Some(command.organism_id)
                    && o.kind == WorldObjectKind::Hazard
                    && o.hazard_pain > 0.0
            })
            .collect();
        let mut contacts = Vec::new();
        for seg in &segments {
            for h in &hazards {
                if let Some(local) =
                    super::grounded_path::grounded_segment_sphere_entry(seg.start, seg.end, h.position, h.radius)
                {
                    contacts.push((seg.from + (seg.to - seg.from) * local, h.id));
                }
            }
        }
        contacts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())));
        let Some(&(first_fraction, _)) = contacts.first() else { return Ok(None) };
        let geometric_fraction = first_fraction.clamp(0.0, 1.0);
        let planned = self.planned_time.ok_or(InvalidDecisionEvidence)?.duration;
        let point_at = |f: f64| {
            Vec3f::new(
                (f64::from(start.x) + (f64::from(end.x) - f64::from(start.x)) * f) as f32,
                start.y,
                (f64::from(start.z) + (f64::from(end.z) - f64::from(start.z)) * f) as f32,
            )
        };
        let first = point_at(geometric_fraction);
        let mut fractions = vec![geometric_fraction];
        for (from, to, coord) in [(start.x, end.x, first.x), (start.z, end.z, first.z)] {
            let delta = f64::from(to) - f64::from(from);
            if delta == 0.0 {
                continue;
            }
            let mut next = coord;
            for _ in 0..8 {
                next = if delta > 0.0 { next.next_up() } else { next.next_down() };
                let p = (f64::from(next) - f64::from(from)) / delta;
                if p.is_finite() && p > geometric_fraction && p <= 1.0 {
                    fractions.push(p);
                }
            }
        }
        fractions.sort_by(f64::total_cmp);
        fractions.dedup();
        for fraction in fractions {
            let position = terrain.resolve_move(start, point_at(fraction)).ok_or(InvalidDecisionEvidence)?;
            let accepted = if position == end { 1.0 } else { fraction };
            let duration = if position == end { planned } else { planned * accepted as f32 };
            if self.time_metric.path_length(subtract(position, start)) > self.planned_step * duration + 1e-6 {
                continue;
            }
            let sources: Vec<_> = hazards
                .iter()
                .filter(|o| {
                    contacts.iter().any(|(e, id)| *id == o.id && *e <= accepted)
                        && distance(o.position, position) <= o.radius + 1e-5
                })
                .map(|o| o.id)
                .collect();
            if !sources.is_empty() {
                return Ok(Some(SweptContactPlan { position, sources, duration }));
            }
        }
        Err(InvalidDecisionEvidence)
    }
    fn linear_swept_contact_plan(
        &self,
        world: &HeadlessWorld,
        command: &ActionCommand,
        own: WorldEntityId,
        start: Vec3f,
        end: Vec3f,
    ) -> Option<SweptContactPlan> {
        let delta = subtract(end, start);
        if self.planned_step <= 0.0 || self.time_metric.path_length(delta) <= 0.0 {
            return None;
        }
        let contacts: Vec<_> = world
            .objects
            .values()
            .filter(|o| {
                o.id != own
                    && !o.consumed
                    && o.carried_by != Some(command.organism_id)
                    && o.kind == WorldObjectKind::Hazard
                    && o.hazard_pain > 0.0
            })
            .filter_map(|o| motion_sphere_entry(start, end, o.position, o.radius).map(|t| (o.id, t)))
            .collect();
        let fraction = contacts.iter().map(|(_, t)| *t).min_by(f64::total_cmp)? as f32;
        let position = add(start, Vec3f::new(delta.x * fraction, delta.y * fraction, delta.z * fraction));
        let sources: Vec<_> = contacts
            .into_iter()
            .filter(|(id, _)| {
                let o = &world.objects[&id.raw()];
                distance(o.position, position) <= o.radius + 1e-5
            })
            .map(|(id, _)| id)
            .collect();
        if sources.is_empty() {
            return None;
        }
        Some(SweptContactPlan { position, sources, duration: self.planned_time?.duration * fraction.clamp(0.0, 1.0) })
    }
    pub(super) fn finish_swept_contact(
        &mut self,
        world: &mut HeadlessWorld,
        command: &ActionCommand,
        own: WorldEntityId,
        result: &mut HeadlessActionResult,
        plan: SweptContactPlan,
    ) -> ContractResult<()> {
        let displacement = result.execution.physical.displacement;
        let reflex_speed = self.reflex_speed();
        let budget = self.budget.as_mut().ok_or(InvalidDecisionEvidence)?;
        budget.consume(self.planned_step, plan.duration, self.time_metric.path_length(displacement))?;
        result.body_event.energy *= plan.duration;
        result.execution.physical.energy_cost =
            NormalizedScalar::new(result.execution.physical.energy_cost.raw() * plan.duration)?;
        result.observation.energy_delta = SignedValence::new(result.body_event.energy)?;
        result.observation.homeostatic_delta.drives.brain_atp *= plan.duration;
        self.voluntary_time = plan.duration;
        self.voluntary_time_provenance = VoluntaryTimeProvenance::SweptContact;
        self.voluntary_path += distance(Vec3f::ZERO, displacement);
        self.voluntary_translation_energy += result.body_event.energy;
        let remaining = 1.0 - budget.spent_time;
        self.reflex_time = remaining;
        self.withdrawal = world.apply_contact_withdrawal_for_interval(
            command.organism_id,
            own,
            self.capacity,
            self.gain,
            0.0,
            remaining,
            Some(&plan.sources),
        )?;
        if let Some(reflex) = &self.withdrawal {
            budget.consume(reflex_speed, remaining, self.time_metric.path_length(reflex.displacement))?;
        }
        Ok(())
    }
    pub(super) fn finish_late_response(
        &mut self,
        world: &mut HeadlessWorld,
        organism: OrganismId,
        own: WorldEntityId,
        acute_damage: f32,
        voluntary_displacement: Vec3f,
    ) -> ContractResult<()> {
        if self.withdrawal.is_some() {
            return Ok(());
        }
        let reflex_speed = self.reflex_speed();
        let budget = self.budget.as_mut().ok_or(InvalidDecisionEvidence)?;
        let remaining = 1.0 - budget.spent_time;
        let carried = world.carried_interval_positions(organism, None);
        self.withdrawal = world.apply_contact_withdrawal_for_interval(
            organism,
            own,
            self.capacity,
            self.gain,
            acute_damage,
            remaining,
            None,
        )?;
        if let Some(reflex) = &self.withdrawal {
            self.late_response = true;
            self.reflex_time = remaining;
            budget.consume(reflex_speed, remaining, self.time_metric.path_length(reflex.displacement))?;
            world.commit_current_interval_velocity(organism, add(voluntary_displacement, reflex.displacement))?;
            world.commit_carried_interval_velocity(organism, &carried);
        }
        Ok(())
    }
    pub(super) fn set_planned_time(&mut self, time: PlannedTranslationTime, step: f32) {
        self.planned_step = step;
        self.planned_time = Some(time);
    }
    pub(super) fn mark_voluntary_execution_altered(&mut self) {
        self.voluntary_execution_altered = true;
    }
    pub(super) fn bind_ordinary_body_equivalence(&mut self, ordinary: BodyEventDelta, actual: BodyEventDelta) {
        self.exhausted_late_no_effect = self.late_response
            && !self.voluntary_execution_altered
            && self.reflex_time == 0.0
            && self
                .withdrawal
                .as_ref()
                .is_some_and(|r| r.blocked && r.displacement == Vec3f::ZERO && r.energy_cost == 0.0)
            && ordinary == actual
            && ordinary.energy.to_bits() == actual.energy.to_bits()
            && ordinary.damage.to_bits() == actual.damage.to_bits()
            && ordinary.sleep_recovery.to_bits() == actual.sleep_recovery.to_bits();
    }
    pub(super) fn observe_voluntary(
        &mut self,
        command: &ActionCommand,
        result: &HeadlessActionResult,
    ) -> ContractResult<()> {
        if self.withdrawal.is_some() || !is_translation_action(command) {
            return Ok(());
        }
        let displacement = result.execution.physical.displacement;
        let path = self.time_metric.path_length(displacement);
        let time = if !result.execution.succeeded {
            self.voluntary_time_provenance = VoluntaryTimeProvenance::BlockedAttempt;
            1.0
        } else {
            let planned = self.planned_time.ok_or(InvalidDecisionEvidence)?;
            self.voluntary_time_provenance = planned.provenance;
            planned.duration
        };
        self.budget.as_mut().ok_or(InvalidDecisionEvidence)?.consume(self.planned_step, time, path)?;
        self.voluntary_time = time;
        self.voluntary_path += distance(Vec3f::ZERO, displacement);
        if self.voluntary_time_provenance != VoluntaryTimeProvenance::ZeroSpeed {
            self.voluntary_translation_energy += result.body_event.energy;
        }
        Ok(())
    }
    pub(super) fn preempts(&self, command: &ActionCommand) -> bool {
        self.withdrawal.is_some() && is_translation_action(command)
    }
}

impl HeadlessWorld {
    pub(super) fn execute_awake_translation(
        &mut self,
        command: &ActionCommand,
        state: &mut AwakeTranslationState,
    ) -> ContractResult<HeadlessActionResult> {
        let own = self.agent_entity_id(command.organism_id)?;
        let positions = self.carried_interval_positions(command.organism_id, None);
        let intent = match classify_action(command) {
            HeadlessAction::StepForward => MoveIntent::Forward,
            HeadlessAction::Move => MoveIntent::Absolute,
            HeadlessAction::Approach => MoveIntent::Approach,
            HeadlessAction::Flee => MoveIntent::Flee,
            _ => return Err(ContractError::InvalidActionDecision),
        };
        let result = self.execute_move_with_interval(*command, own, intent, Some(state))?;
        let actual = state.withdrawal.as_ref().map_or(result.execution.physical.displacement, |r| {
            add(result.execution.physical.displacement, r.displacement)
        });
        self.commit_current_interval_velocity(command.organism_id, actual)?;
        self.commit_carried_interval_velocity(command.organism_id, &positions);
        Ok(result)
    }

    pub fn apply_registered_motor_bundle_with_shared_contact_priority(
        &mut self,
        bundle: &MotorCommandBundle,
        entity: WorldEntityId,
    ) -> Result<AwakeTranslationIntervalReceipt, HeadlessMotorTransactionError> {
        let before = self.clone();
        let mut state = AwakeTranslationState::default();
        match self.apply_registered_motor_bundle_inner(bundle, entity, None, None, Some(&mut state)) {
            Err(error) => {
                *self = before;
                Err(error)
            }
            Ok(voluntary) => {
                let reflex_displacement = state.withdrawal.as_ref().map_or(Vec3f::ZERO, |r| r.displacement);
                Ok(AwakeTranslationIntervalReceipt {
                    actual_displacement: add(voluntary.joint.execution.displacement, reflex_displacement),
                    voluntary,
                    reflex_budget_exhausted: state.withdrawal.is_some() && state.reflex_time == 0.0,
                    exhausted_late_no_effect: state.exhausted_late_no_effect,
                    voluntary_execution_altered: state.voluntary_execution_altered,
                    withdrawal: state.withdrawal,
                    voluntary_time_allocated: state.voluntary_time,
                    planned_voluntary_time: state.planned_time.map_or(0.0, |p| p.duration),
                    voluntary_time_provenance: state.voluntary_time_provenance,
                    reflex_time_allocated: state.reflex_time,
                    allocated_translation_time: state.budget.map_or(0.0, |b| b.spent_time),
                    translation_time_metric: state.time_metric,
                    reflex_path: distance(Vec3f::ZERO, reflex_displacement),
                    voluntary_path: state.voluntary_path,
                    voluntary_translation_energy: state.voluntary_translation_energy,
                })
            }
        }
    }
}
