//! One physical scene relocation and passive, exact-target GPU capture evidence.
//! This observer never chooses an action or contributes curriculum reward.
use super::food_outcome::{ownership, FoodOutcomeObservation, FoodOwnershipSnapshot};
use super::{FoundationFoodOutcome, FoundationScenarioSetup, Result};
use alife_core::{OrganismId, Tick, Validate, Vec3f, WorldEntityId};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodRelocationEvent {
    /// First possible captured row after the move, including a later waking row.
    pub row: usize,
    pub decision_tick: u64,
    pub from_position: Vec3f,
    pub to_position: Vec3f,
    pub ownership_before: FoodOwnershipSnapshot,
    pub ownership_after: FoodOwnershipSnapshot,
}

/// Outcome observations in an assessment window, with no optimizer/loss dose.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodRelocationAssessment {
    pub rows: usize,
    pub pre_relocation_visible_rows: usize,
    pub post_relocation_visible_rows: usize,
    pub post_relocation_acquisitions: usize,
    pub post_relocation_nourished_meals: usize,
    pub completed: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodRelocationReceipt {
    pub schema: u16,
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub setup_tick: u64,
    pub initial_position: Vec3f,
    pub relocation_target: Vec3f,
    pub relocation: Option<FoundationFoodRelocationEvent>,
    pub captured_rows: usize,
    /// Actual optimizer/loss rows only; cycle bootstrap and assessment are excluded.
    pub trained_rows: usize,
    pub acquisition_rows: Vec<usize>,
    pub nourished_meal_rows: Vec<usize>,
    pub trained_post_relocation_acquisitions: usize,
    pub trained_post_relocation_nourished_meals: usize,
    pub trained_pre_relocation_visible_rows: usize,
    pub trained_post_relocation_visible_rows: usize,
    pub food_outcome: FoundationFoodOutcome,
    /// Completion within actual training rows; assessments report separately.
    pub lesson_completed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<FoundationFoodRelocationAssessment>,
    pub rows: Vec<serde_json::Value>,
}

fn target_visible_in_captured_slots(
    world: &alife_world::HeadlessWorld,
    frame: &alife_core::PerceptionFrame,
    target: WorldEntityId,
) -> bool {
    let Some(target) = world.entity(target) else {
        return false;
    };
    // Raw transports are intentionally absent from the neural frame. Resolve
    // its actual captured tracked slots through the world-owned physical key;
    // the candidate shortlist may omit visible objects beyond its first three.
    frame.grounded_object_slots().iter().any(|slot| {
        world
            .tracked_objects()
            .record(frame.organism_id(), slot.tracked_object_id)
            .is_some_and(|record| {
                record.tracking_key == target.tracking_key
                    && record.tracking_provenance == target.tracking_provenance
                    && record.last_seen_tick == frame.tick()
            })
    })
}

pub(crate) struct RelocatedFoodCollector {
    receipt: FoundationFoodRelocationReceipt,
}

#[derive(Clone, Copy)]
pub(crate) struct RelocatedFoodStepStart {
    tick: Tick,
    position: Vec3f,
    ownership: FoodOwnershipSnapshot,
    body: RelocatedFoodBodyState,
}

/// Canonical world state, read only at the requested capture boundaries.
/// Yaws are radians in X/Z: zero faces +X and positive yaw turns toward +Z.
#[derive(Clone, Copy, serde::Serialize)]
struct RelocatedFoodBodyState {
    entity: WorldEntityId,
    position: Vec3f,
    velocity: Vec3f,
    body_yaw: f32,
    head_yaw: f32,
    gaze_yaw: f32,
}

impl RelocatedFoodBodyState {
    fn capture(world: &alife_world::HeadlessWorld, organism: OrganismId) -> Option<Self> {
        let entity = world.organism_registry().get(organism)?.world_entity_id();
        let body = world.entity(entity)?;
        Some(Self {
            entity,
            position: body.position,
            velocity: body.grounded_physical.velocity,
            body_yaw: body.body_yaw,
            head_yaw: body.head_yaw,
            gaze_yaw: body.body_yaw + body.head_yaw,
        })
    }
}

impl RelocatedFoodCollector {
    pub(crate) fn new(
        world: &alife_world::HeadlessWorld,
        scenario: &FoundationScenarioSetup,
        seed: u64,
    ) -> Result<Self> {
        let (organism, body) = *world
            .organism_entity_ids()
            .first()
            .ok_or("relocated-food learner missing")?;
        let origin = world.entity(body).ok_or("learner body missing")?.position;
        let initial_position = world.entity(scenario.food).ok_or("food missing")?.position;
        let side = if seed & 1 == 0 { 1.0 } else { -1.0 };
        // Identical sideways geometry to the reviewed CPU care lesson.
        let relocation_target = Vec3f::new(
            origin.x - side * (initial_position.z - origin.z),
            initial_position.y,
            origin.z + side * (initial_position.x - origin.x),
        );
        if relocation_target == initial_position {
            return Err("relocated-food scene requires an actual sideways move".into());
        }
        Ok(Self {
            receipt: FoundationFoodRelocationReceipt {
                schema: 1,
                organism,
                target: scenario.food,
                setup_tick: scenario.start_tick,
                initial_position,
                relocation_target,
                relocation: None,
                captured_rows: 0,
                trained_rows: 0,
                acquisition_rows: Vec::new(),
                nourished_meal_rows: Vec::new(),
                trained_post_relocation_acquisitions: 0,
                trained_post_relocation_nourished_meals: 0,
                trained_pre_relocation_visible_rows: 0,
                trained_post_relocation_visible_rows: 0,
                food_outcome: FoundationFoodOutcome::new(organism, scenario.food),
                lesson_completed: false,
                assessment: None,
                rows: Vec::new(),
            },
        })
    }

    pub(crate) fn before_step(
        &mut self,
        world: &mut alife_world::HeadlessWorld,
    ) -> Result<RelocatedFoodStepStart> {
        let target = self.receipt.target;
        if self.receipt.relocation.is_none()
            && world.tick().raw().saturating_sub(self.receipt.setup_tick) >= 2
        {
            let from_position = world.entity(target).ok_or("food missing")?.position;
            let ownership_before = ownership(world, target).ok_or("food missing")?;
            if from_position != self.receipt.relocation_target
                && super::relocate_unheld_foundation_food(
                    world,
                    target,
                    self.receipt.relocation_target,
                )?
            {
                let food = world.entity(target).ok_or("relocated food missing")?;
                if food.position != self.receipt.relocation_target
                    || food.position == from_position
                    || food.grounded_physical.velocity != Vec3f::ZERO
                {
                    return Err("relocated-food world move was not realized".into());
                }
                self.receipt.relocation = Some(FoundationFoodRelocationEvent {
                    row: self.receipt.rows.len(),
                    decision_tick: world.tick().raw(),
                    from_position,
                    to_position: food.position,
                    ownership_before,
                    ownership_after: ownership(world, target).ok_or("food missing")?,
                });
            }
        }
        Ok(RelocatedFoodStepStart {
            tick: world.tick(),
            position: world.entity(target).ok_or("food missing")?.position,
            ownership: ownership(world, target).ok_or("food missing")?,
            body: RelocatedFoodBodyState::capture(world, self.receipt.organism)
                .ok_or("relocated-food learner body missing before capture")?,
        })
    }

    pub(crate) fn observe_step(
        &mut self,
        world: &alife_world::HeadlessWorld,
        before: RelocatedFoodStepStart,
        step: &crate::FoundationTrainingStep,
        summaries: &[crate::LiveBrainTickSummary],
    ) -> Result<()> {
        let summary = summaries
            .iter()
            .find(|summary| {
                summary.organism_id == step.patch.header().organism_id
                    && summary.world_tick_before == before.tick
                    && summary.world_tick_after == step.patch.outcome().outcome_tick
                    && summary.patch_sealed
                    && summary.patch_sequence_id == Some(step.patch.header().sequence_id.raw())
            })
            .ok_or("relocated-food motor summary identity mismatch")?;
        self.observe_row(
            world,
            before,
            &step.frame,
            &step.behavior,
            &step.patch,
            summary.motor_execution.as_ref(),
        )
    }

    fn observe_row(
        &mut self,
        world: &alife_world::HeadlessWorld,
        before: RelocatedFoodStepStart,
        frame: &alife_core::PerceptionFrame,
        behavior: &alife_gpu_backend::GpuTrainingRolloutReceipt,
        patch: &alife_core::ExperiencePatch,
        motor: Option<&crate::LiveMotorExecutionTrace>,
    ) -> Result<()> {
        patch.validate_contract()?;
        if let Some(motor) = motor {
            if !patch.selected_bundle().is_some_and(|bundle| {
                bundle.channels == motor.requested_channels
                    && patch.outcome().joint.as_ref().is_some_and(|joint| {
                        joint.channel_outcomes.len() == motor.channel_receipts.len()
                            && joint
                                .channel_outcomes
                                .iter()
                                .zip(&motor.channel_receipts)
                                .all(|(outcome, receipt)| {
                                    outcome.channel == receipt.command.channel
                                        && outcome.physical == receipt.physical
                                })
                    })
            }) {
                return Err("relocated-food motor receipt differs from sealed patch".into());
            }
        }
        let observation = FoodOutcomeObservation {
            organism: self.receipt.organism,
            target: self.receipt.target,
            decision_tick: before.tick,
            outcome_tick: world.tick(),
            before: Some(before.ownership),
            after: ownership(world, self.receipt.target),
        };
        if !observation.matches_row(frame, behavior, patch)
            || frame.body().pose.translation != before.body.position
            || patch.decision().policy_backend() != alife_core::PolicyBackend::NeuralClosedLoopGpu
            || behavior.behavior != alife_gpu_backend::GpuTrainingBehaviorKind::OnPolicy
            || behavior.sampling.demonstrator.is_some()
        {
            return Err("relocated-food capture identity or on-policy evidence mismatch".into());
        }
        behavior.on_policy_log_probability()?;
        let representative = frame
            .candidates()
            .get(behavior.representative_index as usize)
            .ok_or("relocated-food representative is outside the captured candidates")?;
        let selected = &patch.decision().selected_action;
        if representative.action_id != selected.action_id
            || representative.target.entity != selected.target_entity
        {
            return Err("relocated-food selected action differs from sampled GPU candidate".into());
        }
        if let Some(command) = patch.selected_bundle().and_then(|bundle| {
            bundle
                .channels
                .iter()
                .find(|command| command.channel == alife_core::MotorChannel::Manipulation)
        }) {
            let candidate = frame
                .candidates()
                .get(behavior.motor_indices[2] as usize)
                .ok_or("relocated-food manipulation is outside sampled GPU candidates")?;
            if candidate.action_id != command.primitive
                || candidate.target.entity != command.target.and_then(|target| target.entity)
            {
                return Err(
                    "relocated-food manipulation differs from sampled GPU candidate".into(),
                );
            }
        }
        let row = self.receipt.rows.len();
        if self.receipt.rows.last().is_some_and(|previous| {
            previous["outcome_tick"]
                .as_u64()
                .is_none_or(|tick| tick > before.tick.raw())
        }) {
            return Err("relocated-food capture ticks overlap or regress".into());
        }
        let acquisitions_before = self.receipt.food_outcome.ordinary_acquisition_events;
        let meals_before = self.receipt.food_outcome.nourished_meal_events;
        self.receipt.food_outcome.observe(observation, patch);
        let acquisition =
            self.receipt.food_outcome.ordinary_acquisition_events > acquisitions_before;
        let nourished_meal = self.receipt.food_outcome.nourished_meal_events > meals_before;
        if acquisition {
            self.receipt.acquisition_rows.push(row);
        }
        if nourished_meal {
            self.receipt.nourished_meal_rows.push(row);
        }
        let evidence = patch.decision().neural_evidence()?;
        let outcome = patch.outcome();
        let mut trace = serde_json::json!({
            "organism_id": self.receipt.organism,
            "sequence_id": patch.header().sequence_id,
            "decision_tick": before.tick,
            "outcome_tick": world.tick(),
            "frame_digest": evidence.frame_digest,
            "dispatch_generation": evidence.dispatch_generation,
            "behavior": behavior.behavior,
            "food_visible": target_visible_in_captured_slots(world, frame, self.receipt.target),
            "body_before_decision": before.body,
            "body_after_outcome": RelocatedFoodBodyState::capture(world, self.receipt.organism),
            "selected_action": patch.decision().selected_action,
            "selected_commands": patch.selected_bundle().map(|bundle| &bundle.channels),
            // World-adapted commands, in actual execution order; absence is
            // unknown, never reconstructed from the representative action.
            "applied_motor_channels": motor.map(|motor| motor.channel_receipts.iter()
                .map(|receipt| serde_json::json!({
                    "command": receipt.command, "phase": format!("{:?}", receipt.phase),
                    "physical": receipt.physical, "observation": receipt.observation,
                })).collect::<Vec<_>>()),
            "physical": outcome.physical,
            "channel_outcomes": outcome.joint.as_ref().map(|joint| &joint.channel_outcomes),
            "physiology": outcome.measured_physiology.map(|transition| serde_json::json!({
                "before_energy":transition.before.body.energy,"after_energy":transition.after.body.energy,
                "before_hunger":transition.before.homeostasis.drives.hunger,"after_hunger":transition.after.homeostasis.drives.hunger,
                "before_health":transition.before.body.health,"after_health":transition.after.body.health,
                "before_injury":transition.before.body.injury,"after_injury":transition.after.body.injury,
                "before_pain":transition.before.homeostasis.drives.pain,"after_pain":transition.after.homeostasis.drives.pain,
            })),
        });
        observation.decorate_trace(&mut trace);
        trace["row"] = serde_json::json!(row);
        trace["food_relocated"] = serde_json::json!(self.receipt.relocation.is_some());
        trace["food_position_before_decision"] = serde_json::json!(before.position);
        trace["food_position_after_outcome"] =
            serde_json::json!(world.entity(self.receipt.target).map(|food| food.position));
        trace["ordinary_acquisition"] = serde_json::json!(acquisition);
        trace["nourished_meal"] = serde_json::json!(nourished_meal);
        self.receipt.rows.push(trace);
        Ok(())
    }

    fn outcome_window(&self, rows: usize) -> FoundationFoodRelocationAssessment {
        let mut window = FoundationFoodRelocationAssessment {
            rows,
            pre_relocation_visible_rows: 0,
            post_relocation_visible_rows: 0,
            post_relocation_acquisitions: 0,
            post_relocation_nourished_meals: 0,
            completed: false,
        };
        for trace in self.receipt.rows.iter().take(rows) {
            if trace["food_visible"] == true {
                if trace["food_relocated"] == true {
                    window.post_relocation_visible_rows += 1;
                } else {
                    window.pre_relocation_visible_rows += 1;
                }
            }
        }
        if let Some(event) = &self.receipt.relocation {
            let eligible = |row: &&usize| **row >= event.row && **row < rows;
            window.post_relocation_acquisitions = self
                .receipt
                .acquisition_rows
                .iter()
                .filter(eligible)
                .count();
            window.post_relocation_nourished_meals = self
                .receipt
                .nourished_meal_rows
                .iter()
                .filter(eligible)
                .filter(|meal| {
                    self.receipt
                        .acquisition_rows
                        .iter()
                        .any(|acquisition| *acquisition >= event.row && acquisition < *meal)
                })
                .count();
            window.completed = window.post_relocation_nourished_meals > 0
                && window.pre_relocation_visible_rows > 0
                && window.post_relocation_visible_rows > 0;
        }
        window
    }

    pub(crate) fn finish(mut self, trained_rows: usize) -> Result<FoundationFoodRelocationReceipt> {
        let captured_rows = self.receipt.rows.len();
        if trained_rows > captured_rows || captured_rows - trained_rows > 1 {
            return Err("relocated-food training window is inconsistent".into());
        }
        self.receipt.captured_rows = captured_rows;
        self.receipt.trained_rows = trained_rows;
        let window = self.outcome_window(trained_rows);
        self.receipt.trained_pre_relocation_visible_rows = window.pre_relocation_visible_rows;
        self.receipt.trained_post_relocation_visible_rows = window.post_relocation_visible_rows;
        self.receipt.trained_post_relocation_acquisitions = window.post_relocation_acquisitions;
        self.receipt.trained_post_relocation_nourished_meals =
            window.post_relocation_nourished_meals;
        self.receipt.lesson_completed = window.completed;
        self.receipt.assessment = None;
        for (row, trace) in self.receipt.rows.iter_mut().enumerate() {
            trace["loss_row"] = serde_json::json!(row < trained_rows);
        }
        Ok(self.receipt)
    }

    pub(crate) fn finish_assessment(
        mut self,
        assessment_rows: usize,
    ) -> Result<FoundationFoodRelocationReceipt> {
        if assessment_rows != self.receipt.rows.len() {
            return Err(
                "relocated-food assessment window differs from captured observations".into(),
            );
        }
        self.receipt.captured_rows = assessment_rows;
        self.receipt.trained_rows = 0;
        self.receipt.trained_pre_relocation_visible_rows = 0;
        self.receipt.trained_post_relocation_visible_rows = 0;
        self.receipt.trained_post_relocation_acquisitions = 0;
        self.receipt.trained_post_relocation_nourished_meals = 0;
        self.receipt.lesson_completed = false;
        self.receipt.assessment = Some(self.outcome_window(assessment_rows));
        for trace in &mut self.receipt.rows {
            trace["loss_row"] = serde_json::json!(false);
        }
        Ok(self.receipt)
    }
}
