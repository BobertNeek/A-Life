//! Physical hand manipulation and atomic Eat acquire-and-first-bite; no activity preference.
use super::*;

/// Explicit protocol identifier for single-step reach-gated Eat (atomic acquire + first normal bite).
pub const EAT_INTERACTION_PROTOCOL: &str = "single_eat_acquire_first_bite_v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionPhase {
    Attempt,
    Preparation,
    Completed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GripTransferKind {
    Acquired,
    Released,
    Placed,
    Consumed,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GripTransfer {
    pub object: WorldEntityId,
    pub previous_owner: Option<OrganismId>,
    pub new_owner: Option<OrganismId>,
    pub previous_position: Vec3f,
    pub new_position: Vec3f,
    pub kind: GripTransferKind,
}

impl HeadlessWorld {
    pub(super) fn activity_grip_available(&self, organism: OrganismId, target: WorldEntityId) -> bool {
        let mut held = self.objects.values().filter(|object| !object.consumed && object.carried_by == Some(organism));
        let Some(object) = held.next() else {
            return true;
        };
        // Provenance is historical evidence, not a veto on physical release.
        held.next().is_none()
            && (object.id == target || self.hand_placement(organism, object.id, Some(target)).is_some())
    }

    /// Atomic reach-gated Eat on food:
    /// - If unheld and legal, places any existing held item safely, physically picks up
    ///   the exact target to the carry grip, and takes its exact first normal bite in one
    ///   manipulation interval (0.06 effort, -0.03 pickup energy/ATP). Remaining multi-bite
    ///   food stays held (`activity_hold = true`).
    /// - If already held, takes the next normal bite unchanged (0.03 effort, no pickup cost).
    /// All validation and fallible receipt construction complete before mutating world state.
    pub(super) fn execute_eat_food(
        &mut self,
        command: ActionCommand,
        agent: WorldEntityId,
        target: WorldEntityId,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let actor = self.objects.get(&agent.raw()).ok_or(ScaffoldContractError::InvalidId)?;
        let object = self.objects.get(&target.raw()).ok_or(ScaffoldContractError::InvalidId)?;
        let already_held = object.carried_by == Some(command.organism_id);
        let has_manipulation = self
            .organism_registry
            .get(command.organism_id)
            .is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Manipulation) > 0.0);
        let has_ingestion = self
            .organism_registry
            .get(command.organism_id)
            .is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Ingestion) > 0.0);
        let valid = object.kind == WorldObjectKind::Food
            && actor.organism_id == Some(command.organism_id)
            && !actor.consumed
            && self.organism_registry.get(command.organism_id).is_none_or(|record| record.lifecycle().is_alive())
            && has_manipulation
            && has_ingestion
            && !object.consumed
            && self.player_held_object() != Some(target)
            && object.carried_by.is_none_or(|owner| owner == command.organism_id)
            && self.physical_contact_reachable(actor.position, object.position)
            // Validate physical capability, not hidden desirability. Ingesting
            // harmful food retains its ordinary measured consequences.
            && self.grasp_target_is_reachable(command.organism_id, agent, target);
        if !valid {
            return self.hand_preparation_failure(command, target);
        }
        let (held, multiple_held) = {
            let mut held = self
                .objects
                .values()
                .filter(|object| !object.consumed && object.carried_by == Some(command.organism_id));
            (held.next().map(|object| object.id), held.next().is_some())
        };
        if multiple_held {
            return self.hand_preparation_failure(command, target);
        }
        let target_prev_pos = object.position;
        let nutrition = object.nutrition;
        let pain = object.hazard_pain;
        let repair = object.ingested_repair_v1;
        let taste = object.grounded_physical.chemical[2];
        let (fraction, finished) = self.island_bite_preview(target).unwrap_or((1.0, true));
        let mut profile = OutcomeProfile::food(nutrition * fraction, pain * fraction);
        profile.body_event.ingested_repair_v1 = repair * fraction;
        let mut staged_placement: Option<(WorldEntityId, WorldObject)> = None;
        let mut grip: Option<Vec3f> = None;
        let mut transfers = Vec::with_capacity(3);
        let mut touched = Vec::with_capacity(2);
        let effort = if !already_held {
            if let Some(held_id) = held.filter(|id| *id != target) {
                let Some(position) = self.hand_placement(command.organism_id, held_id, Some(target)) else {
                    return self.hand_preparation_failure(command, target);
                };
                position.validate()?;
                let mut placed = self.objects.get(&held_id.raw()).ok_or(ScaffoldContractError::InvalidId)?.clone();
                transfers.push(GripTransfer {
                    object: held_id,
                    previous_owner: placed.carried_by,
                    new_owner: None,
                    previous_position: placed.position,
                    new_position: position,
                    kind: GripTransferKind::Placed,
                });
                placed.grounded_physical.velocity = subtract(position, placed.position);
                placed.position = position;
                placed.carried_by = None;
                placed.activity_hold = false;
                touched.push(held_id);
                staged_placement = Some((held_id, placed));
            }
            let actor = self.objects.get(&agent.raw()).ok_or(ScaffoldContractError::InvalidId)?;
            let carry_grip = self.carry_grip(actor.position, actor.body_yaw);
            carry_grip.validate()?;
            grip = Some(carry_grip);
            transfers.push(GripTransfer {
                object: target,
                previous_owner: None,
                new_owner: Some(command.organism_id),
                previous_position: target_prev_pos,
                new_position: carry_grip,
                kind: GripTransferKind::Acquired,
            });
            if finished {
                transfers.push(GripTransfer {
                    object: target,
                    previous_owner: Some(command.organism_id),
                    new_owner: None,
                    previous_position: carry_grip,
                    new_position: carry_grip,
                    kind: GripTransferKind::Consumed,
                });
            }
            touched.push(target);
            // Real pickup + first normal bite pays manipulation pickup effort (matching Grab/swap).
            profile.energy = (profile.energy - 0.03).clamp(-1.0, 1.0);
            profile.body_event.energy = profile.energy;
            profile.homeostatic_delta.drives.brain_atp =
                (profile.homeostatic_delta.drives.brain_atp - 0.03).clamp(-1.0, 1.0);
            0.06
        } else {
            if finished {
                transfers.push(GripTransfer {
                    object: target,
                    previous_owner: Some(command.organism_id),
                    new_owner: None,
                    previous_position: target_prev_pos,
                    new_position: target_prev_pos,
                    kind: GripTransferKind::Consumed,
                });
            }
            touched.push(target);
            0.03
        };
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(PhysicalContactKind::Consumed, Some(target), Vec3f::ZERO, effort)?,
            profile,
            touched,
        )?;
        // No fallible work after finish_action commits interval velocity.
        let _ = self.island_bite(command.organism_id, target);
        if let Some((held_id, placed)) = staged_placement {
            self.toy_rolls.remove(&held_id.raw());
            self.objects.insert(held_id.raw(), placed);
        }
        let target_obj = self.objects.get_mut(&target.raw()).expect("validated food target exists");
        if let Some(carry_grip) = grip {
            target_obj.grounded_physical.velocity = subtract(carry_grip, target_prev_pos);
            target_obj.position = carry_grip;
            self.toy_rolls.remove(&target.raw());
            if finished {
                target_obj.consumed = true;
                target_obj.carried_by = None;
                target_obj.activity_hold = false;
            } else {
                target_obj.consumed = false;
                target_obj.carried_by = Some(command.organism_id);
                target_obj.activity_hold = true;
            }
        } else if finished {
            target_obj.consumed = true;
            target_obj.carried_by = None;
            target_obj.activity_hold = false;
        }
        self.ingestion_observations
            .insert(command.organism_id.raw(), IngestionObservation { ingested_at: self.tick, taste });
        if finished {
            self.ecology.record_consumed(target, self.tick);
            self.rebuild_ecology_metrics();
        }
        result.grip_transfers = transfers;
        Ok(result)
    }

    pub(super) fn hand_preparation_failure(
        &mut self,
        command: ActionCommand,
        target: WorldEntityId,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::MissingAffordance),
            physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.06)?,
            OutcomeProfile::missing_affordance(),
            Vec::new(),
        )
    }

    /// Stage at most two item records. All fallible receipt work completes
    /// before publishing either item; the registered transaction additionally
    /// covers biology, clocks and final joint-receipt construction.
    pub(super) fn commit_hand_transition(
        &mut self,
        command: ActionCommand,
        agent: WorldEntityId,
        target: WorldEntityId,
        placement: Option<(WorldEntityId, Vec3f)>,
        acquire: bool,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.commit_hand_transition_with_play(command, agent, target, placement, acquire, 0.0, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_hand_transition_with_play(
        &mut self,
        command: ActionCommand,
        agent: WorldEntityId,
        target: WorldEntityId,
        placement: Option<(WorldEntityId, Vec3f)>,
        acquire: bool,
        play_stimulation: f32,
        activity_hold: bool,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let actor = self.objects.get(&agent.raw()).ok_or(ScaffoldContractError::InvalidId)?;
        if actor.organism_id != Some(command.organism_id) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let grip = self.carry_grip(actor.position, actor.body_yaw);
        grip.validate()?;
        let mut staged = Vec::with_capacity(2);
        let mut transfers = Vec::with_capacity(2);
        if let Some((held, position)) = placement {
            position.validate()?;
            let mut object = self.objects.get(&held.raw()).ok_or(ScaffoldContractError::InvalidId)?.clone();
            transfers.push(GripTransfer {
                object: held,
                previous_owner: object.carried_by,
                new_owner: None,
                previous_position: object.position,
                new_position: position,
                kind: GripTransferKind::Placed,
            });
            object.grounded_physical.velocity = subtract(position, object.position);
            object.position = position;
            object.carried_by = None;
            object.activity_hold = false;
            staged.push(object);
        }
        if acquire {
            let mut object = self.objects.get(&target.raw()).ok_or(ScaffoldContractError::InvalidId)?.clone();
            transfers.push(GripTransfer {
                object: target,
                previous_owner: object.carried_by,
                new_owner: Some(command.organism_id),
                previous_position: object.position,
                new_position: grip,
                kind: GripTransferKind::Acquired,
            });
            object.grounded_physical.velocity = subtract(grip, object.position);
            object.position = grip;
            object.carried_by = Some(command.organism_id);
            object.activity_hold = activity_hold;
            staged.push(object);
        }
        let touched = staged.iter().map(|object| object.id).collect();
        let contact_target =
            if acquire { target } else { placement.map(|(held, _)| held).ok_or(ScaffoldContractError::InvalidId)? };
        let mut profile = OutcomeProfile::grab();
        profile.body_event.play_stimulation = play_stimulation;
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(PhysicalContactKind::Touch, Some(contact_target), Vec3f::ZERO, 0.06)?,
            profile,
            touched,
        )?;
        // No fallible work after finish_action's final velocity commit.
        for object in staged {
            self.toy_rolls.remove(&object.id.raw());
            self.objects.insert(object.id.raw(), object);
        }
        result.grip_transfers = transfers;
        Ok(result)
    }
    pub(super) fn hand_placement(
        &self,
        organism: OrganismId,
        held: WorldEntityId,
        acquiring: Option<WorldEntityId>,
    ) -> Option<Vec3f> {
        let agent = self.agent_for(organism).ok()?;
        let object = self.objects.get(&held.raw())?;
        if object.carried_by != Some(organism)
            || object.consumed
            || self.player_held_object() == Some(held)
            || self.player_held_object() == Some(agent.id)
        {
            return None;
        }
        let body_radius = self.locomotion_body_radius();
        let reach = (body_radius + object.radius + 0.05).clamp(CARRY_GRIP_DISTANCE, EAT_RADIUS);
        let ring = [0.0_f32, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0].into_iter().map(|degrees| {
            let yaw = agent.body_yaw + degrees.to_radians();
            add(agent.position, Vec3f::new(yaw.cos() * reach, 0.0, yaw.sin() * reach))
        });
        // The ground anchor beneath the actor is a valid last local candidate.
        // Contact radii are not mesh volumes: ordinary carry already overlaps
        // the carrier, and its newly carried target vacates its old ground slot.
        ring.chain(std::iter::once(agent.position))
            .find_map(|position| self.supported_hand_placement(agent.id, object, acquiring, position))
    }
    fn supported_hand_placement(
        &self,
        agent: WorldEntityId,
        object: &WorldObject,
        acquiring: Option<WorldEntityId>,
        mut position: Vec3f,
    ) -> Option<Vec3f> {
        position.validate().ok()?;
        if let Some(terrain) = &self.terrain {
            let surface = terrain.surface();
            // Items use grounded anchors, including underwater terrain, as in
            // editor_move_object. They do not walk: wading/slope limits must not
            // silently encode a safe-food preference. No buoyancy is invented.
            let limits =
                crate::LocomotionLimits { body_radius: object.radius, max_wading_depth: f32::MAX, max_slope: f32::MAX };
            // The held anchor may legitimately extend outside the terrain.
            // Only the destination needs ground support; the airborne path is
            // checked separately against actual solids with the item's radius.
            position = surface.resolve_move_with(position, position, limits)?;
            // Center support alone does not prove an arbitrary item's footprint
            // fits the map. The radius also governs terrain obstacle clearance.
            for (x, z) in [
                (position.x - object.radius, position.z),
                (position.x + object.radius, position.z),
                (position.x, position.z - object.radius),
                (position.x, position.z + object.radius),
            ] {
                surface.height(x, z)?;
            }
        }
        if distance(self.objects[&agent.raw()].position, position) > EAT_RADIUS
            || !self.solid_segment_clear(self.objects[&agent.raw()].position, position)
            || !self.hand_solid_sweep_clear(object, position)
        {
            return None;
        }
        // Keep the existing conservative spacing for unrelated items/peers.
        // This is placement policy, not a new universal hard-sphere model:
        // the carrier and atomically acquired target are the only exceptions.
        if self.objects.values().any(|other| {
            other.id != object.id
                && other.id != agent
                && Some(other.id) != acquiring
                && !other.consumed
                && other.kind != WorldObjectKind::Obstacle
                && other.kind != WorldObjectKind::PressurePlate
                && distance(other.position, position) <= other.radius + object.radius
        }) {
            return None;
        }
        Some(position)
    }
    fn hand_solid_sweep_clear(&self, object: &WorldObject, position: Vec3f) -> bool {
        let travel = subtract(position, object.position);
        let length = distance(position, object.position);
        if !length.is_finite() || !object.radius.is_finite() || object.radius <= 0.0 {
            return false;
        }
        let direction = if length > f32::EPSILON { scale(travel, length.recip()) } else { Vec3f::ZERO };
        if self.terrain.as_ref().is_some_and(|terrain| {
            terrain.surface().obstacles.iter().any(|bounds| {
                let expanded = [
                    bounds[0] - object.radius,
                    bounds[1] - object.radius,
                    bounds[2] + object.radius,
                    bounds[3] + object.radius,
                    bounds[4] - object.radius,
                    bounds[5] + object.radius,
                ];
                sight_box_hit(object.position, direction, expanded, length).is_some()
            })
        }) {
            return false;
        }
        self.objects.values().all(|other| {
            other.kind != WorldObjectKind::Obstacle
                || other.consumed
                || (distance(other.position, position) > other.radius.max(HEADLESS_CONTACT_RADIUS) + object.radius
                    && motion_sphere_entry(
                        object.position,
                        position,
                        other.position,
                        other.radius.max(HEADLESS_CONTACT_RADIUS) + object.radius,
                    )
                    .is_none())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ActionLegalityChecker;
    use alife_core::{ActionTarget, DurationTicks};
    const ORGANISM: OrganismId = OrganismId(1);
    fn world() -> (HeadlessWorld, WorldEntityId, WorldEntityId) {
        let mut world = HeadlessScenarioBuilder::new(191_019)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("meal", Vec3f::new(1.1, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let food = world.entity_id("meal").unwrap();
        let ball = world.spawn_toy("ball", Vec3f::new(0.7, 0.0, 0.0), true).unwrap();
        (world, ball, food)
    }
    fn command(action: ActionId, target: WorldEntityId) -> ActionCommand {
        ActionCommand::structured(
            ORGANISM,
            action,
            if action == ActionKind::Inspect.canonical_id() { ActionKind::Inspect } else { ActionKind::Interact },
            ActionTarget::new(Some(target), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    }
    #[test]
    fn switching_activity_places_acquires_and_takes_first_bite_atomically() {
        let (mut world, ball, food) = world();
        let food_before = world.entity(food).unwrap().position;
        let play_pickup = world.apply_command(&command(HeadlessActionIds::PLAY, ball)).unwrap();
        assert_eq!(play_pickup.phase, ActionPhase::Completed);
        assert!(play_pickup.body_event.play_stimulation > 0.0);
        assert_eq!(play_pickup.body_event.nutrition, 0.0);
        let eat = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        assert_eq!(world.check_action(&eat), crate::ActionLegality::Legal);
        let meal = world.apply_command(&eat).unwrap();
        assert_eq!(meal.command, eat);
        assert!(meal.execution.succeeded);
        assert_eq!(meal.phase, ActionPhase::Completed);
        assert_eq!(meal.execution.physical.contact, PhysicalContactKind::Consumed);
        assert_eq!(meal.execution.physical.target_entity, Some(food));
        assert_eq!(meal.execution.physical.energy_cost.raw(), 0.06);
        assert_eq!(meal.body_event.nutrition, 0.6);
        assert_eq!(meal.body_event.energy, 0.6 * 0.5 - 0.03);
        assert_eq!(meal.grip_transfers.len(), 3);
        assert_eq!(meal.grip_transfers[0].kind, GripTransferKind::Placed);
        assert_eq!(meal.grip_transfers[0].object, ball);
        assert_eq!(meal.grip_transfers[1].kind, GripTransferKind::Acquired);
        assert_eq!(meal.grip_transfers[1].object, food);
        assert_eq!(meal.grip_transfers[1].previous_position, food_before);
        assert_eq!(meal.grip_transfers[2].kind, GripTransferKind::Consumed);
        assert_eq!(meal.grip_transfers[2].object, food);
        assert_eq!(world.entity(ball).unwrap().carried_by, None);
        assert!(!world.entity(ball).unwrap().activity_hold);
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        assert!(world.entity(food).unwrap().consumed);
        assert!(!world.entity(food).unwrap().activity_hold);
        assert!(world.ingestion_observations.contains_key(&ORGANISM.raw()));
        let stale = world.apply_command(&eat).unwrap();
        assert!(!stale.execution.succeeded);
        assert_eq!(stale.body_event.nutrition, 0.0);
    }

    #[test]
    fn unsafe_swap_eat_rejects_atomically_and_preserves_old_hold_and_loose_food() {
        let (mut world, ball, food) = world();
        world.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap();
        // Surround the actor with obstacles outside the grip corridor so no local
        // hand_placement slot is available for the held ball.
        world.terrain = Some(
            crate::WorldTerrain::new(
                crate::TerrainData {
                    width: 3,
                    depth: 3,
                    origin_x: -0.05,
                    origin_z: -0.05,
                    spacing: 0.05,
                    heights: vec![0.0; 9],
                    obstacles: Vec::new(),
                    water_level: None,
                },
                crate::LocomotionLimits::default(),
            )
            .unwrap(),
        );
        let eat = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        assert_eq!(world.check_action(&eat), crate::ActionLegality::BlockedByWorldState);
        let failed = world.apply_command(&eat).unwrap();
        assert!(!failed.execution.succeeded);
        assert_eq!(failed.phase, ActionPhase::Attempt);
        assert_eq!(failed.body_event.nutrition, 0.0);
        assert!(failed.grip_transfers.is_empty());
        assert_eq!(world.entity(ball).unwrap().carried_by, Some(ORGANISM));
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        assert!(!world.entity(food).unwrap().consumed);
        assert!(!world.ingestion_observations.contains_key(&ORGANISM.raw()));
    }
    fn register(world: &mut HeadlessWorld) -> WorldEntityId {
        let agent = world.agent_entity_id(ORGANISM).unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            0xE10_3601,
            alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(ORGANISM, agent, genome, phenotype, biology, Tick::ZERO).unwrap(),
            )
            .unwrap();
        agent
    }

    #[test]
    fn registered_play_preparation_and_eat_swap_receipts_and_rollback_preserve_exact_state() {
        let (mut world, ball, food) = world();
        let agent = register(&mut world);
        let bundle = |world: &HeadlessWorld, action, target, sequence| {
            MotorCommandBundle::new(
                ORGANISM,
                alife_core::ExperienceSequenceId(sequence),
                world.tick(),
                vec![alife_core::channel_command_for_action(MotorChannel::Manipulation, &command(action, target))
                    .unwrap()],
            )
            .unwrap()
        };
        // Play on a reachable mobile ball acquires and plays immediately.
        let play = bundle(&world, HeadlessActionIds::PLAY, ball, 1);
        let before = world.canonical_signature_digest().unwrap();
        let mut failed = world.clone();
        failed.inject_post_action_failure();
        assert!(failed.apply_registered_motor_bundle(&play, agent).is_err());
        failed.injected_post_action_failure = false;
        assert_eq!(failed.canonical_signature_digest().unwrap(), before);
        let pickup = world.apply_registered_motor_bundle(&play, agent).unwrap();
        assert_eq!(pickup.channel_receipts[0].phase, ActionPhase::Completed);
        assert!(pickup.channel_receipts[0].play_stimulation > 0.0);
        assert_eq!(pickup.grip_transfers[0].kind, GripTransferKind::Acquired);
        assert_eq!(pickup.grip_transfers, pickup.channel_receipts[0].grip_transfers);
        assert_eq!(pickup.body_event.investigation, 0.0);
        assert!(world.entity(ball).unwrap().activity_hold);
        world.try_advance_tick().unwrap();
        let play = bundle(&world, HeadlessActionIds::PLAY, ball, 2);
        let played = world.apply_registered_motor_bundle(&play, agent).unwrap();
        assert_eq!(played.channel_receipts[0].phase, ActionPhase::Completed);
        assert!(played.channel_receipts[0].play_stimulation > 0.0);
        world.try_advance_tick().unwrap();
        // Deliberate Eat on reachable loose food atomically swaps ball -> food and takes first normal bite.
        let eat = bundle(&world, HeadlessActionIds::EAT, food, 3);
        let before = world.canonical_signature_digest().unwrap();
        let mut failed = world.clone();
        failed.inject_post_action_failure();
        assert!(failed.apply_registered_motor_bundle(&eat, agent).is_err());
        failed.injected_post_action_failure = false;
        assert_eq!(failed.canonical_signature_digest().unwrap(), before);
        let eaten = world.apply_registered_motor_bundle(&eat, agent).unwrap();
        assert_eq!(eaten.channel_receipts[0].command.primitive, HeadlessActionIds::EAT);
        assert_eq!(eaten.channel_receipts[0].phase, ActionPhase::Completed);
        assert_eq!(eaten.channel_receipts[0].physical.contact, PhysicalContactKind::Consumed);
        assert_eq!(eaten.grip_transfers.len(), 3);
        assert_eq!(eaten.grip_transfers[0].object, ball);
        assert_eq!(eaten.grip_transfers[0].kind, GripTransferKind::Placed);
        assert_eq!(eaten.grip_transfers[1].kind, GripTransferKind::Acquired);
        assert_eq!(eaten.grip_transfers[1].object, food);
        assert_eq!(eaten.grip_transfers[2].kind, GripTransferKind::Consumed);
        assert_eq!(eaten.grip_transfers[2].object, food);
        assert_eq!(eaten.joint.execution.target_entity, Some(food));
        assert_eq!(eaten.body_event.nutrition, 0.6);
        assert_eq!(eaten.body_event.investigation, 0.0);
        assert_eq!(world.entity(ball).unwrap().carried_by, None);
        assert!(world.entity(food).unwrap().consumed);
        assert_eq!(world.entity(food).unwrap().carried_by, None);
    }

    #[test]
    fn joint_locomotion_precedes_exact_target_swap_and_first_bite_with_single_biology_advance() {
        let (mut world, held, food) = world();
        let actor = register(&mut world);
        world.apply_command(&command(HeadlessActionIds::GRAB, held)).unwrap();
        // Require a real move, but stay within one embodiment-adapted interval.
        // The previous 1.4-unit fixture remained unreachable after that move.
        let target_before = Vec3f::new(EAT_RADIUS + MOVE_STEP * 0.1, 0.0, 0.0);
        world.objects.get_mut(&food.raw()).unwrap().position = target_before;
        let actor_before = world.entity(actor).unwrap().position;
        assert!(distance(actor_before, target_before) > EAT_RADIUS);
        assert!(!world.physical_contact_reachable(actor_before, target_before));
        let eat = command(HeadlessActionIds::EAT, food);
        assert_eq!(world.check_action(&eat), crate::ActionLegality::BlockedByWorldState);
        let approach = HeadlessWorldCommand::approach(ORGANISM, food).unwrap();
        let before_tick = world.tick();
        let bundle = MotorCommandBundle::new(
            ORGANISM,
            alife_core::ExperienceSequenceId(1),
            before_tick,
            vec![
                alife_core::channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap(),
                alife_core::channel_command_for_action(MotorChannel::Locomotion, &approach).unwrap(),
            ],
        )
        .unwrap();
        let before = world.canonical_signature_digest().unwrap();
        let mut failed = world.clone();
        failed.inject_post_action_failure();
        assert!(failed.apply_registered_motor_bundle(&bundle, actor).is_err());
        failed.injected_post_action_failure = false;
        assert_eq!(failed.canonical_signature_digest().unwrap(), before);
        let receipt = world.apply_registered_motor_bundle(&bundle, actor).unwrap();
        assert!(receipt.succeeded);
        assert_eq!(world.tick(), before_tick);
        assert_eq!(receipt.outcome_tick.raw(), before_tick.raw() + 1);
        let actor_after = world.entity(actor).unwrap().position;
        assert!(actor_after.x > actor_before.x);
        // Compare against the original loose-target pose, not its new grip pose.
        assert!(distance(actor_after, target_before) < EAT_RADIUS);
        assert!(world.physical_contact_reachable(actor_after, target_before));
        assert_eq!(receipt.channel_receipts[0].command.channel, MotorChannel::Locomotion);
        assert_eq!(receipt.channel_receipts[1].command.channel, MotorChannel::Manipulation);
        let locomotion = &receipt.channel_receipts[0];
        assert_eq!(locomotion.physical.contact, PhysicalContactKind::Moved);
        assert_eq!(locomotion.physical.displacement, subtract(actor_after, actor_before));
        let manipulation =
            receipt.channel_receipts.iter().find(|entry| entry.command.channel == MotorChannel::Manipulation).unwrap();
        assert_eq!(manipulation.phase, ActionPhase::Completed);
        assert_eq!(manipulation.physical.contact, PhysicalContactKind::Consumed);
        assert_eq!(manipulation.physical.target_entity, Some(food));
        assert_eq!(manipulation.grip_transfers.len(), 3);
        assert_eq!(manipulation.grip_transfers[0].kind, GripTransferKind::Placed);
        assert_eq!(manipulation.grip_transfers[0].object, held);
        assert_eq!(manipulation.grip_transfers[1].kind, GripTransferKind::Acquired);
        assert_eq!(manipulation.grip_transfers[1].object, food);
        assert_eq!(manipulation.grip_transfers[1].previous_position, target_before);
        assert_eq!(manipulation.grip_transfers[2].kind, GripTransferKind::Consumed);
        assert_eq!(manipulation.grip_transfers[2].object, food);
        assert_eq!(receipt.grip_transfers, manipulation.grip_transfers);
        assert_eq!(world.entity(held).unwrap().carried_by, None);
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        assert!(world.entity(food).unwrap().consumed);
        assert_eq!(receipt.body_event.nutrition, 0.6);
        assert_eq!(receipt.body_event.damage, 0.0);
        assert_eq!(
            receipt.biology_after,
            receipt
                .biology_before
                .advance(
                    receipt.outcome_tick,
                    receipt.body_event,
                    world.organism_registry.get(ORGANISM).unwrap().phenotype()
                )
                .unwrap()
        );
    }
}
