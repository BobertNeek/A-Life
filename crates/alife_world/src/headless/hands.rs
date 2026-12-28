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
    ///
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
        let outer_reach = (EAT_RADIUS - 0.10).clamp(reach, EAT_RADIUS);
        let angles = [0.0_f32, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0];
        let ring = move |radius: f32| {
            angles.into_iter().map(move |degrees| {
                let yaw = agent.body_yaw + degrees.to_radians();
                add(agent.position, Vec3f::new(yaw.cos() * radius, 0.0, yaw.sin() * radius))
            })
        };
        let outer = (outer_reach > reach + 0.05).then(|| ring(outer_reach)).into_iter().flatten();
        // Prefer comfortable arm's-length placement, then extended reach within
        // EAT_RADIUS when standing over a large nearby item (e.g., nursery food),
        // and fall back to the ground anchor beneath the actor last.
        ring(reach)
            .chain(outer)
            .chain(std::iter::once(agent.position))
            .find_map(|position| self.supported_hand_placement(agent.id, object, acquiring, position))
    }
    fn is_island_egg(&self, id: WorldEntityId) -> bool {
        self.island_care(id).is_some_and(|care| care.kind == crate::island_dressing::IslandCareKind::Egg)
    }
    fn supported_hand_placement(
        &self,
        agent: WorldEntityId,
        object: &WorldObject,
        acquiring: Option<WorldEntityId>,
        mut position: Vec3f,
    ) -> Option<Vec3f> {
        position.validate().ok()?;
        let placing_egg = self.is_island_egg(object.id);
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
            // Eggs hatch into walkable agents; do not strand a dropped egg in
            // unwalkable water or on an unwalkable cliff.
            if placing_egg && !terrain.walkable(position.x, position.z) {
                return None;
            }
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
        // the carrier, atomically acquired target, and a deployed nest bed or
        // egg incubator cradle for an egg are the only exceptions.
        if self.objects.values().any(|other| {
            other.id != object.id
                && other.id != agent
                && Some(other.id) != acquiring
                && !other.consumed
                && other.kind != WorldObjectKind::Obstacle
                && other.kind != WorldObjectKind::PressurePlate
                && !(placing_egg
                    && other.carried_by.is_none()
                    && self.island_care(other.id).is_some_and(|care| {
                        matches!(
                            care.kind,
                            crate::island_dressing::IslandCareKind::Nest
                                | crate::island_dressing::IslandCareKind::Incubator
                        )
                    }))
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
                || (distance(other.position, position) > other.radius + object.radius
                    && !other.blocks_segment(object.position, position)
                    && motion_sphere_entry(object.position, position, other.position, other.radius + object.radius)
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
    fn shaper_ball_play_requires_range_grip_visibility_and_free_ownership() {
        let mut scene = HeadlessScenarioBuilder::new(191_020)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .agent("peer", OrganismId(2), Vec3f::new(-0.7, 0., 0.))
            .build()
            .unwrap();
        let ball = scene.spawn_toy("ball", Vec3f::new(1., 0., 0.), true).unwrap();
        let actor = scene.entity_id("actor").unwrap();
        let before = scene.entity(actor).unwrap().position;
        for (distance, usable) in [
            (1.080887_f32, true),
            (1.154269, true),
            (1.221201, true),
            (EAT_RADIUS, true),
            (1.251142, false),
            (1.70, false),
        ] {
            let mut w = scene.clone();
            w.objects.get_mut(&ball.raw()).unwrap().position = Vec3f::new(distance, 0., 0.);
            let play = w.apply_command(&command(HeadlessActionIds::PLAY, ball)).unwrap();
            assert_eq!(play.phase == ActionPhase::Completed, usable);
            assert_eq!(play.body_event.play_stimulation > 0., usable);
            assert_eq!(w.entity(ball).unwrap().carried_by, usable.then_some(ORGANISM));
            assert_eq!(w.entity(actor).unwrap().position, before);
        }
        let mut held = scene.clone();
        held.objects.get_mut(&ball.raw()).unwrap().position = Vec3f::new(-0.3, 0., 0.);
        let mut grasp = command(HeadlessActionIds::GRAB, ball);
        grasp.organism_id = OrganismId(2);
        assert_eq!(held.apply_command(&grasp).unwrap().phase, ActionPhase::Completed);
        let ball_at = held.entity(ball).unwrap().position;
        assert!(distance(before, ball_at) < EAT_RADIUS);
        let play = held.apply_command(&command(HeadlessActionIds::PLAY, ball)).unwrap();
        assert_ne!(play.phase, ActionPhase::Completed);
        assert_eq!(held.entity(ball).unwrap().carried_by, Some(OrganismId(2)));
        assert_eq!(held.entity(ball).unwrap().position, ball_at);
        let mut occluded = HeadlessScenarioBuilder::new(191_021)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .obstacle("block", Vec3f::new(0.5, 0., 0.), 0.14)
            .build()
            .unwrap();
        let other = occluded.spawn_toy("toy", Vec3f::new(1.1, 0., 0.), true).unwrap();
        let play = occluded.apply_command(&command(HeadlessActionIds::PLAY, other)).unwrap();
        assert_ne!(play.phase, ActionPhase::Completed);
        assert_eq!(occluded.entity(other).unwrap().carried_by, None);
        assert_eq!(play.body_event.play_stimulation, 0.);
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

    fn flat_terrain(obstacles: Vec<[f32; 6]>, water_level: Option<f32>) -> crate::WorldTerrain {
        crate::WorldTerrain::new(
            crate::TerrainData {
                width: 5,
                depth: 5,
                origin_x: -10.0,
                origin_z: -10.0,
                spacing: 5.0,
                heights: vec![0.0; 25],
                obstacles,
                water_level,
            },
            crate::LocomotionLimits::default(),
        )
        .unwrap()
    }

    fn sloped_shore_terrain() -> crate::WorldTerrain {
        // Gentle walkable slope in Z, dropping into unwalkable deep water at X >= 1.5.
        let width = 7;
        let depth = 7;
        let mut heights = Vec::with_capacity(width * depth);
        for j in 0..depth {
            let z = -3.0 + j as f32;
            for i in 0..width {
                let x = -3.0 + i as f32;
                let h = if x >= 1.0 { -1.5 } else { 0.4 + 0.25 * z };
                heights.push(h);
            }
        }
        crate::WorldTerrain::new(
            crate::TerrainData {
                width,
                depth,
                origin_x: -3.0,
                origin_z: -3.0,
                spacing: 1.0,
                heights,
                obstacles: vec![],
                water_level: Some(0.0),
            },
            crate::LocomotionLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn narrow_tree_clear_side_allows_reach_turn_place_while_crossed_side_and_walls_block() {
        let mut world = HeadlessScenarioBuilder::new(2026_0831)
            .agent("actor", ORGANISM, Vec3f::new(0.60, 0.0, 0.0))
            .obstacle("tree", Vec3f::ZERO, 0.32)
            .build()
            .unwrap();
        world.terrain = Some(flat_terrain(vec![], None));
        let actor = world.entity_id("actor").unwrap();
        let clear_ball = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "clear-ball".into(),
                kind: WorldObjectKind::Ball,
                organism_id: None,
                position: Vec3f::new(1.15, 0.0, 0.0),
                radius: 0.25,
                nutrition: 0.0,
                hazard_pain: 0.0,
                token_id: None,
            })
            .unwrap();
        let crossed_ball = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "crossed-ball".into(),
                kind: WorldObjectKind::Ball,
                organism_id: None,
                position: Vec3f::new(-0.40, 0.0, 0.0),
                radius: 0.25,
                nutrition: 0.0,
                hazard_pain: 0.0,
                token_id: None,
            })
            .unwrap();

        // Creature 0.60 from r=0.32 tree can walk and reach on the clear side, never across the trunk.
        assert!(world.first_motion_blocker(Vec3f::new(0.60, 0.0, 0.0), Vec3f::new(0.70, 0.0, 0.0)).is_none());
        assert!(world.physical_contact_reachable(Vec3f::new(0.60, 0.0, 0.0), Vec3f::new(1.15, 0.0, 0.0)));
        assert!(!world.physical_contact_reachable(Vec3f::new(0.60, 0.0, 0.0), Vec3f::new(-0.40, 0.0, 0.0)));
        assert!(world.can_acquire_with_grab(ORGANISM, clear_ball));
        assert!(!world.can_acquire_with_grab(ORGANISM, crossed_ball));

        assert!(!world.apply_command(&command(HeadlessActionIds::GRAB, crossed_ball)).unwrap().execution.succeeded);
        let grab = world.apply_command(&command(HeadlessActionIds::GRAB, clear_ball)).unwrap();
        assert!(grab.execution.succeeded);
        assert_eq!(world.entity(clear_ball).unwrap().carried_by, Some(ORGANISM));

        // Turning on the clear side succeeds; turning into the trunk (within 0.32 + 0.25 = 0.57) blocks.
        let turn_left =
            HeadlessWorldCommand::structured(ORGANISM, HeadlessActionIds::TURN_LEFT, ActionKind::Look, None, None)
                .unwrap();
        assert!(world.apply_command(&turn_left).unwrap().execution.succeeded);
        // Aim at 110 deg (grip dist ~0.636 > 0.57) then try turning to 130 deg (grip dist ~0.474 <= 0.57).
        world.objects.get_mut(&actor.raw()).unwrap().body_yaw = 110.0_f32.to_radians();
        world.sync_carried_pose(ORGANISM).unwrap();
        let blocked_turn = world.apply_command(&turn_left).unwrap();
        assert!(!blocked_turn.execution.succeeded);
        assert_eq!(blocked_turn.execution.failure, Some(ReferenceActionFailure::Blocked));

        // Player moving a carrying creature obeys actual obstacle + item radius without 0.75 floor.
        world.objects.get_mut(&actor.raw()).unwrap().body_yaw = 0.0;
        world.sync_carried_pose(ORGANISM).unwrap();
        world.begin_player_hold(actor).unwrap();
        world.move_player_hold(Vec3f::new(0.62, 0.0, 0.0)).unwrap();
        world.release_player_hold().unwrap();
        world.objects.get_mut(&actor.raw()).unwrap().body_yaw = std::f32::consts::PI;
        world.sync_carried_pose(ORGANISM).unwrap();
        world.begin_player_hold(actor).unwrap();
        // Moving closer while facing the tree deepens ball-trunk overlap and is rejected.
        assert!(world.move_player_hold(Vec3f::new(0.60, 0.0, 0.0)).is_err());
        world.release_player_hold().unwrap();

        // Placing back on the clear side succeeds without hitting the old 0.75 floor.
        world.objects.get_mut(&actor.raw()).unwrap().body_yaw = 0.0;
        world.sync_carried_pose(ORGANISM).unwrap();
        let release = world.apply_command(&command(HeadlessActionIds::GRAB, clear_ball)).unwrap();
        assert!(release.execution.succeeded);
        assert_eq!(world.entity(clear_ball).unwrap().carried_by, None);
        assert!(world.entity(clear_ball).unwrap().position.x > 0.60);
    }

    #[test]
    fn permanent_structures_and_hazards_resist_grab_while_legacy_holds_release_and_warmth_matches_intent() {
        let foundation =
            alife_core::FoundationWeightAsset::builtin_nano512_v1(alife_core::SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let config = crate::CanonicalNewGameConfig::phase3(2026_0832, 1).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        world.enable_island_v2_for_new_game().unwrap();
        // Set Night so lanterns radiate warmth.
        let night_offset = ((crate::ISLAND_DAY_TICKS / 2) % crate::ISLAND_DAY_TICKS) as u32;
        world.island_climate = Some(crate::IslandClimate::at(world.seed(), world.tick(), night_offset));

        let actor = world.agent_entity_id(ORGANISM).unwrap();
        let care_id = |w: &HeadlessWorld, kind: crate::island_dressing::IslandCareKind| {
            w.island_dressing_state()
                .unwrap()
                .care
                .iter()
                .find_map(|(&id, c)| (c.kind == kind).then_some(WorldEntityId(id)))
                .unwrap()
        };

        // Permanent structures (Incubator, DewBowl, Memorial) cannot be acquired with GRAB.
        let incubator = care_id(&world, crate::island_dressing::IslandCareKind::Incubator);
        let dew_bowl = care_id(&world, crate::island_dressing::IslandCareKind::DewBowl);
        let actor_pos = world.entity(actor).unwrap().position;
        let memorial_pos = Vec3f::new(actor_pos.x + 0.6, actor_pos.y, actor_pos.z);
        let memorial = world
            .spawn_island_care(
                "test-memorial".into(),
                crate::island_dressing::IslandCareKind::Memorial,
                memorial_pos,
                0.0,
                1.0,
                0,
            )
            .unwrap();

        for fixed in [incubator, dew_bowl, memorial] {
            let pos = world.entity(fixed).unwrap().position;
            let stand = [0.7, -0.7, 0.9, -0.9]
                .into_iter()
                .find_map(|dx| {
                    let p = Vec3f::new(pos.x + dx, pos.y, pos.z);
                    world.terrain().unwrap().walkable(p.x, p.z).then_some(p)
                })
                .expect("walkable spot beside fixed care structure");
            world.editor_move_object(actor, stand).unwrap();
            assert!(!world.can_acquire_with_grab(ORGANISM, fixed));
            let res = world.apply_command(&command(HeadlessActionIds::GRAB, fixed)).unwrap();
            assert!(!res.execution.succeeded);
            assert_eq!(world.entity(fixed).unwrap().carried_by, None);
        }

        // Find an open walkable spot away from pre-placed island props, terrain obstacles, and warmth sources.
        let quiet_spot = (-20..=20)
            .flat_map(|dx| (-20..=20).map(move |dz| Vec3f::new(115.0 + dx as f32, 0.0, 195.0 + dz as f32)))
            .filter_map(|p| Some(Vec3f::new(p.x, world.terrain()?.surface().height(p.x, p.z)?, p.z)))
            .find(|&p| {
                let terrain = world.terrain().unwrap();
                terrain.walkable(p.x, p.z)
                    && terrain.walkable(p.x + 1.0, p.z)
                    && !terrain.surface().obstacle_at(p.x, p.z, 1.5)
                    && world
                        .island_thermal_site(p)
                        .is_some_and(|s| !s.lantern && !s.cozy_nest && !s.near_hearth && !s.near_ember)
                    && world.objects.values().all(|o| o.consumed || distance(p, o.position) > 3.0)
            })
            .expect("open walkable spot away from pre-placed island warmth sources");
        world.editor_move_object(actor, quiet_spot).unwrap();
        world.objects.get_mut(&actor.raw()).unwrap().body_yaw = 0.0;
        let quiet_pos = world.entity(actor).unwrap().position;

        // Legacy already-held permanent structure can still be released safely via same-target GRAB.
        world.objects.get_mut(&memorial.raw()).unwrap().carried_by = Some(ORGANISM);
        world.sync_carried_pose(ORGANISM).unwrap();
        let legacy_release = world.apply_command(&command(HeadlessActionIds::GRAB, memorial)).unwrap();
        assert!(legacy_release.execution.succeeded);
        assert_eq!(world.entity(memorial).unwrap().carried_by, None);
        assert_eq!(legacy_release.grip_transfers[0].kind, GripTransferKind::Released);
        world.editor_remove_object(memorial).unwrap();

        // Portable Lantern radiates warmth when deployed AND when carried by a creature.
        // Portable Nest shelters when deployed, NOT when carried.
        let lantern = world
            .spawn_island_care(
                "test-lantern".into(),
                crate::island_dressing::IslandCareKind::Lantern,
                Vec3f::new(quiet_pos.x + 0.6, quiet_pos.y, quiet_pos.z),
                0.0,
                1.0,
                0,
            )
            .unwrap();
        assert!(world.island_thermal_site(quiet_pos).unwrap().lantern);
        assert!(world.apply_command(&command(HeadlessActionIds::GRAB, lantern)).unwrap().execution.succeeded);
        assert_eq!(world.entity(lantern).unwrap().carried_by, Some(ORGANISM));
        assert!(world.island_thermal_site(quiet_pos).unwrap().lantern);
        let bio = *world.organism_registry().get(ORGANISM).unwrap().biochemistry();
        let frame = world
            .perception_frame_draft(ORGANISM, bio.tick, SensorProfile::GroundedTerrainVisionV1, bio.homeostasis)
            .unwrap();
        assert!(frame.sensory().channels.tactile_contact[3] > 0.2);
        // Remove lantern so only the Nest tests deployed shelter semantics.
        assert!(world.apply_command(&command(HeadlessActionIds::GRAB, lantern)).unwrap().execution.succeeded);
        world.editor_remove_object(lantern).unwrap();

        let nest = world
            .spawn_island_care(
                "test-nest".into(),
                crate::island_dressing::IslandCareKind::Nest,
                Vec3f::new(quiet_pos.x + 0.5, quiet_pos.y, quiet_pos.z),
                0.0,
                1.0,
                0,
            )
            .unwrap();
        let genome = world.organism_registry.get(ORGANISM).unwrap().genome().clone();
        let habitat = world.habitats.membership(ORGANISM).unwrap().habitat_id;
        let egg = world
            .lay_island_egg(Vec3f::new(quiet_pos.x + 0.5, quiet_pos.y, quiet_pos.z + 0.2), habitat, genome, None, 0.0)
            .unwrap();
        assert!(world.island_thermal_site(quiet_pos).unwrap().cozy_nest);
        assert!(world.egg_is_sheltered(world.entity(egg).unwrap().position));
        // Carrying the Nest stops it acting as a deployed shelter for both creature and eggs.
        assert!(world.apply_command(&command(HeadlessActionIds::GRAB, nest)).unwrap().execution.succeeded);
        assert_eq!(world.entity(nest).unwrap().carried_by, Some(ORGANISM));
        assert!(!world.island_thermal_site(quiet_pos).unwrap().cozy_nest);
        assert!(!world.egg_is_sheltered(world.entity(egg).unwrap().position));
        // Setting the Nest back down restores deployed shelter.
        assert!(world.apply_command(&command(HeadlessActionIds::GRAB, nest)).unwrap().execution.succeeded);
        assert_eq!(world.entity(nest).unwrap().carried_by, None);
        assert!(world.island_thermal_site(world.entity(nest).unwrap().position).unwrap().cozy_nest);
    }

    #[test]
    fn grabbing_hazard_cannot_bypass_contact_damage_or_withdrawal() {
        let mut world = HeadlessScenarioBuilder::new(2026_0833).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
        let actor = register(&mut world);
        let hazard = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "small-hazard".into(),
                kind: WorldObjectKind::Hazard,
                organism_id: None,
                position: Vec3f::new(0.65, 0.0, 0.0),
                radius: 0.30,
                nutrition: 0.0,
                hazard_pain: 0.45,
                token_id: None,
            })
            .unwrap();
        assert!(!world.can_acquire_with_grab(ORGANISM, hazard));
        let bundle = MotorCommandBundle::new(
            ORGANISM,
            alife_core::ExperienceSequenceId(1),
            world.tick(),
            vec![alife_core::channel_command_for_action(
                MotorChannel::Manipulation,
                &command(HeadlessActionIds::GRAB, hazard),
            )
            .unwrap()],
        )
        .unwrap();
        let receipt = world.apply_registered_motor_bundle_with_shared_contact_priority(&bundle, actor).unwrap();
        assert!(!receipt.voluntary.succeeded);
        assert_eq!(world.entity(hazard).unwrap().carried_by, None);
        assert_eq!(receipt.voluntary.body_event.damage, 0.45);
        assert!(receipt.withdrawal.is_some());
        assert!(receipt.withdrawal.unwrap().displacement.x < 0.0);

        // Legacy carried hazard can still be released cleanly.
        world.objects.get_mut(&hazard.raw()).unwrap().carried_by = Some(ORGANISM);
        world.sync_carried_pose(ORGANISM).unwrap();
        let released = world.apply_command(&command(HeadlessActionIds::GRAB, hazard)).unwrap();
        assert!(released.execution.succeeded);
        assert_eq!(world.entity(hazard).unwrap().carried_by, None);
    }

    #[test]
    fn same_target_grab_release_prevents_floating_and_wall_passthrough_and_defers_honestly() {
        // 1. Player-held creature (both Y-up terrain and legacy Z-up no-terrain): must defer, never float.
        for with_terrain in [true, false] {
            let mut world =
                HeadlessScenarioBuilder::new(2026_0834).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
            if with_terrain {
                world.terrain = Some(flat_terrain(vec![], None));
            }
            let actor = world.entity_id("actor").unwrap();
            let ball = world.spawn_toy("ball", Vec3f::new(0.5, 0.0, 0.0), true).unwrap();
            assert!(world.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap().execution.succeeded);
            world.begin_player_hold(actor).unwrap();
            let lifted_ball = world.entity(ball).unwrap().position;
            let defer = world.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap();
            assert!(!defer.execution.succeeded);
            assert!(defer.grip_transfers.is_empty());
            assert_eq!(world.entity(ball).unwrap().carried_by, Some(ORGANISM));
            assert_eq!(world.entity(ball).unwrap().position, lifted_ball);
            // Save/restore while player-held preserves exact lift axis (Y-up terrain vs legacy Z-up no-terrain).
            let saved = world.save_state();
            let restored = HeadlessWorld::from_save_state(&saved).unwrap();
            assert_eq!(restored.entity(ball).unwrap().position, lifted_ball);

            world.release_player_hold().unwrap();
            let release = world.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap();
            assert!(release.execution.succeeded);
            assert_eq!(world.entity(ball).unwrap().carried_by, None);
            assert_eq!(release.grip_transfers[0].kind, GripTransferKind::Released);
            if with_terrain {
                let p = world.entity(ball).unwrap().position;
                assert!((p.y - world.terrain().unwrap().surface().height(p.x, p.z).unwrap()).abs() < 1e-5);
            }
        }

        // 2. Boxed in by walls: honest deferral with unchanged grip (no wall passthrough, no teleport).
        let mut boxed = HeadlessScenarioBuilder::new(2026_0835).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
        let ball = boxed.spawn_toy("ball", Vec3f::new(0.5, 0.0, 0.0), true).unwrap();
        assert!(boxed.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap().execution.succeeded);
        boxed.terrain = Some(flat_terrain(
            vec![
                [0.2, -2.0, 0.8, 2.0, -1.0, 2.0],
                [-0.8, -2.0, -0.2, 2.0, -1.0, 2.0],
                [-2.0, 0.2, 2.0, 0.8, -1.0, 2.0],
                [-2.0, -0.8, 2.0, -0.2, -1.0, 2.0],
            ],
            None,
        ));
        let before_pos = boxed.entity(ball).unwrap().position;
        let defer = boxed.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap();
        assert!(!defer.execution.succeeded);
        assert_eq!(boxed.entity(ball).unwrap().carried_by, Some(ORGANISM));
        assert_eq!(boxed.entity(ball).unwrap().position, before_pos);

        // 3. Single forward wall: releases cleanly on the clear side without crossing the wall.
        let mut walled = HeadlessScenarioBuilder::new(2026_0836).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
        let ball = walled.spawn_toy("ball", Vec3f::new(0.5, 0.0, 0.0), true).unwrap();
        assert!(walled.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap().execution.succeeded);
        walled.terrain = Some(flat_terrain(vec![[0.85, -2.0, 1.2, 2.0, -1.0, 2.0]], None));
        let released = walled.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap();
        assert!(released.execution.succeeded);
        assert_eq!(walled.entity(ball).unwrap().carried_by, None);
        assert!(walled.entity(ball).unwrap().position.x <= 0.55);
    }

    #[test]
    fn dense_grove_swaps_and_feet_release_and_dropped_protected_eggs_respect_terrain() {
        // Dense grove of narrow r=0.32 trees at radius 0.95 blocks all ring slots (0.45 <= 0.32+0.25)
        // while feet at (0,0,0) has 0.95 > 0.57 clearance.
        let mut grove = HeadlessScenarioBuilder::new(2026_0837).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
        grove.terrain = Some(flat_terrain(vec![], None));
        for (idx, deg) in [0.0_f32, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0].into_iter().enumerate() {
            let rad = deg.to_radians();
            grove
                .editor_spawn_object(WorldEditorSpawnSpec {
                    label: format!("tree-{idx}"),
                    kind: WorldObjectKind::Obstacle,
                    organism_id: None,
                    position: Vec3f::new(rad.cos() * 0.95, 0.0, rad.sin() * 0.95),
                    radius: 0.32,
                    nutrition: 0.0,
                    hazard_pain: 0.0,
                    token_id: None,
                })
                .unwrap();
        }
        let first = grove
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "ball-a".into(),
                kind: WorldObjectKind::Ball,
                organism_id: None,
                position: Vec3f::new(0.45, 0.0, 0.0),
                radius: 0.25,
                nutrition: 0.0,
                hazard_pain: 0.0,
                token_id: None,
            })
            .unwrap();
        assert!(grove.apply_command(&command(HeadlessActionIds::GRAB, first)).unwrap().execution.succeeded);
        // Same-target release falls back cleanly to feet (0, 0, 0) when feet are unoccupied.
        let feet_release = grove.apply_command(&command(HeadlessActionIds::GRAB, first)).unwrap();
        assert!(feet_release.execution.succeeded);
        assert_eq!(grove.entity(first).unwrap().carried_by, None);
        assert_eq!(grove.entity(first).unwrap().position, Vec3f::ZERO);
        // Re-grab and spawn a second ball within reach (0.45m, overlapping feet while unheld):
        // swap vacates the acquired target's slot so first still places cleanly at feet.
        assert!(grove.apply_command(&command(HeadlessActionIds::GRAB, first)).unwrap().execution.succeeded);
        let second = grove
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "ball-b".into(),
                kind: WorldObjectKind::Ball,
                organism_id: None,
                position: Vec3f::new(0.0, 0.0, 0.45),
                radius: 0.25,
                nutrition: 0.0,
                hazard_pain: 0.0,
                token_id: None,
            })
            .unwrap();
        // While ball-b sits 0.45m from feet (<= 0.25 + 0.25), same-target release honestly defers.
        let crowded_defer = grove.apply_command(&command(HeadlessActionIds::GRAB, first)).unwrap();
        assert!(!crowded_defer.execution.succeeded);
        assert_eq!(grove.entity(first).unwrap().carried_by, Some(ORGANISM));
        let swap = grove.apply_command(&command(HeadlessActionIds::GRAB, second)).unwrap();
        assert!(swap.execution.succeeded);
        assert_eq!(grove.entity(first).unwrap().carried_by, None);
        assert_eq!(grove.entity(first).unwrap().position, Vec3f::ZERO);
        assert_eq!(grove.entity(second).unwrap().carried_by, Some(ORGANISM));

        // Dropped protected eggs respect sloped walkable terrain and never drop into unwalkable water.
        let foundation =
            alife_core::FoundationWeightAsset::builtin_nano512_v1(alife_core::SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let config = crate::CanonicalNewGameConfig::phase3(2026_0838, 1).unwrap();
        let mut egg_world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        egg_world.enable_island_v2_for_new_game().unwrap();
        // Replace terrain with deterministic sloped shoreline (walkable slope on x < 1.0, deep water on x >= 1.0).
        egg_world.terrain = Some(sloped_shore_terrain());
        let actor = egg_world.agent_entity_id(ORGANISM).unwrap();
        // Walkable gentle slope for x <= 0.0; steep drop into deep water for x > 0.0.
        let shore_stand = Vec3f::new(-0.05, 0.0, 0.0);
        egg_world.editor_move_object(actor, shore_stand).unwrap();
        egg_world.objects.get_mut(&actor.raw()).unwrap().body_yaw = 0.0; // Facing steep water edge at +X.
        let genome = egg_world.organism_registry.get(ORGANISM).unwrap().genome().clone();
        let habitat = egg_world.habitats.membership(ORGANISM).unwrap().habitat_id;
        let nest = egg_world
            .spawn_island_care(
                "slope-nest".into(),
                crate::island_dressing::IslandCareKind::Nest,
                Vec3f::new(-0.20, 0.0, 0.30),
                0.0,
                1.0,
                0,
            )
            .unwrap();
        let egg = egg_world.lay_island_egg(Vec3f::new(-0.30, 0.0, 0.20), habitat, genome, None, 0.0).unwrap();
        // Clear any pre-existing distant island care objects near origin so only our shore fixture participates.
        let keep = [actor, nest, egg];
        let to_remove: Vec<_> = egg_world
            .objects
            .values()
            .filter(|o| !keep.contains(&o.id) && distance(o.position, shore_stand) < 3.0)
            .map(|o| o.id)
            .collect();
        for id in to_remove {
            let _ = egg_world.editor_remove_object(id);
        }
        assert!(egg_world.apply_command(&command(HeadlessActionIds::GRAB, egg)).unwrap().execution.succeeded);
        let dropped = egg_world.apply_command(&command(HeadlessActionIds::GRAB, egg)).unwrap();
        assert!(dropped.execution.succeeded);
        let egg_pos = egg_world.entity(egg).unwrap().position;
        let actor_pos = egg_world.entity(actor).unwrap().position;
        let terrain = egg_world.terrain().unwrap();
        assert!(terrain.walkable(egg_pos.x, egg_pos.z), "dropped egg must land on walkable ground: {egg_pos:?}");
        let expected_y = terrain.surface().height(egg_pos.x, egg_pos.z).unwrap();
        assert!((egg_pos.y - expected_y).abs() < 1e-4, "dropped egg must be grounded: {egg_pos:?} vs y={expected_y}");
        assert!(
            (egg_pos.y - actor_pos.y).abs() > 0.05,
            "dropped egg must follow slope height, not actor.y: {egg_pos:?}"
        );
        assert!(
            egg_world.egg_is_sheltered(egg_pos),
            "egg dropped beside deployed nest should be sheltered: {egg_pos:?}"
        );
        // Verify hatching from the dropped grounded egg succeeds cleanly.
        egg_world.dressing_mut().eggs.get_mut(&egg.raw()).unwrap().hatch_at = Tick::ZERO;
        egg_world.hatch_island_eggs().unwrap();
        assert!(egg_world.entity(egg).is_none());
    }
}
