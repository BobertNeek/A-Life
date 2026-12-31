//! Physical hand manipulation and atomic Eat acquire-and-first-bite.
use super::*;
use alife_core::ContractError::InvalidId;
use alife_core::ContractResult;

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

fn transfer(
    object: WorldEntityId,
    previous_owner: Option<OrganismId>,
    new_owner: Option<OrganismId>,
    previous_position: Vec3f,
    new_position: Vec3f,
    kind: GripTransferKind,
) -> GripTransfer {
    GripTransfer { object, previous_owner, new_owner, previous_position, new_position, kind }
}

impl HeadlessWorld {
    pub(super) fn activity_grip_available(&self, organism: OrganismId, target: WorldEntityId) -> bool {
        let mut held = self.objects.values().filter(|o| !o.consumed && o.carried_by == Some(organism));
        let Some(object) = held.next() else { return true };
        held.next().is_none()
            && (object.id == target || self.hand_placement(organism, object.id, Some(target)).is_some())
    }

    fn stage_placed_object(&self, held: WorldEntityId, position: Vec3f) -> ContractResult<(WorldObject, GripTransfer)> {
        position.validate()?;
        let mut object = self.objects.get(&held.raw()).ok_or(InvalidId)?.clone();
        let xfer = transfer(held, object.carried_by, None, object.position, position, GripTransferKind::Placed);
        object.grounded_physical.velocity = subtract(position, object.position);
        object.position = position;
        object.carried_by = None;
        object.activity_hold = false;
        Ok((object, xfer))
    }

    pub(super) fn execute_eat_food(
        &mut self,
        command: ActionCommand,
        agent: WorldEntityId,
        target: WorldEntityId,
    ) -> ContractResult<HeadlessActionResult> {
        let actor = self.objects.get(&agent.raw()).ok_or(InvalidId)?;
        let object = self.objects.get(&target.raw()).ok_or(InvalidId)?;
        let already_held = object.carried_by == Some(command.organism_id);
        let reg = self.organism_registry.get(command.organism_id);
        let valid = object.kind == WorldObjectKind::Food
            && actor.organism_id == Some(command.organism_id)
            && !actor.consumed
            && reg.is_none_or(|r| {
                r.lifecycle().is_alive()
                    && r.embodiment().effector_gain(EffectorCapability::Manipulation) > 0.0
                    && r.embodiment().effector_gain(EffectorCapability::Ingestion) > 0.0
            })
            && !object.consumed
            && self.player_held_object() != Some(target)
            && object.carried_by.is_none_or(|owner| owner == command.organism_id)
            && self.physical_contact_reachable(actor.position, object.position)
            && self.grasp_target_is_reachable(command.organism_id, agent, target);
        if !valid {
            return self.hand_preparation_failure(command, target);
        }
        let mut held_iter = self.objects.values().filter(|o| !o.consumed && o.carried_by == Some(command.organism_id));
        let held = held_iter.next().map(|o| o.id);
        if held_iter.next().is_some() {
            return self.hand_preparation_failure(command, target);
        }
        let (target_prev_pos, nutrition, pain, repair, taste) = (
            object.position,
            object.nutrition,
            object.hazard_pain,
            object.ingested_repair_v1,
            object.grounded_physical.chemical[2],
        );
        let (fraction, finished) = self.island_bite_preview(target).unwrap_or((1.0, true));
        let mut profile = OutcomeProfile::food(nutrition * fraction, pain * fraction);
        profile.body_event.ingested_repair_v1 = repair * fraction;
        let (mut staged_placement, mut grip) = (None, None);
        let (mut transfers, mut touched) = (Vec::with_capacity(3), Vec::with_capacity(2));
        let effort = if !already_held {
            if let Some(held_id) = held.filter(|id| *id != target) {
                let Some(position) = self.hand_placement(command.organism_id, held_id, Some(target)) else {
                    return self.hand_preparation_failure(command, target);
                };
                let (placed, xfer) = self.stage_placed_object(held_id, position)?;
                transfers.push(xfer);
                touched.push(held_id);
                staged_placement = Some((held_id, placed));
            }
            let actor = self.objects.get(&agent.raw()).ok_or(InvalidId)?;
            let carry_grip = self.carry_grip(actor.position, actor.body_yaw);
            carry_grip.validate()?;
            grip = Some(carry_grip);
            transfers.push(transfer(
                target,
                None,
                Some(command.organism_id),
                target_prev_pos,
                carry_grip,
                GripTransferKind::Acquired,
            ));
            if finished {
                transfers.push(transfer(
                    target,
                    Some(command.organism_id),
                    None,
                    carry_grip,
                    carry_grip,
                    GripTransferKind::Consumed,
                ));
            }
            touched.push(target);
            profile.energy = (profile.energy - 0.03).clamp(-1.0, 1.0);
            profile.body_event.energy = profile.energy;
            profile.homeostatic_delta.drives.brain_atp =
                (profile.homeostatic_delta.drives.brain_atp - 0.03).clamp(-1.0, 1.0);
            0.06
        } else {
            if finished {
                transfers.push(transfer(
                    target,
                    Some(command.organism_id),
                    None,
                    target_prev_pos,
                    target_prev_pos,
                    GripTransferKind::Consumed,
                ));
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
            target_obj.consumed = finished;
            target_obj.carried_by = (!finished).then_some(command.organism_id);
            target_obj.activity_hold = !finished;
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
    ) -> ContractResult<HeadlessActionResult> {
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::MissingAffordance),
            physical(PhysicalContactKind::None, Some(target), Vec3f::ZERO, 0.06)?,
            OutcomeProfile::missing_affordance(),
            Vec::new(),
        )
    }

    pub(super) fn commit_hand_transition(
        &mut self,
        command: ActionCommand,
        agent: WorldEntityId,
        target: WorldEntityId,
        placement: Option<(WorldEntityId, Vec3f)>,
        acquire: bool,
    ) -> ContractResult<HeadlessActionResult> {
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
    ) -> ContractResult<HeadlessActionResult> {
        let actor = self.objects.get(&agent.raw()).ok_or(InvalidId)?;
        bail_if!(actor.organism_id != Some(command.organism_id), InvalidId);
        let grip = self.carry_grip(actor.position, actor.body_yaw);
        grip.validate()?;
        let (mut staged, mut transfers) = (Vec::with_capacity(2), Vec::with_capacity(2));
        if let Some((held, position)) = placement {
            let (object, xfer) = self.stage_placed_object(held, position)?;
            transfers.push(xfer);
            staged.push(object);
        }
        if acquire {
            let mut object = self.objects.get(&target.raw()).ok_or(InvalidId)?.clone();
            transfers.push(transfer(
                target,
                object.carried_by,
                Some(command.organism_id),
                object.position,
                grip,
                GripTransferKind::Acquired,
            ));
            object.grounded_physical.velocity = subtract(grip, object.position);
            object.position = grip;
            object.carried_by = Some(command.organism_id);
            object.activity_hold = activity_hold;
            staged.push(object);
        }
        let touched = staged.iter().map(|o| o.id).collect();
        let contact_target = if acquire { target } else { placement.map(|(held, _)| held).ok_or(InvalidId)? };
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
        let reach = (self.locomotion_body_radius() + object.radius + 0.05).clamp(CARRY_GRIP_DISTANCE, EAT_RADIUS);
        let outer_reach = (EAT_RADIUS - 0.10).clamp(reach, EAT_RADIUS);
        let angles = [0.0_f32, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0];
        let ring = move |radius: f32| {
            angles.into_iter().map(move |deg| {
                let yaw = agent.body_yaw + deg.to_radians();
                add(agent.position, Vec3f::new(yaw.cos() * radius, 0.0, yaw.sin() * radius))
            })
        };
        let outer = (outer_reach > reach + 0.05).then(|| ring(outer_reach)).into_iter().flatten();
        ring(reach)
            .chain(outer)
            .chain(std::iter::once(agent.position))
            .find_map(|pos| self.supported_hand_placement(agent.id, object, acquiring, pos))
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
            let limits =
                crate::LocomotionLimits { body_radius: object.radius, max_wading_depth: f32::MAX, max_slope: f32::MAX };
            position = surface.resolve_move_with(position, position, limits)?;
            if placing_egg && !terrain.walkable(position.x, position.z) {
                return None;
            }
            for (dx, dz) in [(-object.radius, 0.0), (object.radius, 0.0), (0.0, -object.radius), (0.0, object.radius)] {
                surface.height(position.x + dx, position.z + dz)?;
            }
        }
        let agent_pos = self.objects[&agent.raw()].position;
        if distance(agent_pos, position) > EAT_RADIUS
            || !self.solid_segment_clear(agent_pos, position)
            || !self.hand_solid_sweep_clear(object, position)
        {
            return None;
        }
        if self.objects.values().any(|other| {
            other.id != object.id
                && other.id != agent
                && Some(other.id) != acquiring
                && !other.consumed
                && !matches!(other.kind, WorldObjectKind::Obstacle | WorldObjectKind::PressurePlate)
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
        let (travel, length) = (subtract(position, object.position), distance(position, object.position));
        if !length.is_finite() || !object.radius.is_finite() || object.radius <= 0.0 {
            return false;
        }
        let dir = if length > f32::EPSILON { scale(travel, length.recip()) } else { Vec3f::ZERO };
        let r = object.radius;
        if self.terrain.as_ref().is_some_and(|terrain| {
            terrain.surface().obstacles.iter().any(|b| {
                let expanded = [b[0] - r, b[1] - r, b[2] + r, b[3] + r, b[4] - r, b[5] + r];
                sight_box_hit(object.position, dir, expanded, length).is_some()
            })
        }) {
            return false;
        }
        self.objects.values().all(|other| {
            other.kind != WorldObjectKind::Obstacle
                || other.consumed
                || (distance(other.position, position) > other.radius + r
                    && !other.blocks_segment(object.position, position)
                    && motion_sphere_entry(object.position, position, other.position, other.radius + r).is_none())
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
        for (dist, usable) in [
            (1.080887_f32, true),
            (1.154269, true),
            (1.221201, true),
            (EAT_RADIUS, true),
            (1.251142, false),
            (1.70, false),
        ] {
            let mut w = scene.clone();
            w.objects.get_mut(&ball.raw()).unwrap().position = Vec3f::new(dist, 0., 0.);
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
        assert!(play_pickup.body_event.play_stimulation > 0.0 && play_pickup.body_event.nutrition == 0.0);
        let eat = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        assert_eq!(world.check_action(&eat), crate::ActionLegality::Legal);
        let meal = world.apply_command(&eat).unwrap();
        assert_eq!(meal.command, eat);
        assert!(meal.execution.succeeded && meal.phase == ActionPhase::Completed);
        assert_eq!(meal.execution.physical.contact, PhysicalContactKind::Consumed);
        assert_eq!(meal.execution.physical.target_entity, Some(food));
        assert_eq!(meal.execution.physical.energy_cost.raw(), 0.06);
        assert_eq!((meal.body_event.nutrition, meal.body_event.energy), (0.6, 0.6 * 0.5 - 0.03));
        assert_eq!(meal.grip_transfers.len(), 3);
        assert_eq!((meal.grip_transfers[0].kind, meal.grip_transfers[0].object), (GripTransferKind::Placed, ball));
        assert_eq!(
            (meal.grip_transfers[1].kind, meal.grip_transfers[1].object, meal.grip_transfers[1].previous_position),
            (GripTransferKind::Acquired, food, food_before)
        );
        assert_eq!((meal.grip_transfers[2].kind, meal.grip_transfers[2].object), (GripTransferKind::Consumed, food));
        assert_eq!((world.entity(ball).unwrap().carried_by, world.entity(ball).unwrap().activity_hold), (None, false));
        let food_obj = world.entity(food).unwrap();
        assert!(food_obj.carried_by.is_none() && food_obj.consumed && !food_obj.activity_hold);
        assert!(world.ingestion_observations.contains_key(&ORGANISM.raw()));
        let stale = world.apply_command(&eat).unwrap();
        assert!(!stale.execution.succeeded && stale.body_event.nutrition == 0.0);
    }

    #[test]
    fn unsafe_swap_eat_rejects_atomically_and_preserves_old_hold_and_loose_food() {
        let (mut world, ball, food) = world();
        world.apply_command(&command(HeadlessActionIds::GRAB, ball)).unwrap();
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
        assert!(!failed.execution.succeeded && failed.phase == ActionPhase::Attempt);
        assert_eq!(failed.body_event.nutrition, 0.0);
        assert!(failed.grip_transfers.is_empty());
        assert_eq!(world.entity(ball).unwrap().carried_by, Some(ORGANISM));
        assert!(world.entity(food).unwrap().carried_by.is_none() && !world.entity(food).unwrap().consumed);
        assert!(!world.ingestion_observations.contains_key(&ORGANISM.raw()));
    }

    #[test]
    fn grabbing_hazard_cannot_bypass_contact_damage_or_withdrawal() {
        let mut world = HeadlessScenarioBuilder::new(2026_0833).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
        let actor = world.agent_entity_id(ORGANISM).unwrap();
        world.register_organism_record(test_founder_record(0xE10_3601, ORGANISM, actor)).unwrap();
        let hazard = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                hazard_pain: 0.45,
                ..WorldEditorSpawnSpec::simple(
                    "small-hazard",
                    WorldObjectKind::Hazard,
                    Vec3f::new(0.65, 0.0, 0.0),
                    0.30,
                )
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
        assert!(!receipt.voluntary.succeeded && world.entity(hazard).unwrap().carried_by.is_none());
        assert_eq!(receipt.voluntary.body_event.damage, 0.45);
        assert!(receipt.withdrawal.is_some_and(|w| w.displacement.x < 0.0));
        world.objects.get_mut(&hazard.raw()).unwrap().carried_by = Some(ORGANISM);
        world.sync_carried_pose(ORGANISM).unwrap();
        let released = world.apply_command(&command(HeadlessActionIds::GRAB, hazard)).unwrap();
        assert!(released.execution.succeeded && world.entity(hazard).unwrap().carried_by.is_none());
    }
}
