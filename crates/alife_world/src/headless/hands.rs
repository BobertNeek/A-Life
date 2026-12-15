//! Physical hand preparation for the exact selected target; no activity preference.
use super::*;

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
    pub(super) fn activity_grip_available(
        &self,
        organism: OrganismId,
        target: WorldEntityId,
    ) -> bool {
        let mut held = self
            .objects
            .values()
            .filter(|object| !object.consumed && object.carried_by == Some(organism));
        let Some(object) = held.next() else {
            return true;
        };
        // Provenance is historical evidence, not a veto on physical release.
        held.next().is_none()
            && (object.id == target
                || self
                    .hand_placement(organism, object.id, Some(target))
                    .is_some())
    }

    /// Acquisition may place a previous hold in the same atomic preparation.
    /// Actual ingestion/activation still requires a later selected activity.
    pub(super) fn prepare_hands_on(
        &mut self,
        command: ActionCommand,
        agent: WorldEntityId,
        target: WorldEntityId,
        eating: bool,
    ) -> Result<Option<HeadlessActionResult>, ScaffoldContractError> {
        let object = &self.objects[&target.raw()];
        // A peer is touched in place. Only food and balls need to be picked up.
        let mobile = matches!(object.kind, WorldObjectKind::Food | WorldObjectKind::Ball);
        let already_held = object.carried_by == Some(command.organism_id);
        let valid_kind = if eating {
            object.kind == WorldObjectKind::Food
        } else {
            matches!(
                object.kind,
                WorldObjectKind::Ball | WorldObjectKind::ActivityToy | WorldObjectKind::Agent
            )
        };
        let effector = self
            .organism_registry
            .get(command.organism_id)
            .is_none_or(|record| {
                record
                    .embodiment()
                    .effector_gain(EffectorCapability::Manipulation)
                    > 0.0
            });
        let valid = valid_kind
            && effector
            && !self.objects[&agent.raw()].consumed
            && self
                .organism_registry
                .get(command.organism_id)
                .is_none_or(|record| record.lifecycle().is_alive())
            && !object.consumed
            && self.player_held_object() != Some(target)
            && object
                .carried_by
                .is_none_or(|owner| owner == command.organism_id)
            && self
                .physical_contact_reachable(self.objects[&agent.raw()].position, object.position)
            // Validate physical capability, not hidden desirability. Ingesting
            // harmful food retains its ordinary measured consequences.
            && (!mobile || self.grasp_target_is_reachable(command.organism_id, agent, target));
        if !valid {
            return self.hand_preparation_failure(command, target).map(Some);
        }
        let (held, multiple_held) = {
            let mut held = self.objects.values().filter(|object| {
                !object.consumed && object.carried_by == Some(command.organism_id)
            });
            (held.next().map(|object| object.id), held.next().is_some())
        };
        if multiple_held {
            return self.hand_preparation_failure(command, target).map(Some);
        }
        if mobile && !already_held {
            // The selected Eat/Play identity survives the compound transition.
            let mut result = self.execute_grab(command, agent)?;
            if result.execution.succeeded {
                self.objects
                    .get_mut(&target.raw())
                    .expect("acquired target exists")
                    .activity_hold = true;
                result.phase = ActionPhase::Preparation;
            }
            return Ok(Some(result));
        }
        if let Some(held) = held.filter(|held| *held != target) {
            let Some(position) = self.hand_placement(command.organism_id, held, None) else {
                return self.hand_preparation_failure(command, target).map(Some);
            };
            let mut result =
                self.commit_hand_transition(command, agent, target, Some((held, position)), false)?;
            result.phase = ActionPhase::Preparation;
            return Ok(Some(result));
        }
        Ok(None)
    }

    fn hand_preparation_failure(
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
        let actor = self
            .objects
            .get(&agent.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        if actor.organism_id != Some(command.organism_id) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let grip = Self::carry_grip(actor.position, actor.body_yaw);
        grip.validate()?;
        let mut staged = Vec::with_capacity(2);
        let mut transfers = Vec::with_capacity(2);
        if let Some((held, position)) = placement {
            position.validate()?;
            let mut object = self
                .objects
                .get(&held.raw())
                .ok_or(ScaffoldContractError::InvalidId)?
                .clone();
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
            let mut object = self
                .objects
                .get(&target.raw())
                .ok_or(ScaffoldContractError::InvalidId)?
                .clone();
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
            object.activity_hold = false;
            staged.push(object);
        }
        let touched = staged.iter().map(|object| object.id).collect();
        let contact_target = if acquire {
            target
        } else {
            placement
                .map(|(held, _)| held)
                .ok_or(ScaffoldContractError::InvalidId)?
        };
        let mut result = self.finish_action(
            command,
            true,
            None,
            physical(
                PhysicalContactKind::Touch,
                Some(contact_target),
                Vec3f::ZERO,
                0.06,
            )?,
            OutcomeProfile::grab(),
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
        let ring = [0.0_f32, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0]
            .into_iter()
            .map(|degrees| {
                let yaw = agent.body_yaw + degrees.to_radians();
                add(
                    agent.position,
                    Vec3f::new(yaw.cos() * reach, 0.0, yaw.sin() * reach),
                )
            });
        // The ground anchor beneath the actor is a valid last local candidate.
        // Contact radii are not mesh volumes: ordinary carry already overlaps
        // the carrier, and its newly carried target vacates its old ground slot.
        ring.chain(std::iter::once(agent.position))
            .find_map(|position| {
                self.supported_hand_placement(agent.id, object, acquiring, position)
            })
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
            let limits = crate::LocomotionLimits {
                body_radius: object.radius,
                max_wading_depth: f32::MAX,
                max_slope: f32::MAX,
            };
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
        let direction = if length > f32::EPSILON {
            scale(travel, length.recip())
        } else {
            Vec3f::ZERO
        };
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
                || (distance(other.position, position)
                    > other.radius.max(HEADLESS_CONTACT_RADIUS) + object.radius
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
        let ball = world
            .spawn_toy("ball", Vec3f::new(0.7, 0.0, 0.0), true)
            .unwrap();
        (world, ball, food)
    }

    fn command(action: ActionId, target: WorldEntityId) -> ActionCommand {
        ActionCommand::structured(
            ORGANISM,
            action,
            if action == ActionKind::Inspect.canonical_id() {
                ActionKind::Inspect
            } else {
                ActionKind::Interact
            },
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

    fn assert_no_activity(result: &HeadlessActionResult) {
        assert_eq!(result.body_event.nutrition, 0.0);
        assert_eq!(result.body_event.play_stimulation, 0.0);
        assert_eq!(result.body_event.investigation, 0.0);
    }

    fn material_objects(world: &HeadlessWorld) -> Vec<WorldObject> {
        let mut objects = world.object_snapshots();
        // A new stationary interval clears previous velocity. Failure must
        // preserve every material/ownership field, not stale interval motion.
        for object in &mut objects {
            object.grounded_physical.velocity = Vec3f::ZERO;
        }
        objects
    }

    fn roundtrip(world: &HeadlessWorld) -> HeadlessWorld {
        let save = crate::PortableSaveFile::from_headless_world(
            "local-hands-regression",
            world,
            crate::RuntimeConfig::deterministic_default(
                world.seed(),
                alife_core::BrainScaleTier::Nano512,
            ),
            crate::AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        let json = serde_json::to_string(&save).unwrap();
        let save: crate::PortableSaveFile = serde_json::from_str(&json).unwrap();
        save.restore_headless_world().unwrap()
    }

    #[test]
    fn switching_activity_places_and_acquires_atomically_before_really_eating() {
        let (mut world, ball, food) = world();
        world
            .apply_command(&command(HeadlessActionIds::PLAY, ball))
            .unwrap();
        let eat = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        assert_eq!(world.check_action(&eat), crate::ActionLegality::Legal);
        let placement = world.apply_command(&eat).unwrap();
        assert_eq!(placement.command, eat);
        assert_eq!(placement.phase, ActionPhase::Preparation);
        assert_no_activity(&placement);
        assert_eq!(placement.grip_transfers[0].kind, GripTransferKind::Placed);
        assert_eq!(placement.grip_transfers[0].object, ball);
        assert_eq!(placement.execution.physical.target_entity, Some(food));
        assert_eq!(placement.grip_transfers.len(), 2);
        assert_eq!(placement.grip_transfers[1].kind, GripTransferKind::Acquired);
        assert_eq!(placement.grip_transfers[1].object, food);
        assert_eq!(world.entity(ball).unwrap().carried_by, None);
        assert!(!world.entity(ball).unwrap().activity_hold);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(ORGANISM));
        assert!(!world.entity(food).unwrap().consumed);
        let meal = world.apply_command(&eat).unwrap();
        assert_eq!(meal.phase, ActionPhase::Completed);
        assert_eq!(
            meal.execution.physical.contact,
            PhysicalContactKind::Consumed
        );
        assert_eq!(meal.body_event.nutrition, 0.6);
        assert_eq!(meal.grip_transfers[0].kind, GripTransferKind::Consumed);
        assert_eq!(world.entity(food).unwrap().carried_by, None);
        assert!(!world.entity(food).unwrap().activity_hold);
        assert!(!world.apply_command(&eat).unwrap().execution.succeeded);
    }

    #[test]
    fn deliberate_carry_swaps_and_capacity_stays_one_after_restore() {
        let (mut world, ball, food) = world();
        world
            .apply_command(&command(HeadlessActionIds::GRAB, ball))
            .unwrap();
        assert!(!world.entity(ball).unwrap().activity_hold);
        for saved in [world.clone(), roundtrip(&world)] {
            for action in [HeadlessActionIds::EAT, HeadlessActionIds::GRAB] {
                let mut candidate = saved.clone();
                let result = candidate.apply_command(&command(action, food)).unwrap();
                assert!(result.execution.succeeded);
                assert_no_activity(&result);
                assert_eq!(result.grip_transfers.len(), 2);
                assert_eq!(candidate.entity(ball).unwrap().carried_by, None);
                assert_eq!(candidate.entity(food).unwrap().carried_by, Some(ORGANISM));
                assert_eq!(
                    candidate
                        .objects
                        .values()
                        .filter(|object| object.carried_by == Some(ORGANISM))
                        .count(),
                    1
                );
            }
        }
        let release = world
            .apply_command(&command(HeadlessActionIds::GRAB, ball))
            .unwrap();
        assert_eq!(release.grip_transfers[0].kind, GripTransferKind::Released);
        assert_eq!(release.grip_transfers.len(), 1);
        assert_eq!(world.entity(ball).unwrap().carried_by, None);
    }

    #[test]
    fn no_safe_supported_placement_keeps_old_object_without_new_activity() {
        let (mut world, ball, food) = world();
        world
            .apply_command(&command(HeadlessActionIds::PLAY, ball))
            .unwrap();
        let body_radius = world.locomotion_body_radius();
        let item_radius = world.entity(ball).unwrap().radius;
        assert!(item_radius > body_radius);
        // A map exactly as wide as the item radius admits the feet anchor.
        // Instead keep the actor supported while the item footprint cannot fit.
        let half_width = (body_radius + item_radius) * 0.5;
        assert!(half_width > body_radius && half_width < item_radius);
        world.terrain = Some(flat_terrain(half_width, None));
        world.objects.get_mut(&food.raw()).unwrap().position = Vec3f::new(0.0, 0.0, 0.1);
        let actor = world.agent_entity_id(ORGANISM).unwrap();
        assert!(world.terrain.as_ref().unwrap().walkable(0.0, 0.0));
        assert!(world.grasp_target_is_reachable(ORGANISM, actor, food));
        assert_eq!(world.hand_placement(ORGANISM, ball, Some(food)), None);
        let before = material_objects(&world);
        let result = world
            .apply_command(&command(HeadlessActionIds::EAT, food))
            .unwrap();
        assert!(!result.execution.succeeded);
        assert_no_activity(&result);
        assert_eq!(material_objects(&world), before);
    }

    #[test]
    fn explicit_grab_cannot_steal_player_hold() {
        let (mut world, ball, _) = world();
        world.begin_player_hold(ball).unwrap();
        let before = world.object_snapshots();
        assert!(
            !world
                .apply_command(&command(HeadlessActionIds::GRAB, ball))
                .unwrap()
                .execution
                .succeeded
        );
        assert_eq!(world.object_snapshots(), before);
        assert_eq!(world.player_held_object(), Some(ball));
    }

    fn register(world: &mut HeadlessWorld) -> WorldEntityId {
        let agent = world.agent_entity_id(ORGANISM).unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            0xE10_3601,
            alife_core::FoundationGeneticIdentity::new(
                10,
                1,
                7,
                alife_core::BrainCapacityClass::N512_ID,
            )
            .unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(ORGANISM, agent, genome, phenotype, biology, Tick::ZERO)
                    .unwrap(),
            )
            .unwrap();
        agent
    }

    #[test]
    fn registered_preparation_receipts_and_rollback_preserve_exact_possession() {
        let (mut world, ball, food) = world();
        let agent = register(&mut world);
        let bundle = |world: &HeadlessWorld, action, target, sequence| {
            MotorCommandBundle::new(
                ORGANISM,
                alife_core::ExperienceSequenceId(sequence),
                world.tick(),
                vec![alife_core::channel_command_for_action(
                    MotorChannel::Manipulation,
                    &command(action, target),
                )
                .unwrap()],
            )
            .unwrap()
        };
        let play = bundle(&world, HeadlessActionIds::PLAY, ball, 1);
        let before = world.canonical_signature_digest().unwrap();
        let mut failed = world.clone();
        failed.inject_post_action_failure();
        assert!(failed.apply_registered_motor_bundle(&play, agent).is_err());
        failed.injected_post_action_failure = false;
        assert_eq!(failed.canonical_signature_digest().unwrap(), before);
        let pickup = world.apply_registered_motor_bundle(&play, agent).unwrap();
        assert_eq!(pickup.channel_receipts[0].phase, ActionPhase::Preparation);
        assert_eq!(pickup.channel_receipts[0].play_stimulation, 0.0);
        assert_eq!(pickup.grip_transfers[0].kind, GripTransferKind::Acquired);
        assert_eq!(
            pickup.grip_transfers,
            pickup.channel_receipts[0].grip_transfers
        );
        assert_eq!(pickup.body_event.investigation, 0.0);
        assert!(world.entity(ball).unwrap().activity_hold);
        world.try_advance_tick().unwrap();
        let play = bundle(&world, HeadlessActionIds::PLAY, ball, 2);
        let played = world.apply_registered_motor_bundle(&play, agent).unwrap();
        assert_eq!(played.channel_receipts[0].phase, ActionPhase::Completed);
        assert!(played.channel_receipts[0].play_stimulation > 0.0);
        world.try_advance_tick().unwrap();
        let eat = bundle(&world, HeadlessActionIds::EAT, food, 3);
        let before = world.canonical_signature_digest().unwrap();
        let mut failed = world.clone();
        failed.inject_post_action_failure();
        assert!(failed.apply_registered_motor_bundle(&eat, agent).is_err());
        failed.injected_post_action_failure = false;
        assert_eq!(failed.canonical_signature_digest().unwrap(), before);
        let placed = world.apply_registered_motor_bundle(&eat, agent).unwrap();
        assert_eq!(
            placed.channel_receipts[0].command.primitive,
            HeadlessActionIds::EAT
        );
        assert_eq!(placed.channel_receipts[0].phase, ActionPhase::Preparation);
        assert_eq!(placed.grip_transfers[0].object, ball);
        assert_eq!(placed.grip_transfers[0].kind, GripTransferKind::Placed);
        assert_eq!(placed.grip_transfers.len(), 2);
        assert_eq!(placed.grip_transfers[1].kind, GripTransferKind::Acquired);
        assert_eq!(placed.grip_transfers[1].object, food);
        assert_eq!(placed.joint.execution.target_entity, Some(food));
        assert_eq!(placed.body_event.nutrition, 0.0);
        assert_eq!(placed.body_event.investigation, 0.0);
    }

    fn flat_terrain(half_width: f32, water: Option<f32>) -> crate::WorldTerrain {
        crate::WorldTerrain::new(
            crate::TerrainData {
                width: 3,
                depth: 3,
                origin_x: -half_width,
                origin_z: -half_width,
                spacing: half_width,
                heights: vec![0.0; 9],
                obstacles: Vec::new(),
                water_level: water,
            },
            crate::LocomotionLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn joint_locomotion_precedes_exact_target_swap_and_biology_advances_once() {
        let (mut world, held, food) = world();
        let actor = register(&mut world);
        world
            .apply_command(&command(HeadlessActionIds::GRAB, held))
            .unwrap();
        // Require a real move, but stay within one embodiment-adapted interval.
        // The previous 1.4-unit fixture remained unreachable after that move.
        let target_before = Vec3f::new(EAT_RADIUS + MOVE_STEP * 0.1, 0.0, 0.0);
        world.objects.get_mut(&food.raw()).unwrap().position = target_before;
        let actor_before = world.entity(actor).unwrap().position;
        assert!(distance(actor_before, target_before) > EAT_RADIUS);
        assert!(!world.physical_contact_reachable(actor_before, target_before));
        let eat = command(HeadlessActionIds::EAT, food);
        assert_eq!(
            world.check_action(&eat),
            crate::ActionLegality::BlockedByWorldState
        );
        let approach = HeadlessWorldCommand::approach(ORGANISM, food).unwrap();
        let before_tick = world.tick();
        let bundle = MotorCommandBundle::new(
            ORGANISM,
            alife_core::ExperienceSequenceId(1),
            before_tick,
            vec![
                alife_core::channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap(),
                alife_core::channel_command_for_action(MotorChannel::Locomotion, &approach)
                    .unwrap(),
            ],
        )
        .unwrap();
        let before = world.canonical_signature_digest().unwrap();
        let mut failed = world.clone();
        failed.inject_post_action_failure();
        assert!(failed
            .apply_registered_motor_bundle(&bundle, actor)
            .is_err());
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
        assert_eq!(
            receipt.channel_receipts[0].command.channel,
            MotorChannel::Locomotion
        );
        assert_eq!(
            receipt.channel_receipts[1].command.channel,
            MotorChannel::Manipulation
        );
        let locomotion = &receipt.channel_receipts[0];
        assert_eq!(locomotion.physical.contact, PhysicalContactKind::Moved);
        assert_eq!(
            locomotion.physical.displacement,
            subtract(actor_after, actor_before)
        );
        let manipulation = receipt
            .channel_receipts
            .iter()
            .find(|entry| entry.command.channel == MotorChannel::Manipulation)
            .unwrap();
        assert_eq!(manipulation.phase, ActionPhase::Preparation);
        assert_eq!(manipulation.physical.target_entity, Some(food));
        assert_eq!(manipulation.grip_transfers.len(), 2);
        assert_eq!(manipulation.grip_transfers[1].object, food);
        assert_eq!(
            manipulation.grip_transfers[1].previous_position,
            target_before
        );
        assert_eq!(receipt.grip_transfers, manipulation.grip_transfers);
        assert_eq!(world.entity(held).unwrap().carried_by, None);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(ORGANISM));
        assert_eq!(receipt.body_event.nutrition, 0.0);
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
