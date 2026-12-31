//! Player leading is a world-owned physical constraint, never a neural action.
use super::*;

const LEAD_ARRIVAL_EPSILON: f32 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PlayerLead {
    pub(super) creature_id: WorldEntityId,
    pub(super) target: Vec3f,
}

impl HeadlessWorld {
    /// Begins or updates a world-owned hand-lead constraint toward `target`.
    /// Movement occurs only on world ticks at twice the current maximum speed; this never teleports.
    pub fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool {
        if id.validate().is_err() || target.validate().is_err() {
            return false;
        }
        if !self.can_lead_creature(id) {
            if self.player_lead.is_some_and(|lead| lead.creature_id == id) {
                self.player_lead = None;
            }
            return false;
        }
        self.player_lead = Some(PlayerLead { creature_id: id, target });
        true
    }

    /// Releases any active hand-lead constraint so neural locomotion can resume.
    pub fn stop_leading(&mut self) {
        self.player_lead = None;
    }

    /// Currently led creature entity, if the constraint is active and still valid.
    pub fn led_creature(&self) -> Option<WorldEntityId> {
        self.player_lead.map(|lead| lead.creature_id).filter(|&id| self.can_lead_creature(id))
    }

    pub(super) fn clear_lead_if_creature(&mut self, id: WorldEntityId) {
        if self.player_lead.is_some_and(|lead| lead.creature_id == id) {
            self.player_lead = None;
        }
    }

    pub(super) fn prune_invalid_lead(&mut self) {
        if self.player_lead.is_some_and(|lead| !self.can_lead_creature(lead.creature_id)) {
            self.player_lead = None;
        }
    }

    fn can_lead_creature(&self, id: WorldEntityId) -> bool {
        if self.player_hold.is_some() {
            return false;
        }
        let Some(object) = self.entity(id) else {
            return false;
        };
        let Some(organism_id) = object.organism_id else {
            return false;
        };
        object.kind == WorldObjectKind::Agent
            && !object.consumed
            && object.carried_by.is_none()
            && self.organism_registry.get(organism_id).is_none_or(|record| record.lifecycle().is_alive())
    }

    fn led_step(&self, organism_id: OrganismId) -> f32 {
        let carrying = self.objects.values().any(|object| !object.consumed && object.carried_by == Some(organism_id));
        let Some(record) = self.organism_registry.get(organism_id) else {
            let speed = voluntary_speed(alife_core::DevelopmentStage::Adult, carrying, 1.0, true);
            return 2.0 * MOVE_STEP * (speed / WALK_SPEED_UNITS_PER_SECOND);
        };
        let biology = record.biochemistry();
        let phenotype = record.phenotype();
        let embodiment = record.embodiment();
        let gain = (embodiment.effector_gain(EffectorCapability::Translation) * embodiment.proprioceptive_gain())
            .clamp(0.0, 1.0);
        if gain <= 0.0 {
            return 0.0;
        }
        let locomotor_capacity =
            biology.graph_state().locomotor_capacity(&phenotype.chemistry.biochemical).ok().flatten().map_or(
                1.0,
                |chemical| {
                    let organ = biology.body.organ(alife_core::OrganKind::Locomotor);
                    let reserve = (organ.energy / (0.5 + 0.5 * phenotype.body.metabolic_efficiency)).clamp(0.0, 1.0);
                    (chemical * reserve * organ.integrity).clamp(0.0, 1.0)
                },
            );
        let stage = crate::presentation::life_stage(phenotype, record.birth_tick(), self.tick())
            .unwrap_or(alife_core::DevelopmentStage::Adult);
        let speed = voluntary_speed(stage, carrying, 1.0, true);
        2.0 * (MOVE_STEP * gain * locomotor_capacity * (speed / WALK_SPEED_UNITS_PER_SECOND)).clamp(0.0, MOVE_STEP)
    }

    /// Test the same stride, turn, terrain and carried payload as a live hand lead.
    pub fn lead_step_blocked(&self, target: Vec3f) -> bool {
        let Some(body) = self.led_creature().and_then(|id| self.entity(id)) else { return false };
        let Some(organism_id) = body.organism_id else { return false };
        let start = body.position;
        let Some((_, yaw, step, max_step)) = self.lead_motion(organism_id, start, body.body_yaw, target) else {
            return false;
        };
        step > 1e-6
            && self
                .resolve_led_destination(organism_id, start, step_toward_planar(start, target, step), max_step, yaw)
                .is_none()
    }

    fn lead_motion(
        &self,
        organism_id: OrganismId,
        start: Vec3f,
        initial_yaw: f32,
        target: Vec3f,
    ) -> Option<(f32, f32, f32, f32)> {
        let max_step = self.led_step(organism_id);
        let dx = target.x - start.x;
        let dz = target.z - start.z;
        let planar = dx.hypot(dz);
        if !planar.is_finite() || planar <= LEAD_ARRIVAL_EPSILON || max_step <= 0.0 {
            return None;
        }
        let desired_yaw = dz.atan2(dx);
        let error = signed_turn(initial_yaw, desired_yaw);
        let turn = error.clamp(-BODY_TURN_STEP, BODY_TURN_STEP);
        let yaw = if turn == 0.0 { initial_yaw } else { signed_turn(0.0, initial_yaw + turn) };
        let taper = ((90.0 - error.to_degrees().abs()) / 60.0).clamp(0.0, 1.0);
        let step = max_step * taper;
        Some((turn, yaw, step, max_step))
    }

    fn resolve_led_destination(
        &self,
        organism_id: OrganismId,
        start: Vec3f,
        proposed: Vec3f,
        max_step: f32,
        yaw: f32,
    ) -> Option<Vec3f> {
        let bounded = self.bounded_translation_endpoint(start, proposed, max_step, 1.0)?;
        let grounded = match self.terrain.as_ref() {
            Some(terrain) => terrain.resolve_move(start, bounded)?,
            None => bounded,
        };
        let bounded = self.bounded_translation_endpoint(start, grounded, max_step, 1.0)?;
        if self.first_motion_blocker(start, bounded).is_some() {
            return None;
        }
        if !self.carried_pose_reachable(organism_id, bounded, yaw) {
            return None;
        }
        Some(bounded)
    }

    pub(super) fn advance_player_lead(&mut self) {
        let Some(lead) = self.player_lead else {
            return;
        };
        if !self.can_lead_creature(lead.creature_id) {
            self.player_lead = None;
            return;
        }
        let Some((start, initial_yaw, Some(organism_id))) = self
            .objects
            .get(&lead.creature_id.raw())
            .map(|object| (object.position, object.body_yaw, object.organism_id))
        else {
            self.player_lead = None;
            return;
        };
        let Some((turn, yaw, step, max_step)) = self.lead_motion(organism_id, start, initial_yaw, lead.target) else {
            let _ = self.commit_current_interval_velocity(organism_id, Vec3f::ZERO);
            return;
        };
        let carried_positions = self.carried_interval_positions(organism_id, None);
        if step > 1e-6 {
            // Follow the player's line, easing into the walk while the body
            // turns. Walking along the previous heading can orbit a near aim.
            let proposed = step_toward_planar(start, lead.target, step);
            if let Some(destination) = self.resolve_led_destination(organism_id, start, proposed, max_step, yaw) {
                if let Some(agent) = self.objects.get_mut(&lead.creature_id.raw()) {
                    agent.position = destination;
                    agent.body_yaw = yaw;
                    agent.local_steering = None;
                }
                let _ = self.sync_carried_pose(organism_id);
                let displacement = subtract(destination, start);
                let _ = self.commit_current_interval_velocity(organism_id, displacement);
                self.commit_carried_interval_velocity(organism_id, &carried_positions);
                return;
            }
        }
        if turn != 0.0 && self.carried_pose_reachable(organism_id, start, yaw) {
            if let Some(agent) = self.objects.get_mut(&lead.creature_id.raw()) {
                agent.body_yaw = yaw;
            }
            let _ = self.sync_carried_pose(organism_id);
            let _ = self.commit_current_interval_velocity(organism_id, Vec3f::ZERO);
            self.commit_carried_interval_velocity(organism_id, &carried_positions);
        } else {
            let _ = self.commit_current_interval_velocity(organism_id, Vec3f::ZERO);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        create_canonical_new_game, CanonicalNewGameConfig, FoodVariety, HeadlessScenarioBuilder, LocomotionLimits,
        TerrainData, WorldTerrain,
    };
    use alife_core::{
        ActionTarget, DurationTicks, ExperienceSequenceId, FoundationWeightAsset, MotorChannel, MotorCommandBundle,
    };

    fn move_command(organism_id: OrganismId, target: Vec3f) -> ActionCommand {
        ActionCommand::structured(
            organism_id,
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            ActionTarget::new(None, Some(target)),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(0.9).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    }

    fn turn_left_command(organism_id: OrganismId) -> ActionCommand {
        ActionCommand::structured(
            organism_id,
            HeadlessActionIds::TURN_LEFT,
            ActionKind::Look,
            ActionTarget::new(None, None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(0.9).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    }

    fn registered_world(seed: u64) -> (HeadlessWorld, OrganismId, WorldEntityId) {
        let config = CanonicalNewGameConfig::phase3(seed, 1).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let game = create_canonical_new_game(&config, &foundation).unwrap();
        let (organism_id, entity_id) = game.world.organism_entity_ids()[0];
        (game.world, organism_id, entity_id)
    }

    fn flat_terrain(heights: Vec<f32>, obstacles: Vec<[f32; 6]>, water_level: Option<f32>) -> WorldTerrain {
        WorldTerrain::new(
            TerrainData {
                width: 2,
                depth: 2,
                origin_x: 0.0,
                origin_z: 0.0,
                spacing: 10.0,
                heights,
                obstacles,
                water_level,
            },
            LocomotionLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn leading_overrides_conflicting_neural_move_without_fake_success() {
        let (mut world, organism_id, entity_id) = registered_world(4101);
        let start = world.entity(entity_id).unwrap().position;
        let lead_target = Vec3f::new(start.x + 5.0, start.y, start.z);
        let conflict_target = Vec3f::new(start.x - 5.0, start.y, start.z);

        assert!(world.lead_by_hand(entity_id, lead_target));
        assert_eq!(world.led_creature(), Some(entity_id));
        // Beginning lead never teleports immediately.
        assert_eq!(world.entity(entity_id).unwrap().position, start);

        // Conflicting neural locomotion + intact LookLeft channel in one motor bundle.
        let bundle = MotorCommandBundle::new(
            organism_id,
            ExperienceSequenceId::new(1).unwrap(),
            world.tick(),
            vec![
                ChannelCommand::new(
                    MotorChannel::Locomotion,
                    ActionKind::Move.canonical_id(),
                    Some(ActionTarget::new(None, Some(conflict_target))),
                    Vec3f::new(-1.0, 0.0, 0.0),
                    Intensity::new(1.0).unwrap(),
                    DurationTicks::new(1),
                    0.0,
                    Confidence::new(0.95).unwrap(),
                    0,
                )
                .unwrap(),
                ChannelCommand::new(
                    MotorChannel::Orientation,
                    HeadlessActionIds::LOOK_LEFT,
                    None,
                    Vec3f::ZERO,
                    Intensity::new(1.0).unwrap(),
                    DurationTicks::new(1),
                    0.0,
                    Confidence::new(0.9).unwrap(),
                    0,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let receipt = world.apply_registered_motor_bundle(&bundle, entity_id).unwrap();
        let loco = receipt
            .channel_receipts
            .iter()
            .find(|entry| entry.command.channel == MotorChannel::Locomotion)
            .expect("locomotion receipt");
        let orient = receipt
            .channel_receipts
            .iter()
            .find(|entry| entry.command.channel == MotorChannel::Orientation)
            .expect("orientation receipt");

        // External constraint blocks neural movement truthfully: no fake success or displacement.
        assert!(!receipt.succeeded);
        assert_eq!(loco.physical.contact, PhysicalContactKind::Blocked);
        assert_eq!(loco.physical.displacement, Vec3f::ZERO);
        assert_eq!(world.entity(entity_id).unwrap().position, start);
        // Other behavior stays intact: head swivel executed normally.
        assert_eq!(orient.phase, ActionPhase::Completed);
        assert!(world.entity(entity_id).unwrap().head_yaw > 0.0);

        // Neural body turns are also blocked while led.
        let turn_blocked = world.apply_command(&turn_left_command(organism_id)).unwrap();
        assert!(!turn_blocked.execution.succeeded);
        assert_eq!(turn_blocked.execution.physical.contact, PhysicalContactKind::Blocked);
        assert_eq!(turn_blocked.execution.physical.displacement, Vec3f::ZERO);

        // Advancing the tick moves the creature along the lead toward +X, not -X.
        world.try_advance_tick().unwrap();
        let after = world.entity(entity_id).unwrap();
        assert!(after.position.x > start.x, "led creature should advance toward +X target");
        assert!(after.grounded_physical.velocity.x > 0.0);
        assert!(after.position.x - start.x <= 2.0 * MOVE_STEP + 1e-6);

        // Updating target redirects future ticks smoothly without teleporting.
        let before_redirect = after.position;
        let redirected_target = Vec3f::new(before_redirect.x, before_redirect.y, before_redirect.z + 4.0);
        assert!(world.lead_by_hand(entity_id, redirected_target));
        assert_eq!(world.entity(entity_id).unwrap().position, before_redirect);
        for _ in 0..10 {
            world.try_advance_tick().unwrap();
        }
        assert!(world.entity(entity_id).unwrap().position.z > before_redirect.z + 0.1);
    }

    #[test]
    fn releasing_leading_resumes_neural_control_and_mutual_exclusivity_and_save_clears_lead() {
        let mut world = HeadlessScenarioBuilder::new(4106).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        let id = world.entity_id("walker").unwrap();

        assert!(world.lead_by_hand(id, Vec3f::new(5.0, 0.0, 0.0)));
        // Mutually exclusive with picking up while leading.
        assert!(!world.can_begin_player_hold(id));
        assert!(world.begin_player_hold(id).is_err());

        // Conflicting neural move is blocked while leading.
        let blocked = world.apply_command(&move_command(OrganismId(1), Vec3f::new(-5.0, 0.0, 0.0))).unwrap();
        assert!(!blocked.execution.succeeded);
        assert_eq!(blocked.execution.physical.contact, PhysicalContactKind::Blocked);

        // Save/load never persists an active lead (mouse released).
        let saved = world.save_state();
        let mut restored = HeadlessWorld::from_save_state(&saved).unwrap();
        assert_eq!(restored.led_creature(), None);
        assert_eq!(restored.canonical_signature_digest().unwrap(), world.canonical_signature_digest().unwrap());
        let restored_start = restored.entity(id).unwrap().position;
        restored.try_advance_tick().unwrap();
        assert_eq!(restored.entity(id).unwrap().position, restored_start);

        // Releasing lead immediately resumes normal neural movement and pickup availability.
        world.stop_leading();
        assert_eq!(world.led_creature(), None);
        let pos_after_stop = world.entity(id).unwrap().position;
        world.try_advance_tick().unwrap();
        assert_eq!(world.entity(id).unwrap().position, pos_after_stop);

        let resumed = world.apply_command(&move_command(OrganismId(1), Vec3f::new(1.0, 0.0, 0.0))).unwrap();
        assert!(resumed.execution.succeeded);
        assert!(world.entity(id).unwrap().position.x > pos_after_stop.x);

        // Mutually exclusive in reverse: while picked up, leading is rejected.
        world.begin_player_hold(id).unwrap();
        assert!(!world.lead_by_hand(id, Vec3f::new(5.0, 0.0, 0.0)));
        assert_eq!(world.led_creature(), None);
        world.release_player_hold().unwrap();
        assert!(world.lead_by_hand(id, Vec3f::new(5.0, 0.0, 0.0)));
    }

}
