//! Ephemeral observation-only classification for failed `Eat` executions.
//!
//! Runs read-only only when `execute_eat` returns `!execution.succeeded`, at
//! that exact moment in motor execution (after earlier channels such as
//! locomotion, before later channels or post-tick ecology). Never persisted,
//! never hashed into world/checkpoint digests, and never fed into cognition.

use super::*;

/// Mutually exclusive observation-only cause recorded immediately when an
/// `Eat` execution fails (`ActionPhase::Attempt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EatFailureReason {
    /// Target entity was omitted or not present in the world at execution time.
    MissingTarget,
    /// Target entity already had `consumed == true` (eaten or composted).
    TargetConsumed,
    /// Live unconsumed food farther than `EAT_RADIUS` from the organism.
    FoodOutOfReach,
    /// Live unconsumed non-food object farther than `EAT_RADIUS` from the organism.
    NonfoodOutOfReach,
    /// Live unconsumed food within `EAT_RADIUS`, blocked by a solid obstacle segment.
    FoodSolidObstruction,
    /// Live unconsumed non-food object within `EAT_RADIUS`, blocked by a solid obstacle segment.
    NonfoodSolidObstruction,
    /// Live unconsumed non-food object within `EAT_RADIUS` on a clear segment.
    ReachableNonfood,
    /// Reachable live food, but actor is not live or lacks manipulation effector gain.
    CapabilityUnavailable,
    /// Reachable live food currently held by the player.
    HeldByPlayer,
    /// Reachable live food currently carried by another organism.
    HeldByOther,
    /// Reachable live unowned food, but a solid obstacle blocks the carry-grip path.
    GripPathObstructed,
    /// Reachable live unowned food while carrying another item with no valid placement slot.
    HandPlacementBlocked,
    /// Honest catch-all for any other failed `Eat` condition not covered above.
    Other,
}

impl EatFailureReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MissingTarget => "missing_target",
            Self::TargetConsumed => "target_consumed",
            Self::FoodOutOfReach => "food_out_of_reach",
            Self::NonfoodOutOfReach => "nonfood_out_of_reach",
            Self::FoodSolidObstruction => "food_solid_obstruction",
            Self::NonfoodSolidObstruction => "nonfood_solid_obstruction",
            Self::ReachableNonfood => "reachable_nonfood",
            Self::CapabilityUnavailable => "capability_unavailable",
            Self::HeldByPlayer => "held_by_player",
            Self::HeldByOther => "held_by_other",
            Self::GripPathObstructed => "grip_path_obstructed",
            Self::HandPlacementBlocked => "hand_placement_blocked",
            Self::Other => "other",
        }
    }
}

impl HeadlessWorld {
    /// Read-only branch classification called immediately after a failed
    /// `execute_eat`. Precedence: missing target -> already consumed ->
    /// distance (`> EAT_RADIUS`) -> solid segment obstruction (`<= EAT_RADIUS`)
    /// -> reachable non-food -> actor capability/liveness -> player/peer
    /// ownership -> carry-grip path obstruction -> held-item placement blocked
    /// -> `Other`.
    pub(super) fn classify_failed_eat(&self, command: &ActionCommand) -> EatFailureReason {
        let Some(target) = command.target_entity else {
            return EatFailureReason::MissingTarget;
        };
        let Some(object) = self.objects.get(&target.raw()) else {
            return EatFailureReason::MissingTarget;
        };
        if object.consumed {
            return EatFailureReason::TargetConsumed;
        }
        let Ok(agent) = self.agent_for(command.organism_id) else {
            return EatFailureReason::Other;
        };
        let is_food = object.kind == WorldObjectKind::Food;
        let dist = distance(agent.position, object.position);
        if !dist.is_finite() || dist > EAT_RADIUS {
            return if is_food { EatFailureReason::FoodOutOfReach } else { EatFailureReason::NonfoodOutOfReach };
        }
        if !self.solid_segment_clear(agent.position, object.position) {
            return if is_food {
                EatFailureReason::FoodSolidObstruction
            } else {
                EatFailureReason::NonfoodSolidObstruction
            };
        }
        if !is_food {
            return EatFailureReason::ReachableNonfood;
        }
        let record = self.organism_registry.get(command.organism_id);
        let agent_is_live = !agent.consumed && record.is_none_or(|record| record.lifecycle().is_alive());
        let has_manipulation_effector =
            record.is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Manipulation) > 0.0);
        let has_ingestion_effector =
            record.is_none_or(|record| record.embodiment().effector_gain(EffectorCapability::Ingestion) > 0.0);
        if !agent_is_live || !has_manipulation_effector || !has_ingestion_effector {
            return EatFailureReason::CapabilityUnavailable;
        }
        if self.player_held_object() == Some(target) {
            return EatFailureReason::HeldByPlayer;
        }
        if object.carried_by.is_some_and(|owner| owner != command.organism_id) {
            return EatFailureReason::HeldByOther;
        }
        if object.carried_by != Some(command.organism_id) {
            let grip = self.carry_grip(agent.position, agent.body_yaw);
            if !self.physical_contact_reachable(agent.position, grip)
                || !self.solid_segment_clear(object.position, grip)
            {
                return EatFailureReason::GripPathObstructed;
            }
        }
        let mut held =
            self.objects.values().filter(|item| !item.consumed && item.carried_by == Some(command.organism_id));
        let first_held = held.next().map(|item| item.id);
        let multiple_held = held.next().is_some();
        if !multiple_held {
            if let Some(held_id) = first_held.filter(|id| *id != target) {
                if self.hand_placement(command.organism_id, held_id, Some(target)).is_none() {
                    return EatFailureReason::HandPlacementBlocked;
                }
            }
        }
        EatFailureReason::Other
    }
}

#[cfg(test)]
mod tests {
    use alife_core::{ActionTarget, DurationTicks};

    use super::*;

    const ORGANISM: OrganismId = OrganismId(1);
    const PEER: OrganismId = OrganismId(2);

    fn command(
        organism: OrganismId,
        action: ActionId,
        kind: ActionKind,
        target: Option<WorldEntityId>,
    ) -> ActionCommand {
        ActionCommand::structured(
            organism,
            action,
            kind,
            ActionTarget::new(target, None),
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

    fn register(world: &mut HeadlessWorld, organism: OrganismId) -> WorldEntityId {
        let agent = world.agent_entity_id(organism).unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            0xE10_3602 + organism.raw(),
            alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(organism, agent, genome, phenotype, biology, Tick::ZERO).unwrap(),
            )
            .unwrap();
        agent
    }

    #[test]
    fn classifies_out_of_reach_obstruction_nonfood_missing_and_consumed_eat_failures() {
        let mut world = HeadlessScenarioBuilder::new(202_612)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("far-food", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .food("near-food", Vec3f::new(0.8, 0.0, 0.0), 0.6)
            .hazard("near-hazard", Vec3f::new(0.0, 0.0, 0.8), 0.35)
            .build()
            .unwrap();
        let far_food = world.entity_id("far-food").unwrap();
        let near_food = world.entity_id("near-food").unwrap();
        let near_hazard = world.entity_id("near-hazard").unwrap();
        let far_ball = world.spawn_toy("far-ball", Vec3f::new(0.0, 0.0, -2.0), true).unwrap();
        let near_ball = world.spawn_toy("near-ball", Vec3f::new(-0.8, 0.0, 0.0), true).unwrap();

        let far_food_res = world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, far_food).unwrap()).unwrap();
        assert_eq!(far_food_res.phase, ActionPhase::Attempt);
        assert_eq!(far_food_res.eat_failure, Some(EatFailureReason::FoodOutOfReach));

        let far_ball_res = world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, far_ball).unwrap()).unwrap();
        assert_eq!(far_ball_res.phase, ActionPhase::Attempt);
        assert_eq!(far_ball_res.eat_failure, Some(EatFailureReason::NonfoodOutOfReach));

        let near_ball_res = world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, near_ball).unwrap()).unwrap();
        assert_eq!(near_ball_res.phase, ActionPhase::Attempt);
        assert_eq!(near_ball_res.eat_failure, Some(EatFailureReason::ReachableNonfood));

        // Ordinary hazard contact consequences remain intact on reachable non-food Eat.
        let hazard_res = world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, near_hazard).unwrap()).unwrap();
        assert_eq!(hazard_res.phase, ActionPhase::Attempt);
        assert_eq!(hazard_res.eat_failure, Some(EatFailureReason::ReachableNonfood));
        assert_eq!(hazard_res.execution.physical.contact, PhysicalContactKind::Touch);
        assert_eq!(hazard_res.body_event.damage, 0.35);

        let no_target =
            world.apply_command(&command(ORGANISM, HeadlessActionIds::EAT, ActionKind::Interact, None)).unwrap();
        assert_eq!(no_target.phase, ActionPhase::Attempt);
        assert_eq!(no_target.eat_failure, Some(EatFailureReason::MissingTarget));

        let unknown_target =
            world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, WorldEntityId(999_999)).unwrap()).unwrap();
        assert_eq!(unknown_target.phase, ActionPhase::Attempt);
        assert_eq!(unknown_target.eat_failure, Some(EatFailureReason::MissingTarget));

        // Successful acquire-and-bite records no eat_failure; repeating Eat on consumed food records TargetConsumed.
        let eat_near = HeadlessWorldCommand::eat(ORGANISM, near_food).unwrap();
        let meal = world.apply_command(&eat_near).unwrap();
        assert_eq!(meal.phase, ActionPhase::Completed);
        assert_eq!(meal.eat_failure, None);
        assert_eq!(meal.execution.physical.contact, PhysicalContactKind::Consumed);
        assert_eq!(meal.grip_transfers.len(), 2);
        assert_eq!(meal.grip_transfers[0].kind, GripTransferKind::Acquired);
        assert_eq!(meal.grip_transfers[1].kind, GripTransferKind::Consumed);

        let already_eaten = world.apply_command(&eat_near).unwrap();
        assert_eq!(already_eaten.phase, ActionPhase::Attempt);
        assert_eq!(already_eaten.eat_failure, Some(EatFailureReason::TargetConsumed));

        // Solid obstruction within EAT_RADIUS distinguishes food vs non-food.
        let mut blocked_world = HeadlessScenarioBuilder::new(202_613)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("blocked-food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
            .obstacle("rock", Vec3f::new(0.5, 0.0, 0.0), 0.2)
            .build()
            .unwrap();
        let blocked_food = blocked_world.entity_id("blocked-food").unwrap();
        let blocked_ball = blocked_world.spawn_toy("blocked-ball", Vec3f::new(1.0, 0.0, 0.0), true).unwrap();

        let food_obs =
            blocked_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, blocked_food).unwrap()).unwrap();
        assert_eq!(food_obs.phase, ActionPhase::Attempt);
        assert_eq!(food_obs.eat_failure, Some(EatFailureReason::FoodSolidObstruction));

        let nonfood_obs =
            blocked_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, blocked_ball).unwrap()).unwrap();
        assert_eq!(nonfood_obs.phase, ActionPhase::Attempt);
        assert_eq!(nonfood_obs.eat_failure, Some(EatFailureReason::NonfoodSolidObstruction));
    }

    #[test]
    fn classifies_ownership_capability_grip_path_and_hand_placement_failures() {
        // HeldByOther: peer carries food within actor's EAT_RADIUS.
        let mut peer_world = HeadlessScenarioBuilder::new(202_614)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .agent("peer", PEER, Vec3f::new(0.6, 0.0, 0.0))
            .food("meal", Vec3f::new(0.8, 0.0, 0.0), 0.5)
            .build()
            .unwrap();
        let meal = peer_world.entity_id("meal").unwrap();
        let peer_grab =
            peer_world.apply_command(&command(PEER, HeadlessActionIds::GRAB, ActionKind::Hold, Some(meal))).unwrap();
        assert!(peer_grab.execution.succeeded);
        let held_other = peer_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, meal).unwrap()).unwrap();
        assert_eq!(held_other.phase, ActionPhase::Attempt);
        assert_eq!(held_other.eat_failure, Some(EatFailureReason::HeldByOther));

        // HeldByPlayer: player holds food lifted to z=1.3 while actor stands at z=0.5 (distance 0.8 <= EAT_RADIUS).
        let mut player_world = HeadlessScenarioBuilder::new(202_615)
            .agent("actor", ORGANISM, Vec3f::new(0.0, 0.0, 0.5))
            .food("meal", Vec3f::ZERO, 0.5)
            .build()
            .unwrap();
        let meal = player_world.entity_id("meal").unwrap();
        player_world.begin_player_hold(meal).unwrap();
        let held_player = player_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, meal).unwrap()).unwrap();
        assert_eq!(held_player.phase, ActionPhase::Attempt);
        assert_eq!(held_player.eat_failure, Some(EatFailureReason::HeldByPlayer));

        // CapabilityUnavailable: registered actor is no longer alive.
        let mut cap_world = HeadlessScenarioBuilder::new(202_616)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("meal", Vec3f::new(0.8, 0.0, 0.0), 0.5)
            .build()
            .unwrap();
        let meal = cap_world.entity_id("meal").unwrap();
        register(&mut cap_world, ORGANISM);
        cap_world.organism_registry.mark_dead(ORGANISM, Tick(1)).unwrap();
        let cap_fail = cap_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, meal).unwrap()).unwrap();
        assert_eq!(cap_fail.phase, ActionPhase::Attempt);
        assert_eq!(cap_fail.eat_failure, Some(EatFailureReason::CapabilityUnavailable));

        // GripPathObstructed: direct segment to food behind actor is clear, but carry_grip in front hits rock.
        let mut grip_world = HeadlessScenarioBuilder::new(202_617)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("behind-food", Vec3f::new(-0.8, 0.0, 0.0), 0.5)
            .obstacle("front-rock", Vec3f::new(0.45, 0.0, 0.0), 0.2)
            .build()
            .unwrap();
        let behind_food = grip_world.entity_id("behind-food").unwrap();
        let grip_fail = grip_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, behind_food).unwrap()).unwrap();
        assert_eq!(grip_fail.phase, ActionPhase::Attempt);
        assert_eq!(grip_fail.eat_failure, Some(EatFailureReason::GripPathObstructed));

        // HandPlacementBlocked: actor carries ball and unrelated crowd item blocks every placement slot.
        let mut hand_world = HeadlessScenarioBuilder::new(202_618)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("meal", Vec3f::new(0.9, 0.0, 0.0), 0.5)
            .build()
            .unwrap();
        let meal = hand_world.entity_id("meal").unwrap();
        let ball = hand_world.spawn_toy("held-ball", Vec3f::new(0.7, 0.0, 0.0), true).unwrap();
        let grab_ball = hand_world
            .apply_command(&command(ORGANISM, HeadlessActionIds::GRAB, ActionKind::Hold, Some(ball)))
            .unwrap();
        assert!(grab_ball.execution.succeeded);
        hand_world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "crowd-prop".to_string(),
                kind: WorldObjectKind::Token,
                organism_id: None,
                position: Vec3f::ZERO,
                nutrition: 0.0,
                hazard_pain: 0.0,
                radius: 1.05,
                token_id: Some(99),
            })
            .unwrap();
        let hand_fail = hand_world.apply_command(&HeadlessWorldCommand::eat(ORGANISM, meal).unwrap()).unwrap();
        assert_eq!(hand_fail.phase, ActionPhase::Attempt);
        assert_eq!(hand_fail.eat_failure, Some(EatFailureReason::HandPlacementBlocked));
    }

    #[test]
    fn motor_bundle_classifies_failed_eat_after_locomotion_without_changing_world_or_joint_outcomes() {
        let target_x = EAT_RADIUS + MOVE_STEP * 0.1;
        let mut world = HeadlessScenarioBuilder::new(202_619)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .agent("peer", PEER, Vec3f::new(target_x + CARRY_GRIP_DISTANCE, 0.0, 0.0))
            .food("meal", Vec3f::new(target_x, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        let actor = register(&mut world, ORGANISM);
        let peer_entity = world.agent_entity_id(PEER).unwrap();
        world.objects.get_mut(&peer_entity.raw()).unwrap().body_yaw = std::f32::consts::PI;
        let food = world.entity_id("meal").unwrap();
        let peer_grab =
            world.apply_command(&command(PEER, HeadlessActionIds::GRAB, ActionKind::Hold, Some(food))).unwrap();
        assert!(peer_grab.execution.succeeded);
        assert!(distance(world.entity(actor).unwrap().position, world.entity(food).unwrap().position) > EAT_RADIUS);

        let step = command(ORGANISM, HeadlessActionIds::STEP_FORWARD, ActionKind::Move, None);
        let eat = HeadlessWorldCommand::eat(ORGANISM, food).unwrap();
        let bundle = MotorCommandBundle::new(
            ORGANISM,
            alife_core::ExperienceSequenceId(1),
            world.tick(),
            vec![
                alife_core::channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap(),
                alife_core::channel_command_for_action(MotorChannel::Locomotion, &step).unwrap(),
            ],
        )
        .unwrap();

        // Rollback integrity remains byte-exact.
        let before_digest = world.canonical_signature_digest().unwrap();
        let mut rollback = world.clone();
        rollback.inject_post_action_failure();
        assert!(rollback.apply_registered_motor_bundle(&bundle, actor).is_err());
        rollback.injected_post_action_failure = false;
        assert_eq!(rollback.canonical_signature_digest().unwrap(), before_digest);

        let receipt = world.apply_registered_motor_bundle(&bundle, actor).unwrap();
        assert!(!receipt.succeeded);
        assert!(distance(world.entity(actor).unwrap().position, world.entity(food).unwrap().position) < EAT_RADIUS);
        assert_eq!(receipt.channel_receipts.len(), 2);
        assert_eq!(receipt.channel_receipts[0].command.channel, MotorChannel::Locomotion);
        assert_eq!(receipt.channel_receipts[0].phase, ActionPhase::Completed);
        assert_eq!(receipt.channel_receipts[0].eat_failure, None);
        assert_eq!(receipt.channel_receipts[1].command.channel, MotorChannel::Manipulation);
        assert_eq!(receipt.channel_receipts[1].phase, ActionPhase::Attempt);
        // Classified immediately after locomotion (in reach, held by peer), not pre-move FoodOutOfReach.
        assert_eq!(receipt.channel_receipts[1].eat_failure, Some(EatFailureReason::HeldByOther));
        assert_eq!(receipt.body_event.nutrition, 0.0);
        assert!(receipt.grip_transfers.is_empty());
    }
}
