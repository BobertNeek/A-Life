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

