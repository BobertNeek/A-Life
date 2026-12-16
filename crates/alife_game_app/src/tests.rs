use crate::prelude::*;

use super::*;

#[path = "test_fixtures.rs"]
pub(crate) mod fixtures;

#[test]
fn sleep_and_pain_override_action_visual_states_without_cognitive_mutation() {
    let mut homeostasis = HomeostaticSnapshot::baseline(Tick::new(11));
    homeostasis.drives.pain = 0.80;
    let pain_visual = creature_visual_snapshot_from_parts(
        OrganismId(1),
        WorldEntityId(1),
        Vec3f::ZERO,
        None,
        None,
        &homeostasis,
        SleepPhase::Awake,
        Some(ActionKind::Move),
    )
    .unwrap();
    assert_eq!(pain_visual.animation, CreatureAnimationState::Hurt);
    assert_eq!(pain_visual.expression, CreatureExpressionState::Pained);

    let sleep_visual = creature_visual_snapshot_from_parts(
        OrganismId(1),
        WorldEntityId(1),
        Vec3f::ZERO,
        None,
        None,
        &homeostasis,
        SleepPhase::Consolidating,
        Some(ActionKind::Move),
    )
    .unwrap();
    assert_eq!(sleep_visual.animation, CreatureAnimationState::Sleeping);
    assert_eq!(sleep_visual.expression, CreatureExpressionState::Tired);
}
