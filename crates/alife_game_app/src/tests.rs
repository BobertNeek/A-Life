use alife_core::{ActionKind, HomeostaticSnapshot, OrganismId, SleepPhase, Tick, Vec3f, WorldEntityId};

use super::*;

#[cfg(feature = "bevy-app")]
pub(crate) use alife_live_runtime::test_fixtures as fixtures;

#[cfg(feature = "bevy-app")]
pub(crate) fn register_founder_with(
    world: &mut alife_world::HeadlessWorld,
    organism: OrganismId,
    label: &str,
    seed: u64,
    mutate: impl FnOnce(&mut alife_core::BiochemistryState),
) {
    let entity = world.entity_id(label).unwrap();
    let genome = alife_core::CreatureGenome::early_mammal_founder(
        seed,
        alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let mut bio = alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
    mutate(&mut bio);
    world
        .register_organism_record(
            alife_world::WorldOrganismRecord::new(organism, entity, genome, phenotype, bio, Tick::ZERO).unwrap(),
        )
        .unwrap();
}

#[cfg(feature = "bevy-app")]
pub(crate) fn register_founder(world: &mut alife_world::HeadlessWorld, organism: OrganismId, label: &str, seed: u64) {
    register_founder_with(world, organism, label, seed, |_| {});
}

#[cfg(feature = "bevy-app")]
pub(crate) fn obj_ref(
    kind: alife_world::StableVoxelRefKind,
    stable_id: Option<WorldEntityId>,
    x: i32,
    z: i32,
) -> alife_world::StableVoxelObjectRef {
    let tile = alife_world::VoxelTileCoord::new(x, z);
    alife_world::StableVoxelObjectRef {
        kind,
        stable_id,
        chunk: alife_world::VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    }
}

#[cfg(feature = "bevy-app")]
pub(crate) fn wheel_msg(window: bevy::prelude::Entity, y: f32) -> bevy::input::mouse::MouseWheel {
    bevy::input::mouse::MouseWheel {
        phase: bevy::input::touch::TouchPhase::Moved,
        unit: bevy::input::mouse::MouseScrollUnit::Line,
        x: 0.0,
        y,
        window,
    }
}

#[cfg(feature = "bevy-app")]
pub(crate) fn key_msg(
    key_code: bevy::prelude::KeyCode,
    state: bevy::input::ButtonState,
    text: Option<&str>,
    repeat: bool,
) -> bevy::input::keyboard::KeyboardInput {
    use bevy::input::keyboard::Key;
    bevy::input::keyboard::KeyboardInput {
        key_code,
        logical_key: match key_code {
            bevy::prelude::KeyCode::Enter | bevy::prelude::KeyCode::NumpadEnter => Key::Enter,
            bevy::prelude::KeyCode::Backspace => Key::Backspace,
            _ => Key::Character(text.unwrap_or_default().into()),
        },
        state,
        text: text.map(Into::into),
        repeat,
        window: bevy::prelude::Entity::PLACEHOLDER,
    }
}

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
