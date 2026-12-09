use alife_core::{OrganismId, Vec3f};
use alife_world::{
    HeadlessScenarioBuilder, HeadlessWorld, RenameAgentError, TerrainZoneKind, MAX_AGENT_NAME_CHARS,
};

fn world() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(73_205)
        .agent("agent", OrganismId(7), Vec3f::ZERO)
        .agent("Élodie", OrganismId(8), Vec3f::new(4.0, 0.0, 0.0))
        .food("İRIS", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap()
}

#[test]
fn invalid_names_and_collisions_leave_both_world_state_and_lookup_unchanged() {
    let mut world = world();
    let id = world.entity_id("agent").unwrap();
    let before = world.canonical_signature_digest().unwrap();
    let objects = world.object_snapshots();
    for (name, error) in [
        (String::new(), RenameAgentError::EmptyName),
        (" \u{2003} ".into(), RenameAgentError::EmptyName),
        ("Pi\0p".into(), RenameAgentError::ControlCharacter),
        ("Pip\nPup".into(), RenameAgentError::ControlCharacter),
        ("\nPip\n".into(), RenameAgentError::ControlCharacter),
        ("\tPip".into(), RenameAgentError::ControlCharacter),
        ("Pip\u{7f}".into(), RenameAgentError::ControlCharacter),
        (
            "🦎".repeat(MAX_AGENT_NAME_CHARS + 1),
            RenameAgentError::TooLong {
                max_chars: MAX_AGENT_NAME_CHARS,
            },
        ),
        ("ÉLODIE".into(), RenameAgentError::NameInUse),
        // Unicode lowercase expands capital dotted I into two scalar values.
        ("i\u{307}ris".into(), RenameAgentError::NameInUse),
    ] {
        assert_eq!(world.rename_agent(id, &name), Err(error), "{name:?}");
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        assert_eq!(world.object_snapshots(), objects);
        for object in &objects {
            assert_eq!(world.entity_id(&object.label), Some(object.id));
        }
        if !objects.iter().any(|object| object.label == name.trim()) {
            assert_eq!(world.entity_id(name.trim()), None);
        }
    }
}

#[test]
fn generated_object_prefixes_are_reserved_without_mutating_world_state_or_lookup() {
    let mut world = HeadlessScenarioBuilder::new(73_206)
        .agent("agent", OrganismId(7), Vec3f::ZERO)
        .terrain_zone(
            1,
            "grove",
            TerrainZoneKind::Grove,
            Vec3f::ZERO,
            2.0,
            0.9,
            0.0,
        )
        .resource_spawn_policy("Berry", 1, 1, 2, 0.4)
        .resource_spawn_policy("İRIS", 1, 50, 2, 0.4)
        .build()
        .unwrap();
    let id = world.entity_id("agent").unwrap();
    let before = world.canonical_signature_digest().unwrap();
    let objects = world.object_snapshots();
    for name in [
        "voice-token-7",
        " VOICE-TOKEN-future ",
        "organism-999",
        "ORGANISM-future",
        "Berry-0",
        "BERRY-future",
        "i\u{307}ris-0",
    ] {
        assert_eq!(
            world.rename_agent(id, name),
            Err(RenameAgentError::ReservedName),
            "{name:?}"
        );
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        assert_eq!(world.object_snapshots(), objects);
        assert_eq!(world.entity_id("agent"), Some(id));
        assert_eq!(world.entity_id(name.trim()), None);
    }

    // The hyphen is part of each reserved prefix, so ordinary names stay usable.
    for name in ["voice-token", "organism", "Berry", "Berry Blossom"] {
        world.rename_agent(id, name).unwrap();
        assert_eq!(world.entity_id(name), Some(id));
    }
}
