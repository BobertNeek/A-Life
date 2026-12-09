//! CPU state, real raw input, world naming and addressing contracts. No GPU or OS input.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
use alife_world::{HeadlessScenarioBuilder, StableVoxelObjectRef, WorldOrganismRecord};
use bevy::{input::keyboard::Key, prelude::*};

fn world() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(21)
        .agent("founder", OrganismId(1), Vec3f::ZERO)
        .agent("Élodie", OrganismId(2), Vec3f::new(3.0, 0.0, 0.0))
        .build()
        .unwrap();
    for (label, id) in [("founder", OrganismId(1)), ("Élodie", OrganismId(2))] {
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let chemistry =
            alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO)
                .unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(
                    id,
                    world.entity_id(label).unwrap(),
                    genome,
                    phenotype,
                    chemistry,
                    Tick::ZERO,
                )
                .unwrap(),
            )
            .unwrap();
    }
    world
}
fn draft(world: &HeadlessWorld, opening: Option<bool>) -> Draft {
    Draft {
        stable_id: world.entity_id("founder").unwrap(),
        organism_id: OrganismId(1),
        original_name: "founder".into(),
        runtime_identity: SpeechRuntimeIdentity {
            authority: crate::gpu_live_runtime::LiveRuntimeSaveAuthorityView {
                save_id: "synthetic-naming".into(),
                deterministic_seed: 21,
                sensor_profile: SensorProfile::GroundedObjectSlotsV1,
                organism_ids: vec![OrganismId(1), OrganismId(2)],
            },
            started_at_tick: Tick::ZERO,
        },
        opening,
        preedit: String::new(),
        pending_input: None,
        error: None,
    }
}
fn state(world: &HeadlessWorld, opening: Option<bool>) -> ProductionConversationLineageUiState {
    let mut state = super::super::speech_completion_state_tests::state();
    open(&mut state, draft(world, opening));
    state
}
fn key(code: KeyCode, text: Option<&str>, repeat: bool) -> KeyboardInput {
    KeyboardInput {
        key_code: code,
        logical_key: match code {
            KeyCode::Enter | KeyCode::NumpadEnter => Key::Enter,
            _ => Key::Character(text.unwrap_or_default().into()),
        },
        state: ButtonState::Pressed,
        text: text.map(Into::into),
        repeat,
        window: Entity::PLACEHOLDER,
    }
}
fn selected(id: WorldEntityId) -> Fvr03ProductionVoxelSelectionResource {
    Fvr03ProductionVoxelSelectionResource {
        hovered: None,
        selected: Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            chunk: alife_world::VoxelChunkCoord::new(0, 0),
            tile: None,
        }),
    }
}

#[test]
fn opening_order_repeats_unicode_and_confirm_are_captured_without_speech() {
    for enter in [KeyCode::Enter, KeyCode::NumpadEnter] {
        naming_keyboard_contract(enter);
    }
}

fn naming_keyboard_contract(enter: KeyCode) {
    let world = world();
    let mut state = state(&world, Some(true));
    let keys = ButtonInput::default();
    assert!(!edit(
        &mut state,
        &keys,
        [
            key(KeyCode::KeyC, Some("shortcut"), false),
            key(KeyCode::F2, None, true),
            key(KeyCode::F2, None, false),
            key(KeyCode::KeyC, Some("é猫"), false),
            key(enter, Some("\r"), false)
        ]
        .iter(),
        None
    ));
    assert_eq!(state.input, "é猫");
    assert!(state.blocks_world_shortcuts());
    assert!(!edit(
        &mut state,
        &keys,
        [
            key(enter, None, true),
            key(KeyCode::Backspace, None, true),
            key(KeyCode::KeyC, Some("🐾"), true)
        ]
        .iter(),
        None
    ));
    assert_eq!(state.input, "é🐾");
    assert!(edit(
        &mut state,
        &keys,
        [
            key(enter, None, false),
            key(KeyCode::KeyC, Some("must not leak"), false),
            key(enter, None, false)
        ]
        .iter(),
        None
    ));
    assert_eq!(state.input, "é🐾");
    let mut world = world;
    let result = world.rename_agent(state.naming.as_ref().unwrap().stable_id, &state.input);
    complete(&mut state, result);
    assert!(state.naming.is_none() && !state.input_open && state.input.is_empty());
    assert!(
        world.audible_utterances().is_empty(),
        "confirming a name emits no speech"
    );
    assert_eq!(world.entity_id("é🐾"), Some(WorldEntityId(1)));
}

#[test]
fn pointer_opening_cancel_and_invalid_names_keep_world_atomic_and_draft_editable() {
    let mut world = world();
    let id = world.entity_id("founder").unwrap();
    let before = world.canonical_signature_digest().unwrap();
    let mut state = state(&world, Some(false));
    let keys = ButtonInput::default();
    assert!(!edit(
        &mut state,
        &keys,
        [key(KeyCode::KeyC, Some("opening click text"), false)].iter(),
        Some(composer::Control::Send)
    ));
    assert!(state.input.is_empty());
    for name in ["", "  ", "ÉLODIE", &"猫".repeat(33)] {
        state.input = name.into();
        assert!(edit(
            &mut state,
            &keys,
            [].iter(),
            Some(composer::Control::Send)
        ));
        let result = world.rename_agent(id, &state.input);
        complete(&mut state, result);
        assert!(state.input_open && state.naming.as_ref().unwrap().error.is_some());
        assert_eq!(state.input, name);
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
    }
    edit(
        &mut state,
        &keys,
        [key(KeyCode::KeyC, Some("new"), false)].iter(),
        None,
    );
    assert!(state.naming.as_ref().unwrap().error.is_none());
    let mut keys = keys;
    keys.press(KeyCode::Escape);
    assert!(!edit(
        &mut state,
        &keys,
        [key(KeyCode::Enter, None, false)].iter(),
        Some(composer::Control::Send)
    ));
    assert!(state.naming.is_none() && state.input.is_empty() && !state.input_open);
    assert_eq!(world.canonical_signature_digest().unwrap(), before);
}

#[test]
fn target_is_bound_to_stable_id_organism_and_original_canonical_name() {
    let mut world = world();
    let draft = draft(&world, None);
    assert!(target_matches(
        &draft,
        &selected(draft.stable_id),
        Some(OrganismId(1)),
        &world
    ));
    assert!(!target_matches(
        &draft,
        &selected(WorldEntityId(2)),
        Some(OrganismId(2)),
        &world
    ));
    assert!(!target_matches(
        &draft,
        &selected(draft.stable_id),
        Some(OrganismId(2)),
        &world
    ));
    world
        .rename_agent(draft.stable_id, "changed elsewhere")
        .unwrap();
    assert!(!target_matches(
        &draft,
        &selected(draft.stable_id),
        Some(OrganismId(1)),
        &world
    ));
}

#[test]
fn unicode_names_and_aliases_resolve_and_ambiguous_legacy_names_fail_closed() {
    let mut world = world();
    let id = world.entity_id("founder").unwrap();
    world.rename_agent(id, "猫 Élan").unwrap();
    for text in ["猫 ÉLAN, come", "creature 1: come"] {
        assert_eq!(named_addressee(text, &world), Ok(Some(OrganismId(1))));
    }
    assert_eq!(named_addressee("cat come", &world), Ok(None));
    let ambiguous = HeadlessScenarioBuilder::new(21)
        .agent("Pip", OrganismId(1), Vec3f::ZERO)
        .agent("PIP", OrganismId(2), Vec3f::ZERO)
        .agent("Pip Junior", OrganismId(3), Vec3f::ZERO)
        .agent("creature 1", OrganismId(4), Vec3f::ZERO)
        .build()
        .unwrap();
    for text in ["pip, come", "pip junior: come", "creature 1 come"] {
        assert!(named_addressee(text, &ambiguous).is_err(), "{text}");
    }
    assert_eq!(
        named_addressee("creature 3, come", &ambiguous),
        Ok(Some(OrganismId(3)))
    );
    assert!(ambiguous.audible_utterances().is_empty());
}
