//! CPU state, real raw input, world naming and addressing contracts.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
use alife_world::{HeadlessScenarioBuilder, StableVoxelObjectRef, WorldOrganismRecord};
use bevy::input::keyboard::Key;

fn world() -> HeadlessWorld {
    let mut w = HeadlessScenarioBuilder::new(21)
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
        let pheno = genome.express().unwrap();
        let chem = alife_core::BiochemistryState::new_with_age(&pheno, Tick::ZERO, Tick::ZERO).unwrap();
        w.register_organism_record(
            WorldOrganismRecord::new(id, w.entity_id(label).unwrap(), genome, pheno, chem, Tick::ZERO).unwrap(),
        )
        .unwrap();
    }
    w
}

fn draft(w: &HeadlessWorld, opening: Option<bool>) -> Draft {
    Draft {
        stable_id: w.entity_id("founder").unwrap(),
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

fn open_state(w: &HeadlessWorld, opening: Option<bool>) -> ProductionConversationLineageUiState {
    let mut s = super::super::speech_completion_state_tests::state();
    open(&mut s, draft(w, opening));
    s
}

#[test]
fn rename_shows_ime_text_validation_and_help_without_the_developer_overlay() {
    let mut scene = World::new();
    let mut state = open_state(&world(), None);
    state.developer_overlay = false;
    state.input = "Élo".into();
    state.naming.as_mut().unwrap().preedit = "die".into();
    scene.insert_resource(state);
    scene.spawn((Window { focused: true, ..default() }, PrimaryWindow));
    composer::spawn(&mut scene);
    composer::adapt(&mut scene);
    let draft = scene.query_filtered::<Entity, With<ProductionSpeechEntryPanel>>().single(&scene).unwrap();
    assert_eq!(scene.get::<Node>(draft).unwrap().display, Display::Flex);
    assert_eq!(scene.get::<Text>(draft).unwrap().0, "Élodie|");
    {
        let mut state = scene.resource_mut::<ProductionConversationLineageUiState>();
        state.naming.as_mut().unwrap().preedit.clear();
        state.input = "Élodie".into();
        complete(&mut state, Err(alife_world::RenameAgentError::NameInUse));
    }
    composer::adapt(&mut scene);
    assert_eq!(scene.get::<Text>(draft).unwrap().0, "Élodie|\nThat name is already in use.");
    scene.resource_mut::<ProductionConversationLineageUiState>().input_help_open = true;
    composer::adapt(&mut scene);
    assert!(scene
        .query::<(&Text, &Node)>()
        .iter(&scene)
        .any(|(t, n)| t.0.contains("32 characters") && n.display == Display::Flex));
}

fn key(code: KeyCode, text: Option<&str>, repeat: bool) -> KeyboardInput {
    KeyboardInput {
        key_code: code,
        logical_key: if is_enter_key(code) { Key::Enter } else { Key::Character(text.unwrap_or_default().into()) },
        state: ButtonState::Pressed,
        text: text.map(Into::into),
        repeat,
        window: Entity::PLACEHOLDER,
    }
}

#[test]
fn naming_keyboard_pointer_validation_and_cancel_contracts() {
    for enter in [KeyCode::Enter, KeyCode::NumpadEnter] {
        let mut w = world();
        let mut s = open_state(&w, Some(true));
        let keys = ButtonInput::default();
        assert!(!edit(
            &mut s,
            &keys,
            [
                key(KeyCode::KeyC, Some("shortcut"), false),
                key(KeyCode::F2, None, true),
                key(KeyCode::F2, None, false),
                key(KeyCode::KeyC, Some("é猫"), false),
                key(enter, Some("\r"), false),
            ]
            .iter(),
            None
        ));
        assert!(s.input == "é猫" && s.blocks_world_shortcuts());
        assert!(!edit(
            &mut s,
            &keys,
            [key(enter, None, true), key(KeyCode::Backspace, None, true), key(KeyCode::KeyC, Some("🐾"), true),].iter(),
            None
        ));
        assert_eq!(s.input, "é🐾");
        assert!(edit(
            &mut s,
            &keys,
            [key(enter, None, false), key(KeyCode::KeyC, Some("must not leak"), false), key(enter, None, false),]
                .iter(),
            None
        ));
        assert_eq!(s.input, "é🐾");
        let res = w.rename_agent(s.naming.as_ref().unwrap().stable_id, &s.input);
        complete(&mut s, res);
        assert!(s.naming.is_none() && !s.input_open && s.input.is_empty() && w.audible_utterances().is_empty());
        assert_eq!(w.entity_id("é🐾"), Some(WorldEntityId(1)));
    }

    let mut w = world();
    let id = w.entity_id("founder").unwrap();
    let before = w.canonical_signature_digest().unwrap();
    let mut s = open_state(&w, Some(false));
    let mut keys = ButtonInput::default();
    assert!(!edit(
        &mut s,
        &keys,
        [key(KeyCode::KeyC, Some("opening click text"), false)].iter(),
        Some(composer::Control::Send)
    ));
    assert!(s.input.is_empty());
    for name in ["", "  ", "ÉLODIE", &"猫".repeat(33)] {
        s.input = name.into();
        assert!(edit(&mut s, &keys, [].iter(), Some(composer::Control::Send)));
        let res = w.rename_agent(id, &s.input);
        complete(&mut s, res);
        assert!(s.input_open && s.naming.as_ref().unwrap().error.is_some() && s.input == name);
        assert_eq!(w.canonical_signature_digest().unwrap(), before);
    }
    edit(&mut s, &keys, [key(KeyCode::KeyC, Some("new"), false)].iter(), None);
    assert!(s.naming.as_ref().unwrap().error.is_none());
    keys.press(KeyCode::Escape);
    assert!(!edit(&mut s, &keys, [key(KeyCode::Enter, None, false)].iter(), Some(composer::Control::Send)));
    assert!(s.naming.is_none() && s.input.is_empty() && !s.input_open);
    assert_eq!(w.canonical_signature_digest().unwrap(), before);
}

#[test]
fn naming_target_binding_and_unicode_addressee_resolution() {
    let mut w = world();
    let d = draft(&w, None);
    let sel = |id| Fvr03ProductionVoxelSelectionResource {
        hovered: None,
        selected: Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            chunk: alife_world::VoxelChunkCoord::new(0, 0),
            tile: None,
        }),
    };
    assert!(target_matches(&d, &sel(d.stable_id), Some(OrganismId(1)), &w));
    assert!(!target_matches(&d, &sel(WorldEntityId(2)), Some(OrganismId(2)), &w));
    assert!(!target_matches(&d, &sel(d.stable_id), Some(OrganismId(2)), &w));
    w.rename_agent(d.stable_id, "changed elsewhere").unwrap();
    assert!(!target_matches(&d, &sel(d.stable_id), Some(OrganismId(1)), &w));

    w.rename_agent(d.stable_id, "猫 Élan").unwrap();
    for text in ["猫 ÉLAN, come", "creature 1: come"] {
        assert_eq!(named_addressee(text, &w), Ok(Some(OrganismId(1))));
    }
    assert_eq!(named_addressee("cat come", &w), Ok(None));
    let amb = HeadlessScenarioBuilder::new(21)
        .agent("Pip", OrganismId(1), Vec3f::ZERO)
        .agent("PIP", OrganismId(2), Vec3f::ZERO)
        .agent("Pip Junior", OrganismId(3), Vec3f::ZERO)
        .agent("creature 1", OrganismId(4), Vec3f::ZERO)
        .build()
        .unwrap();
    for text in ["pip, come", "pip junior: come", "creature 1 come"] {
        assert!(named_addressee(text, &amb).is_err(), "{text}");
    }
    assert_eq!(named_addressee("creature 3, come", &amb), Ok(Some(OrganismId(3))));
    assert!(amb.audible_utterances().is_empty());
}
