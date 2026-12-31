//! Bounded CPU Bevy layout/hit-testing and shared control tests.
use super::*;

fn state() -> ProductionConversationLineageUiState {
    super::super::speech_completion_state_tests::state()
}

#[test]
fn speech_send_has_a_visible_verb_even_in_the_narrow_toolbar() {
    let mut world = World::new();
    let mut s = state();
    s.prepare_typed_speech_fixture("eat food");
    world.insert_resource(s);
    spawn(&mut world);
    let window = world.spawn((Window { visible: false, ..default() }, bevy::window::PrimaryWindow)).id();
    for width in [1280u32, 400, 524, 960] {
        world.get_mut::<Window>(window).unwrap().resolution.set(width as f32, 540.);
        adapt(&mut world);
        let (send, _, node) =
            world.query::<(Entity, &Control, &Node)>().iter(&world).find(|(_, c, _)| **c == Control::Send).unwrap();
        assert_eq!(node.display, Display::Flex);
        assert_eq!(world.get::<AccessibilityNode>(send).unwrap().label(), Some("Say. Enter."));
        assert!(
            world
                .query::<(&ChildOf, &Text, &Node)>()
                .iter(&world)
                .any(|(p, t, n)| p.parent() == send && t.0 == "Say" && n.display != Display::None),
            "the send icon alone looks like an exit, width {width}"
        );
    }
}

#[test]
fn ordinary_player_can_read_the_exact_draft_and_return_from_help_after_a_failed_send() {
    let mut world = World::new();
    let mut s = state();
    s.developer_overlay = false;
    s.prepare_typed_speech_fixture("Pip, look at the pears");
    apply_controls(&mut s, &ButtonInput::default(), Some(Control::Word(Word::Eat)));
    s.input_error = Some("Select a place for the Hand.");
    s.input_cue = SpeechInputCue::Failed;
    world.insert_resource(s);
    spawn(&mut world);
    adapt(&mut world);
    let draft = world.query_filtered::<Entity, With<ProductionSpeechEntryPanel>>().single(&world).unwrap();
    let help = world.query_filtered::<Entity, With<Help>>().single(&world).unwrap();
    let palette = world.query_filtered::<Entity, With<PhrasePalette>>().single(&world).unwrap();
    let text = "Pip, look at the pears eat|\nSelect a place for the Hand.";
    assert_eq!(world.get::<Text>(draft).unwrap().0, text);
    assert_eq!(world.get::<Node>(draft).unwrap().display, Display::Flex);
    assert_eq!(world.get::<Node>(palette).unwrap().display, Display::Flex);
    for open in [true, false] {
        apply_controls(&mut world.resource_mut(), &ButtonInput::default(), Some(Control::Help));
        adapt(&mut world);
        assert_eq!(world.get::<Node>(help).unwrap().display == Display::Flex, open);
        assert_eq!(world.get::<Node>(draft).unwrap().display == Display::Flex, !open);
        assert_eq!(world.get::<Node>(palette).unwrap().display == Display::Flex, !open);
        assert_eq!(world.get::<Text>(draft).unwrap().0, text);
    }
    apply_controls(&mut world.resource_mut(), &ButtonInput::default(), Some(Control::Word(Word::Rest)));
    adapt(&mut world);
    assert_eq!(world.get::<Text>(draft).unwrap().0, "Pip, look at the pears eat rest|");
    assert_eq!(world.resource::<ProductionConversationLineageUiState>().input_cue, SpeechInputCue::None);
    world.resource_mut::<ProductionConversationLineageUiState>().input_open = false;
    adapt(&mut world);
    assert!(world.get::<AccessibilityNode>(draft).unwrap().is_hidden());
    assert_eq!(world.resource::<InputFocus>().get(), None);
}

#[test]
fn submit_release_and_new_shortcut_can_share_a_frame() {
    let mut keys = ButtonInput::default();
    let mut buttons = ButtonInput::default();
    keys.press(KeyCode::Enter);
    assert!(capture_held_input(true, false, &keys, &buttons));
    keys.clear();
    assert!(capture_held_input(false, true, &keys, &buttons));
    keys.release(KeyCode::Enter);
    keys.press(KeyCode::Space);
    assert!(!capture_held_input(false, true, &keys, &buttons));
    assert!(capture_held_input(true, true, &keys, &buttons));
    keys.reset_all();
    buttons.press(MouseButton::Left);
    assert!(capture_held_input(true, false, &keys, &buttons));
    buttons.clear();
    assert!(capture_held_input(false, true, &keys, &buttons));
    buttons.release(MouseButton::Left);
    buttons.press(MouseButton::Right);
    assert!(!capture_held_input(false, true, &keys, &buttons));
}

#[test]
fn composer_pictograms_controls_and_inline_or_worker_completions() {
    // Inline completion clears and closes its submitted draft without touching bindings/status.
    let mut s = state();
    s.prepare_typed_speech_fixture("the submitted draft");
    s.input_cue = SpeechInputCue::Failed;
    let (bindings, status) = (s.bindings.clone(), s.status.clone());
    s.complete_player_speech_input(PlayerSpeechCompletionOrigin::Inline);
    assert!(s.input.is_empty() && !s.input_open && s.input_cue == SpeechInputCue::None && s.address_selected);
    assert_eq!((&s.bindings, &s.status), (&bindings, &status));
    s.complete_player_speech_input(PlayerSpeechCompletionOrigin::Inline);
    assert!(s.input.is_empty() && !s.input_open);

    // Pictograms compose real tokens and respect MAX_TYPED_CHARS.
    let mut draft = state();
    draft.prepare_typed_speech_fixture("");
    let keys = ButtonInput::default();
    for word in [Word::Look, Word::Eat] {
        assert!(!apply_controls(&mut draft, &keys, Some(Control::Word(word))));
    }
    assert_eq!(draft.input, "look eat");
    draft.input = "x".repeat(MAX_TYPED_CHARS - 4);
    apply_controls(&mut draft, &keys, Some(Control::Word(Word::Eat)));
    assert!(draft.input.ends_with(" eat") && draft.input.len() == MAX_TYPED_CHARS);
    let before = draft.input.clone();
    apply_controls(&mut draft, &keys, Some(Control::Word(Word::Rest)));
    assert_eq!(draft.input, before);

    // Keyboard & pointer controls preserve addressing/draft and Cancel/Escape wins.
    let mut s = state();
    s.prepare_typed_speech_fixture("Ada, come here é猫");
    let orig = s.input.clone();
    let mut keys = ButtonInput::default();
    assert!(!apply_controls(&mut s, &keys, Some(Control::Address)) && !s.address_selected && s.input == orig);
    keys.press(KeyCode::Tab);
    assert!(!apply_controls(&mut s, &keys, Some(Control::Address)) && s.address_selected);
    keys.reset_all();
    keys.press(KeyCode::F1);
    assert!(!apply_controls(&mut s, &keys, Some(Control::Help)) && s.input_help_open && s.input == orig);
    keys.reset_all();
    keys.press(KeyCode::Escape);
    assert!(apply_controls(&mut s, &keys, Some(Control::Send)));
    assert!(!s.input_open && !s.input_help_open && s.input.is_empty() && s.input_cue == SpeechInputCue::None);

    // Escape must also keep a replacement draft closed after worker completion.
    let mut s = state();
    s.prepare_typed_speech_fixture("draft A");
    s.accept_player_speech_translation();
    s.prepare_typed_speech_fixture("é猫 draft B");
    let mut keys = ButtonInput::default();
    keys.press(KeyCode::Escape);
    assert!(apply_controls(&mut s, &keys, None));
    s.complete_player_speech_input(PlayerSpeechCompletionOrigin::Worker);
    assert!(!s.input_open && s.input.is_empty() && s.input_cue == SpeechInputCue::None);
}

#[test]
fn missing_source_can_keep_a_draft_through_reselection_without_speaking() {
    let mut w = World::new();
    let mut s = state();
    let draft = "Pip, look at the pears";
    s.prepare_typed_speech_fixture(draft);
    s.input_error = Some("No speaking spot.");
    s.input_cue = SpeechInputCue::MissingSpot;
    s.address_selected = true;
    w.insert_resource(s);
    w.init_resource::<ButtonInput<MouseButton>>();
    spawn(&mut w);
    adapt(&mut w);
    let keep = w.query::<(Entity, &Control)>().iter(&w).find(|(_, c)| **c == Control::KeepDraft).unwrap().0;
    assert_eq!(w.get::<Node>(keep).unwrap().display, Display::Flex);
    assert!(w.query_filtered::<&Node, With<WordButton>>().iter(&w).all(|n| n.display == Display::None));
    w.entity_mut(keep).insert(UiPointer::Pressed);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    collect_available_input(&mut w, true, false);
    let action = w.resource_mut::<InputState>().pending.take();
    assert_eq!(action, Some(Control::KeepDraft));
    let mut keys = ButtonInput::default();
    keys.press(KeyCode::Enter);
    let mut s = w.resource_mut::<ProductionConversationLineageUiState>();
    assert!(!edit_player_speech_input(&mut s, &keys, [].iter(), action));
    assert!(!s.input_open && s.input.is_empty() && s.kept_draft.as_deref() == Some(draft));
    assert!(s.last_player_emission.is_none());
    s.open_player_speech_input();
    assert_eq!(s.input, draft);
    assert!(s.address_selected && s.kept_draft.is_none() && s.input_error.is_none());
    adapt(&mut w);
    assert_eq!(w.get::<Node>(keep).unwrap().display, Display::None);
    let mut s = w.resource_mut::<ProductionConversationLineageUiState>();
    // A stale access request cannot close an ordinary draft.
    assert!(!edit_player_speech_input(&mut s, &keys, [].iter(), action));
    assert!(s.input_open && s.input == draft);
    s.input_cue = SpeechInputCue::MissingSpot;
    assert!(!edit_player_speech_input(&mut s, &keys, [].iter(), action));
    s.reset_after_runtime_load("different", &Default::default(), &[], None);
    s.open_player_speech_input();
    assert!(s.input.is_empty());
}

#[test]
fn cancel_or_escape_wins_send_and_edits_without_replay_into_a_reopened_draft() {
    let request = |app: &mut App, action: AccessibleAction, target: Entity, val: Option<&str>| {
        app.world_mut().write_message(ActionRequest(accesskit::ActionRequest {
            action,
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(target.to_bits()),
            data: val.map(|v| ActionData::Value(v.into())),
        }));
    };
    let key = |key_code: KeyCode, text: Option<&str>| KeyboardInput {
        key_code,
        logical_key: bevy::input::keyboard::Key::Character(text.unwrap_or_default().into()),
        state: ButtonState::Pressed,
        text: text.map(Into::into),
        repeat: false,
        window: Entity::PLACEHOLDER,
    };

    for cancel_first in [false, true] {
        for escape in [false, true] {
            let mut app = App::new();
            let mut s = state();
            s.prepare_typed_speech_fixture("discard me");
            app.insert_resource(s)
                .init_resource::<InputState>()
                .init_resource::<ButtonInput<MouseButton>>()
                .add_message::<ActionRequest>();
            for c in CONTROLS {
                app.world_mut().spawn((c, UiPointer::None));
            }
            let entry = app.world_mut().spawn(ProductionSpeechEntryPanel).id();
            let find = |w: &mut World, c: Control| {
                w.query::<(Entity, &Control)>().iter(w).find_map(|(e, a)| (*a == c).then_some(e)).unwrap()
            };
            let (cancel_e, send_e) = (find(app.world_mut(), Control::Cancel), find(app.world_mut(), Control::Send));
            if cancel_first && !escape {
                request(&mut app, AccessibleAction::Click, cancel_e, None);
            }
            request(&mut app, AccessibleAction::Click, send_e, None);
            request(&mut app, AccessibleAction::SetValue, entry, Some("never submit me"));
            if !cancel_first && !escape {
                request(&mut app, AccessibleAction::Click, cancel_e, None);
            }
            collect_available_input(app.world_mut(), true, false);

            let mut keys = ButtonInput::default();
            keys.press(KeyCode::Enter);
            if escape {
                keys.press(KeyCode::Escape);
            }
            let (mut msgs, mut reader) = (Messages::default(), MessageCursor::default());
            msgs.write_batch([key(KeyCode::Enter, Some("\r")), key(KeyCode::KeyC, Some("no replay"))]);
            let pending = app.world_mut().resource_mut::<InputState>().pending.take();
            let mut st = app.world_mut().resource_mut::<ProductionConversationLineageUiState>();
            assert!(!edit_player_speech_input(&mut st, &keys, reader.read(&msgs), pending));
            assert!(reader.is_empty(&msgs) && !st.input_open && st.input.is_empty());
            assert!(!edit_player_speech_input(&mut st, &ButtonInput::default(), reader.read(&msgs), None));

            st.prepare_typed_speech_fixture("fresh draft");
            collect_available_input(app.world_mut(), true, false);
            let pending = app.world_mut().resource_mut::<InputState>().pending.take();
            let mut st = app.world_mut().resource_mut::<ProductionConversationLineageUiState>();
            assert!(!edit_player_speech_input(&mut st, &ButtonInput::default(), [].iter(), pending));
            assert_eq!(st.input, "fresh draft");
        }
    }
}

#[test]
fn named_listener_range_ignores_nearby_bystanders_and_tracks_movement() {
    use crate::bevy_shell::ProductionGpuBrainTickScheduleResource as Schedule;
    use alife_core::{BiochemistryState, BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
    use alife_world::{
        HeadlessScenarioBuilder, SpatialSpeechBus, StableVoxelObjectRef, VoxelChunkCoord, VoxelTileCoord,
        WorldOrganismRecord, DEFAULT_SPEECH_HEARING_RADIUS,
    };

    let near = Vec3f::new(1.5, 0.5, 0.);
    let edge = Vec3f::new(0.5, 0.5, DEFAULT_SPEECH_HEARING_RADIUS);
    let mut sim = HeadlessScenarioBuilder::new(21)
        .agent("Pip", OrganismId(1), near)
        .agent("Ada", OrganismId(2), edge)
        .build()
        .unwrap();
    for (name, org) in [("Pip", OrganismId(1)), ("Ada", OrganismId(2))] {
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let pheno = genome.express().unwrap();
        let chem = BiochemistryState::new_with_age(&pheno, Tick::ZERO, Tick::ZERO).unwrap();
        sim.register_organism_record(
            WorldOrganismRecord::new(org, sim.entity_id(name).unwrap(), genome, pheno, chem, Tick::ZERO).unwrap(),
        )
        .unwrap();
    }
    let ada = sim.entity_id("Ada").unwrap();
    let tile = StableVoxelObjectRef {
        kind: StableVoxelRefKind::Tile,
        stable_id: None,
        chunk: VoxelChunkCoord::new(0, 0),
        tile: Some(VoxelTileCoord::new(0, 0)),
    };
    let mut w = World::new();
    let mut s = state();
    s.prepare_typed_speech_fixture("Ada, eat");
    let selection = Fvr03ProductionVoxelSelectionResource { hovered: None, selected: Some(tile) };
    let source = player_speech_position(&selection, &sim).unwrap();
    let (to, _) = resolve_addressed_player_speech(&s.input, &sim).unwrap();
    assert_eq!(to, Some(OrganismId(2)));
    let mut bus = SpatialSpeechBus::default();
    bus.emit(sim.emit_player_tokens(to, source, vec![LanguageTokenId::new(7).unwrap()]).unwrap()).unwrap();
    assert!(bus.heard_tokens(OrganismId(1), near, sim.tick()).unwrap().is_empty());
    assert!(bus.heard_tokens(OrganismId(2), edge, sim.tick()).unwrap().is_empty());
    w.insert_resource(s);
    w.insert_resource(selection);
    w.insert_resource(Schedule::new(0));
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&sim).unwrap());
    let size = Vec2::new(492., 600.);
    let mut cache = AdaptCache::default();
    let mut update = |world: &World, sim: &HeadlessWorld| {
        let result = address_update(world, Some(sim), &mut cache, size);
        let s = world.resource::<ProductionConversationLineageUiState>();
        cache.valid = true;
        cache.input.clone_from(&s.input);
        cache.selected = s.address_selected;
        cache.size.0 = size.x.to_bits();
        result
    };
    let far = "To Ada\nPick a closer spot";
    let neutral = "To Ada\nName overrides Tab";
    let (label, description) = update(&w, &sim).unwrap();
    assert_eq!(label, far);
    assert!(description.contains("To Ada. Pick a closer spot."));
    assert!(update(&w, &sim).is_none());

    w.resource_mut::<Schedule>().toggle_playback();
    assert_eq!(update(&w, &sim).unwrap().0, neutral);
    w.resource_mut::<Schedule>().toggle_playback();
    assert_eq!(update(&w, &sim).unwrap().0, far);
    w.resource_mut::<ProductionConversationLineageUiState>().input_cue = SpeechInputCue::Pending;
    assert_eq!(update(&w, &sim).unwrap().0, neutral);
    w.resource_mut::<ProductionConversationLineageUiState>().input_cue = SpeechInputCue::None;
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected =
        Some(StableVoxelObjectRef { kind: StableVoxelRefKind::Creature, stable_id: sim.entity_id("Pip"), ..tile });
    // A stable object alone cannot establish the selected creature's identity.
    assert_eq!(update(&w, &sim).unwrap().0, neutral);
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(tile);
    assert_eq!(update(&w, &sim).unwrap().0, far);

    sim.editor_move_object(ada, Vec3f::new(edge.x, edge.y, edge.z + 1.)).unwrap();
    assert_eq!(update(&w, &sim).unwrap().0, neutral); // stale frame, same tick
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&sim).unwrap());
    assert_eq!(update(&w, &sim).unwrap().0, far);
    let inside = Vec3f::new(edge.x, edge.y, edge.z - 0.01);
    sim.editor_move_object(ada, inside).unwrap();
    assert_eq!(bus.heard_tokens(OrganismId(2), inside, sim.tick()).unwrap().len(), 1);
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&sim).unwrap());
    assert_eq!(update(&w, &sim).unwrap().0, neutral);
    assert!(update(&w, &sim).is_none());
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected =
        Some(StableVoxelObjectRef { tile: Some(VoxelTileCoord::new(2, 0)), ..tile });
    assert_eq!(update(&w, &sim).unwrap().0, far);
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = None;
    assert_eq!(update(&w, &sim).unwrap().0, neutral);
    w.resource_mut::<ProductionConversationLineageUiState>().input = "eat".into();
    assert_eq!(update(&w, &sim).unwrap().0, "Broadcast\nNo creature selected");
}
