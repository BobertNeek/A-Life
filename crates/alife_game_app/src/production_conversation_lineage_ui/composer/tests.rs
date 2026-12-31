//! Bounded CPU Bevy layout/hit-testing and shared control tests.
use super::*;

fn state() -> ProductionConversationLineageUiState {
    super::super::speech_completion_state_tests::state()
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
