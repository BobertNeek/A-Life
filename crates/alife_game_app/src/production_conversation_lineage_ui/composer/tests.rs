//! Bounded CPU Bevy layout/hit-testing and shared control tests. No live GPU
//! input handler, OS accessibility service, neural execution or glyph rendering.
use super::*;

fn state() -> ProductionConversationLineageUiState {
    super::super::speech_completion_state_tests::state()
}
fn control(world: &mut World, c: Control) -> Entity {
    world
        .query::<(Entity, &Control)>()
        .iter(world)
        .find_map(|(e, a)| (*a == c).then_some(e))
        .unwrap()
}
#[test]
fn pictograms_compose_real_tokens_and_respect_the_draft_limit() {
    let mut draft = state();
    draft.prepare_typed_speech_fixture("");
    let keys = ButtonInput::default();
    for word in [Word::Look, Word::Eat] {
        assert!(!apply_controls(
            &mut draft,
            &keys,
            Some(Control::Word(word))
        ));
    }
    assert_eq!(draft.input, "look eat");
    draft.input = "x".repeat(MAX_TYPED_CHARS - 4);
    apply_controls(&mut draft, &keys, Some(Control::Word(Word::Eat)));
    assert!(draft.input.ends_with(" eat"));
    assert_eq!(draft.input.len(), MAX_TYPED_CHARS);
    let before = draft.input.clone();
    apply_controls(&mut draft, &keys, Some(Control::Word(Word::Rest)));
    assert_eq!(draft.input, before);
}

#[test]
fn keyboard_and_pointer_controls_preserve_addressing_and_cancel_wins() {
    let mut state = state();
    state.prepare_typed_speech_fixture("Ada, come here é猫");
    let draft = state.input.clone();
    let mut keys = ButtonInput::default();
    assert!(!apply_controls(&mut state, &keys, Some(Control::Address)));
    assert!(!state.address_selected);
    assert_eq!(state.input, draft);
    keys.press(KeyCode::Tab);
    assert!(!apply_controls(&mut state, &keys, Some(Control::Address)));
    assert!(
        state.address_selected,
        "simultaneous Tab and pointer toggle once"
    );
    keys.reset_all();
    keys.press(KeyCode::F1);
    assert!(!apply_controls(&mut state, &keys, Some(Control::Help)));
    assert!(state.input_help_open);
    assert_eq!(state.input, draft);
    keys.reset_all();
    keys.press(KeyCode::Escape);
    assert!(apply_controls(&mut state, &keys, Some(Control::Send)));
    assert!(!state.input_open);
    assert!(!state.input_help_open);
    assert!(state.input.is_empty());
    assert_eq!(state.input_cue, SpeechInputCue::None);
}
#[test]
fn accepted_worker_completion_preserves_reopened_failed_or_cancelled_drafts() {
    let mut state = state();
    state.prepare_typed_speech_fixture("draft A");
    state.accept_player_speech_translation();
    state.prepare_typed_speech_fixture("é猫 draft B");
    state.input_cue = SpeechInputCue::Failed;
    state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Worker);
    assert!(state.input_open);
    assert_eq!(state.input, "é猫 draft B");
    assert_eq!(state.input_cue, SpeechInputCue::Failed);
    let mut keys = ButtonInput::default();
    keys.press(KeyCode::Escape);
    assert!(apply_controls(&mut state, &keys, None));
    state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Worker);
    assert!(!state.input_open);
    assert!(state.input.is_empty());
    assert_eq!(state.input_cue, SpeechInputCue::None);
    assert!(apply_controls(&mut state, &keys, None));
    assert!(!state.input_open);
    assert!(state.input.is_empty());
}

/// The production collector's first speech Send is a terminal draft boundary.
#[cfg(test)]
mod submission_batches {
    use super::*;

    fn input_app(text: &str) -> App {
        let mut app = App::new();
        let mut state = state();
        state.prepare_typed_speech_fixture(text);
        app.insert_resource(state)
            .init_resource::<InputState>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_message::<ActionRequest>();
        for control in CONTROLS {
            app.world_mut().spawn((control, Interaction::None));
        }
        app.world_mut().spawn(ProductionSpeechEntryPanel);
        app
    }

    fn request(app: &mut App, action: AccessibleAction, target: Entity, value: Option<&str>) {
        app.world_mut()
            .write_message(ActionRequest(accesskit::ActionRequest {
                action,
                target: accesskit::NodeId(target.to_bits()),
                data: value.map(|value| ActionData::Value(value.into())),
            }));
    }

    fn click(app: &mut App, action: Control) {
        let target = control(app.world_mut(), action);
        request(app, AccessibleAction::Click, target, None);
    }

    fn set_value(app: &mut App, value: &str) {
        let entry = app
            .world_mut()
            .query_filtered::<Entity, With<ProductionSpeechEntryPanel>>()
            .single(app.world())
            .unwrap();
        request(app, AccessibleAction::SetValue, entry, Some(value));
    }

    fn key(key_code: KeyCode, text: Option<&str>, repeat: bool) -> KeyboardInput {
        KeyboardInput {
            key_code,
            logical_key: bevy::input::keyboard::Key::Character(text.unwrap_or_default().into()),
            state: ButtonState::Pressed,
            text: text.map(Into::into),
            repeat,
            window: Entity::PLACEHOLDER,
        }
    }

    fn edit_and_check_drained(
        app: &mut App,
        keys: &ButtonInput<KeyCode>,
        events: Vec<KeyboardInput>,
    ) -> bool {
        let mut messages = Messages::default();
        let mut reader = MessageCursor::default();
        messages.write_batch(events);
        let pending = app.world_mut().resource_mut::<InputState>().pending.take();
        let mut state = app
            .world_mut()
            .resource_mut::<ProductionConversationLineageUiState>();
        let submit = edit_player_speech_input(&mut state, keys, reader.read(&messages), pending);
        assert!(
            reader.is_empty(&messages),
            "all raw keys must be consumed, including ignored edits"
        );
        assert!(
            !edit_player_speech_input(
                &mut state,
                &ButtonInput::default(),
                reader.read(&messages),
                None
            ),
            "no repeated submission without new input"
        );
        submit
    }

    #[test]
    fn cancel_or_escape_wins_send_and_edits_without_replay_into_a_reopened_draft() {
        for cancel_first in [false, true] {
            for escape in [false, true] {
                let mut app = input_app("discard me");
                if cancel_first && !escape {
                    click(&mut app, Control::Cancel);
                }
                click(&mut app, Control::Send);
                set_value(&mut app, "never submit me");
                if !cancel_first && !escape {
                    click(&mut app, Control::Cancel);
                }
                collect_available_input(app.world_mut(), true, false);
                let mut keys = ButtonInput::default();
                keys.press(KeyCode::Enter);
                if escape {
                    keys.press(KeyCode::Escape);
                }
                assert!(!edit_and_check_drained(
                    &mut app,
                    &keys,
                    vec![
                        key(KeyCode::Enter, Some("\r"), false),
                        key(KeyCode::KeyC, Some("no replay"), false),
                    ]
                ));
                let mut state = app
                    .world_mut()
                    .resource_mut::<ProductionConversationLineageUiState>();
                assert!(!state.input_open);
                assert!(state.input.is_empty());
                state.prepare_typed_speech_fixture("fresh draft");
                collect_available_input(app.world_mut(), true, false);
                assert!(!edit_and_check_drained(
                    &mut app,
                    &ButtonInput::default(),
                    vec![]
                ));
                assert_eq!(
                    app.world()
                        .resource::<ProductionConversationLineageUiState>()
                        .input,
                    "fresh draft"
                );
            }
        }
    }
}
