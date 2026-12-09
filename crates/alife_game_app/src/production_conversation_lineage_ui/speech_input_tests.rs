//! Raw keyboard boundary and Bevy input-edge contracts; no neural runtime fixture.
use super::*;
use bevy::ecs::message::{MessageCursor, Messages};
use bevy::input::{keyboard::Key, InputPlugin};
use bevy::prelude::Entity;

fn key(key_code: KeyCode, state: ButtonState, text: Option<&str>, repeat: bool) -> KeyboardInput {
    KeyboardInput {
        key_code,
        logical_key: match key_code {
            KeyCode::Enter | KeyCode::NumpadEnter => Key::Enter,
            KeyCode::Backspace => Key::Backspace,
            _ => Key::Character(text.unwrap_or_default().into()),
        },
        state,
        text: text.map(Into::into),
        repeat,
        window: Entity::PLACEHOLDER,
    }
}

fn enter(repeat: bool) -> KeyboardInput {
    key(KeyCode::Enter, ButtonState::Pressed, Some("\r"), repeat)
}

fn character(text: &str) -> KeyboardInput {
    key(KeyCode::KeyC, ButtonState::Pressed, Some(text), false)
}

#[test]
fn opening_frame_keeps_only_text_after_the_first_fresh_enter() {
    for (events, expected) in [
        (vec![character("c"), enter(false)], ""),
        (vec![enter(false), character("c")], "c"),
        (vec![character("c"), enter(false), character("é猫")], "é猫"),
        (vec![enter(false), character("c"), enter(true)], "c"),
        (vec![enter(false), character("c"), enter(false)], "c"),
    ] {
        let mut messages = Messages::default();
        let mut reader = MessageCursor::default();
        messages.write_batch(events);
        let mut input = String::new();
        assert!(!append_player_speech_key_text(
            &mut input,
            reader.read(&messages),
            true
        ));
        assert_eq!(input, expected);
        assert!(
            reader.is_empty(&messages),
            "opening frame must be fully consumed"
        );
    }
}

#[test]
fn active_typing_preserves_unicode_printable_repeats_and_the_existing_limit() {
    let events = [
        character("é猫\r\n\t"),
        key(KeyCode::KeyC, ButtonState::Released, Some("ignored"), false),
        key(KeyCode::KeyC, ButtonState::Pressed, Some("c"), true),
    ];
    let mut input = String::new();
    append_player_speech_key_text(&mut input, events.iter(), false);
    assert_eq!(input, "é猫c");
    input = "猫".repeat(MAX_TYPED_CHARS - 1);
    append_player_speech_key_text(&mut input, [character("é猫")].iter(), false);
    assert_eq!(input.chars().count(), MAX_TYPED_CHARS);
    assert!(input.ends_with('é'));
}

fn write_keys(app: &mut App, events: impl IntoIterator<Item = KeyboardInput>) {
    app.world_mut()
        .resource_mut::<Messages<KeyboardInput>>()
        .write_batch(events);
}

#[test]
fn held_enter_repeats_do_not_retrigger_the_bevy_submit_edge() {
    let mut app = App::new();
    app.add_plugins(InputPlugin);
    let mut input = "c".to_string();
    let mut submit_edges = 0;
    let events = [enter(false)];
    write_keys(&mut app, events.clone());
    app.update();
    let submit_enter = append_player_speech_key_text(&mut input, events.iter(), false);
    let keyboard = app.world().resource::<ButtonInput<KeyCode>>();
    assert!(keyboard.just_pressed(KeyCode::Enter));
    submit_edges += usize::from(
        submit_enter && keyboard.just_pressed(KeyCode::Enter) && !input.trim().is_empty(),
    );
    for _ in 0..3 {
        let events = [enter(true), enter(true)];
        write_keys(&mut app, events.clone());
        app.update();
        let submit_enter = append_player_speech_key_text(&mut input, events.iter(), false);
        assert!(!submit_enter);
        let keyboard = app.world().resource::<ButtonInput<KeyCode>>();
        assert!(keyboard.pressed(KeyCode::Enter));
        assert!(!keyboard.just_pressed(KeyCode::Enter));
        submit_edges += usize::from(
            submit_enter && keyboard.just_pressed(KeyCode::Enter) && !input.trim().is_empty(),
        );
    }
    // A focus/reset-like lost held state can make a repeat look like an aggregate edge.
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::Enter);
    let events = [enter(true)];
    write_keys(&mut app, events.clone());
    app.update();
    let keyboard = app.world().resource::<ButtonInput<KeyCode>>();
    assert!(keyboard.just_pressed(KeyCode::Enter));
    let submit_enter = append_player_speech_key_text(&mut input, events.iter(), false);
    assert!(!submit_enter);
    submit_edges += usize::from(
        submit_enter && keyboard.just_pressed(KeyCode::Enter) && !input.trim().is_empty(),
    );
    assert_eq!(submit_edges, 1);
    let events = [
        key(KeyCode::Enter, ButtonState::Released, None, false),
        enter(false),
        enter(true),
    ];
    write_keys(&mut app, events.clone());
    app.update();
    let submit_enter = append_player_speech_key_text(&mut input, events.iter(), false);
    let keyboard = app.world().resource::<ButtonInput<KeyCode>>();
    assert!(submit_enter && keyboard.just_pressed(KeyCode::Enter));
    submit_edges += usize::from(
        submit_enter && keyboard.just_pressed(KeyCode::Enter) && !input.trim().is_empty(),
    );
    assert_eq!(
        submit_edges, 2,
        "a new physical press remains a distinct request"
    );
}

fn backspace(repeat: bool) -> KeyboardInput {
    key(
        KeyCode::Backspace,
        ButtonState::Pressed,
        Some("\u{8}"),
        repeat,
    )
}

#[test]
fn bevy_submission_uses_preenter_text_once_and_cannot_replay_a_later_edit() {
    for code in [KeyCode::Enter, KeyCode::NumpadEnter] {
        let mut app = App::new();
        app.add_plugins(InputPlugin);
        let mut reader = MessageCursor::<KeyboardInput>::default();
        let mut input = "hello ".to_string();
        let mut utterances = Vec::new();
        write_keys(
            &mut app,
            [
                character("é猫"),
                key(code, ButtonState::Pressed, Some("\r"), false),
                backspace(false),
                character("not spoken"),
                enter(false),
            ],
        );
        app.update();
        let submit = append_player_speech_key_text(
            &mut input,
            reader.read(app.world().resource::<Messages<KeyboardInput>>()),
            false,
        ) && speech_enter_just_pressed(app.world().resource::<ButtonInput<KeyCode>>())
            && !input.trim().is_empty();
        if submit {
            utterances.push(std::mem::take(&mut input));
        }
        assert_eq!(utterances, ["hello é猫"]);
        assert!(reader.is_empty(app.world().resource::<Messages<KeyboardInput>>()));
        app.update();
        assert!(!append_player_speech_key_text(
            &mut input,
            reader.read(app.world().resource::<Messages<KeyboardInput>>()),
            false,
        ));
        assert!(input.is_empty());
        write_keys(&mut app, [character("next draft")]);
        app.update();
        assert!(!append_player_speech_key_text(
            &mut input,
            reader.read(app.world().resource::<Messages<KeyboardInput>>()),
            false,
        ));
        assert_eq!(input, "next draft");
    }
}
