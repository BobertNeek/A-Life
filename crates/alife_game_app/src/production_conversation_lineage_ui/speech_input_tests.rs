//! Raw keyboard boundary and Bevy input-edge contracts; no neural runtime fixture.
use super::*;
use bevy::{
    ecs::message::{MessageCursor, Messages},
    input::{keyboard::Key, InputPlugin},
    prelude::Entity,
};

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
fn ch(text: &str) -> KeyboardInput {
    key(KeyCode::KeyC, ButtonState::Pressed, Some(text), false)
}
fn write_keys(app: &mut App, events: impl IntoIterator<Item = KeyboardInput>) {
    app.world_mut().resource_mut::<Messages<KeyboardInput>>().write_batch(events);
}

#[test]
fn opening_frame_typing_unicode_and_limit_boundaries() {
    for (events, expected) in [
        (vec![ch("c"), enter(false)], ""),
        (vec![enter(false), ch("c")], "c"),
        (vec![ch("c"), enter(false), ch("é猫")], "é猫"),
        (vec![enter(false), ch("c"), enter(true)], "c"),
        (vec![enter(false), ch("c"), enter(false)], "c"),
    ] {
        let (mut messages, mut reader, mut input) = (Messages::default(), MessageCursor::default(), String::new());
        messages.write_batch(events);
        assert!(!append_player_speech_key_text(&mut input, reader.read(&messages), true));
        assert_eq!(input, expected);
        assert!(reader.is_empty(&messages), "opening frame must be fully consumed");
    }

    let events = [
        ch("é猫\r\n\t"),
        key(KeyCode::KeyC, ButtonState::Released, Some("ignored"), false),
        key(KeyCode::KeyC, ButtonState::Pressed, Some("c"), true),
    ];
    let mut input = String::new();
    append_player_speech_key_text(&mut input, events.iter(), false);
    assert_eq!(input, "é猫c");
    input = "猫".repeat(MAX_TYPED_CHARS - 1);
    append_player_speech_key_text(&mut input, [ch("é猫")].iter(), false);
    assert_eq!(input.chars().count(), MAX_TYPED_CHARS);
    assert!(input.ends_with('é'));
}

#[test]
fn enter_repeats_and_preenter_submission_freeze_without_replay() {
    let mut app = App::new();
    app.add_plugins(InputPlugin);
    let mut input = "c".to_string();
    let mut submit_edges = 0;
    let first = [enter(false)];
    write_keys(&mut app, first.clone());
    app.update();
    let kb = app.world().resource::<ButtonInput<KeyCode>>();
    assert!(kb.just_pressed(KeyCode::Enter));
    submit_edges += usize::from(
        append_player_speech_key_text(&mut input, first.iter(), false)
            && kb.just_pressed(KeyCode::Enter)
            && !input.trim().is_empty(),
    );
    for _ in 0..3 {
        let ev = [enter(true), enter(true)];
        write_keys(&mut app, ev.clone());
        app.update();
        assert!(!append_player_speech_key_text(&mut input, ev.iter(), false));
        let kb = app.world().resource::<ButtonInput<KeyCode>>();
        assert!(kb.pressed(KeyCode::Enter) && !kb.just_pressed(KeyCode::Enter));
    }
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset(KeyCode::Enter);
    let rep = [enter(true)];
    write_keys(&mut app, rep.clone());
    app.update();
    assert!(app.world().resource::<ButtonInput<KeyCode>>().just_pressed(KeyCode::Enter));
    assert!(!append_player_speech_key_text(&mut input, rep.iter(), false));
    assert_eq!(submit_edges, 1);
    let again = [key(KeyCode::Enter, ButtonState::Released, None, false), enter(false), enter(true)];
    write_keys(&mut app, again.clone());
    app.update();
    let s = append_player_speech_key_text(&mut input, again.iter(), false);
    assert!(s && app.world().resource::<ButtonInput<KeyCode>>().just_pressed(KeyCode::Enter));
    submit_edges += usize::from(s);
    assert_eq!(submit_edges, 2, "a new physical press remains a distinct request");

    for code in [KeyCode::Enter, KeyCode::NumpadEnter] {
        let mut app = App::new();
        app.add_plugins(InputPlugin);
        let (mut reader, mut input, mut utterances) =
            (MessageCursor::<KeyboardInput>::default(), "hello ".to_string(), Vec::new());
        write_keys(
            &mut app,
            [
                ch("é猫"),
                key(code, ButtonState::Pressed, Some("\r"), false),
                key(KeyCode::Backspace, ButtonState::Pressed, Some("\u{8}"), false),
                ch("not spoken"),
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
            false
        ));
        assert!(input.is_empty());
        write_keys(&mut app, [ch("next draft")]);
        app.update();
        assert!(!append_player_speech_key_text(
            &mut input,
            reader.read(app.world().resource::<Messages<KeyboardInput>>()),
            false
        ));
        assert_eq!(input, "next draft");
    }
}
