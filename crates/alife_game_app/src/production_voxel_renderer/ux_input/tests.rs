use super::*;

#[test]
fn player_speed_keys_match_hud_and_cannot_close_the_window() {
    use crate::ProductionRunMode::*;
    for (key, mode) in [
        (KeyCode::Digit1, Some(OneX)),
        (KeyCode::Digit2, Some(TwoX)),
        (KeyCode::Digit4, Some(FourX)),
        (KeyCode::BracketRight, Some(MaxSpeed)),
        (KeyCode::Digit3, None),
    ] {
        let mut input = ButtonInput::default();
        input.press(key);
        assert_eq!(super::requested_speed_with_settings(&input, None), mode);
        input.press(KeyCode::ShiftLeft);
        assert_eq!(super::requested_speed_with_settings(&input, None), None);
    }
}
use bevy::{
    input::{keyboard::Key, keyboard::KeyboardFocusLost, InputPlugin},
    prelude::Query,
};

#[derive(Default, Resource)]
struct Playback {
    paused: bool,
    toggles: usize,
    captured: bool,
}

// The production handler reads the request before its menu/conversation returns.
// This CPU fixture exercises that input boundary without a GPU runtime.
fn sample_playback(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut events: MessageReader<KeyboardInput>,
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    mut playback: ResMut<Playback>,
) {
    let requested = playback_toggle_requested(
        &keyboard,
        events.read(),
        windows
            .single()
            .ok()
            .filter(|(_, window)| window.focused)
            .map(|(entity, _)| entity),
    );
    if playback.captured {
        return;
    }
    if requested {
        playback.paused = !playback.paused;
        playback.toggles += 1;
    }
}

fn app() -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins(InputPlugin)
        .init_resource::<Playback>()
        .add_systems(Update, sample_playback);
    let window = app
        .world_mut()
        .spawn((Window::default(), PrimaryWindow))
        .id();
    (app, window)
}

fn key(window: Entity, code: KeyCode, state: ButtonState, repeat: bool) -> KeyboardInput {
    KeyboardInput {
        key_code: code,
        logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
        state,
        text: None,
        repeat,
        window,
    }
}

fn frame(app: &mut App, window: Entity, events: &[(KeyCode, ButtonState, bool)]) {
    for &(code, state, repeat) in events {
        app.world_mut()
            .write_message(key(window, code, state, repeat));
    }
    app.update();
}

#[test]
fn focus_reset_repeats_cannot_resume_and_real_new_presses_still_work() {
    for code in [KeyCode::Space, KeyCode::KeyP] {
        let (mut app, window) = app();
        frame(&mut app, window, &[(code, ButtonState::Pressed, false)]);
        assert!(app.world().resource::<Playback>().paused);
        assert_eq!(app.world().resource::<Playback>().toggles, 1);
        app.world_mut().write_message(KeyboardFocusLost);
        frame(&mut app, window, &[]);
        assert!(!app.world().resource::<ButtonInput<KeyCode>>().pressed(code));
        frame(&mut app, window, &[(code, ButtonState::Pressed, true)]);
        assert!(app
            .world()
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(code));
        assert!(app.world().resource::<Playback>().paused, "{code:?}");
        assert_eq!(app.world().resource::<Playback>().toggles, 1);
        frame(&mut app, window, &[(code, ButtonState::Pressed, true)]);
        assert_eq!(app.world().resource::<Playback>().toggles, 1);
        frame(&mut app, window, &[(code, ButtonState::Released, false)]);
        frame(&mut app, window, &[(code, ButtonState::Pressed, false)]);
        assert!(!app.world().resource::<Playback>().paused);
        assert_eq!(app.world().resource::<Playback>().toggles, 2);
    }
}

#[test]
fn unfocused_fresh_keys_cannot_undo_autopause_or_replay_after_focus_returns() {
    for code in [KeyCode::Space, KeyCode::KeyP] {
        let (mut app, window) = app();
        app.world_mut().resource_mut::<Playback>().paused = true;
        app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
        frame(&mut app, window, &[(code, ButtonState::Pressed, false)]);
        assert!(app.world().resource::<Playback>().paused, "{code:?}");
        assert_eq!(app.world().resource::<Playback>().toggles, 0);
        app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
        frame(&mut app, window, &[]);
        frame(&mut app, window, &[(code, ButtonState::Pressed, true)]);
        assert!(app.world().resource::<Playback>().paused);
        frame(&mut app, window, &[(code, ButtonState::Released, false)]);
        frame(&mut app, window, &[(code, ButtonState::Pressed, false)]);
        assert!(!app.world().resource::<Playback>().paused);
        assert_eq!(app.world().resource::<Playback>().toggles, 1);
    }
}
