use super::*;
use bevy::{
    input::{
        keyboard::{Key, KeyboardFocusLost},
        InputPlugin,
    },
    prelude::Query,
};

#[test]
fn player_speed_keys_match_hud_and_ignore_shift() {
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

#[derive(Default, Resource)]
struct Playback {
    paused: bool,
    toggles: usize,
}

fn sample_playback(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut events: MessageReader<KeyboardInput>,
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    mut playback: ResMut<Playback>,
) {
    let win = windows.single().ok().filter(|(_, w)| w.focused).map(|(e, _)| e);
    if playback_toggle_requested_with_settings(&keyboard, events.read(), win, None) {
        playback.paused = !playback.paused;
        playback.toggles += 1;
    }
}

#[test]
fn focus_loss_unfocused_and_repeats_never_toggle_playback() {
    let key = |window, key_code, state, repeat| KeyboardInput {
        key_code,
        logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
        state,
        text: None,
        repeat,
        window,
    };
    for code in [KeyCode::Space, KeyCode::KeyP] {
        let mut app = App::new();
        app.add_plugins(InputPlugin).init_resource::<Playback>().add_systems(Update, sample_playback);
        let window = app.world_mut().spawn((Window::default(), PrimaryWindow)).id();
        let send = |app: &mut App, evs: &[(KeyCode, ButtonState, bool)]| {
            for &(c, s, r) in evs {
                app.world_mut().write_message(key(window, c, s, r));
            }
            app.update();
        };

        send(&mut app, &[(code, ButtonState::Pressed, false)]);
        assert!(app.world().resource::<Playback>().paused && app.world().resource::<Playback>().toggles == 1);
        // Focus lost + repeat cannot resume
        app.world_mut().write_message(KeyboardFocusLost);
        send(&mut app, &[]);
        send(&mut app, &[(code, ButtonState::Pressed, true)]);
        assert!(app.world().resource::<Playback>().paused && app.world().resource::<Playback>().toggles == 1);
        // Unfocused fresh press cannot toggle
        app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
        send(&mut app, &[(code, ButtonState::Released, false)]);
        send(&mut app, &[(code, ButtonState::Pressed, false)]);
        assert!(app.world().resource::<Playback>().paused && app.world().resource::<Playback>().toggles == 1);
        // Focused fresh press resumes
        app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
        send(&mut app, &[(code, ButtonState::Released, false)]);
        send(&mut app, &[(code, ButtonState::Pressed, false)]);
        assert!(!app.world().resource::<Playback>().paused && app.world().resource::<Playback>().toggles == 2);
    }
}
