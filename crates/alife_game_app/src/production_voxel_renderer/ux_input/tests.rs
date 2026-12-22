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

#[test]
fn care_audio_is_gated_on_confirmed_evidence_only() {
    use crate::production_voxel_renderer::sanctuary_audio::AudioCue;
    for action in care_dock::ACTIONS {
        for unconfirmed in [care_dock::Evidence::None, care_dock::Evidence::Rejected, care_dock::Evidence::Unavailable]
        {
            assert_eq!(care_audio_cue(action, unconfirmed), None, "{action:?} / {unconfirmed:?}");
        }
        for confirmed in [
            care_dock::Evidence::Queued,
            care_dock::Evidence::Placed(WorldEntityId(1)),
            care_dock::Evidence::Rolled(WorldEntityId(2)),
        ] {
            let cue = care_audio_cue(action, confirmed).expect("confirmed evidence must emit cue");
            if action == care_dock::Action::Pet {
                assert_eq!(cue, AudioCue::CarePet);
            }
        }
    }
}

#[test]
fn care_input_mode_parity_respects_focus_and_debug_mode_for_keyboard_mouse_and_gamepad() {
    let mut keys = ButtonInput::<KeyCode>::default();
    let pet_key = settings_runtime::bindable_to_keycode(GameAction::Pet.default_slot().primary.unwrap());
    keys.press(pet_key);

    // Focused, non-debug: pointer, keyboard, and gamepad QuickPet all work for Pet.
    assert_eq!(
        care_input_mode_flags(care_dock::Action::Pet, Some(care_dock::Action::Pet), &keys, false, true, true, None),
        (true, true, true)
    );
    // Unfocused window suppresses keyboard and gamepad care triggers.
    assert_eq!(
        care_input_mode_flags(care_dock::Action::Pet, None, &keys, false, false, true, None),
        (false, false, false)
    );
    // Debug mode suppresses both keyboard Pet and gamepad QuickPet equally.
    assert_eq!(
        care_input_mode_flags(care_dock::Action::Pet, None, &keys, true, true, true, None),
        (false, false, false)
    );
    // Gamepad QuickPet never triggers unrelated actions.
    assert_eq!(
        care_input_mode_flags(care_dock::Action::Praise, None, &ButtonInput::default(), false, true, true, None),
        (false, false, false)
    );
}
