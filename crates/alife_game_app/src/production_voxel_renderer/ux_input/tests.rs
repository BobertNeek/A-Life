use super::*;
use bevy::{
    input::{
        keyboard::{Key, KeyboardFocusLost},
        InputPlugin,
    },
    prelude::Query,
};

#[test]
fn desktop_chords_do_not_dispatch_care_or_speed_and_leave_pointer_input_intact() {
    let idle = ButtonInput::default();
    for modifier in [KeyCode::ControlLeft, KeyCode::ControlRight, KeyCode::AltLeft, KeyCode::SuperRight] {
        let mut keys = ButtonInput::default();
        keys.press(modifier);
        keys.press(KeyCode::KeyC);
        keys.press(KeyCode::KeyV);
        keys.press(KeyCode::Digit2);
        let filtered = player_keys(&keys, &idle);
        for action in [care_dock::Action::Pet, care_dock::Action::Scold] {
            assert_eq!(
                care_input_mode_flags(action, Some(action), filtered, false, true, false, None),
                (true, false, false)
            );
        }
        assert_eq!(requested_speed_with_settings(filtered, None), None);
        // Filtering is local to world shortcuts. It leaves the original
        // event available to the text editor or other active input owner.
        assert!(keys.just_pressed(KeyCode::KeyV));
    }
    let mut keys = ButtonInput::default();
    keys.press(KeyCode::ShiftLeft);
    keys.press(KeyCode::Tab);
    assert!(player_keys(&keys, &idle).just_pressed(KeyCode::Tab));
}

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

#[test]
fn save_chime_waits_for_confirmed_disk_completion_never_queued_or_failed() {
    use super::super::{
        sanctuary_audio::{AudioCue, AudioEventQueue},
        save_feedback::{SaveBannerKind, SaveFeedbackState},
    };

    let mut ux = care_dock::tests::ux();
    let mut feedback = SaveFeedbackState::default();
    let mut audio = AudioEventQueue::default();

    // Queueing under gpu-runtime (used by both menu::Action::Save and QuickSave) must show
    // pending feedback and NEVER push SaveChime before disk completion.
    #[cfg(feature = "gpu-runtime")]
    {
        use super::super::save_feedback::SaveStatusTransition;
        ux.last_action = "Queued exact GPU runtime save: island.json".into();
        ux.last_error = None;
        record_save_submission(true, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Pending);
        assert!(audio.pending.is_empty(), "SaveChime must not play on Queued");

        // Immediate failure (e.g. runtime unavailable) shows failure with no SaveChime.
        submit_player_save(&mut ux, None, Some(&mut feedback), Some(&mut audio));
        assert!(ux.last_error.is_some());
        assert_eq!(feedback.kind, SaveBannerKind::Failed);
        assert!(audio.pending.is_empty(), "SaveChime must not play on immediate failure");

        // Async checkpoint polling: Queued -> Failed -> Queued -> Complete -> repeat Complete.
        let path = PathBuf::from("island.json");
        let tick = Tick::new(22);
        let queued = crate::GpuManualCheckpointStatus::Queued { destination: path.clone(), checkpoint_tick: tick };
        let failed =
            crate::GpuManualCheckpointStatus::Failed { destination: path.clone(), message: "disk full".into() };
        let complete = crate::GpuManualCheckpointStatus::Complete { destination: path.clone(), checkpoint_tick: tick };

        // A delayed status from the old request cannot acknowledge the
        // rejected one. Neither a queue refresh nor its completion is a retry.
        for status in [&queued, &complete] {
            let tr = ux.poll_gpu_runtime_save_status(status);
            apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
            assert_eq!(feedback.kind, SaveBannerKind::Failed);
            assert!(ux.last_error.is_some());
            assert!(audio.pending.is_empty());
        }

        // Separate, accepted submissions. Keep the transition and chime
        // checks independent of the rejected request above.
        let mut ux = care_dock::tests::ux();
        let tr = ux.poll_gpu_runtime_save_status(&queued);
        apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Pending);
        assert!(audio.pending.is_empty());

        let tr = ux.poll_gpu_runtime_save_status(&failed);
        apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Failed);
        assert!(audio.pending.is_empty(), "SaveChime must not play on async failure");

        let tr = ux.poll_gpu_runtime_save_status(&queued);
        apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Pending);
        assert!(audio.pending.is_empty());

        let tr = ux.poll_gpu_runtime_save_status(&complete);
        apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Saved);
        assert_eq!(audio.pending, vec![AudioCue::SaveChime]);

        // Unchanged Complete on a later frame does not replay SaveChime.
        let tr = ux.poll_gpu_runtime_save_status(&complete);
        apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(audio.pending, vec![AudioCue::SaveChime]);

        // Even without SaveFeedbackState resource, SaveChime still obeys transition gating.
        audio.pending.clear();
        apply_save_transition(SaveStatusTransition::Pending, &ux, None, Some(&mut audio));
        apply_save_transition(SaveStatusTransition::Failed, &ux, None, Some(&mut audio));
        assert!(audio.pending.is_empty());
        apply_save_transition(SaveStatusTransition::Complete, &ux, None, Some(&mut audio));
        assert_eq!(audio.pending, vec![AudioCue::SaveChime]);
    }

    #[cfg(not(feature = "gpu-runtime"))]
    {
        ux.last_action = "Save failed".into();
        ux.last_error = Some("disk error".into());
        record_save_submission(false, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Failed);
        assert!(audio.pending.is_empty());

        ux.last_action = "Saved production runtime state: island.json".into();
        ux.last_error = None;
        record_save_submission(true, &ux, Some(&mut feedback), Some(&mut audio));
        assert_eq!(feedback.kind, SaveBannerKind::Saved);
        assert_eq!(audio.pending, vec![AudioCue::SaveChime]);
    }
}

#[test]
fn focus_toggle_surfaces_settings_save_failure_and_keeps_disk_and_memory_aligned() {
    use super::super::save_feedback::{SaveBannerKind, SaveFeedbackState};

    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let profile_path = root.path().join("profile.json");
    let blocked_dir = root.path().join("blocked_dir");
    std::fs::create_dir_all(&blocked_dir).unwrap();

    let mut ux = care_dock::tests::ux();
    ux.ui_settings_path = profile_path.clone();
    ux.settings.source_save_path = "source.json".into();
    ux.settings.runtime_save_path = "runtime.json".into();
    ux.settings.created_world_save_path = "created.json".into();
    ux.settings.asset_manifest_path = "assets.json".into();
    ux.settings.validation_receipt = "ok".into();
    ux.settings.pause_on_focus_loss = true;
    ux.persist_ui_settings();
    assert!(ux.last_error.is_none());

    let mut settings = settings_runtime::tests::test_state(root.path());
    settings.applied.gameplay.pause_on_focus_loss = true;
    settings.draft.gameplay.pause_on_focus_loss = true;
    settings.path = blocked_dir.clone();

    // 1. PlayerSettings save failure must not silently report success or persist an unacknowledged flip.
    let mut feedback = SaveFeedbackState::default();
    toggle_pause_on_focus_loss(&mut ux, Some(&mut settings), Some(&mut feedback));
    assert!(ux.last_error.is_some());
    assert_eq!(ux.last_action, "UX settings save failed");
    assert_eq!(feedback.kind, SaveBannerKind::Failed);
    assert_eq!(feedback.label(), "Save failed: settings");
    assert!(ux.settings.pause_on_focus_loss);
    assert!(settings.applied.gameplay.pause_on_focus_loss);
    assert!(settings.draft.gameplay.pause_on_focus_loss);
    assert!(Fvr05ProductionUxSettings::from_json_file(&profile_path).unwrap().pause_on_focus_loss);

    // 2. Profile save failure rolls back player_settings.json so next launch stays consistent.
    let settings_path = root.path().join("player_settings.json");
    settings.path = settings_path.clone();
    settings.applied.save_atomic(&settings_path).unwrap();
    ux.ui_settings_path = blocked_dir;
    feedback.clear();
    toggle_pause_on_focus_loss(&mut ux, Some(&mut settings), Some(&mut feedback));
    assert!(ux.last_error.is_some());
    assert_eq!(ux.last_action, "UX settings save failed");
    assert_eq!(feedback.kind, SaveBannerKind::Failed);
    assert!(ux.settings.pause_on_focus_loss);
    assert!(settings.applied.gameplay.pause_on_focus_loss);
    let (reloaded, notice) = crate::player_settings::PlayerSettings::load_or_recover(
        &settings_path,
        None,
        None,
        None,
        ProductionFrontendProfileId::MinimumSettings30x30,
    );
    assert!(notice.is_none() && reloaded.gameplay.pause_on_focus_loss);

    // 3. When both files are writable, toggle commits cleanly to memory and both files.
    ux.ui_settings_path = profile_path.clone();
    feedback.clear();
    toggle_pause_on_focus_loss(&mut ux, Some(&mut settings), Some(&mut feedback));
    assert!(ux.last_error.is_none());
    assert!(ux.last_action.starts_with("Saved UX settings:"));
    assert_eq!(feedback.kind, SaveBannerKind::Idle);
    assert!(!ux.settings.pause_on_focus_loss);
    assert!(!settings.applied.gameplay.pause_on_focus_loss);
    assert!(!settings.draft.gameplay.pause_on_focus_loss);
    assert!(!Fvr05ProductionUxSettings::from_json_file(&profile_path).unwrap().pause_on_focus_loss);
    let (reloaded, notice) = crate::player_settings::PlayerSettings::load_or_recover(
        &settings_path,
        None,
        None,
        None,
        ProductionFrontendProfileId::MinimumSettings30x30,
    );
    assert!(notice.is_none() && !reloaded.gameplay.pause_on_focus_loss);
}
