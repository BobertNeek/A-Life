use super::*;
use bevy::{
    input::{
        keyboard::{Key, KeyboardFocusLost},
        InputPlugin,
    },
    prelude::Query,
};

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

