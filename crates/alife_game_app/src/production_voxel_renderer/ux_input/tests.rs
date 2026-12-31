use super::*;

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

        // Separate, accepted submissions: Queued -> Failed -> Queued -> Complete -> repeat Complete.
        let mut ux = care_dock::tests::ux();
        for (status, expected_kind, chimes) in [
            (&queued, SaveBannerKind::Pending, 0),
            (&failed, SaveBannerKind::Failed, 0),
            (&queued, SaveBannerKind::Pending, 0),
            (&complete, SaveBannerKind::Saved, 1),
            (&complete, SaveBannerKind::Saved, 1),
        ] {
            let tr = ux.poll_gpu_runtime_save_status(status);
            apply_save_transition(tr, &ux, Some(&mut feedback), Some(&mut audio));
            assert_eq!((feedback.kind, audio.pending.len()), (expected_kind, chimes));
            if chimes > 0 {
                assert_eq!(audio.pending, vec![AudioCue::SaveChime]);
            }
        }

        // Even without SaveFeedbackState resource, SaveChime still obeys transition gating.
        audio.pending.clear();
        apply_save_transition(SaveStatusTransition::Pending, &ux, None, Some(&mut audio));
        apply_save_transition(SaveStatusTransition::Failed, &ux, None, Some(&mut audio));
        assert!(audio.pending.is_empty());
        apply_save_transition(SaveStatusTransition::Complete, &ux, None, Some(&mut audio));
        assert_eq!(audio.pending, vec![AudioCue::SaveChime]);
    }
}
