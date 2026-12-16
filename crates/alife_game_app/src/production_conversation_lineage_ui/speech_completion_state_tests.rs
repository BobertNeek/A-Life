//! Speech completion must not discard edits made while translation is pending.
use super::*;

pub(super) fn state() -> ProductionConversationLineageUiState {
    ProductionConversationLineageUiState {
        address_selected: true,
        rendered_translation_visible: true,
        bindings: alife_core::basic_vocabulary_bindings(),
        ..Default::default()
    }
}

#[test]
fn worker_completion_preserves_a_reopened_newer_unicode_draft() {
    for cue in [SpeechInputCue::None, SpeechInputCue::Failed] {
        let mut state = state();
        state.prepare_typed_speech_fixture("first draft");
        state.accept_player_speech_translation();
        assert!(state.input.is_empty() && !state.input_open);
        assert_eq!(state.input_cue, SpeechInputCue::Pending);

        state.prepare_typed_speech_fixture("Élodie, 猫 🐾");
        state.input_cue = cue;
        state.address_selected = false;
        state.input_help_open = true;
        state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Worker);
        assert_eq!(state.input, "Élodie, 猫 🐾");
        assert_eq!(state.input_cue, cue);
        assert!(state.input_open && state.input_help_open && !state.address_selected);
    }
}
