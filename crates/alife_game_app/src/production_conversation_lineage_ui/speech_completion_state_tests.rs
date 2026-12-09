//! Production composer state-helper tests only; no GPU completion handler fixture.
use super::*;

pub(super) fn state() -> ProductionConversationLineageUiState {
    ProductionConversationLineageUiState {
        input_open: false,
        naming: None,
        name_pointer_capture: false,
        input_capture_held: false,
        input_help_open: false,
        input_cue: SpeechInputCue::None,
        input_error: None,
        input: String::new(),
        address_selected: true,
        muted: false,
        narration: NarrationDisplayFrequency::Normal,
        rendered_translation_visible: true,
        raw_tokens_visible: false,
        slm_off: false,
        developer_overlay: false,
        bindings: alife_core::basic_vocabulary_bindings(),
        last_player_emission: None,
        last_player_receipt: None,
        last_creature_receipt: None,
        last_creature_utterance_id: None,
        last_creature_speaker: None,
        creature_utterance_active: false,
        status: String::new(),
        lineage_root: PathBuf::new(),
        lineage_open: false,
        family_open: false,
        family_capture: false,
        lineage_source_filter: LineageSourceFilter::All,
        lineage_data_filter: LineageDataFilter::All,
        lineage_sort: LineageSort::Overall,
        lineage_loaded: false,
        lineage_rows: Vec::new(),
        lineage_cursor: 0,
        cohort: Vec::new(),
        habitat_focus_id: None,
        habitat_partner_id: None,
    }
}

#[test]
fn inline_completion_clears_and_closes_its_submitted_draft() {
    let mut state = state();
    state.prepare_typed_speech_fixture("the submitted draft");
    state.input_cue = SpeechInputCue::Failed;
    let bindings = state.bindings.clone();
    let status = state.status.clone();
    state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Inline);
    assert!(state.input.is_empty());
    assert!(!state.input_open);
    assert_eq!(state.input_cue, SpeechInputCue::None);
    assert!(state.address_selected);
    assert_eq!(state.bindings, bindings);
    assert_eq!(state.status, status);
    state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Inline);
    assert!(state.input.is_empty());
    assert!(!state.input_open);
}
