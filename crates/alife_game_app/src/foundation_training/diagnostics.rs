//! Offline measurements; none of these values is fed back into the policy.
use alife_core::{OrganismId, Tick, Validate};
use alife_training::ReplaySpeechTarget;
use alife_world::AudibleUtterance;

use super::FoundationTeacherLesson;

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct FoundationSpeechBehaviorDiagnostics {
    pub vocalize_available_rows: usize,
    pub vocalize_selected_rows: usize,
    /// Positive payload label AND Vocalize in the sampled legal support.
    pub vocalize_opportunities: usize,
    pub selected_vocalize_opportunities: usize,
    pub valid_utterance_rows: usize,
    pub valid_utterance_opportunities: usize,
    pub correct_utterance_opportunities: usize,
    pub selected_vocalize_rate: Option<f64>,
    pub valid_utterance_rate: Option<f64>,
    pub correct_utterance_rate: Option<f64>,
}

pub(crate) fn vocalize_action_evidence(
    forced_slots: &[u8],
    representative: u16,
    motors: &[u16; 6],
    support: u32,
) -> (bool, bool) {
    let is_vocal = |index: u16| forced_slots.get(usize::from(index)) == Some(&3);
    let selected = is_vocal(representative) || is_vocal(motors[3]);
    let available = forced_slots.iter().enumerate().any(|(index, slot)| {
        *slot == 3 && support & 1_u32.checked_shl(index as u32).unwrap_or(0) != 0
    });
    (available, selected)
}

pub(crate) fn speech_output_evidence(
    utterances: &[AudibleUtterance],
    speaker: OrganismId,
    tick: Tick,
    target: Option<ReplaySpeechTarget>,
) -> (bool, bool) {
    let expected = target.and_then(|label| {
        label.token.map(|first| {
            let mut tokens = vec![first];
            tokens.extend(
                label
                    .continuation
                    .into_iter()
                    .take_while(|token| *token != 0),
            );
            tokens
        })
    });
    let mut valid = false;
    let mut correct = false;
    for utterance in utterances.iter().filter(|utterance| {
        utterance.source_kind == alife_core::UtteranceSourceKind::Creature
            && utterance.speaker_id == Some(speaker)
            && utterance.emitted_tick == tick
    }) {
        if utterance.validate_contract().is_ok() && !utterance.tokens.is_empty() {
            valid = true;
            correct |= expected.as_ref().is_some_and(|tokens| {
                utterance
                    .tokens
                    .iter()
                    .map(|token| token.raw())
                    .eq(tokens.iter().copied())
            });
        }
    }
    (valid, correct)
}

impl FoundationSpeechBehaviorDiagnostics {
    pub(crate) fn observe(
        &mut self,
        available: bool,
        selected: bool,
        positive_label: bool,
        valid: bool,
        correct: bool,
    ) {
        self.vocalize_available_rows += usize::from(available);
        self.vocalize_selected_rows += usize::from(selected);
        self.valid_utterance_rows += usize::from(valid);
        if positive_label && available {
            self.vocalize_opportunities += 1;
            self.selected_vocalize_opportunities += usize::from(selected);
            self.valid_utterance_opportunities += usize::from(valid);
            self.correct_utterance_opportunities += usize::from(correct);
        }
        let rate = |count| {
            (self.vocalize_opportunities != 0)
                .then(|| count as f64 / self.vocalize_opportunities as f64)
        };
        self.selected_vocalize_rate = rate(self.selected_vocalize_opportunities);
        self.valid_utterance_rate = rate(self.valid_utterance_opportunities);
        self.correct_utterance_rate = rate(self.correct_utterance_opportunities);
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationLessonBudget {
    pub lesson: FoundationTeacherLesson,
    pub demonstrations: usize,
    pub records: usize,
    pub loss_windows: usize,
    pub burn_in_replay_rows: usize,
    /// Sum of the unchanged per-window episode weights, not a new weight.
    pub episode_loss_budget: f64,
    pub positive_payload_label_rows: usize,
    pub silence_payload_label_rows: usize,
    pub unlabeled_payload_rows: usize,
    pub positive_payload_token_steps: usize,
    pub selected_vocalize_rows: usize,
}

impl FoundationLessonBudget {
    pub(crate) fn new(lesson: FoundationTeacherLesson) -> Self {
        Self {
            lesson,
            demonstrations: 0,
            records: 0,
            loss_windows: 0,
            burn_in_replay_rows: 0,
            episode_loss_budget: 0.0,
            positive_payload_label_rows: 0,
            silence_payload_label_rows: 0,
            unlabeled_payload_rows: 0,
            positive_payload_token_steps: 0,
            selected_vocalize_rows: 0,
        }
    }

    pub(crate) fn observe_labels(&mut self, targets: &[Option<ReplaySpeechTarget>]) {
        self.demonstrations += 1;
        self.records += targets.len();
        for target in targets {
            match target {
                Some(label) if label.token.is_some() => {
                    self.positive_payload_label_rows += 1;
                    self.positive_payload_token_steps += label.len();
                }
                Some(_) => self.silence_payload_label_rows += 1,
                None => self.unlabeled_payload_rows += 1,
            }
        }
    }
}
