//! Scoped dialogue acoustic lanes are enabled by an explicit raw-code marker.
use crate::{HeardToken, LanguageContextSnapshot, SensoryChannels};

/// Fixed input roles within the existing bounded acoustic channel. Unmarked
/// utterances keep the previous projection. These lanes convey what was heard,
/// including order, without evaluating predicates or choosing an action.
pub struct ScopedDialogueAcousticV1;

impl ScopedDialogueAcousticV1 {
    pub const MARKER: u32 = 239;
    pub const NOT: u32 = 225;
    pub const IF: u32 = 226;
    pub const WAIT: u32 = 227;
    pub const CANCEL: u32 = 228;
    pub const WHERE: u32 = 229;
    pub const WHO: u32 = 230;
    pub const HOW_MUCH: u32 = 231;
    pub const CLARIFY: u32 = 232;

    pub fn apply(context: &LanguageContextSnapshot, channels: &mut SensoryChannels) {
        let strongest = context
            .heard_tokens
            .iter()
            .flatten()
            .filter(|heard| heard.token_id == Self::MARKER && heard.sequence_position == 0)
            .max_by(|a, b| a.confidence.raw().total_cmp(&b.confidence.raw()));
        let Some(marker) = strongest else {
            return;
        };
        let confidence = marker.confidence.raw();
        let mut words: [Option<&HeardToken>; 5] = [None; 5];
        for heard in context
            .heard_tokens
            .iter()
            .flatten()
            .filter(|h| h.utterance_id == marker.utterance_id)
        {
            if let Some(index) = usize::from(heard.sequence_position).checked_sub(1) {
                if let Some(slot) = words.get_mut(index) {
                    *slot = Some(heard);
                }
            }
        }
        let Some(first) = words[0] else {
            return;
        };
        let leading_operand = words[1].map_or(0.0, |w| w.token_id as f32 / 255.0);
        let last_operand = words
            .iter()
            .rev()
            .flatten()
            .find(|w| w.token_id < Self::NOT)
            .map_or(0.0, |w| w.token_id as f32 / 255.0);
        let scoped = words
            .iter()
            .enumerate()
            .find_map(|(index, w)| {
                let code = w.as_ref()?.token_id;
                (Self::NOT..=Self::CLARIFY)
                    .contains(&code)
                    .then(|| ((code - Self::NOT + 1) * 5 + index as u32) as f32 / 44.0)
            })
            .unwrap_or(0.0);
        channels.auditory_acoustic[3..8].copy_from_slice(&[
            confidence,
            (first.token_id as f32 / 255.0) * confidence,
            leading_operand * confidence,
            last_operand * confidence,
            scoped * confidence,
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Confidence, UtteranceId, UtteranceSourceKind, Vec3f};

    fn heard(id: u64, position: u8, code: u32) -> HeardToken {
        HeardToken {
            utterance_id: UtteranceId::new(id).unwrap(),
            sequence_position: position,
            source_kind: UtteranceSourceKind::Player,
            speaker_id: None,
            addressee: None,
            source_entity: None,
            token_id: code,
            source_position: Vec3f::ZERO,
            confidence: Confidence::new(0.8).unwrap(),
            teacher_channel: None,
        }
    }

    #[test]
    fn marked_clause_order_is_projected_without_merging_other_speakers() {
        let mut context = LanguageContextSnapshot::default();
        let mut channels = SensoryChannels::ZERO;
        context.heard_tokens[0] = Some(heard(2, 2, 36));
        ScopedDialogueAcousticV1::apply(&context, &mut channels);
        assert_eq!(channels.auditory_acoustic, [0.0; 8]);

        for (i, code) in [239, 5, 36, 225, 5, 43].into_iter().enumerate() {
            context.heard_tokens[i + 1] = Some(heard(1, i as u8, code));
        }
        ScopedDialogueAcousticV1::apply(&context, &mut channels);
        let before = channels.auditory_acoustic;
        assert_eq!(before[3], 0.8);
        context.heard_tokens[3] = Some(heard(1, 2, 43));
        context.heard_tokens[6] = Some(heard(1, 5, 36));
        ScopedDialogueAcousticV1::apply(&context, &mut channels);
        assert_eq!(channels.auditory_acoustic[5], before[6]);
        assert_eq!(channels.auditory_acoustic[6], before[5]);
        assert_eq!(channels.auditory_acoustic[7], before[7]);
    }
}
