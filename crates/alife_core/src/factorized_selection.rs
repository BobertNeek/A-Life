use crate::{
    ActionCommand, ActionKind, ActionTarget, BoundedCoordinationSummary, BoundedMotorPayload, ChannelCommand,
    CoordinationGroup, ExperienceSequenceId, MotorChannel, MotorCommandBundle, OrganismId, PerceptionFrame,
    ScaffoldContractError, SpeechMotorPayload, Tick, Vec3f,
};

pub const VOCAL_CHANNEL_PAYLOAD_MAGIC_V1: u32 = 0x5348_5031;
pub const VOCAL_CHANNEL_FLAG_PROMPTED_V1: u32 = 1 << 0;
pub const VOCAL_CHANNEL_FLAG_ANCILLARY_V1: u32 = 1 << 1;
pub const VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1: u32 = 1 << 2;

/// Exact selected command contents, independent of the experience sequence
/// assigned after neural dispatch. The enclosing transaction binds sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointActionSelectionV1 {
    schema_version: u16,
    candidate_slots: [u16; 6],
    bundle_digest: [u64; 4],
}

impl JointActionSelectionV1 {
    pub fn new(candidate_slots: [u16; 6], bundle: &MotorCommandBundle) -> Result<Self, ScaffoldContractError> {
        let value = Self { schema_version: 1, candidate_slots, bundle_digest: normalized_motor_bundle_digest(bundle)? };
        value.validate()?;
        Ok(value)
    }
    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1
            || self.bundle_digest == [0; 4]
            || self.candidate_slots.iter().all(|v| *v == 0)
            || self.candidate_slots.iter().any(|v| usize::from(*v) > crate::MAX_ACTION_CANDIDATES)
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        for (index, value) in self.candidate_slots.iter().enumerate() {
            if *value != 0 && self.candidate_slots[..index].contains(value) {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
        }
        Ok(())
    }
    pub const fn candidate_slots(&self) -> [u16; 6] {
        self.candidate_slots
    }
    pub fn validate_bundle(&self, bundle: &MotorCommandBundle) -> Result<(), ScaffoldContractError> {
        self.validate()?;
        if normalized_motor_bundle_digest(bundle)? != self.bundle_digest {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        Ok(())
    }
    pub fn write_canonical(&self, digest: &mut crate::CanonicalDigestBuilder) {
        digest.write_u16(self.schema_version);
        for value in self.candidate_slots {
            digest.write_u16(value);
        }
        for value in self.bundle_digest {
            digest.write_u64(value);
        }
    }
    pub fn validate_decision(&self, decision: &crate::DecisionSnapshot) -> Result<(), ScaffoldContractError> {
        if let Some(bundle) = &decision.selected_bundle {
            return self.validate_bundle(bundle);
        }
        // Historical callers can omit a bundle for a single global command.
        // A genuinely joint receipt cannot match this one-command fallback.
        let bundle = arbitrate_gpu_selected_command_into_factorized_bundle(
            decision.organism_id,
            decision.sequence_id,
            decision.decision_tick,
            Vec::new(),
            &decision.selected_action,
            None,
            false,
        )?;
        self.validate_bundle(&bundle)
    }
}

pub fn normalized_motor_bundle_digest(bundle: &MotorCommandBundle) -> Result<[u64; 4], ScaffoldContractError> {
    let mut normalized = bundle.clone();
    normalized.sequence_id = ExperienceSequenceId(1);
    normalized.canonical_digest()
}

pub fn channel_command_for_action(
    channel: MotorChannel,
    command: &ActionCommand,
) -> Result<ChannelCommand, ScaffoldContractError> {
    let target = (command.target_entity.is_some() || command.target_position.is_some())
        .then(|| ActionTarget::new(command.target_entity, command.target_position));
    ChannelCommand::new(
        channel,
        command.action_id,
        target,
        command.target_position.unwrap_or(Vec3f::ZERO),
        command.intensity,
        command.duration_ticks,
        0.0,
        command.confidence,
        0,
    )
}

pub fn factorized_motor_channel_order(channel: MotorChannel) -> u16 {
    match channel {
        MotorChannel::Locomotion => 0,
        MotorChannel::Orientation => 1,
        MotorChannel::Manipulation => 2,
        MotorChannel::Vocal => 3,
        MotorChannel::Posture => 4,
        MotorChannel::SpeciesSpecific(id) => 0x100 + u16::from(id),
    }
}

pub fn arbitrate_gpu_selected_command_into_factorized_bundle(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    tick: Tick,
    channel_commands: Vec<ChannelCommand>,
    selected_action: &ActionCommand,
    speech_payload: Option<&SpeechMotorPayload>,
    speech_prompted: bool,
) -> Result<MotorCommandBundle, ScaffoldContractError> {
    arbitrate_gpu_selected_command_into_factorized_bundle_with_flags(
        organism_id,
        sequence_id,
        tick,
        channel_commands,
        selected_action,
        speech_payload,
        u32::from(speech_prompted) * VOCAL_CHANNEL_FLAG_PROMPTED_V1,
    )
}

#[expect(clippy::too_many_arguments, reason = "shared motor ABI keeps neural evidence and speech flags explicit")]
fn arbitrate_gpu_selected_command_into_factorized_bundle_with_flags(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    tick: Tick,
    mut channel_commands: Vec<ChannelCommand>,
    selected_action: &ActionCommand,
    speech_payload: Option<&SpeechMotorPayload>,
    speech_prompt_flags: u32,
) -> Result<MotorCommandBundle, ScaffoldContractError> {
    let selected_channel = match selected_action.kind {
        ActionKind::Idle | ActionKind::Hold | ActionKind::Rest | ActionKind::Inspect | ActionKind::Gesture => {
            MotorChannel::Posture
        }
        ActionKind::Move => MotorChannel::Locomotion,
        ActionKind::Look => MotorChannel::Orientation,
        ActionKind::Interact | ActionKind::Write => MotorChannel::Manipulation,
        ActionKind::Vocalize => MotorChannel::Vocal,
    };
    let selected = channel_command_for_action(selected_channel, selected_action)?;
    if let Some(existing) = channel_commands.iter_mut().find(|command| command.channel == selected.channel) {
        *existing = selected;
    } else {
        channel_commands.push(selected);
    }
    let vocal_ancillary = selected_channel != MotorChannel::Vocal;
    if vocal_ancillary && speech_payload.is_none() {
        channel_commands.retain(|command| command.channel != MotorChannel::Vocal);
    }
    // The speech receipt belongs to the selected Vocal channel, including
    // when a different channel owns the compatibility/global winner.
    if let Some(payload) = speech_payload {
        let vocal = channel_commands
            .iter_mut()
            .find(|command| command.channel == MotorChannel::Vocal)
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        let allowed_prompt = VOCAL_CHANNEL_FLAG_PROMPTED_V1 | VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1;
        if speech_prompt_flags & !allowed_prompt != 0 {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let mut flags = speech_prompt_flags;
        if vocal_ancillary {
            flags |= VOCAL_CHANNEL_FLAG_ANCILLARY_V1;
        }
        let mut values = Vec::with_capacity(payload.tokens.len() + 4);
        values.push(VOCAL_CHANNEL_PAYLOAD_MAGIC_V1);
        values.push(u32::from(payload.speech_act.raw()));
        values.push(flags);
        values.push((payload.confidence.raw() * 65_535.0).round() as u32);
        values.extend(payload.tokens.iter().map(|token| u32::from(token.raw())));
        vocal.payload = BoundedMotorPayload::new(values)?;
    }
    channel_commands.sort_by_key(|command| factorized_motor_channel_order(command.channel));
    let coordination = (channel_commands.len() > 1).then(|| BoundedCoordinationSummary {
        groups: vec![CoordinationGroup {
            group_id: 0,
            channels: channel_commands.iter().map(|command| command.channel).collect(),
        }],
    });
    let bundle = MotorCommandBundle::new(organism_id, sequence_id, tick, channel_commands)?;
    if let Some(coordination) = coordination {
        bundle.with_coordination(coordination)
    } else {
        Ok(bundle)
    }
}

fn factorized_motor_channel_for_action(kind: ActionKind) -> Option<MotorChannel> {
    match kind {
        ActionKind::Move => Some(MotorChannel::Locomotion),
        ActionKind::Look => Some(MotorChannel::Orientation),
        ActionKind::Interact | ActionKind::Write => Some(MotorChannel::Manipulation),
        ActionKind::Vocalize => Some(MotorChannel::Vocal),
        ActionKind::Hold | ActionKind::Rest | ActionKind::Inspect => Some(MotorChannel::Posture),
        ActionKind::Idle | ActionKind::Gesture => None,
    }
}

#[must_use]
pub fn speech_prompt_flags_for_frame(organism_id: OrganismId, frame: &PerceptionFrame) -> u32 {
    let mut flags = 0_u32;
    for token in frame.sensory().language_context.heard_tokens.iter().flatten() {
        match token.source_kind {
            crate::UtteranceSourceKind::Player => {
                flags |= VOCAL_CHANNEL_FLAG_PROMPTED_V1;
            }
            crate::UtteranceSourceKind::Creature if token.speaker_id != Some(organism_id) => {
                flags |= VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1;
            }
            _ => {}
        }
    }
    flags
}

#[expect(clippy::too_many_arguments, reason = "shared motor ABI keeps neural evidence and world candidates explicit")]
pub fn factorized_motor_bundle_for_candidates(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    tick: Tick,
    frame: &PerceptionFrame,
    candidate_slots: [u16; 6],
    channels: &[MotorChannel],
    compatibility_command: &crate::ActionCommand,
    selected_candidate_index: u16,
    speech_payload: Option<&crate::SpeechMotorPayload>,
    speech_prompted: bool,
) -> Result<MotorCommandBundle, ScaffoldContractError> {
    factorized_motor_bundle_for_candidates_with_speech_flags(
        organism_id,
        sequence_id,
        tick,
        frame,
        candidate_slots,
        channels,
        compatibility_command,
        selected_candidate_index,
        speech_payload,
        u32::from(speech_prompted) * VOCAL_CHANNEL_FLAG_PROMPTED_V1,
    )
}

#[expect(clippy::too_many_arguments, reason = "shared motor ABI keeps neural evidence and world candidates explicit")]
pub fn factorized_motor_bundle_for_candidates_with_speech_flags(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    tick: Tick,
    frame: &PerceptionFrame,
    candidate_slots: [u16; 6],
    channels: &[MotorChannel],
    compatibility_command: &crate::ActionCommand,
    selected_candidate_index: u16,
    speech_payload: Option<&crate::SpeechMotorPayload>,
    speech_prompt_flags: u32,
) -> Result<MotorCommandBundle, ScaffoldContractError> {
    let mut channel_commands = Vec::with_capacity(channels.len());
    for head_channel in channels {
        let slot = match head_channel {
            MotorChannel::Locomotion => 0,
            MotorChannel::Orientation => 1,
            MotorChannel::Manipulation => 2,
            MotorChannel::Vocal => 3,
            MotorChannel::Posture => 4,
            MotorChannel::SpeciesSpecific(_) => 5,
        };
        let encoded = candidate_slots.get(slot).copied().ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if encoded == 0 || encoded - 1 == selected_candidate_index {
            continue;
        }
        let candidate_index = encoded - 1;
        let candidate = *frame
            .candidates()
            .get(usize::from(candidate_index))
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        let command = candidate.to_command(organism_id, candidate.sensor_confidence)?;
        let channel =
            factorized_motor_channel_for_action(command.kind).ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if channel != *head_channel {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        if channel == MotorChannel::Vocal && speech_payload.is_none() {
            continue;
        }
        let channel_command = channel_command_for_action(channel, &command)?;
        channel_commands.push(channel_command);
    }
    arbitrate_gpu_selected_command_into_factorized_bundle_with_flags(
        organism_id,
        sequence_id,
        tick,
        channel_commands,
        compatibility_command,
        speech_payload,
        speech_prompt_flags,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ActionCandidate, ActionId, BodySnapshot, CandidateActionFamily, CandidateFeatureVector,
        CandidateObservationRef, Confidence, DurationTicks, HomeostaticSnapshot, LanguageTokenId, NormalizedScalar,
        PerceptionContextBlock, PerceptionFrameDraft, Pose, SensorProfile, SensorProfileProvenance, SensoryAbiVersion,
        SensoryChannels, SensorySnapshot, SpeechActKind, Velocity,
    };

    fn test_frame() -> PerceptionFrame {
        let organism = OrganismId(7);
        let tick = Tick::new(3);
        let candidates = vec![
            ActionCandidate::new(
                0,
                ActionId(201),
                ActionKind::Move,
                CandidateActionFamily::Approach,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Move),
                Confidence::new(0.9).unwrap(),
                NormalizedScalar::new(0.0).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap(),
            ActionCandidate::new(
                1,
                ActionId(203),
                ActionKind::Interact,
                CandidateActionFamily::Contact,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Interact),
                Confidence::new(0.95).unwrap(),
                NormalizedScalar::new(0.0).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap(),
            ActionCandidate::new(
                2,
                ActionKind::Vocalize.canonical_id(),
                ActionKind::Vocalize,
                CandidateActionFamily::Other,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Vocalize),
                Confidence::new(1.0).unwrap(),
                NormalizedScalar::new(0.05).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap(),
            ActionCandidate::new(
                3,
                ActionKind::Rest.canonical_id(),
                ActionKind::Rest,
                CandidateActionFamily::Rest,
                CandidateObservationRef::None,
                ActionTarget::NONE,
                CandidateFeatureVector::zero().with_intrinsic_action_basis(ActionKind::Rest),
                Confidence::new(1.0).unwrap(),
                NormalizedScalar::new(0.05).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap(),
        ];
        PerceptionFrameDraft::new(
            organism,
            tick,
            SensorProfile::GroundedObjectSlotsV1,
            SensorySnapshot::new(organism, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap(),
            BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
            HomeostaticSnapshot::baseline(tick),
            candidates,
            SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, tick)
                .unwrap(),
            Vec::new(),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap()
    }

    fn speech_payload() -> SpeechMotorPayload {
        SpeechMotorPayload::try_new(
            SpeechActKind::Declare,
            vec![LanguageTokenId::new(3).unwrap(), LanguageTokenId::new(33).unwrap()],
            Confidence::new(0.8).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn silent_ancillary_vocal_is_omitted_while_active_ancillary_and_primary_preserve_semantics() {
        let frame = test_frame();
        let organism = frame.organism_id();
        let seq = ExperienceSequenceId(1);
        let tick = frame.tick();
        let v1_four =
            [MotorChannel::Locomotion, MotorChannel::Manipulation, MotorChannel::Vocal, MotorChannel::Posture];
        let v2_five = [
            MotorChannel::Locomotion,
            MotorChannel::Orientation,
            MotorChannel::Manipulation,
            MotorChannel::Vocal,
            MotorChannel::Posture,
        ];
        let eat_cmd = frame.candidates()[1].to_command(organism, Confidence::new(0.95).unwrap()).unwrap();
        let vocal_cmd = frame.candidates()[2].to_command(organism, Confidence::new(1.0).unwrap()).unwrap();
        let payload = speech_payload();

        // Ancillary Vocal with zero emitted tokens (None) is omitted for both V1 >=3 and V2 >=4,
        // whether slot 3 was already cleared (GPU/CPU decode) or still populated.
        for channels in [&v1_four[..], &v2_five[..]] {
            for vocal_slot in [0_u16, 3_u16] {
                let slots = [1, 0, 2, vocal_slot, 4, 0];
                let bundle = factorized_motor_bundle_for_candidates(
                    organism, seq, tick, &frame, slots, channels, &eat_cmd, 1, None, false,
                )
                .unwrap();
                assert!(bundle.channels.iter().all(|c| c.channel != MotorChannel::Vocal));
                assert_eq!(bundle.channels.len(), 3);
            }

            // Ancillary Vocal with valid emitted tokens is retained and tagged ancillary (+ prompted bit).
            for prompted in [false, true] {
                let slots = [1, 0, 2, 3, 4, 0];
                let bundle = factorized_motor_bundle_for_candidates(
                    organism,
                    seq,
                    tick,
                    &frame,
                    slots,
                    channels,
                    &eat_cmd,
                    1,
                    Some(&payload),
                    prompted,
                )
                .unwrap();
                let vocal = bundle.channels.iter().find(|c| c.channel == MotorChannel::Vocal).unwrap();
                assert_eq!(vocal.payload.values[0], VOCAL_CHANNEL_PAYLOAD_MAGIC_V1);
                let expected_flags =
                    VOCAL_CHANNEL_FLAG_ANCILLARY_V1 | (u32::from(prompted) * VOCAL_CHANNEL_FLAG_PROMPTED_V1);
                assert_eq!(vocal.payload.values[2], expected_flags);
                let selection = JointActionSelectionV1::new(slots, &bundle).unwrap();
                selection.validate_bundle(&bundle).unwrap();
            }
        }

        // Explicit primary Vocalize keeps MotorChannel::Vocal even with empty payload (None)
        // and keeps legacy primary flags (0 or 1, never ancillary) with a payload.
        let primary_empty = factorized_motor_bundle_for_candidates(
            organism,
            seq,
            tick,
            &frame,
            [1, 0, 2, 3, 4, 0],
            &v1_four,
            &vocal_cmd,
            2,
            None,
            false,
        )
        .unwrap();
        let vocal_empty = primary_empty.channels.iter().find(|c| c.channel == MotorChannel::Vocal).unwrap();
        assert!(vocal_empty.payload.values.is_empty());

        for prompted in [false, true] {
            let primary_active = factorized_motor_bundle_for_candidates(
                organism,
                seq,
                tick,
                &frame,
                [0, 0, 0, 3, 0, 0],
                &[MotorChannel::Locomotion],
                &vocal_cmd,
                2,
                Some(&payload),
                prompted,
            )
            .unwrap();
            let vocal = primary_active.channels.iter().find(|c| c.channel == MotorChannel::Vocal).unwrap();
            assert_eq!(vocal.payload.values[2], u32::from(prompted));
        }

        // Baseline 1/2-head non-Vocal selection rejects a forged speech payload.
        assert_eq!(
            factorized_motor_bundle_for_candidates(
                organism,
                seq,
                tick,
                &frame,
                [1, 0, 2, 0, 0, 0],
                &[MotorChannel::Locomotion, MotorChannel::Manipulation],
                &eat_cmd,
                1,
                Some(&payload),
                false,
            ),
            Err(ScaffoldContractError::InvalidDecisionEvidence)
        );
    }

    #[test]
    fn speech_prompt_flags_distinguish_player_peer_and_self() {
        use crate::{HeardToken, UtteranceId, UtteranceSourceKind};
        let self_id = OrganismId(1);
        let peer_id = OrganismId(2);
        let tick = Tick::new(5);
        let make_token = |source_kind, speaker_id| HeardToken {
            utterance_id: UtteranceId::new(1).unwrap(),
            sequence_position: 0,
            source_kind,
            speaker_id,
            addressee: None,
            source_entity: None,
            token_id: 1,
            source_position: Vec3f::ZERO,
            confidence: Confidence::new(1.0).unwrap(),
            teacher_channel: None,
        };
        let build_frame = |tokens: &[Option<HeardToken>]| {
            let mut sensory =
                SensorySnapshot::new(self_id, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap();
            for (slot, tok) in sensory.language_context.heard_tokens.iter_mut().zip(tokens.iter().copied()) {
                *slot = tok;
            }
            let cmd = ActionCandidate::new(
                0,
                ActionKind::Idle.canonical_id(),
                ActionKind::Idle,
                CandidateActionFamily::Idle,
                CandidateObservationRef::None,
                ActionTarget::new(None, None),
                CandidateFeatureVector::zero(),
                Confidence::new(1.0).unwrap(),
                NormalizedScalar::new(0.0).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap();
            PerceptionFrameDraft::new(
                self_id,
                tick,
                SensorProfile::GroundedObjectSlotsV1,
                sensory,
                BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
                HomeostaticSnapshot::baseline(tick),
                vec![cmd],
                SensorProfileProvenance::new(SensorProfile::GroundedObjectSlotsV1, SensoryAbiVersion::CURRENT, tick)
                    .unwrap(),
                Vec::new(),
            )
            .unwrap()
            .finalize(PerceptionContextBlock::empty())
            .unwrap()
        };

        // Self speech sets neither flag.
        let f_self = build_frame(&[Some(make_token(UtteranceSourceKind::Creature, Some(self_id)))]);
        assert_eq!(speech_prompt_flags_for_frame(self_id, &f_self), 0);

        // Peer speech sets PEER_PROMPTED only.
        let f_peer = build_frame(&[Some(make_token(UtteranceSourceKind::Creature, Some(peer_id)))]);
        assert_eq!(speech_prompt_flags_for_frame(self_id, &f_peer), VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1);

        // Player + peer sets both.
        let f_both = build_frame(&[
            Some(make_token(UtteranceSourceKind::Creature, Some(peer_id))),
            Some(make_token(UtteranceSourceKind::Player, None)),
        ]);
        assert_eq!(
            speech_prompt_flags_for_frame(self_id, &f_both),
            VOCAL_CHANNEL_FLAG_PROMPTED_V1 | VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1
        );
    }
}
