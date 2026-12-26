//! Stable, bounded language codes and speech acts.

use std::collections::BTreeSet;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::blake3_digest::{domain_hasher, Blake3Write};
use crate::{
    ActionId, ActionKind, Blake3Digest, CandidateObservationRef, Confidence, ExperiencePatch, ExperienceSequenceId,
    GroundedObjectSlotV1, LanguageContextSnapshot, OrganismId, PerceptionFrameDigest, ScaffoldContractError,
    TrackedObjectId, Validate, Vec3f, WorldEntityId,
};

const CODEBOOK_DOMAIN: &[u8] = b"alife.language-codebook.v1";

/// Surface convention only: a token's meaning must still be learned from the world.
pub const BASIC_VOCABULARY_V1: &[(&str, u16)] = &[
    ("food", 1),
    ("toy", 2),
    ("creature", 3),
    ("obstacle", 4),
    ("look", 5),
    ("approach", 6),
    ("retreat", 7),
    ("eat", 8),
    ("get", 9),
    ("rest", 10),
    ("hungry", 11),
    ("tired", 12),
    ("play", 13),
    ("ball", 14),
    ("root", 15),
    ("fruit", 16),
    ("seed", 17),
    ("activity", 18),
];

/// Groundable first lessons, including bodily needs exposed through ordinary biology.
pub const FOUNDATION_LESSON_VOCABULARY: &[u16] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];

pub fn basic_vocabulary_bindings() -> Vec<SurfaceTokenBinding> {
    BASIC_VOCABULARY_V1
        .iter()
        .map(|(word, id)| {
            SurfaceTokenBinding::try_new(*word, LanguageTokenId::new(*id).expect("bounded vocabulary code"))
                .expect("bounded vocabulary word")
        })
        .collect()
}

/// Full 191-word canonical Creature English vocabulary bindings (`1..=18` locked V1
/// plus Semantic Gray-Code lemmas across `LanguageCodebookV1` bands; `129..=192`
/// left open for `LearnedAliasDialect` dynamic novel words).
pub fn creature_english_vocabulary_bindings() -> Vec<SurfaceTokenBinding> {
    crate::CREATURE_ENGLISH_VOCABULARY_V2
        .iter()
        .map(|(word, id)| {
            SurfaceTokenBinding::try_new(*word, LanguageTokenId::new(*id).expect("bounded creature english code"))
                .expect("bounded creature english word")
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LanguageCodebookId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct LanguageTokenId(u16);

impl LanguageTokenId {
    pub fn new(raw: u16) -> Result<Self, ScaffoldContractError> {
        (raw < LanguageCodebookV1::CODE_COUNT).then_some(Self(raw)).ok_or(ScaffoldContractError::PhenotypeCompile)
    }
    pub const fn raw(self) -> u16 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct UtteranceId(u64);

impl UtteranceId {
    pub fn new(raw: u64) -> Result<Self, ScaffoldContractError> {
        (raw != 0).then_some(Self(raw)).ok_or(ScaffoldContractError::InvalidId)
    }
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for UtteranceId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(u64::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UtteranceSourceKind {
    Player = 0,
    Creature = 1,
    Teacher = 2,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayerUtterance {
    pub utterance_id: UtteranceId,
    pub source_kind: UtteranceSourceKind,
    pub addressee: Option<OrganismId>,
    pub source_position: Vec3f,
    pub tokens: Vec<LanguageTokenId>,
}

impl PlayerUtterance {
    pub fn try_new(
        utterance_id: UtteranceId,
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        tokens: Vec<LanguageTokenId>,
    ) -> Result<Self, ScaffoldContractError> {
        let value = Self { utterance_id, source_kind: UtteranceSourceKind::Player, addressee, source_position, tokens };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for PlayerUtterance {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.source_kind != UtteranceSourceKind::Player
            || self.tokens.is_empty()
            || self.tokens.len() > usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)
            || self.tokens.iter().any(|token| token.raw() == 0)
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        if let Some(addressee) = self.addressee {
            addressee.validate()?;
        }
        self.source_position.validate()?;
        Ok(())
    }
}

pub const SPEECH_TRANSLATION_MAX_SURFACE_CHARS: usize = 512;
pub const SPEECH_TRANSLATION_MAX_BINDINGS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceTokenBinding {
    pub surface: String,
    pub token: LanguageTokenId,
}

impl SurfaceTokenBinding {
    pub fn try_new(surface: impl Into<String>, token: LanguageTokenId) -> Result<Self, ScaffoldContractError> {
        let value = Self { surface: surface.into().trim().to_lowercase(), token };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for SurfaceTokenBinding {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.surface.is_empty()
            || self.surface.chars().count() > 64
            || self.surface.chars().any(char::is_whitespace)
            || self.token.raw() == 0
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechTranslationInput {
    PlayerText { text: String },
    CreatureTokens { tokens: Vec<LanguageTokenId> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechTranslationRequest {
    pub utterance_id: UtteranceId,
    pub addressee: Option<OrganismId>,
    pub input: SpeechTranslationInput,
    pub known_bindings: Vec<SurfaceTokenBinding>,
}

impl SpeechTranslationRequest {
    pub fn try_new(
        utterance_id: UtteranceId,
        addressee: Option<OrganismId>,
        input: SpeechTranslationInput,
        known_bindings: Vec<SurfaceTokenBinding>,
    ) -> Result<Self, ScaffoldContractError> {
        let value = Self { utterance_id, addressee, input, known_bindings };
        value.validate_contract()?;
        Ok(value)
    }
    pub fn raw_tokens(&self) -> Vec<LanguageTokenId> {
        match &self.input {
            SpeechTranslationInput::PlayerText { .. } => Vec::new(),
            SpeechTranslationInput::CreatureTokens { tokens } => tokens.clone(),
        }
    }
}

impl Validate for SpeechTranslationRequest {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if let Some(addressee) = self.addressee {
            addressee.validate()?;
        }
        if self.known_bindings.len() > SPEECH_TRANSLATION_MAX_BINDINGS {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        for binding in &self.known_bindings {
            binding.validate_contract()?;
        }
        let unique_surfaces =
            self.known_bindings.iter().map(|binding| binding.surface.as_str()).collect::<BTreeSet<_>>();
        if unique_surfaces.len() != self.known_bindings.len() {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        match &self.input {
            SpeechTranslationInput::PlayerText { text } => {
                let length = text.chars().count();
                if length == 0 || length > SPEECH_TRANSLATION_MAX_SURFACE_CHARS {
                    return Err(ScaffoldContractError::InvalidPerceptionFrame);
                }
            }
            SpeechTranslationInput::CreatureTokens { tokens } => {
                if tokens.is_empty()
                    || tokens.len() > usize::from(LanguageCodebookV1::MAX_GENERATED_TOKENS)
                    || tokens.iter().any(|token| token.raw() == 0)
                {
                    return Err(ScaffoldContractError::InvalidPerceptionFrame);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NovelLanguageToken {
    pub token: LanguageTokenId,
    pub surface: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechTranslationReceipt {
    pub utterance_id: UtteranceId,
    pub addressee: Option<OrganismId>,
    pub literal_tokens: Vec<LanguageTokenId>,
    pub novel_tokens: Vec<NovelLanguageToken>,
    pub literal_text: String,
    pub rendered_text: String,
    pub confidence: Confidence,
    pub model_identity: String,
    pub assisted: bool,
    pub uncertain: bool,
}

impl Validate for SpeechTranslationReceipt {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if let Some(addressee) = self.addressee {
            addressee.validate()?;
        }
        if self.literal_tokens.is_empty()
            || self.literal_tokens.len() > usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)
            || self.literal_tokens.iter().any(|token| token.raw() == 0)
            || self.novel_tokens.len() > self.literal_tokens.len()
            || self.novel_tokens.iter().any(|novel| {
                novel.surface.trim().is_empty()
                    || novel.surface.chars().count() > 64
                    || !self.literal_tokens.contains(&novel.token)
            })
            || self.literal_text.trim().is_empty()
            || self.rendered_text.trim().is_empty()
            || self.model_identity.trim().is_empty()
            || self.model_identity.chars().count() > 128
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechMotorPayload {
    pub speech_act: SpeechActKind,
    pub tokens: Vec<LanguageTokenId>,
    pub confidence: Confidence,
}

pub const LANGUAGE_GROUNDING_LEDGER_CAPACITY: usize = 64;
pub const UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION: u16 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UtteranceGroundingReceiptV2 {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub utterance_id: UtteranceId,
    pub sequence_position: u8,
    pub source_kind: UtteranceSourceKind,
    pub speaker_id: Option<OrganismId>,
    pub source_entity: Option<WorldEntityId>,
    pub token: LanguageTokenId,
    pub target_entity: WorldEntityId,
    pub tracked_target: TrackedObjectId,
    pub selected_action_id: ActionId,
    pub selected_action: ActionKind,
    pub exposure_tick: crate::Tick,
    pub outcome_tick: crate::Tick,
    pub frame_digest: PerceptionFrameDigest,
    /// Physical appearance measured at grounding. This optional field keeps
    /// older receipts readable and permits analogy without a world-object ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias_material: Option<[u8; 3]>,
}

fn material_signature(slot: &GroundedObjectSlotV1) -> [u8; 3] {
    slot.material.map(|component| (component.clamp(0.0, 1.0) * 255.0).round() as u8)
}

impl UtteranceGroundingReceiptV2 {
    // Same bounded wire fields and ledger. V2 is strictly teacher/peer evidence.
    // V3 denotes a player's audible alias confirmed by this listener's own contact.
    const PLAYER_CONTACT_V3: u16 = 3;

    pub fn try_from_sealed(
        patch: &ExperiencePatch,
        utterance_id: UtteranceId,
        sequence_position: u8,
        target_entity: WorldEntityId,
    ) -> Result<Self, ScaffoldContractError> {
        Self::from_sealed_observation(
            patch,
            utterance_id,
            sequence_position,
            target_entity,
            UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION,
        )
    }

    fn from_sealed_observation(
        patch: &ExperiencePatch,
        utterance_id: UtteranceId,
        sequence_position: u8,
        target_entity: WorldEntityId,
        schema_version: u16,
    ) -> Result<Self, ScaffoldContractError> {
        patch.validate_contract()?;
        if patch.decision().selected_action.target_entity != Some(target_entity) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let neural = patch.decision().neural_evidence()?;
        let frame = patch.pre_action().perception();
        let selected = frame
            .candidates()
            .get(usize::from(neural.candidate_index))
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if selected.action_id != patch.decision().selected_action.action_id
            || selected.target.entity != Some(target_entity)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let CandidateObservationRef::ObjectSlot(slot_index) = selected.observation else {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        };
        let slot = frame
            .grounded_object_slots()
            .get(usize::from(slot_index))
            .filter(|slot| slot.slot_index == slot_index)
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        let mut matches = frame
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .flatten()
            .filter(|heard| heard.utterance_id == utterance_id && heard.sequence_position == sequence_position);
        let heard = matches.next().ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if matches.next().is_some() || heard.addressee != Some(patch.header().organism_id) || heard.token_id == 0 {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        if schema_version == Self::PLAYER_CONTACT_V3 {
            if !player_alias_contact(patch, heard, selected, slot) {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
        } else if heard.source_kind == UtteranceSourceKind::Player
            || !patch.outcome().success
            || patch.outcome().physical.target_entity != Some(target_entity)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let token = LanguageTokenId::new(
            u16::try_from(heard.token_id).map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?,
        )?;
        let receipt = Self {
            schema_version,
            organism_id: patch.header().organism_id,
            sequence_id: patch.header().sequence_id,
            utterance_id,
            sequence_position,
            source_kind: heard.source_kind,
            speaker_id: heard.speaker_id,
            source_entity: heard.source_entity,
            token,
            target_entity,
            tracked_target: slot.tracked_object_id,
            selected_action_id: selected.action_id,
            selected_action: selected.kind,
            exposure_tick: patch.pre_action().tick,
            outcome_tick: patch.outcome().outcome_tick,
            frame_digest: neural.frame_digest,
            alias_material: (129..=192).contains(&token.raw()).then(|| material_signature(slot)),
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.target_entity.validate()?;
        self.tracked_target.validate()?;
        self.selected_action_id.validate()?;
        if let Some(speaker) = self.speaker_id {
            speaker.validate()?;
        }
        if let Some(source) = self.source_entity {
            source.validate()?;
        }
        let valid_source = match self.source_kind {
            UtteranceSourceKind::Player => {
                self.schema_version == Self::PLAYER_CONTACT_V3
                    && self.speaker_id.is_none()
                    && self.source_entity.is_none()
                    && self.selected_action == ActionKind::Interact
                    && (1..LanguageCodebookV1::MAX_HEARD_TOKENS).contains(&self.sequence_position)
                    && self.alias_material.is_some()
            }
            _ => self.schema_version == UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION,
        };
        if !valid_source
            || (self.source_kind == UtteranceSourceKind::Creature && self.speaker_id.is_none())
            || self.token.raw() == 0
            || (self.alias_material.is_some() && !(129..=192).contains(&self.token.raw()))
            || self.frame_digest.0 == [0; 4]
            || self.outcome_tick < self.exposure_tick
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

/// Only physical co-occurrence is evidence. The Hand's world-space sound
/// origin must coincide with one uniquely observed object, and the listener
/// must have independently succeeded in touching or consuming that very object.
fn player_alias_contact(
    patch: &ExperiencePatch,
    alias: &crate::HeardToken,
    selected: &crate::ActionCandidate,
    slot: &GroundedObjectSlotV1,
) -> bool {
    let frame = patch.pre_action().perception();
    if selected.kind != ActionKind::Interact
        || selected.target.position != Some(alias.source_position)
        || slot.confidence.raw() <= 0.0
        || selected.sensor_confidence.raw() <= 0.0
        || frame.candidates().iter().any(|other| {
            other.target.position == selected.target.position && other.target.entity != selected.target.entity
        })
    {
        return false;
    }
    // A bare name may just be a call. Require context before the alias,
    // one addressed utterance, one novel code and no negative polarity.
    let words = &frame.sensory().language_context.heard_tokens;
    if alias.sequence_position == 0
        || !words.iter().flatten().enumerate().all(|(index, word)| {
            word.utterance_id == alias.utterance_id
                && usize::from(word.sequence_position) == index
                && word.source_kind == UtteranceSourceKind::Player
                && word.speaker_id.is_none()
                && word.teacher_channel.is_none()
                && word.source_entity.is_none()
                && word.addressee == alias.addressee
                && word.source_position == alias.source_position
                && word.confidence.raw() > 0.0
                && (word.sequence_position == alias.sequence_position || !(129..=192).contains(&word.token_id))
                && crate::CREATURE_ENGLISH_ROLE_MASKS[word.token_id as usize] & 0x10 == 0
        })
    {
        return false;
    }
    let command = &patch.decision().selected_action;
    let outcome = patch.outcome();
    let physical = if let Some(joint) = &outcome.joint {
        let Some(channel) = crate::experience::representative_joint_channel_outcome(command, joint) else {
            return false;
        };
        if !channel.execution_evidence.is_some_and(|e| e.succeeded) {
            return false;
        }
        channel.physical
    } else {
        if !outcome.success {
            return false;
        }
        outcome.physical
    };
    physical.target_entity == command.target_entity
        && matches!(physical.contact, crate::PhysicalContactKind::Touch | crate::PhysicalContactKind::Consumed)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageGroundingEntry {
    pub token: LanguageTokenId,
    pub action: ActionKind,
    pub exposures: u32,
    pub successful_outcomes: u32,
}

/// Bounded, non-authoritative associations observed only from sealed life
/// experience. Its recalled associations are sensory evidence, not actions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageGroundingLedger {
    last_sequence_id: u64,
    entries: Vec<LanguageGroundingEntry>,
    #[serde(default)]
    last_grounding_v2_sequence_id: u64,
    #[serde(default)]
    utterance_receipts_v2: Vec<UtteranceGroundingReceiptV2>,
}

impl LanguageGroundingLedger {
    pub fn entries(&self) -> &[LanguageGroundingEntry] {
        &self.entries
    }
    pub const fn last_sequence_id(&self) -> u64 {
        self.last_sequence_id
    }
    pub fn utterance_receipts_v2(&self) -> &[UtteranceGroundingReceiptV2] {
        &self.utterance_receipts_v2
    }

    /// Recalled material similarity for a newly heard alias. An association is
    /// scoped to its observing life and cannot be activated by its own lesson.
    pub fn alias_material_match(
        &self,
        context: &LanguageContextSnapshot,
        slot: &GroundedObjectSlotV1,
        tick: crate::Tick,
    ) -> f32 {
        let observed = material_signature(slot);
        context
            .heard_tokens
            .iter()
            .flatten()
            .filter_map(|word| {
                if !(129..=192).contains(&word.token_id) {
                    return None;
                }
                let known = self.utterance_receipts_v2.iter().rev().find(|receipt| {
                    u32::from(receipt.token.raw()) == word.token_id
                        && receipt.utterance_id != word.utterance_id
                        && receipt.outcome_tick < tick
                        && receipt.alias_material.is_some()
                })?;
                let wanted = known.alias_material?;
                let delta: u16 = wanted.iter().zip(observed).map(|(a, b)| u16::from(a.abs_diff(b))).sum();
                Some((1.0 - f32::from(delta) / 96.0).max(0.0) * word.confidence.raw())
            })
            .fold(0.0, f32::max)
    }
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.entries.len() > LANGUAGE_GROUNDING_LEDGER_CAPACITY
            || self.utterance_receipts_v2.len() > LANGUAGE_GROUNDING_LEDGER_CAPACITY
            || (!self.entries.is_empty() && self.last_grounding_v2_sequence_id == 0)
            || (!self.utterance_receipts_v2.is_empty() && self.last_grounding_v2_sequence_id == 0)
            || self.entries.iter().any(|entry| {
                entry.token.raw() == 0 || entry.exposures == 0 || entry.successful_outcomes > entry.exposures
            })
            || self
                .entries
                .windows(2)
                .any(|pair| (pair[0].token.raw(), pair[0].action.raw()) >= (pair[1].token.raw(), pair[1].action.raw()))
            || self.utterance_receipts_v2.iter().any(|receipt| receipt.validate_contract().is_err())
            || self.utterance_receipts_v2.windows(2).any(|pair| pair[0].sequence_id.raw() >= pair[1].sequence_id.raw())
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        Ok(())
    }
    pub fn observe_grounding_v2(&mut self, receipt: UtteranceGroundingReceiptV2) -> Result<(), ScaffoldContractError> {
        if receipt.schema_version != UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        self.record_grounding(receipt)
    }
    fn record_grounding(&mut self, receipt: UtteranceGroundingReceiptV2) -> Result<(), ScaffoldContractError> {
        receipt.validate_contract()?;
        let sequence = receipt.sequence_id.raw();
        if sequence <= self.last_grounding_v2_sequence_id
            || self.utterance_receipts_v2.len() == LANGUAGE_GROUNDING_LEDGER_CAPACITY
        {
            return Err(ScaffoldContractError::LearningReplayRejected);
        }
        self.last_grounding_v2_sequence_id = sequence;
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.token == receipt.token && entry.action == receipt.selected_action)
        {
            entry.exposures = entry.exposures.saturating_add(1);
            entry.successful_outcomes = entry.successful_outcomes.saturating_add(1);
        } else {
            if self.entries.len() == LANGUAGE_GROUNDING_LEDGER_CAPACITY {
                let eviction = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| (entry.exposures, entry.token.raw(), entry.action.raw()))
                    .map(|(index, _)| index)
                    .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
                self.entries.remove(eviction);
            }
            self.entries.push(LanguageGroundingEntry {
                token: receipt.token,
                action: receipt.selected_action,
                exposures: 1,
                successful_outcomes: 1,
            });
            self.entries.sort_by_key(|entry| (entry.token.raw(), entry.action.raw()));
        }
        self.utterance_receipts_v2.push(receipt);
        self.validate_contract()
    }
    pub fn observe_sealed(&mut self, patch: &ExperiencePatch) -> Result<(), ScaffoldContractError> {
        patch.validate_contract()?;
        self.observe_sealed_runtime(patch)
    }
    pub fn observe_sealed_runtime(&mut self, patch: &ExperiencePatch) -> Result<(), ScaffoldContractError> {
        let sequence = patch.header().sequence_id.raw();
        if sequence <= self.last_sequence_id {
            return Err(ScaffoldContractError::LearningReplayRejected);
        }
        self.last_sequence_id = sequence;
        // Only an addressed alias coupled to a paid, successful
        // grounded choice enters the acquired ledger. The same receipt
        // validation is shared with independently audited exposures.
        if let Some(target) = patch.decision().selected_action.target_entity {
            let receipt = patch
                .pre_action()
                .perception()
                .sensory()
                .language_context
                .heard_tokens
                .iter()
                .flatten()
                .filter(|heard| (129..=192).contains(&heard.token_id))
                .find_map(|heard| {
                    let schema_version = if heard.source_kind == UtteranceSourceKind::Player {
                        if self.utterance_receipts_v2.iter().any(|r| r.utterance_id == heard.utterance_id) {
                            return None;
                        }
                        UtteranceGroundingReceiptV2::PLAYER_CONTACT_V3
                    } else {
                        UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION
                    };
                    UtteranceGroundingReceiptV2::from_sealed_observation(
                        patch,
                        heard.utterance_id,
                        heard.sequence_position,
                        target,
                        schema_version,
                    )
                    .ok()
                });
            if let Some(receipt) = receipt {
                if self.utterance_receipts_v2.len() == LANGUAGE_GROUNDING_LEDGER_CAPACITY {
                    self.utterance_receipts_v2.remove(0);
                }
                self.record_grounding(receipt)?;
                self.validate_contract()?;
                return Ok(());
            }
        }
        #[cfg(debug_assertions)]
        self.validate_contract()?;
        Ok(())
    }
}

impl SpeechMotorPayload {
    pub fn try_new(
        speech_act: SpeechActKind,
        tokens: Vec<LanguageTokenId>,
        confidence: Confidence,
    ) -> Result<Self, ScaffoldContractError> {
        let value = Self { speech_act, tokens, confidence };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for SpeechMotorPayload {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.tokens.is_empty()
            || self.tokens.len() > usize::from(LanguageCodebookV1::MAX_GENERATED_TOKENS)
            || self.tokens.iter().any(|token| token.raw() == 0)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

impl<'de> Deserialize<'de> for LanguageTokenId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = u16::deserialize(deserializer)?;
        Self::new(raw).map_err(D::Error::custom)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LanguageTokenClass {
    SilenceUnknown = 0,
    VerbAction = 1,
    EcologicalNoun = 2,
    DriveInternalState = 3,
    ModifierSpatialRelation = 4,
    GrammarQuerySocialOperator = 5,
    LearnedAliasDialect = 6,
    NameSocialBinding = 7,
    ReservedExperimental = 8,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeechActKind {
    Declare = 0,
    Request = 1,
    Respond = 2,
    QueryWhat = 3,
    QueryWhy = 4,
    ExpressState = 5,
    Acknowledge = 6,
    Refuse = 7,
}

impl SpeechActKind {
    pub const fn raw(self) -> u8 {
        self as u8
    }
    pub fn try_from_raw(raw: u8) -> Result<Self, ScaffoldContractError> {
        match raw {
            0 => Ok(Self::Declare),
            1 => Ok(Self::Request),
            2 => Ok(Self::Respond),
            3 => Ok(Self::QueryWhat),
            4 => Ok(Self::QueryWhy),
            5 => Ok(Self::ExpressState),
            6 => Ok(Self::Acknowledge),
            7 => Ok(Self::Refuse),
            _ => Err(ScaffoldContractError::PhenotypeCompile),
        }
    }
}

/// Frozen recurrent speech-head lane roles. The head emits one 8-bit token per
/// recurrent decode step and stops after at most six steps.
pub struct SpeechDecoderLayoutV1;

impl SpeechDecoderLayoutV1 {
    pub const SCHEMA_VERSION: u16 = 1;
    pub const INPUT_WIDTH: u16 = 32;
    pub const OUTPUT_WIDTH: u16 = 32;
    pub const MOTOR_SOURCE_OFFSET: u32 = 128;
    pub const MOTOR_TARGET_OFFSET: u32 = 160;
    pub const SPEECH_ACT_START: u16 = 0;
    pub const SPEECH_ACT_COUNT: u16 = 8;
    pub const TOKEN_BIT_START: u16 = 8;
    pub const TOKEN_BIT_COUNT: u16 = 8;
    pub const EMIT_OUTPUT: u16 = 16;
    pub const STOP_OUTPUT: u16 = 17;
    pub const RECURRENT_CONTROL_START: u16 = 18;
    pub const RECURRENT_CONTROL_COUNT: u16 = 14;
    pub const fn speech_act_output(act: SpeechActKind) -> u16 {
        Self::SPEECH_ACT_START + act.raw() as u16
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct LanguageCodebookV1 {
        schema_version: u16,
        id: LanguageCodebookId,
        code_count: u16,
        max_heard_tokens: u8,
        max_generated_tokens: u8,
        canonical_digest: Blake3Digest,
    } => validate_contract
}

impl LanguageCodebookV1 {
    pub const CODE_COUNT: u16 = 256;
    pub const MAX_HEARD_TOKENS: u8 = 16;
    pub const MAX_GENERATED_TOKENS: u8 = 6;
    pub fn canonical() -> Self {
        let mut value = Self {
            schema_version: 1,
            id: LanguageCodebookId(0x4C43_5631),
            code_count: Self::CODE_COUNT,
            max_heard_tokens: Self::MAX_HEARD_TOKENS,
            max_generated_tokens: Self::MAX_GENERATED_TOKENS,
            canonical_digest: Blake3Digest::default(),
        };
        value.canonical_digest = value.recompute_digest();
        value
    }
    copy_getters! {
        id: LanguageCodebookId,
        code_count: u16,
        max_heard_tokens: u8,
        max_generated_tokens: u8,
        canonical_digest: Blake3Digest,
    }
    pub const fn classify(&self, token: LanguageTokenId) -> LanguageTokenClass {
        match token.raw() {
            0 => LanguageTokenClass::SilenceUnknown,
            1..=24 => LanguageTokenClass::VerbAction,
            25..=88 => LanguageTokenClass::EcologicalNoun,
            89..=104 => LanguageTokenClass::DriveInternalState,
            105..=120 => LanguageTokenClass::ModifierSpatialRelation,
            121..=128 => LanguageTokenClass::GrammarQuerySocialOperator,
            129..=192 => LanguageTokenClass::LearnedAliasDialect,
            193..=224 => LanguageTokenClass::NameSocialBinding,
            225..=255 => LanguageTokenClass::ReservedExperimental,
            _ => unreachable!(),
        }
    }

    /// Returns the stable content-neutral vocal symbol for a logical token.
    /// Localized words and learned meanings are separate runtime bindings.
    pub fn pronounceable_symbol(&self, token: LanguageTokenId) -> String {
        const ONSETS: [&str; 16] = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z"];
        const RHYMES: [&str; 16] = [
            "ala", "ami", "ano", "aru", "ela", "emi", "eno", "eru", "ila", "imi", "ino", "iru", "ola", "omi", "ono",
            "oru",
        ];
        if token.raw() == 0 {
            return "sil".to_owned();
        }
        let raw = usize::from(token.raw());
        format!("{}{}", ONSETS[raw / 16], RHYMES[raw % 16])
    }
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1
            || self.id != LanguageCodebookId(0x4C43_5631)
            || self.code_count != Self::CODE_COUNT
            || self.max_heard_tokens != Self::MAX_HEARD_TOKENS
            || self.max_generated_tokens != Self::MAX_GENERATED_TOKENS
            || self.canonical_digest != self.recompute_digest()
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
    fn recompute_digest(&self) -> Blake3Digest {
        let mut h = domain_hasher(CODEBOOK_DOMAIN);
        h.write_u16(self.schema_version);
        h.write_u32(self.id.0);
        h.write_u16(self.code_count);
        h.write_u8(self.max_heard_tokens);
        h.write_u8(self.max_generated_tokens);
        for value in [
            SpeechDecoderLayoutV1::SCHEMA_VERSION,
            SpeechDecoderLayoutV1::INPUT_WIDTH,
            SpeechDecoderLayoutV1::OUTPUT_WIDTH,
            SpeechDecoderLayoutV1::SPEECH_ACT_START,
            SpeechDecoderLayoutV1::SPEECH_ACT_COUNT,
            SpeechDecoderLayoutV1::TOKEN_BIT_START,
            SpeechDecoderLayoutV1::TOKEN_BIT_COUNT,
            SpeechDecoderLayoutV1::EMIT_OUTPUT,
            SpeechDecoderLayoutV1::STOP_OUTPUT,
            SpeechDecoderLayoutV1::RECURRENT_CONTROL_START,
            SpeechDecoderLayoutV1::RECURRENT_CONTROL_COUNT,
        ] {
            h.write_u16(value);
        }
        h.write_u32(SpeechDecoderLayoutV1::MOTOR_SOURCE_OFFSET);
        h.write_u32(SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET);
        for raw in 0..Self::CODE_COUNT {
            let token = LanguageTokenId(raw);
            h.write_u16(raw);
            h.write_u8(self.classify(token) as u8);
            let symbol = self.pronounceable_symbol(token);
            h.write_len(symbol.len());
            h.update(symbol.as_bytes());
        }
        Blake3Digest::from_hasher(h)
    }
}
