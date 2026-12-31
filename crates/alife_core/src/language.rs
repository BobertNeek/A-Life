//! Stable, bounded language codes and speech acts.

use std::collections::BTreeSet;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::blake3_digest::{domain_hasher, Blake3Write};
use crate::{
    ActionId, ActionKind, Blake3Digest, CandidateObservationRef, Confidence, ContractError, ContractResult,
    ExperiencePatch, ExperienceSequenceId, GroundedObjectSlotV1, LanguageContextSnapshot, OrganismId,
    PerceptionFrameDigest, TrackedObjectId, Validate, Vec3f, WorldEntityId,
};

const CODEBOOK_DOMAIN: &[u8] = b"alife.language-codebook.v1";

/// Surface convention only: a token's meaning must still be learned from the world.
pub const BASIC_VOCABULARY_V1: &[(&str, u16)] = crate::CREATURE_ENGLISH_VOCABULARY_V2.split_at(18).0;

fn vocabulary_bindings(table: &[(&str, u16)]) -> Vec<SurfaceTokenBinding> {
    table
        .iter()
        .map(|&(word, id)| {
            SurfaceTokenBinding::try_new(word, LanguageTokenId::new(id).expect("bounded code")).expect("bounded word")
        })
        .collect()
}

pub fn basic_vocabulary_bindings() -> Vec<SurfaceTokenBinding> {
    vocabulary_bindings(BASIC_VOCABULARY_V1)
}

/// Full 191-word canonical Creature English vocabulary bindings.
pub fn creature_english_vocabulary_bindings() -> Vec<SurfaceTokenBinding> {
    vocabulary_bindings(crate::CREATURE_ENGLISH_VOCABULARY_V2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LanguageCodebookId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct LanguageTokenId(u16);

impl LanguageTokenId {
    pub fn new(raw: u16) -> ContractResult<Self> {
        (raw < LanguageCodebookV1::CODE_COUNT).then_some(Self(raw)).ok_or(ContractError::PhenotypeCompile)
    }
    pub const fn raw(self) -> u16 {
        self.0
    }
}

impl<'de> Deserialize<'de> for LanguageTokenId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(u16::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct UtteranceId(u64);

impl UtteranceId {
    pub fn new(raw: u64) -> ContractResult<Self> {
        (raw != 0).then_some(Self(raw)).ok_or(ContractError::InvalidId)
    }
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for UtteranceId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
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
    ) -> ContractResult<Self> {
        Self { utterance_id, source_kind: UtteranceSourceKind::Player, addressee, source_position, tokens }.validated()
    }
}

impl Validate for PlayerUtterance {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.source_kind != UtteranceSourceKind::Player
                || self.tokens.is_empty()
                || self.tokens.len() > usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)
                || self.tokens.iter().any(|t| t.raw() == 0),
            ContractError::InvalidPerceptionFrame
        );
        if let Some(a) = self.addressee {
            a.validate()?;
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
    pub fn try_new(surface: impl Into<String>, token: LanguageTokenId) -> ContractResult<Self> {
        Self { surface: surface.into().trim().to_lowercase(), token }.validated()
    }
}

impl Validate for SurfaceTokenBinding {
    fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(
            self.surface.is_empty()
                || self.surface.chars().count() > 64
                || self.surface.chars().any(char::is_whitespace)
                || self.token.raw() == 0,
            ContractError::InvalidPerceptionFrame,
        )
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
    ) -> ContractResult<Self> {
        Self { utterance_id, addressee, input, known_bindings }.validated()
    }
    pub fn raw_tokens(&self) -> Vec<LanguageTokenId> {
        match &self.input {
            SpeechTranslationInput::PlayerText { .. } => Vec::new(),
            SpeechTranslationInput::CreatureTokens { tokens } => tokens.clone(),
        }
    }
}

impl Validate for SpeechTranslationRequest {
    fn validate_contract(&self) -> ContractResult<()> {
        let err = ContractError::InvalidPerceptionFrame;
        if let Some(a) = self.addressee {
            a.validate()?;
        }
        bail_if!(self.known_bindings.len() > SPEECH_TRANSLATION_MAX_BINDINGS, err);
        for b in &self.known_bindings {
            b.validate_contract()?;
        }
        let unique: BTreeSet<&str> = self.known_bindings.iter().map(|b| b.surface.as_str()).collect();
        bail_if!(unique.len() != self.known_bindings.len(), err);
        match &self.input {
            SpeechTranslationInput::PlayerText { text } => {
                let len = text.chars().count();
                bail_if!(len == 0 || len > SPEECH_TRANSLATION_MAX_SURFACE_CHARS, err);
            }
            SpeechTranslationInput::CreatureTokens { tokens } => {
                bail_if!(
                    tokens.is_empty()
                        || tokens.len() > usize::from(LanguageCodebookV1::MAX_GENERATED_TOKENS)
                        || tokens.iter().any(|t| t.raw() == 0),
                    err
                );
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
    fn validate_contract(&self) -> ContractResult<()> {
        if let Some(a) = self.addressee {
            a.validate()?;
        }
        bail_if!(
            self.literal_tokens.is_empty()
                || self.literal_tokens.len() > usize::from(LanguageCodebookV1::MAX_HEARD_TOKENS)
                || self.literal_tokens.iter().any(|t| t.raw() == 0)
                || self.novel_tokens.len() > self.literal_tokens.len()
                || self.novel_tokens.iter().any(|n| {
                    n.surface.trim().is_empty()
                        || n.surface.chars().count() > 64
                        || !self.literal_tokens.contains(&n.token)
                })
                || self.literal_text.trim().is_empty()
                || self.rendered_text.trim().is_empty()
                || self.model_identity.trim().is_empty()
                || self.model_identity.chars().count() > 128,
            ContractError::InvalidPerceptionFrame
        );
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

impl SpeechMotorPayload {
    pub fn try_new(
        speech_act: SpeechActKind,
        tokens: Vec<LanguageTokenId>,
        confidence: Confidence,
    ) -> ContractResult<Self> {
        Self { speech_act, tokens, confidence }.validated()
    }
}

impl Validate for SpeechMotorPayload {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.tokens.is_empty()
                || self.tokens.len() > usize::from(LanguageCodebookV1::MAX_GENERATED_TOKENS)
                || self.tokens.iter().any(|t| t.raw() == 0),
            ContractError::InvalidDecisionEvidence
        );
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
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
    /// Physical appearance measured at grounding allows analogy without a world-object ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias_material: Option<[u8; 3]>,
}

fn material_signature(slot: &GroundedObjectSlotV1) -> [u8; 3] {
    slot.material.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
}

impl UtteranceGroundingReceiptV2 {
    const PLAYER_CONTACT_V3: u16 = 3;

    pub fn try_from_sealed(
        patch: &ExperiencePatch,
        utterance_id: UtteranceId,
        sequence_position: u8,
        target_entity: WorldEntityId,
    ) -> ContractResult<Self> {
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
    ) -> ContractResult<Self> {
        let err = ContractError::InvalidDecisionEvidence;
        patch.validate_contract()?;
        bail_if!(patch.decision().selected_action.target_entity != Some(target_entity), err);
        let neural = patch.decision().neural_evidence()?;
        let frame = patch.pre_action().perception();
        let selected = frame.candidates().get(usize::from(neural.candidate_index)).ok_or(err)?;
        bail_if!(
            selected.action_id != patch.decision().selected_action.action_id
                || selected.target.entity != Some(target_entity),
            err
        );
        let CandidateObservationRef::ObjectSlot(slot_index) = selected.observation else { return Err(err) };
        let slot = frame
            .grounded_object_slots()
            .get(usize::from(slot_index))
            .filter(|s| s.slot_index == slot_index)
            .ok_or(err)?;
        let mut matches = frame
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .flatten()
            .filter(|h| h.utterance_id == utterance_id && h.sequence_position == sequence_position);
        let heard = matches.next().ok_or(err)?;
        bail_if!(
            matches.next().is_some() || heard.addressee != Some(patch.header().organism_id) || heard.token_id == 0,
            err
        );
        if schema_version == Self::PLAYER_CONTACT_V3 {
            bail_if!(!player_alias_contact(patch, heard, selected, slot), err);
        } else {
            bail_if!(
                heard.source_kind == UtteranceSourceKind::Player
                    || !patch.outcome().success
                    || patch.outcome().physical.target_entity != Some(target_entity),
                err
            );
        }
        let token = LanguageTokenId::new(u16::try_from(heard.token_id).map_err(|_| err)?)?;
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
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.target_entity.validate()?;
        self.tracked_target.validate()?;
        self.selected_action_id.validate()?;
        if let Some(s) = self.speaker_id {
            s.validate()?;
        }
        if let Some(s) = self.source_entity {
            s.validate()?;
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
        crate::reject_if(
            !valid_source
                || (self.source_kind == UtteranceSourceKind::Creature && self.speaker_id.is_none())
                || self.token.raw() == 0
                || (self.alias_material.is_some() && !(129..=192).contains(&self.token.raw()))
                || self.frame_digest.0 == [0; 4]
                || self.outcome_tick < self.exposure_tick,
            ContractError::InvalidDecisionEvidence,
        )
    }
}

/// Only physical co-occurrence is evidence.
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
        || frame
            .candidates()
            .iter()
            .any(|o| o.target.position == selected.target.position && o.target.entity != selected.target.entity)
    {
        return false;
    }
    let words = &frame.sensory().language_context.heard_tokens;
    if alias.sequence_position == 0
        || !words.iter().flatten().enumerate().all(|(i, w)| {
            w.utterance_id == alias.utterance_id
                && usize::from(w.sequence_position) == i
                && w.source_kind == UtteranceSourceKind::Player
                && w.speaker_id.is_none()
                && w.teacher_channel.is_none()
                && w.source_entity.is_none()
                && w.addressee == alias.addressee
                && w.source_position == alias.source_position
                && w.confidence.raw() > 0.0
                && (w.sequence_position == alias.sequence_position || !(129..=192).contains(&w.token_id))
                && crate::CREATURE_ENGLISH_ROLE_MASKS[w.token_id as usize] & 0x10 == 0
        })
    {
        return false;
    }
    let command = &patch.decision().selected_action;
    let outcome = patch.outcome();
    let physical = if let Some(joint) = &outcome.joint {
        let Some(ch) = crate::experience::representative_joint_channel_outcome(command, joint) else { return false };
        if !ch.execution_evidence.is_some_and(|e| e.succeeded) {
            return false;
        }
        ch.physical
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

/// Bounded, non-authoritative associations observed only from sealed life experience.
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
    copy_getters! { last_sequence_id: u64 }
    slice_getters! { entries: &[LanguageGroundingEntry], utterance_receipts_v2: &[UtteranceGroundingReceiptV2] }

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
                let known = self.utterance_receipts_v2.iter().rev().find(|r| {
                    u32::from(r.token.raw()) == word.token_id
                        && r.utterance_id != word.utterance_id
                        && r.outcome_tick < tick
                        && r.alias_material.is_some()
                })?;
                let delta: u16 =
                    known.alias_material?.iter().zip(observed).map(|(a, b)| u16::from(a.abs_diff(b))).sum();
                Some((1.0 - f32::from(delta) / 96.0).max(0.0) * word.confidence.raw())
            })
            .fold(0.0, f32::max)
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(
            self.entries.len() > LANGUAGE_GROUNDING_LEDGER_CAPACITY
                || self.utterance_receipts_v2.len() > LANGUAGE_GROUNDING_LEDGER_CAPACITY
                || ((!self.entries.is_empty() || !self.utterance_receipts_v2.is_empty())
                    && self.last_grounding_v2_sequence_id == 0)
                || self
                    .entries
                    .iter()
                    .any(|e| e.token.raw() == 0 || e.exposures == 0 || e.successful_outcomes > e.exposures)
                || self
                    .entries
                    .windows(2)
                    .any(|p| (p[0].token.raw(), p[0].action.raw()) >= (p[1].token.raw(), p[1].action.raw()))
                || self.utterance_receipts_v2.iter().any(|r| r.validate_contract().is_err())
                || self.utterance_receipts_v2.windows(2).any(|p| p[0].sequence_id.raw() >= p[1].sequence_id.raw()),
            ContractError::InvalidMemoryQuery,
        )
    }
    pub fn observe_grounding_v2(&mut self, receipt: UtteranceGroundingReceiptV2) -> ContractResult<()> {
        bail_if!(
            receipt.schema_version != UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION,
            ContractError::InvalidDecisionEvidence
        );
        self.record_grounding(receipt)
    }
    fn record_grounding(&mut self, receipt: UtteranceGroundingReceiptV2) -> ContractResult<()> {
        receipt.validate_contract()?;
        let sequence = receipt.sequence_id.raw();
        bail_if!(
            sequence <= self.last_grounding_v2_sequence_id
                || self.utterance_receipts_v2.len() == LANGUAGE_GROUNDING_LEDGER_CAPACITY,
            ContractError::LearningReplayRejected
        );
        self.last_grounding_v2_sequence_id = sequence;
        if let Some(entry) =
            self.entries.iter_mut().find(|e| e.token == receipt.token && e.action == receipt.selected_action)
        {
            entry.exposures = entry.exposures.saturating_add(1);
            entry.successful_outcomes = entry.successful_outcomes.saturating_add(1);
        } else {
            if self.entries.len() == LANGUAGE_GROUNDING_LEDGER_CAPACITY {
                let eviction = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| (e.exposures, e.token.raw(), e.action.raw()))
                    .map(|(i, _)| i)
                    .ok_or(ContractError::InvalidMemoryQuery)?;
                self.entries.remove(eviction);
            }
            self.entries.push(LanguageGroundingEntry {
                token: receipt.token,
                action: receipt.selected_action,
                exposures: 1,
                successful_outcomes: 1,
            });
            self.entries.sort_by_key(|e| (e.token.raw(), e.action.raw()));
        }
        self.utterance_receipts_v2.push(receipt);
        self.validate_contract()
    }
    pub fn observe_sealed(&mut self, patch: &ExperiencePatch) -> ContractResult<()> {
        patch.validate_contract()?;
        self.observe_sealed_runtime(patch)
    }
    pub fn observe_sealed_runtime(&mut self, patch: &ExperiencePatch) -> ContractResult<()> {
        let sequence = patch.header().sequence_id.raw();
        bail_if!(sequence <= self.last_sequence_id, ContractError::LearningReplayRejected);
        self.last_sequence_id = sequence;
        if let Some(target) = patch.decision().selected_action.target_entity {
            let receipt = patch
                .pre_action()
                .perception()
                .sensory()
                .language_context
                .heard_tokens
                .iter()
                .flatten()
                .filter(|h| (129..=192).contains(&h.token_id))
                .find_map(|h| {
                    let schema_version = if h.source_kind == UtteranceSourceKind::Player {
                        if self.utterance_receipts_v2.iter().any(|r| r.utterance_id == h.utterance_id) {
                            return None;
                        }
                        UtteranceGroundingReceiptV2::PLAYER_CONTACT_V3
                    } else {
                        UTTERANCE_GROUNDING_RECEIPT_V2_SCHEMA_VERSION
                    };
                    UtteranceGroundingReceiptV2::from_sealed_observation(
                        patch,
                        h.utterance_id,
                        h.sequence_position,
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
    pub fn try_from_raw(raw: u8) -> ContractResult<Self> {
        const ALL: [SpeechActKind; 8] = [
            SpeechActKind::Declare,
            SpeechActKind::Request,
            SpeechActKind::Respond,
            SpeechActKind::QueryWhat,
            SpeechActKind::QueryWhy,
            SpeechActKind::ExpressState,
            SpeechActKind::Acknowledge,
            SpeechActKind::Refuse,
        ];
        ALL.get(usize::from(raw)).copied().ok_or(ContractError::PhenotypeCompile)
    }
}

/// Frozen recurrent speech-head lane roles.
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
    pub fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(
            self.schema_version != 1
                || self.id != LanguageCodebookId(0x4C43_5631)
                || self.code_count != Self::CODE_COUNT
                || self.max_heard_tokens != Self::MAX_HEARD_TOKENS
                || self.max_generated_tokens != Self::MAX_GENERATED_TOKENS
                || self.canonical_digest != self.recompute_digest(),
            ContractError::PhenotypeCompile,
        )
    }
    fn recompute_digest(&self) -> Blake3Digest {
        let mut h = domain_hasher(CODEBOOK_DOMAIN);
        h.write_u16(self.schema_version);
        h.write_u32(self.id.0);
        h.write_u16(self.code_count);
        h.write_u8(self.max_heard_tokens);
        h.write_u8(self.max_generated_tokens);
        for v in [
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
            h.write_u16(v);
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
