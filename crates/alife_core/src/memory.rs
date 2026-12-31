//! Candidate-conditioned bounded episodic memory.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    ActionId, ActionKind, CandidateActionFamily, CandidateMemoryContextV1, CandidateMemoryQueryV2,
    CanonicalDigestBuilder, CognitiveContextFrame, Confidence, ContractError,
    ContractError::{InvalidMemoryQuery, ScalarOutOfRange},
    ContractResult, EpisodicDecisionKeyV2, EpisodicRetrievalContextV1, ExperiencePatch, ExperienceSequenceId, MemoryId,
    MemoryQueryEncoderV2, OrganismId, PerceptionBaseDigest, PerceptionContextBlock, PerceptionContextDigest,
    PerceptionFrame, PerceptionFrameDigest, PerceptionFrameDraft, PhysicalContactKind, Tick, Validate,
    CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES, MEMORY_LATENT_V1_COUNT, MEMORY_TARGET_RANGE, MEMORY_VALUE_V1_COUNT,
};

const MEMORY_FEATURE_VECTOR_MAX_LEN: usize = 64;
pub const MEMORY_BANK_MAX_CAPACITY: usize = 1_000_000;
pub const MEMORY_RECALL_SCHEMA_VERSION: u16 = 2;
pub const MEMORY_FAMILY_SEARCH_CAP: usize = 64;
pub const MEMORY_TARGET_SEARCH_CAP: usize = 64;
pub const MEMORY_TOTAL_SEARCH_CAP: usize = MEMORY_FAMILY_SEARCH_CAP + MEMORY_TARGET_SEARCH_CAP;
pub const MEMORY_RECALL_TOP_K: usize = 4;
pub const MEMORY_MIN_SIMILARITY: f32 = 0.72;
pub const MEMORY_MERGE_SIMILARITY: f32 = 0.98;

const CANDIDATE_MEMORY_BANK_DOMAIN: &[u8] = b"ALIFE-CANDIDATE-MEMORY-BANK-V2";

mod executed_action;
pub use executed_action::{ExecutedActionMemoryV1, ExecutedActionRecallV1, ExecutionEvidenceInspectionV1};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryRecallChannel {
    TargetLatent = 1,
    FamilyValue = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBucketReceiptKey {
    pub organism_id_raw: u64,
    pub profile_id_raw: u16,
    pub profile_schema_version: u16,
    pub sensory_abi_version_raw: u16,
    pub query_version_raw: u16,
    pub tracked_object_id_raw: u64,
    pub family_raw: u16,
    pub other_action_id_raw: u32,
    pub target_bins: [i8; CANDIDATE_FEATURE_COUNT],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetMemoryBucketReceiptKey {
    pub organism_id_raw: u64,
    pub profile_id_raw: u16,
    pub profile_schema_version: u16,
    pub sensory_abi_version_raw: u16,
    pub query_version_raw: u16,
    pub tracked_object_id_raw: u64,
    pub target_bins: [i8; CANDIDATE_FEATURE_COUNT],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryRecallDegradation {
    SearchShortlisted { candidate_index: u16, channel: MemoryRecallChannel, eligible: u32, searched: u32 },
    EmptyAfterCapacityPressure { candidate_index: u16, channel: MemoryRecallChannel },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateMemoryRecallReceipt {
    pub candidate_index: u16,
    pub query_digest: [u64; 4],
    pub target_bucket: TargetMemoryBucketReceiptKey,
    pub family_bucket: MemoryBucketReceiptKey,
    pub target_eligible: u32,
    pub target_searched: u32,
    pub target_matches: u16,
    pub family_eligible: u32,
    pub family_searched: u32,
    pub family_matches: u16,
    pub target_reused_from: Option<u16>,
    pub family_reused_from: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryRecallReceipt {
    /// Runtime recall uses an owner/generation binding, not a whole-bank audit.
    #[serde(default)]
    pub runtime_approximate: bool,
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub input_generation: u64,
    pub bank_digest: [u64; 4],
    pub base_frame_digest: PerceptionBaseDigest,
    pub context_digest: PerceptionContextDigest,
    pub candidate_count: u16,
    pub exact_bucket_reads: u32,
    pub neighbor_bucket_reads: u32,
    pub similarity_evaluations: u32,
    /// Explicit cognitive factual lookup/decode/projection work; not scalar similarity.
    /// Zero on ordinary recall. Offboard diagnostic work is never charged here.
    #[serde(default, skip_serializing_if = "execution_work_is_zero")]
    pub execution_evidence_work: u64,
    pub candidates: Vec<CandidateMemoryRecallReceipt>,
    pub degradations: Vec<MemoryRecallDegradation>,
}

fn execution_work_is_zero(work: &u64) -> bool {
    *work == 0
}

impl MemoryRecallReceipt {
    fn validate_contract(&self) -> ContractResult<()> {
        let err = InvalidMemoryQuery;
        bail_if!(self.schema_version != MEMORY_RECALL_SCHEMA_VERSION, err);
        if self.runtime_approximate {
            bail_if!(
                self.organism_id_raw == 0
                    || usize::from(self.candidate_count) > MAX_ACTION_CANDIDATES
                    || self.candidate_count == 0,
                err
            );
            return Ok(());
        }
        bail_if!(
            self.organism_id_raw == 0
                || usize::from(self.candidate_count) != self.candidates.len()
                || self.candidates.is_empty()
                || self.candidates.len() > MAX_ACTION_CANDIDATES
                || self.similarity_evaluations > u32::from(self.candidate_count) * MEMORY_TOTAL_SEARCH_CAP as u32,
            err
        );
        for (index, c) in self.candidates.iter().enumerate() {
            bail_if!(
                usize::from(c.candidate_index) != index
                    || c.target_searched > c.target_eligible
                    || c.family_searched > c.family_eligible
                    || usize::from(c.target_matches) > MEMORY_RECALL_TOP_K
                    || usize::from(c.family_matches) > MEMORY_RECALL_TOP_K
                    || u32::from(c.target_matches) > c.target_searched
                    || u32::from(c.family_matches) > c.family_searched,
                err
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreparedMemoryRecall {
    blockage_support: Option<Vec<f32>>,
    executed_actions: Vec<Option<ExecutedActionRecallV1>>,
    context: EpisodicRetrievalContextV1,
    // Keep the exact episodic encoding within this preparation. The optional
    // terrain experiment re-encodes its changed row before sealing any keys.
    // Cognitive context is a separate, replaceable field.
    encoded_context: PerceptionContextBlock,
    candidate_queries: Vec<CandidateMemoryQueryV2>,
    base_frame_digest: PerceptionBaseDigest,
    receipt: MemoryRecallReceipt,
    cognitive_context: Option<CognitiveContextFrame>,
    social_recognition: std::collections::BTreeMap<crate::TrackedObjectId, crate::NeuralEmission>,
}

impl PreparedMemoryRecall {
    // Measured per-channel facts from an explicitly requested cognitive lookup.
    // Ordinary scalar recall returns aligned None entries without factual work.
    slice_getters! { executed_actions: &[Option<ExecutedActionRecallV1>] }
    copy_getters! { base_frame_digest: PerceptionBaseDigest }
    ref_getters! { context: &EpisodicRetrievalContextV1, receipt: &MemoryRecallReceipt }

    /// Derive predecision attention evidence from a draft that already produced
    /// this recall, avoiding duplicate query re-encoding and base-digest hashing.
    pub fn attention_evidence_for_validated_draft(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> ContractResult<Vec<crate::FinalizedMemoryAttentionEvidence>> {
        bail_if!(
            self.base_frame_digest != draft.base_digest()
                || self.candidate_queries.len() != draft.candidates().len()
                || self.context.candidates.len() != draft.candidates().len(),
            InvalidMemoryQuery
        );
        self.candidate_queries
            .iter()
            .zip(&self.context.candidates)
            .map(|(q, c)| crate::memory_query::memory_attention_evidence_for_candidate(q, c))
            .collect()
    }
    pub fn finalize(self, draft: PerceptionFrameDraft) -> ContractResult<(PerceptionFrame, FinalizedMemoryRecall)> {
        self.validate_for_draft(&draft)?;
        self.context.validate_contract()?;
        let context_digest = self.encoded_context.canonical_digest();
        bail_if!(context_digest != self.receipt.context_digest, InvalidMemoryQuery);
        let frame = draft.finalize(self.encoded_context)?;
        let final_frame_digest = frame.frame_digest();
        let candidate_keys = self
            .candidate_queries
            .into_iter()
            .map(|query| EpisodicDecisionKeyV2::try_new(query, context_digest, final_frame_digest))
            .collect::<Result<Vec<_>, _>>()?;
        let finalized = FinalizedMemoryRecall {
            blockage_support: self.blockage_support,
            executed_actions: self.executed_actions,
            context: self.context,
            base_frame_digest: self.base_frame_digest,
            context_digest,
            final_frame_digest,
            candidate_keys,
            receipt: self.receipt,
            cognitive_context: self.cognitive_context,
            cached_cognitive_context_digest: None,
            social_recognition: self.social_recognition,
        };
        #[cfg(debug_assertions)]
        finalized.validate_for_frame(&frame)?;
        Ok((frame, finalized))
    }

    /// Finalizes a recall that was freshly derived from `draft` in the same
    /// preparation pass, preserving bit-exact outputs without re-encoding all
    /// candidate queries or re-hashing the draft base digest.
    pub fn finalize_validated(
        self,
        draft: PerceptionFrameDraft,
    ) -> ContractResult<(PerceptionFrame, FinalizedMemoryRecall)> {
        bail_if!(
            self.base_frame_digest != draft.base_digest()
                || self.candidate_queries.len() != draft.candidates().len()
                || self.context.candidates.len() != draft.candidates().len(),
            InvalidMemoryQuery
        );
        let context_digest = self.receipt.context_digest;
        #[cfg(debug_assertions)]
        bail_if!(self.encoded_context.canonical_digest() != context_digest, InvalidMemoryQuery);
        let cached_cognitive_context_digest =
            self.cognitive_context.as_ref().map(CognitiveContextFrame::canonical_digest_validated).transpose()?;
        let frame = draft.finalize(self.encoded_context)?;
        let final_frame_digest = frame.frame_digest();
        let candidate_keys = self
            .candidate_queries
            .into_iter()
            .map(|query| EpisodicDecisionKeyV2::try_new_validated(query, context_digest, final_frame_digest))
            .collect::<Result<Vec<_>, _>>()?;
        let finalized = FinalizedMemoryRecall {
            blockage_support: self.blockage_support,
            executed_actions: self.executed_actions,
            context: self.context,
            base_frame_digest: self.base_frame_digest,
            context_digest,
            final_frame_digest,
            candidate_keys,
            receipt: self.receipt,
            cognitive_context: self.cognitive_context,
            cached_cognitive_context_digest,
            social_recognition: self.social_recognition,
        };
        #[cfg(debug_assertions)]
        finalized.validate_for_frame(&frame)?;
        Ok((frame, finalized))
    }
    pub fn validate_for_draft(&self, draft: &PerceptionFrameDraft) -> ContractResult<()> {
        let err = InvalidMemoryQuery;
        executed_action::validate_projection(
            &self.executed_actions,
            &self.candidate_queries.iter().collect::<Vec<_>>(),
        )?;
        executed_action::validate_blockage_support(self.blockage_support.as_deref(), self.candidate_queries.len())?;
        if self.receipt.runtime_approximate {
            return self.validate_runtime_binding(draft);
        }
        draft.validate_contract().map_err(|_| err)?;
        self.context.validate_contract()?;
        self.receipt.validate_contract()?;
        if let Some(cognitive_context) = &self.cognitive_context {
            cognitive_context.validate_contract()?;
            bail_if!(
                cognitive_context.organism_id != draft.organism_id() || cognitive_context.world_tick != draft.tick(),
                err
            );
        }
        let profile = draft.profile_provenance().identity();
        bail_if!(
            self.base_frame_digest != draft.base_digest()
                || self.receipt.base_frame_digest != draft.base_digest()
                || self.receipt.organism_id_raw != draft.organism_id().raw()
                || self.context.tick != draft.tick()
                || self.context.profile != profile
                || self.context.candidates.len() != draft.candidates().len()
                || self.candidate_queries.len() != draft.candidates().len()
                || self.receipt.context_digest != self.encoded_context.canonical_digest()
                || self.encoded_context != self.context.to_perception_context_block()?,
            err
        );
        for (index, (query, candidate)) in self.candidate_queries.iter().zip(draft.candidates()).enumerate() {
            let expected = MemoryQueryEncoderV2::encode_validated_candidate(draft, candidate)?;
            let (target_key, family_key) = keys_for_query(query);
            let receipt = &self.receipt.candidates[index];
            for (source, target_channel) in [(receipt.target_reused_from, true), (receipt.family_reused_from, false)] {
                if let Some(source) = source.map(usize::from) {
                    bail_if!(source >= index, err);
                    let original = &self.candidate_queries[source];
                    let (original_target, original_family) = keys_for_query(original);
                    let same = if target_channel {
                        original_target == target_key
                            && target_recall_features(original) == target_recall_features(query)
                    } else {
                        original_family == family_key && original.features() == query.features()
                    };
                    bail_if!(!same, err);
                }
            }
            bail_if!(
                *query != expected
                    || usize::from(query.candidate_index()) != index
                    || receipt.query_digest != query.canonical_digest()
                    || receipt.target_bucket != target_key.receipt()
                    || receipt.family_bucket != family_key.receipt(),
                err
            );
        }
        let similarity_evaluations = self
            .receipt
            .candidates
            .iter()
            .map(|c| {
                c.target_reused_from.map_or(c.target_searched, |_| 0)
                    + c.family_reused_from.map_or(c.family_searched, |_| 0)
            })
            .sum::<u32>();
        crate::reject_if(similarity_evaluations != self.receipt.similarity_evaluations, err)
    }

    /// Bind separately assembled cognitive context before finalizing perception.
    /// Existing episodic lanes and their encoding remain unchanged.
    pub fn with_cognitive_context(mut self, cognitive_context: CognitiveContextFrame) -> ContractResult<Self> {
        cognitive_context.validate_contract()?;
        self.cognitive_context = Some(cognitive_context);
        if !self.receipt.runtime_approximate {
            self.context.validate_contract()?;
            self.receipt.context_digest = self.encoded_context.canonical_digest();
            self.receipt.validate_contract()?;
        }
        Ok(self)
    }

    /// Bind an already-validated `CognitiveContextFrame` in runtime approximate mode
    /// without re-running full projection/candidate validation a second time.
    pub fn with_validated_cognitive_context_runtime(
        mut self,
        cognitive_context: CognitiveContextFrame,
    ) -> ContractResult<Self> {
        if !self.receipt.runtime_approximate {
            return self.with_cognitive_context(cognitive_context);
        }
        self.cognitive_context = Some(cognitive_context);
        Ok(self)
    }
    pub fn candidate_feature_digest(&self, index: usize) -> Option<crate::CandidateFeatureDigest> {
        self.candidate_queries.get(index).map(CandidateMemoryQueryV2::candidate_feature_digest)
    }
}

#[derive(Debug, Clone)]
pub struct FinalizedMemoryRecall {
    blockage_support: Option<Vec<f32>>,
    executed_actions: Vec<Option<ExecutedActionRecallV1>>,
    context: EpisodicRetrievalContextV1,
    base_frame_digest: PerceptionBaseDigest,
    context_digest: PerceptionContextDigest,
    final_frame_digest: PerceptionFrameDigest,
    candidate_keys: Vec<EpisodicDecisionKeyV2>,
    receipt: MemoryRecallReceipt,
    cognitive_context: Option<CognitiveContextFrame>,
    cached_cognitive_context_digest: Option<[u64; 4]>,
    social_recognition: std::collections::BTreeMap<crate::TrackedObjectId, crate::NeuralEmission>,
}

impl PartialEq for FinalizedMemoryRecall {
    fn eq(&self, other: &Self) -> bool {
        self.blockage_support == other.blockage_support
            && self.executed_actions == other.executed_actions
            && self.context == other.context
            && self.base_frame_digest == other.base_frame_digest
            && self.context_digest == other.context_digest
            && self.final_frame_digest == other.final_frame_digest
            && self.candidate_keys == other.candidate_keys
            && self.receipt == other.receipt
            && self.cognitive_context == other.cognitive_context
            && self.social_recognition == other.social_recognition
    }
}

impl FinalizedMemoryRecall {
    copy_getters! {
        base_frame_digest: PerceptionBaseDigest,
        context_digest: PerceptionContextDigest,
        final_frame_digest: PerceptionFrameDigest,
    }
    ref_getters! { context: &EpisodicRetrievalContextV1, receipt: &MemoryRecallReceipt }
    slice_getters! {
        executed_actions: &[Option<ExecutedActionRecallV1>],
        candidate_keys: &[EpisodicDecisionKeyV2],
    }

    /// Transient choice support aligned to this frame's candidate order.
    pub fn blockage_support(&self) -> Option<&[f32]> {
        self.blockage_support.as_deref()
    }

    /// Learned positive social expectancy for a currently observed, attended
    /// individual. Derived from the frozen recall, never from the action winner.
    /// This is transient evidence; only its ordinary chemical consequence persists.
    pub fn recognized_social_emission(&self) -> Option<crate::NeuralEmission> {
        let attention = &self.cognitive_context.as_ref()?.attention;
        attention
            .focal_targets
            .iter()
            .filter_map(|identity| match identity {
                crate::StableFocusIdentity::TrackedObject(id) => self.social_recognition.get(id).copied(),
                _ => None,
            })
            .max_by(|left, right| {
                (left.activity * left.confidence)
                    .total_cmp(&(right.activity * right.confidence))
                    .then_with(|| left.activity.total_cmp(&right.activity))
                    .then_with(|| left.confidence.total_cmp(&right.confidence))
            })
    }
    pub fn validate_for_frame(&self, frame: &PerceptionFrame) -> ContractResult<()> {
        let err = InvalidMemoryQuery;
        executed_action::validate_projection(
            &self.executed_actions,
            &self.candidate_keys.iter().map(|k| k.query()).collect::<Vec<_>>(),
        )?;
        executed_action::validate_blockage_support(self.blockage_support(), self.candidate_keys.len())?;
        if self.receipt.runtime_approximate {
            bail_if!(
                self.receipt.organism_id_raw != frame.organism_id().raw()
                    || self.context.tick != frame.tick()
                    || self.context.profile != frame.profile_provenance().identity()
                    || self.candidate_keys.len() != frame.candidates().len()
                    || self.final_frame_digest != frame.frame_digest()
                    || self.base_frame_digest != frame.base_digest(),
                err
            );
            return Ok(());
        }
        frame.validate_contract().map_err(|_| err)?;
        self.context.validate_contract()?;
        self.receipt.validate_contract()?;
        if let Some(cognitive_context) = &self.cognitive_context {
            cognitive_context.validate_contract()?;
            bail_if!(
                cognitive_context.organism_id != frame.organism_id() || cognitive_context.world_tick != frame.tick(),
                err
            );
        }
        bail_if!(
            self.base_frame_digest != frame.base_digest()
                || self.context_digest != frame.context().canonical_digest()
                || self.final_frame_digest != frame.frame_digest()
                || self.receipt.base_frame_digest != self.base_frame_digest
                || self.receipt.context_digest != self.context_digest
                || self.receipt.organism_id_raw != frame.organism_id().raw()
                || self.context.tick != frame.tick()
                || self.context.profile != frame.profile_provenance().identity()
                || self.context.candidates.len() != frame.candidates().len()
                || self.candidate_keys.len() != frame.candidates().len()
                || frame.context() != &self.context.to_perception_context_block()?,
            err
        );
        for (index, (key, candidate)) in self.candidate_keys.iter().zip(frame.candidates()).enumerate() {
            key.validate_contract()?;
            key.query().validate_against_validated_frame(frame, candidate)?;
            bail_if!(
                usize::from(key.query().candidate_index()) != index
                    || key.retrieval_context_digest() != self.context_digest
                    || key.final_frame_digest() != self.final_frame_digest
                    || self.receipt.candidates[index].query_digest != key.query().canonical_digest(),
                err
            );
        }
        Ok(())
    }
    pub fn cognitive_context_digest(&self) -> ContractResult<[u64; 4]> {
        if let Some(digest) = self.cached_cognitive_context_digest {
            return Ok(digest);
        }
        self.cognitive_context.as_ref().ok_or(ContractError::MissingPhaseData)?.canonical_digest()
    }
    pub const fn cognitive_context(&self) -> Option<&CognitiveContextFrame> {
        self.cognitive_context.as_ref()
    }
    pub fn take_cognitive_context(&mut self) -> Option<CognitiveContextFrame> {
        self.cognitive_context.take()
    }
}

mod sidecar;

pub use sidecar::{
    MemoryCompactionCheckpoint, MemoryCompactionIdentity, MemoryCompactionPhase, MemoryCompactionReceipt,
    MemorySidecarObservationUndo, MemorySidecarState, MemoryUpdateKind, MemoryUpdateReceipt, PortableMemoryBankAssetV2,
    PortableMemoryRecordV2, PreparedMemoryCompaction, PORTABLE_MEMORY_BANK_ASSET_SCHEMA_VERSION,
};

mod candidate_index;
mod candidate_recall;
mod runtime;
pub use runtime::{RuntimeCognitionCheckpoint, RuntimeMemoryRecallCache, RUNTIME_MEMORY_SEARCH_CAP};

use candidate_index::{
    keys_for_query, CandidateMemoryRecordV2, CandidateMemoryStoreV2, MemoryBucketKey, TargetMemoryBucketKey,
};
use candidate_recall::{
    candidate_record_from_patch, compatible_memory_outcomes, corroborated_retrieval, family_similarity,
    meaningful_memory_event, merge_candidate_records, neighbor_family_keys, neighbor_target_keys,
    recall_family_channel, recall_target_channel, retention_priority, target_recall_features,
};

#[derive(Debug)]
enum MemoryBankUndoChange {
    Ignore,
    Merge { memory_id: MemoryId, old: CandidateMemoryRecordV2 },
    Insert { inserted_id: MemoryId },
    EvictAndInsert { removed: CandidateMemoryRecordV2, inserted_id: MemoryId },
}

#[derive(Debug)]
pub(in crate::memory) struct MemoryBankObservationUndo {
    organism_id_raw: u64,
    previous_generation: u64,
    previous_next_memory_id: u64,
    previous_merge_count: u64,
    previous_eviction_count: u64,
    previous_last_sequence: Option<u64>,
    change: MemoryBankUndoChange,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryBankConfig {
    pub capacity: usize,
    pub max_feature_len: usize,
    pub max_match_count: usize,
    pub min_match_score: f32,
    pub empty_confidence: Confidence,
}

impl MemoryBankConfig {
    /// Only used for a new life. Restores retain their populated bank and
    /// recorded capacity even if a newer default changes.
    pub fn for_newborn(brain: &crate::BrainPhenotype) -> ContractResult<Self> {
        Self::new(
            brain.cognitive_architecture().allocation().episodic_capacity as usize,
            64,
            MEMORY_RECALL_TOP_K,
            0.72,
            Confidence::new(0.0)?,
        )
    }

    pub fn new(
        capacity: usize,
        max_feature_len: usize,
        max_match_count: usize,
        min_match_score: f32,
        empty_confidence: Confidence,
    ) -> ContractResult<Self> {
        Self { capacity, max_feature_len, max_match_count, min_match_score, empty_confidence }.validated()
    }
}

impl Validate for MemoryBankConfig {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.capacity == 0
                || self.capacity > MEMORY_BANK_MAX_CAPACITY
                || self.max_match_count == 0
                || self.max_match_count > self.capacity
                || self.max_feature_len == 0
                || self.max_feature_len > MEMORY_FEATURE_VECTOR_MAX_LEN,
            ScalarOutOfRange
        );
        crate::validate_finite(self.min_match_score)?;
        bail_if!(!(0.0..=1.0).contains(&self.min_match_score), ScalarOutOfRange);
        Confidence::new(self.empty_confidence.raw())?;
        Ok(())
    }
}

// New biological experience uses the same inherited consequence components as
// action credit. Old records/patches retain their historical diagnostic values.
fn memory_consequence(outcome: &crate::PostActionOutcome) -> (f32, f32, f32) {
    match outcome.measured_physiology.as_ref() {
        Some(physiology) => {
            let pain = physiology.aversive_value();
            let disappointment =
                (outcome.frustration_delta.raw() * physiology.before.value_profile().disappointment).clamp(0.0, 1.0);
            (outcome.experienced_valence().raw(), pain, disappointment)
        }
        None => (outcome.reward_valence.raw(), outcome.pain_delta.raw(), outcome.frustration_delta.raw()),
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct MemoryBank {
        config: MemoryBankConfig,
        #[serde(default)]
        candidate_store: CandidateMemoryStoreV2,
    } => validate_deserialized
}

impl MemoryBank {
    fn validate_deserialized(&self) -> ContractResult<()> {
        self.config.validate_contract()?;
        self.candidate_store.validate_for_capacity(self.config.capacity)
    }
    pub fn new(config: MemoryBankConfig) -> ContractResult<Self> {
        config.validate_contract()?;
        Ok(Self { config, candidate_store: CandidateMemoryStoreV2::default() })
    }
    pub const fn capacity(&self) -> usize {
        self.config.capacity
    }
    pub fn fast_len(&self) -> usize {
        self.candidate_store.records.len()
    }
    pub const fn lifetime_len(&self) -> usize {
        0
    }
    pub fn len(&self) -> usize {
        self.fast_len()
    }
    pub fn is_empty(&self) -> bool {
        self.candidate_store.records.is_empty()
    }

    /// Familiarity derives from retained episodes, never a parallel interaction
    /// counter. The existing target index bounds work independently of bank
    /// capacity. Eviction/forgetting can make an object novel again.
    pub fn object_familiarity(
        &self,
        organism: OrganismId,
        object: crate::TrackedObjectId,
        profile: crate::SensorProfileIdentity,
    ) -> f32 {
        let key = TargetMemoryBucketKey {
            organism_id_raw: organism.raw(),
            profile_id_raw: profile.profile_id.raw(),
            profile_schema_version: profile.profile_schema_version,
            sensory_abi_version_raw: profile.sensory_abi_version,
            query_version_raw: crate::MemoryQueryVersion::StateActionTargetV2.raw(),
            tracked_object_id_raw: object.raw(),
            target_bins: [0; CANDIDATE_FEATURE_COUNT],
        };
        let observations = self
            .candidate_store
            .target_namespace_ids(&key)
            .take(MEMORY_TARGET_SEARCH_CAP)
            .filter_map(|id| self.candidate_store.records.get(&id.raw()))
            .filter(|r| {
                r.organism_id_raw == organism.raw()
                    && r.tracked_object_id_raw == object.raw()
                    && matches!(
                        ActionKind::try_from_raw(r.action_kind_raw),
                        Ok(ActionKind::Look | ActionKind::Inspect | ActionKind::Interact | ActionKind::Hold)
                    )
            })
            .map(|r| r.observation_count)
            .fold(0_u32, u32::saturating_add);
        1.0 - 1.0 / (1.0 + observations as f32)
    }

    pub fn recall_frame(&self, draft: &PerceptionFrameDraft) -> ContractResult<PreparedMemoryRecall> {
        self.config.validate_contract()?;
        draft.validate_contract().map_err(|_| InvalidMemoryQuery)?;
        let profile = draft.profile_provenance().identity();
        // Cache only within this immutable draft. IDs/digests retain provenance;
        // equality of actual features, not quantized bins, establishes reuse.
        let mut target_counts = [0_u16; crate::MAX_GROUNDED_OBJECT_SLOTS + 1];
        let mut family_counts = [[0_u16; 8]; crate::MAX_GROUNDED_OBJECT_SLOTS + 1];
        let target_slot = |candidate: &crate::ActionCandidate| match candidate.observation {
            crate::CandidateObservationRef::ObjectSlot(slot) => usize::from(slot),
            crate::CandidateObservationRef::None => crate::MAX_GROUNDED_OBJECT_SLOTS,
        };
        for candidate in draft.candidates() {
            let slot = target_slot(candidate);
            target_counts[slot] += 1;
            family_counts[slot][usize::from(candidate.family.raw())] += 1;
        }
        let mut target_cache = std::collections::BTreeMap::<_, (u16, candidate_recall::TargetRecallResult)>::new();
        let mut family_cache = std::collections::BTreeMap::<_, (u16, candidate_recall::FamilyRecallResult)>::new();
        let mut candidate_queries = Vec::with_capacity(draft.candidates().len());
        let mut candidate_contexts = Vec::with_capacity(draft.candidates().len());
        let mut candidate_receipts = Vec::with_capacity(draft.candidates().len());
        let (mut exact_bucket_reads, mut neighbor_bucket_reads, mut similarity_evaluations) = (0_u32, 0_u32, 0_u32);
        let mut degradations = Vec::new();
        let mut social_recognition = std::collections::BTreeMap::new();
        for candidate in draft.candidates() {
            let query = MemoryQueryEncoderV2::encode_validated_candidate(draft, candidate)?;
            let (target_bucket, family_bucket) = keys_for_query(&query);
            let slot = target_slot(candidate);
            let target_cache_key =
                (target_counts[slot] > 1).then(|| (target_bucket.clone(), target_recall_features(&query)));
            let family_cache_key = (family_counts[slot][usize::from(candidate.family.raw())] > 1)
                .then(|| (family_bucket.clone(), query.features().map(f32::to_bits)));
            let (target, target_reused_from) = match target_cache_key.as_ref().and_then(|k| target_cache.get(k)) {
                Some((index, result)) => (result.clone(), Some(*index)),
                None => {
                    let result = recall_target_channel(&self.candidate_store, &query, &target_bucket)?;
                    if query.tracked_object_id().is_some() {
                        exact_bucket_reads = exact_bucket_reads.saturating_add(1);
                        neighbor_bucket_reads = neighbor_bucket_reads.saturating_add(
                            neighbor_target_keys(&target_bucket).len().saturating_sub(1) as u32
                                + u32::from(result.category_read),
                        );
                    }
                    similarity_evaluations = similarity_evaluations.saturating_add(result.searched);
                    if let Some(key) = target_cache_key {
                        target_cache.insert(key, (candidate.candidate_index, result.clone()));
                    }
                    (result, None)
                }
            };
            let (family, family_reused_from) = match family_cache_key.as_ref().and_then(|k| family_cache.get(k)) {
                Some((index, result)) => (result.clone(), Some(*index)),
                None => {
                    let result = recall_family_channel(&self.candidate_store, &query, &family_bucket)?;
                    exact_bucket_reads = exact_bucket_reads.saturating_add(1);
                    neighbor_bucket_reads = neighbor_bucket_reads.saturating_add(
                        neighbor_family_keys(&family_bucket).len().saturating_sub(1) as u32
                            + u32::from(result.category_read),
                    );
                    similarity_evaluations = similarity_evaluations.saturating_add(result.searched);
                    if let Some(key) = family_cache_key {
                        family_cache.insert(key, (candidate.candidate_index, result.clone()));
                    }
                    (result, None)
                }
            };
            for (channel, eligible, searched) in [
                (MemoryRecallChannel::TargetLatent, target.eligible, target.searched),
                (MemoryRecallChannel::FamilyValue, family.eligible, family.searched),
            ] {
                if eligible > searched {
                    degradations.push(MemoryRecallDegradation::SearchShortlisted {
                        candidate_index: candidate.candidate_index,
                        channel,
                        eligible,
                        searched,
                    });
                }
            }
            runtime::retain_observed_social_recognition(
                draft,
                candidate,
                &query,
                target.social_emission,
                &mut social_recognition,
            )?;
            candidate_contexts.push(CandidateMemoryContextV1 {
                candidate_index: candidate.candidate_index,
                target_latent: target.values,
                family_value: family.values,
                target_confidence: target.confidence,
                family_confidence: family.confidence,
                target_source_count: target.source_count,
                family_source_count: family.source_count,
                best_target_source: target.best_source,
                best_family_source: family.best_source,
            });
            candidate_receipts.push(CandidateMemoryRecallReceipt {
                candidate_index: candidate.candidate_index,
                query_digest: query.canonical_digest(),
                target_bucket: target_bucket.receipt(),
                family_bucket: family_bucket.receipt(),
                target_eligible: target.eligible,
                target_searched: target.searched,
                target_matches: target.matches,
                family_eligible: family.eligible,
                family_searched: family.searched,
                family_matches: family.matches,
                target_reused_from,
                family_reused_from,
            });
            candidate_queries.push(query);
        }
        let context = EpisodicRetrievalContextV1::new(draft.tick(), profile, candidate_contexts)?;
        let encoded_context = context.to_perception_context_block()?;
        let context_digest = encoded_context.canonical_digest();
        let receipt = MemoryRecallReceipt {
            runtime_approximate: false,
            schema_version: MEMORY_RECALL_SCHEMA_VERSION,
            organism_id_raw: draft.organism_id().raw(),
            input_generation: self.candidate_store.generation,
            bank_digest: self.candidate_store.digest_cached(self.capacity())?,
            base_frame_digest: draft.base_digest(),
            context_digest,
            candidate_count: u16::try_from(draft.candidates().len()).map_err(|_| InvalidMemoryQuery)?,
            exact_bucket_reads,
            neighbor_bucket_reads,
            similarity_evaluations,
            execution_evidence_work: 0,
            candidates: candidate_receipts,
            degradations,
        };
        receipt.validate_contract()?;
        let prepared = PreparedMemoryRecall {
            blockage_support: None,
            executed_actions: vec![None; candidate_queries.len()],
            context,
            encoded_context,
            candidate_queries,
            base_frame_digest: draft.base_digest(),
            receipt,
            cognitive_context: None,
            social_recognition,
        };
        #[cfg(debug_assertions)]
        prepared.validate_for_draft(draft)?;
        Ok(prepared)
    }

    /// Explicit cognitive consumer request. Unlike ordinary scalar recall, this
    /// bounded factual lookup is charged once in the returned work receipt.
    pub fn recall_frame_with_execution_evidence(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> ContractResult<PreparedMemoryRecall> {
        let mut prepared = self.recall_frame(draft)?;
        self.populate_execution_evidence(&mut prepared)?;
        Ok(prepared)
    }

    /// Append the native game choice readout to an already routed recall.
    pub fn populate_blockage_support(&self, prepared: &mut PreparedMemoryRecall) -> ContractResult<()> {
        bail_if!(prepared.blockage_support.is_some(), InvalidMemoryQuery);
        let (support, work) = executed_action::blockage_support(&self.candidate_store, &prepared.candidate_queries);
        executed_action::validate_blockage_support(Some(&support), prepared.candidate_queries.len())?;
        prepared.blockage_support = Some(support);
        prepared.receipt.execution_evidence_work = prepared.receipt.execution_evidence_work.saturating_add(work);
        Ok(())
    }
    fn populate_execution_evidence(&self, prepared: &mut PreparedMemoryRecall) -> ContractResult<()> {
        let (rows, work) = executed_action::recall(&self.candidate_store, &prepared.candidate_queries)?;
        executed_action::validate_projection(&rows, &prepared.candidate_queries.iter().collect::<Vec<_>>())?;
        prepared.executed_actions = rows;
        prepared.receipt.execution_evidence_work = work;
        Ok(())
    }

    /// Offboard inspection only. Does not change a bank, recall receipt, neural
    /// state or biology. diagnostic_work_units is NOT a cognitive work debit.
    /// Looks up the current bank using the supplied historical query, not the
    /// original decision's bank snapshot. Later admissions may change results.
    pub fn inspect_execution_evidence(
        &self,
        recall: &FinalizedMemoryRecall,
    ) -> ContractResult<ExecutionEvidenceInspectionV1> {
        let err = InvalidMemoryQuery;
        let mut queries = Vec::with_capacity(recall.candidate_keys.len());
        for (index, key) in recall.candidate_keys.iter().enumerate() {
            key.validate_contract()?;
            let query = key.query();
            bail_if!(
                query.organism_id().raw() != recall.receipt.organism_id_raw
                    || query.profile() != recall.context.profile
                    || query.tick() != recall.context.tick
                    || usize::from(query.candidate_index()) != index
                    || key.final_frame_digest() != recall.final_frame_digest
                    || key.retrieval_context_digest() != recall.context_digest
                    || query.base_frame_digest() != recall.base_frame_digest,
                err
            );
            queries.push(query.clone());
        }
        bail_if!(queries.len() != usize::from(recall.receipt.candidate_count) || queries.is_empty(), err);
        let (rows, diagnostic_work_units) = executed_action::recall(&self.candidate_store, &queries)?;
        executed_action::validate_projection(&rows, &queries.iter().collect::<Vec<_>>())?;
        Ok(ExecutionEvidenceInspectionV1 { rows, diagnostic_work_units })
    }

    pub fn observe_sealed_patch(&mut self, patch: &ExperiencePatch) -> ContractResult<MemoryUpdateReceipt> {
        self.observe_sealed_patch_inner(patch, false).map(|(receipt, _)| receipt)
    }
    pub fn observe_sealed_patch_runtime(&mut self, patch: &ExperiencePatch) -> ContractResult<MemoryUpdateReceipt> {
        self.observe_sealed_patch_inner(patch, true).map(|(receipt, _)| receipt)
    }
    pub(in crate::memory) fn observe_sealed_patch_with_undo(
        &mut self,
        patch: &ExperiencePatch,
        runtime: bool,
    ) -> ContractResult<(MemoryUpdateReceipt, MemoryBankObservationUndo)> {
        self.observe_sealed_patch_inner(patch, runtime)
    }
    pub(in crate::memory) fn restore_observation_undo(&mut self, undo: MemoryBankObservationUndo) {
        self.candidate_store.generation = undo.previous_generation;
        self.candidate_store.next_memory_id = undo.previous_next_memory_id;
        self.candidate_store.merge_count = undo.previous_merge_count;
        self.candidate_store.eviction_count = undo.previous_eviction_count;
        match undo.previous_last_sequence {
            Some(sequence) => {
                self.candidate_store.last_sequence_by_organism.insert(undo.organism_id_raw, sequence);
            }
            None => {
                self.candidate_store.last_sequence_by_organism.remove(&undo.organism_id_raw);
            }
        }
        match undo.change {
            MemoryBankUndoChange::Ignore => {}
            MemoryBankUndoChange::Merge { memory_id, old } => {
                self.candidate_store.records.insert(memory_id.raw(), old);
                self.candidate_store.rebuild_indices();
            }
            MemoryBankUndoChange::Insert { inserted_id } => {
                self.candidate_store.records.remove(&inserted_id.raw());
                self.candidate_store.rebuild_indices();
            }
            MemoryBankUndoChange::EvictAndInsert { removed, inserted_id } => {
                self.candidate_store.records.remove(&inserted_id.raw());
                self.candidate_store.records.insert(removed.memory_id.raw(), removed);
                self.candidate_store.rebuild_indices();
            }
        }
        self.candidate_store.invalidate_digest_cache();
    }
    fn observe_sealed_patch_inner(
        &mut self,
        patch: &ExperiencePatch,
        runtime: bool,
    ) -> ContractResult<(MemoryUpdateReceipt, MemoryBankObservationUndo)> {
        if !runtime {
            patch.validate_contract()?;
        }
        let key = patch.decision().episodic_key().ok_or(InvalidMemoryQuery)?;
        if !runtime {
            key.validate_contract()?;
        }
        let query = key.query();
        let organism_id_raw = patch.pre_action().organism_id.raw();
        let sequence_raw = patch.header().sequence_id.raw();
        bail_if!(query.organism_id().raw() != organism_id_raw, InvalidMemoryQuery);
        bail_if!(
            self.candidate_store
                .last_sequence_by_organism
                .get(&organism_id_raw)
                .is_some_and(|last| sequence_raw <= *last),
            ContractError::MemoryReplayRejected
        );
        let before_digest = if runtime {
            self.runtime_generation_binding(OrganismId(organism_id_raw))
        } else {
            self.candidate_store.digest(self.config.capacity)?
        };
        let input_generation = self.candidate_store.generation;
        let output_generation = input_generation.checked_add(1).ok_or(ScalarOutOfRange)?;
        let capacity = u32::try_from(self.config.capacity).map_err(|_| ScalarOutOfRange)?;
        let candidate_memory_id = MemoryId(self.candidate_store.next_memory_id);
        candidate_memory_id.validate()?;
        let candidate_record = if runtime {
            candidate_recall::candidate_record_from_patch_runtime(candidate_memory_id, patch)?
        } else {
            candidate_record_from_patch(candidate_memory_id, patch)?
        };
        let (target_key, family_key) = keys_for_query(query);
        let reversed_block = executed_action::reversed_block(&self.candidate_store, &candidate_record);
        let (mut merge_id, mut contradiction_id): (Option<MemoryId>, Option<MemoryId>) = (None, None);
        for id in self
            .candidate_store
            .family_exact_ids(&family_key, candidate_record.outcome_scope_key())
            .take(MEMORY_FAMILY_SEARCH_CAP)
        {
            let record = &self.candidate_store.records[&id.raw()];
            if record.identity() != candidate_record.identity()
                || !record.same_outcome_scope(&candidate_record)
                || family_similarity(&candidate_record.query_features, &record.query_features) < MEMORY_MERGE_SIMILARITY
            {
                continue;
            }
            let selected = if compatible_memory_outcomes(record, &candidate_record) {
                &mut merge_id
            } else {
                &mut contradiction_id
            };
            if selected.is_none_or(|previous| id.raw() < previous.raw()) {
                *selected = Some(id);
            }
        }
        // Restored legacy records stay Unknown, but a later essentially same-context
        // consumed outcome must still be able to teach at full capacity.
        // Search its own bounded bucket; preparation density cannot hide it.
        if candidate_record.outcome_contact == Some(PhysicalContactKind::Consumed) {
            for id in self.candidate_store.family_exact_ids(&family_key, 0).take(MEMORY_FAMILY_SEARCH_CAP) {
                let record = &self.candidate_store.records[&id.raw()];
                if candidate_record.consumption_supersedes_unknown(record)
                    && contradiction_id.is_none_or(|previous| id.raw() < previous.raw())
                {
                    contradiction_id = Some(id);
                }
            }
        }
        let first_matching_event = if query.tracked_object_id().is_some() {
            !self.candidate_store.has_family_namespace(&family_key.namespace_key())
        } else {
            !self.candidate_store.has_family_exact(&family_key, candidate_record.outcome_scope_key())
        };
        enum MutationPlan {
            Ignore,
            Merge {
                memory_id: MemoryId,
                old: CandidateMemoryRecordV2,
                merged: CandidateMemoryRecordV2,
                merge_count: u64,
            },
            Insert {
                record: CandidateMemoryRecordV2,
                next_memory_id: u64,
            },
            EvictAndInsert {
                removed: CandidateMemoryRecordV2,
                record: CandidateMemoryRecordV2,
                next_memory_id: u64,
                eviction_count: u64,
            },
        }
        let (kind, plan) = if reversed_block.is_none()
            && !meaningful_memory_event(patch, &candidate_record, first_matching_event)
        {
            (MemoryUpdateKind::IgnoredLowInformation, MutationPlan::Ignore)
        } else if let Some(memory_id) = merge_id {
            let old = self.candidate_store.records[&memory_id.raw()].clone();
            let mut merged = merge_candidate_records(&old, &candidate_record)?;
            // Measured agreement with evidence actually present before this
            // decision refreshes retention, never belief confidence/value.
            if corroborated_retrieval(patch, &candidate_record)? {
                merged.salience_q16 = old.salience_q16.max(candidate_record.salience_q16).saturating_add(u16::MAX / 16);
            }
            let merge_count = self.candidate_store.merge_count.checked_add(1).ok_or(ScalarOutOfRange)?;
            (MemoryUpdateKind::Merged { into: memory_id }, MutationPlan::Merge { memory_id, old, merged, merge_count })
        } else {
            let next_memory_id = self.candidate_store.next_memory_id.checked_add(1).ok_or(ScalarOutOfRange)?;
            if self.candidate_store.records.len() == self.config.capacity {
                // A direct reversal at capacity replaces its own earlier
                // conflicting episode; unrelated strong memories keep their
                // protection. Below capacity both exceptions remain stored.
                let contradiction_id = reversed_block.or(contradiction_id);
                let removed = contradiction_id
                    .and_then(|id| self.candidate_store.records.get(&id.raw()))
                    .or_else(|| {
                        self.candidate_store.records.values().min_by_key(|record| {
                            (retention_priority(record, query.tick()), record.last_tick.raw(), record.memory_id.raw())
                        })
                    })
                    .cloned()
                    .ok_or(InvalidMemoryQuery)?;
                let eviction_count = self.candidate_store.eviction_count.checked_add(1).ok_or(ScalarOutOfRange)?;
                if contradiction_id != Some(removed.memory_id)
                    && retention_priority(&candidate_record, query.tick()) < retention_priority(&removed, query.tick())
                {
                    (MemoryUpdateKind::IgnoredLowerRetention, MutationPlan::Ignore)
                } else {
                    (
                        MemoryUpdateKind::Evicted { removed: removed.memory_id, inserted: candidate_memory_id },
                        MutationPlan::EvictAndInsert {
                            removed,
                            record: candidate_record,
                            next_memory_id,
                            eviction_count,
                        },
                    )
                }
            } else {
                (
                    MemoryUpdateKind::Inserted { inserted: candidate_memory_id },
                    MutationPlan::Insert { record: candidate_record, next_memory_id },
                )
            }
        };
        let record_count_after = match &plan {
            MutationPlan::Insert { .. } => self.candidate_store.records.len().checked_add(1).ok_or(ScalarOutOfRange)?,
            _ => self.candidate_store.records.len(),
        };
        let record_count = u32::try_from(record_count_after).map_err(|_| ScalarOutOfRange)?;
        let previous_last_sequence = self.candidate_store.last_sequence_by_organism.get(&organism_id_raw).copied();
        let previous_next_memory_id = self.candidate_store.next_memory_id;
        let previous_merge_count = self.candidate_store.merge_count;
        let previous_eviction_count = self.candidate_store.eviction_count;
        let change = match plan {
            MutationPlan::Ignore => MemoryBankUndoChange::Ignore,
            MutationPlan::Merge { memory_id, old, merged, merge_count } => {
                self.candidate_store.remove_record_from_indices(&old);
                self.candidate_store.records.insert(memory_id.raw(), merged);
                self.candidate_store.insert_record_into_indices(memory_id);
                self.candidate_store.merge_count = merge_count;
                MemoryBankUndoChange::Merge { memory_id, old }
            }
            MutationPlan::Insert { record, next_memory_id } => {
                let inserted_id = record.memory_id;
                self.candidate_store.records.insert(inserted_id.raw(), record);
                self.candidate_store.insert_record_into_indices(inserted_id);
                self.candidate_store.next_memory_id = next_memory_id;
                MemoryBankUndoChange::Insert { inserted_id }
            }
            MutationPlan::EvictAndInsert { removed, record, next_memory_id, eviction_count } => {
                let inserted_id = record.memory_id;
                self.candidate_store.records.remove(&removed.memory_id.raw());
                self.candidate_store.remove_record_from_indices(&removed);
                self.candidate_store.records.insert(inserted_id.raw(), record);
                self.candidate_store.insert_record_into_indices(inserted_id);
                self.candidate_store.next_memory_id = next_memory_id;
                self.candidate_store.eviction_count = eviction_count;
                MemoryBankUndoChange::EvictAndInsert { removed, inserted_id }
            }
        };
        self.candidate_store.generation = output_generation;
        self.candidate_store.last_sequence_by_organism.insert(organism_id_raw, sequence_raw);
        self.candidate_store.invalidate_digest_cache();
        let undo = MemoryBankObservationUndo {
            organism_id_raw,
            previous_generation: input_generation,
            previous_next_memory_id,
            previous_merge_count,
            previous_eviction_count,
            previous_last_sequence,
            change,
        };
        let after_digest = match if runtime {
            Ok(self.runtime_generation_binding(OrganismId(organism_id_raw)))
        } else {
            self.candidate_store.digest(self.config.capacity)
        } {
            Ok(digest) => digest,
            Err(error) => {
                self.restore_observation_undo(undo);
                return Err(error);
            }
        };
        Ok((
            MemoryUpdateReceipt {
                runtime_approximate: runtime,
                sealed_sequence_id: patch.header().sequence_id,
                organism_id_raw,
                bucket: family_key.receipt(),
                target_bucket: target_key.receipt(),
                input_generation,
                output_generation,
                kind,
                record_count,
                capacity,
                merge_count: self.candidate_store.merge_count,
                eviction_count: self.candidate_store.eviction_count,
                before_digest,
                after_digest,
            },
            undo,
        ))
    }
    fn compact_candidate_records(
        &mut self,
        organism_id: OrganismId,
        cycle_id: u64,
        max_records_after: u32,
        policy_version: u16,
    ) -> ContractResult<MemoryCompactionReceipt> {
        organism_id.validate()?;
        bail_if!(
            cycle_id == 0
                || max_records_after == 0
                || usize::try_from(max_records_after).unwrap_or(usize::MAX) > self.config.capacity
                || policy_version == 0
                || self.candidate_store.records.values().any(|record| record.organism_id_raw != organism_id.raw()),
            InvalidMemoryQuery
        );
        let input_generation = self.candidate_store.generation;
        let input_digest = self.candidate_store.digest(self.config.capacity)?;
        let identity = MemoryCompactionIdentity {
            organism_id_raw: organism_id.raw(),
            cycle_id,
            policy_version,
            max_records_after,
            input_generation,
            input_digest,
        };
        let output_generation = input_generation.checked_add(1).ok_or(ScalarOutOfRange)?;
        let mut records = self.candidate_store.records.values().cloned().collect::<Vec<_>>();
        records.sort_by(|l, r| l.identity().cmp(&r.identity()).then_with(|| l.memory_id.raw().cmp(&r.memory_id.raw())));
        let mut folded: Vec<CandidateMemoryRecordV2> = Vec::with_capacity(records.len());
        let mut merged_count = 0_u32;
        for record in records {
            if let Some(previous) = folded.last_mut() {
                if previous.identity() == record.identity()
                    && compatible_memory_outcomes(previous, &record)
                    && family_similarity(&previous.query_features, &record.query_features) >= MEMORY_MERGE_SIMILARITY
                {
                    *previous = merge_candidate_records(previous, &record)?;
                    merged_count = merged_count.saturating_add(1);
                    continue;
                }
            }
            folded.push(record);
        }
        // Compression must not resurrect an obsolete expectation. Compare
        // only a bounded set of newer records in the same exact namespace;
        // distinct contexts and other individuals keep ordinary retention.
        folded.sort_by_key(|record| {
            std::cmp::Reverse((record.last_tick.raw(), record.source_sequence_id.raw(), record.memory_id.raw()))
        });
        let mut newer_by_identity =
            std::collections::BTreeMap::<(candidate_index::MemoryRecordIdentity, u8), Vec<usize>>::new();
        let mut superseded = std::collections::BTreeSet::new();
        for (index, record) in folded.iter().enumerate() {
            let key = (record.identity(), record.outcome_scope_key());
            let same_scope_reversal = newer_by_identity.get(&key).is_some_and(|newer| {
                newer.iter().any(|&newer_index| {
                    let other = &folded[newer_index];
                    !compatible_memory_outcomes(record, other)
                        && family_similarity(&record.query_features, &other.query_features) >= MEMORY_MERGE_SIMILARITY
                })
            });
            let grounded_legacy_reversal = record.outcome_contact.is_none()
                && newer_by_identity.get(&(record.identity(), 5)).is_some_and(|newer| {
                    newer.iter().any(|&newer_index| folded[newer_index].consumption_supersedes_unknown(record))
                });
            if same_scope_reversal || grounded_legacy_reversal {
                superseded.insert(record.memory_id.raw());
            }
            let newer = newer_by_identity.entry(key).or_default();
            if newer.len() < MEMORY_FAMILY_SEARCH_CAP {
                newer.push(index);
            }
        }
        let newest_tick =
            folded.iter().map(|record| record.last_tick).max_by_key(|tick| tick.raw()).unwrap_or(Tick::new(0));
        folded.sort_by(|left, right| {
            superseded
                .contains(&left.memory_id.raw())
                .cmp(&superseded.contains(&right.memory_id.raw()))
                .then_with(|| retention_priority(right, newest_tick).cmp(&retention_priority(left, newest_tick)))
                .then_with(|| right.last_tick.raw().cmp(&left.last_tick.raw()))
                .then_with(|| right.observation_count.cmp(&left.observation_count))
                .then_with(|| left.memory_id.raw().cmp(&right.memory_id.raw()))
        });
        let keep = usize::try_from(max_records_after).map_err(|_| ScalarOutOfRange)?;
        let evicted_count = u32::try_from(folded.len().saturating_sub(keep)).map_err(|_| ScalarOutOfRange)?;
        folded.truncate(keep);
        folded.sort_by_key(|record| (record.last_tick.raw(), record.memory_id.raw()));
        self.candidate_store.records = folded.into_iter().map(|record| (record.memory_id.raw(), record)).collect();
        self.candidate_store.merge_count =
            self.candidate_store.merge_count.checked_add(u64::from(merged_count)).ok_or(ScalarOutOfRange)?;
        self.candidate_store.eviction_count =
            self.candidate_store.eviction_count.checked_add(u64::from(evicted_count)).ok_or(ScalarOutOfRange)?;
        self.candidate_store.generation = output_generation;
        self.candidate_store.rebuild_indices();
        self.candidate_store.invalidate_digest_cache();
        let output_digest = self.candidate_store.digest(self.config.capacity)?;
        Ok(MemoryCompactionReceipt {
            identity,
            output_generation,
            output_digest,
            merged: merged_count,
            evicted: evicted_count,
            record_count: u32::try_from(self.candidate_store.records.len()).map_err(|_| ScalarOutOfRange)?,
            capacity: u32::try_from(self.config.capacity).map_err(|_| ScalarOutOfRange)?,
        })
    }
    pub fn memory_id_for_sleep_sequence(
        &self,
        sequence_id: ExperienceSequenceId,
        organism_id: OrganismId,
        action_id: ActionId,
        family: CandidateActionFamily,
        originating_tick: Tick,
    ) -> ContractResult<Option<MemoryId>> {
        let exact_sequence = self
            .candidate_store
            .records
            .values()
            .find(|record| record.source_sequence_id == sequence_id && record.organism_id_raw == organism_id.raw());
        if let Some(record) = exact_sequence {
            bail_if!(
                record.family_raw != u16::from(family.raw())
                    || (record.observation_count == 1 && record.action_id_raw != action_id.raw()),
                ContractError::InvalidDecisionEvidence
            );
            return Ok(Some(record.memory_id));
        }
        // Candidate-memory merging preserves the retained observation's
        // first tick/action but advances source_sequence_id to the newest
        // observation. That makes the retained first observation the only
        // older member whose exact identity remains provable after merging.
        let mut retained_first = self.candidate_store.records.values().filter(|record| {
            record.organism_id_raw == organism_id.raw()
                && record.family_raw == u16::from(family.raw())
                && record.action_id_raw == action_id.raw()
                && record.first_tick == originating_tick
                && record.source_sequence_id.raw() > sequence_id.raw()
        });
        let Some(record) = retained_first.next() else {
            return Ok(None);
        };
        bail_if!(retained_first.next().is_some(), ContractError::InvalidDecisionEvidence);
        Ok(Some(record.memory_id))
    }
    pub fn memory_ids_for_sleep(
        &mut self,
        source_sequences: &[ExperienceSequenceId],
        resolved_memory_ids: &[MemoryId],
        max_records_after: usize,
    ) -> ContractResult<Vec<MemoryId>> {
        bail_if!(
            source_sequences.is_empty()
                || source_sequences.len() != resolved_memory_ids.len()
                || max_records_after == 0
                || max_records_after > self.config.capacity,
            ContractError::MemoryModeConflict
        );
        // Candidate memory bounded its retained records during observation;
        // this path only resolves their identities.
        let mut seen_sequences = std::collections::BTreeSet::new();
        let mut seen_memory_ids = std::collections::BTreeSet::new();
        let mut joined = Vec::new();
        for (sequence_id, memory_id) in source_sequences.iter().zip(resolved_memory_ids) {
            sequence_id.validate()?;
            memory_id.validate()?;
            bail_if!(!seen_sequences.insert(sequence_id.raw()), ContractError::MemoryReplayRejected);
            bail_if!(!self.candidate_store.records.contains_key(&memory_id.raw()), ContractError::MissingPhaseData);
            if seen_memory_ids.insert(memory_id.raw()) {
                joined.push(*memory_id);
            }
        }
        Ok(joined)
    }
}
