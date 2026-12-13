//! Candidate-conditioned bounded episodic memory and legacy diagnostic records.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    validate_finite_slice, ActionId, ActionKind, CandidateActionFamily, CandidateMemoryContextV1,
    CandidateMemoryQueryV2, CanonicalDigestBuilder, CognitiveContextFrame, Confidence, DriveDelta,
    EpisodicDecisionKeyV2, EpisodicRetrievalContextV1, ExperiencePatch, ExperienceSequenceId,
    MemoryId, MemoryQueryEncoderV2, NormalizedScalar, OrganismId, PerceptionBaseDigest,
    PerceptionContextBlock, PerceptionContextDigest, PerceptionFrame, PerceptionFrameDigest,
    PerceptionFrameDraft, PhysicalContactKind, PreActionSnapshot, ScaffoldContractError,
    SignedValence, Tick, Validate, CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES,
    MEMORY_LATENT_V1_COUNT, MEMORY_TARGET_RANGE, MEMORY_VALUE_V1_COUNT,
};

pub const MEMORY_FEATURE_VECTOR_MAX_LEN: usize = 64;
pub const MEMORY_BANK_MAX_CAPACITY: usize = 1_000_000;
pub const MEMORY_RECALL_SCHEMA_VERSION: u16 = 2;
pub const MEMORY_FAMILY_SEARCH_CAP: usize = 64;
pub const MEMORY_TARGET_SEARCH_CAP: usize = 64;
pub const MEMORY_TOTAL_SEARCH_CAP: usize = MEMORY_FAMILY_SEARCH_CAP + MEMORY_TARGET_SEARCH_CAP;
pub const MEMORY_RECALL_TOP_K: usize = 4;
pub const MEMORY_MIN_SIMILARITY: f32 = 0.72;
pub const MEMORY_MERGE_SIMILARITY: f32 = 0.98;

const CANDIDATE_MEMORY_BANK_DOMAIN: &[u8] = b"ALIFE-CANDIDATE-MEMORY-BANK-V2";

mod joint_membership;
pub use joint_membership::JointMembershipSourceV1;
mod executed_action;
pub use executed_action::{
    ExecutedActionMemoryV1, ExecutedActionRecallV1, ExecutionEvidenceInspectionV1,
};

mod ingest_outcome_basis2286;
pub use ingest_outcome_basis2286::{
    IngestOutcomeWork2286, OrdinaryIngestOutcomeBasis2286, OrdinaryIngestOutcomeEvidence2286,
    OrdinaryIngestOutcomeRow2286,
};
mod family_provenance;
pub use family_provenance::{MemoryFamilySourceV1, MemoryFamilySourcesV1};

mod channel_terminal;
pub use channel_terminal::ChannelTerminalObservationV1;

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
    SearchShortlisted {
        candidate_index: u16,
        channel: MemoryRecallChannel,
        eligible: u32,
        searched: u32,
    },
    EmptyAfterCapacityPressure {
        candidate_index: u16,
        channel: MemoryRecallChannel,
    },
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
    /// Explicit V3 alternative joint-observed family sources; scalar counters describe baseline retrieval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joint_membership_sources: Vec<JointMembershipSourceV1>,
    pub candidates: Vec<CandidateMemoryRecallReceipt>,
    pub degradations: Vec<MemoryRecallDegradation>,
}

fn execution_work_is_zero(work: &u64) -> bool {
    *work == 0
}

impl MemoryRecallReceipt {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if !matches!(
            self.schema_version,
            MEMORY_RECALL_SCHEMA_VERSION | joint_membership::RECORD_SCHEMA
        ) || (self.schema_version == MEMORY_RECALL_SCHEMA_VERSION
            && !self.joint_membership_sources.is_empty())
            || (self.schema_version == joint_membership::RECORD_SCHEMA && self.runtime_approximate)
            || self.joint_membership_sources.len()
                > usize::from(self.candidate_count) * MEMORY_RECALL_TOP_K
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let mut seen = std::collections::BTreeSet::new();
        for source in &self.joint_membership_sources {
            source.memory_id.validate()?;
            source.source_sequence_id.validate()?;
            if source.candidate_index >= self.candidate_count
                || source.bundle_digest == [0; 4]
                || !seen.insert((source.candidate_index, source.source_sequence_id.raw()))
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        if self.runtime_approximate {
            return if self.organism_id_raw != 0
                && usize::from(self.candidate_count) <= MAX_ACTION_CANDIDATES
                && self.candidate_count != 0
            {
                Ok(())
            } else {
                Err(ScaffoldContractError::InvalidMemoryQuery)
            };
        }
        if !matches!(
            self.schema_version,
            MEMORY_RECALL_SCHEMA_VERSION | joint_membership::RECORD_SCHEMA
        ) || (self.schema_version == MEMORY_RECALL_SCHEMA_VERSION
            && !self.joint_membership_sources.is_empty())
            || self.organism_id_raw == 0
            || usize::from(self.candidate_count) != self.candidates.len()
            || self.candidates.is_empty()
            || self.candidates.len() > MAX_ACTION_CANDIDATES
            || self.similarity_evaluations
                > u32::from(self.candidate_count) * MEMORY_TOTAL_SEARCH_CAP as u32
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        for (index, candidate) in self.candidates.iter().enumerate() {
            if usize::from(candidate.candidate_index) != index
                || candidate.target_searched > candidate.target_eligible
                || candidate.family_searched > candidate.family_eligible
                || usize::from(candidate.target_matches) > MEMORY_RECALL_TOP_K
                || usize::from(candidate.family_matches) > MEMORY_RECALL_TOP_K
                || u32::from(candidate.target_matches) > candidate.target_searched
                || u32::from(candidate.family_matches) > candidate.family_searched
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreparedMemoryRecall {
    blockage_support: Option<Vec<f32>>,
    executed_actions: Vec<Option<ExecutedActionRecallV1>>,
    family_sources: Option<Vec<MemoryFamilySourcesV1>>,
    context: EpisodicRetrievalContextV1,
    // The episodic rows are private and immutable after either constructor.
    // Keep their exact encoding within this one preparation, then move it into
    // the finalized frame. Cognitive context is a separate, replaceable field.
    encoded_context: PerceptionContextBlock,
    candidate_queries: Vec<CandidateMemoryQueryV2>,
    base_frame_digest: PerceptionBaseDigest,
    receipt: MemoryRecallReceipt,
    cognitive_context: Option<CognitiveContextFrame>,
    social_recognition: std::collections::BTreeMap<crate::TrackedObjectId, crate::NeuralEmission>,
}

impl PreparedMemoryRecall {
    /// Measured per-channel facts from an explicitly requested cognitive lookup.
    /// Ordinary scalar recall returns aligned None entries without factual work.
    pub fn executed_actions(&self) -> &[Option<ExecutedActionRecallV1>] {
        &self.executed_actions
    }
    /// Derive predecision attention evidence from this exact validated draft.
    /// The routed neural frame must still be finalized before GPU dispatch.
    pub fn attention_evidence_for_draft(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> Result<Vec<crate::FinalizedMemoryAttentionEvidence>, ScaffoldContractError> {
        self.validate_for_draft(draft)?;
        let mut evidence = Vec::with_capacity(self.candidate_queries.len());
        for (query, candidate) in self.candidate_queries.iter().zip(&self.context.candidates) {
            evidence.push(
                crate::memory_query::memory_attention_evidence_for_candidate(query, candidate)?,
            );
        }
        Ok(evidence)
    }

    /// Derive predecision attention evidence from a draft that already produced
    /// this recall, avoiding duplicate query re-encoding and base-digest hashing.
    pub fn attention_evidence_for_validated_draft(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> Result<Vec<crate::FinalizedMemoryAttentionEvidence>, ScaffoldContractError> {
        if self.base_frame_digest != draft.base_digest()
            || self.candidate_queries.len() != draft.candidates().len()
            || self.context.candidates.len() != draft.candidates().len()
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let mut evidence = Vec::with_capacity(self.candidate_queries.len());
        for (query, candidate) in self.candidate_queries.iter().zip(&self.context.candidates) {
            evidence.push(
                crate::memory_query::memory_attention_evidence_for_candidate(query, candidate)?,
            );
        }
        Ok(evidence)
    }

    pub fn finalize(
        self,
        draft: PerceptionFrameDraft,
    ) -> Result<(PerceptionFrame, FinalizedMemoryRecall), ScaffoldContractError> {
        self.validate_for_draft(&draft)?;
        self.context.validate_contract()?;
        let context_block = self.encoded_context;
        let context_digest = context_block.canonical_digest();
        if context_digest != self.receipt.context_digest {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let frame = draft.finalize(context_block)?;
        let final_frame_digest = frame.frame_digest();
        let candidate_keys = self
            .candidate_queries
            .into_iter()
            .map(|query| EpisodicDecisionKeyV2::try_new(query, context_digest, final_frame_digest))
            .collect::<Result<Vec<_>, _>>()?;
        let finalized = FinalizedMemoryRecall {
            blockage_support: self.blockage_support,
            executed_actions: self.executed_actions,
            family_sources: self.family_sources,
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
        // Draft, context, receipt and every key are checked above. Revalidating
        // this freshly constructed private result is a debug diagnostic.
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
    ) -> Result<(PerceptionFrame, FinalizedMemoryRecall), ScaffoldContractError> {
        if self.base_frame_digest != draft.base_digest()
            || self.candidate_queries.len() != draft.candidates().len()
            || self.context.candidates.len() != draft.candidates().len()
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let context_block = self.encoded_context;
        let context_digest = self.receipt.context_digest;
        #[cfg(debug_assertions)]
        if context_block.canonical_digest() != context_digest {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let cached_cognitive_context_digest = match &self.cognitive_context {
            Some(context) => Some(context.canonical_digest_validated()?),
            None => None,
        };
        let frame = draft.finalize(context_block)?;
        let final_frame_digest = frame.frame_digest();
        let candidate_keys = self
            .candidate_queries
            .into_iter()
            .map(|query| {
                EpisodicDecisionKeyV2::try_new_validated(query, context_digest, final_frame_digest)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let finalized = FinalizedMemoryRecall {
            blockage_support: self.blockage_support,
            executed_actions: self.executed_actions,
            family_sources: self.family_sources,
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

    pub fn validate_for_draft(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> Result<(), ScaffoldContractError> {
        executed_action::validate_projection(
            &self.executed_actions,
            &self.candidate_queries.iter().collect::<Vec<_>>(),
        )?;
        executed_action::validate_blockage_support(
            self.blockage_support.as_deref(),
            self.candidate_queries.len(),
        )?;
        if self.receipt.runtime_approximate {
            return self.validate_runtime_binding(draft);
        }
        draft
            .validate_contract()
            .map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
        self.context.validate_contract()?;
        self.receipt.validate_contract()?;
        if let Some(cognitive_context) = &self.cognitive_context {
            cognitive_context.validate_contract()?;
            if cognitive_context.organism_id != draft.organism_id()
                || cognitive_context.world_tick != draft.tick()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        let profile = draft.profile_provenance().identity();
        if self.base_frame_digest != draft.base_digest()
            || self.receipt.base_frame_digest != draft.base_digest()
            || self.receipt.organism_id_raw != draft.organism_id().raw()
            || self.context.tick != draft.tick()
            || self.context.profile != profile
            || self.context.candidates.len() != draft.candidates().len()
            || self.candidate_queries.len() != draft.candidates().len()
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let expected_context_digest = self
            .context
            .to_perception_context_block()?
            .canonical_digest();
        if self.receipt.context_digest != expected_context_digest {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        for (index, (query, candidate)) in self
            .candidate_queries
            .iter()
            .zip(draft.candidates())
            .enumerate()
        {
            let expected = MemoryQueryEncoderV2::encode_validated_candidate(draft, candidate)?;
            let (target_key, family_key) = keys_for_query(query);
            let receipt = &self.receipt.candidates[index];
            for (source, target_channel) in [
                (receipt.target_reused_from, true),
                (receipt.family_reused_from, false),
            ] {
                if let Some(source) = source {
                    let source = usize::from(source);
                    if source >= index {
                        return Err(ScaffoldContractError::InvalidMemoryQuery);
                    }
                    let original = &self.candidate_queries[source];
                    let (original_target, original_family) = keys_for_query(original);
                    let same = if target_channel {
                        original_target == target_key
                            && target_recall_features(original) == target_recall_features(query)
                    } else {
                        original_family == family_key && original.features() == query.features()
                    };
                    if !same {
                        return Err(ScaffoldContractError::InvalidMemoryQuery);
                    }
                }
            }
            if *query != expected
                || usize::from(query.candidate_index()) != index
                || receipt.query_digest != query.canonical_digest()
                || receipt.target_bucket != target_key.receipt()
                || receipt.family_bucket != family_key.receipt()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        let similarity_evaluations = self
            .receipt
            .candidates
            .iter()
            .map(|candidate| {
                candidate
                    .target_reused_from
                    .map_or(candidate.target_searched, |_| 0)
                    + candidate
                        .family_reused_from
                        .map_or(candidate.family_searched, |_| 0)
            })
            .sum::<u32>();
        if similarity_evaluations != self.receipt.similarity_evaluations {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        Ok(())
    }

    /// Bind separately assembled cognitive context before finalizing perception.
    /// Existing episodic lanes and their encoding remain unchanged.
    pub fn with_cognitive_context(
        mut self,
        cognitive_context: CognitiveContextFrame,
    ) -> Result<Self, ScaffoldContractError> {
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
    ) -> Result<Self, ScaffoldContractError> {
        if !self.receipt.runtime_approximate {
            return self.with_cognitive_context(cognitive_context);
        }
        self.cognitive_context = Some(cognitive_context);
        Ok(self)
    }

    pub const fn base_frame_digest(&self) -> PerceptionBaseDigest {
        self.base_frame_digest
    }

    pub const fn context(&self) -> &EpisodicRetrievalContextV1 {
        &self.context
    }

    pub const fn receipt(&self) -> &MemoryRecallReceipt {
        &self.receipt
    }

    pub fn candidate_feature_digest(&self, index: usize) -> Option<crate::CandidateFeatureDigest> {
        self.candidate_queries
            .get(index)
            .map(CandidateMemoryQueryV2::candidate_feature_digest)
    }
}

#[derive(Debug, Clone)]
pub struct FinalizedMemoryRecall {
    blockage_support: Option<Vec<f32>>,
    executed_actions: Vec<Option<ExecutedActionRecallV1>>,
    family_sources: Option<Vec<MemoryFamilySourcesV1>>,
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
            && self.family_sources == other.family_sources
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
    /// Transient choice support aligned to this frame's candidate order.
    pub fn blockage_support(&self) -> Option<&[f32]> {
        self.blockage_support.as_deref()
    }

    /// Measured per-channel facts from an explicitly requested cognitive lookup.
    /// Ordinary scalar recall returns aligned None entries without factual work.
    pub fn executed_actions(&self) -> &[Option<ExecutedActionRecallV1>] {
        &self.executed_actions
    }
    /// Present only when explicitly requested during existing audited recall.
    /// Age is already reflected by native retention in family_confidence.
    pub fn family_sources(&self) -> Option<&[MemoryFamilySourcesV1]> {
        self.family_sources.as_deref()
    }
    /// Learned positive social expectancy for a currently observed, attended
    /// individual. Derived from the frozen recall, never from the action winner.
    /// This is transient evidence; only its ordinary chemical consequence persists.
    pub fn recognized_social_emission(&self) -> Option<crate::NeuralEmission> {
        let attention = &self.cognitive_context.as_ref()?.attention;
        attention
            .focal_targets
            .iter()
            .filter_map(|identity| {
                let crate::StableFocusIdentity::TrackedObject(id) = identity else {
                    return None;
                };
                self.social_recognition.get(id).copied()
            })
            .max_by(|left, right| {
                (left.activity * left.confidence)
                    .total_cmp(&(right.activity * right.confidence))
                    .then_with(|| left.activity.total_cmp(&right.activity))
                    .then_with(|| left.confidence.total_cmp(&right.confidence))
            })
    }

    pub fn validate_for_frame(&self, frame: &PerceptionFrame) -> Result<(), ScaffoldContractError> {
        executed_action::validate_projection(
            &self.executed_actions,
            &self
                .candidate_keys
                .iter()
                .map(|k| k.query())
                .collect::<Vec<_>>(),
        )?;
        executed_action::validate_blockage_support(
            self.blockage_support(),
            self.candidate_keys.len(),
        )?;
        if self.receipt.runtime_approximate {
            if self.receipt.organism_id_raw != frame.organism_id().raw()
                || self.context.tick != frame.tick()
                || self.context.profile != frame.profile_provenance().identity()
                || self.candidate_keys.len() != frame.candidates().len()
                || self.final_frame_digest != frame.frame_digest()
                || self.base_frame_digest != frame.base_digest()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
            return Ok(());
        }
        frame
            .validate_contract()
            .map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
        self.context.validate_contract()?;
        self.receipt.validate_contract()?;
        if let Some(cognitive_context) = &self.cognitive_context {
            cognitive_context.validate_contract()?;
            if cognitive_context.organism_id != frame.organism_id()
                || cognitive_context.world_tick != frame.tick()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        if self.base_frame_digest != frame.base_digest()
            || self.context_digest != frame.context().canonical_digest()
            || self.final_frame_digest != frame.frame_digest()
            || self.receipt.base_frame_digest != self.base_frame_digest
            || self.receipt.context_digest != self.context_digest
            || self.receipt.organism_id_raw != frame.organism_id().raw()
            || self.context.tick != frame.tick()
            || self.context.profile != frame.profile_provenance().identity()
            || self.context.candidates.len() != frame.candidates().len()
            || self.candidate_keys.len() != frame.candidates().len()
            || self
                .context
                .to_perception_context_block()?
                .canonical_digest()
                != self.context_digest
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        for (index, (key, candidate)) in self
            .candidate_keys
            .iter()
            .zip(frame.candidates())
            .enumerate()
        {
            key.validate_contract()?;
            key.query()
                .validate_against_validated_frame(frame, candidate)?;
            if usize::from(key.query().candidate_index()) != index
                || key.retrieval_context_digest() != self.context_digest
                || key.final_frame_digest() != self.final_frame_digest
                || self.receipt.candidates[index].query_digest != key.query().canonical_digest()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        Ok(())
    }

    pub const fn base_frame_digest(&self) -> PerceptionBaseDigest {
        self.base_frame_digest
    }

    pub const fn context_digest(&self) -> PerceptionContextDigest {
        self.context_digest
    }

    pub const fn final_frame_digest(&self) -> PerceptionFrameDigest {
        self.final_frame_digest
    }

    pub const fn context(&self) -> &EpisodicRetrievalContextV1 {
        &self.context
    }

    pub fn cognitive_context_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        if let Some(digest) = self.cached_cognitive_context_digest {
            return Ok(digest);
        }
        self.cognitive_context
            .as_ref()
            .ok_or(ScaffoldContractError::MissingPhaseData)?
            .canonical_digest()
    }

    pub const fn cognitive_context(&self) -> Option<&CognitiveContextFrame> {
        self.cognitive_context.as_ref()
    }

    pub fn take_cognitive_context(&mut self) -> Option<CognitiveContextFrame> {
        self.cognitive_context.take()
    }

    pub fn candidate_keys(&self) -> &[EpisodicDecisionKeyV2] {
        &self.candidate_keys
    }

    pub const fn receipt(&self) -> &MemoryRecallReceipt {
        &self.receipt
    }
}

mod sidecar;

pub use sidecar::{
    MemoryCompactionCheckpoint, MemoryCompactionIdentity, MemoryCompactionPhase,
    MemoryCompactionReceipt, MemorySidecarObservationUndo, MemorySidecarState, MemoryUpdateKind,
    MemoryUpdateReceipt, PortableMemoryBankAssetV2, PortableMemoryRecordV2,
    PreparedMemoryCompaction, PORTABLE_MEMORY_BANK_ASSET_SCHEMA_VERSION,
};

mod candidate_index;

mod runtime;
pub use runtime::{RuntimeMemoryRecallCache, RUNTIME_MEMORY_SEARCH_CAP};

use candidate_index::{
    keys_for_query, CandidateMemoryRecordV2, CandidateMemoryStoreV2, MemoryBucketKey,
    TargetMemoryBucketKey,
};

#[derive(Debug)]
enum MemoryBankUndoChange {
    Ignore,
    Merge {
        memory_id: MemoryId,
        old: CandidateMemoryRecordV2,
    },
    Insert {
        inserted_id: MemoryId,
    },
    EvictAndInsert {
        removed: CandidateMemoryRecordV2,
        inserted_id: MemoryId,
    },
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
pub struct MemoryOutcomeSummary {
    pub success_likelihood: NormalizedScalar,
    pub contact_likelihood: NormalizedScalar,
    pub prediction_error: NormalizedScalar,
    pub pain_delta: NormalizedScalar,
    pub energy_delta: SignedValence,
}

impl MemoryOutcomeSummary {
    pub const fn neutral() -> Self {
        Self {
            success_likelihood: NormalizedScalar(0.0),
            contact_likelihood: NormalizedScalar(0.0),
            prediction_error: NormalizedScalar(0.0),
            pain_delta: NormalizedScalar(0.0),
            energy_delta: SignedValence(0.0),
        }
    }
}

impl Validate for MemoryOutcomeSummary {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        NormalizedScalar::new(self.success_likelihood.raw())?;
        NormalizedScalar::new(self.contact_likelihood.raw())?;
        NormalizedScalar::new(self.prediction_error.raw())?;
        NormalizedScalar::new(self.pain_delta.raw())?;
        SignedValence::new(self.energy_delta.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryExpectancy {
    pub expected_valence: SignedValence,
    pub predicted_drive_delta: DriveDelta,
    pub predicted_sensory_outcome: MemoryOutcomeSummary,
    pub affordance_bias: NormalizedScalar,
    pub danger_bias: NormalizedScalar,
    pub safety_bias: NormalizedScalar,
    pub social_trust_bias: NormalizedScalar,
    pub social_fear_bias: NormalizedScalar,
    pub novelty_bias: NormalizedScalar,
    pub curiosity_bias: NormalizedScalar,
    pub confidence: Confidence,
    pub source_memory_ids: Vec<MemoryId>,
}

impl MemoryExpectancy {
    pub fn neutral(confidence: Confidence) -> Result<Self, ScaffoldContractError> {
        Confidence::new(confidence.raw())?;
        Ok(Self {
            expected_valence: SignedValence(0.0),
            predicted_drive_delta: DriveDelta::zero(),
            predicted_sensory_outcome: MemoryOutcomeSummary::neutral(),
            affordance_bias: NormalizedScalar(0.0),
            danger_bias: NormalizedScalar(0.0),
            safety_bias: NormalizedScalar(0.0),
            social_trust_bias: NormalizedScalar(0.0),
            social_fear_bias: NormalizedScalar(0.0),
            novelty_bias: NormalizedScalar(0.0),
            curiosity_bias: NormalizedScalar(0.0),
            confidence,
            source_memory_ids: Vec::new(),
        })
    }
}

impl Validate for MemoryExpectancy {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        SignedValence::new(self.expected_valence.raw())?;
        self.predicted_drive_delta.validate_contract()?;
        self.predicted_sensory_outcome.validate_contract()?;
        NormalizedScalar::new(self.affordance_bias.raw())?;
        NormalizedScalar::new(self.danger_bias.raw())?;
        NormalizedScalar::new(self.safety_bias.raw())?;
        NormalizedScalar::new(self.social_trust_bias.raw())?;
        NormalizedScalar::new(self.social_fear_bias.raw())?;
        NormalizedScalar::new(self.novelty_bias.raw())?;
        NormalizedScalar::new(self.curiosity_bias.raw())?;
        Confidence::new(self.confidence.raw())?;
        for memory_id in &self.source_memory_ids {
            memory_id.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryQuery {
    pub organism_id: OrganismId,
    pub tick: Tick,
    pub features: Vec<f32>,
}

impl MemoryQuery {
    pub fn new(
        organism_id: OrganismId,
        tick: Tick,
        features: Vec<f32>,
    ) -> Result<Self, ScaffoldContractError> {
        let query = Self {
            organism_id,
            tick,
            features,
        };
        query.validate_contract()?;
        Ok(query)
    }
}

impl Validate for MemoryQuery {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.organism_id.validate()?;
        validate_feature_vector(&self.features)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryMatch {
    pub memory_id: MemoryId,
    pub score: f32,
    pub source_tick: Tick,
}

impl Validate for MemoryMatch {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.memory_id.validate()?;
        crate::validate_finite(self.score)?;
        if (0.0..=1.0).contains(&self.score) {
            Ok(())
        } else {
            Err(ScaffoldContractError::ScalarOutOfRange)
        }
    }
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
    pub fn new(
        capacity: usize,
        max_feature_len: usize,
        max_match_count: usize,
        min_match_score: f32,
        empty_confidence: Confidence,
    ) -> Result<Self, ScaffoldContractError> {
        let config = Self {
            capacity,
            max_feature_len,
            max_match_count,
            min_match_score,
            empty_confidence,
        };
        config.validate_contract()?;
        Ok(config)
    }
}

impl Validate for MemoryBankConfig {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.capacity == 0
            || self.capacity > MEMORY_BANK_MAX_CAPACITY
            || self.max_match_count == 0
            || self.max_match_count > self.capacity
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        validate_feature_cap(self.max_feature_len)?;
        crate::validate_finite(self.min_match_score)?;
        if !(0.0..=1.0).contains(&self.min_match_score) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Confidence::new(self.empty_confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub memory_id: MemoryId,
    pub organism_id: OrganismId,
    pub source_sequence_id: ExperienceSequenceId,
    pub source_tick: Tick,
    pub features: Vec<f32>,
    pub expected_valence: SignedValence,
    pub predicted_drive_delta: DriveDelta,
    pub outcome_summary: MemoryOutcomeSummary,
    pub affordance_bias: NormalizedScalar,
    pub danger_bias: NormalizedScalar,
    pub safety_bias: NormalizedScalar,
    pub social_trust_bias: NormalizedScalar,
    pub social_fear_bias: NormalizedScalar,
    pub novelty_bias: NormalizedScalar,
    pub curiosity_bias: NormalizedScalar,
    pub selected_action_id: Option<ActionId>,
    pub selected_action_kind: Option<ActionKind>,
}

impl MemoryRecord {
    pub fn from_sealed_patch(
        memory_id: MemoryId,
        patch: &ExperiencePatch,
        max_feature_len: usize,
    ) -> Result<Self, ScaffoldContractError> {
        memory_id.validate()?;
        patch.validate_contract()?;
        validate_feature_cap(max_feature_len)?;

        let pre_action = patch.pre_action();
        let decision = patch.decision();
        let outcome = patch.outcome();
        let contact_likelihood = match outcome.physical.contact {
            PhysicalContactKind::None => 0.0,
            _ => 1.0,
        };
        let (valence, pain, disappointment) = memory_consequence(outcome);
        let positive_reward = valence.max(0.0);
        let negative_reward = (-valence).max(0.0);
        let social_bias = social_biases(pre_action);
        let record = Self {
            memory_id,
            organism_id: pre_action.organism_id,
            source_sequence_id: pre_action.sequence_id,
            source_tick: pre_action.tick,
            features: legacy_diagnostic_features(patch, max_feature_len)?,
            expected_valence: SignedValence::new(valence)?,
            predicted_drive_delta: outcome.homeostatic_delta.drives,
            outcome_summary: MemoryOutcomeSummary {
                success_likelihood: NormalizedScalar(if outcome.success { 1.0 } else { 0.0 }),
                contact_likelihood: NormalizedScalar(contact_likelihood),
                prediction_error: outcome.prediction_error,
                pain_delta: outcome.pain_delta,
                energy_delta: SignedValence::new(outcome.homeostatic_delta.drives.brain_atp)?,
            },
            affordance_bias: NormalizedScalar::new(max_affordance(pre_action))?,
            danger_bias: NormalizedScalar::new(negative_reward.max(pain).max(disappointment))?,
            safety_bias: NormalizedScalar::new(if outcome.success {
                positive_reward.max(0.25)
            } else {
                0.0
            })?,
            social_trust_bias: NormalizedScalar::new(social_bias.0)?,
            social_fear_bias: NormalizedScalar::new(social_bias.1)?,
            novelty_bias: pre_action.sensory().channels.novelty_signal,
            curiosity_bias: NormalizedScalar::new(pre_action.homeostasis().drives.curiosity)?,
            selected_action_id: Some(decision.selected_action.action_id),
            selected_action_kind: Some(decision.selected_action.kind),
        };
        record.validate_contract()?;
        Ok(record)
    }
}

// New biological experience uses the same inherited consequence components as
// action credit. Old records/patches retain their historical diagnostic values.
fn memory_consequence(outcome: &crate::PostActionOutcome) -> (f32, f32, f32) {
    match outcome.measured_physiology.as_ref() {
        Some(physiology) => {
            let pain = physiology.aversive_value();
            let disappointment = (outcome.frustration_delta.raw()
                * physiology.before.value_profile().disappointment)
                .clamp(0.0, 1.0);
            (outcome.experienced_valence().raw(), pain, disappointment)
        }
        None => (
            outcome.reward_valence.raw(),
            outcome.pain_delta.raw(),
            outcome.frustration_delta.raw(),
        ),
    }
}

impl Validate for MemoryRecord {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.memory_id.validate()?;
        self.organism_id.validate()?;
        self.source_sequence_id.validate()?;
        validate_feature_vector(&self.features)?;
        SignedValence::new(self.expected_valence.raw())?;
        self.predicted_drive_delta.validate_contract()?;
        self.outcome_summary.validate_contract()?;
        NormalizedScalar::new(self.affordance_bias.raw())?;
        NormalizedScalar::new(self.danger_bias.raw())?;
        NormalizedScalar::new(self.safety_bias.raw())?;
        NormalizedScalar::new(self.social_trust_bias.raw())?;
        NormalizedScalar::new(self.social_fear_bias.raw())?;
        NormalizedScalar::new(self.novelty_bias.raw())?;
        NormalizedScalar::new(self.curiosity_bias.raw())?;
        if let Some(action_id) = self.selected_action_id {
            action_id.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryBank {
    config: MemoryBankConfig,
    #[serde(default)]
    candidate_store: CandidateMemoryStoreV2,
    records: Vec<Option<MemoryRecord>>,
    #[serde(default)]
    lifetime_records: Vec<MemoryRecord>,
    next_write_index: usize,
    len: usize,
    next_memory_id: u64,
    last_inserted_ticks: Vec<(OrganismId, Tick)>,
}

impl<'de> Deserialize<'de> for MemoryBank {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            config: MemoryBankConfig,
            #[serde(default)]
            candidate_store: CandidateMemoryStoreV2,
            records: Vec<Option<MemoryRecord>>,
            #[serde(default)]
            lifetime_records: Vec<MemoryRecord>,
            next_write_index: usize,
            len: usize,
            next_memory_id: u64,
            last_inserted_ticks: Vec<(OrganismId, Tick)>,
        }

        let wire = Wire::deserialize(deserializer)?;
        wire.config.validate_contract().map_err(D::Error::custom)?;
        wire.candidate_store
            .validate_for_capacity(wire.config.capacity)
            .map_err(D::Error::custom)?;
        let legacy_count = wire.records.iter().flatten().count();
        if wire.records.len() != wire.config.capacity
            || wire.next_write_index >= wire.config.capacity
            || wire.len > wire.config.capacity
            || legacy_count != wire.len
            || wire.lifetime_records.len() > wire.config.capacity
            || wire.next_memory_id == 0
            || (wire.len != 0 && !wire.candidate_store.records.is_empty())
        {
            return Err(D::Error::custom("invalid or mixed memory-bank storage"));
        }
        let mut highest_legacy_id = 0_u64;
        for record in wire.records.iter().flatten() {
            record.validate_contract().map_err(D::Error::custom)?;
            if record.features.len() > wire.config.max_feature_len {
                return Err(D::Error::custom("legacy memory feature width exceeds bank"));
            }
            highest_legacy_id = highest_legacy_id.max(record.memory_id.raw());
        }
        let mut seen_memory_ids = wire
            .records
            .iter()
            .flatten()
            .map(|record| record.memory_id.raw())
            .collect::<std::collections::BTreeSet<_>>();
        for record in &wire.lifetime_records {
            record.validate_contract().map_err(D::Error::custom)?;
            if record.features.len() > wire.config.max_feature_len
                || !seen_memory_ids.insert(record.memory_id.raw())
            {
                return Err(D::Error::custom("invalid lifetime memory identity"));
            }
            highest_legacy_id = highest_legacy_id.max(record.memory_id.raw());
        }
        if wire.next_memory_id <= highest_legacy_id {
            return Err(D::Error::custom("legacy memory identity would be reused"));
        }
        let mut seen_organisms = std::collections::BTreeSet::new();
        for (organism, _) in &wire.last_inserted_ticks {
            organism.validate().map_err(D::Error::custom)?;
            if !seen_organisms.insert(organism.raw()) {
                return Err(D::Error::custom("duplicate legacy memory tick guard"));
            }
        }

        Ok(Self {
            config: wire.config,
            candidate_store: wire.candidate_store,
            records: wire.records,
            lifetime_records: wire.lifetime_records,
            next_write_index: wire.next_write_index,
            len: wire.len,
            next_memory_id: wire.next_memory_id,
            last_inserted_ticks: wire.last_inserted_ticks,
        })
    }
}

impl MemoryBank {
    pub fn new(config: MemoryBankConfig) -> Result<Self, ScaffoldContractError> {
        config.validate_contract()?;
        Ok(Self {
            records: vec![None; config.capacity],
            config,
            candidate_store: CandidateMemoryStoreV2::default(),
            next_write_index: 0,
            len: 0,
            lifetime_records: Vec::new(),
            next_memory_id: 1,
            last_inserted_ticks: Vec::new(),
        })
    }

    pub const fn capacity(&self) -> usize {
        self.config.capacity
    }

    pub fn fast_len(&self) -> usize {
        self.len + self.candidate_store.records.len()
    }

    pub fn lifetime_len(&self) -> usize {
        self.lifetime_records.len()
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
            .target_namespace_index
            .get(&key)
            .into_iter()
            .flatten()
            .take(MEMORY_TARGET_SEARCH_CAP)
            .filter_map(|id| self.candidate_store.records.get(&id.raw()))
            .filter(|r| {
                r.organism_id_raw == organism.raw()
                    && r.tracked_object_id_raw == object.raw()
                    && matches!(
                        ActionKind::try_from_raw(r.action_kind_raw),
                        Ok(ActionKind::Look
                            | ActionKind::Inspect
                            | ActionKind::Interact
                            | ActionKind::Hold)
                    )
            })
            .map(|r| r.observation_count)
            .fold(0_u32, u32::saturating_add);
        1.0 - 1.0 / (1.0 + observations as f32)
    }

    pub fn lifetime_records(&self) -> &[MemoryRecord] {
        &self.lifetime_records
    }

    pub fn len(&self) -> usize {
        self.fast_len()
    }

    pub fn is_empty(&self) -> bool {
        self.fast_len() == 0 && self.lifetime_records.is_empty()
    }

    pub fn recall_frame(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> Result<PreparedMemoryRecall, ScaffoldContractError> {
        self.recall_frame_impl(draft, false)
    }

    /// Explicit cognitive consumer request. Unlike ordinary scalar recall, this
    /// bounded factual lookup is charged once in the returned work receipt.
    pub fn recall_frame_with_execution_evidence(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> Result<PreparedMemoryRecall, ScaffoldContractError> {
        let mut prepared = self.recall_frame(draft)?;
        self.populate_execution_evidence(&mut prepared)?;
        Ok(prepared)
    }

    /// Append the native game choice readout to an already routed recall.
    pub fn populate_blockage_support(
        &self,
        prepared: &mut PreparedMemoryRecall,
    ) -> Result<(), ScaffoldContractError> {
        if prepared.blockage_support.is_some() {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let (support, work) =
            executed_action::blockage_support(&self.candidate_store, &prepared.candidate_queries);
        executed_action::validate_blockage_support(
            Some(&support),
            prepared.candidate_queries.len(),
        )?;
        prepared.blockage_support = Some(support);
        prepared.receipt.execution_evidence_work = prepared
            .receipt
            .execution_evidence_work
            .saturating_add(work);
        Ok(())
    }

    fn populate_execution_evidence(
        &self,
        prepared: &mut PreparedMemoryRecall,
    ) -> Result<(), ScaffoldContractError> {
        let (rows, work) =
            executed_action::recall(&self.candidate_store, &prepared.candidate_queries)?;
        executed_action::validate_projection(
            &rows,
            &prepared.candidate_queries.iter().collect::<Vec<_>>(),
        )?;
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
    ) -> Result<ExecutionEvidenceInspectionV1, ScaffoldContractError> {
        let mut queries = Vec::with_capacity(recall.candidate_keys.len());
        for (index, key) in recall.candidate_keys.iter().enumerate() {
            key.validate_contract()?;
            let query = key.query();
            if query.organism_id().raw() != recall.receipt.organism_id_raw
                || query.profile() != recall.context.profile
                || query.tick() != recall.context.tick
                || usize::from(query.candidate_index()) != index
                || key.final_frame_digest() != recall.final_frame_digest
                || key.retrieval_context_digest() != recall.context_digest
                || query.base_frame_digest() != recall.base_frame_digest
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
            queries.push(query.clone());
        }
        if queries.len() != usize::from(recall.receipt.candidate_count) || queries.is_empty() {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let (rows, diagnostic_work_units) =
            executed_action::recall(&self.candidate_store, &queries)?;
        executed_action::validate_projection(&rows, &queries.iter().collect::<Vec<_>>())?;
        Ok(ExecutionEvidenceInspectionV1 {
            rows,
            diagnostic_work_units,
        })
    }

    /// Capture source identity/phase while the same selected records are already
    /// read for ordinary family aggregation. Rankings and encoded lanes agree.
    pub fn recall_frame_with_family_sources(
        &self,
        draft: &PerceptionFrameDraft,
    ) -> Result<PreparedMemoryRecall, ScaffoldContractError> {
        self.recall_frame_impl(draft, true)
    }

    fn recall_frame_impl(
        &self,
        draft: &PerceptionFrameDraft,
        collect_sources: bool,
    ) -> Result<PreparedMemoryRecall, ScaffoldContractError> {
        self.recall_frame_impl_with_ingest_basis2286(draft, collect_sources, false)
            .map(|(p, _)| p)
    }

    fn recall_frame_impl_with_ingest_basis2286(
        &self,
        draft: &PerceptionFrameDraft,
        collect_sources: bool,
        ingest_basis: bool,
    ) -> Result<(PreparedMemoryRecall, Option<OrdinaryIngestOutcomeBasis2286>), ScaffoldContractError>
    {
        self.config.validate_contract()?;
        if self.len != 0 {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        draft
            .validate_contract()
            .map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?;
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
        let mut target_cache = std::collections::BTreeMap::new();
        let mut family_cache =
            std::collections::BTreeMap::<_, (u16, candidate_recall::FamilyRecallResult)>::new();
        let mut basis_rows = Vec::new();
        let mut basis_work = IngestOutcomeWork2286 {
            selection: 0,
            provenance_capture: 0,
            provenance_cache_copy: 0,
            basis_construction: 16,
            support_validation: 0,
            cpu_transform: 16,
        };
        let mut family_sources =
            collect_sources.then(|| Vec::with_capacity(draft.candidates().len()));
        let mut candidate_queries = Vec::with_capacity(draft.candidates().len());
        let mut candidate_contexts = Vec::with_capacity(draft.candidates().len());
        let mut candidate_receipts = Vec::with_capacity(draft.candidates().len());
        let mut exact_bucket_reads = 0_u32;
        let mut neighbor_bucket_reads = 0_u32;
        let mut similarity_evaluations = 0_u32;
        let mut degradations = Vec::new();
        let mut social_recognition = std::collections::BTreeMap::new();

        for candidate in draft.candidates() {
            let capture_ingest = ingest_basis && candidate.family == CandidateActionFamily::Ingest;
            if ingest_basis {
                basis_work.selection += 1;
            }
            let query = MemoryQueryEncoderV2::encode_validated_candidate(draft, candidate)?;
            let (target_bucket, family_bucket) = keys_for_query(&query);
            let has_target = query.tracked_object_id().is_some();
            let slot = target_slot(candidate);
            let target_cache_key = (target_counts[slot] > 1)
                .then(|| (target_bucket.clone(), target_recall_features(&query)));
            let family_cache_key = (family_counts[slot][usize::from(candidate.family.raw())] > 1)
                .then(|| (family_bucket.clone(), query.features().map(f32::to_bits)));
            let (target, target_reused_from) = match target_cache_key
                .as_ref()
                .and_then(|key| target_cache.get(key))
            {
                Some((index, result)) => (Clone::clone(result), Some(*index)),
                None => {
                    let result =
                        recall_target_channel(&self.candidate_store, &query, &target_bucket)?;
                    if has_target {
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
            let (mut family, family_reused_from) = match family_cache_key
                .as_ref()
                .and_then(|key| family_cache.get(key))
            {
                Some((index, result)) => {
                    if capture_ingest {
                        basis_work.provenance_cache_copy +=
                            ingest_outcome_basis2286::provenance_tariff(
                                result
                                    .provenance
                                    .as_ref()
                                    .ok_or(ScaffoldContractError::InvalidMemoryQuery)?,
                            );
                    }
                    (Clone::clone(result), Some(*index))
                }
                None => {
                    let result = if collect_sources || capture_ingest {
                        candidate_recall::recall_family_channel_with_provenance(
                            &self.candidate_store,
                            &query,
                            &family_bucket,
                            MEMORY_FAMILY_SEARCH_CAP,
                            true,
                        )?
                    } else {
                        recall_family_channel(&self.candidate_store, &query, &family_bucket)?
                    };
                    if capture_ingest {
                        basis_work.provenance_capture +=
                            ingest_outcome_basis2286::provenance_tariff(
                                result
                                    .provenance
                                    .as_ref()
                                    .ok_or(ScaffoldContractError::InvalidMemoryQuery)?,
                            );
                    }
                    exact_bucket_reads = exact_bucket_reads.saturating_add(1);
                    neighbor_bucket_reads = neighbor_bucket_reads.saturating_add(
                        neighbor_family_keys(&family_bucket).len().saturating_sub(1) as u32
                            + u32::from(result.category_read),
                    );
                    similarity_evaluations = similarity_evaluations.saturating_add(result.searched);
                    if let Some(key) = family_cache_key {
                        if capture_ingest {
                            basis_work.provenance_cache_copy +=
                                ingest_outcome_basis2286::provenance_tariff(
                                    result
                                        .provenance
                                        .as_ref()
                                        .ok_or(ScaffoldContractError::InvalidMemoryQuery)?,
                                );
                        }
                        family_cache.insert(key, (candidate.candidate_index, result.clone()));
                    }
                    (result, None)
                }
            };
            if target.eligible > target.searched {
                degradations.push(MemoryRecallDegradation::SearchShortlisted {
                    candidate_index: candidate.candidate_index,
                    channel: MemoryRecallChannel::TargetLatent,
                    eligible: target.eligible,
                    searched: target.searched,
                });
            }
            if family.eligible > family.searched {
                degradations.push(MemoryRecallDegradation::SearchShortlisted {
                    candidate_index: candidate.candidate_index,
                    channel: MemoryRecallChannel::FamilyValue,
                    eligible: family.eligible,
                    searched: family.searched,
                });
            }
            runtime::retain_observed_social_recognition(
                draft,
                candidate,
                &query,
                target.social_emission,
                &mut social_recognition,
            )?;
            if let Some(sources) = &mut family_sources {
                sources.push(
                    *family
                        .provenance
                        .clone()
                        .ok_or(ScaffoldContractError::InvalidMemoryQuery)?,
                );
            }
            if capture_ingest {
                let sources = *family
                    .provenance
                    .take()
                    .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
                basis_work.basis_construction +=
                    12 + ingest_outcome_basis2286::provenance_tariff(&sources);
                let (support_eligible, support_work) = ingest_outcome_basis2286::validate_support(
                    &sources,
                    family.source_count,
                    family.best_source,
                    family.confidence.raw(),
                    draft.organism_id(),
                    profile,
                )?;
                basis_work.support_validation += support_work;
                basis_rows.push(OrdinaryIngestOutcomeRow2286 {
                    candidate_index: candidate.candidate_index,
                    query_digest: query.canonical_digest(),
                    values: [family.values[0], family.values[3]],
                    confidence: family.confidence.raw(),
                    source_count: family.source_count,
                    best_source: family.best_source,
                    sources,
                    provenance_valid: true,
                    support_eligible,
                });
            }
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
        let executed_actions = vec![None; candidate_queries.len()];
        let execution_evidence_work = 0;
        let receipt = MemoryRecallReceipt {
            runtime_approximate: false,
            schema_version: MEMORY_RECALL_SCHEMA_VERSION,
            organism_id_raw: draft.organism_id().raw(),
            input_generation: self.candidate_store.generation,
            bank_digest: self.candidate_store.digest_cached(self.capacity())?,
            base_frame_digest: draft.base_digest(),
            context_digest,
            candidate_count: u16::try_from(draft.candidates().len())
                .map_err(|_| ScaffoldContractError::InvalidMemoryQuery)?,
            exact_bucket_reads,
            neighbor_bucket_reads,
            similarity_evaluations,
            execution_evidence_work,
            joint_membership_sources: Vec::new(),
            candidates: candidate_receipts,
            degradations,
        };
        receipt.validate_contract()?;
        let prepared = PreparedMemoryRecall {
            blockage_support: None,
            executed_actions,
            family_sources,
            context,
            encoded_context,
            candidate_queries,
            base_frame_digest: draft.base_digest(),
            receipt,
            cognitive_context: None,
            social_recognition,
        };
        // Input, query, context, bank and receipt checks above remain strict.
        // Re-encoding this freshly derived private result is a debug diagnostic.
        #[cfg(debug_assertions)]
        prepared.validate_for_draft(draft)?;
        let basis = if ingest_basis {
            basis_work.cpu_transform +=
                draft.candidates().len() as u64 + 17 * basis_rows.len() as u64;
            Some(OrdinaryIngestOutcomeBasis2286 {
                evidence: OrdinaryIngestOutcomeEvidence2286 {
                    organism_id: draft.organism_id(),
                    tick: draft.tick(),
                    profile,
                    base_frame_digest: draft.base_digest(),
                    bank_digest: prepared.receipt.bank_digest,
                    input_generation: prepared.receipt.input_generation,
                    candidate_count: prepared.receipt.candidate_count,
                    rows: basis_rows,
                    work: basis_work,
                },
            })
        } else {
            None
        };
        Ok((prepared, basis))
    }

    pub fn observe_sealed_patch(
        &mut self,
        patch: &ExperiencePatch,
    ) -> Result<MemoryUpdateReceipt, ScaffoldContractError> {
        self.observe_sealed_patch_impl(patch, false, false)
    }

    pub fn observe_sealed_patch_runtime(
        &mut self,
        patch: &ExperiencePatch,
    ) -> Result<MemoryUpdateReceipt, ScaffoldContractError> {
        self.observe_sealed_patch_impl(patch, true, false)
    }

    pub(in crate::memory) fn observe_sealed_patch_with_undo(
        &mut self,
        patch: &ExperiencePatch,
        runtime: bool,
    ) -> Result<(MemoryUpdateReceipt, MemoryBankObservationUndo), ScaffoldContractError> {
        self.observe_sealed_patch_inner(patch, runtime, false)
    }

    pub(in crate::memory) fn restore_observation_undo(&mut self, undo: MemoryBankObservationUndo) {
        self.candidate_store.generation = undo.previous_generation;
        self.candidate_store.next_memory_id = undo.previous_next_memory_id;
        self.candidate_store.merge_count = undo.previous_merge_count;
        self.candidate_store.eviction_count = undo.previous_eviction_count;
        match undo.previous_last_sequence {
            Some(sequence) => {
                self.candidate_store
                    .last_sequence_by_organism
                    .insert(undo.organism_id_raw, sequence);
            }
            None => {
                self.candidate_store
                    .last_sequence_by_organism
                    .remove(&undo.organism_id_raw);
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
            MemoryBankUndoChange::EvictAndInsert {
                removed,
                inserted_id,
            } => {
                self.candidate_store.records.remove(&inserted_id.raw());
                self.candidate_store
                    .records
                    .insert(removed.memory_id.raw(), removed);
                self.candidate_store.rebuild_indices();
            }
        }
        self.candidate_store.invalidate_digest_cache();
    }

    fn observe_sealed_patch_impl(
        &mut self,
        patch: &ExperiencePatch,
        runtime: bool,
        joint_membership: bool,
    ) -> Result<MemoryUpdateReceipt, ScaffoldContractError> {
        self.observe_sealed_patch_inner(patch, runtime, joint_membership)
            .map(|(receipt, _)| receipt)
    }

    fn observe_sealed_patch_inner(
        &mut self,
        patch: &ExperiencePatch,
        runtime: bool,
        joint_membership: bool,
    ) -> Result<(MemoryUpdateReceipt, MemoryBankObservationUndo), ScaffoldContractError> {
        if !runtime {
            patch.validate_contract()?;
        }
        if self.len != 0 || !self.lifetime_records.is_empty() {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        let key = patch
            .decision()
            .episodic_key()
            .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
        if !runtime {
            key.validate_contract()?;
        }
        let query = key.query();
        let organism_id_raw = patch.pre_action().organism_id.raw();
        let sequence_raw = patch.header().sequence_id.raw();
        if query.organism_id().raw() != organism_id_raw {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        if self
            .candidate_store
            .last_sequence_by_organism
            .get(&organism_id_raw)
            .is_some_and(|last| sequence_raw <= *last)
        {
            return Err(ScaffoldContractError::MemoryReplayRejected);
        }

        let before_digest = if runtime {
            self.runtime_generation_binding(OrganismId(organism_id_raw))
        } else {
            self.candidate_store.digest(self.config.capacity)?
        };
        let input_generation = self.candidate_store.generation;
        let output_generation = input_generation
            .checked_add(1)
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
        let capacity = u32::try_from(self.config.capacity)
            .map_err(|_| ScaffoldContractError::ScalarOutOfRange)?;
        let candidate_memory_id = MemoryId(self.candidate_store.next_memory_id);
        candidate_memory_id.validate()?;
        let mut candidate_record = if runtime {
            candidate_recall::candidate_record_from_patch_runtime(candidate_memory_id, patch)?
        } else {
            candidate_record_from_patch(candidate_memory_id, patch)?
        };
        if joint_membership {
            candidate_record.joint_event =
                joint_membership::CheckedJointEvent::capture(&candidate_record, patch)?;
            if candidate_record.joint_event.is_some() {
                candidate_record.schema_version = joint_membership::RECORD_SCHEMA;
            }
            candidate_record.validate_contract()?;
        }
        let mut joint_membership_admission_work = candidate_record
            .joint_event
            .as_ref()
            .filter(|_| joint_membership)
            .map_or(0, |e| e.admission_work());
        let (target_key, family_key) = keys_for_query(query);
        let reversed_block =
            executed_action::reversed_block(&self.candidate_store, &candidate_record);

        let mut merge_id: Option<MemoryId> = None;
        let mut contradiction_id: Option<MemoryId> = None;
        for id in self
            .candidate_store
            .family_index
            .get(&(family_key.clone(), candidate_record.outcome_scope_key()))
            .into_iter()
            .flatten()
            .take(MEMORY_FAMILY_SEARCH_CAP)
        {
            let record = &self.candidate_store.records[&id.raw()];
            if record.identity() != candidate_record.identity()
                || !record.same_outcome_scope(&candidate_record)
                || family_similarity(&candidate_record.query_features, &record.query_features)
                    < MEMORY_MERGE_SIMILARITY
            {
                continue;
            }
            let selected = if compatible_memory_outcomes(record, &candidate_record) {
                &mut merge_id
            } else {
                &mut contradiction_id
            };
            if selected.is_none_or(|previous| id.raw() < previous.raw()) {
                *selected = Some(*id);
            }
        }
        // Restored legacy records stay Unknown, but a later essentially same-context
        // consumed outcome must still be able to teach at full capacity.
        // Search its own bounded bucket; preparation density cannot hide it.
        if candidate_record.outcome_contact == Some(PhysicalContactKind::Consumed) {
            for id in self
                .candidate_store
                .family_index
                .get(&(family_key.clone(), 0))
                .into_iter()
                .flatten()
                .take(MEMORY_FAMILY_SEARCH_CAP)
            {
                let record = &self.candidate_store.records[&id.raw()];
                if candidate_record.consumption_supersedes_unknown(record)
                    && contradiction_id.is_none_or(|previous| id.raw() < previous.raw())
                {
                    contradiction_id = Some(*id);
                }
            }
        }
        let first_matching_event = if query.tracked_object_id().is_some() {
            !self
                .candidate_store
                .family_namespace_index
                .contains_key(&family_key.namespace_key())
        } else {
            !self
                .candidate_store
                .family_index
                .contains_key(&(family_key.clone(), candidate_record.outcome_scope_key()))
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
            (
                MemoryUpdateKind::IgnoredLowInformation,
                MutationPlan::Ignore,
            )
        } else if let Some(memory_id) = merge_id {
            let old = self.candidate_store.records[&memory_id.raw()].clone();
            let mut merged = merge_candidate_records(&old, &candidate_record)?;
            // Measured agreement with evidence actually present before this
            // decision refreshes retention, never belief confidence/value.
            if corroborated_retrieval(patch, &candidate_record) {
                merged.salience_q16 = old
                    .salience_q16
                    .max(candidate_record.salience_q16)
                    .saturating_add(u16::MAX / 16);
            }
            let merge_count = self
                .candidate_store
                .merge_count
                .checked_add(1)
                .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
            (
                MemoryUpdateKind::Merged { into: memory_id },
                MutationPlan::Merge {
                    memory_id,
                    old,
                    merged,
                    merge_count,
                },
            )
        } else {
            let next_memory_id = self
                .candidate_store
                .next_memory_id
                .checked_add(1)
                .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
            if self.candidate_store.records.len() == self.config.capacity {
                // A direct reversal at capacity replaces its own earlier
                // conflicting episode; unrelated strong memories keep their
                // protection. Below capacity both exceptions remain stored.
                let contradiction_id = reversed_block.or(contradiction_id);
                let removed = contradiction_id
                    .and_then(|id| self.candidate_store.records.get(&id.raw()))
                    .or_else(|| {
                        self.candidate_store.records.values().min_by_key(|record| {
                            (
                                retention_priority(record, query.tick()),
                                record.last_tick.raw(),
                                record.memory_id.raw(),
                            )
                        })
                    })
                    .cloned()
                    .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
                let eviction_count = self
                    .candidate_store
                    .eviction_count
                    .checked_add(1)
                    .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
                if contradiction_id != Some(removed.memory_id)
                    && retention_priority(&candidate_record, query.tick())
                        < retention_priority(&removed, query.tick())
                {
                    (
                        MemoryUpdateKind::IgnoredLowerRetention,
                        MutationPlan::Ignore,
                    )
                } else {
                    (
                        MemoryUpdateKind::Evicted {
                            removed: removed.memory_id,
                            inserted: candidate_memory_id,
                        },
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
                    MemoryUpdateKind::Inserted {
                        inserted: candidate_memory_id,
                    },
                    MutationPlan::Insert {
                        record: candidate_record,
                        next_memory_id,
                    },
                )
            }
        };

        let record_count_after = match &plan {
            MutationPlan::Ignore
            | MutationPlan::Merge { .. }
            | MutationPlan::EvictAndInsert { .. } => self.candidate_store.records.len(),
            MutationPlan::Insert { .. } => self
                .candidate_store
                .records
                .len()
                .checked_add(1)
                .ok_or(ScaffoldContractError::ScalarOutOfRange)?,
        };
        let record_count = u32::try_from(record_count_after)
            .map_err(|_| ScaffoldContractError::ScalarOutOfRange)?;
        let previous_last_sequence = self
            .candidate_store
            .last_sequence_by_organism
            .get(&organism_id_raw)
            .copied();
        let previous_next_memory_id = self.candidate_store.next_memory_id;
        let previous_merge_count = self.candidate_store.merge_count;
        let previous_eviction_count = self.candidate_store.eviction_count;

        match &plan {
            MutationPlan::Ignore => {}
            MutationPlan::Merge {
                memory_id,
                old,
                merged,
                merge_count,
            } => {
                joint_membership_admission_work +=
                    self.candidate_store.remove_record_from_indices(old);
                self.candidate_store
                    .records
                    .insert(memory_id.raw(), merged.clone());
                joint_membership_admission_work +=
                    self.candidate_store.insert_record_into_indices(*memory_id);
                self.candidate_store.merge_count = *merge_count;
            }
            MutationPlan::Insert {
                record,
                next_memory_id,
            } => {
                self.candidate_store
                    .records
                    .insert(record.memory_id.raw(), record.clone());
                joint_membership_admission_work += self
                    .candidate_store
                    .insert_record_into_indices(record.memory_id);
                self.candidate_store.next_memory_id = *next_memory_id;
            }
            MutationPlan::EvictAndInsert {
                removed,
                record,
                next_memory_id,
                eviction_count,
            } => {
                self.candidate_store
                    .records
                    .remove(&removed.memory_id.raw());
                joint_membership_admission_work +=
                    self.candidate_store.remove_record_from_indices(removed);
                self.candidate_store
                    .records
                    .insert(record.memory_id.raw(), record.clone());
                joint_membership_admission_work += self
                    .candidate_store
                    .insert_record_into_indices(record.memory_id);
                self.candidate_store.next_memory_id = *next_memory_id;
                self.candidate_store.eviction_count = *eviction_count;
            }
        }
        self.candidate_store.generation = output_generation;
        self.candidate_store
            .last_sequence_by_organism
            .insert(organism_id_raw, sequence_raw);
        self.candidate_store.invalidate_digest_cache();

        let digest_result = if runtime {
            Ok(self.runtime_generation_binding(OrganismId(organism_id_raw)))
        } else {
            self.candidate_store.digest(self.config.capacity)
        };
        let after_digest = match digest_result {
            Ok(digest) => digest,
            Err(error) => {
                self.candidate_store.generation = input_generation;
                self.candidate_store.next_memory_id = previous_next_memory_id;
                self.candidate_store.merge_count = previous_merge_count;
                self.candidate_store.eviction_count = previous_eviction_count;
                match previous_last_sequence {
                    Some(sequence) => {
                        self.candidate_store
                            .last_sequence_by_organism
                            .insert(organism_id_raw, sequence);
                    }
                    None => {
                        self.candidate_store
                            .last_sequence_by_organism
                            .remove(&organism_id_raw);
                    }
                }
                match &plan {
                    MutationPlan::Ignore => {}
                    MutationPlan::Merge { memory_id, old, .. } => {
                        self.candidate_store
                            .records
                            .insert(memory_id.raw(), old.clone());
                    }
                    MutationPlan::Insert { record, .. } => {
                        self.candidate_store.records.remove(&record.memory_id.raw());
                    }
                    MutationPlan::EvictAndInsert {
                        removed, record, ..
                    } => {
                        self.candidate_store.records.remove(&record.memory_id.raw());
                        self.candidate_store
                            .records
                            .insert(removed.memory_id.raw(), removed.clone());
                    }
                }
                self.candidate_store.rebuild_indices();
                self.candidate_store.invalidate_digest_cache();
                return Err(error);
            }
        };

        let change = match plan {
            MutationPlan::Ignore => MemoryBankUndoChange::Ignore,
            MutationPlan::Merge { memory_id, old, .. } => {
                MemoryBankUndoChange::Merge { memory_id, old }
            }
            MutationPlan::Insert { record, .. } => MemoryBankUndoChange::Insert {
                inserted_id: record.memory_id,
            },
            MutationPlan::EvictAndInsert {
                removed, record, ..
            } => MemoryBankUndoChange::EvictAndInsert {
                removed,
                inserted_id: record.memory_id,
            },
        };
        let undo = MemoryBankObservationUndo {
            organism_id_raw,
            previous_generation: input_generation,
            previous_next_memory_id,
            previous_merge_count,
            previous_eviction_count,
            previous_last_sequence,
            change,
        };

        Ok((
            MemoryUpdateReceipt {
                runtime_approximate: runtime,
                joint_membership_admission_work,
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
    ) -> Result<MemoryCompactionReceipt, ScaffoldContractError> {
        organism_id.validate()?;
        if cycle_id == 0
            || max_records_after == 0
            || usize::try_from(max_records_after).unwrap_or(usize::MAX) > self.config.capacity
            || policy_version == 0
            || self.len != 0
            || self
                .candidate_store
                .records
                .values()
                .any(|record| record.organism_id_raw != organism_id.raw())
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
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
        let output_generation = input_generation
            .checked_add(1)
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?;

        let mut records = self
            .candidate_store
            .records
            .values()
            .cloned()
            .collect::<Vec<_>>();
        records.sort_by(|left, right| {
            left.identity()
                .cmp(&right.identity())
                .then_with(|| left.memory_id.raw().cmp(&right.memory_id.raw()))
        });
        let mut folded: Vec<CandidateMemoryRecordV2> = Vec::with_capacity(records.len());
        let mut merged_count = 0_u32;
        for record in records {
            if let Some(previous) = folded.last_mut() {
                if previous.identity() == record.identity()
                    && compatible_memory_outcomes(previous, &record)
                    && family_similarity(&previous.query_features, &record.query_features)
                        >= MEMORY_MERGE_SIMILARITY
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
            std::cmp::Reverse((
                record.last_tick.raw(),
                record.source_sequence_id.raw(),
                record.memory_id.raw(),
            ))
        });
        let mut newer_by_identity = std::collections::BTreeMap::<
            (candidate_index::MemoryRecordIdentity, u8),
            Vec<usize>,
        >::new();
        let mut superseded = std::collections::BTreeSet::new();
        for (index, record) in folded.iter().enumerate() {
            let key = (record.identity(), record.outcome_scope_key());
            let same_scope_reversal = newer_by_identity.get(&key).is_some_and(|newer| {
                newer.iter().any(|newer_index| {
                    let other = &folded[*newer_index];
                    !compatible_memory_outcomes(record, other)
                        && family_similarity(&record.query_features, &other.query_features)
                            >= MEMORY_MERGE_SIMILARITY
                })
            });
            let grounded_legacy_reversal = record.outcome_contact.is_none()
                && newer_by_identity
                    .get(&(record.identity(), 5))
                    .is_some_and(|newer| {
                        newer.iter().any(|newer_index| {
                            folded[*newer_index].consumption_supersedes_unknown(record)
                        })
                    });
            if same_scope_reversal || grounded_legacy_reversal {
                superseded.insert(record.memory_id.raw());
            }
            let newer = newer_by_identity.entry(key).or_default();
            if newer.len() < MEMORY_FAMILY_SEARCH_CAP {
                newer.push(index);
            }
        }
        let newest_tick = folded
            .iter()
            .map(|record| record.last_tick)
            .max_by_key(|tick| tick.raw())
            .unwrap_or(Tick::new(0));
        folded.sort_by(|left, right| {
            superseded
                .contains(&left.memory_id.raw())
                .cmp(&superseded.contains(&right.memory_id.raw()))
                .then_with(|| {
                    retention_priority(right, newest_tick)
                        .cmp(&retention_priority(left, newest_tick))
                })
                .then_with(|| right.last_tick.raw().cmp(&left.last_tick.raw()))
                .then_with(|| right.observation_count.cmp(&left.observation_count))
                .then_with(|| left.memory_id.raw().cmp(&right.memory_id.raw()))
        });
        let keep = usize::try_from(max_records_after)
            .map_err(|_| ScaffoldContractError::ScalarOutOfRange)?;
        let evicted_count = u32::try_from(folded.len().saturating_sub(keep))
            .map_err(|_| ScaffoldContractError::ScalarOutOfRange)?;
        folded.truncate(keep);
        folded.sort_by_key(|record| (record.last_tick.raw(), record.memory_id.raw()));
        self.candidate_store.records = folded
            .into_iter()
            .map(|record| (record.memory_id.raw(), record))
            .collect();
        self.candidate_store.merge_count = self
            .candidate_store
            .merge_count
            .checked_add(u64::from(merged_count))
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
        self.candidate_store.eviction_count = self
            .candidate_store
            .eviction_count
            .checked_add(u64::from(evicted_count))
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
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
            record_count: u32::try_from(self.candidate_store.records.len())
                .map_err(|_| ScaffoldContractError::ScalarOutOfRange)?,
            capacity: u32::try_from(self.config.capacity)
                .map_err(|_| ScaffoldContractError::ScalarOutOfRange)?,
        })
    }

    pub fn insert_from_patch(
        &mut self,
        patch: &ExperiencePatch,
    ) -> Result<MemoryId, ScaffoldContractError> {
        if !self.candidate_store.records.is_empty() {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        patch.validate_contract()?;
        let organism_id = patch.pre_action().organism_id;
        let source_tick = patch.pre_action().tick;
        self.validate_monotonic_insert(organism_id, source_tick)?;

        let memory_id = MemoryId(self.next_memory_id);
        let record =
            MemoryRecord::from_sealed_patch(memory_id, patch, self.config.max_feature_len)?;
        let next_memory_id = self
            .next_memory_id
            .checked_add(1)
            .ok_or(ScaffoldContractError::ScalarOutOfRange)?;
        self.insert_record(record)?;
        self.next_memory_id = next_memory_id;
        self.record_last_tick(organism_id, source_tick);
        Ok(memory_id)
    }

    pub fn insert_record(
        &mut self,
        record: MemoryRecord,
    ) -> Result<MemoryId, ScaffoldContractError> {
        if !self.candidate_store.records.is_empty() {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        record.validate_contract()?;
        if record.features.len() > self.config.max_feature_len {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        let memory_id = record.memory_id;
        self.records[self.next_write_index] = Some(record);
        self.next_write_index = (self.next_write_index + 1) % self.config.capacity;
        self.len = (self.len + 1).min(self.config.capacity);
        Ok(memory_id)
    }

    pub fn query(&self, query: &MemoryQuery) -> Result<Vec<MemoryMatch>, ScaffoldContractError> {
        if !self.candidate_store.records.is_empty() {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        query.validate_contract()?;
        if query.features.len() > self.config.max_feature_len {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }

        let mut matches = Vec::new();
        for record in self.all_records_chronological() {
            if record.organism_id != query.organism_id {
                continue;
            }
            let score = normalized_dot(&query.features, &record.features)?;
            if score >= self.config.min_match_score {
                matches.push(MemoryMatch {
                    memory_id: record.memory_id,
                    score,
                    source_tick: record.source_tick,
                });
            }
        }

        matches.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.memory_id.raw().cmp(&b.memory_id.raw()))
        });
        matches.truncate(self.config.max_match_count);
        for memory_match in &matches {
            memory_match.validate_contract()?;
        }
        Ok(matches)
    }

    pub fn recall(&self, query: &MemoryQuery) -> Result<MemoryExpectancy, ScaffoldContractError> {
        if !self.candidate_store.records.is_empty() {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        let matches = self.query(query)?;
        if matches.is_empty() {
            return MemoryExpectancy::neutral(self.config.empty_confidence);
        }

        let total_weight: f32 = matches.iter().map(|memory_match| memory_match.score).sum();
        if total_weight <= 0.0 {
            return MemoryExpectancy::neutral(self.config.empty_confidence);
        }

        let mut expected_valence = 0.0;
        let mut drive_delta = DriveDelta::zero();
        let mut outcome = WeightedOutcomeSummary::default();
        let mut affordance_bias = 0.0;
        let mut danger_bias = 0.0;
        let mut safety_bias = 0.0;
        let mut social_trust_bias = 0.0;
        let mut social_fear_bias = 0.0;
        let mut novelty_bias = 0.0;
        let mut curiosity_bias = 0.0;
        let mut source_memory_ids = Vec::with_capacity(matches.len());

        for memory_match in &matches {
            let Some(record) = self.record_by_id(memory_match.memory_id) else {
                return Err(ScaffoldContractError::InvalidId);
            };
            let weight = memory_match.score / total_weight;
            expected_valence += record.expected_valence.raw() * weight;
            drive_delta = weighted_drive_delta(drive_delta, record.predicted_drive_delta, weight);
            outcome.add(record.outcome_summary, weight);
            affordance_bias += record.affordance_bias.raw() * weight;
            danger_bias += record.danger_bias.raw() * weight;
            safety_bias += record.safety_bias.raw() * weight;
            social_trust_bias += record.social_trust_bias.raw() * weight;
            social_fear_bias += record.social_fear_bias.raw() * weight;
            novelty_bias += record.novelty_bias.raw() * weight;
            curiosity_bias += record.curiosity_bias.raw() * weight;
            source_memory_ids.push(record.memory_id);
        }

        let average_score = total_weight / matches.len() as f32;
        let empty_confidence = self.config.empty_confidence.raw();
        let confidence = empty_confidence + average_score * (1.0 - empty_confidence);
        let expectancy = MemoryExpectancy {
            expected_valence: SignedValence::new(expected_valence.clamp(-1.0, 1.0))?,
            predicted_drive_delta: drive_delta,
            predicted_sensory_outcome: outcome.finish()?,
            affordance_bias: NormalizedScalar::new(affordance_bias.clamp(0.0, 1.0))?,
            danger_bias: NormalizedScalar::new(danger_bias.clamp(0.0, 1.0))?,
            safety_bias: NormalizedScalar::new(safety_bias.clamp(0.0, 1.0))?,
            social_trust_bias: NormalizedScalar::new(social_trust_bias.clamp(0.0, 1.0))?,
            social_fear_bias: NormalizedScalar::new(social_fear_bias.clamp(0.0, 1.0))?,
            novelty_bias: NormalizedScalar::new(novelty_bias.clamp(0.0, 1.0))?,
            curiosity_bias: NormalizedScalar::new(curiosity_bias.clamp(0.0, 1.0))?,
            confidence: Confidence::new(confidence.clamp(0.0, 1.0))?,
            source_memory_ids,
        };
        expectancy.validate_contract()?;
        Ok(expectancy)
    }

    pub fn records_chronological(&self) -> Vec<&MemoryRecord> {
        let mut records = Vec::with_capacity(self.len);
        if self.len == 0 {
            return records;
        }

        let start = if self.len == self.config.capacity {
            self.next_write_index
        } else {
            0
        };
        for offset in 0..self.len {
            let index = (start + offset) % self.config.capacity;
            if let Some(record) = &self.records[index] {
                records.push(record);
            }
        }
        records
    }

    pub fn all_records_chronological(&self) -> Vec<&MemoryRecord> {
        let mut records = self
            .lifetime_records
            .iter()
            .chain(self.records.iter().flatten())
            .collect::<Vec<_>>();
        records.sort_by_key(|record| (record.source_tick.raw(), record.memory_id.raw()));
        records
    }

    pub fn fast_record_for_sequence(
        &self,
        sequence_id: ExperienceSequenceId,
    ) -> Option<&MemoryRecord> {
        self.records
            .iter()
            .flatten()
            .find(|record| record.source_sequence_id == sequence_id)
    }

    pub fn memory_id_for_sleep_sequence(
        &self,
        sequence_id: ExperienceSequenceId,
        organism_id: OrganismId,
        action_id: ActionId,
        family: CandidateActionFamily,
        originating_tick: Tick,
    ) -> Result<Option<MemoryId>, ScaffoldContractError> {
        if let Some(record) = self.fast_record_for_sequence(sequence_id) {
            if record.organism_id != organism_id || record.selected_action_id != Some(action_id) {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            return Ok(Some(record.memory_id));
        }

        let exact_sequence = self.candidate_store.records.values().find(|record| {
            record.source_sequence_id == sequence_id && record.organism_id_raw == organism_id.raw()
        });
        if let Some(record) = exact_sequence {
            if record.family_raw != u16::from(family.raw())
                || (record.observation_count == 1 && record.action_id_raw != action_id.raw())
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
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
        if retained_first.next().is_some() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(Some(record.memory_id))
    }

    pub fn memory_ids_for_sleep(
        &mut self,
        source_sequences: &[ExperienceSequenceId],
        resolved_memory_ids: &[MemoryId],
        max_records_after: usize,
    ) -> Result<Vec<MemoryId>, ScaffoldContractError> {
        if self.candidate_store.records.is_empty() {
            if source_sequences.len() != resolved_memory_ids.len() {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            return self.promote_fast_memory_to_lifetime(source_sequences, max_records_after);
        }
        if source_sequences.is_empty()
            || source_sequences.len() != resolved_memory_ids.len()
            || max_records_after == 0
            || max_records_after > self.config.capacity
        {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }

        // Candidate memory bounded its retained records during observation;
        // this path only resolves their identities. The legacy lifetime
        // promotion limit cannot cap the number of replay events.
        let mut seen_sequences = std::collections::BTreeSet::new();
        let mut seen_memory_ids = std::collections::BTreeSet::new();
        let mut joined = Vec::new();
        for (sequence_id, memory_id) in source_sequences.iter().zip(resolved_memory_ids) {
            sequence_id.validate()?;
            memory_id.validate()?;
            if !seen_sequences.insert(sequence_id.raw()) {
                return Err(ScaffoldContractError::MemoryReplayRejected);
            }
            if !self.candidate_store.records.contains_key(&memory_id.raw()) {
                return Err(ScaffoldContractError::MissingPhaseData);
            }
            if seen_memory_ids.insert(memory_id.raw()) {
                joined.push(*memory_id);
            }
        }
        Ok(joined)
    }

    /// Moves finalized waking records into a bounded lifetime tier. The
    /// source records are removed from the fast ring, while the lifetime tier
    /// remains available to later recall.
    pub fn promote_fast_memory_to_lifetime(
        &mut self,
        source_sequences: &[ExperienceSequenceId],
        max_records_after: usize,
    ) -> Result<Vec<MemoryId>, ScaffoldContractError> {
        if !self.candidate_store.records.is_empty()
            || source_sequences.is_empty()
            || max_records_after == 0
            || max_records_after > self.config.capacity
            || source_sequences.len() > max_records_after
        {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }

        let mut seen_sequences = std::collections::BTreeSet::new();
        let fast_records = self.records_chronological();
        let mut selected = Vec::with_capacity(source_sequences.len());
        for sequence_id in source_sequences {
            sequence_id.validate()?;
            if !seen_sequences.insert(sequence_id.raw()) {
                return Err(ScaffoldContractError::MemoryReplayRejected);
            }
            let record = fast_records
                .iter()
                .find(|record| record.source_sequence_id == *sequence_id)
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            selected.push((*record).clone());
        }

        let selected_ids = selected
            .iter()
            .map(|record| record.memory_id)
            .collect::<Vec<_>>();
        let selected_id_set = selected_ids
            .iter()
            .map(|memory_id| memory_id.raw())
            .collect::<std::collections::BTreeSet<_>>();
        let remaining = fast_records
            .into_iter()
            .filter(|record| !selected_id_set.contains(&record.memory_id.raw()))
            .cloned()
            .collect::<Vec<_>>();

        let mut lifetime = self.lifetime_records.clone();
        lifetime.extend(selected);
        lifetime.sort_by_key(|record| (record.source_tick.raw(), record.memory_id.raw()));
        if lifetime.len() > self.config.capacity {
            let overflow = lifetime.len() - self.config.capacity;
            let removable = lifetime
                .iter()
                .take(overflow)
                .all(|record| !selected_id_set.contains(&record.memory_id.raw()));
            if !removable {
                return Err(ScaffoldContractError::ScalarOutOfRange);
            }
            lifetime.drain(..overflow);
        }

        self.replace_with_consolidated_records(remaining)?;
        self.lifetime_records = lifetime;
        Ok(selected_ids)
    }

    pub fn replace_with_consolidated_records(
        &mut self,
        records: Vec<MemoryRecord>,
    ) -> Result<(), ScaffoldContractError> {
        if !self.candidate_store.records.is_empty() {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        if records.len() > self.config.capacity {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        for record in &records {
            record.validate_contract()?;
            if record.features.len() > self.config.max_feature_len {
                return Err(ScaffoldContractError::ScalarOutOfRange);
            }
        }
        self.records.fill(None);
        self.next_write_index = 0;
        self.len = 0;
        for record in records {
            self.insert_record(record)?;
        }
        Ok(())
    }

    fn record_by_id(&self, memory_id: MemoryId) -> Option<&MemoryRecord> {
        self.lifetime_records
            .iter()
            .chain(self.records.iter().flatten())
            .find(|record| record.memory_id == memory_id)
    }

    fn validate_monotonic_insert(
        &self,
        organism_id: OrganismId,
        tick: Tick,
    ) -> Result<(), ScaffoldContractError> {
        organism_id.validate()?;
        if let Some((_, previous)) = self
            .last_inserted_ticks
            .iter()
            .find(|(known_organism, _)| *known_organism == organism_id)
        {
            Tick::validate_monotonic(*previous, tick)?;
        }
        Ok(())
    }

    fn record_last_tick(&mut self, organism_id: OrganismId, tick: Tick) {
        if let Some((_, previous)) = self
            .last_inserted_ticks
            .iter_mut()
            .find(|(known_organism, _)| *known_organism == organism_id)
        {
            *previous = tick;
        } else {
            self.last_inserted_ticks.push((organism_id, tick));
        }
    }
}

mod candidate_recall;

use candidate_recall::{
    candidate_record_from_patch, compatible_memory_outcomes, corroborated_retrieval,
    family_similarity, meaningful_memory_event, merge_candidate_records, neighbor_family_keys,
    neighbor_target_keys, recall_family_channel, recall_target_channel, retention_priority,
    target_recall_features,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryConsolidationBatch {
    pub records: Vec<MemoryRecord>,
    pub max_records_after: usize,
}

impl Validate for MemoryConsolidationBatch {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.max_records_after == 0 || self.records.len() > self.max_records_after {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        for record in &self.records {
            record.validate_contract()?;
        }
        Ok(())
    }
}

pub trait MemoryConsolidator {
    fn consolidate(
        &self,
        batch: MemoryConsolidationBatch,
    ) -> Result<Vec<MemoryRecord>, ScaffoldContractError>;
}

#[derive(Default)]
struct WeightedOutcomeSummary {
    success_likelihood: f32,
    contact_likelihood: f32,
    prediction_error: f32,
    pain_delta: f32,
    energy_delta: f32,
}

impl WeightedOutcomeSummary {
    fn add(&mut self, summary: MemoryOutcomeSummary, weight: f32) {
        self.success_likelihood += summary.success_likelihood.raw() * weight;
        self.contact_likelihood += summary.contact_likelihood.raw() * weight;
        self.prediction_error += summary.prediction_error.raw() * weight;
        self.pain_delta += summary.pain_delta.raw() * weight;
        self.energy_delta += summary.energy_delta.raw() * weight;
    }

    fn finish(self) -> Result<MemoryOutcomeSummary, ScaffoldContractError> {
        Ok(MemoryOutcomeSummary {
            success_likelihood: NormalizedScalar::new(self.success_likelihood.clamp(0.0, 1.0))?,
            contact_likelihood: NormalizedScalar::new(self.contact_likelihood.clamp(0.0, 1.0))?,
            prediction_error: NormalizedScalar::new(self.prediction_error.clamp(0.0, 1.0))?,
            pain_delta: NormalizedScalar::new(self.pain_delta.clamp(0.0, 1.0))?,
            energy_delta: SignedValence::new(self.energy_delta.clamp(-1.0, 1.0))?,
        })
    }
}

fn validate_feature_cap(max_feature_len: usize) -> Result<(), ScaffoldContractError> {
    if max_feature_len == 0 || max_feature_len > MEMORY_FEATURE_VECTOR_MAX_LEN {
        Err(ScaffoldContractError::ScalarOutOfRange)
    } else {
        Ok(())
    }
}

fn validate_feature_vector(features: &[f32]) -> Result<(), ScaffoldContractError> {
    if features.is_empty() || features.len() > MEMORY_FEATURE_VECTOR_MAX_LEN {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    validate_finite_slice(features)?;
    if features.iter().all(|value| (-1.0..=1.0).contains(value)) {
        Ok(())
    } else {
        Err(ScaffoldContractError::ScalarOutOfRange)
    }
}

fn legacy_diagnostic_features(
    patch: &ExperiencePatch,
    max_feature_len: usize,
) -> Result<Vec<f32>, ScaffoldContractError> {
    validate_feature_cap(max_feature_len)?;
    patch.validate_contract()?;
    let pre_action = patch.pre_action();
    let channels = &pre_action.sensory().channels;
    let mut encoded = Vec::with_capacity(MEMORY_FEATURE_VECTOR_MAX_LEN);
    for values in [
        channels.visual_affordance.as_slice(),
        channels.auditory_acoustic.as_slice(),
        channels.smell_chemistry.as_slice(),
        channels.tactile_contact.as_slice(),
    ] {
        let mean = values.iter().copied().sum::<f32>() / values.len() as f32;
        let maximum = values.iter().copied().fold(0.0, f32::max);
        encoded.extend([mean, maximum]);
    }
    encoded.extend([
        channels.pain_signal.raw(),
        channels.novelty_signal.raw(),
        (channels.nearby_affordances.raw().count_ones() as f32 / 10.0).min(1.0),
        patch.decision().confidence.raw(),
    ]);
    encoded.extend(pre_action.homeostasis().drives.to_array());
    encoded.extend(pre_action.homeostasis().hormones.to_array());
    let velocity = pre_action.body().velocity;
    encoded.extend([
        velocity.linear.x.clamp(-1.0, 1.0),
        velocity.linear.y.clamp(-1.0, 1.0),
        velocity.linear.z.clamp(-1.0, 1.0),
        velocity.angular.x.clamp(-1.0, 1.0),
        velocity.angular.y.clamp(-1.0, 1.0),
        velocity.angular.z.clamp(-1.0, 1.0),
    ]);
    for raw_kind in 0..9 {
        encoded.push(if patch.decision().selected_action.kind.raw() == raw_kind {
            1.0
        } else {
            0.0
        });
    }
    if let Some(candidate) = pre_action
        .perception()
        .candidates()
        .iter()
        .find(|candidate| candidate.action_id == patch.decision().selected_action.action_id)
    {
        encoded.extend(candidate.features.0);
    }
    encoded.truncate(max_feature_len);
    let features = encoded;
    validate_feature_vector(&features)?;
    Ok(features)
}

fn normalized_dot(query: &[f32], record: &[f32]) -> Result<f32, ScaffoldContractError> {
    validate_feature_vector(query)?;
    validate_feature_vector(record)?;
    let len = query.len().min(record.len());
    let mut dot = 0.0;
    let mut query_norm = 0.0;
    let mut record_norm = 0.0;
    for index in 0..len {
        dot += query[index] * record[index];
        query_norm += query[index] * query[index];
        record_norm += record[index] * record[index];
    }
    if query_norm == 0.0 || record_norm == 0.0 {
        return Ok(0.0);
    }
    let score = dot / (query_norm.sqrt() * record_norm.sqrt());
    crate::validate_finite(score)?;
    Ok(score.clamp(0.0, 1.0))
}

fn max_affordance(pre_action: &PreActionSnapshot) -> f32 {
    pre_action
        .sensory()
        .channels
        .visual_affordance
        .iter()
        .copied()
        .fold(0.0, f32::max)
}

fn social_biases(pre_action: &PreActionSnapshot) -> (f32, f32) {
    let mut trust = 0.0_f32;
    let mut fear = 0.0_f32;
    for agent in pre_action
        .sensory()
        .social_context
        .nearest_agents
        .iter()
        .flatten()
    {
        let weighted_affinity = agent.affinity.raw() * agent.proximity.raw();
        trust = trust.max(weighted_affinity.max(0.0));
        fear = fear.max((-weighted_affinity).max(0.0));
    }
    (trust.clamp(0.0, 1.0), fear.clamp(0.0, 1.0))
}

fn weighted_drive_delta(current: DriveDelta, next: DriveDelta, weight: f32) -> DriveDelta {
    DriveDelta {
        hunger: current.hunger + next.hunger * weight,
        fatigue: current.fatigue + next.fatigue * weight,
        fear: current.fear + next.fear * weight,
        pain: current.pain + next.pain * weight,
        loneliness: current.loneliness + next.loneliness * weight,
        curiosity: current.curiosity + next.curiosity * weight,
        brain_atp: current.brain_atp + next.brain_atp * weight,
        temperature_stress: current.temperature_stress + next.temperature_stress * weight,
        reproductive_drive: current.reproductive_drive + next.reproductive_drive * weight,
        extension: [
            current.extension[0] + next.extension[0] * weight,
            current.extension[1] + next.extension[1] * weight,
        ],
    }
}
