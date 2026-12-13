//! WGSL perception, recurrent, selection and eligibility dispatch with bounded readback.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU64,
    sync::{mpsc, Arc},
};

use alife_core::{
    ActionKind, BrainCapacityClass, BrainPhenotype, Confidence, LanguageTokenId,
    NeuralThrottleDecision, PerceptionFrame, SchemaVersions, SpeechActKind, SpeechMotorPayload,
    CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES,
};
use bytemuck::Zeroable;
use serde::{Deserialize, Serialize};

use crate::{
    phenotype_hash_from_gpu_words, split_u64x2, GpuActivityDispatchHeader, GpuBrainSlot,
    GpuCandidateMemoryRecord, GpuCandidateRecord, GpuClassBucketBuffers, GpuClosedLoopError,
    GpuCognitiveProjectionRecord, GpuEligibilityDiscardRecord, GpuFastPlasticityCommitRecord,
    GpuFixedClassArenaBuffers, GpuLearningHeader, GpuMemoryContextDispatchReceipt,
    GpuMemoryContextHeader, GpuMemoryContextUpload, GpuNeuralReceptorEffectsRecord,
    GpuOutcomeCreditRecord, GpuPendingEligibilityRecord, GpuPerceptionHeader, GpuPerceptionUpload,
    GpuSelectionRecord, GpuSpeechPayloadRecord, CLOSED_LOOP_ELIGIBILITY_WGSL,
    CLOSED_LOOP_MEMORY_CONTEXT_WGSL, GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
    GPU_FAST_PLASTICITY_COMMIT_BYTES, GPU_FAST_PLASTICITY_COMMIT_WORDS, GPU_LEARNING_HEADER_WORDS,
    GPU_OUTCOME_CREDIT_WORDS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchLifecycleStage {
    Built,
    EncodeRecorded,
    RecurrentRecorded,
    SelectionRecorded,
    EligibilityRecorded,
}

pub(crate) struct GpuTimedFastPlasticityResult {
    pub records: Vec<GpuFastPlasticityCommitRecord>,
    pub timestamp_delta_ticks: u64,
}

pub(crate) struct GpuTimestampQueryResources<'a> {
    query_set: &'a wgpu::QuerySet,
    resolve_buffer: &'a wgpu::Buffer,
    readback_buffer: &'a wgpu::Buffer,
}

impl<'a> GpuTimestampQueryResources<'a> {
    pub(crate) const fn new(
        query_set: &'a wgpu::QuerySet,
        resolve_buffer: &'a wgpu::Buffer,
        readback_buffer: &'a wgpu::Buffer,
    ) -> Self {
        Self {
            query_set,
            resolve_buffer,
            readback_buffer,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingBatchAuthority {
    nonce: u64,
    stage: BatchLifecycleStage,
}

#[derive(Debug, Default)]
struct BatchAuthority {
    active_sides: BTreeMap<(u32, u32), u32>,
    pending: Option<PendingBatchAuthority>,
    poisoned_nonce: Option<u64>,
}

impl BatchAuthority {
    fn begin(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        self.ensure_healthy()?;
        if self.pending.is_some() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.pending = Some(PendingBatchAuthority {
            nonce,
            stage: BatchLifecycleStage::Built,
        });
        Ok(())
    }

    fn record_encode(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::Built {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        pending.stage = BatchLifecycleStage::EncodeRecorded;
        Ok(())
    }

    fn record_recurrent(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::EncodeRecorded {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        pending.stage = BatchLifecycleStage::RecurrentRecorded;
        Ok(())
    }

    fn recording_failed(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        pending.stage = BatchLifecycleStage::Built;
        Ok(())
    }

    fn submission_indeterminate(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if !matches!(
            pending.stage,
            BatchLifecycleStage::RecurrentRecorded
                | BatchLifecycleStage::SelectionRecorded
                | BatchLifecycleStage::EligibilityRecorded
        ) {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.poisoned_nonce = Some(nonce);
        Ok(())
    }

    fn abandon_unsubmitted(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::Built {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.pending = None;
        Ok(())
    }

    fn submission_succeeded(
        &mut self,
        nonce: u64,
        final_sides: &[(u32, u32, u32)],
    ) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::EligibilityRecorded {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        for &(slot, generation, side) in final_sides {
            self.active_sides.insert((slot, generation), side);
        }
        self.pending = None;
        Ok(())
    }

    fn prevalidate_submission_succeeded(&self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        self.require_stage(nonce, BatchLifecycleStage::EligibilityRecorded)
    }

    fn record_selection(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::RecurrentRecorded {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        pending.stage = BatchLifecycleStage::SelectionRecorded;
        Ok(())
    }

    fn record_eligibility(&mut self, nonce: u64) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::SelectionRecorded {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        pending.stage = BatchLifecycleStage::EligibilityRecorded;
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    fn recurrent_diagnostic_succeeded(
        &mut self,
        nonce: u64,
        final_sides: &[(u32, u32, u32)],
    ) -> Result<(), GpuClosedLoopError> {
        let pending = self.pending_mut(nonce)?;
        if pending.stage != BatchLifecycleStage::RecurrentRecorded {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        for &(slot, generation, side) in final_sides {
            self.active_sides.insert((slot, generation), side);
        }
        self.pending = None;
        Ok(())
    }

    fn pending_mut(
        &mut self,
        nonce: u64,
    ) -> Result<&mut PendingBatchAuthority, GpuClosedLoopError> {
        self.ensure_healthy()?;
        self.pending
            .as_mut()
            .filter(|pending| pending.nonce == nonce)
            .ok_or(GpuClosedLoopError::StaleOrForeignHandle)
    }

    fn require_stage(
        &self,
        nonce: u64,
        stage: BatchLifecycleStage,
    ) -> Result<(), GpuClosedLoopError> {
        self.ensure_healthy()?;
        if self.pending == Some(PendingBatchAuthority { nonce, stage }) {
            Ok(())
        } else {
            Err(GpuClosedLoopError::MalformedUpload)
        }
    }

    fn ensure_healthy(&self) -> Result<(), GpuClosedLoopError> {
        if self.poisoned_nonce.is_some() {
            Err(GpuClosedLoopError::SubmissionFailed)
        } else {
            Ok(())
        }
    }

    fn retire_active_side(&mut self, slot: u32, generation: u32) -> Result<(), GpuClosedLoopError> {
        self.ensure_healthy()?;
        if self.pending.is_some() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.active_sides.remove(&(slot, generation));
        Ok(())
    }
}

pub const GPU_PERCEPTION_DISPATCH_ROW_WORDS: usize = 272;
pub const GPU_ACTIVE_DISPATCH_ROW_WORDS: usize = GPU_PERCEPTION_DISPATCH_ROW_WORDS
    + GPU_LEARNING_HEADER_WORDS
    + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS
    + crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS;
pub const GPU_ACTIVE_SIDE_DIAGNOSTIC_LANE: u32 = 3;
const GPU_PERCEPTION_HEADER_WORDS: usize = 16;
pub(crate) const GPU_SELECTOR_DIAGNOSTIC_RECORD_WORDS: usize = 29;
const GPU_SELECTOR_DIAGNOSTIC_REQUEST_WORDS: usize = 3;
const GPU_SELECTOR_DIAGNOSTIC_MAX_REQUESTED_CANDIDATES: usize = 8;
const GPU_CANDIDATE_RECORD_WORDS: usize = 8;
const WORKGROUP_SIZE: u32 = 64;
const GPU_REQUIRED_MAX_BUFFER_WORDS: usize = 268_435_456 / 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuSelectorDiagnosticFailureClass {
    CapacityExceeded,
    ArithmeticOverflow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuDecodeMappedRecordsSubstage {
    AuthorityPoisoned,
    CompactWordCount,
    SelectionValidation,
    SpeechValidation,
    FactorizedValidation,
    PendingEligibility,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuSelectionValidationField {
    RecordCount,
    Slot,
    SlotGeneration,
    DispatchGenerationNonZero,
    DispatchGeneration,
    ActiveActivationSide,
    ActiveTilesNonZero,
    ActiveSynapsesNonZero,
    DendriticGatedBranches,
    Status,
    CandidateIndex,
    LogitFinite,
    CandidateRecord,
    ConfidenceQ16,
    EmptyCandidateIndex,
    EmptyLogitBits,
    EmptyConfidenceQ16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSelectionValidationFailure {
    pub field: GpuSelectionValidationField,
    pub expected: u64,
    pub actual: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuDecodeMappedRecordsDiagnostic {
    pub(crate) substage: Option<GpuDecodeMappedRecordsSubstage>,
    pub(crate) expected_words: Option<usize>,
    pub(crate) actual_words: Option<usize>,
    pub(crate) selection_failure: Option<GpuSelectionValidationFailure>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuSelectorDiagnosticErrorReceipt {
    pub class: GpuSelectorDiagnosticFailureClass,
    pub class_id: u16,
    pub chunk_index: usize,
    pub row: usize,
    pub base_words: usize,
    pub candidate_count: u32,
    pub decoder_synapse_count: u32,
    pub record_words: usize,
    pub detail_words: u128,
    pub frame_payload_capacity_words: usize,
}

impl std::fmt::Display for GpuSelectorDiagnosticErrorReceipt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "selector diagnostic {:?}: class_id={} chunk_index={} row={} base_words={} candidate_count={} decoder_synapse_count={} record_words={} detail_words={} frame_payload_capacity_words={}",
            self.class,
            self.class_id,
            self.chunk_index,
            self.row,
            self.base_words,
            self.candidate_count,
            self.decoder_synapse_count,
            self.record_words,
            self.detail_words,
            self.frame_payload_capacity_words,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuSelectorDiagnosticEnableError {
    Contract(GpuClosedLoopError),
    Receipt(GpuSelectorDiagnosticErrorReceipt),
}

impl GpuSelectorDiagnosticEnableError {
    pub(crate) const fn receipt(self) -> Option<GpuSelectorDiagnosticErrorReceipt> {
        match self {
            Self::Contract(_) => None,
            Self::Receipt(receipt) => Some(receipt),
        }
    }

    pub(crate) const fn gpu_error(self) -> GpuClosedLoopError {
        match self {
            Self::Contract(error) => error,
            Self::Receipt(receipt) => match receipt.class {
                GpuSelectorDiagnosticFailureClass::CapacityExceeded => {
                    GpuClosedLoopError::CapacityExceeded
                }
                GpuSelectorDiagnosticFailureClass::ArithmeticOverflow => {
                    GpuClosedLoopError::ArithmeticOverflow
                }
            },
        }
    }
}

impl From<GpuClosedLoopError> for GpuSelectorDiagnosticEnableError {
    fn from(error: GpuClosedLoopError) -> Self {
        Self::Contract(error)
    }
}

#[allow(clippy::too_many_arguments)]
fn selector_diagnostic_detail_plan(
    class_id: u16,
    chunk_index: usize,
    row: usize,
    base_words: usize,
    candidate_count: u32,
    decoder_synapse_count: u32,
    detail_words: u128,
    frame_payload_capacity_words: usize,
) -> Result<(usize, u32, usize), GpuSelectorDiagnosticErrorReceipt> {
    let receipt = |class| GpuSelectorDiagnosticErrorReceipt {
        class,
        class_id,
        chunk_index,
        row,
        base_words,
        candidate_count,
        decoder_synapse_count,
        record_words: GPU_SELECTOR_DIAGNOSTIC_RECORD_WORDS,
        detail_words,
        frame_payload_capacity_words,
    };
    let detail_words_usize = usize::try_from(detail_words)
        .map_err(|_| receipt(GpuSelectorDiagnosticFailureClass::ArithmeticOverflow))?;
    if base_words == 0
        || base_words.checked_add(detail_words_usize).is_none()
        || base_words + detail_words_usize > frame_payload_capacity_words
    {
        return Err(receipt(GpuSelectorDiagnosticFailureClass::CapacityExceeded));
    }
    let base_words_u32 = u32::try_from(base_words)
        .map_err(|_| receipt(GpuSelectorDiagnosticFailureClass::ArithmeticOverflow))?;
    let header_reserved_index = row
        .checked_mul(GPU_ACTIVE_DISPATCH_ROW_WORDS)
        .and_then(|index| index.checked_add(15))
        .ok_or_else(|| receipt(GpuSelectorDiagnosticFailureClass::ArithmeticOverflow))?;
    Ok((detail_words_usize, base_words_u32, header_reserved_index))
}

fn selector_diagnostic_sparse_block(
    family_synapse_counts: &[u32],
    requested_candidate_indices: &[u16],
) -> Result<Vec<u32>, GpuClosedLoopError> {
    if requested_candidate_indices.is_empty()
        || requested_candidate_indices.len() > GPU_SELECTOR_DIAGNOSTIC_MAX_REQUESTED_CANDIDATES
        || requested_candidate_indices
            .windows(2)
            .any(|window| window[0] >= window[1])
    {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    let control_words = 1_usize
        .checked_add(
            requested_candidate_indices
                .len()
                .checked_mul(GPU_SELECTOR_DIAGNOSTIC_REQUEST_WORDS)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
        )
        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
    let mut block = Vec::with_capacity(control_words);
    block.push(
        u32::try_from(requested_candidate_indices.len())
            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?,
    );
    let mut detail_offset = control_words;
    for &candidate_index in requested_candidate_indices {
        let synapse_count = *family_synapse_counts
            .get(usize::from(candidate_index))
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        if synapse_count == 0 {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        block.push(u32::from(candidate_index));
        block.push(
            u32::try_from(detail_offset).map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?,
        );
        block.push(synapse_count);
        detail_offset = detail_offset
            .checked_add(
                usize::try_from(synapse_count)
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                    .checked_mul(GPU_SELECTOR_DIAGNOSTIC_RECORD_WORDS)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
            )
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
    }
    block.resize(detail_offset, u32::MAX);
    Ok(block)
}

pub const CLOSED_LOOP_ENCODE_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_activity_validation.wgsl"),
    include_str!("../shaders/closed_loop_encode.wgsl")
);
pub const CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_activity_validation.wgsl"),
    include_str!("../shaders/closed_loop_clear_diagnostics.wgsl")
);
pub const CLOSED_LOOP_RECURRENT_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_activity_validation.wgsl"),
    include_str!("../shaders/closed_loop_recurrent.wgsl")
);
pub const CLOSED_LOOP_DECODE_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_activity_validation.wgsl"),
    include_str!("../shaders/closed_loop_decode.wgsl")
);
pub const CLOSED_LOOP_PLASTICITY_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_plasticity.wgsl")
);
pub const CLOSED_LOOP_CONSOLIDATE_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_consolidate.wgsl")
);
pub const CLOSED_LOOP_REPLAY_LEARNING_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_replay_learning.wgsl")
);

pub(crate) struct GpuFastPlasticityBatchEntry<'a> {
    pub developmental_plasticity: &'a crate::GpuDevelopmentalPlasticity,
    pub slot: &'a GpuBrainSlot,
    pub pending: &'a GpuPendingEligibilityRecord,
    pub outcome: GpuOutcomeCreditRecord,
    pub active_weight_generation: u64,
    pub replay_generation: u64,
    pub transaction_generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuFastPlasticityMalformedField {
    BrainSlotIndex,
    DuplicateSlotGeneration,
    PendingSlot,
    PendingSlotGeneration,
    RecordSchemaVersion,
    SelectionOffset,
    SynapseCountNonZero,
    RecurrentSynapseCountNonZero,
    RecurrentSynapseCountLessThanTotal,
    OutcomeSchemaVersion,
    OutcomeActiveActivationSideRange,
    OutcomeActiveActivationSide,
    OutcomeOrganismId,
    OutcomePhenotypeHash,
    OutcomeDispatchGeneration,
    OutcomeOriginatingTick,
    OutcomeFrameDigest,
    OutcomeCandidateAndFamily,
    OutcomeActionId,
    OutcomeCandidateFeatureDigest,
    PendingSchemaVersion,
    StagingEligibilityGeneration,
    ActiveWeightGenerationNonZero,
    ReplayGenerationNonZero,
    TransactionGenerationNonZero,
    ReplaySpanEndAtLeastStart,
    ReplaySpanNonZero,
    ReplaySpanMultipleOfFour,
    CommitRecordWordCount,
    CommitSchemaVersion,
    CommitSlot,
    CommitSlotGeneration,
    CommitStatus,
    CommitGuardRejected,
    CommitInputFastGeneration,
    CommitOutputFastGeneration,
    CommitOutputEligibilityGeneration,
    CommitReplayGeneration,
    CommitTransactionGeneration,
    CommitFastWeightsChangedRange,
    CommitMaxAbsDeltaFinite,
    CommitMaxAbsDeltaNonNegative,
    CommitZeroChangeDelta,
    CommitPositiveChangeDelta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuFastPlasticityMalformedReceipt {
    pub field: GpuFastPlasticityMalformedField,
    pub expected: [u64; 4],
    pub actual: [u64; 4],
}

impl GpuFastPlasticityMalformedReceipt {
    const fn scalar(field: GpuFastPlasticityMalformedField, expected: u64, actual: u64) -> Self {
        Self {
            field,
            expected: [expected, 0, 0, 0],
            actual: [actual, 0, 0, 0],
        }
    }

    fn words(field: GpuFastPlasticityMalformedField, expected: &[u32], actual: &[u32]) -> Self {
        fn pack(words: &[u32]) -> [u64; 4] {
            let mut packed = [0_u64; 4];
            for (index, pair) in words.chunks(2).take(4).enumerate() {
                packed[index] =
                    u64::from(pair[0]) | (pair.get(1).copied().map(u64::from).unwrap_or(0) << 32);
            }
            packed
        }
        Self {
            field,
            expected: pack(expected),
            actual: pack(actual),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GpuActiveBatchEntry<'a> {
    frame: &'a PerceptionFrame,
    slot: &'a GpuBrainSlot,
    phenotype: &'a BrainPhenotype,
    activity: &'a NeuralThrottleDecision,
    memory_upload: Option<&'a GpuMemoryContextUpload>,
    active_eligibility_generation: u64,
}

impl<'a> GpuActiveBatchEntry<'a> {
    pub const fn new(
        frame: &'a PerceptionFrame,
        slot: &'a GpuBrainSlot,
        phenotype: &'a BrainPhenotype,
        activity: &'a NeuralThrottleDecision,
    ) -> Self {
        Self {
            frame,
            slot,
            phenotype,
            activity,
            memory_upload: None,
            active_eligibility_generation: 1,
        }
    }

    pub const fn with_memory(
        frame: &'a PerceptionFrame,
        slot: &'a GpuBrainSlot,
        phenotype: &'a BrainPhenotype,
        activity: &'a NeuralThrottleDecision,
        memory_upload: &'a GpuMemoryContextUpload,
    ) -> Self {
        Self {
            frame,
            slot,
            phenotype,
            activity,
            memory_upload: Some(memory_upload),
            active_eligibility_generation: 1,
        }
    }

    pub(crate) const fn with_eligibility_generation(mut self, generation: u64) -> Self {
        self.active_eligibility_generation = generation;
        self
    }
}

#[derive(Debug, Default)]
struct DispatchValidationCache(std::sync::atomic::AtomicU32);

impl Clone for DispatchValidationCache {
    fn clone(&self) -> Self {
        Self(std::sync::atomic::AtomicU32::new(0))
    }
}

impl PartialEq for DispatchValidationCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for DispatchValidationCache {}

impl DispatchValidationCache {
    fn is_validated(&self, max_neurons: u32) -> bool {
        max_neurons != 0 && self.0.load(std::sync::atomic::Ordering::Relaxed) == max_neurons
    }

    fn mark_validated(&self, max_neurons: u32) {
        self.0
            .store(max_neurons, std::sync::atomic::Ordering::Relaxed);
    }

    fn invalidate(&self) {
        self.0.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuActiveBatchUpload {
    joint_motor_modes: Vec<u32>,
    headers: Vec<GpuPerceptionHeader>,
    learning_headers: Vec<GpuLearningHeader>,
    activity_headers: Vec<GpuActivityDispatchHeader>,
    pending_templates: Vec<GpuPendingEligibilityRecord>,
    candidate_exploration_identities: Vec<Vec<[u32; crate::GAME_EXPLORATION_IDENTITY_WORDS]>>,
    frame_payload_row_ends: Vec<usize>,
    dispatch_header_words: Vec<u32>,
    frame_payload_words: Vec<u32>,
    bucket_ownership_token: u64,
    authority_nonce: u64,
    selection_offsets: Vec<u32>,
    speech_payload_offsets: Vec<u32>,
    candidate_logit_offsets: Vec<u32>,
    selector_diagnostic_offsets: Vec<u32>,
    selector_diagnostic_word_counts: Vec<u32>,
    selector_diagnostic_requests: Vec<Vec<u16>>,
    selector_diagnostic_family_synapse_counts: Vec<Vec<u32>>,
    memory_context_bindings: Vec<Option<GpuMemoryContextDispatchReceipt>>,
    object_input_counts: Vec<u32>,
    validated_dispatch_max_neurons: DispatchValidationCache,
}

impl GpuActiveBatchUpload {
    #[cfg(feature = "training-rollout")]
    pub(crate) fn enable_training_sampling(
        &mut self,
        configs: &[crate::GpuTrainingSamplingConfig],
        capacity: usize,
    ) -> Result<(), GpuClosedLoopError> {
        if configs.len() != self.headers.len()
            || self
                .frame_payload_words
                .len()
                .checked_add(configs.len() * 11)
                .is_none_or(|n| n > capacity || n >= 0x8000_0000)
            || self
                .headers
                .iter()
                .zip(&self.joint_motor_modes)
                .any(|(h, mode)| {
                    h.reserved != 0
                        || h.candidate_count == 0
                        || h.candidate_count > 32
                        || *mode == 0
                })
            || configs.iter().any(|config| config.validate().is_err())
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        for (row, config) in configs.iter().enumerate() {
            let offset = self.frame_payload_words.len() as u32;
            self.frame_payload_words.extend([
                config.seed,
                config.counter,
                config.temperature.to_bits(),
                u32::from(config.demonstrator.is_some()),
                config
                    .demonstrator
                    .map_or(u32::MAX, |action| u32::from(action.representative_index)),
            ]);
            self.frame_payload_words.extend(
                config
                    .demonstrator
                    .map_or([u16::MAX; 6], |action| action.motor_indices)
                    .map(|index| {
                        if index == u16::MAX {
                            u32::MAX
                        } else {
                            u32::from(index)
                        }
                    }),
            );
            self.selector_diagnostic_offsets[row] =
                self.learning_headers[row].decoder_learning_input_offset;
            self.selector_diagnostic_word_counts[row] =
                self.headers[row].candidate_count * self.learning_headers[row].decoder_input_stride;
            self.headers[row].reserved = offset | crate::training_rollout::TRAINING_PAYLOAD_TAG;
            self.dispatch_header_words[row * GPU_ACTIVE_DISPATCH_ROW_WORDS + 15] =
                self.headers[row].reserved;
        }
        self.validated_dispatch_max_neurons.invalidate();
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn try_from_views(
        entries: &[GpuActiveBatchEntry<'_>],
        frame_base_words: u32,
        bucket_ownership_token: u64,
        active_sides: &BTreeMap<(u32, u32), u32>,
        dispatch_capacity_words: usize,
        frame_payload_capacity_words: usize,
        dispatch_generation: NonZeroU64,
        authority_nonce: u64,
    ) -> Result<Self, GpuClosedLoopError> {
        if entries.is_empty() {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let dispatch_words = entries
            .len()
            .checked_mul(GPU_ACTIVE_DISPATCH_ROW_WORDS)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if dispatch_words > GPU_REQUIRED_MAX_BUFFER_WORDS
            || dispatch_words > dispatch_capacity_words
            || frame_base_words as usize > GPU_REQUIRED_MAX_BUFFER_WORDS
            || frame_base_words as usize > frame_payload_capacity_words
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let mut dispatch_header_words = vec![0_u32; dispatch_words];
        let mut frame_payload_words = Vec::with_capacity(
            (frame_base_words as usize)
                .saturating_add(entries.len().saturating_mul(2560))
                .min(frame_payload_capacity_words),
        );
        frame_payload_words.resize(frame_base_words as usize, 0);
        let mut frame_payload_row_ends = Vec::with_capacity(entries.len());
        let mut headers = Vec::with_capacity(entries.len());
        let mut learning_headers = Vec::with_capacity(entries.len());
        let mut activity_headers = Vec::with_capacity(entries.len());
        let mut pending_templates = Vec::with_capacity(entries.len());
        let mut candidate_exploration_identities = Vec::with_capacity(entries.len());
        let mut memory_context_bindings = Vec::with_capacity(entries.len());
        let mut seen_slots = BTreeSet::new();
        let class_id = entries[0].slot.record().class_id;

        for (row, entry) in entries.iter().enumerate() {
            if entry.slot.record().class_id != class_id
                || entry.slot.record().slot_generation == 0
                || !seen_slots.insert(entry.slot.brain_slot_index())
            {
                return Err(GpuClosedLoopError::StaleOrForeignHandle);
            }
            if entry.frame.candidates().len() > MAX_ACTION_CANDIDATES {
                return Err(GpuClosedLoopError::CapacityExceeded);
            }
            let mut upload = GpuPerceptionUpload::try_from_frame(
                entry.frame,
                entry.slot,
                active_sides
                    .get(&(
                        entry.slot.brain_slot_index(),
                        entry.slot.record().slot_generation,
                    ))
                    .copied()
                    .unwrap_or(0),
            )?;
            let row_base = row
                .checked_mul(GPU_ACTIVE_DISPATCH_ROW_WORDS)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let row_base_u32 =
                u32::try_from(row_base).map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
            let payload_base = u32::try_from(frame_payload_words.len())
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
            upload.rebase(row_base_u32, payload_base)?;
            // Keep caller-input rejection at its original boundary (before
            // payload capacity errors). Validate the borrowed memory upload in
            // place instead of cloning its candidate/cognitive record buffers.
            if let Some(memory) = entry.memory_upload {
                memory.validate_borrowed_for_batch(entry.frame, entry.slot)?;
            }
            let memory_upload = entry.memory_upload;

            let candidate_words = upload
                .candidates
                .len()
                .checked_mul(GPU_CANDIDATE_RECORD_WORDS)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let used_words = GPU_PERCEPTION_HEADER_WORDS
                .checked_add(candidate_words)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if used_words > GPU_PERCEPTION_DISPATCH_ROW_WORDS {
                return Err(GpuClosedLoopError::CapacityExceeded);
            }
            dispatch_header_words[row_base..row_base + GPU_PERCEPTION_HEADER_WORDS]
                .copy_from_slice(upload.header.words());
            for (candidate_index, candidate) in upload.candidates.iter().enumerate() {
                let start = row_base
                    + GPU_PERCEPTION_HEADER_WORDS
                    + candidate_index * GPU_CANDIDATE_RECORD_WORDS;
                dispatch_header_words[start..start + GPU_CANDIDATE_RECORD_WORDS]
                    .copy_from_slice(candidate.words());
            }
            let candidate_digest_words = upload
                .candidates
                .len()
                .checked_mul(4)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let memory_record_words = memory_upload
                .as_ref()
                .map(|memory| {
                    memory
                        .records
                        .len()
                        .checked_mul(crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)
                })
                .transpose()?
                .unwrap_or(0);
            let neural_receptor_effects_words = if memory_upload.is_some() {
                crate::GPU_NEURAL_RECEPTOR_EFFECTS_WORDS
            } else {
                0
            };
            let blockage_words = memory_upload
                .as_ref()
                .map_or(0, |memory| memory.blockage_support.len());
            let cognitive_record_words = memory_upload
                .as_ref()
                .map(|memory| {
                    memory
                        .cognitive_records
                        .len()
                        .checked_mul(crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)
                })
                .transpose()?
                .unwrap_or(0);
            let exploration_identity_words = upload
                .candidates
                .len()
                .checked_mul(crate::GAME_EXPLORATION_IDENTITY_WORDS)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let payload_end = frame_payload_words
                .len()
                .checked_add(upload.frame_payload_words.len())
                .and_then(|value| value.checked_add(candidate_digest_words))
                .and_then(|value| value.checked_add(crate::GPU_PENDING_ELIGIBILITY_WORDS))
                .and_then(|value| value.checked_add(exploration_identity_words))
                .and_then(|value| value.checked_add(memory_record_words))
                .and_then(|value| value.checked_add(cognitive_record_words))
                .and_then(|value| value.checked_add(neural_receptor_effects_words))
                .and_then(|value| value.checked_add(blockage_words))
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if payload_end > GPU_REQUIRED_MAX_BUFFER_WORDS
                || payload_end > frame_payload_capacity_words
            {
                return Err(GpuClosedLoopError::CapacityExceeded);
            }
            // Preserve candidate-feature/digest adjacency for eligibility.
            // Private input banks follow the digests, before pending metadata.
            let object_words = if entry.frame.sensor_profile()
                == alife_core::SensorProfile::GroundedTerrainObjectPortsV2
            {
                alife_core::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES
            } else {
                0
            };
            let context_start = upload
                .frame_payload_words
                .len()
                .checked_sub(256 + object_words)
                .ok_or(GpuClosedLoopError::MalformedUpload)?;
            frame_payload_words.extend_from_slice(&upload.frame_payload_words[..context_start]);
            let decoder_learning_input_offset = upload
                .candidates
                .first()
                .map(|candidate| candidate.feature_offset)
                .ok_or(GpuClosedLoopError::MalformedUpload)?;
            let decoder_input_stride = entry.slot.decoder_input_stride();
            let expected_digest_base = decoder_learning_input_offset
                .checked_add(
                    u32::try_from(upload.candidates.len())
                        .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                        .checked_mul(decoder_input_stride)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
                )
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if usize::try_from(expected_digest_base)
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                != frame_payload_words.len()
            {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
            if let Some(digests) = memory_upload
                .as_ref()
                .map(|memory| &*memory.candidate_feature_digests)
                .filter(|digests| digests.len() == entry.frame.candidates().len())
            {
                for digest in digests {
                    frame_payload_words.extend_from_slice(&split_u64x2(digest.0));
                }
            } else {
                for candidate in entry.frame.candidates() {
                    let digest = candidate
                        .feature_digest()
                        .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
                    frame_payload_words.extend_from_slice(&split_u64x2(digest.0));
                }
            }
            frame_payload_words.extend_from_slice(&upload.frame_payload_words[context_start..]);
            upload.header.microstep_count = u32::from(entry.activity.microsteps);
            let pending_template_offset = u32::try_from(frame_payload_words.len())
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
            let final_side =
                upload.header.active_activation_side ^ (upload.header.microstep_count & 1);
            let active_activation_side =
                u8::try_from(final_side).map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            let staging_eligibility_generation = entry
                .active_eligibility_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let pending_template = GpuPendingEligibilityRecord::template(
                entry.slot.record().slot,
                entry.slot.record().slot_generation,
                active_activation_side,
                phenotype_hash_from_gpu_words(entry.slot.identity().phenotype_hash),
                entry.frame.organism_id(),
                dispatch_generation.get(),
                entry.frame.tick(),
                entry.frame.frame_digest(),
                entry.active_eligibility_generation,
                staging_eligibility_generation,
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            frame_payload_words.extend_from_slice(pending_template.words());
            // Stable primitive/target identity is unscored metadata. It is
            // independent of candidate enumeration, observation slots and GPU packing.
            let identities = if let Some(precomputed) = memory_upload
                .as_ref()
                .map(|memory| &*memory.candidate_exploration_identities)
                .filter(|ids| ids.len() == entry.frame.candidates().len())
            {
                precomputed.to_vec()
            } else {
                entry
                    .frame
                    .candidates()
                    .iter()
                    .map(crate::game_candidate_exploration_identity)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| GpuClosedLoopError::MalformedUpload)?
            };
            for identity in &identities {
                frame_payload_words.extend_from_slice(identity);
            }
            candidate_exploration_identities.push(identities);
            let (memory_header, memory_binding) = if let Some(memory) = memory_upload {
                let memory_context_offset = u32::try_from(frame_payload_words.len())
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                let cognitive_projection_offset = memory_context_offset
                    .checked_add(
                        u32::try_from(memory_record_words)
                            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?,
                    )
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                let neural_receptor_effects_offset = cognitive_projection_offset
                    .checked_add(
                        u32::try_from(cognitive_record_words)
                            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?,
                    )
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                let (header, receipt) = memory.rebased_header_and_receipt(
                    upload.frame_binding,
                    memory_context_offset,
                    upload.header.candidate_offset,
                    decoder_learning_input_offset,
                    neural_receptor_effects_offset,
                )?;
                for record in &memory.records {
                    frame_payload_words.extend_from_slice(record.words());
                }
                for record in &memory.cognitive_records {
                    frame_payload_words.extend_from_slice(record.words());
                }
                let receptor_record = GpuNeuralReceptorEffectsRecord::try_from_effects(
                    memory
                        .neural_receptor_effects
                        .ok_or(GpuClosedLoopError::MalformedUpload)?,
                )?;
                frame_payload_words.extend_from_slice(receptor_record.words());
                frame_payload_words.extend(memory.blockage_support.iter().map(|p| p.to_bits()));
                (Some(header), Some(receipt))
            } else {
                (None, None)
            };
            if frame_payload_words.len() != payload_end {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
            upload.header.dispatch_generation_lo = dispatch_generation.get() as u32;
            upload.header.dispatch_generation_hi = (dispatch_generation.get() >> 32) as u32;
            let capacity = BrainCapacityClass::supported_for_id(entry.phenotype.brain_class_id())
                .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            if entry.activity.organism_id_raw != entry.frame.organism_id().raw()
                || entry.activity.tick != entry.frame.tick().0
                || entry.activity.dispatch_generation != dispatch_generation.get()
                || entry.activity.frame_digest != entry.frame.frame_digest().0
                || phenotype_hash_from_gpu_words(entry.slot.identity().phenotype_hash)
                    != entry.phenotype.phenotype_hash()
            {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
            let activity_header = GpuActivityDispatchHeader::try_from_decision(
                entry.activity,
                entry.phenotype,
                capacity.execution(),
                entry.slot,
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            dispatch_header_words[row_base..row_base + GPU_PERCEPTION_HEADER_WORDS]
                .copy_from_slice(upload.header.words());
            let decoder_synapse_count = entry
                .slot
                .record()
                .synapse_count
                .checked_sub(entry.slot.record().recurrent_synapse_count)
                .ok_or(GpuClosedLoopError::MalformedUpload)?;
            let scheduled_work = crate::derive_executed_work(
                entry.phenotype,
                entry.activity.microsteps,
                &entry.activity.enabled_route_ids,
                upload.header.candidate_count,
                memory_header
                    .as_ref()
                    .map_or(0, |header| header.candidate_count),
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            let scheduled_tile_visits = u32::try_from(scheduled_work.tile_visits)
                .map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
            let scheduled_synapse_ops = u32::try_from(scheduled_work.synapse_ops)
                .map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
            let learning_header = GpuLearningHeader {
                schema_version: u32::from(SchemaVersions::CURRENT.learning.raw()),
                class_id: entry.slot.record().class_id,
                slot: entry.slot.record().slot,
                slot_generation: entry.slot.record().slot_generation,
                brain_slot_index: entry.slot.brain_slot_index(),
                active_activation_side: final_side,
                dispatch_generation_lo: dispatch_generation.get() as u32,
                dispatch_generation_hi: (dispatch_generation.get() >> 32) as u32,
                candidate_count: upload.header.candidate_count,
                candidate_offset: upload.header.candidate_offset,
                decoder_learning_input_offset,
                selection_offset: entry.slot.record().selection_offset,
                outcome_offset: pending_template_offset,
                recurrent_synapse_count: entry.slot.record().recurrent_synapse_count,
                decoder_synapse_count,
                decoder_input_stride,
                pending_eligibility_offset: entry
                    .slot
                    .word_ranges()
                    .pending_eligibility_words
                    .start,
                scheduled_tile_visits,
                scheduled_synapse_ops,
                scheduled_work_checksum: activity_header
                    .scheduled_work_checksum(scheduled_tile_visits, scheduled_synapse_ops),
            };
            let learning_start = row_base + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
            dispatch_header_words[learning_start..learning_start + GPU_LEARNING_HEADER_WORDS]
                .copy_from_slice(learning_header.words());
            if let Some(header) = &memory_header {
                let memory_start = learning_start + GPU_LEARNING_HEADER_WORDS;
                dispatch_header_words
                    [memory_start..memory_start + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS]
                    .copy_from_slice(header.words());
            }
            let activity_start =
                learning_start + GPU_LEARNING_HEADER_WORDS + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS;
            dispatch_header_words
                [activity_start..activity_start + crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS]
                .copy_from_slice(activity_header.words());
            frame_payload_row_ends.push(payload_end);
            headers.push(upload.header);
            learning_headers.push(learning_header);
            activity_headers.push(activity_header);
            pending_templates.push(pending_template);
            memory_context_bindings.push(memory_binding);
        }

        let selector_diagnostic_family_synapse_counts = entries
            .iter()
            .map(|entry| {
                entry
                    .frame
                    .candidates()
                    .iter()
                    .map(|candidate| {
                        entry
                            .phenotype
                            .candidate_decoder()
                            .families()
                            .iter()
                            .find(|family| family.family() == candidate.family)
                            .map(|family| family.decoder_synapse_count())
                            .ok_or(GpuClosedLoopError::MalformedUpload)
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            headers,
            joint_motor_modes: entries
                .iter()
                .map(|entry| entry.slot.record().reserved[0])
                .collect(),
            learning_headers,
            activity_headers,
            pending_templates,
            candidate_exploration_identities,
            frame_payload_row_ends,
            dispatch_header_words,
            frame_payload_words,
            bucket_ownership_token,
            authority_nonce,
            selection_offsets: entries
                .iter()
                .map(|entry| entry.slot.record().selection_offset)
                .collect(),
            speech_payload_offsets: entries
                .iter()
                .map(|entry| entry.slot.word_ranges().speech_payload_words.start)
                .collect(),
            candidate_logit_offsets: entries
                .iter()
                .map(|entry| entry.slot.record().candidate_logit_offset)
                .collect(),
            selector_diagnostic_offsets: vec![0; entries.len()],
            selector_diagnostic_word_counts: vec![0; entries.len()],
            selector_diagnostic_requests: vec![Vec::new(); entries.len()],
            selector_diagnostic_family_synapse_counts,
            memory_context_bindings,
            object_input_counts: entries
                .iter()
                .map(|entry| {
                    if entry.frame.sensor_profile()
                        == alife_core::SensorProfile::GroundedTerrainObjectPortsV2
                    {
                        alife_core::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES as u32
                    } else {
                        0
                    }
                })
                .collect(),
            validated_dispatch_max_neurons: DispatchValidationCache::default(),
        })
    }

    pub fn row_count(&self) -> usize {
        self.headers.len()
    }
    pub fn headers(&self) -> &[GpuPerceptionHeader] {
        &self.headers
    }
    pub fn learning_headers(&self) -> &[GpuLearningHeader] {
        &self.learning_headers
    }
    pub fn activity_headers(&self) -> &[GpuActivityDispatchHeader] {
        &self.activity_headers
    }
    pub fn dispatch_header_words(&self) -> &[u32] {
        &self.dispatch_header_words
    }
    pub fn frame_payload_words(&self) -> &[u32] {
        &self.frame_payload_words
    }
    pub fn memory_context_bindings(&self) -> &[Option<GpuMemoryContextDispatchReceipt>] {
        &self.memory_context_bindings
    }

    pub(crate) fn selector_diagnostic_bytes(&self) -> Result<u64, GpuClosedLoopError> {
        let logit_words = self
            .headers
            .iter()
            .try_fold(0_u64, |words, header| {
                words.checked_add(u64::from(header.candidate_count))
            })
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let detail_words = self
            .selector_diagnostic_word_counts
            .iter()
            .try_fold(0_u64, |words, row_words| {
                words.checked_add(u64::from(*row_words))
            })
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        logit_words
            .checked_mul(2)
            .and_then(|words| words.checked_add(detail_words))
            .and_then(|words| words.checked_mul(4))
            .filter(|bytes| *bytes != 0)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)
    }

    pub(crate) fn enable_selector_diagnostics(
        &mut self,
        class_id: u16,
        chunk_index: usize,
        requested_candidate_indices: &[u16],
        frame_payload_capacity_words: usize,
    ) -> Result<(), GpuSelectorDiagnosticEnableError> {
        if self
            .selector_diagnostic_offsets
            .iter()
            .any(|offset| *offset != 0)
        {
            return Err(GpuClosedLoopError::MalformedUpload.into());
        }
        for row in 0..self.headers.len() {
            let header = &mut self.headers[row];
            let family_synapse_counts = self
                .selector_diagnostic_family_synapse_counts
                .get(row)
                .ok_or(GpuSelectorDiagnosticEnableError::Contract(
                    GpuClosedLoopError::MalformedUpload,
                ))?;
            let block = selector_diagnostic_sparse_block(
                family_synapse_counts,
                requested_candidate_indices,
            )
            .map_err(GpuSelectorDiagnosticEnableError::Contract)?;
            let base = self.frame_payload_words.len();
            let (detail_words, reserved_offset, header_reserved_index) =
                selector_diagnostic_detail_plan(
                    class_id,
                    chunk_index,
                    row,
                    base,
                    header.candidate_count,
                    self.learning_headers[row].decoder_synapse_count,
                    block.len() as u128,
                    frame_payload_capacity_words,
                )
                .map_err(GpuSelectorDiagnosticEnableError::Receipt)?;
            debug_assert_eq!(detail_words, block.len());
            self.frame_payload_words.extend_from_slice(&block);
            header.reserved = reserved_offset;
            self.dispatch_header_words[header_reserved_index] = header.reserved;
            self.selector_diagnostic_offsets[row] = header.reserved;
            self.selector_diagnostic_word_counts[row] =
                u32::try_from(detail_words).map_err(|_| {
                    GpuSelectorDiagnosticEnableError::Contract(
                        GpuClosedLoopError::ArithmeticOverflow,
                    )
                })?;
            self.selector_diagnostic_requests[row] = requested_candidate_indices.to_vec();
        }
        self.validated_dispatch_max_neurons.invalidate();
        Ok(())
    }
    #[cfg(feature = "gpu-tests")]
    pub fn tamper_activity_digest_for_hardware_diagnostic(
        &mut self,
        row: usize,
    ) -> Result<(), GpuClosedLoopError> {
        self.validated_dispatch_max_neurons.invalidate();
        let header = self
            .activity_headers
            .get_mut(row)
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        header.tamper_route_schedule_digest_for_hardware_diagnostic();
        let learning = self
            .learning_headers
            .get_mut(row)
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        learning.scheduled_work_checksum = header.scheduled_work_checksum(
            learning.scheduled_tile_visits,
            learning.scheduled_synapse_ops,
        );
        let learning_start = row
            .checked_mul(GPU_ACTIVE_DISPATCH_ROW_WORDS)
            .and_then(|base| base.checked_add(GPU_PERCEPTION_DISPATCH_ROW_WORDS))
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        self.dispatch_header_words[learning_start..learning_start + GPU_LEARNING_HEADER_WORDS]
            .copy_from_slice(learning.words());
        let start = row
            .checked_mul(GPU_ACTIVE_DISPATCH_ROW_WORDS)
            .and_then(|base| {
                base.checked_add(
                    GPU_PERCEPTION_DISPATCH_ROW_WORDS
                        + GPU_LEARNING_HEADER_WORDS
                        + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS,
                )
            })
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        self.dispatch_header_words[start..start + crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS]
            .copy_from_slice(header.words());
        Ok(())
    }
    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn zero_frame_payload_for_hardware_diagnostic(&mut self) {
        self.validated_dispatch_max_neurons.invalidate();
        self.frame_payload_words.fill(0);
    }
}

pub(crate) struct GpuPreparedActiveBatch {
    batch: GpuActiveBatchUpload,
}

pub(crate) struct GpuCompactMapTicket {
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl GpuCompactMapTicket {
    pub(crate) fn mapping_succeeded(self) -> bool {
        matches!(self.receiver.try_recv(), Ok(Ok(())))
    }
}

pub(crate) struct GpuValidatedClassBatch {
    bucket_ownership_token: u64,
    authority_nonce: u64,
    records: Vec<GpuSelectionRecord>,
    speech_payloads: Vec<Option<SpeechMotorPayload>>,
    factorized_motor_candidates: Vec<[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]>,
    pending_records: Vec<GpuPendingEligibilityRecord>,
    final_sides: Vec<(u32, u32, u32)>,
    readback_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuSelectorCandidateContributionCapture {
    pub(crate) candidate_index: u16,
    pub(crate) synapse_words: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuSelectorLogitCapture {
    #[cfg(feature = "training-rollout")]
    pub(crate) training_decoder_input_bits: Vec<u32>,
    pub(crate) pre_context_logit_bits: Vec<u32>,
    pub(crate) final_logit_bits: Vec<u32>,
    pub(crate) requested_candidate_indices: Vec<u16>,
    pub(crate) contributions: Vec<GpuSelectorCandidateContributionCapture>,
}

impl GpuValidatedClassBatch {
    pub(crate) fn records(&self) -> &[GpuSelectionRecord] {
        &self.records
    }

    pub(crate) fn pending_records(&self) -> &[GpuPendingEligibilityRecord] {
        &self.pending_records
    }

    pub(crate) fn speech_payloads(&self) -> &[Option<SpeechMotorPayload>] {
        &self.speech_payloads
    }

    pub(crate) fn factorized_motor_candidates(
        &self,
    ) -> &[[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]] {
        &self.factorized_motor_candidates
    }
}

pub(crate) struct GpuCommittedClassBatch {
    pub(crate) records: Vec<GpuSelectionRecord>,
    pub(crate) speech_payloads: Vec<Option<SpeechMotorPayload>>,
    pub(crate) factorized_motor_candidates: Vec<[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]>,
    pub(crate) pending_records: Vec<GpuPendingEligibilityRecord>,
    pub(crate) readback_bytes: u64,
}

fn decode_speech_payload_record(
    record: GpuSpeechPayloadRecord,
) -> Result<Option<SpeechMotorPayload>, GpuClosedLoopError> {
    let word0 = record.packed_header_and_tokens;
    let word1 = record.packed_tokens_and_confidence;
    let status = word0 & 0b11;
    if status == 0 {
        return (word0 == 0 && word1 == 0)
            .then_some(None)
            .ok_or(GpuClosedLoopError::MalformedUpload);
    }
    if status != 1 {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    let speech_act = SpeechActKind::try_from_raw(((word0 >> 2) & 0b111) as u8)
        .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
    let count = ((word0 >> 5) & 0b111) as usize;
    if !(1..=6).contains(&count) {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    let raw_tokens = [
        (word0 >> 8) & 0xff,
        (word0 >> 16) & 0xff,
        (word0 >> 24) & 0xff,
        word1 & 0xff,
        (word1 >> 8) & 0xff,
        (word1 >> 16) & 0xff,
    ];
    if raw_tokens[..count].contains(&0) || raw_tokens[count..].iter().any(|token| *token != 0) {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    let tokens = raw_tokens[..count]
        .iter()
        .map(|token| {
            LanguageTokenId::new(*token as u16).map_err(|_| GpuClosedLoopError::MalformedUpload)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let confidence = Confidence::new(((word1 >> 24) & 0xff) as f32 / 255.0)
        .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
    SpeechMotorPayload::try_new(speech_act, tokens, confidence)
        .map(Some)
        .map_err(|_| GpuClosedLoopError::MalformedUpload)
}

pub(crate) trait ClosedLoopBufferSet {
    fn neural_buffers(&self) -> [&wgpu::Buffer; 7];
    fn compact_readback(&self) -> &wgpu::Buffer;
    fn ownership_token(&self) -> u64;
    fn buffer_set_token(&self) -> u64;
    fn max_neurons(&self) -> u32;
    fn dispatch_capacity_words(&self) -> usize;
    fn frame_payload_capacity_words(&self) -> usize;
    fn compact_readback_capacity_bytes(&self) -> u64;
}

impl ClosedLoopBufferSet for GpuClassBucketBuffers {
    fn neural_buffers(&self) -> [&wgpu::Buffer; 7] {
        self.neural_buffers()
    }
    fn compact_readback(&self) -> &wgpu::Buffer {
        self.compact_readback()
    }
    fn ownership_token(&self) -> u64 {
        self.ownership_token()
    }
    fn buffer_set_token(&self) -> u64 {
        self.buffer_set_token()
    }
    fn max_neurons(&self) -> u32 {
        self.max_neurons()
    }
    fn dispatch_capacity_words(&self) -> usize {
        self.dispatch_capacity_words()
    }
    fn frame_payload_capacity_words(&self) -> usize {
        self.frame_payload_capacity_words()
    }
    fn compact_readback_capacity_bytes(&self) -> u64 {
        self.compact_readback_capacity_bytes()
    }
}

impl ClosedLoopBufferSet for GpuFixedClassArenaBuffers {
    fn neural_buffers(&self) -> [&wgpu::Buffer; 7] {
        self.neural_buffers()
    }
    fn compact_readback(&self) -> &wgpu::Buffer {
        self.compact_readback()
    }
    fn ownership_token(&self) -> u64 {
        self.ownership_token()
    }
    fn buffer_set_token(&self) -> u64 {
        self.buffer_set_token()
    }
    fn max_neurons(&self) -> u32 {
        self.max_neurons()
    }
    fn dispatch_capacity_words(&self) -> usize {
        self.dispatch_capacity_words()
    }
    fn frame_payload_capacity_words(&self) -> usize {
        self.frame_payload_capacity_words()
    }
    fn compact_readback_capacity_bytes(&self) -> u64 {
        self.compact_readback_capacity_bytes()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuRecurrentDispatchReceipt {
    pub max_microsteps_dispatched: u32,
    initial_activation_sides: Vec<u32>,
    row_microstep_counts: Vec<u32>,
}

impl GpuRecurrentDispatchReceipt {
    pub fn final_activation_side(&self, row: u32) -> Result<u32, GpuClosedLoopError> {
        let initial = *self
            .initial_activation_sides
            .get(row as usize)
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        let count = *self
            .row_microstep_counts
            .get(row as usize)
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        GpuClosedLoopPipelines::final_activation_side(initial, count)
    }
}

/// Device-owned immutable WGSL kernels shared by every class arena.
pub(crate) struct GpuClosedLoopKernelSet {
    bind_group_layout: wgpu::BindGroupLayout,
    encode_pipeline: wgpu::ComputePipeline,
    recurrent_pipelines: [wgpu::ComputePipeline; 8],
    update_kv_scratchpad_pipeline: wgpu::ComputePipeline,
    clear_v11_work_pipeline: wgpu::ComputePipeline,
    clear_diagnostics_pipeline: wgpu::ComputePipeline,
    decode_pipeline: wgpu::ComputePipeline,
    memory_context_pipeline: wgpu::ComputePipeline,
    consequence_rollout_top2_pipeline: wgpu::ComputePipeline,
    select_pipeline: wgpu::ComputePipeline,
    speech_decode_pipeline: wgpu::ComputePipeline,
    prevalidate_eligibility_pipeline: wgpu::ComputePipeline,
    recurrent_eligibility_pipeline: wgpu::ComputePipeline,
    decoder_eligibility_pipeline: wgpu::ComputePipeline,
    finalize_pending_eligibility_pipeline: wgpu::ComputePipeline,
    discard_pending_eligibility_arrays_pipeline: wgpu::ComputePipeline,
    finalize_discard_pending_eligibility_pipeline: wgpu::ComputePipeline,
    initialize_fast_plasticity_pipeline: wgpu::ComputePipeline,
    apply_fast_plasticity_pipeline: wgpu::ComputePipeline,
    capture_fast_plasticity_replay_pipeline: wgpu::ComputePipeline,
    finalize_fast_plasticity_pipeline: wgpu::ComputePipeline,
    initialize_sleep_transaction_pipeline: wgpu::ComputePipeline,
    copy_sleep_weight_banks_pipeline: wgpu::ComputePipeline,
    replay_sleep_learning_pipeline: wgpu::ComputePipeline,
    consolidate_fast_weights_pipeline: wgpu::ComputePipeline,
    finalize_sleep_staging_pipeline: wgpu::ComputePipeline,
    reset_sleep_mutable_state_pipeline: wgpu::ComputePipeline,
    finalize_sleep_commit_pipeline: wgpu::ComputePipeline,
}

fn runtime_shader_source(source: &str) -> std::borrow::Cow<'_, str> {
    #[cfg(feature = "training-rollout")]
    {
        crate::training_rollout::shader_source(source).into()
    }
    #[cfg(not(feature = "training-rollout"))]
    {
        source.into()
    }
}

impl GpuClosedLoopKernelSet {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Arc<Self>, GpuClosedLoopError> {
        for (source, entries) in [
            (CLOSED_LOOP_ENCODE_WGSL, &["encode_perception"][..]),
            (
                CLOSED_LOOP_RECURRENT_WGSL,
                &["clear_v11_work", "recurrent_microstep"][..],
            ),
            (
                CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
                &["clear_diagnostics"][..],
            ),
            (
                CLOSED_LOOP_DECODE_WGSL,
                &[
                    "decode_candidates",
                    "select_candidate",
                    "decode_speech_payload",
                ][..],
            ),
            (
                CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
                &["add_candidate_memory_context"][..],
            ),
            (
                CLOSED_LOOP_ELIGIBILITY_WGSL,
                &[
                    "prevalidate_eligibility",
                    "accumulate_recurrent_eligibility",
                    "accumulate_decoder_eligibility",
                    "finalize_pending_eligibility",
                    "discard_pending_eligibility_arrays",
                    "finalize_discard_pending_eligibility",
                ][..],
            ),
            (
                CLOSED_LOOP_PLASTICITY_WGSL,
                &[
                    "initialize_fast_plasticity",
                    "apply_fast_plasticity",
                    "capture_fast_plasticity_replay",
                    "finalize_fast_plasticity",
                ][..],
            ),
            (
                CLOSED_LOOP_CONSOLIDATE_WGSL,
                &[
                    "initialize_sleep_transaction",
                    "copy_sleep_weight_banks",
                    "consolidate_fast_weights",
                    "finalize_sleep_staging",
                    "reset_sleep_mutable_state",
                    "finalize_sleep_commit",
                ][..],
            ),
            (
                CLOSED_LOOP_REPLAY_LEARNING_WGSL,
                &["replay_sleep_learning"][..],
            ),
        ] {
            validate_production_shader_contract(&runtime_shader_source(source), entries)?;
        }
        let layout = create_neural_bind_group_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("closed-loop-neural-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let encode_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-encode-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(CLOSED_LOOP_ENCODE_WGSL)),
        });
        let recurrent_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-recurrent-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(CLOSED_LOOP_RECURRENT_WGSL)),
        });
        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-clear-diagnostics-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(
                CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
            )),
        });
        let decode_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-decode-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(CLOSED_LOOP_DECODE_WGSL)),
        });
        let memory_context_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-memory-context-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(
                CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
            )),
        });
        let eligibility_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-eligibility-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(CLOSED_LOOP_ELIGIBILITY_WGSL)),
        });
        let plasticity_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-plasticity-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(CLOSED_LOOP_PLASTICITY_WGSL)),
        });
        let consolidate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-consolidate-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(CLOSED_LOOP_CONSOLIDATE_WGSL)),
        });
        let replay_sleep_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("closed-loop-replay-learning-wgsl"),
            source: wgpu::ShaderSource::Wgsl(runtime_shader_source(
                CLOSED_LOOP_REPLAY_LEARNING_WGSL,
            )),
        });
        let encode_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &encode_shader,
            "encode_perception",
            &[],
        );
        let recurrent_pipelines = [0_u32, 1, 2, 3, 4, 5, 6, 7].map(|step| {
            create_compute_pipeline(
                device,
                &pipeline_layout,
                &recurrent_shader,
                "recurrent_microstep",
                &[("microstep_index", step as f64)],
            )
        });
        let update_kv_scratchpad_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &recurrent_shader,
            "update_kv_scratchpad",
            &[],
        );
        let clear_v11_work_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &recurrent_shader,
            "clear_v11_work",
            &[],
        );
        let clear_diagnostics_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &clear_shader,
            "clear_diagnostics",
            &[],
        );
        let decode_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &decode_shader,
            "decode_candidates",
            &[],
        );
        let memory_context_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &memory_context_shader,
            "add_candidate_memory_context",
            &[],
        );
        let consequence_rollout_top2_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &decode_shader,
            "consequence_rollout_top2",
            &[],
        );
        let select_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &decode_shader,
            "select_candidate",
            &[],
        );
        let speech_decode_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &decode_shader,
            "decode_speech_payload",
            &[],
        );
        let prevalidate_eligibility_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &eligibility_shader,
            "prevalidate_eligibility",
            &[],
        );
        let recurrent_eligibility_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &eligibility_shader,
            "accumulate_recurrent_eligibility",
            &[],
        );
        let decoder_eligibility_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &eligibility_shader,
            "accumulate_decoder_eligibility",
            &[],
        );
        let finalize_pending_eligibility_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &eligibility_shader,
            "finalize_pending_eligibility",
            &[],
        );
        let discard_pending_eligibility_arrays_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &eligibility_shader,
            "discard_pending_eligibility_arrays",
            &[],
        );
        let finalize_discard_pending_eligibility_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &eligibility_shader,
            "finalize_discard_pending_eligibility",
            &[],
        );
        let initialize_fast_plasticity_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &plasticity_shader,
            "initialize_fast_plasticity",
            &[],
        );
        let apply_fast_plasticity_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &plasticity_shader,
            "apply_fast_plasticity",
            &[],
        );
        let capture_fast_plasticity_replay_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &plasticity_shader,
            "capture_fast_plasticity_replay",
            &[],
        );
        let finalize_fast_plasticity_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &plasticity_shader,
            "finalize_fast_plasticity",
            &[],
        );
        let initialize_sleep_transaction_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &consolidate_shader,
            "initialize_sleep_transaction",
            &[],
        );
        let copy_sleep_weight_banks_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &consolidate_shader,
            "copy_sleep_weight_banks",
            &[],
        );
        let replay_sleep_learning_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &replay_sleep_shader,
            "replay_sleep_learning",
            &[],
        );
        let consolidate_fast_weights_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &consolidate_shader,
            "consolidate_fast_weights",
            &[],
        );
        let finalize_sleep_staging_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &consolidate_shader,
            "finalize_sleep_staging",
            &[],
        );
        let reset_sleep_mutable_state_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &consolidate_shader,
            "reset_sleep_mutable_state",
            &[],
        );
        let finalize_sleep_commit_pipeline = create_compute_pipeline(
            device,
            &pipeline_layout,
            &consolidate_shader,
            "finalize_sleep_commit",
            &[],
        );
        Ok(Arc::new(Self {
            bind_group_layout: layout,
            encode_pipeline,
            recurrent_pipelines,
            update_kv_scratchpad_pipeline,
            clear_v11_work_pipeline,
            clear_diagnostics_pipeline,
            decode_pipeline,
            memory_context_pipeline,
            consequence_rollout_top2_pipeline,
            select_pipeline,
            speech_decode_pipeline,
            prevalidate_eligibility_pipeline,
            recurrent_eligibility_pipeline,
            decoder_eligibility_pipeline,
            finalize_pending_eligibility_pipeline,
            discard_pending_eligibility_arrays_pipeline,
            finalize_discard_pending_eligibility_pipeline,
            initialize_fast_plasticity_pipeline,
            apply_fast_plasticity_pipeline,
            capture_fast_plasticity_replay_pipeline,
            finalize_fast_plasticity_pipeline,
            initialize_sleep_transaction_pipeline,
            copy_sleep_weight_banks_pipeline,
            replay_sleep_learning_pipeline,
            consolidate_fast_weights_pipeline,
            finalize_sleep_staging_pipeline,
            reset_sleep_mutable_state_pipeline,
            finalize_sleep_commit_pipeline,
        }))
    }
}

#[cfg(feature = "gpu-tests")]
pub(crate) struct FastPlasticityFaultsForTest {
    pub slot: u32,
    pub generation: u32,
    pub before_apply: Vec<(u32, u32)>,
    pub before_replay: Vec<(u32, u32)>,
}

pub struct GpuClosedLoopPipelines {
    kernels: Arc<GpuClosedLoopKernelSet>,
    bind_group: wgpu::BindGroup,
    bucket_ownership_token: u64,
    buffer_set_token: u64,
    max_neurons: u32,
    max_compute_workgroups_per_dimension: u32,
    authority: BatchAuthority,
    dispatch_capacity_words: usize,
    frame_payload_capacity_words: usize,
    next_authority_nonce: u64,
    last_fast_plasticity_malformed: Option<GpuFastPlasticityMalformedReceipt>,
    #[cfg(feature = "gpu-tests")]
    force_all_invalid_slot: Option<(u32, u32)>,
    #[cfg(feature = "gpu-tests")]
    force_pending_identity_mismatch_slot: Option<(u32, u32)>,
    #[cfg(feature = "gpu-tests")]
    pub(crate) fast_plasticity_faults_for_test: Option<FastPlasticityFaultsForTest>,
}

impl GpuClosedLoopPipelines {
    /// Generation that the next successfully begun active batch must bind.
    pub const fn next_dispatch_generation(&self) -> u64 {
        self.next_authority_nonce
    }

    pub fn new(
        device: &wgpu::Device,
        buffers: &GpuClassBucketBuffers,
    ) -> Result<Self, GpuClosedLoopError> {
        let kernels = GpuClosedLoopKernelSet::new(device)?;
        Self::from_shared_kernel_set(device, buffers, kernels)
    }

    pub(crate) fn from_shared_kernel_set(
        device: &wgpu::Device,
        buffers: &GpuClassBucketBuffers,
        kernels: Arc<GpuClosedLoopKernelSet>,
    ) -> Result<Self, GpuClosedLoopError> {
        Self::from_buffer_set(device, buffers, kernels)
    }

    pub(crate) fn from_shared_kernel_set_for_fixed_arena(
        device: &wgpu::Device,
        buffers: &GpuFixedClassArenaBuffers,
        kernels: Arc<GpuClosedLoopKernelSet>,
    ) -> Result<Self, GpuClosedLoopError> {
        Self::from_buffer_set(device, buffers, kernels)
    }

    fn from_buffer_set(
        device: &wgpu::Device,
        buffers: &impl ClosedLoopBufferSet,
        kernels: Arc<GpuClosedLoopKernelSet>,
    ) -> Result<Self, GpuClosedLoopError> {
        let neural = buffers.neural_buffers();
        let entries = std::array::from_fn::<_, 7, _>(|index| wgpu::BindGroupEntry {
            binding: index as u32,
            resource: neural[index].as_entire_binding(),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("closed-loop-neural-bind-group"),
            layout: &kernels.bind_group_layout,
            entries: &entries,
        });
        Ok(Self {
            kernels,
            bind_group,
            bucket_ownership_token: buffers.ownership_token(),
            buffer_set_token: buffers.buffer_set_token(),
            max_neurons: buffers.max_neurons(),
            max_compute_workgroups_per_dimension: device
                .limits()
                .max_compute_workgroups_per_dimension,
            authority: BatchAuthority::default(),
            dispatch_capacity_words: buffers.dispatch_capacity_words(),
            frame_payload_capacity_words: buffers.frame_payload_capacity_words(),
            next_authority_nonce: 1,
            last_fast_plasticity_malformed: None,
            #[cfg(feature = "gpu-tests")]
            force_all_invalid_slot: None,
            #[cfg(feature = "gpu-tests")]
            force_pending_identity_mismatch_slot: None,
            #[cfg(feature = "gpu-tests")]
            fast_plasticity_faults_for_test: None,
        })
    }

    pub(crate) fn dispatch_sleep_staging(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        header: &crate::GpuSleepHeader,
        payload_words: &[u32],
    ) -> Result<(), GpuClosedLoopError> {
        self.validate_sleep_dispatch(buffers, header, payload_words)?;
        queue.write_buffer(buffers.neural_buffers()[4], 0, bytemuck::bytes_of(header));
        queue.write_buffer(
            buffers.neural_buffers()[5],
            0,
            bytemuck::cast_slice(payload_words),
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-sleep-staging"),
        });
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.initialize_sleep_transaction_pipeline,
            1,
        );
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.copy_sleep_weight_banks_pipeline,
            header.synapse_count.div_ceil(WORKGROUP_SIZE),
        );
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.replay_sleep_learning_pipeline,
            header.replay_span_count.div_ceil(WORKGROUP_SIZE).max(1),
        );
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.consolidate_fast_weights_pipeline,
            header.synapse_count.div_ceil(WORKGROUP_SIZE),
        );
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.finalize_sleep_staging_pipeline,
            1,
        );
        let submission = queue.submit(Some(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|_| GpuClosedLoopError::SubmissionFailed)?;
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The submission flag distinguishes preflight rejection from uncertain GPU publication."
    )]
    pub(crate) fn dispatch_sleep_commit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        header: &crate::GpuSleepHeader,
        payload_words: &[u32],
        reset_word_count: u32,
        submission_started: &mut bool,
    ) -> Result<(), GpuClosedLoopError> {
        *submission_started = false;
        self.validate_sleep_dispatch(buffers, header, payload_words)?;
        if reset_word_count == 0 {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        queue.write_buffer(buffers.neural_buffers()[4], 0, bytemuck::bytes_of(header));
        queue.write_buffer(
            buffers.neural_buffers()[5],
            0,
            bytemuck::cast_slice(payload_words),
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-sleep-commit"),
        });
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.reset_sleep_mutable_state_pipeline,
            reset_word_count.div_ceil(WORKGROUP_SIZE),
        );
        self.record_sleep_pass(
            &mut encoder,
            &self.kernels.finalize_sleep_commit_pipeline,
            1,
        );
        *submission_started = true;
        let submission = queue.submit(Some(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|_| GpuClosedLoopError::SubmissionFailed)?;
        Ok(())
    }

    fn validate_sleep_dispatch(
        &self,
        buffers: &GpuFixedClassArenaBuffers,
        header: &crate::GpuSleepHeader,
        payload_words: &[u32],
    ) -> Result<(), GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some()
            || buffers.ownership_token() != self.bucket_ownership_token
            || buffers.buffer_set_token() != self.buffer_set_token
            || header.schema_version != 1
            || header.flags != 0
            || header.reserved != 0
            || header.synapse_count == 0
            || header.replay_span_count == 0
            || std::mem::size_of::<crate::GpuSleepHeader>() / 4 > self.dispatch_capacity_words
            || payload_words.is_empty()
            || payload_words.len() > self.frame_payload_capacity_words
            || header.brain_slot_index != header.slot
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(())
    }

    fn record_sleep_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        x_groups: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("closed-loop-sleep-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(x_groups.max(1), 1, 1);
    }

    pub fn build_active_batch(
        &mut self,
        plan: &crate::GpuClassBucketPlan,
        entries: &[GpuActiveBatchEntry<'_>],
        frame_base_words: u32,
    ) -> Result<GpuActiveBatchUpload, GpuClosedLoopError> {
        let dispatch_generation = NonZeroU64::new(self.next_authority_nonce)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let prepared =
            self.preflight_active_batch(plan, entries, frame_base_words, dispatch_generation)?;
        self.begin_prepared_batch(prepared)
    }

    /// Performs the complete class-local host preflight without reserving a
    /// private nonce or mutating persistent active-side authority.
    pub(crate) fn preflight_active_batch(
        &self,
        plan: &crate::GpuClassBucketPlan,
        entries: &[GpuActiveBatchEntry<'_>],
        frame_base_words: u32,
        dispatch_generation: NonZeroU64,
    ) -> Result<GpuPreparedActiveBatch, GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        if plan.ownership_token() != self.bucket_ownership_token
            || plan.capacity().execution().max_neurons() != self.max_neurons
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        for entry in entries {
            plan.validate_slot_handle(entry.slot)?;
            let record = entry.slot.record();
            if record.neuron_count != self.max_neurons
                || record.microstep_count < 2
                || record.microstep_count > 8
            {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
        }
        let batch = GpuActiveBatchUpload::try_from_views(
            entries,
            frame_base_words,
            self.bucket_ownership_token,
            &self.authority.active_sides,
            self.dispatch_capacity_words,
            self.frame_payload_capacity_words,
            dispatch_generation,
            0,
        )?;
        Ok(GpuPreparedActiveBatch { batch })
    }

    pub(crate) fn preflight_fixed_active_batch(
        &self,
        entries: &[GpuActiveBatchEntry<'_>],
        frame_base_words: u32,
        dispatch_generation: NonZeroU64,
    ) -> Result<GpuPreparedActiveBatch, GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some() || entries.is_empty() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        if entries.iter().any(|entry| {
            entry.slot.record().slot != entry.slot.brain_slot_index()
                || entry.slot.record().neuron_count != self.max_neurons
                || !(2..=8).contains(&entry.slot.record().microstep_count)
        }) {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let batch = GpuActiveBatchUpload::try_from_views(
            entries,
            frame_base_words,
            self.bucket_ownership_token,
            &self.authority.active_sides,
            self.dispatch_capacity_words,
            self.frame_payload_capacity_words,
            dispatch_generation,
            0,
        )?;
        Ok(GpuPreparedActiveBatch { batch })
    }

    /// Reserves the class-private authority nonce only after every class in a
    /// backend-global transaction has passed preflight.
    pub(crate) fn begin_prepared_batch(
        &mut self,
        mut prepared: GpuPreparedActiveBatch,
    ) -> Result<GpuActiveBatchUpload, GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some()
            || prepared.batch.bucket_ownership_token != self.bucket_ownership_token
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        for header in &prepared.batch.headers {
            let side = self
                .authority
                .active_sides
                .get(&(header.brain_slot_index, header.slot_generation))
                .copied()
                .unwrap_or(0);
            if side != header.active_activation_side {
                return Err(GpuClosedLoopError::StaleOrForeignHandle);
            }
        }
        let authority_nonce = self.next_authority_nonce;
        let next_authority_nonce = authority_nonce
            .checked_add(1)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        self.authority.begin(authority_nonce)?;
        for header in &prepared.batch.headers {
            self.authority
                .active_sides
                .entry((header.brain_slot_index, header.slot_generation))
                .or_insert(0);
        }
        prepared.batch.authority_nonce = authority_nonce;
        self.next_authority_nonce = next_authority_nonce;
        Ok(prepared.batch)
    }

    /// Explicitly releases a built batch that will not be submitted. The
    /// opaque batch is consumed, persistent activation sides are unchanged,
    /// and a later batch receives a fresh nonce.
    pub fn abandon_unsubmitted_batch(
        &mut self,
        batch: GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        if batch.bucket_ownership_token != self.bucket_ownership_token {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        self.authority.abandon_unsubmitted(batch.authority_nonce)
    }

    pub(crate) fn rollback_recorded_batch(
        &mut self,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        self.validate_batch_identity(batch)?;
        self.authority.recording_failed(batch.authority_nonce)
    }

    pub(crate) fn mark_post_submit_poison(
        &mut self,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        self.validate_batch_identity(batch)?;
        self.authority
            .submission_indeterminate(batch.authority_nonce)
    }

    pub(crate) fn retire_slot_active_side(
        &mut self,
        slot: u32,
        generation: u32,
    ) -> Result<(), GpuClosedLoopError> {
        self.authority.retire_active_side(slot, generation)
    }

    pub(crate) fn slot_active_side(
        &self,
        slot: u32,
        generation: u32,
    ) -> Result<u8, GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        u8::try_from(
            self.authority
                .active_sides
                .get(&(slot, generation))
                .copied()
                .unwrap_or(0),
        )
        .ok()
        .filter(|side| *side <= 1)
        .ok_or(GpuClosedLoopError::MalformedUpload)
    }

    pub(crate) fn restore_slot_active_side(
        &mut self,
        slot: u32,
        generation: u32,
        side: u8,
    ) -> Result<(), GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some() || generation == 0 || side > 1 {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.authority
            .active_sides
            .insert((slot, generation), u32::from(side));
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn reset_active_sides_for_hardware_diagnostic(&mut self) -> Result<(), GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.authority.active_sides.clear();
        Ok(())
    }

    pub fn validate_microstep_count(microsteps: u32) -> Result<(), GpuClosedLoopError> {
        if (2..=8).contains(&microsteps) {
            Ok(())
        } else {
            Err(GpuClosedLoopError::MalformedUpload)
        }
    }

    pub fn final_activation_side(
        initial_side: u32,
        microsteps: u32,
    ) -> Result<u32, GpuClosedLoopError> {
        Self::validate_microstep_count(microsteps)?;
        if initial_side > 1 {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(initial_side ^ (microsteps & 1))
    }

    pub(crate) fn write_staged_uploads(
        &self,
        queue: &wgpu::Queue,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        let neural = buffers.neural_buffers();
        queue.write_buffer(
            neural[4],
            0,
            bytemuck::cast_slice(batch.dispatch_header_words()),
        );
        queue.write_buffer(
            neural[5],
            0,
            bytemuck::cast_slice(batch.frame_payload_words()),
        );
        Ok(())
    }

    pub(crate) fn take_fast_plasticity_malformed_receipt(
        &mut self,
    ) -> Option<GpuFastPlasticityMalformedReceipt> {
        self.last_fast_plasticity_malformed.take()
    }
}

pub(crate) struct PreparedFastPlasticityChunk {
    rows: u32,
    dispatch_words: Vec<u32>,
    frame_words: Vec<u32>,
    synapse_groups: u32,
    replay_groups: u32,
    pub(crate) readback_bytes: usize,
    #[cfg(feature = "gpu-tests")]
    faults: Option<FastPlasticityFaultsForTest>,
}

impl GpuClosedLoopPipelines {
    pub(crate) fn prepare_fast_plasticity_chunk(
        &mut self,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
    ) -> Result<PreparedFastPlasticityChunk, GpuClosedLoopError> {
        #[cfg(feature = "gpu-tests")]
        let faults = self.fast_plasticity_faults_for_test.take();
        self.last_fast_plasticity_malformed = None;
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some()
            || entries.is_empty()
            || buffers.ownership_token() != self.bucket_ownership_token
            || buffers.buffer_set_token() != self.buffer_set_token
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        let rows =
            u32::try_from(entries.len()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        if rows == 0 || rows > self.max_compute_workgroups_per_dimension {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let mut seen = BTreeSet::new();
        let mut dispatch_words = vec![0_u32; entries.len() * GPU_ACTIVE_DISPATCH_ROW_WORDS];
        let mut frame_words = Vec::with_capacity(entries.len() * GPU_OUTCOME_CREDIT_WORDS);
        let mut max_synapse_count = 0_u32;
        let mut max_replay_span_count = 0_u32;
        macro_rules! malformed {
            ($receipt:expr) => {{
                self.last_fast_plasticity_malformed = Some($receipt);
                return Err(GpuClosedLoopError::MalformedUpload);
            }};
        }
        for (row, entry) in entries.iter().enumerate() {
            let record = entry.slot.record();
            let pending = entry.pending;
            let outcome = entry.outcome;
            let scalar = GpuFastPlasticityMalformedReceipt::scalar;
            let words = GpuFastPlasticityMalformedReceipt::words;
            if entry.slot.brain_slot_index() != record.slot {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::BrainSlotIndex,
                    u64::from(record.slot),
                    u64::from(entry.slot.brain_slot_index()),
                ));
            }
            if !seen.insert((record.slot, record.slot_generation)) {
                malformed!(GpuFastPlasticityMalformedReceipt {
                    field: GpuFastPlasticityMalformedField::DuplicateSlotGeneration,
                    expected: [0; 4],
                    actual: [
                        u64::from(record.slot) | (u64::from(record.slot_generation) << 32),
                        0,
                        0,
                        0,
                    ],
                });
            }
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::PendingSlot,
                    record.slot,
                    pending.slot,
                ),
                (
                    GpuFastPlasticityMalformedField::PendingSlotGeneration,
                    record.slot_generation,
                    pending.slot_generation,
                ),
                (
                    GpuFastPlasticityMalformedField::RecordSchemaVersion,
                    crate::GPU_CLOSED_LOOP_LAYOUT_VERSION,
                    record.schema_version,
                ),
                (
                    GpuFastPlasticityMalformedField::SelectionOffset,
                    record
                        .diagnostic_offset
                        .checked_add(4)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
                    record.selection_offset,
                ),
            ] {
                if actual != expected {
                    malformed!(scalar(field, u64::from(expected), u64::from(actual)));
                }
            }
            for (field, actual) in [
                (
                    GpuFastPlasticityMalformedField::SynapseCountNonZero,
                    record.synapse_count,
                ),
                (
                    GpuFastPlasticityMalformedField::RecurrentSynapseCountNonZero,
                    record.recurrent_synapse_count,
                ),
            ] {
                if actual == 0 {
                    malformed!(scalar(field, 1, 0));
                }
            }
            if record.recurrent_synapse_count >= record.synapse_count {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::RecurrentSynapseCountLessThanTotal,
                    u64::from(record.synapse_count.saturating_sub(1)),
                    u64::from(record.recurrent_synapse_count),
                ));
            }
            let current_learning_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
            if outcome.schema_version != current_learning_schema {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::OutcomeSchemaVersion,
                    u64::from(current_learning_schema),
                    u64::from(outcome.schema_version),
                ));
            }
            if outcome.active_activation_side > 1 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::OutcomeActiveActivationSideRange,
                    1,
                    u64::from(outcome.active_activation_side),
                ));
            }
            if outcome.active_activation_side != pending.active_activation_side {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::OutcomeActiveActivationSide,
                    u64::from(pending.active_activation_side),
                    u64::from(outcome.active_activation_side),
                ));
            }
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::OutcomeOrganismId,
                    pending.organism_id.as_slice(),
                    outcome.organism_id.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomePhenotypeHash,
                    pending.phenotype_hash.as_slice(),
                    outcome.phenotype_hash.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeDispatchGeneration,
                    pending.dispatch_generation.as_slice(),
                    outcome.dispatch_generation.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeOriginatingTick,
                    pending.originating_tick.as_slice(),
                    outcome.originating_tick.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeFrameDigest,
                    pending.frame_digest.as_slice(),
                    outcome.frame_digest.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeCandidateFeatureDigest,
                    pending.candidate_feature_digest.as_slice(),
                    outcome.candidate_feature_digest.as_slice(),
                ),
            ] {
                if actual != expected {
                    malformed!(words(field, expected, actual));
                }
            }
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::OutcomeCandidateAndFamily,
                    pending.candidate_index_and_family,
                    outcome.selected_candidate_and_family,
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeActionId,
                    pending.action_id,
                    outcome.selected_action,
                ),
                (
                    GpuFastPlasticityMalformedField::PendingSchemaVersion,
                    current_learning_schema,
                    pending.schema_version,
                ),
            ] {
                if actual != expected {
                    malformed!(scalar(field, u64::from(expected), u64::from(actual)));
                }
            }
            let active_eligibility_generation = u64::from(pending.active_eligibility_generation[0])
                | (u64::from(pending.active_eligibility_generation[1]) << 32);
            let staging_eligibility_generation =
                u64::from(pending.staging_eligibility_generation[0])
                    | (u64::from(pending.staging_eligibility_generation[1]) << 32);
            let expected_staging = active_eligibility_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if staging_eligibility_generation != expected_staging {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::StagingEligibilityGeneration,
                    expected_staging,
                    staging_eligibility_generation,
                ));
            }
            for (field, actual) in [
                (
                    GpuFastPlasticityMalformedField::ActiveWeightGenerationNonZero,
                    entry.active_weight_generation,
                ),
                (
                    GpuFastPlasticityMalformedField::ReplayGenerationNonZero,
                    entry.replay_generation,
                ),
                (
                    GpuFastPlasticityMalformedField::TransactionGenerationNonZero,
                    entry.transaction_generation,
                ),
            ] {
                if actual == 0 {
                    malformed!(scalar(field, 1, 0));
                }
            }
            let replay_range = &entry.slot.word_ranges().replay_span_words;
            if replay_range.end < replay_range.start {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::ReplaySpanEndAtLeastStart,
                    u64::from(replay_range.start),
                    u64::from(replay_range.end),
                ));
            }
            let replay_span_words = replay_range.end - replay_range.start;
            if replay_span_words == 0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::ReplaySpanNonZero,
                    1,
                    0,
                ));
            }
            if replay_span_words % 4 != 0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::ReplaySpanMultipleOfFour,
                    0,
                    u64::from(replay_span_words % 4),
                ));
            }
            let decoder_synapse_count = record.synapse_count - record.recurrent_synapse_count;
            let replay_span_count = replay_span_words / 4;
            max_synapse_count = max_synapse_count.max(record.synapse_count);
            max_replay_span_count = max_replay_span_count.max(replay_span_count);
            let outcome_offset = crate::closed_loop_development::append_developmental_outcome(
                &mut frame_words,
                &outcome,
                entry.developmental_plasticity,
            )?;
            let header = GpuLearningHeader {
                schema_version: u32::from(SchemaVersions::CURRENT.learning.raw()),
                class_id: record.class_id,
                slot: record.slot,
                slot_generation: record.slot_generation,
                brain_slot_index: entry.slot.brain_slot_index(),
                active_activation_side: outcome.active_activation_side,
                dispatch_generation_lo: outcome.dispatch_generation[0],
                dispatch_generation_hi: outcome.dispatch_generation[1],
                candidate_count: 0,
                candidate_offset: 0,
                decoder_learning_input_offset: 0,
                selection_offset: record.diagnostic_offset,
                outcome_offset,
                recurrent_synapse_count: record.recurrent_synapse_count,
                decoder_synapse_count,
                decoder_input_stride: 0,
                pending_eligibility_offset: entry
                    .slot
                    .word_ranges()
                    .pending_eligibility_words
                    .start,
                scheduled_tile_visits: 0,
                scheduled_synapse_ops: 0,
                scheduled_work_checksum: 0,
            };
            let dispatch_base =
                row * GPU_ACTIVE_DISPATCH_ROW_WORDS + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
            dispatch_words[dispatch_base..dispatch_base + GPU_LEARNING_HEADER_WORDS]
                .copy_from_slice(header.words());
        }
        let readback_bytes = entries
            .len()
            .checked_mul(GPU_FAST_PLASTICITY_COMMIT_BYTES)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if dispatch_words.len() > buffers.dispatch_capacity_words()
            || frame_words.len() > buffers.frame_payload_capacity_words()
            || readback_bytes as u64 > buffers.compact_readback_capacity_bytes()
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let synapse_groups = max_synapse_count.div_ceil(WORKGROUP_SIZE);
        let replay_groups = max_replay_span_count.div_ceil(WORKGROUP_SIZE);
        if synapse_groups == 0
            || replay_groups == 0
            || synapse_groups > self.max_compute_workgroups_per_dimension
            || replay_groups > self.max_compute_workgroups_per_dimension
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        Ok(PreparedFastPlasticityChunk {
            rows,
            dispatch_words,
            frame_words,
            synapse_groups,
            replay_groups,
            readback_bytes,
            #[cfg(feature = "gpu-tests")]
            faults,
        })
    }

    pub(crate) fn encode_fast_plasticity_chunk(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
        prepared: &PreparedFastPlasticityChunk,
    ) -> Result<(), GpuClosedLoopError> {
        #[cfg(feature = "gpu-tests")]
        let fault_buffer = if let Some(faults) = &prepared.faults {
            let entry = entries
                .iter()
                .find(|entry| {
                    entry.slot.record().slot == faults.slot
                        && entry.slot.record().slot_generation == faults.generation
                })
                .ok_or(GpuClosedLoopError::StaleOrForeignHandle)?;
            let ranges = entry.slot.word_ranges();
            for (offset, _) in faults.before_apply.iter().chain(&faults.before_replay) {
                let end = offset
                    .checked_add(1)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                if ![
                    &ranges.recurrent_eligibility_words,
                    &ranges.recurrent_eligibility_bank_1_words,
                    &ranges.decoder_eligibility_words,
                    &ranges.decoder_eligibility_bank_1_words,
                    &ranges.replay_span_words,
                ]
                .iter()
                .any(|range| *offset >= range.start && end <= range.end)
                {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
            }
            let values = faults
                .before_apply
                .iter()
                .chain(&faults.before_replay)
                .map(|(_, value)| *value)
                .collect::<Vec<_>>();
            use wgpu::util::DeviceExt;
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("closed-loop-test-plasticity-faults"),
                    contents: bytemuck::cast_slice(&values),
                    usage: wgpu::BufferUsages::COPY_SRC,
                }),
            )
        } else {
            None
        };
        #[cfg(not(feature = "gpu-tests"))]
        let _ = device;
        let neural = buffers.neural_buffers();
        queue.write_buffer(neural[4], 0, bytemuck::cast_slice(&prepared.dispatch_words));
        queue.write_buffer(neural[5], 0, bytemuck::cast_slice(&prepared.frame_words));
        let stages = [
            (
                "closed-loop-initialize-fast-plasticity-pass",
                &self.kernels.initialize_fast_plasticity_pipeline,
                1,
            ),
            (
                "closed-loop-apply-fast-plasticity-pass",
                &self.kernels.apply_fast_plasticity_pipeline,
                prepared.synapse_groups,
            ),
            (
                "closed-loop-capture-fast-plasticity-replay-pass",
                &self.kernels.capture_fast_plasticity_replay_pipeline,
                prepared.replay_groups,
            ),
            (
                "closed-loop-finalize-fast-plasticity-pass",
                &self.kernels.finalize_fast_plasticity_pipeline,
                1,
            ),
        ];
        #[cfg(feature = "gpu-tests")]
        let has_faults = prepared.faults.is_some() && fault_buffer.is_some();
        #[cfg(not(feature = "gpu-tests"))]
        let has_faults = false;
        if !has_faults {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-fast-plasticity-fused-pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            for (_, pipeline, groups) in stages {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups, prepared.rows, 1);
            }
        } else {
            for (label, pipeline, groups) in stages {
                #[cfg(feature = "gpu-tests")]
                if let (Some(faults), Some(source)) = (&prepared.faults, &fault_buffer) {
                    let writes = match label {
                        "closed-loop-apply-fast-plasticity-pass" => Some((0, &faults.before_apply)),
                        "closed-loop-capture-fast-plasticity-replay-pass" => {
                            Some((faults.before_apply.len(), &faults.before_replay))
                        }
                        _ => None,
                    };
                    if let Some((base, writes)) = writes {
                        for (index, (offset, _)) in writes.iter().enumerate() {
                            encoder.copy_buffer_to_buffer(
                                source,
                                ((base + index) as u64) * 4,
                                neural[6],
                                u64::from(*offset) * 4,
                                4,
                            );
                        }
                    }
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(groups, prepared.rows, 1);
            }
        }
        for (row, entry) in entries.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                neural[6],
                u64::from(entry.slot.record().diagnostic_offset) * 4,
                buffers.compact_readback(),
                (row * GPU_FAST_PLASTICITY_COMMIT_BYTES) as u64,
                GPU_FAST_PLASTICITY_COMMIT_BYTES as u64,
            );
        }
        Ok(())
    }

    pub(crate) fn decode_mapped_fast_plasticity_chunk(
        &mut self,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
        readback_bytes: usize,
    ) -> Result<Vec<GpuFastPlasticityCommitRecord>, GpuClosedLoopError> {
        macro_rules! malformed {
            ($receipt:expr) => {{
                self.last_fast_plasticity_malformed = Some($receipt);
                return Err(GpuClosedLoopError::MalformedUpload);
            }};
        }
        let mapped = buffers
            .compact_readback()
            .slice(..readback_bytes as u64)
            .get_mapped_range();
        let words = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
        drop(mapped);
        buffers.compact_readback().unmap();
        if words.len() != entries.len() * GPU_FAST_PLASTICITY_COMMIT_WORDS {
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let mut records = Vec::with_capacity(entries.len());
        for (row, entry) in words
            .as_chunks::<GPU_FAST_PLASTICITY_COMMIT_WORDS>()
            .0
            .iter()
            .zip(entries)
        {
            let record = match GpuFastPlasticityCommitRecord::from_words(row) {
                Ok(record) => record,
                Err(GpuClosedLoopError::MalformedUpload) => {
                    malformed!(GpuFastPlasticityMalformedReceipt::scalar(
                        GpuFastPlasticityMalformedField::CommitRecordWordCount,
                        GPU_FAST_PLASTICITY_COMMIT_WORDS as u64,
                        row.len() as u64,
                    ))
                }
                Err(error) => return Err(error),
            };
            if let Some(actual) = record.guard_rejection_payload() {
                malformed!(GpuFastPlasticityMalformedReceipt {
                    field: GpuFastPlasticityMalformedField::CommitGuardRejected,
                    expected: [0; 4],
                    actual,
                });
            }
            let expected_fast = entry
                .active_weight_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let expected_replay = entry
                .replay_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let expected_transaction = entry
                .transaction_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let expected_eligibility = u64::from(entry.pending.staging_eligibility_generation[0])
                | (u64::from(entry.pending.staging_eligibility_generation[1]) << 32);
            let max_abs_delta = record.max_abs_delta();
            let scalar = GpuFastPlasticityMalformedReceipt::scalar;
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::CommitSchemaVersion,
                    u64::from(SchemaVersions::CURRENT.learning.raw()),
                    u64::from(record.schema_version),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitSlot,
                    u64::from(entry.slot.record().slot),
                    u64::from(record.slot),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitSlotGeneration,
                    u64::from(entry.slot.record().slot_generation),
                    u64::from(record.slot_generation),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitStatus,
                    1,
                    u64::from(record.status),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitInputFastGeneration,
                    entry.active_weight_generation,
                    record.input_fast_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitOutputFastGeneration,
                    expected_fast,
                    record.output_fast_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitOutputEligibilityGeneration,
                    expected_eligibility,
                    record.output_eligibility_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitReplayGeneration,
                    expected_replay,
                    record.replay_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitTransactionGeneration,
                    expected_transaction,
                    record.transaction_generation(),
                ),
            ] {
                if actual != expected {
                    malformed!(scalar(field, expected, actual));
                }
            }
            if record.fast_weights_changed > entry.slot.record().synapse_count {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitFastWeightsChangedRange,
                    u64::from(entry.slot.record().synapse_count),
                    u64::from(record.fast_weights_changed),
                ));
            }
            if !max_abs_delta.is_finite() {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitMaxAbsDeltaFinite,
                    1,
                    0,
                ));
            }
            if max_abs_delta < 0.0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitMaxAbsDeltaNonNegative,
                    0_f32.to_bits().into(),
                    max_abs_delta.to_bits().into(),
                ));
            }
            if record.fast_weights_changed == 0 && max_abs_delta != 0.0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitZeroChangeDelta,
                    0_f32.to_bits().into(),
                    max_abs_delta.to_bits().into(),
                ));
            }
            if record.fast_weights_changed > 0 && max_abs_delta <= 0.0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitPositiveChangeDelta,
                    0_f32.to_bits().into(),
                    max_abs_delta.to_bits().into(),
                ));
            }
            records.push(record);
        }
        Ok(records)
    }
}

impl GpuClosedLoopPipelines {
    pub(crate) fn apply_fast_plasticity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
        timestamp: GpuTimestampQueryResources<'_>,
        submission_started: &mut bool,
    ) -> Result<GpuTimedFastPlasticityResult, GpuClosedLoopError> {
        *submission_started = false;
        #[cfg(feature = "gpu-tests")]
        let faults = self.fast_plasticity_faults_for_test.take();
        self.last_fast_plasticity_malformed = None;
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some()
            || entries.is_empty()
            || buffers.ownership_token() != self.bucket_ownership_token
            || buffers.buffer_set_token() != self.buffer_set_token
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        let rows =
            u32::try_from(entries.len()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        if rows == 0 || rows > self.max_compute_workgroups_per_dimension {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let mut seen = BTreeSet::new();
        let mut dispatch_words = vec![0_u32; entries.len() * GPU_ACTIVE_DISPATCH_ROW_WORDS];
        let mut frame_words = Vec::with_capacity(entries.len() * GPU_OUTCOME_CREDIT_WORDS);
        let mut max_synapse_count = 0_u32;
        let mut max_replay_span_count = 0_u32;
        macro_rules! malformed {
            ($receipt:expr) => {{
                self.last_fast_plasticity_malformed = Some($receipt);
                return Err(GpuClosedLoopError::MalformedUpload);
            }};
        }
        for (row, entry) in entries.iter().enumerate() {
            let record = entry.slot.record();
            let pending = entry.pending;
            let outcome = entry.outcome;
            let scalar = GpuFastPlasticityMalformedReceipt::scalar;
            let words = GpuFastPlasticityMalformedReceipt::words;
            if entry.slot.brain_slot_index() != record.slot {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::BrainSlotIndex,
                    u64::from(record.slot),
                    u64::from(entry.slot.brain_slot_index()),
                ));
            }
            if !seen.insert((record.slot, record.slot_generation)) {
                malformed!(GpuFastPlasticityMalformedReceipt {
                    field: GpuFastPlasticityMalformedField::DuplicateSlotGeneration,
                    expected: [0; 4],
                    actual: [
                        u64::from(record.slot) | (u64::from(record.slot_generation) << 32),
                        0,
                        0,
                        0,
                    ],
                });
            }
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::PendingSlot,
                    record.slot,
                    pending.slot,
                ),
                (
                    GpuFastPlasticityMalformedField::PendingSlotGeneration,
                    record.slot_generation,
                    pending.slot_generation,
                ),
                (
                    GpuFastPlasticityMalformedField::RecordSchemaVersion,
                    crate::GPU_CLOSED_LOOP_LAYOUT_VERSION,
                    record.schema_version,
                ),
                (
                    GpuFastPlasticityMalformedField::SelectionOffset,
                    record
                        .diagnostic_offset
                        .checked_add(4)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
                    record.selection_offset,
                ),
            ] {
                if actual != expected {
                    malformed!(scalar(field, u64::from(expected), u64::from(actual)));
                }
            }
            for (field, actual) in [
                (
                    GpuFastPlasticityMalformedField::SynapseCountNonZero,
                    record.synapse_count,
                ),
                (
                    GpuFastPlasticityMalformedField::RecurrentSynapseCountNonZero,
                    record.recurrent_synapse_count,
                ),
            ] {
                if actual == 0 {
                    malformed!(scalar(field, 1, 0));
                }
            }
            if record.recurrent_synapse_count >= record.synapse_count {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::RecurrentSynapseCountLessThanTotal,
                    u64::from(record.synapse_count.saturating_sub(1)),
                    u64::from(record.recurrent_synapse_count),
                ));
            }
            let current_learning_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
            if outcome.schema_version != current_learning_schema {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::OutcomeSchemaVersion,
                    u64::from(current_learning_schema),
                    u64::from(outcome.schema_version),
                ));
            }
            if outcome.active_activation_side > 1 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::OutcomeActiveActivationSideRange,
                    1,
                    u64::from(outcome.active_activation_side),
                ));
            }
            if outcome.active_activation_side != pending.active_activation_side {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::OutcomeActiveActivationSide,
                    u64::from(pending.active_activation_side),
                    u64::from(outcome.active_activation_side),
                ));
            }
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::OutcomeOrganismId,
                    pending.organism_id.as_slice(),
                    outcome.organism_id.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomePhenotypeHash,
                    pending.phenotype_hash.as_slice(),
                    outcome.phenotype_hash.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeDispatchGeneration,
                    pending.dispatch_generation.as_slice(),
                    outcome.dispatch_generation.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeOriginatingTick,
                    pending.originating_tick.as_slice(),
                    outcome.originating_tick.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeFrameDigest,
                    pending.frame_digest.as_slice(),
                    outcome.frame_digest.as_slice(),
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeCandidateFeatureDigest,
                    pending.candidate_feature_digest.as_slice(),
                    outcome.candidate_feature_digest.as_slice(),
                ),
            ] {
                if actual != expected {
                    malformed!(words(field, expected, actual));
                }
            }
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::OutcomeCandidateAndFamily,
                    pending.candidate_index_and_family,
                    outcome.selected_candidate_and_family,
                ),
                (
                    GpuFastPlasticityMalformedField::OutcomeActionId,
                    pending.action_id,
                    outcome.selected_action,
                ),
                (
                    GpuFastPlasticityMalformedField::PendingSchemaVersion,
                    current_learning_schema,
                    pending.schema_version,
                ),
            ] {
                if actual != expected {
                    malformed!(scalar(field, u64::from(expected), u64::from(actual)));
                }
            }
            let active_eligibility_generation = u64::from(pending.active_eligibility_generation[0])
                | (u64::from(pending.active_eligibility_generation[1]) << 32);
            let staging_eligibility_generation =
                u64::from(pending.staging_eligibility_generation[0])
                    | (u64::from(pending.staging_eligibility_generation[1]) << 32);
            let expected_staging = active_eligibility_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if staging_eligibility_generation != expected_staging {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::StagingEligibilityGeneration,
                    expected_staging,
                    staging_eligibility_generation,
                ));
            }
            for (field, actual) in [
                (
                    GpuFastPlasticityMalformedField::ActiveWeightGenerationNonZero,
                    entry.active_weight_generation,
                ),
                (
                    GpuFastPlasticityMalformedField::ReplayGenerationNonZero,
                    entry.replay_generation,
                ),
                (
                    GpuFastPlasticityMalformedField::TransactionGenerationNonZero,
                    entry.transaction_generation,
                ),
            ] {
                if actual == 0 {
                    malformed!(scalar(field, 1, 0));
                }
            }
            let replay_range = &entry.slot.word_ranges().replay_span_words;
            if replay_range.end < replay_range.start {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::ReplaySpanEndAtLeastStart,
                    u64::from(replay_range.start),
                    u64::from(replay_range.end),
                ));
            }
            let replay_span_words = replay_range.end - replay_range.start;
            if replay_span_words == 0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::ReplaySpanNonZero,
                    1,
                    0,
                ));
            }
            if replay_span_words % 4 != 0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::ReplaySpanMultipleOfFour,
                    0,
                    u64::from(replay_span_words % 4),
                ));
            }
            let decoder_synapse_count = record.synapse_count - record.recurrent_synapse_count;
            let replay_span_count = replay_span_words / 4;
            max_synapse_count = max_synapse_count.max(record.synapse_count);
            max_replay_span_count = max_replay_span_count.max(replay_span_count);
            let outcome_offset = crate::closed_loop_development::append_developmental_outcome(
                &mut frame_words,
                &outcome,
                entry.developmental_plasticity,
            )?;
            let header = GpuLearningHeader {
                schema_version: u32::from(SchemaVersions::CURRENT.learning.raw()),
                class_id: record.class_id,
                slot: record.slot,
                slot_generation: record.slot_generation,
                brain_slot_index: entry.slot.brain_slot_index(),
                active_activation_side: outcome.active_activation_side,
                dispatch_generation_lo: outcome.dispatch_generation[0],
                dispatch_generation_hi: outcome.dispatch_generation[1],
                candidate_count: 0,
                candidate_offset: 0,
                decoder_learning_input_offset: 0,
                selection_offset: record.diagnostic_offset,
                outcome_offset,
                recurrent_synapse_count: record.recurrent_synapse_count,
                decoder_synapse_count,
                decoder_input_stride: 0,
                pending_eligibility_offset: entry
                    .slot
                    .word_ranges()
                    .pending_eligibility_words
                    .start,
                scheduled_tile_visits: 0,
                scheduled_synapse_ops: 0,
                scheduled_work_checksum: 0,
            };
            let dispatch_base =
                row * GPU_ACTIVE_DISPATCH_ROW_WORDS + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
            dispatch_words[dispatch_base..dispatch_base + GPU_LEARNING_HEADER_WORDS]
                .copy_from_slice(header.words());
        }
        let readback_bytes = entries
            .len()
            .checked_mul(GPU_FAST_PLASTICITY_COMMIT_BYTES)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if dispatch_words.len() > buffers.dispatch_capacity_words()
            || frame_words.len() > buffers.frame_payload_capacity_words()
            || readback_bytes as u64 > buffers.compact_readback_capacity_bytes()
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let synapse_groups = max_synapse_count.div_ceil(WORKGROUP_SIZE);
        let replay_groups = max_replay_span_count.div_ceil(WORKGROUP_SIZE);
        if synapse_groups == 0
            || replay_groups == 0
            || synapse_groups > self.max_compute_workgroups_per_dimension
            || replay_groups > self.max_compute_workgroups_per_dimension
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        #[cfg(feature = "gpu-tests")]
        let fault_buffer = if let Some(faults) = &faults {
            let entry = entries
                .iter()
                .find(|entry| {
                    entry.slot.record().slot == faults.slot
                        && entry.slot.record().slot_generation == faults.generation
                })
                .ok_or(GpuClosedLoopError::StaleOrForeignHandle)?;
            let ranges = entry.slot.word_ranges();
            for (offset, _) in faults.before_apply.iter().chain(&faults.before_replay) {
                let end = offset
                    .checked_add(1)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                if ![
                    &ranges.recurrent_eligibility_words,
                    &ranges.recurrent_eligibility_bank_1_words,
                    &ranges.decoder_eligibility_words,
                    &ranges.decoder_eligibility_bank_1_words,
                    &ranges.replay_span_words,
                ]
                .iter()
                .any(|range| *offset >= range.start && end <= range.end)
                {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
            }
            let values = faults
                .before_apply
                .iter()
                .chain(&faults.before_replay)
                .map(|(_, value)| *value)
                .collect::<Vec<_>>();
            use wgpu::util::DeviceExt;
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("closed-loop-test-plasticity-faults"),
                    contents: bytemuck::cast_slice(&values),
                    usage: wgpu::BufferUsages::COPY_SRC,
                }),
            )
        } else {
            None
        };
        let neural = buffers.neural_buffers();
        queue.write_buffer(neural[4], 0, bytemuck::cast_slice(&dispatch_words));
        queue.write_buffer(neural[5], 0, bytemuck::cast_slice(&frame_words));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-fast-plasticity-batch"),
        });
        {
            let _timestamp_start = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-fast-plasticity-timestamp-start"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: timestamp.query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,
                }),
            });
        }
        let stages = [
            (
                "closed-loop-initialize-fast-plasticity-pass",
                &self.kernels.initialize_fast_plasticity_pipeline,
                1,
            ),
            (
                "closed-loop-apply-fast-plasticity-pass",
                &self.kernels.apply_fast_plasticity_pipeline,
                synapse_groups,
            ),
            (
                "closed-loop-capture-fast-plasticity-replay-pass",
                &self.kernels.capture_fast_plasticity_replay_pipeline,
                replay_groups,
            ),
            (
                "closed-loop-finalize-fast-plasticity-pass",
                &self.kernels.finalize_fast_plasticity_pipeline,
                1,
            ),
        ];
        #[cfg(feature = "gpu-tests")]
        let has_faults = faults.is_some() && fault_buffer.is_some();
        #[cfg(not(feature = "gpu-tests"))]
        let has_faults = false;
        if !has_faults {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-fast-plasticity-fused-pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            for (_, pipeline, groups) in stages {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups, rows, 1);
            }
        } else {
            for (label, pipeline, groups) in stages {
                #[cfg(feature = "gpu-tests")]
                if let (Some(faults), Some(source)) = (&faults, &fault_buffer) {
                    let writes = match label {
                        "closed-loop-apply-fast-plasticity-pass" => Some((0, &faults.before_apply)),
                        "closed-loop-capture-fast-plasticity-replay-pass" => {
                            Some((faults.before_apply.len(), &faults.before_replay))
                        }
                        _ => None,
                    };
                    if let Some((base, writes)) = writes {
                        for (index, (offset, _)) in writes.iter().enumerate() {
                            encoder.copy_buffer_to_buffer(
                                source,
                                ((base + index) as u64) * 4,
                                neural[6],
                                u64::from(*offset) * 4,
                                4,
                            );
                        }
                    }
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(groups, rows, 1);
            }
        }
        {
            let _timestamp_end = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-fast-plasticity-timestamp-end"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: timestamp.query_set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                }),
            });
        }
        encoder.resolve_query_set(timestamp.query_set, 0..2, timestamp.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(
            timestamp.resolve_buffer,
            0,
            timestamp.readback_buffer,
            0,
            16,
        );
        for (row, entry) in entries.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                neural[6],
                u64::from(entry.slot.record().diagnostic_offset) * 4,
                buffers.compact_readback(),
                (row * GPU_FAST_PLASTICITY_COMMIT_BYTES) as u64,
                GPU_FAST_PLASTICITY_COMMIT_BYTES as u64,
            );
        }
        let command_buffer = encoder.finish();
        let (sender, receiver) = mpsc::channel();
        command_buffer.map_buffer_on_submit(
            buffers.compact_readback(),
            wgpu::MapMode::Read,
            0..readback_bytes as u64,
            move |result| {
                let _ = sender.send(result);
            },
        );
        let (timestamp_sender, timestamp_receiver) = mpsc::channel();
        command_buffer.map_buffer_on_submit(
            timestamp.readback_buffer,
            wgpu::MapMode::Read,
            0..16,
            move |result| {
                let _ = timestamp_sender.send(result);
            },
        );
        *submission_started = true;
        let submission = queue.submit(Some(command_buffer));
        if device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .is_err()
            || receiver.recv().ok().and_then(Result::ok).is_none()
            || timestamp_receiver
                .recv()
                .ok()
                .and_then(Result::ok)
                .is_none()
        {
            buffers.compact_readback().unmap();
            timestamp.readback_buffer.unmap();
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let timestamp_mapped = timestamp.readback_buffer.slice(..16).get_mapped_range();
        let timestamp_begin = u64::from_le_bytes(
            timestamp_mapped[0..8]
                .try_into()
                .map_err(|_| GpuClosedLoopError::SubmissionFailed)?,
        );
        let timestamp_end = u64::from_le_bytes(
            timestamp_mapped[8..16]
                .try_into()
                .map_err(|_| GpuClosedLoopError::SubmissionFailed)?,
        );
        drop(timestamp_mapped);
        timestamp.readback_buffer.unmap();
        let timestamp_delta_ticks = timestamp_end
            .checked_sub(timestamp_begin)
            .filter(|ticks| *ticks != 0)
            .ok_or(GpuClosedLoopError::SubmissionFailed)?;
        let mapped = buffers
            .compact_readback()
            .slice(..readback_bytes as u64)
            .get_mapped_range();
        let words = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
        drop(mapped);
        buffers.compact_readback().unmap();
        if words.len() != entries.len() * GPU_FAST_PLASTICITY_COMMIT_WORDS {
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let mut records = Vec::with_capacity(entries.len());
        for (row, entry) in words
            .as_chunks::<GPU_FAST_PLASTICITY_COMMIT_WORDS>()
            .0
            .iter()
            .zip(entries)
        {
            let record = match GpuFastPlasticityCommitRecord::from_words(row) {
                Ok(record) => record,
                Err(GpuClosedLoopError::MalformedUpload) => {
                    malformed!(GpuFastPlasticityMalformedReceipt::scalar(
                        GpuFastPlasticityMalformedField::CommitRecordWordCount,
                        GPU_FAST_PLASTICITY_COMMIT_WORDS as u64,
                        row.len() as u64,
                    ))
                }
                Err(error) => return Err(error),
            };
            if let Some(actual) = record.guard_rejection_payload() {
                malformed!(GpuFastPlasticityMalformedReceipt {
                    field: GpuFastPlasticityMalformedField::CommitGuardRejected,
                    expected: [0; 4],
                    actual,
                });
            }
            let expected_fast = entry
                .active_weight_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let expected_replay = entry
                .replay_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let expected_transaction = entry
                .transaction_generation
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let expected_eligibility = u64::from(entry.pending.staging_eligibility_generation[0])
                | (u64::from(entry.pending.staging_eligibility_generation[1]) << 32);
            let max_abs_delta = record.max_abs_delta();
            let scalar = GpuFastPlasticityMalformedReceipt::scalar;
            for (field, expected, actual) in [
                (
                    GpuFastPlasticityMalformedField::CommitSchemaVersion,
                    u64::from(SchemaVersions::CURRENT.learning.raw()),
                    u64::from(record.schema_version),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitSlot,
                    u64::from(entry.slot.record().slot),
                    u64::from(record.slot),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitSlotGeneration,
                    u64::from(entry.slot.record().slot_generation),
                    u64::from(record.slot_generation),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitStatus,
                    1,
                    u64::from(record.status),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitInputFastGeneration,
                    entry.active_weight_generation,
                    record.input_fast_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitOutputFastGeneration,
                    expected_fast,
                    record.output_fast_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitOutputEligibilityGeneration,
                    expected_eligibility,
                    record.output_eligibility_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitReplayGeneration,
                    expected_replay,
                    record.replay_generation(),
                ),
                (
                    GpuFastPlasticityMalformedField::CommitTransactionGeneration,
                    expected_transaction,
                    record.transaction_generation(),
                ),
            ] {
                if actual != expected {
                    malformed!(scalar(field, expected, actual));
                }
            }
            if record.fast_weights_changed > entry.slot.record().synapse_count {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitFastWeightsChangedRange,
                    u64::from(entry.slot.record().synapse_count),
                    u64::from(record.fast_weights_changed),
                ));
            }
            if !max_abs_delta.is_finite() {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitMaxAbsDeltaFinite,
                    1,
                    0,
                ));
            }
            if max_abs_delta < 0.0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitMaxAbsDeltaNonNegative,
                    0_f32.to_bits().into(),
                    max_abs_delta.to_bits().into(),
                ));
            }
            if record.fast_weights_changed == 0 && max_abs_delta != 0.0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitZeroChangeDelta,
                    0_f32.to_bits().into(),
                    max_abs_delta.to_bits().into(),
                ));
            }
            if record.fast_weights_changed > 0 && max_abs_delta <= 0.0 {
                malformed!(scalar(
                    GpuFastPlasticityMalformedField::CommitPositiveChangeDelta,
                    0_f32.to_bits().into(),
                    max_abs_delta.to_bits().into(),
                ));
            }
            records.push(record);
        }
        Ok(GpuTimedFastPlasticityResult {
            records,
            timestamp_delta_ticks,
        })
    }

    #[cfg(feature = "gpu-tests")]
    pub fn discard_pending_eligibility_for_hardware_diagnostic(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuClassBucketBuffers,
        slot: &GpuBrainSlot,
        pending: &GpuPendingEligibilityRecord,
        expected_transaction_generation: u64,
    ) -> Result<GpuEligibilityDiscardRecord, GpuClosedLoopError> {
        self.discard_pending_eligibility(
            device,
            queue,
            buffers,
            slot,
            pending,
            expected_transaction_generation,
        )
    }

    pub(crate) fn discard_pending_eligibility(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &impl ClosedLoopBufferSet,
        slot: &GpuBrainSlot,
        pending: &GpuPendingEligibilityRecord,
        expected_transaction_generation: u64,
    ) -> Result<GpuEligibilityDiscardRecord, GpuClosedLoopError> {
        let selection_words = u32::try_from(crate::GPU_SELECTION_RECORD_BYTES / 4)
            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
        let selection_bytes = crate::GPU_SELECTION_RECORD_BYTES as u64;
        self.authority.ensure_healthy()?;
        if self.authority.pending.is_some()
            || buffers.ownership_token() != self.bucket_ownership_token
            || buffers.buffer_set_token() != self.buffer_set_token
            || slot.record().slot != slot.brain_slot_index()
            || slot.record().slot != pending.slot
            || slot.record().slot_generation != pending.slot_generation
            || slot
                .record()
                .selection_offset
                .checked_add(selection_words)
                .is_none()
            || expected_transaction_generation == 0
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        let next_transaction_generation = expected_transaction_generation
            .checked_add(1)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let recurrent_synapse_count = slot.record().recurrent_synapse_count;
        let decoder_synapse_count = slot
            .record()
            .synapse_count
            .checked_sub(recurrent_synapse_count)
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        if recurrent_synapse_count == 0 || decoder_synapse_count == 0 {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let header = GpuLearningHeader {
            schema_version: u32::from(SchemaVersions::CURRENT.learning.raw()),
            class_id: slot.record().class_id,
            slot: slot.record().slot,
            slot_generation: slot.record().slot_generation,
            brain_slot_index: slot.brain_slot_index(),
            active_activation_side: pending.active_activation_side,
            dispatch_generation_lo: pending.dispatch_generation[0],
            dispatch_generation_hi: pending.dispatch_generation[1],
            candidate_count: 0,
            candidate_offset: 0,
            decoder_learning_input_offset: 0,
            selection_offset: slot.record().selection_offset,
            outcome_offset: 0,
            recurrent_synapse_count,
            decoder_synapse_count,
            decoder_input_stride: 0,
            pending_eligibility_offset: slot.word_ranges().pending_eligibility_words.start,
            scheduled_tile_visits: 0,
            scheduled_synapse_ops: 0,
            scheduled_work_checksum: 0,
        };
        let mut dispatch_words = vec![0_u32; GPU_ACTIVE_DISPATCH_ROW_WORDS];
        dispatch_words[GPU_PERCEPTION_DISPATCH_ROW_WORDS
            ..GPU_PERCEPTION_DISPATCH_ROW_WORDS + GPU_LEARNING_HEADER_WORDS]
            .copy_from_slice(header.words());
        if dispatch_words.len() > buffers.dispatch_capacity_words()
            || crate::GPU_PENDING_ELIGIBILITY_WORDS > buffers.frame_payload_capacity_words()
            || buffers.compact_readback_capacity_bytes() < selection_bytes
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let neural = buffers.neural_buffers();
        queue.write_buffer(neural[4], 0, bytemuck::cast_slice(&dispatch_words));
        queue.write_buffer(neural[5], 0, bytemuck::cast_slice(pending.words()));
        let total_groups = slot.record().synapse_count.div_ceil(WORKGROUP_SIZE);
        if total_groups == 0 || total_groups > self.max_compute_workgroups_per_dimension {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-discard-pending-eligibility"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-discard-eligibility-arrays-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.kernels.discard_pending_eligibility_arrays_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(total_groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-finalize-discard-eligibility-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.kernels.finalize_discard_pending_eligibility_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            neural[6],
            u64::from(slot.record().selection_offset) * 4,
            buffers.compact_readback(),
            0,
            selection_bytes,
        );
        let command_buffer = encoder.finish();
        let (sender, receiver) = mpsc::channel();
        command_buffer.map_buffer_on_submit(
            buffers.compact_readback(),
            wgpu::MapMode::Read,
            0..selection_bytes,
            move |result| {
                let _ = sender.send(result);
            },
        );
        let submission = queue.submit(Some(command_buffer));
        if device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .is_err()
            || receiver.recv().ok().and_then(Result::ok).is_none()
        {
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let mapped = buffers
            .compact_readback()
            .slice(..selection_bytes)
            .get_mapped_range();
        let words = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
        drop(mapped);
        buffers.compact_readback().unmap();
        let discard_words = std::mem::size_of::<GpuEligibilityDiscardRecord>() / 4;
        let record = GpuEligibilityDiscardRecord::from_words(
            words
                .get(..discard_words)
                .ok_or(GpuClosedLoopError::SubmissionFailed)?,
        )?;
        if record.schema_version != u32::from(SchemaVersions::CURRENT.learning.raw())
            || record.slot != slot.record().slot
            || record.slot_generation != slot.record().slot_generation
            || record.status != 1
            || record.active_eligibility_bank > 1
            || record.reserved != 0
            || record.active_eligibility_generation()
                != (u64::from(pending.active_eligibility_generation[0])
                    | (u64::from(pending.active_eligibility_generation[1]) << 32))
            || record.discarded_staging_generation()
                != (u64::from(pending.staging_eligibility_generation[0])
                    | (u64::from(pending.staging_eligibility_generation[1]) << 32))
            || record.transaction_generation() != next_transaction_generation
        {
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        Ok(record)
    }

    /// Records this class's complete closed-loop work and copies only the
    /// bounded winner/eligibility and GPU-authored speech receipt into readback.
    pub(crate) fn record_staged_closed_loop(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
    ) -> Result<u64, GpuClosedLoopError> {
        self.record_staged_closed_loop_inner(encoder, buffers, batch, None)
    }

    pub(crate) fn record_staged_closed_loop_with_selector_diagnostics(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
        selector_readback: &wgpu::Buffer,
    ) -> Result<u64, GpuClosedLoopError> {
        self.record_staged_closed_loop_inner(encoder, buffers, batch, Some(selector_readback))
    }

    fn record_staged_closed_loop_inner(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
        selector_readback: Option<&wgpu::Buffer>,
    ) -> Result<u64, GpuClosedLoopError> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        let readback_bytes = self.readback_bytes(buffers, batch)?;
        self.authority.record_encode(batch.authority_nonce)?;
        let result = (|| {
            match selector_readback {
                Some(readback) => {
                    self.record_pre_context_compute_pass(encoder, batch)?;
                    self.record_selector_logit_copy(encoder, buffers, batch, readback, false)?;
                    self.record_post_context_compute_pass(encoder, batch)?;
                    self.record_selector_logit_copy(encoder, buffers, batch, readback, true)?;
                }
                None => self.record_staged_compute_pass(encoder, batch)?,
            }
            self.authority.record_recurrent(batch.authority_nonce)?;
            self.authority.record_selection(batch.authority_nonce)?;
            self.authority.record_eligibility(batch.authority_nonce)?;
            let neural = buffers.neural_buffers();
            for (row, (selection_offset, speech_payload_offset)) in batch
                .selection_offsets
                .iter()
                .zip(&batch.speech_payload_offsets)
                .enumerate()
            {
                let readback_base = row as u64 * GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64;
                encoder.copy_buffer_to_buffer(
                    neural[6],
                    u64::from(*selection_offset) * 4,
                    buffers.compact_readback(),
                    readback_base,
                    crate::GPU_SELECTION_RECORD_BYTES as u64,
                );
                encoder.copy_buffer_to_buffer(
                    neural[6],
                    u64::from(*speech_payload_offset) * 4,
                    buffers.compact_readback(),
                    readback_base + crate::GPU_SELECTION_RECORD_BYTES as u64,
                    crate::GPU_SPEECH_PAYLOAD_RECORD_BYTES as u64,
                );
            }
            Ok(readback_bytes)
        })();
        if result.is_err() {
            self.authority.recording_failed(batch.authority_nonce)?;
        }
        result
    }

    fn record_pre_context_compute_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("closed-loop-selector-diagnostic-pre-context"),
            timestamp_writes: None,
        });
        self.record_encode(&mut pass, batch)?;
        self.record_microsteps(&mut pass, batch)?;
        self.record_decode_candidates(&mut pass, batch)
    }

    fn record_post_context_compute_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("closed-loop-selector-diagnostic-post-context"),
            timestamp_writes: None,
        });
        self.record_context_select(&mut pass, batch)?;
        self.record_eligibility(&mut pass, batch)
    }

    fn record_selector_logit_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
        readback: &wgpu::Buffer,
        final_logits: bool,
    ) -> Result<(), GpuClosedLoopError> {
        let logit_words = batch
            .headers
            .iter()
            .try_fold(0_u64, |words, header| {
                words.checked_add(u64::from(header.candidate_count))
            })
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let logit_bytes = logit_words
            .checked_mul(4)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let phase_base = if final_logits { logit_bytes } else { 0 };
        let neural = buffers.neural_buffers();
        let mut destination = phase_base;
        for (header, source_word) in batch.headers.iter().zip(&batch.candidate_logit_offsets) {
            let bytes = u64::from(header.candidate_count)
                .checked_mul(4)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            encoder.copy_buffer_to_buffer(
                neural[6],
                u64::from(*source_word) * 4,
                readback,
                destination,
                bytes,
            );
            destination = destination
                .checked_add(bytes)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        }
        if final_logits {
            let mut detail_destination = logit_bytes
                .checked_mul(2)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            for (source_word, word_count) in batch
                .selector_diagnostic_offsets
                .iter()
                .zip(&batch.selector_diagnostic_word_counts)
            {
                let words = u64::from(*word_count);
                let bytes = words
                    .checked_mul(4)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                encoder.copy_buffer_to_buffer(
                    neural[5],
                    u64::from(*source_word) * 4,
                    readback,
                    detail_destination,
                    bytes,
                );
                detail_destination = detail_destination
                    .checked_add(bytes)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            }
        }
        Ok(())
    }

    fn record_staged_compute_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("closed-loop-authoritative-compute-pass"),
            timestamp_writes: None,
        });
        self.record_encode(&mut pass, batch)?;
        self.record_microsteps(&mut pass, batch)?;
        self.record_decode_select(&mut pass, batch)?;
        self.record_eligibility(&mut pass, batch)?;
        Ok(())
    }

    pub(crate) fn register_compact_mapping(
        &self,
        command_buffer: &wgpu::CommandBuffer,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
    ) -> Result<GpuCompactMapTicket, GpuClosedLoopError> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        self.authority.require_stage(
            batch.authority_nonce,
            BatchLifecycleStage::EligibilityRecorded,
        )?;
        let readback_bytes = self.readback_bytes(buffers, batch)?;
        let (sender, receiver) = mpsc::channel();
        command_buffer.map_buffer_on_submit(
            buffers.compact_readback(),
            wgpu::MapMode::Read,
            0..readback_bytes,
            move |result| {
                let _ = sender.send(result);
            },
        );
        Ok(GpuCompactMapTicket { receiver })
    }

    pub(crate) fn register_selector_diagnostic_mapping(
        &self,
        command_buffer: &wgpu::CommandBuffer,
        readback: &wgpu::Buffer,
        batch: &GpuActiveBatchUpload,
    ) -> Result<GpuCompactMapTicket, GpuClosedLoopError> {
        let bytes = batch.selector_diagnostic_bytes()?;
        let (sender, receiver) = mpsc::channel();
        command_buffer.map_buffer_on_submit(
            readback,
            wgpu::MapMode::Read,
            0..bytes,
            move |result| {
                let _ = sender.send(result);
            },
        );
        Ok(GpuCompactMapTicket { receiver })
    }

    pub(crate) fn decode_mapped_selector_diagnostics(
        &self,
        readback: &wgpu::Buffer,
        batch: &GpuActiveBatchUpload,
    ) -> Result<Vec<GpuSelectorLogitCapture>, GpuClosedLoopError> {
        let bytes = batch.selector_diagnostic_bytes()?;
        let mapped = readback.slice(..bytes).get_mapped_range();
        let words: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        let logit_words = batch
            .headers
            .iter()
            .try_fold(0_usize, |words, header| {
                words.checked_add(usize::try_from(header.candidate_count).ok()?)
            })
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if words.len() < logit_words * 2 {
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let (pre, rest) = words.split_at(logit_words);
        let (final_logits, details) = rest.split_at(logit_words);
        let mut captures = Vec::with_capacity(batch.row_count());
        let mut cursor = 0_usize;
        let mut detail_cursor = 0_usize;
        for (row, header) in batch.headers.iter().enumerate() {
            let count = usize::try_from(header.candidate_count)
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
            let end = cursor
                .checked_add(count)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if end > logit_words {
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
            let detail_count = usize::try_from(batch.selector_diagnostic_word_counts[row])
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
            let detail_end = detail_cursor
                .checked_add(detail_count)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if detail_end > details.len() {
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
            #[cfg(feature = "training-rollout")]
            if header.reserved & crate::training_rollout::TRAINING_PAYLOAD_TAG != 0 {
                if detail_count
                    != header.candidate_count as usize
                        * batch.learning_headers[row].decoder_input_stride as usize
                    || !batch.selector_diagnostic_requests[row].is_empty()
                {
                    return Err(GpuClosedLoopError::SubmissionFailed);
                }
                captures.push(GpuSelectorLogitCapture {
                    training_decoder_input_bits: details[detail_cursor..detail_end].to_vec(),
                    pre_context_logit_bits: pre[cursor..end].to_vec(),
                    final_logit_bits: final_logits[cursor..end].to_vec(),
                    requested_candidate_indices: Vec::new(),
                    contributions: Vec::new(),
                });
                cursor = end;
                detail_cursor = detail_end;
                continue;
            }
            let block = &details[detail_cursor..detail_end];
            let requested = &batch.selector_diagnostic_requests[row];
            if block.first().copied()
                != Some(
                    u32::try_from(requested.len())
                        .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?,
                )
            {
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
            let mut contributions = Vec::with_capacity(requested.len());
            let mut expected_detail_offset = 1_usize
                .checked_add(
                    requested
                        .len()
                        .checked_mul(GPU_SELECTOR_DIAGNOSTIC_REQUEST_WORDS)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
                )
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            for (request_index, candidate_index) in requested.iter().enumerate() {
                let control = 1 + request_index * GPU_SELECTOR_DIAGNOSTIC_REQUEST_WORDS;
                let encoded_candidate = u16::try_from(block[control])
                    .map_err(|_| GpuClosedLoopError::SubmissionFailed)?;
                let offset = usize::try_from(block[control + 1])
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                let synapse_count = usize::try_from(block[control + 2])
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                let expected_synapses = usize::try_from(
                    batch.selector_diagnostic_family_synapse_counts[row]
                        [usize::from(*candidate_index)],
                )
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                if encoded_candidate != *candidate_index
                    || offset != expected_detail_offset
                    || synapse_count != expected_synapses
                {
                    return Err(GpuClosedLoopError::SubmissionFailed);
                }
                let word_count = synapse_count
                    .checked_mul(GPU_SELECTOR_DIAGNOSTIC_RECORD_WORDS)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                let contribution_end = offset
                    .checked_add(word_count)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                if contribution_end > block.len() {
                    return Err(GpuClosedLoopError::SubmissionFailed);
                }
                contributions.push(GpuSelectorCandidateContributionCapture {
                    candidate_index: *candidate_index,
                    synapse_words: block[offset..contribution_end].to_vec(),
                });
                expected_detail_offset = contribution_end;
            }
            if expected_detail_offset != block.len() {
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
            captures.push(GpuSelectorLogitCapture {
                #[cfg(feature = "training-rollout")]
                training_decoder_input_bits: Vec::new(),
                pre_context_logit_bits: pre[cursor..end].to_vec(),
                final_logit_bits: final_logits[cursor..end].to_vec(),
                requested_candidate_indices: requested.clone(),
                contributions,
            });
            cursor = end;
            detail_cursor = detail_end;
        }
        if cursor != logit_words || detail_cursor != details.len() {
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        Ok(captures)
    }

    /// Copies and validates compact GPU records but deliberately leaves the
    /// class active-side authority unchanged until `commit_validated_batch`.
    pub(crate) fn decode_validate_mapped_records(
        &mut self,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
    ) -> Result<GpuValidatedClassBatch, GpuClosedLoopError> {
        self.decode_validate_mapped_records_inner(buffers, batch, None)
    }

    pub(crate) fn decode_validate_mapped_records_with_diagnostic(
        &mut self,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
        diagnostic: &mut GpuDecodeMappedRecordsDiagnostic,
    ) -> Result<GpuValidatedClassBatch, GpuClosedLoopError> {
        self.decode_validate_mapped_records_inner(buffers, batch, Some(diagnostic))
    }

    fn decode_validate_mapped_records_inner(
        &mut self,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
        mut diagnostic: Option<&mut GpuDecodeMappedRecordsDiagnostic>,
    ) -> Result<GpuValidatedClassBatch, GpuClosedLoopError> {
        if let Err(error) = self.validate_buffers_and_dispatch(buffers, batch) {
            if matches!(error, GpuClosedLoopError::SubmissionFailed) {
                if let Some(diagnostic) = diagnostic.as_deref_mut() {
                    diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::AuthorityPoisoned);
                }
            }
            return Err(error);
        }
        if let Err(error) = self.authority.require_stage(
            batch.authority_nonce,
            BatchLifecycleStage::EligibilityRecorded,
        ) {
            if matches!(error, GpuClosedLoopError::SubmissionFailed) {
                if let Some(diagnostic) = diagnostic.as_deref_mut() {
                    diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::AuthorityPoisoned);
                }
            }
            return Err(error);
        }
        let readback_bytes = self.readback_bytes(buffers, batch)?;
        let mapped = buffers
            .compact_readback()
            .slice(..readback_bytes)
            .get_mapped_range();
        let words: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buffers.compact_readback().unmap();
        let row_words = GPU_CLOSED_LOOP_TICK_READBACK_BYTES / 4;
        let expected_words = batch.row_count() * row_words;
        if words.len() != expected_words {
            if let Some(diagnostic) = diagnostic.as_deref_mut() {
                diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::CompactWordCount);
                diagnostic.expected_words = Some(expected_words);
                diagnostic.actual_words = Some(words.len());
            }
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let selection_words = crate::GPU_SELECTION_RECORD_BYTES / 4;
        let mut records = Vec::with_capacity(batch.row_count());
        let mut speech_payloads = Vec::with_capacity(batch.row_count());
        let mut factorized_motor_candidates = Vec::with_capacity(batch.row_count());
        for (index, row) in words.chunks_exact(row_words).enumerate() {
            records.push(GpuSelectionRecord::from_words(&row[..selection_words])?);
            let speech_record = GpuSpeechPayloadRecord::from_words(&row[selection_words..])?;
            let mode = *batch
                .joint_motor_modes
                .get(index)
                .ok_or(GpuClosedLoopError::MalformedUpload)?;
            let successful = records[index].status == 3;
            let expected_marker = if mode != 0 && successful {
                crate::GPU_JOINT_SELECTION_V1_MARKER
            } else {
                0
            };
            if speech_record.reserved[1] & 0xffff_0000 != expected_marker {
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
            factorized_motor_candidates.push(speech_record.factorized_motor_candidates());
            speech_payloads.push(decode_speech_payload_record(speech_record)?);
        }
        #[cfg(feature = "gpu-tests")]
        if let Some((slot, generation)) = self.force_all_invalid_slot.take() {
            let record = records
                .iter_mut()
                .find(|record| record.slot == slot && record.slot_generation == generation)
                .ok_or(GpuClosedLoopError::StaleOrForeignHandle)?;
            record.candidate_index = u32::MAX;
            record.logit_bits = 0;
            record.confidence_q16 = 0;
            record.status = 2;
        }
        if let Some(failure) = self.first_selection_validation_failure(batch, &records) {
            if let Some(diagnostic) = diagnostic.as_deref_mut() {
                diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::SelectionValidation);
                diagnostic.selection_failure = Some(failure);
            }
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        if !self.validate_speech_payloads(
            batch,
            &records,
            &speech_payloads,
            &factorized_motor_candidates,
        ) {
            if let Some(diagnostic) = diagnostic.as_deref_mut() {
                diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::SpeechValidation);
            }
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        if !self.validate_factorized_motor_candidates(batch, &factorized_motor_candidates) {
            if let Some(diagnostic) = diagnostic.as_deref_mut() {
                diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::FactorizedValidation);
            }
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let pending_records = match self.build_pending_eligibility_records(batch, &records) {
            Some(records) => records,
            None => {
                if let Some(diagnostic) = diagnostic {
                    diagnostic.substage = Some(GpuDecodeMappedRecordsSubstage::PendingEligibility);
                }
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
        };
        #[cfg(feature = "gpu-tests")]
        let mut pending_records = pending_records;
        #[cfg(feature = "gpu-tests")]
        if let Some((slot, generation)) = self.force_pending_identity_mismatch_slot.take() {
            let pending = records
                .iter()
                .zip(&mut pending_records)
                .find_map(|(record, pending)| {
                    (record.slot == slot && record.slot_generation == generation).then_some(pending)
                })
                .ok_or(GpuClosedLoopError::StaleOrForeignHandle)?;
            pending.phenotype_hash[0] ^= 1;
        }
        let final_sides = batch
            .headers
            .iter()
            .zip(&records)
            .map(|(header, record)| {
                (
                    header.brain_slot_index,
                    header.slot_generation,
                    record.active_activation_side,
                )
            })
            .collect();
        for record in &mut records {
            if record.status == 3 {
                record.status = 1;
            }
        }
        Ok(GpuValidatedClassBatch {
            bucket_ownership_token: self.bucket_ownership_token,
            authority_nonce: batch.authority_nonce,
            records,
            speech_payloads,
            factorized_motor_candidates,
            pending_records,
            final_sides,
            readback_bytes,
        })
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn force_all_invalid_record_for_test(&mut self, slot: u32, generation: u32) {
        self.force_all_invalid_slot = Some((slot, generation));
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn force_pending_identity_mismatch_for_test(&mut self, slot: u32, generation: u32) {
        self.force_pending_identity_mismatch_slot = Some((slot, generation));
    }

    pub(crate) fn commit_validated_batch(
        &mut self,
        validated: GpuValidatedClassBatch,
    ) -> Result<GpuCommittedClassBatch, GpuClosedLoopError> {
        if validated.bucket_ownership_token != self.bucket_ownership_token {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        self.authority
            .submission_succeeded(validated.authority_nonce, &validated.final_sides)?;
        Ok(GpuCommittedClassBatch {
            records: validated.records,
            speech_payloads: validated.speech_payloads,
            factorized_motor_candidates: validated.factorized_motor_candidates,
            pending_records: validated.pending_records,
            readback_bytes: validated.readback_bytes,
        })
    }

    pub(crate) fn prevalidate_commit_validated_batch(
        &self,
        validated: &GpuValidatedClassBatch,
    ) -> Result<(), GpuClosedLoopError> {
        if validated.bucket_ownership_token != self.bucket_ownership_token {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        self.authority
            .prevalidate_submission_succeeded(validated.authority_nonce)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn submit_encode_and_microsteps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &GpuActiveBatchUpload,
    ) -> Result<GpuRecurrentDispatchReceipt, GpuClosedLoopError> {
        self.validate_recurrent_diagnostic_batch(batch)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-authoritative-batch"),
        });
        self.authority.record_encode(batch.authority_nonce)?;
        let recorded = (|| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-recurrent-diagnostic-compute-pass"),
                timestamp_writes: None,
            });
            self.record_encode(&mut pass, batch)?;
            self.record_microsteps(&mut pass, batch)
        })();
        let max_microsteps = match recorded {
            Ok(max_microsteps) => max_microsteps,
            Err(error) => {
                self.authority.recording_failed(batch.authority_nonce)?;
                return Err(error);
            }
        };
        self.authority.record_recurrent(batch.authority_nonce)?;
        let submission = queue.submit(Some(encoder.finish()));
        if device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .is_err()
        {
            self.authority
                .submission_indeterminate(batch.authority_nonce)?;
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let final_sides = batch
            .headers
            .iter()
            .map(|header| {
                Ok((
                    header.brain_slot_index,
                    header.slot_generation,
                    Self::final_activation_side(
                        header.active_activation_side,
                        header.microstep_count,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>, GpuClosedLoopError>>()?;
        self.authority
            .recurrent_diagnostic_succeeded(batch.authority_nonce, &final_sides)?;
        Ok(GpuRecurrentDispatchReceipt {
            max_microsteps_dispatched: max_microsteps,
            initial_activation_sides: batch
                .headers
                .iter()
                .map(|header| header.active_activation_side)
                .collect(),
            row_microstep_counts: batch
                .headers
                .iter()
                .map(|header| header.microstep_count)
                .collect(),
        })
    }

    pub async fn submit_closed_loop_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuClassBucketBuffers,
        batch: &GpuActiveBatchUpload,
    ) -> Result<
        (
            Vec<GpuSelectionRecord>,
            Vec<GpuPendingEligibilityRecord>,
            u64,
        ),
        GpuClosedLoopError,
    > {
        self.write_staged_uploads(queue, buffers, batch)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-authoritative-frame"),
        });
        self.record_staged_closed_loop(&mut encoder, buffers, batch)?;
        let command_buffer = encoder.finish();
        let map_ticket = self.register_compact_mapping(&command_buffer, buffers, batch)?;
        let submission = queue.submit(Some(command_buffer));
        let poll_result = device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        });
        if poll_result.is_err() || !map_ticket.mapping_succeeded() {
            self.mark_post_submit_poison(batch)?;
            buffers.compact_readback().unmap();
            return Err(GpuClosedLoopError::SubmissionFailed);
        }
        let validated = match self.decode_validate_mapped_records(buffers, batch) {
            Ok(validated) => validated,
            Err(_) => {
                self.mark_post_submit_poison(batch)?;
                return Err(GpuClosedLoopError::SubmissionFailed);
            }
        };
        let committed = self.commit_validated_batch(validated)?;
        Ok((
            committed.records,
            committed.pending_records,
            committed.readback_bytes,
        ))
    }

    fn record_eligibility<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        let rows =
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        let recurrent_synapses = batch
            .learning_headers
            .iter()
            .map(|header| header.recurrent_synapse_count)
            .max()
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        let decoder_synapses = batch
            .learning_headers
            .iter()
            .map(|header| header.decoder_synapse_count)
            .max()
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        let recurrent_groups = recurrent_synapses.div_ceil(WORKGROUP_SIZE);
        let decoder_groups = decoder_synapses.div_ceil(WORKGROUP_SIZE);
        if recurrent_groups == 0
            || decoder_groups == 0
            || recurrent_groups > self.max_compute_workgroups_per_dimension
            || decoder_groups > self.max_compute_workgroups_per_dimension
            || rows > self.max_compute_workgroups_per_dimension
        {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        pass.set_pipeline(&self.kernels.prevalidate_eligibility_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        pass.set_pipeline(&self.kernels.recurrent_eligibility_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(recurrent_groups, rows, 1);
        pass.set_pipeline(&self.kernels.decoder_eligibility_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(decoder_groups, rows, 1);
        pass.set_pipeline(&self.kernels.finalize_pending_eligibility_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        Ok(())
    }

    fn record_decode_select<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        self.record_decode_candidates(pass, batch)?;
        self.record_context_select(pass, batch)
    }

    fn record_decode_candidates<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        let rows =
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        pass.set_pipeline(&self.kernels.decode_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        Ok(())
    }

    fn record_context_select<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        let rows =
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        pass.set_pipeline(&self.kernels.memory_context_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        pass.set_pipeline(&self.kernels.consequence_rollout_top2_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        pass.set_pipeline(&self.kernels.select_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        pass.set_pipeline(&self.kernels.speech_decode_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, rows, 1);
        Ok(())
    }

    fn first_selection_validation_failure(
        &self,
        batch: &GpuActiveBatchUpload,
        records: &[GpuSelectionRecord],
    ) -> Option<GpuSelectionValidationFailure> {
        let failure = |field, expected, actual| {
            Some(GpuSelectionValidationFailure {
                field,
                expected,
                actual,
            })
        };
        if records.len() != batch.headers.len() {
            return failure(
                GpuSelectionValidationField::RecordCount,
                batch.headers.len() as u64,
                records.len() as u64,
            );
        }
        for (record, header) in records.iter().zip(&batch.headers) {
            let generation = u64::from(record.dispatch_generation_lo)
                | (u64::from(record.dispatch_generation_hi) << 32);
            let expected_generation = u64::from(header.dispatch_generation_lo)
                | (u64::from(header.dispatch_generation_hi) << 32);
            let expected_side =
                Self::final_activation_side(header.active_activation_side, header.microstep_count)
                    .ok();
            if record.slot != header.slot {
                return failure(
                    GpuSelectionValidationField::Slot,
                    u64::from(header.slot),
                    u64::from(record.slot),
                );
            }
            if record.slot_generation != header.slot_generation {
                return failure(
                    GpuSelectionValidationField::SlotGeneration,
                    u64::from(header.slot_generation),
                    u64::from(record.slot_generation),
                );
            }
            if generation == 0 {
                return failure(
                    GpuSelectionValidationField::DispatchGenerationNonZero,
                    1,
                    generation,
                );
            }
            if generation != expected_generation {
                return failure(
                    GpuSelectionValidationField::DispatchGeneration,
                    expected_generation,
                    generation,
                );
            }
            if Some(record.active_activation_side) != expected_side {
                return failure(
                    GpuSelectionValidationField::ActiveActivationSide,
                    u64::from(expected_side.unwrap_or(u32::MAX)),
                    u64::from(record.active_activation_side),
                );
            }
            if record.active_tiles == 0 {
                return failure(GpuSelectionValidationField::ActiveTilesNonZero, 1, 0);
            }
            if record.active_synapses == 0 {
                return failure(GpuSelectionValidationField::ActiveSynapsesNonZero, 1, 0);
            }
            if record.dendritic_gated_branches > record.dendritic_branches_evaluated {
                return failure(
                    GpuSelectionValidationField::DendriticGatedBranches,
                    u64::from(record.dendritic_branches_evaluated),
                    u64::from(record.dendritic_gated_branches),
                );
            }
            match record.status {
                3 => {
                    if record.candidate_index >= header.candidate_count {
                        return failure(
                            GpuSelectionValidationField::CandidateIndex,
                            u64::from(header.candidate_count.saturating_sub(1)),
                            u64::from(record.candidate_index),
                        );
                    }
                    if !f32::from_bits(record.logit_bits).is_finite() {
                        return failure(
                            GpuSelectionValidationField::LogitFinite,
                            u64::from(f32::MAX.to_bits()),
                            u64::from(record.logit_bits),
                        );
                    }
                    let base = header.candidate_offset as usize
                        + record.candidate_index as usize * GPU_CANDIDATE_RECORD_WORDS;
                    let candidate = match GpuCandidateRecord::from_words(
                        &batch.dispatch_header_words[base..base + GPU_CANDIDATE_RECORD_WORDS],
                    ) {
                        Ok(candidate) => candidate,
                        Err(_) => {
                            return failure(GpuSelectionValidationField::CandidateRecord, 1, 0);
                        }
                    };
                    if candidate.confidence_q16 != record.confidence_q16 {
                        return failure(
                            GpuSelectionValidationField::ConfidenceQ16,
                            u64::from(candidate.confidence_q16),
                            u64::from(record.confidence_q16),
                        );
                    }
                }
                2 => {
                    if record.candidate_index != u32::MAX {
                        return failure(
                            GpuSelectionValidationField::EmptyCandidateIndex,
                            u64::from(u32::MAX),
                            u64::from(record.candidate_index),
                        );
                    }
                    if record.logit_bits != 0 {
                        return failure(
                            GpuSelectionValidationField::EmptyLogitBits,
                            0,
                            u64::from(record.logit_bits),
                        );
                    }
                    if record.confidence_q16 != 0 {
                        return failure(
                            GpuSelectionValidationField::EmptyConfidenceQ16,
                            0,
                            u64::from(record.confidence_q16),
                        );
                    }
                }
                status => {
                    return failure(
                        GpuSelectionValidationField::Status,
                        (u64::from(2_u32) << 32) | u64::from(3_u32),
                        u64::from(status),
                    );
                }
            }
        }
        None
    }

    fn validate_speech_payloads(
        &self,
        batch: &GpuActiveBatchUpload,
        selections: &[GpuSelectionRecord],
        payloads: &[Option<SpeechMotorPayload>],
        motor_candidates: &[[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]],
    ) -> bool {
        selections.len() == payloads.len()
            && selections.len() == batch.headers.len()
            && selections.len() == motor_candidates.len()
            && selections.len() == batch.joint_motor_modes.len()
            && selections
                .iter()
                .zip(payloads)
                .zip(&batch.headers)
                .enumerate()
                .all(|(row, ((selection, payload), header))| {
                    if selection.status != 3 || selection.candidate_index >= header.candidate_count
                    {
                        return payload.is_none();
                    }
                    if payload.is_none() {
                        return true;
                    }
                    let candidate_index = if batch.joint_motor_modes[row] != 0 {
                        let Some(index) = motor_candidates[row][3].checked_sub(1) else {
                            return false;
                        };
                        u32::from(index)
                    } else {
                        selection.candidate_index
                    };
                    if candidate_index >= header.candidate_count {
                        return false;
                    }
                    let base = header.candidate_offset as usize
                        + candidate_index as usize * GPU_CANDIDATE_RECORD_WORDS;
                    GpuCandidateRecord::from_words(
                        &batch.dispatch_header_words[base..base + GPU_CANDIDATE_RECORD_WORDS],
                    )
                    .is_ok_and(|candidate| candidate.kind == u32::from(ActionKind::Vocalize.raw()))
                })
    }

    fn validate_factorized_motor_candidates(
        &self,
        batch: &GpuActiveBatchUpload,
        candidates: &[[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]],
    ) -> bool {
        candidates.len() == batch.headers.len()
            && candidates.iter().zip(&batch.headers).all(|(row, header)| {
                row.iter().all(|encoded| {
                    *encoded == 0 || usize::from(*encoded - 1) < header.candidate_count as usize
                })
            })
    }

    fn build_pending_eligibility_records(
        &self,
        batch: &GpuActiveBatchUpload,
        selections: &[GpuSelectionRecord],
    ) -> Option<Vec<GpuPendingEligibilityRecord>> {
        if selections.len() != batch.row_count()
            || batch.pending_templates.len() != batch.row_count()
            || batch.learning_headers.len() != batch.row_count()
        {
            return None;
        }
        let mut pending_records = Vec::with_capacity(batch.row_count());
        for ((selection, template), learning_header) in selections
            .iter()
            .zip(&batch.pending_templates)
            .zip(&batch.learning_headers)
        {
            if selection.status == 2 {
                if selection.candidate_index != u32::MAX {
                    return None;
                }
                pending_records.push(GpuPendingEligibilityRecord::zeroed());
                continue;
            }
            if selection.status != 3 || selection.candidate_index >= learning_header.candidate_count
            {
                return None;
            }
            let candidate_base = usize::try_from(learning_header.candidate_offset)
                .ok()
                .and_then(|base| {
                    usize::try_from(selection.candidate_index)
                        .ok()
                        .and_then(|index| index.checked_mul(GPU_CANDIDATE_RECORD_WORDS))
                        .and_then(|offset| base.checked_add(offset))
                })?;
            let candidate_end = match candidate_base.checked_add(GPU_CANDIDATE_RECORD_WORDS) {
                Some(end) if end <= batch.dispatch_header_words.len() => end,
                _ => return None,
            };
            let candidate = match GpuCandidateRecord::from_words(
                &batch.dispatch_header_words[candidate_base..candidate_end],
            ) {
                Ok(candidate) => candidate,
                Err(_) => return None,
            };
            let digest_base = usize::try_from(learning_header.decoder_learning_input_offset)
                .ok()
                .and_then(|base| {
                    usize::try_from(learning_header.candidate_count)
                        .ok()
                        .and_then(|count| {
                            count.checked_mul(learning_header.decoder_input_stride as usize)
                        })
                        .and_then(|feature_words| base.checked_add(feature_words))
                })
                .and_then(|base| {
                    usize::try_from(selection.candidate_index)
                        .ok()
                        .and_then(|index| index.checked_mul(4))
                        .and_then(|offset| base.checked_add(offset))
                })?;
            let digest_end = match digest_base.checked_add(4) {
                Some(end) if end <= batch.frame_payload_words.len() => end,
                _ => return None,
            };
            let mut expected = *template;
            let candidate_index = match u16::try_from(selection.candidate_index) {
                Ok(index) => index,
                Err(_) => return None,
            };
            let family = u8::try_from(candidate.family)
                .ok()
                .and_then(|raw| alife_core::CandidateActionFamily::try_from_raw(raw).ok())?;
            expected.candidate_index_and_family =
                crate::pack_candidate_index_and_family(candidate_index, family);
            expected.action_id = candidate.action_id;
            expected
                .candidate_feature_digest
                .copy_from_slice(&batch.frame_payload_words[digest_base..digest_end]);
            pending_records.push(expected);
        }
        Some(pending_records)
    }

    fn record_encode<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        pass.set_pipeline(&self.kernels.clear_diagnostics_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(
            1,
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?,
            1,
        );
        pass.set_pipeline(&self.kernels.encode_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(
            self.max_neurons.div_ceil(WORKGROUP_SIZE),
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?,
            1,
        );
        Ok(())
    }

    /// Dispatches recurrent WGSL only. Candidate decode consumes diagnostic
    /// lane 3 as the GPU-authored active-side receipt before selection.
    fn record_microsteps<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        batch: &GpuActiveBatchUpload,
    ) -> Result<u32, GpuClosedLoopError> {
        let max_microsteps = batch
            .headers
            .iter()
            .map(|h| h.microstep_count)
            .max()
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        Self::validate_microstep_count(max_microsteps)?;
        pass.set_pipeline(&self.kernels.clear_v11_work_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(
            1,
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?,
            1,
        );
        for step in 0..max_microsteps as usize {
            pass.set_pipeline(&self.kernels.recurrent_pipelines[step]);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                self.max_neurons.div_ceil(WORKGROUP_SIZE),
                u32::try_from(batch.row_count())
                    .map_err(|_| GpuClosedLoopError::CapacityExceeded)?,
                1,
            );
        }
        pass.set_pipeline(&self.kernels.update_kv_scratchpad_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(
            4,
            u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?,
            1,
        );
        Ok(max_microsteps)
    }

    fn validate_batch_identity(
        &self,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        self.authority.ensure_healthy()?;
        if batch.bucket_ownership_token != self.bucket_ownership_token
            || self.authority.pending.map(|pending| pending.nonce) != Some(batch.authority_nonce)
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        Ok(())
    }

    fn validate_buffers_and_dispatch(
        &self,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        if buffers.ownership_token() != self.bucket_ownership_token
            || buffers.buffer_set_token() != self.buffer_set_token
        {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        self.validate_dispatch(batch)
    }

    fn readback_bytes(
        &self,
        buffers: &impl ClosedLoopBufferSet,
        batch: &GpuActiveBatchUpload,
    ) -> Result<u64, GpuClosedLoopError> {
        let bytes = batch
            .row_count()
            .checked_mul(GPU_CLOSED_LOOP_TICK_READBACK_BYTES)
            .and_then(|value| u64::try_from(value).ok())
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if bytes == 0 || bytes > buffers.compact_readback_capacity_bytes() {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        Ok(bytes)
    }

    fn validate_dispatch(&self, batch: &GpuActiveBatchUpload) -> Result<(), GpuClosedLoopError> {
        self.validate_batch_identity(batch)?;
        if batch.headers.iter().any(|header| {
            self.authority
                .active_sides
                .get(&(header.brain_slot_index, header.slot_generation))
                .copied()
                != Some(header.active_activation_side)
        }) {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        validate_dispatch_dimensions(
            self.max_neurons,
            batch.row_count(),
            self.max_compute_workgroups_per_dimension,
        )?;
        if batch
            .validated_dispatch_max_neurons
            .is_validated(self.max_neurons)
        {
            return Ok(());
        }
        validate_dispatch(self.max_neurons, batch)?;
        batch
            .validated_dispatch_max_neurons
            .mark_validated(self.max_neurons);
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    fn validate_recurrent_diagnostic_batch(
        &self,
        batch: &GpuActiveBatchUpload,
    ) -> Result<(), GpuClosedLoopError> {
        self.validate_batch_identity(batch)?;
        if self.max_neurons == 0
            || batch.headers.is_empty()
            || batch.headers.iter().any(|header| {
                header.neuron_count != self.max_neurons || header.active_activation_side > 1
            })
            || batch.dispatch_header_words.len()
                != batch.row_count() * GPU_ACTIVE_DISPATCH_ROW_WORDS
            || batch.headers.iter().any(|header| {
                self.authority
                    .active_sides
                    .get(&(header.brain_slot_index, header.slot_generation))
                    .copied()
                    != Some(header.active_activation_side)
            })
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        validate_dispatch_dimensions(
            self.max_neurons,
            batch.row_count(),
            self.max_compute_workgroups_per_dimension,
        )?;
        Ok(())
    }
}

pub fn validate_dispatch_dimensions(
    max_neurons: u32,
    row_count: usize,
    limit: u32,
) -> Result<[u32; 3], GpuClosedLoopError> {
    if max_neurons == 0 || row_count == 0 {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    let y = u32::try_from(row_count).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
    let dimensions = [max_neurons.div_ceil(WORKGROUP_SIZE), y, 1];
    if dimensions.into_iter().any(|value| value > limit) {
        return Err(GpuClosedLoopError::CapacityExceeded);
    }
    Ok(dimensions)
}

fn validate_dispatch(
    max_neurons: u32,
    batch: &GpuActiveBatchUpload,
) -> Result<(), GpuClosedLoopError> {
    if max_neurons == 0
        || batch.headers.is_empty()
        || batch.learning_headers.len() != batch.headers.len()
        || batch.activity_headers.len() != batch.headers.len()
        || batch.pending_templates.len() != batch.headers.len()
        || batch.candidate_exploration_identities.len() != batch.headers.len()
        || batch.selection_offsets.len() != batch.headers.len()
        || batch.speech_payload_offsets.len() != batch.headers.len()
        || batch.selector_diagnostic_offsets.len() != batch.headers.len()
        || batch.memory_context_bindings.len() != batch.headers.len()
        || batch.frame_payload_row_ends.len() != batch.headers.len()
        || batch.object_input_counts.len() != batch.headers.len()
        || batch.object_input_counts.iter().any(|&n| {
            n != 0 && n != alife_core::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES as u32
        })
        || batch.headers.iter().any(|header| {
            header.neuron_count == 0
                || header.neuron_count != max_neurons
                || header.active_activation_side > 1
        })
        || batch.dispatch_header_words.len() != batch.row_count() * GPU_ACTIVE_DISPATCH_ROW_WORDS
    {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    let expected_learning_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
    for (row, (((((header, learning), activity), pending), selection_offset), memory_binding)) in
        batch
            .headers
            .iter()
            .zip(&batch.learning_headers)
            .zip(&batch.activity_headers)
            .zip(&batch.pending_templates)
            .zip(&batch.selection_offsets)
            .zip(&batch.memory_context_bindings)
            .enumerate()
    {
        let expected_final_side = header.active_activation_side ^ (header.microstep_count & 1);
        if learning.schema_version != expected_learning_schema
            || activity.class_id() != header.class_id
            || activity.slot() != header.slot
            || activity.slot_generation() != header.slot_generation
            || activity.brain_slot_index() != header.brain_slot_index
            || u32::from(activity.microsteps()) != header.microstep_count
            || learning.class_id != header.class_id
            || learning.slot != header.slot
            || learning.slot_generation != header.slot_generation
            || learning.brain_slot_index != header.brain_slot_index
            || learning.active_activation_side != expected_final_side
            || learning.dispatch_generation_lo != header.dispatch_generation_lo
            || learning.dispatch_generation_hi != header.dispatch_generation_hi
            || learning.dispatch_generation() == 0
            || learning.candidate_count != header.candidate_count
            || learning.candidate_offset != header.candidate_offset
            || learning.selection_offset != *selection_offset
            || learning.recurrent_synapse_count == 0
            || learning.decoder_synapse_count == 0
            || learning.decoder_input_stride < CANDIDATE_FEATURE_COUNT as u32
            || learning.decoder_input_stride > 64
            || learning.scheduled_tile_visits == 0
            || learning.scheduled_synapse_ops == 0
            || learning.scheduled_work_checksum
                != activity.scheduled_work_checksum(
                    learning.scheduled_tile_visits,
                    learning.scheduled_synapse_ops,
                )
            || pending.schema_version != expected_learning_schema
            || pending.slot != header.slot
            || pending.slot_generation != header.slot_generation
            || pending.active_activation_side != expected_final_side
            || pending.dispatch_generation
                != [header.dispatch_generation_lo, header.dispatch_generation_hi]
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let candidate_count = usize::try_from(learning.candidate_count)
            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
        for candidate_index in 0..candidate_count {
            let candidate_start = usize::try_from(learning.candidate_offset)
                .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                .checked_add(
                    candidate_index
                        .checked_mul(GPU_CANDIDATE_RECORD_WORDS)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
                )
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let candidate_end = candidate_start
                .checked_add(GPU_CANDIDATE_RECORD_WORDS)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if candidate_end > batch.dispatch_header_words.len() {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
            let candidate = GpuCandidateRecord::from_words(
                &batch.dispatch_header_words[candidate_start..candidate_end],
            )?;
            let expected_feature_offset = learning
                .decoder_learning_input_offset
                .checked_add(
                    u32::try_from(candidate_index)
                        .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                        .checked_mul(learning.decoder_input_stride)
                        .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
                )
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            if candidate.candidate_index
                != u32::try_from(candidate_index)
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                || candidate.feature_offset != expected_feature_offset
            {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
        }
        let expected_outcome_offset = learning
            .decoder_learning_input_offset
            .checked_add(
                learning
                    .candidate_count
                    .checked_mul(learning.decoder_input_stride)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
            )
            .and_then(|value| value.checked_add(learning.candidate_count.checked_mul(4)?))
            .and_then(|value| value.checked_add(256))
            .and_then(|value| value.checked_add(batch.object_input_counts[row]))
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if learning.outcome_offset != expected_outcome_offset {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let row_payload_end = batch.frame_payload_row_ends[row];
        if row_payload_end > batch.frame_payload_words.len()
            || batch
                .headers
                .get(row + 1)
                .is_some_and(|next| next.sensory_offset as usize != row_payload_end)
            || header.sensory_offset > learning.outcome_offset
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let pending_start = usize::try_from(learning.outcome_offset)
            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
        let pending_end = pending_start
            .checked_add(crate::GPU_PENDING_ELIGIBILITY_WORDS)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if pending_end > row_payload_end
            || batch.frame_payload_words[pending_start..pending_end] != *pending.words()
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let identities = &batch.candidate_exploration_identities[row];
        let identity_end = pending_end
            .checked_add(
                candidate_count
                    .checked_mul(crate::GAME_EXPLORATION_IDENTITY_WORDS)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?,
            )
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if identities.len() != candidate_count || identity_end > row_payload_end {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        for (index, identity) in identities.iter().enumerate() {
            let start = pending_end + index * crate::GAME_EXPLORATION_IDENTITY_WORDS;
            if batch.frame_payload_words[start..start + crate::GAME_EXPLORATION_IDENTITY_WORDS]
                != *identity
            {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
        }
        let row_base = row
            .checked_mul(GPU_ACTIVE_DISPATCH_ROW_WORDS)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let learning_start = row_base + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
        if batch.dispatch_header_words[learning_start..learning_start + GPU_LEARNING_HEADER_WORDS]
            != *learning.words()
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let memory_header_start = learning_start + GPU_LEARNING_HEADER_WORDS;
        let memory_header_end = memory_header_start
            .checked_add(crate::GPU_MEMORY_CONTEXT_HEADER_WORDS)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if memory_header_end > batch.dispatch_header_words.len() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let memory_header_words =
            &batch.dispatch_header_words[memory_header_start..memory_header_end];
        match memory_binding {
            None => {
                if identity_end != row_payload_end
                    || memory_header_words.iter().any(|word| *word != 0)
                {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
            }
            Some(memory_binding) => {
                let memory_header = GpuMemoryContextHeader::from_words(memory_header_words)?;
                if memory_header.schema_version == 0
                    || memory_header.class_id != header.class_id
                    || memory_header.slot != header.slot
                    || memory_header.slot_generation != header.slot_generation
                    || memory_header.tick()
                        != (u64::from(header.tick_lo) | (u64::from(header.tick_hi) << 32))
                    || memory_header.candidate_count != header.candidate_count
                    || memory_header.candidate_offset != header.candidate_offset
                    || memory_header.brain_slot_index != header.brain_slot_index
                    || memory_header.decoder_learning_input_offset
                        != learning.decoder_learning_input_offset
                    || usize::try_from(memory_header.perception_header_index)
                        .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                        != row_base
                    || memory_header.profile_id == 0
                    || memory_header.profile_schema_version == 0
                    || memory_header.sensory_abi_version == 0
                    || memory_header.neural_receptor_effects_offset == 0
                    || memory_binding.slot != memory_header.slot
                    || memory_binding.slot_generation != memory_header.slot_generation
                    || memory_binding.perception_header_index
                        != memory_header.perception_header_index
                    || u32::from(memory_binding.candidate_count) != memory_header.candidate_count
                    || memory_binding.base_frame_digest.0 == [0; 4]
                    || memory_binding.context_digest.0 == [0; 4]
                    || memory_binding.final_frame_digest.0 == [0; 4]
                {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                let final_digest_words = memory_binding
                    .final_frame_digest
                    .0
                    .into_iter()
                    .flat_map(|word| [word as u32, (word >> 32) as u32])
                    .collect::<Vec<_>>();
                if pending.frame_digest != final_digest_words.as_slice() {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                let memory_record_start = usize::try_from(memory_header.memory_context_offset)
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                let memory_record_words = usize::try_from(memory_header.candidate_count)
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                    .checked_mul(crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                let memory_record_end = memory_record_start
                    .checked_add(memory_record_words)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                if memory_record_start != identity_end || memory_record_end > row_payload_end {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                for candidate_index in 0..memory_header.candidate_count {
                    let record_start = memory_record_start
                        + usize::try_from(candidate_index)
                            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                            * crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS;
                    let record = GpuCandidateMemoryRecord::from_words(
                        &batch.frame_payload_words
                            [record_start..record_start + crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS],
                    )?;
                    if record.candidate_index != candidate_index
                        || !record.target_confidence.is_finite()
                        || !(0.0..=1.0).contains(&record.target_confidence)
                        || !record.family_confidence.is_finite()
                        || !(0.0..=1.0).contains(&record.family_confidence)
                        || record
                            .target_latent
                            .iter()
                            .chain(record.family_value.iter())
                            .any(|value| !value.is_finite())
                    {
                        return Err(GpuClosedLoopError::NonFinitePayload);
                    }
                }
                let cognitive_record_start = memory_record_end;
                let cognitive_record_words = usize::try_from(memory_header.candidate_count)
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                    .checked_mul(crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                let cognitive_record_end = cognitive_record_start
                    .checked_add(cognitive_record_words)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                if cognitive_record_end > row_payload_end {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                for candidate_index in 0..memory_header.candidate_count {
                    let record_start = cognitive_record_start
                        + usize::try_from(candidate_index)
                            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                            * crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS;
                    let record = GpuCognitiveProjectionRecord::from_words(
                        &batch.frame_payload_words[record_start
                            ..record_start + crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS],
                    )?;
                    if record.candidate_index != candidate_index
                        || record.reserved != 0
                        || record.reserved_tail != [0; 2]
                        || record.forecast_available > 1
                        || (record.schema_version == 1
                            && learning.decoder_input_stride
                                < u32::from(alife_core::COGNITIVE_CHANNEL_LANE_END))
                        || record.values.iter().any(|value| !value.is_finite())
                        || (record.schema_version == 0
                            && (record.forecast_available != 0
                                || record.values.iter().any(|value| *value != 0.0)))
                        || (record.schema_version != 0 && record.schema_version != 1)
                    {
                        return Err(GpuClosedLoopError::MalformedUpload);
                    }
                }
                let receptor_start = usize::try_from(memory_header.neural_receptor_effects_offset)
                    .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                let receptor_end = receptor_start
                    .checked_add(crate::GPU_NEURAL_RECEPTOR_EFFECTS_WORDS)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                let blockage_end = receptor_end
                    .checked_add(candidate_count)
                    .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
                if receptor_start != cognitive_record_end || blockage_end != row_payload_end {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                let receptor = GpuNeuralReceptorEffectsRecord::from_words(
                    &batch.frame_payload_words[receptor_start..receptor_end],
                )?;
                if receptor.schema_version != 1
                    || receptor.source_chemistry_version == 0
                    || (u64::from(receptor.tick_lo) | (u64::from(receptor.tick_hi) << 32))
                        != memory_header.tick()
                    || receptor.reserved != [0; 2]
                    || receptor.words()[4..14]
                        .iter()
                        .map(|word| f32::from_bits(*word))
                        .any(|value| !value.is_finite())
                {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                if batch.frame_payload_words[receptor_end..blockage_end]
                    .iter()
                    .any(|word| !(0.0..=1.0).contains(&f32::from_bits(*word)))
                {
                    return Err(GpuClosedLoopError::NonFinitePayload);
                }
            }
        }
        let activity_start = memory_header_end;
        let activity_end = activity_start
            .checked_add(crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        if activity_end > batch.dispatch_header_words.len()
            || batch.dispatch_header_words[activity_start..activity_end] != *activity.words()
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
    }
    Ok(())
}

fn create_neural_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries = crate::GpuClassBucketBuffers::neural_binding_manifest().map(|manifest| {
        wgpu::BindGroupLayoutEntry {
            binding: manifest.binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: matches!(manifest.access, crate::GpuBufferAccess::ReadOnly),
                },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(manifest.minimum_binding_size_bytes),
            },
            count: None,
        }
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("closed-loop-neural-bind-group-layout"),
        entries: &entries,
    })
}

fn validate_production_shader_contract(
    source: &str,
    required_entries: &[&str],
) -> Result<(), GpuClosedLoopError> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
    let version = module.constants.iter().find_map(|(_, constant)| {
        (constant.name.as_deref() == Some("GPU_CLOSED_LOOP_LAYOUT_VERSION"))
            .then(|| &module.global_expressions[constant.init])
    });
    if !matches!(version, Some(naga::Expression::Literal(naga::Literal::U32(version)))
        if *version == crate::GPU_CLOSED_LOOP_LAYOUT_VERSION)
    {
        return Err(GpuClosedLoopError::LayoutMismatch);
    }
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|_| GpuClosedLoopError::LayoutMismatch)?;

    let mut reflected = BTreeMap::new();
    for (_, global) in module.global_variables.iter() {
        let Some(binding) = global.binding.as_ref() else {
            continue;
        };
        let naga::AddressSpace::Storage { access } = global.space else {
            return Err(GpuClosedLoopError::LayoutMismatch);
        };
        if reflected
            .insert((binding.group, binding.binding), access)
            .is_some()
        {
            return Err(GpuClosedLoopError::LayoutMismatch);
        }
    }

    let manifest = GpuClassBucketBuffers::neural_binding_manifest();
    if reflected.len() != manifest.len() {
        return Err(GpuClosedLoopError::LayoutMismatch);
    }
    for expected in manifest {
        if expected.minimum_binding_size_bytes == 0 {
            return Err(GpuClosedLoopError::LayoutMismatch);
        }
        let expected_access = match expected.access {
            crate::GpuBufferAccess::ReadOnly => naga::StorageAccess::LOAD,
            crate::GpuBufferAccess::ReadWrite => {
                naga::StorageAccess::LOAD | naga::StorageAccess::STORE
            }
        };
        if reflected.get(&(expected.group, expected.binding)) != Some(&expected_access) {
            return Err(GpuClosedLoopError::LayoutMismatch);
        }
    }

    for required in required_entries {
        let matches = module
            .entry_points
            .iter()
            .filter(|entry| entry.name == *required && entry.stage == naga::ShaderStage::Compute)
            .count();
        if matches != 1 {
            return Err(GpuClosedLoopError::LayoutMismatch);
        }
    }
    Ok(())
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &'static str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            zero_initialize_workgroup_memory: true,
        },
        cache: None,
    })
}

#[cfg(test)]
#[path = "closed_loop_pipeline/batch_projection_tests.rs"]
mod batch_projection_tests;

#[cfg(test)]
mod lifecycle_tests {

    use super::*;

    #[test]
    fn production_shader_contract_validation_rejects_missing_entry_and_eighth_binding() {
        let entries = [
            "initialize_fast_plasticity",
            "apply_fast_plasticity",
            "capture_fast_plasticity_replay",
            "finalize_fast_plasticity",
        ];
        assert_eq!(
            validate_production_shader_contract(CLOSED_LOOP_PLASTICITY_WGSL, &entries),
            Ok(())
        );

        let formatted_version = CLOSED_LOOP_PLASTICITY_WGSL.replace(
            "GPU_CLOSED_LOOP_LAYOUT_VERSION:u32 =",
            "GPU_CLOSED_LOOP_LAYOUT_VERSION : u32=",
        );
        assert_eq!(
            validate_production_shader_contract(&formatted_version, &entries),
            Ok(())
        );
        let wrong_version = CLOSED_LOOP_PLASTICITY_WGSL.replace(
            &format!(
                "GPU_CLOSED_LOOP_LAYOUT_VERSION:u32 = {}u",
                crate::GPU_CLOSED_LOOP_LAYOUT_VERSION
            ),
            "GPU_CLOSED_LOOP_LAYOUT_VERSION:u32 = 0u",
        );
        assert_eq!(
            validate_production_shader_contract(&wrong_version, &entries),
            Err(GpuClosedLoopError::LayoutMismatch)
        );

        let missing_entry = CLOSED_LOOP_PLASTICITY_WGSL.replacen(
            "fn apply_fast_plasticity",
            "fn retired_fast_plasticity",
            1,
        );
        assert_eq!(
            validate_production_shader_contract(&missing_entry, &entries),
            Err(GpuClosedLoopError::LayoutMismatch)
        );

        let eighth_binding = CLOSED_LOOP_PLASTICITY_WGSL.replacen(
            "@group(0) @binding(6)",
            "@group(0) @binding(7)",
            1,
        );
        assert_eq!(
            validate_production_shader_contract(&eighth_binding, &entries),
            Err(GpuClosedLoopError::LayoutMismatch)
        );
    }

    #[test]
    fn validated_sides_remain_staged_until_explicit_commit() {
        let mut authority = BatchAuthority::default();
        authority.active_sides.insert((3, 7), 0);
        authority.begin(17).unwrap();
        authority.record_encode(17).unwrap();
        authority.record_recurrent(17).unwrap();
        authority.record_selection(17).unwrap();
        let validated_sides = [(3, 7, 1)];

        assert_eq!(authority.active_sides.get(&(3, 7)), Some(&0));
        authority.record_eligibility(17).unwrap();
        authority
            .submission_succeeded(17, &validated_sides)
            .unwrap();
        assert_eq!(authority.active_sides.get(&(3, 7)), Some(&1));
    }

    #[test]
    fn post_submit_failure_poison_rejects_retry_abandon_and_new_batches() {
        let mut authority = BatchAuthority::default();
        authority.active_sides.insert((8, 11), 1);
        authority.begin(91).unwrap();
        authority.record_encode(91).unwrap();
        authority.record_recurrent(91).unwrap();
        authority.submission_indeterminate(91).unwrap();

        assert_eq!(authority.active_sides.get(&(8, 11)), Some(&1));
        assert_eq!(authority.poisoned_nonce, Some(91));
        assert_eq!(authority.pending.unwrap().nonce, 91);
        assert_eq!(
            authority.record_encode(91),
            Err(GpuClosedLoopError::SubmissionFailed)
        );
        assert_eq!(
            authority.abandon_unsubmitted(91),
            Err(GpuClosedLoopError::SubmissionFailed)
        );
        assert_eq!(
            authority.submission_succeeded(91, &[(8, 11, 0)]),
            Err(GpuClosedLoopError::SubmissionFailed)
        );
        assert_eq!(
            authority.begin(92),
            Err(GpuClosedLoopError::SubmissionFailed)
        );
        assert_eq!(authority.active_sides.get(&(8, 11)), Some(&1));
    }
}
