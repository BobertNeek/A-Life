//! Exact GPU checkpoint capture, validation and atomic restore at sealed boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::num::NonZeroU64;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use alife_core::{
    compute_gpu_sleep_output_weight_digest, ActionId, BoundedReplayBatch, BrainCapacityClass, BrainPhenotype,
    CandidateActionFamily, CandidateFeatureDigest, CanonicalDigestBuilder, ConsolidationIntent,
    ConsolidationStagedOutput, GpuConsolidationRequest, LearningSequenceGuard, OrganismId, OutcomeCreditReplayKey,
    PerceptionFrameDigest, PhenotypeHash, ScaffoldContractError, SchemaVersions, Tick, Validate,
};
use bytemuck::Zeroable;

use crate::closed_loop_buffers::{GpuClassBucketPlan, GpuFixedClassArenaPlan, GpuFixedSlotUpload};
use crate::closed_loop_runtime::{
    apply_v11_state, capacity_for_gpu_class, capacity_for_promoted_class, validate_required_gpu_layout_version,
    ClassBucketRuntime, ResidentBrainSlot,
};
use crate::{
    build_sleep_upload, eligibility_reset_digest, map_gpu_contract_error, pack_candidate_index_and_family,
    replay_reset_digest, reset_word_count, sleep_commit_key, GpuAllocationEventKind, GpuBrainHandle, GpuBrainSlot,
    GpuClosedLoopBackend, GpuExactPopulationCaptureRowV1, GpuFixedSlotRanges, GpuLiveTopologyCheckpointV1,
    GpuPendingEligibilityRecord, GpuReplayEventRecord, GpuReplaySynapseSpanRecord, GpuRuntimeBudget, GpuRuntimeProfile,
    GpuSleepCompletionRecord, GpuSleepJobState, GpuSleepStagingReceipt, GpuSlotLearningStateRecord, GpuV11CausalState,
    GpuV11Checkpoint, PendingEligibilityIdentity, PendingEligibilityReceipt,
};

pub const GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION: u16 = 1;
pub const GPU_COMPACT_CHECKPOINT_AUTHORITY_SCHEMA_VERSION: u16 = 1;

const CHECKPOINT_DIGEST_DOMAIN: &[u8] = b"alife.gpu.brain-checkpoint.v1";
const COMPLETED_STAGING_DIGEST_DOMAIN: &[u8] = b"alife.gpu.completed-sleep-staging.v1";
const REPLAY_EVENT_WORDS: usize = size_of::<GpuReplayEventRecord>() / 4;
const LEARNING_STATE_WORDS: usize = size_of::<GpuSlotLearningStateRecord>() / 4;
const SLEEP_DIAGNOSTIC_Q12: f32 = 4096.0;

#[derive(Debug, Clone, Copy)]
struct ResidentLearningStateIdentity {
    active_weight_generation: u64,
    active_weight_bank: u8,
    active_eligibility_generation: u64,
    inactive_eligibility_generation: u64,
    active_eligibility_bank: u8,
    replay_journal_generation: u64,
    replay_journal_cursor: u32,
    replay_journal_event_count: u32,
    transaction_generation: u64,
}

fn learning_state_identity_matches(
    state: &GpuSlotLearningStateRecord,
    expected: ResidentLearningStateIdentity,
) -> bool {
    join_pair([state.active_weight_generation_lo, state.active_weight_generation_hi])
        == expected.active_weight_generation
        && state.active_weight_bank == u32::from(expected.active_weight_bank)
        && join_pair([state.active_eligibility_generation_lo, state.active_eligibility_generation_hi])
            == expected.active_eligibility_generation
        && join_pair([state.inactive_eligibility_generation_lo, state.inactive_eligibility_generation_hi])
            == expected.inactive_eligibility_generation
        && state.active_eligibility_bank == u32::from(expected.active_eligibility_bank)
        && join_pair([state.replay_generation_lo, state.replay_generation_hi]) == expected.replay_journal_generation
        && state.replay_cursor == expected.replay_journal_cursor
        && state.replay_event_count == expected.replay_journal_event_count
        && join_pair([state.transaction_generation_lo, state.transaction_generation_hi])
            == expected.transaction_generation
}

/// Decodes one immutable row produced by the nonblocking population capture.
/// No live backend state is consulted after submission.
struct CheckpointExtractMeta {
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    slot: u32,
    checkpoint_tick: Tick,
    active_activation_side: u8,
    logical_dispatch_generation: u64,
    last_learning_replay_key: Option<OutcomeCreditReplayKey>,
    pending_eligibility: Option<PendingEligibilityReceipt>,
    pending_eligibility_record: Option<GpuPendingEligibilityRecord>,
    learning_identity: ResidentLearningStateIdentity,
}

fn extract_checkpoint_snapshot(
    words: &[u32],
    brain_slot: &GpuBrainSlot,
    ranges: &GpuFixedSlotRanges,
    meta: CheckpointExtractMeta,
) -> Result<GpuBrainCheckpointSnapshot, ScaffoldContractError> {
    let base = ranges.mutable_state_words.start;
    let state: GpuSlotLearningStateRecord = record_from_range(words, base, &ranges.layout.learning_state_words)?;
    let active_weight_generation = join_pair([state.active_weight_generation_lo, state.active_weight_generation_hi]);
    let active_eligibility_generation =
        join_pair([state.active_eligibility_generation_lo, state.active_eligibility_generation_hi]);
    let inactive_eligibility_generation =
        join_pair([state.inactive_eligibility_generation_lo, state.inactive_eligibility_generation_hi]);
    let replay_generation = join_pair([state.replay_generation_lo, state.replay_generation_hi]);
    let transaction_generation = join_pair([state.transaction_generation_lo, state.transaction_generation_hi]);
    if state.schema_version != u32::from(SchemaVersions::CURRENT.learning.raw())
        || state.active_weight_bank > 1
        || state.active_eligibility_bank > 1
        || !learning_state_identity_matches(&state, meta.learning_identity)
        || state.replay_event_capacity == 0
        || state.replay_event_capacity > 65_536
        || state.replay_span_count == 0
        || state.replay_sample_capacity
            != state
                .replay_event_capacity
                .checked_mul(state.replay_span_count)
                .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let pending = match (meta.pending_eligibility, meta.pending_eligibility_record, state.pending_valid) {
        (Some(receipt), Some(record), 1) => {
            let gpu_record: GpuPendingEligibilityRecord =
                record_from_range(words, base, &ranges.layout.pending_eligibility_words)?;
            if gpu_record != record
                || PendingEligibilityReceipt::from_gpu_record(
                    gpu_record,
                    meta.slot,
                    meta.organism_id,
                    meta.phenotype_hash,
                )?
                .with_joint_selection(receipt.identity().joint_selection())?
                    != receipt
            {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
            validate_pending_joint_payload(receipt, words, base, &ranges.layout.speech_payload_words)?;
            Some(pending_parts_from_receipt(receipt)?)
        }
        (None, None, 0) => None,
        _ => return Err(ScaffoldContractError::LearningEvidenceMismatch),
    };
    let neuron_count = brain_slot.record().neuron_count as usize;
    let recurrent_count = brain_slot.record().recurrent_synapse_count as usize;
    let synapse_count = brain_slot.record().synapse_count as usize;
    let decoder_count =
        synapse_count.checked_sub(recurrent_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let bits = |range: &std::ops::Range<u32>, count: usize| exact_bits(words, base, range, count);
    let layout = &ranges.layout;
    let parts = GpuBrainCheckpointParts {
        schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
        organism_id: meta.organism_id,
        phenotype_hash: meta.phenotype_hash,
        checkpoint_tick: meta.checkpoint_tick,
        active_activation_side: meta.active_activation_side,
        logical_dispatch_generation: meta.logical_dispatch_generation,
        activation_a_bits: bits(&layout.activation_a_words, neuron_count)?,
        activation_b_bits: bits(&layout.activation_b_words, neuron_count)?,
        neuron_homeostasis_bits: bits(&layout.homeostasis_words, neuron_count * 2)?,
        active_weight_generation,
        active_weight_bank: state.active_weight_bank as u8,
        lifetime_bank_0_bits: bits(&layout.lifetime_weight_words, synapse_count)?,
        lifetime_bank_1_bits: bits(&layout.lifetime_weight_bank_1_words, synapse_count)?,
        fast_bank_0_bits: bits(&layout.fast_weight_words, synapse_count)?,
        fast_bank_1_bits: bits(&layout.fast_weight_bank_1_words, synapse_count)?,
        active_eligibility_generation,
        inactive_eligibility_generation,
        active_eligibility_bank: state.active_eligibility_bank as u8,
        learning_transaction_generation: transaction_generation,
        recurrent_eligibility_bank_0_bits: bits(&layout.recurrent_eligibility_words, recurrent_count)?,
        recurrent_eligibility_bank_1_bits: bits(&layout.recurrent_eligibility_bank_1_words, recurrent_count)?,
        decoder_eligibility_bank_0_bits: bits(&layout.decoder_eligibility_words, decoder_count)?,
        decoder_eligibility_bank_1_bits: bits(&layout.decoder_eligibility_bank_1_words, decoder_count)?,
        replay_journal_generation: replay_generation,
        replay_journal_cursor: state.replay_cursor,
        replay_journal_event_count: state.replay_event_count,
        replay_events: records_from_range(
            words,
            base,
            &layout.replay_event_words,
            state.replay_event_capacity as usize,
        )?,
        replay_spans: records_from_range(words, base, &layout.replay_span_words, state.replay_span_count as usize)?,
        replay_samples: bits(&layout.replay_sample_words, state.replay_sample_capacity as usize)?,
        last_learning_replay_key: meta.last_learning_replay_key,
        pending_eligibility: pending,
    };
    GpuBrainCheckpointSnapshot::try_from_parts(parts)
}

/// Decodes a single captured row into its live topology checkpoint and exact
/// brain checkpoint snapshot without consulting live backend state.
pub fn decode_exact_population_capture_row(
    row: &GpuExactPopulationCaptureRowV1,
    checkpoint_tick: Tick,
    capacity: &BrainCapacityClass,
) -> Result<(GpuLiveTopologyCheckpointV1, GpuBrainCheckpointSnapshot), ScaffoldContractError> {
    let identity = row.identity();
    if row.brain_slot.record().slot != identity.slot
        || row.brain_slot.record().slot_generation != identity.slot_generation
        || row.brain_slot.record().class_id != u32::from(identity.class_id.raw())
        || row.brain_slot.identity().phenotype_hash != split_checkpoint_digest(identity.phenotype_hash.0)
    {
        return Err(ScaffoldContractError::BrainOwnershipMismatch);
    }
    let upload = row.fixed_slot_upload()?;
    // Keep the row's host identity intact for compact authority checks.
    // Mutable K/V content comes from the captured tick, even if the resident
    // was changed while the bulk readback was in flight.
    let mut v11 = identity.v11.clone();
    upload.capture_vnext_kv(&mut v11).map_err(map_gpu_contract_error)?;
    let topology = upload.live_topology_checkpoint(identity.phenotype_hash, v11).map_err(map_gpu_contract_error)?;
    topology.validate_for_capacity(capacity)?;
    let words = bytemuck::try_cast_slice::<u8, u32>(row.mutable_state_bytes())
        .map_err(|_| ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let snapshot = extract_checkpoint_snapshot(
        words,
        &row.brain_slot,
        &row.ranges,
        CheckpointExtractMeta {
            organism_id: identity.organism_id,
            phenotype_hash: identity.phenotype_hash,
            slot: identity.slot,
            checkpoint_tick,
            active_activation_side: identity.active_activation_side,
            logical_dispatch_generation: identity.logical_dispatch_generation,
            last_learning_replay_key: row.last_learning_replay_key,
            pending_eligibility: row.pending_eligibility,
            pending_eligibility_record: row.pending_eligibility_record,
            learning_identity: ResidentLearningStateIdentity {
                active_weight_generation: identity.active_weight_generation,
                active_weight_bank: identity.active_weight_bank,
                active_eligibility_generation: identity.active_eligibility_generation,
                inactive_eligibility_generation: identity.inactive_eligibility_generation,
                active_eligibility_bank: identity.active_eligibility_bank,
                replay_journal_generation: identity.replay_journal_generation,
                replay_journal_cursor: identity.replay_journal_cursor,
                replay_journal_event_count: identity.replay_journal_event_count,
                transaction_generation: identity.transaction_generation,
            },
        },
    )?;
    Ok((topology, snapshot))
}

pub fn decode_exact_population_sleep_replay(
    row: &GpuExactPopulationCaptureRowV1,
    checkpoint_tick: Tick,
    capacity: &BrainCapacityClass,
) -> Result<BoundedReplayBatch, ScaffoldContractError> {
    let (_, snapshot) = decode_exact_population_capture_row(row, checkpoint_tick, capacity)?;
    let parts = snapshot.into_parts();
    crate::closed_loop_sleep::replay_batch_from_checkpoint_parts(&parts, row.brain_slot.record().synapse_count)
}

pub fn decode_exact_population_completed_sleep_staging(
    row: &GpuExactPopulationCaptureRowV1,
    checkpoint_tick: Tick,
    capacity: &BrainCapacityClass,
    request: &GpuConsolidationRequest,
    staged: &ConsolidationStagedOutput,
) -> Result<GpuCompletedSleepStagingParts, ScaffoldContractError> {
    request.validate_contract()?;
    let captured_job = row.completed_sleep().ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let receipt = &captured_job.receipt;
    let identity = row.identity();
    if captured_job.request != *request
        || receipt.handle.organism_id() != identity.organism_id
        || receipt.handle.class_id() != identity.class_id
        || receipt.handle.phenotype_hash() != identity.phenotype_hash
        || receipt.handle.slot() != identity.slot
        || receipt.handle.generation() != identity.slot_generation
        || receipt.input_generation != identity.active_weight_generation
        || receipt.input_generation != request.input_generation
        || receipt.input_digest != request.input_digest
        || receipt.replay_digest != request.replay_digest
        || receipt.cycle_id != request.cycle_id
        || receipt.staged != *staged
        || captured_job.restored_completed != captured_job.restored_staging_digest.is_some()
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let (_, snapshot) = decode_exact_population_capture_row(row, checkpoint_tick, capacity)?;
    let parts = snapshot.into_parts();
    let words = bytemuck::try_cast_slice::<u8, u32>(row.mutable_state_bytes())
        .map_err(|_| ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let base = row.ranges.mutable_state_words.start;
    let state: GpuSlotLearningStateRecord = record_from_range(words, base, &row.ranges.layout.learning_state_words)?;
    let completion: GpuSleepCompletionRecord =
        record_from_absolute_start(words, base, row.ranges.layout.diagnostic_words.start)?;
    if completion.schema_version != 1
        || completion.slot != row.identity().slot
        || completion.slot_generation != row.identity().slot_generation
        || completion.status != 1
        || join_pair(completion.input_generation) != request.input_generation
        || join_pair(completion.output_generation) != staged.output_generation
        || completion.output_weight_bank != u32::from(staged.output_weight_bank)
        || completion.replay_span_count != state.replay_span_count
        || join_pair(completion.job_id) != staged.job_id.raw()
        || completion.reserved != [0; 2]
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let replay_spans = parts
        .replay_spans
        .iter()
        .map(|span| GpuReplaySynapseSpanRecord {
            local_synapse_id: span.local_synapse_id,
            sample_start: span.sample_start,
            sample_count: 0,
            reserved: 0,
        })
        .collect::<Vec<_>>();
    let staging = GpuCompletedSleepStagingInputParts {
        output_weight_generation: staged.output_generation,
        output_weight_bank: staged.output_weight_bank,
        lifetime_bank_0_bits: parts.lifetime_bank_0_bits,
        lifetime_bank_1_bits: parts.lifetime_bank_1_bits,
        fast_bank_0_bits: parts.fast_bank_0_bits,
        fast_bank_1_bits: parts.fast_bank_1_bits,
        eligibility_reset_generation: staged.eligibility_reset_generation,
        output_eligibility_bank: staged.output_eligibility_bank,
        recurrent_eligibility_bank_0_bits: vec![0; parts.recurrent_eligibility_bank_0_bits.len()],
        recurrent_eligibility_bank_1_bits: vec![0; parts.recurrent_eligibility_bank_1_bits.len()],
        decoder_eligibility_bank_0_bits: vec![0; parts.decoder_eligibility_bank_0_bits.len()],
        decoder_eligibility_bank_1_bits: vec![0; parts.decoder_eligibility_bank_1_bits.len()],
        replay_journal_generation: staged.replay_journal_generation,
        replay_journal_cursor: staged.replay_journal_cursor,
        replay_journal_event_count: staged.replay_journal_event_count,
        replay_events: vec![GpuReplayEventRecord::zeroed(); parts.replay_events.len()],
        replay_spans,
        replay_samples: vec![0; parts.replay_samples.len()],
    };
    validate_completed_staging_against(
        captured_job.receipt.handle,
        request,
        staged,
        &staging,
        row.brain_slot.record().synapse_count as usize,
        row.brain_slot.record().recurrent_synapse_count as usize,
        (row.brain_slot.record().synapse_count - row.brain_slot.record().recurrent_synapse_count) as usize,
    )?;
    GpuCompletedSleepStagingParts::recapture(staging, captured_job.restored_staging_digest)
}

const fn split_checkpoint_digest(values: [u64; 4]) -> [u32; 8] {
    [
        values[0] as u32,
        (values[0] >> 32) as u32,
        values[1] as u32,
        (values[1] >> 32) as u32,
        values[2] as u32,
        (values[2] >> 32) as u32,
        values[3] as u32,
        (values[3] >> 32) as u32,
    ]
}

/// Post-dispatch candidate logits for offline causal diagnostics.
/// Gameplay consumes the compact winning-selection record instead.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuCandidateLogitEvidenceSnapshot {
    pub handle: GpuBrainHandle,
    pub dispatch_generation: u64,
    pub originating_tick: Tick,
    pub frame_digest: PerceptionFrameDigest,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PendingEligibilityRestoreParts {
    joint_selection: Option<alife_core::JointActionSelectionV1>,
    dispatch_generation: u64,
    originating_tick: Tick,
    frame_digest: PerceptionFrameDigest,
    active_activation_side: u8,
    candidate_index: u16,
    action_id: ActionId,
    action_family: CandidateActionFamily,
    candidate_feature_digest: CandidateFeatureDigest,
    active_eligibility_generation: u64,
    staging_eligibility_generation: u64,
}

/// Versioned scalar identity for reusing an already-published exact neural
/// checkpoint. It binds every mutable GPU bank/generation/side plus the exact
/// pending-learning and V11 topology authority, without reading neural buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuCompactCheckpointAuthorityV1 {
    schema_version: u16,
    active_activation_side: u8,
    logical_dispatch_generation: u64,
    active_weight_generation: u64,
    active_weight_bank: u8,
    active_eligibility_generation: u64,
    inactive_eligibility_generation: u64,
    active_eligibility_bank: u8,
    replay_journal_generation: u64,
    replay_journal_cursor: u32,
    replay_journal_event_count: u32,
    transaction_generation: u64,
    last_learning_replay_key: Option<OutcomeCreditReplayKey>,
    pending_eligibility: Option<PendingEligibilityRestoreParts>,
    v11: GpuV11Checkpoint,
}

impl GpuCompactCheckpointAuthorityV1 {
    /// Compare an authenticated asset against its host transaction. The
    /// published matrix is mutable shader output, like the activation banks.
    /// Its asset digest and dispatch generation bind it to the captured tick.
    /// The host record has only the seed installed on admission or restore.
    /// Keep full equality for live-to-live comparisons, so an explicit
    /// restore to a different matrix also invalidates a pending journal.
    pub fn matches_published_cut(&self, mut published: Self) -> bool {
        if published.v11.vnext_config.kv_scratchpad_enabled {
            published.v11.vnext_kv_scratchpad.clone_from(&self.v11.vnext_kv_scratchpad);
        }
        self == &published
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        active_activation_side: u8,
        logical_dispatch_generation: u64,
        active_weight_generation: u64,
        active_weight_bank: u8,
        active_eligibility_generation: u64,
        inactive_eligibility_generation: u64,
        active_eligibility_bank: u8,
        replay_journal_generation: u64,
        replay_journal_cursor: u32,
        replay_journal_event_count: u32,
        transaction_generation: u64,
        last_learning_replay_key: Option<OutcomeCreditReplayKey>,
        pending_eligibility: Option<PendingEligibilityRestoreParts>,
        v11: GpuV11Checkpoint,
    ) -> Result<Self, ScaffoldContractError> {
        if active_activation_side > 1
            || logical_dispatch_generation == 0
            || active_weight_generation == 0
            || active_weight_bank > 1
            || active_eligibility_generation == 0
            || (inactive_eligibility_generation != 0
                && active_eligibility_generation.checked_add(1) != Some(inactive_eligibility_generation))
            || active_eligibility_bank > 1
            || replay_journal_generation == 0
            || transaction_generation == 0
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        Ok(Self {
            schema_version: GPU_COMPACT_CHECKPOINT_AUTHORITY_SCHEMA_VERSION,
            active_activation_side,
            logical_dispatch_generation,
            active_weight_generation,
            active_weight_bank,
            active_eligibility_generation,
            inactive_eligibility_generation,
            active_eligibility_bank,
            replay_journal_generation,
            replay_journal_cursor,
            replay_journal_event_count,
            transaction_generation,
            last_learning_replay_key,
            pending_eligibility,
            v11,
        })
    }
}

impl PendingEligibilityRestoreParts {
    pub const fn joint_selection(self) -> Option<alife_core::JointActionSelectionV1> {
        self.joint_selection
    }
    pub fn with_joint_selection(
        mut self,
        joint: Option<alife_core::JointActionSelectionV1>,
    ) -> Result<Self, ScaffoldContractError> {
        if let Some(proof) = joint {
            proof.validate()?;
            if !proof.candidate_slots().contains(
                &(self.candidate_index.checked_add(1).ok_or(ScaffoldContractError::LearningEvidenceMismatch)?),
            ) {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
        }
        self.joint_selection = joint;
        Ok(self)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        dispatch_generation: u64,
        originating_tick: Tick,
        frame_digest: PerceptionFrameDigest,
        active_activation_side: u8,
        candidate_index: u16,
        action_id: ActionId,
        action_family: CandidateActionFamily,
        candidate_feature_digest: CandidateFeatureDigest,
        active_eligibility_generation: u64,
        staging_eligibility_generation: u64,
    ) -> Result<Self, ScaffoldContractError> {
        action_id.validate()?;
        if usize::from(candidate_index) >= alife_core::MAX_ACTION_CANDIDATES
            || dispatch_generation == 0
            || frame_digest == PerceptionFrameDigest([0; 4])
            || active_activation_side > 1
            || candidate_feature_digest == CandidateFeatureDigest([0; 2])
            || active_eligibility_generation == 0
            || active_eligibility_generation.checked_add(1) != Some(staging_eligibility_generation)
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        Ok(Self {
            dispatch_generation,
            joint_selection: None,
            originating_tick,
            frame_digest,
            active_activation_side,
            candidate_index,
            action_id,
            action_family,
            candidate_feature_digest,
            active_eligibility_generation,
            staging_eligibility_generation,
        })
    }

    pub const fn dispatch_generation(self) -> u64 {
        self.dispatch_generation
    }

    pub const fn originating_tick(self) -> Tick {
        self.originating_tick
    }

    pub const fn frame_digest(self) -> PerceptionFrameDigest {
        self.frame_digest
    }

    pub const fn active_activation_side(self) -> u8 {
        self.active_activation_side
    }

    pub const fn candidate_index(self) -> u16 {
        self.candidate_index
    }

    pub const fn action_id(self) -> ActionId {
        self.action_id
    }

    pub const fn action_family(self) -> CandidateActionFamily {
        self.action_family
    }

    pub const fn candidate_feature_digest(self) -> CandidateFeatureDigest {
        self.candidate_feature_digest
    }

    pub const fn active_eligibility_generation(self) -> u64 {
        self.active_eligibility_generation
    }

    pub const fn staging_eligibility_generation(self) -> u64 {
        self.staging_eligibility_generation
    }

    fn write_canonical(self, digest: &mut CanonicalDigestBuilder) {
        digest.write_u64(self.dispatch_generation);
        digest.write_u64(self.originating_tick.raw());
        write_digest4(digest, self.frame_digest.0);
        digest.write_u8(self.active_activation_side);
        digest.write_u16(self.candidate_index);
        digest.write_u32(self.action_id.raw());
        digest.write_u8(self.action_family.raw());
        write_digest2(digest, self.candidate_feature_digest.0);
        digest.write_u64(self.active_eligibility_generation);
        digest.write_u64(self.staging_eligibility_generation);
        if let Some(joint) = self.joint_selection {
            digest.write_bytes(b"alife.pending-joint-action.v1");
            joint.write_canonical(digest);
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GpuBrainCheckpointParts {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub phenotype_hash: PhenotypeHash,
    pub checkpoint_tick: Tick,
    pub active_activation_side: u8,
    pub logical_dispatch_generation: u64,
    pub activation_a_bits: Vec<u32>,
    pub activation_b_bits: Vec<u32>,
    pub neuron_homeostasis_bits: Vec<u32>,
    pub active_weight_generation: u64,
    pub active_weight_bank: u8,
    pub lifetime_bank_0_bits: Vec<u32>,
    pub lifetime_bank_1_bits: Vec<u32>,
    pub fast_bank_0_bits: Vec<u32>,
    pub fast_bank_1_bits: Vec<u32>,
    pub active_eligibility_generation: u64,
    pub inactive_eligibility_generation: u64,
    pub active_eligibility_bank: u8,
    pub learning_transaction_generation: u64,
    pub recurrent_eligibility_bank_0_bits: Vec<u32>,
    pub recurrent_eligibility_bank_1_bits: Vec<u32>,
    pub decoder_eligibility_bank_0_bits: Vec<u32>,
    pub decoder_eligibility_bank_1_bits: Vec<u32>,
    pub replay_journal_generation: u64,
    pub replay_journal_cursor: u32,
    pub replay_journal_event_count: u32,
    pub replay_events: Vec<GpuReplayEventRecord>,
    pub replay_spans: Vec<GpuReplaySynapseSpanRecord>,
    pub replay_samples: Vec<u32>,
    pub last_learning_replay_key: Option<OutcomeCreditReplayKey>,
    pub pending_eligibility: Option<PendingEligibilityRestoreParts>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuBrainCheckpointSnapshot {
    parts: GpuBrainCheckpointParts,
    canonical_digest: [u64; 4],
}

impl GpuBrainCheckpointSnapshot {
    pub fn try_from_parts(parts: GpuBrainCheckpointParts) -> Result<Self, ScaffoldContractError> {
        validate_checkpoint_parts(&parts)?;
        let canonical_digest = checkpoint_digest(&parts)?;
        Ok(Self { parts, canonical_digest })
    }

    pub const fn canonical_digest(&self) -> [u64; 4] {
        self.canonical_digest
    }

    pub const fn has_pending_eligibility(&self) -> bool {
        self.parts.pending_eligibility.is_some()
    }

    pub fn into_parts(self) -> GpuBrainCheckpointParts {
        self.parts
    }

    /// Transport a sealed neural checkpoint into a checked larger layout. The
    /// target template may come from a freshly initialized research slot or a
    /// detached plan of the same shape. Unmapped state must be exactly zero.
    #[cfg(feature = "training-rollout")]
    pub fn transport_growth_anchors(
        &self,
        target: &Self,
        growth: &alife_core::PhenotypeGrowthReceipt,
        source_phenotype: &BrainPhenotype,
        target_phenotype: &BrainPhenotype,
        source_topology: &GpuLiveTopologyCheckpointV1,
        target_topology: &GpuLiveTopologyCheckpointV1,
    ) -> Result<Self, ScaffoldContractError> {
        use alife_core::LearningSequenceGuard;

        self.validate()?;
        target.validate()?;
        let old = &self.parts;
        let template = &target.parts;
        let fail = || ScaffoldContractError::ConsolidationGenerationMismatch;
        if old.organism_id != template.organism_id
            || old.checkpoint_tick != template.checkpoint_tick
            || old.phenotype_hash != growth.source_hash
            || template.phenotype_hash != growth.target_hash
            || !growth.language_codebook_preserved
            || old.pending_eligibility.is_some()
            || template.pending_eligibility.is_some()
            || template.last_learning_replay_key.is_some()
            || template.replay_journal_event_count != 0
            || old.activation_a_bits.len() != source_phenotype.neuron_count() as usize
            || template.activation_a_bits.len() != target_phenotype.neuron_count() as usize
            || old.lifetime_bank_0_bits.len() != source_topology.total_synapse_count as usize
            || template.lifetime_bank_0_bits.len() != target_topology.total_synapse_count as usize
            || old.recurrent_eligibility_bank_0_bits.len() != source_topology.recurrent_synapse_count as usize
            || template.recurrent_eligibility_bank_0_bits.len() != target_topology.recurrent_synapse_count as usize
            || old.replay_events.len() != source_phenotype.replay_capture_plan().event_capacity() as usize
            || old.replay_events.len() != template.replay_events.len()
            || old.replay_samples.len() != template.replay_samples.len()
            || old.replay_spans.len() != template.replay_spans.len()
        {
            return Err(fail());
        }
        let neurons = &growth.source_to_target_neurons;
        let synapses =
            gpu_growth_synapse_anchors(growth, source_phenotype, target_phenotype, source_topology, target_topology)?;
        let old_recurrent = old.recurrent_eligibility_bank_0_bits.len();
        let next_recurrent = template.recurrent_eligibility_bank_0_bits.len();
        let (recurrent, decoder) = synapses.split_at_checked(old_recurrent).ok_or_else(fail)?;
        let next_decoder = decoder
            .iter()
            .map(|&index| {
                usize::try_from(index)
                    .ok()
                    .and_then(|index| index.checked_sub(next_recurrent))
                    .and_then(|index| u32::try_from(index).ok())
                    .ok_or_else(fail)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut next_homeostasis = Vec::with_capacity(template.neuron_homeostasis_bits.len());
        for &index in neurons {
            let pair = index.checked_mul(2).ok_or_else(fail)?;
            next_homeostasis.extend([pair, pair + 1]);
        }
        let mut parts = old.clone();
        parts.phenotype_hash = template.phenotype_hash;
        let mut learning = LearningSequenceGuard::restore_validated(
            old.organism_id,
            old.phenotype_hash,
            old.last_learning_replay_key,
        )?;
        learning.rebind_phenotype(old.phenotype_hash, template.phenotype_hash)?;
        parts.last_learning_replay_key = learning.last_committed();
        macro_rules! remap {
            ($field:ident, $map:expr) => {
                parts.$field = growth_plane(&old.$field, &template.$field, $map)?;
            };
        }
        remap!(activation_a_bits, neurons);
        remap!(activation_b_bits, neurons);
        remap!(neuron_homeostasis_bits, &next_homeostasis);
        remap!(lifetime_bank_0_bits, &synapses);
        remap!(lifetime_bank_1_bits, &synapses);
        remap!(fast_bank_0_bits, &synapses);
        remap!(fast_bank_1_bits, &synapses);
        remap!(recurrent_eligibility_bank_0_bits, recurrent);
        remap!(recurrent_eligibility_bank_1_bits, recurrent);
        remap!(decoder_eligibility_bank_0_bits, &next_decoder);
        remap!(decoder_eligibility_bank_1_bits, &next_decoder);
        for span in &mut parts.replay_spans {
            span.local_synapse_id = *synapses.get(span.local_synapse_id as usize).ok_or_else(fail)?;
        }
        parts.replay_spans.sort_by_key(|span| span.local_synapse_id);
        if parts
            .replay_spans
            .iter()
            .map(|s| s.local_synapse_id)
            .ne(template.replay_spans.iter().map(|s| s.local_synapse_id))
        {
            return Err(fail());
        }
        let span_len = old.replay_events.len();
        for (slot, span) in parts.replay_spans.iter_mut().enumerate() {
            let source = span.sample_start as usize;
            let target = slot * span_len;
            parts.replay_samples[target..target + span_len]
                .copy_from_slice(&old.replay_samples[source..source + span_len]);
            span.sample_start = u32::try_from(target).map_err(|_| fail())?;
        }
        Self::try_from_parts(parts)
    }

    fn validate(&self) -> Result<(), ScaffoldContractError> {
        validate_checkpoint_parts(&self.parts)?;
        if self.canonical_digest != checkpoint_digest(&self.parts)? {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        Ok(())
    }
}

#[cfg(feature = "training-rollout")]
fn growth_plane(old: &[u32], template: &[u32], map: &[u32]) -> Result<Vec<u32>, ScaffoldContractError> {
    let fail = || ScaffoldContractError::ConsolidationGenerationMismatch;
    if old.len() != map.len() || old.len() > template.len() {
        return Err(fail());
    }
    let mut new = template.to_vec();
    let mut bound = vec![false; template.len()];
    for (&value, &target) in old.iter().zip(map) {
        let index = target as usize;
        let slot = bound.get_mut(index).ok_or_else(fail)?;
        if std::mem::replace(slot, true) {
            return Err(fail());
        }
        new[index] = value;
    }
    if new.iter().zip(bound).any(|(&value, inherited)| !inherited && value != 0) {
        return Err(fail());
    }
    Ok(new)
}

#[cfg(all(test, feature = "training-rollout"))]
#[test]
fn research_growth_plane_rejects_aliases_and_nonzero_reserve() {
    let active = [0x8000_0000, 0x3f80_0000];
    assert_eq!(growth_plane(&active, &[0; 4], &[1, 3]).unwrap(), vec![0, active[0], 0, active[1]]);
    assert!(growth_plane(&active, &[1, 0, 0, 0], &[1, 3]).is_err());
    assert!(growth_plane(&active, &[0; 4], &[2, 2]).is_err());
    assert!(growth_plane(&active, &[0; 4], &[1, u32::MAX]).is_err());
}

#[cfg(feature = "training-rollout")]
fn gpu_growth_synapse_anchors(
    growth: &alife_core::PhenotypeGrowthReceipt,
    source_phenotype: &BrainPhenotype,
    target_phenotype: &BrainPhenotype,
    source: &GpuLiveTopologyCheckpointV1,
    target: &GpuLiveTopologyCheckpointV1,
) -> Result<Vec<u32>, ScaffoldContractError> {
    use std::collections::{BTreeMap, VecDeque};

    use crate::GpuPhenotypeUpload;

    let invalid = || ScaffoldContractError::InvalidSparseProjectionSchema;
    source.validate_for_capacity(&BrainCapacityClass::n2048())?;
    target.validate_for_capacity(&BrainCapacityClass::n4096_research())?;
    growth.validate_embedding(source_phenotype, target_phenotype)?;
    if source.v11_checkpoint.dendritic_branches.branches().len()
        > usize::from(source_phenotype.cognitive_architecture().dendritic_branch_capacity())
        || *source
            != GpuLiveTopologyCheckpointV1::recompile_for_phenotype(source_phenotype, source.v11_checkpoint.clone())?
        || *target
            != GpuLiveTopologyCheckpointV1::recompile_n4096_research(target_phenotype, target.v11_checkpoint.clone())?
        || source.v11_checkpoint.transport_growth_topology(&growth.source_to_target_neurons, target.neuron_count)?
            != target.v11_checkpoint
        || source.phenotype_hash != growth.source_hash
        || target.phenotype_hash != growth.target_hash
        || source.phenotype_hash != source_phenotype.phenotype_hash()
        || target.phenotype_hash != target_phenotype.phenotype_hash()
    {
        return Err(invalid());
    }
    let anchor = |index: u32| growth.source_to_target_neurons.get(index as usize).copied().ok_or_else(invalid);
    let mut target_edges = BTreeMap::<_, VecDeque<u32>>::new();
    for (neuron, bounds) in target.target_offsets.windows(2).enumerate() {
        for index in bounds[0]..bounds[1] {
            let i = index as usize;
            target_edges
                .entry((
                    neuron as u32,
                    target.source_indices[i],
                    target.route_indices[i],
                    target.genetic_weight_bits[i],
                    target.alpha_bits[i],
                ))
                .or_default()
                .push_back(index);
        }
    }
    let mut mapped = vec![u32::MAX; source.total_synapse_count as usize];
    for (neuron, bounds) in source.target_offsets.windows(2).enumerate() {
        for index in bounds[0]..bounds[1] {
            let i = index as usize;
            mapped[i] = target_edges
                .get_mut(&(
                    anchor(neuron as u32)?,
                    anchor(source.source_indices[i])?,
                    source.route_indices[i],
                    source.genetic_weight_bits[i],
                    source.alpha_bits[i],
                ))
                .and_then(VecDeque::pop_front)
                .ok_or_else(invalid)?;
        }
    }
    let old_upload = GpuPhenotypeUpload::try_from(source_phenotype).map_err(map_gpu_contract_error)?;
    let new_upload = GpuPhenotypeUpload::try_from(target_phenotype).map_err(map_gpu_contract_error)?;
    let old_base = old_upload.source_indices.len() as u32;
    let new_base = new_upload.source_indices.len() as u32;
    let old_shift = source.recurrent_synapse_count.checked_sub(old_base).ok_or_else(invalid)?;
    let new_shift = target.recurrent_synapse_count.checked_sub(new_base).ok_or_else(invalid)?;
    for (canonical, &old_local) in old_upload.canonical_to_local_synapse.iter().enumerate() {
        if old_local < old_base {
            continue;
        }
        let target_canonical = *growth.source_to_target_synapses.get(canonical).ok_or_else(invalid)?;
        let new_local = *new_upload.canonical_to_local_synapse.get(target_canonical as usize).ok_or_else(invalid)?;
        if new_local < new_base {
            return Err(invalid());
        }
        let old_index = (old_local + old_shift) as usize;
        let new_index = (new_local + new_shift) as usize;
        if source.genetic_weight_bits.get(old_index) != target.genetic_weight_bits.get(new_index)
            || source.alpha_bits.get(old_index) != target.alpha_bits.get(new_index)
        {
            return Err(invalid());
        }
        *mapped.get_mut(old_index).ok_or_else(invalid)? = new_index as u32;
    }
    if mapped.contains(&u32::MAX) {
        return Err(invalid());
    }
    Ok(mapped)
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuBrainRestoreRequest {
    snapshot: GpuBrainCheckpointSnapshot,
}

impl GpuBrainRestoreRequest {
    pub fn try_new(snapshot: GpuBrainCheckpointSnapshot) -> Result<Self, ScaffoldContractError> {
        snapshot.validate()?;
        Ok(Self { snapshot })
    }

    fn into_snapshot(self) -> GpuBrainCheckpointSnapshot {
        self.snapshot
    }
}

/// One resident submitted for batched exact GPU restore.
#[derive(Debug, Clone)]
pub struct GpuBrainBatchRestoreItem {
    pub organism_id: OrganismId,
    pub phenotype: BrainPhenotype,
    pub live_topology: Option<GpuLiveTopologyCheckpointV1>,
    pub request: GpuBrainRestoreRequest,
}

enum DirectRestoreTopology {
    Fresh,
    Live(Box<GpuLiveTopologyCheckpointV1>),
    ResearchV11(Option<Box<GpuV11Checkpoint>>),
}

struct DirectRestoreInput {
    organism_id: OrganismId,
    phenotype: BrainPhenotype,
    topology: DirectRestoreTopology,
    request: GpuBrainRestoreRequest,
}

struct ShadowChunkState {
    chunk_index: usize,
    free_slots: Vec<u32>,
    new_chunk_index: Option<usize>,
}

struct PlannedNewChunk {
    class_raw: u16,
    chunk_index: usize,
    plan: GpuFixedClassArenaPlan,
    initial_generations: Vec<u32>,
    initial_retired: BTreeSet<u32>,
    initial_free_slots: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlannedSlotPlacement {
    class_raw: u16,
    chunk_index: usize,
    slot: u32,
    generation: u32,
    new_chunk_index: Option<usize>,
    allocates_new_chunk: Option<usize>,
    event_kind: GpuAllocationEventKind,
    transient_peak_physical_bytes: u64,
}

struct RestoreSlotPlannerState {
    runtime_profile: GpuRuntimeProfile,
    runtime_budget: GpuRuntimeBudget,
    device_limits: wgpu::Limits,
    allocation_generation: u64,
    live_brains: u32,
    logical_committed_bytes: u64,
    physical_allocated_bytes: u64,
    watermarks: BTreeMap<(u16, u32), u32>,
    class_pools: BTreeMap<u16, Vec<ShadowChunkState>>,
    new_chunks: Vec<PlannedNewChunk>,
}

impl RestoreSlotPlannerState {
    fn from_backend(backend: &GpuClosedLoopBackend) -> Self {
        let class_pools = backend
            .class_buckets
            .iter()
            .map(|(&class_raw, pool)| {
                let chunks = pool
                    .chunks
                    .iter()
                    .enumerate()
                    .map(|(chunk_index, bucket)| ShadowChunkState {
                        chunk_index,
                        free_slots: bucket.free_slots.clone(),
                        new_chunk_index: None,
                    })
                    .collect();
                (class_raw, chunks)
            })
            .collect();
        Self {
            runtime_profile: backend.runtime_profile,
            runtime_budget: backend.runtime_budget,
            device_limits: backend.device.limits(),
            allocation_generation: backend.admission.allocation_generation,
            live_brains: backend.admission.live_brains,
            logical_committed_bytes: backend.admission.logical_committed_bytes,
            physical_allocated_bytes: backend.admission.physical_allocated_bytes,
            watermarks: backend.slot_generation_watermarks.clone(),
            class_pools,
            new_chunks: Vec::new(),
        }
    }

    fn plan_next_slot(
        &mut self,
        capacity: BrainCapacityClass,
        allow_research: bool,
        check_growth: impl FnOnce(u64) -> Result<(), ScaffoldContractError>,
    ) -> Result<PlannedSlotPlacement, ScaffoldContractError> {
        let next_allocation_generation =
            self.allocation_generation.checked_add(1).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let slot_receipt =
            GpuFixedClassArenaPlan::new(capacity, 1, self.runtime_budget.physical_allocation_ceiling_bytes)
                .map_err(map_gpu_contract_error)?
                .slot_allocation_receipt()
                .map_err(map_gpu_contract_error)?;
        let next_logical_bytes = self
            .logical_committed_bytes
            .checked_add(slot_receipt.logical_slot_commit_bytes)
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        if self.live_brains >= self.runtime_budget.max_hot_brains
            || next_logical_bytes > self.runtime_budget.logical_neural_heap_budget_bytes
        {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let class_raw = capacity.id().raw();
        let current_physical = self.physical_allocated_bytes;
        let reusable = self.class_pools.get(&class_raw).and_then(|chunks| {
            chunks.iter().enumerate().find_map(|(pool_idx, chunk)| {
                let slot = *chunk.free_slots.last()?;
                let generation = self.watermarks.get(&(class_raw, slot)).copied().unwrap_or(0).checked_add(1)?;
                Some((pool_idx, chunk.chunk_index, slot, generation, chunk.new_chunk_index))
            })
        });
        let placement = if let Some((pool_idx, chunk_index, slot, generation, new_chunk_index)) = reusable {
            let popped = self
                .class_pools
                .get_mut(&class_raw)
                .and_then(|chunks| chunks.get_mut(pool_idx))
                .and_then(|chunk| chunk.free_slots.pop());
            if popped != Some(slot) {
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            PlannedSlotPlacement {
                class_raw,
                chunk_index,
                slot,
                generation,
                new_chunk_index,
                allocates_new_chunk: None,
                event_kind: GpuAllocationEventKind::AdmitFromRetainedSlot,
                transient_peak_physical_bytes: current_physical,
            }
        } else {
            let remaining_hot = self
                .runtime_profile
                .max_hot_brains
                .checked_sub(self.live_brains)
                .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            let chunk_slots = if allow_research { 1 } else { u32::from(self.runtime_profile.growth_chunk_slots) };
            let slot_capacity = chunk_slots.min(remaining_hot);
            if slot_capacity == 0 {
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            let plan = GpuFixedClassArenaPlan::new(
                capacity,
                slot_capacity,
                self.runtime_budget.physical_allocation_ceiling_bytes,
            )
            .map_err(map_gpu_contract_error)?;
            let transient_peak = current_physical
                .checked_add(plan.aggregate_resident_bytes())
                .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            check_growth(transient_peak)?;
            if transient_peak > self.runtime_budget.physical_allocation_ceiling_bytes
                || !plan.fits_device_limits(&self.device_limits)
            {
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            let slot_count =
                usize::try_from(slot_capacity).map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
            let mut free_slots = (0..slot_capacity).rev().collect::<Vec<_>>();
            let mut initial_generations = vec![0; slot_count];
            let mut initial_retired = BTreeSet::new();
            for candidate_slot in 0..slot_capacity {
                if let Some(previous) = self.watermarks.get(&(class_raw, candidate_slot)).copied() {
                    initial_generations[candidate_slot as usize] = previous;
                    if previous == u32::MAX {
                        initial_retired.insert(candidate_slot);
                        free_slots.retain(|free_slot| *free_slot != candidate_slot);
                    }
                }
            }
            let initial_free_slots = free_slots.clone();
            let slot = free_slots.pop().ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            let generation = self
                .watermarks
                .get(&(class_raw, slot))
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            let new_chunk_index = self.new_chunks.len();
            let pool = self.class_pools.entry(class_raw).or_default();
            let chunk_index = pool.len();
            pool.push(ShadowChunkState { chunk_index, free_slots, new_chunk_index: Some(new_chunk_index) });
            self.new_chunks.push(PlannedNewChunk {
                class_raw,
                chunk_index,
                plan,
                initial_generations,
                initial_retired,
                initial_free_slots,
            });
            self.physical_allocated_bytes = transient_peak;
            PlannedSlotPlacement {
                class_raw,
                chunk_index,
                slot,
                generation,
                new_chunk_index: Some(new_chunk_index),
                allocates_new_chunk: Some(new_chunk_index),
                event_kind: GpuAllocationEventKind::AdmitFromNewChunk,
                transient_peak_physical_bytes: transient_peak,
            }
        };
        self.watermarks.insert((class_raw, placement.slot), placement.generation);
        self.allocation_generation = next_allocation_generation;
        self.live_brains = self.live_brains.checked_add(1).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        self.logical_committed_bytes = next_logical_bytes;
        Ok(placement)
    }
}

struct AppliedCheckpointMutableState {
    pending_receipt: Option<PendingEligibilityReceipt>,
    pending_record: GpuPendingEligibilityRecord,
    learning_sequence_guard: LearningSequenceGuard,
    next_dispatch_generation_min: u64,
}

struct PlannedDirectRestoreSlot {
    placement: PlannedSlotPlacement,
    handle: GpuBrainHandle,
    phenotype: BrainPhenotype,
    topology: DirectRestoreTopology,
    parts: GpuBrainCheckpointParts,
    checkpoint_digest: [u64; 4],
}

struct PreparedDirectRestoreSlot {
    placement: PlannedSlotPlacement,
    handle: GpuBrainHandle,
    phenotype: BrainPhenotype,
    upload: GpuFixedSlotUpload,
    v11: GpuV11CausalState,
    applied: AppliedCheckpointMutableState,
    active_activation_side: u8,
    logical_dispatch_generation: u64,
    active_weight_generation: u64,
    active_weight_bank: u8,
    active_eligibility_generation: u64,
    inactive_eligibility_generation: u64,
    active_eligibility_bank: u8,
    replay_journal_generation: u64,
    replay_journal_cursor: u32,
    replay_journal_event_count: u32,
    learning_transaction_generation: u64,
    checkpoint_digest: [u64; 4],
}

/// Opaque CPU-compiled batch of direct GPU brain restores ready for a single
/// batched queue upload and fence. Exposes neither uncommitted handles nor
/// unchecked receipts, and cannot be committed if any item failed preparation.
pub struct PreparedGpuBrainsRestoreBatch {
    requested_count: usize,
    backend_instance_id: NonZeroU64,
    expected_admission_generation: u64,
    #[cfg(feature = "hot-weight-workbench")]
    max_transient_peak_physical_bytes: u64,
    slots: Vec<PreparedDirectRestoreSlot>,
    new_chunks: Vec<PlannedNewChunk>,
    first_error: Option<(usize, ScaffoldContractError)>,
}

impl PreparedGpuBrainsRestoreBatch {
    pub fn valid_prefix_len(&self) -> usize {
        self.slots.len()
    }

    pub fn has_error(&self) -> bool {
        self.first_error.is_some()
    }

    /// Consumes the prepared batch to extract its earliest preparation error,
    /// ensuring an errored partial batch can never be passed to commit.
    pub fn into_first_error(self) -> Option<(usize, ScaffoldContractError)> {
        self.first_error
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuBrainRestoreReceipt {
    pub handle: GpuBrainHandle,
    pub pending_eligibility: Option<PendingEligibilityReceipt>,
    pub active_weight_generation: u64,
    pub active_weight_bank: u8,
    pub active_eligibility_generation: u64,
    pub active_eligibility_bank: u8,
    pub learning_transaction_generation: u64,
    pub replay_journal_generation: u64,
    pub replay_journal_cursor: u32,
    pub replay_journal_event_count: u32,
    pub checkpoint_digest: [u64; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuCompletedSleepStagingInputParts {
    pub output_weight_generation: u64,
    pub output_weight_bank: u8,
    pub lifetime_bank_0_bits: Vec<u32>,
    pub lifetime_bank_1_bits: Vec<u32>,
    pub fast_bank_0_bits: Vec<u32>,
    pub fast_bank_1_bits: Vec<u32>,
    pub eligibility_reset_generation: u64,
    pub output_eligibility_bank: u8,
    pub recurrent_eligibility_bank_0_bits: Vec<u32>,
    pub recurrent_eligibility_bank_1_bits: Vec<u32>,
    pub decoder_eligibility_bank_0_bits: Vec<u32>,
    pub decoder_eligibility_bank_1_bits: Vec<u32>,
    pub replay_journal_generation: u64,
    pub replay_journal_cursor: u32,
    pub replay_journal_event_count: u32,
    pub replay_events: Vec<GpuReplayEventRecord>,
    pub replay_spans: Vec<GpuReplaySynapseSpanRecord>,
    pub replay_samples: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuCompletedSleepStagingParts {
    parts: GpuCompletedSleepStagingInputParts,
    canonical_digest: [u64; 4],
}

impl GpuCompletedSleepStagingParts {
    /// Restoring Completed installs the original inactive bank on the new
    /// slot. A paused save may serialize it again, but must never synthesize
    /// a different reset, consume replay, or dispatch a second consolidation.
    fn recapture(
        parts: GpuCompletedSleepStagingInputParts,
        restored_digest: Option<[u64; 4]>,
    ) -> Result<Self, ScaffoldContractError> {
        let captured = Self::try_from_parts(parts)?;
        if restored_digest.is_some_and(|digest| digest != captured.canonical_digest()) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        Ok(captured)
    }

    pub fn try_from_parts(parts: GpuCompletedSleepStagingInputParts) -> Result<Self, ScaffoldContractError> {
        validate_completed_staging_parts(&parts)?;
        let canonical_digest = completed_staging_digest(&parts);
        Ok(Self { parts, canonical_digest })
    }

    pub const fn canonical_digest(&self) -> [u64; 4] {
        self.canonical_digest
    }

    pub fn into_parts(self) -> GpuCompletedSleepStagingInputParts {
        self.parts
    }

    fn validate(&self) -> Result<(), ScaffoldContractError> {
        validate_completed_staging_parts(&self.parts)?;
        if self.canonical_digest != completed_staging_digest(&self.parts) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        Ok(())
    }
}

fn validate_completed_staging_parts(parts: &GpuCompletedSleepStagingInputParts) -> Result<(), ScaffoldContractError> {
    let synapse_count = parts.lifetime_bank_0_bits.len();
    let recurrent_count = parts.recurrent_eligibility_bank_0_bits.len();
    let decoder_count = parts.decoder_eligibility_bank_0_bits.len();
    let event_capacity = parts.replay_events.len();
    let span_count = parts.replay_spans.len();
    if parts.output_weight_generation == 0
        || parts.output_weight_bank > 1
        || synapse_count == 0
        || parts.lifetime_bank_1_bits.len() != synapse_count
        || parts.fast_bank_0_bits.len() != synapse_count
        || parts.fast_bank_1_bits.len() != synapse_count
        || parts.eligibility_reset_generation == 0
        || parts.output_eligibility_bank > 1
        || recurrent_count == 0
        || decoder_count == 0
        || recurrent_count.checked_add(decoder_count) != Some(synapse_count)
        || parts.recurrent_eligibility_bank_1_bits.len() != recurrent_count
        || parts.decoder_eligibility_bank_1_bits.len() != decoder_count
        || parts.replay_journal_generation == 0
        || parts.replay_journal_cursor != 0
        || parts.replay_journal_event_count != 0
        || event_capacity == 0
        || event_capacity > 65_536
        || span_count == 0
        || parts.replay_samples.len() != event_capacity.saturating_mul(span_count)
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    for bits in [
        &parts.lifetime_bank_0_bits,
        &parts.lifetime_bank_1_bits,
        &parts.fast_bank_0_bits,
        &parts.fast_bank_1_bits,
        &parts.recurrent_eligibility_bank_0_bits,
        &parts.recurrent_eligibility_bank_1_bits,
        &parts.decoder_eligibility_bank_0_bits,
        &parts.decoder_eligibility_bank_1_bits,
    ] {
        validate_float_bits(bits)?;
    }
    if [
        &parts.recurrent_eligibility_bank_0_bits,
        &parts.recurrent_eligibility_bank_1_bits,
        &parts.decoder_eligibility_bank_0_bits,
        &parts.decoder_eligibility_bank_1_bits,
    ]
    .into_iter()
    .any(|words| words.iter().any(|word| *word != 0))
        || parts
            .replay_events
            .iter()
            .flat_map(|event| bytemuck::cast_slice::<GpuReplayEventRecord, u32>(std::slice::from_ref(event)))
            .any(|word| *word != 0)
        || parts.replay_samples.iter().any(|word| *word != 0)
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let mut previous_synapse = None;
    for (index, span) in parts.replay_spans.iter().enumerate() {
        let expected_start = index
            .checked_mul(event_capacity)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        if span.sample_start != expected_start
            || span.sample_count != 0
            || span.reserved != 0
            || usize::try_from(span.local_synapse_id).ok().is_none_or(|synapse| synapse >= synapse_count)
            || previous_synapse.is_some_and(|previous| previous >= span.local_synapse_id)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        previous_synapse = Some(span.local_synapse_id);
    }
    Ok(())
}

fn completed_staging_digest(parts: &GpuCompletedSleepStagingInputParts) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(COMPLETED_STAGING_DIGEST_DOMAIN);
    digest.write_u64(parts.output_weight_generation);
    digest.write_u8(parts.output_weight_bank);
    for words in
        [&parts.lifetime_bank_0_bits, &parts.lifetime_bank_1_bits, &parts.fast_bank_0_bits, &parts.fast_bank_1_bits]
    {
        write_word_sequence(&mut digest, words);
    }
    digest.write_u64(parts.eligibility_reset_generation);
    digest.write_u8(parts.output_eligibility_bank);
    for words in [
        &parts.recurrent_eligibility_bank_0_bits,
        &parts.recurrent_eligibility_bank_1_bits,
        &parts.decoder_eligibility_bank_0_bits,
        &parts.decoder_eligibility_bank_1_bits,
    ] {
        write_word_sequence(&mut digest, words);
    }
    digest.write_u64(parts.replay_journal_generation);
    digest.write_u32(parts.replay_journal_cursor);
    digest.write_u32(parts.replay_journal_event_count);
    digest.write_sequence_len(parts.replay_events.len());
    for event in &parts.replay_events {
        write_word_sequence(&mut digest, bytemuck::cast_slice(std::slice::from_ref(event)));
    }
    digest.write_sequence_len(parts.replay_spans.len());
    for span in &parts.replay_spans {
        write_word_sequence(&mut digest, span.words());
    }
    write_word_sequence(&mut digest, &parts.replay_samples);
    digest.finish256()
}

fn validate_checkpoint_parts(parts: &GpuBrainCheckpointParts) -> Result<(), ScaffoldContractError> {
    parts.organism_id.validate()?;
    let neuron_count = parts.activation_a_bits.len();
    let synapse_count = parts.lifetime_bank_0_bits.len();
    let recurrent_count = parts.recurrent_eligibility_bank_0_bits.len();
    let decoder_count = parts.decoder_eligibility_bank_0_bits.len();
    let event_capacity = parts.replay_events.len();
    let span_count = parts.replay_spans.len();
    let expected_sample_capacity =
        event_capacity.checked_mul(span_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if parts.schema_version != GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION
        || parts.phenotype_hash == PhenotypeHash([0; 4])
        || neuron_count == 0
        || parts.activation_b_bits.len() != neuron_count
        || parts.neuron_homeostasis_bits.len() != neuron_count.saturating_mul(2)
        || parts.active_activation_side > 1
        || parts.logical_dispatch_generation == 0
        || synapse_count == 0
        || parts.lifetime_bank_1_bits.len() != synapse_count
        || parts.fast_bank_0_bits.len() != synapse_count
        || parts.fast_bank_1_bits.len() != synapse_count
        || recurrent_count == 0
        || decoder_count == 0
        || recurrent_count.checked_add(decoder_count) != Some(synapse_count)
        || parts.recurrent_eligibility_bank_1_bits.len() != recurrent_count
        || parts.decoder_eligibility_bank_1_bits.len() != decoder_count
        || parts.active_weight_generation == 0
        || parts.active_weight_bank > 1
        || parts.active_eligibility_generation == 0
        || parts.active_eligibility_bank > 1
        || (parts.inactive_eligibility_generation != 0
            && parts.active_eligibility_generation.checked_add(1) != Some(parts.inactive_eligibility_generation))
        || parts.learning_transaction_generation == 0
        || parts.replay_journal_generation == 0
        || event_capacity == 0
        || event_capacity > 65_536
        || span_count == 0
        || parts.replay_samples.len() != expected_sample_capacity
        || usize::try_from(parts.replay_journal_event_count).ok().is_none_or(|count| count > event_capacity)
        || usize::try_from(parts.replay_journal_cursor).ok().is_none_or(|cursor| cursor >= event_capacity)
        || (usize::try_from(parts.replay_journal_event_count).ok() != Some(event_capacity)
            && parts.replay_journal_cursor != parts.replay_journal_event_count)
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    for bits in [
        &parts.activation_a_bits,
        &parts.activation_b_bits,
        &parts.neuron_homeostasis_bits,
        &parts.lifetime_bank_0_bits,
        &parts.lifetime_bank_1_bits,
        &parts.fast_bank_0_bits,
        &parts.fast_bank_1_bits,
        &parts.recurrent_eligibility_bank_0_bits,
        &parts.recurrent_eligibility_bank_1_bits,
        &parts.decoder_eligibility_bank_0_bits,
        &parts.decoder_eligibility_bank_1_bits,
    ] {
        validate_float_bits(bits)?;
    }
    validate_physical_replay(parts, synapse_count)?;
    let (active_recurrent, active_decoder) = if parts.active_eligibility_bank == 0 {
        (&parts.recurrent_eligibility_bank_0_bits, &parts.decoder_eligibility_bank_0_bits)
    } else {
        (&parts.recurrent_eligibility_bank_1_bits, &parts.decoder_eligibility_bank_1_bits)
    };
    // Admission/sleep may have no clock anchor only because their active traces
    // are zero. A pending or discarded inactive bank need not be zero.
    if parts.replay_journal_event_count == 0
        && active_recurrent.iter().chain(active_decoder).any(|bits| f32::from_bits(*bits) != 0.0)
    {
        return Err(ScaffoldContractError::LearningEvidenceMismatch);
    }
    if parts.pending_eligibility.is_some_and(|pending| pending.originating_tick() > parts.checkpoint_tick) {
        return Err(ScaffoldContractError::NonMonotonicTick);
    }
    if let Some(key) = parts.last_learning_replay_key {
        key.organism_id.validate()?;
        key.sequence_id.validate()?;
        if key.organism_id != parts.organism_id || key.phenotype_hash != parts.phenotype_hash {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        if parts.replay_journal_event_count != 0 {
            let newest = if parts.replay_journal_cursor == 0 {
                event_capacity - 1
            } else {
                parts.replay_journal_cursor as usize - 1
            };
            if join_pair(parts.replay_events[newest].sequence_id) != key.sequence_id.raw() {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
        }
    }
    match parts.pending_eligibility {
        Some(pending)
            if pending.dispatch_generation() == parts.logical_dispatch_generation
                && pending.active_activation_side() == parts.active_activation_side
                && pending.active_eligibility_generation() == parts.active_eligibility_generation
                && pending.staging_eligibility_generation() == parts.inactive_eligibility_generation => {}
        Some(_) => return Err(ScaffoldContractError::LearningEvidenceMismatch),
        None if parts.inactive_eligibility_generation == 0 => {}
        None => return Err(ScaffoldContractError::LearningEvidenceMismatch),
    }
    Ok(())
}

fn validate_physical_replay(
    parts: &GpuBrainCheckpointParts,
    synapse_count: usize,
) -> Result<(), ScaffoldContractError> {
    let capacity = parts.replay_events.len();
    let event_count = usize::try_from(parts.replay_journal_event_count)
        .map_err(|_| ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let cursor = usize::try_from(parts.replay_journal_cursor)
        .map_err(|_| ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let oldest = if event_count == capacity { cursor } else { 0 };
    let physical_order = (0..event_count).map(|offset| (oldest + offset) % capacity).collect::<Vec<_>>();
    let mut previous_sequence = None;
    let mut previous_tick = None;
    for physical in &physical_order {
        let event = parts.replay_events.get(*physical).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        let sequence = validate_replay_event(event)?;
        if previous_sequence.is_some_and(|previous| previous >= sequence) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let tick = Tick::new(join_pair(event.originating_tick));
        if previous_tick.is_some_and(|previous| previous > tick)
            || tick > parts.checkpoint_tick
            || parts.pending_eligibility.is_some_and(|pending| tick > pending.originating_tick())
        {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        previous_sequence = Some(sequence);
        previous_tick = Some(tick);
    }
    for event in &parts.replay_events {
        validate_float_values(&[
            event.prediction_residual,
            event.pain,
            event.homeostatic_improvement,
            event.frustration,
            event.novelty,
            event.social_consequence,
            event.biochemical_appetitive,
            event.biochemical_aversive,
        ])?;
    }
    let mut previous_synapse = None;
    for (capture_index, span) in parts.replay_spans.iter().enumerate() {
        let expected_start = capture_index
            .checked_mul(capacity)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        if span.reserved != 0
            || span.sample_start != expected_start
            || usize::try_from(span.sample_count).ok() != Some(event_count)
            || usize::try_from(span.local_synapse_id).ok().is_none_or(|synapse| synapse >= synapse_count)
            || previous_synapse.is_some_and(|previous| previous >= span.local_synapse_id)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        previous_synapse = Some(span.local_synapse_id);
        for physical in &physical_order {
            let sample_index = usize::try_from(span.sample_start)
                .ok()
                .and_then(|start| start.checked_add(*physical))
                .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
            let packed = *parts
                .replay_samples
                .get(sample_index)
                .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
            let (sample_event, eligibility) = crate::unpack_replay_eligibility_sample(packed);
            if usize::from(sample_event) != *physical || eligibility == i16::MIN {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
            }
        }
    }
    Ok(())
}

fn validate_replay_event(event: &GpuReplayEventRecord) -> Result<u64, ScaffoldContractError> {
    let sequence = join_pair(event.sequence_id);
    let frame_digest = join_u32x8(event.frame_digest);
    let feature_digest = join_u32x4(event.candidate_feature_digest);
    ActionId(event.action_id).validate()?;
    let family = u8::try_from(event.family).ok().and_then(|raw| CandidateActionFamily::try_from_raw(raw).ok());
    validate_float_values(&[
        event.prediction_residual,
        event.pain,
        event.homeostatic_improvement,
        event.frustration,
        event.novelty,
        event.social_consequence,
        event.biochemical_appetitive,
        event.biochemical_aversive,
    ])?;
    if sequence == 0
        || frame_digest == [0; 4]
        || feature_digest == [0; 2]
        || family.is_none()
        || [
            event.prediction_residual,
            event.pain,
            event.homeostatic_improvement,
            event.frustration,
            event.novelty,
            event.social_consequence,
            event.biochemical_appetitive,
            event.biochemical_aversive,
        ]
        .iter()
        .any(|value| !(-1.0..=1.0).contains(value))
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    Ok(sequence)
}

fn checkpoint_digest(parts: &GpuBrainCheckpointParts) -> Result<[u64; 4], ScaffoldContractError> {
    let mut digest = CanonicalDigestBuilder::new(CHECKPOINT_DIGEST_DOMAIN);
    digest.write_u16(parts.schema_version);
    digest.write_u64(parts.organism_id.raw());
    write_digest4(&mut digest, parts.phenotype_hash.0);
    digest.write_u64(parts.checkpoint_tick.raw());
    digest.write_u8(parts.active_activation_side);
    digest.write_u64(parts.logical_dispatch_generation);
    for bits in [&parts.activation_a_bits, &parts.activation_b_bits, &parts.neuron_homeostasis_bits] {
        write_word_sequence(&mut digest, bits);
    }
    digest.write_u64(parts.active_weight_generation);
    digest.write_u8(parts.active_weight_bank);
    for bits in
        [&parts.lifetime_bank_0_bits, &parts.lifetime_bank_1_bits, &parts.fast_bank_0_bits, &parts.fast_bank_1_bits]
    {
        write_word_sequence(&mut digest, bits);
    }
    digest.write_u64(parts.active_eligibility_generation);
    digest.write_u64(parts.inactive_eligibility_generation);
    digest.write_u8(parts.active_eligibility_bank);
    digest.write_u64(parts.learning_transaction_generation);
    for bits in [
        &parts.recurrent_eligibility_bank_0_bits,
        &parts.recurrent_eligibility_bank_1_bits,
        &parts.decoder_eligibility_bank_0_bits,
        &parts.decoder_eligibility_bank_1_bits,
    ] {
        write_word_sequence(&mut digest, bits);
    }
    digest.write_u64(parts.replay_journal_generation);
    digest.write_u32(parts.replay_journal_cursor);
    digest.write_u32(parts.replay_journal_event_count);
    digest.write_sequence_len(parts.replay_events.len());
    for event in &parts.replay_events {
        write_word_sequence(&mut digest, bytemuck::cast_slice(std::slice::from_ref(event)));
    }
    digest.write_sequence_len(parts.replay_spans.len());
    for span in &parts.replay_spans {
        write_word_sequence(&mut digest, span.words());
    }
    write_word_sequence(&mut digest, &parts.replay_samples);
    match parts.last_learning_replay_key {
        Some(key) => {
            digest.write_u8(1);
            digest.write_u64(key.organism_id.raw());
            write_digest4(&mut digest, key.phenotype_hash.0);
            digest.write_u64(key.sequence_id.raw());
        }
        None => digest.write_u8(0),
    }
    match parts.pending_eligibility {
        Some(pending) => {
            digest.write_u8(1);
            pending.write_canonical(&mut digest);
        }
        None => digest.write_u8(0),
    }
    Ok(digest.finish256())
}

fn validate_float_bits(bits: &[u32]) -> Result<(), ScaffoldContractError> {
    if bits.iter().any(|bits| *bits == 0x8000_0000 || !f32::from_bits(*bits).is_finite()) {
        return Err(ScaffoldContractError::NonFiniteFloat);
    }
    Ok(())
}

fn validate_float_values(values: &[f32]) -> Result<(), ScaffoldContractError> {
    if values.iter().any(|value| !value.is_finite() || value.to_bits() == 0x8000_0000) {
        return Err(ScaffoldContractError::NonFiniteFloat);
    }
    Ok(())
}

fn write_word_sequence(digest: &mut CanonicalDigestBuilder, words: &[u32]) {
    digest.write_sequence_len(words.len());
    for word in words {
        digest.write_u32(*word);
    }
}

fn write_digest4(digest: &mut CanonicalDigestBuilder, value: [u64; 4]) {
    for word in value {
        digest.write_u64(word);
    }
}

fn write_digest2(digest: &mut CanonicalDigestBuilder, value: [u64; 2]) {
    for word in value {
        digest.write_u64(word);
    }
}

const fn join_pair(value: [u32; 2]) -> u64 {
    value[0] as u64 | ((value[1] as u64) << 32)
}

const fn split_pair(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

const fn join_u32x8(value: [u32; 8]) -> [u64; 4] {
    [
        join_pair([value[0], value[1]]),
        join_pair([value[2], value[3]]),
        join_pair([value[4], value[5]]),
        join_pair([value[6], value[7]]),
    ]
}

const fn join_u32x4(value: [u32; 4]) -> [u64; 2] {
    [join_pair([value[0], value[1]]), join_pair([value[2], value[3]])]
}

const fn split_u64x2(value: [u64; 2]) -> [u32; 4] {
    let a = split_pair(value[0]);
    let b = split_pair(value[1]);
    [a[0], a[1], b[0], b[1]]
}

fn local_slice<'a>(
    words: &'a [u32],
    base: u32,
    range: &std::ops::Range<u32>,
) -> Result<&'a [u32], ScaffoldContractError> {
    let start = range
        .start
        .checked_sub(base)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let end = range
        .end
        .checked_sub(base)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    words.get(start..end).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)
}

fn exact_bits(
    words: &[u32],
    base: u32,
    range: &std::ops::Range<u32>,
    count: usize,
) -> Result<Vec<u32>, ScaffoldContractError> {
    Ok(local_slice(words, base, range)?
        .get(..count)
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?
        .to_vec())
}

fn record_from_range<T: bytemuck::Pod + Copy>(
    words: &[u32],
    base: u32,
    range: &std::ops::Range<u32>,
) -> Result<T, ScaffoldContractError> {
    let expected = size_of::<T>() / 4;
    let slice = local_slice(words, base, range)?
        .get(..expected)
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(slice)))
}

fn record_from_absolute_start<T: bytemuck::Pod + Copy>(
    words: &[u32],
    base: u32,
    absolute_start: u32,
) -> Result<T, ScaffoldContractError> {
    let start = absolute_start
        .checked_sub(base)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let end = start.checked_add(size_of::<T>() / 4).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let slice = words.get(start..end).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(slice)))
}

fn records_from_range<T: bytemuck::Pod + Copy>(
    words: &[u32],
    base: u32,
    range: &std::ops::Range<u32>,
    count: usize,
) -> Result<Vec<T>, ScaffoldContractError> {
    let word_count =
        count.checked_mul(size_of::<T>() / 4).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let slice = local_slice(words, base, range)?
        .get(..word_count)
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    Ok(bytemuck::cast_slice(slice).to_vec())
}

pub(crate) fn pending_parts_from_receipt(
    receipt: PendingEligibilityReceipt,
) -> Result<PendingEligibilityRestoreParts, ScaffoldContractError> {
    let identity = receipt.identity();
    PendingEligibilityRestoreParts::try_new(
        identity.dispatch_generation(),
        identity.originating_tick(),
        identity.frame_digest(),
        identity.active_activation_side(),
        identity.candidate_index(),
        identity.action_id(),
        identity.action_family(),
        identity.candidate_feature_digest(),
        identity.active_eligibility_generation(),
        identity.staging_eligibility_generation(),
    )?
    .with_joint_selection(identity.joint_selection())
}

fn restored_pending_record(
    handle: GpuBrainHandle,
    pending: PendingEligibilityRestoreParts,
) -> Result<(GpuPendingEligibilityRecord, PendingEligibilityReceipt), ScaffoldContractError> {
    let mut record = GpuPendingEligibilityRecord::template(
        handle.slot(),
        handle.generation(),
        pending.active_activation_side(),
        handle.phenotype_hash(),
        handle.organism_id(),
        pending.dispatch_generation(),
        pending.originating_tick(),
        pending.frame_digest(),
        pending.active_eligibility_generation(),
        pending.staging_eligibility_generation(),
    )?;
    record.candidate_index_and_family =
        pack_candidate_index_and_family(pending.candidate_index(), pending.action_family());
    record.action_id = pending.action_id().raw();
    record.candidate_feature_digest = split_u64x2(pending.candidate_feature_digest().0);
    let receipt = PendingEligibilityReceipt::from_gpu_record(
        record,
        handle.slot(),
        handle.organism_id(),
        handle.phenotype_hash(),
    )?;
    let receipt = receipt.with_joint_selection(pending.joint_selection())?;
    Ok((record, receipt))
}

impl GpuClosedLoopBackend {
    /// Captures the exact backend-owned scalar authority used to validate a
    /// journal-only sleep transition. This reads host metadata only.
    pub fn compact_checkpoint_authority(
        &mut self,
        handle: GpuBrainHandle,
    ) -> Result<GpuCompactCheckpointAuthorityV1, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let bucket = self
            .class_buckets
            .get(&handle.class_id().raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .bucket_for_handle(handle)?;
        let resident =
            bucket.slots[handle.slot() as usize].as_ref().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let active_activation_side =
            bucket.pipelines.slot_active_side(handle.slot(), handle.generation()).map_err(map_gpu_contract_error)?;
        let pending_eligibility = resident.pending_eligibility.map(pending_parts_from_receipt).transpose()?;
        GpuCompactCheckpointAuthorityV1::try_new(
            active_activation_side,
            resident.logical_dispatch_generation,
            resident.active_weight_generation,
            resident.active_weight_bank,
            resident.active_eligibility_generation,
            resident.inactive_eligibility_generation,
            resident.active_eligibility_bank,
            resident.replay_journal_generation,
            resident.replay_journal_cursor,
            resident.replay_journal_event_count,
            resident.transaction_generation,
            resident.learning_sequence_guard.last_committed(),
            pending_eligibility,
            resident.v11.checkpoint(),
        )
    }

    /// Validates that compact persistence still names the exact backend-owned
    /// neural authority captured by the last bulk checkpoint. This reads only
    /// resident host metadata and never maps a GPU buffer.
    pub fn validate_compact_checkpoint_authority(
        &mut self,
        handle: GpuBrainHandle,
        expected: &GpuCompactCheckpointAuthorityV1,
    ) -> Result<(), ScaffoldContractError> {
        let current = self.compact_checkpoint_authority(handle)?;
        let bucket = self
            .class_buckets
            .get(&handle.class_id().raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .bucket_for_handle(handle)?;
        let resident =
            bucket.slots[handle.slot() as usize].as_ref().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if current != *expected
            || resident.pending_eligibility.is_some() != resident.pending_eligibility_record.is_some()
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        Ok(())
    }

    /// Reads the bounded candidate-logit row for an exact pending GPU
    /// transaction. This is an offline evidence/checkpoint boundary, never a
    /// gameplay arbitration path.
    pub fn candidate_logits_for_evidence(
        &mut self,
        handle: GpuBrainHandle,
        frame: &alife_core::PerceptionFrame,
        pending: &PendingEligibilityIdentity,
    ) -> Result<GpuCandidateLogitEvidenceSnapshot, ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        frame.validate()?;
        let ranges = {
            let bucket = self
                .class_buckets
                .get(&handle.class_id().raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .bucket_for_handle(handle)?;
            let resident =
                bucket.slots[handle.slot() as usize].as_ref().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let resident_pending =
                resident.pending_eligibility.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
            if resident_pending.identity() != pending {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
            resident.ranges.clone()
        };
        if frame.organism_id() != handle.organism_id()
            || pending.handle_generation() != handle.generation()
            || pending.phenotype_hash() != handle.phenotype_hash()
            || pending.originating_tick() != frame.tick()
            || pending.frame_digest() != frame.frame_digest()
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let selected = frame
            .candidates()
            .get(usize::from(pending.candidate_index()))
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if selected.action_id != pending.action_id()
            || selected.family != pending.action_family()
            || selected.feature_digest()? != pending.candidate_feature_digest()
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let candidate_count = frame.candidates().len();
        let available = usize::try_from(
            ranges.layout.candidate_logit_words.end.saturating_sub(ranges.layout.candidate_logit_words.start),
        )
        .map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?;
        if candidate_count == 0 || candidate_count > available {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let words = self.read_slot_mutable_words(handle, &ranges)?;
        let raw = local_slice(&words, ranges.mutable_state_words.start, &ranges.layout.candidate_logit_words)?
            .get(..candidate_count)
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        let logits = raw
            .iter()
            .map(|bits| {
                let value = f32::from_bits(*bits);
                if !value.is_finite() || *bits == (-0.0_f32).to_bits() {
                    Err(ScaffoldContractError::NonFiniteFloat)
                } else {
                    Ok(value)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(GpuCandidateLogitEvidenceSnapshot {
            handle,
            dispatch_generation: pending.dispatch_generation(),
            originating_tick: pending.originating_tick(),
            frame_digest: pending.frame_digest(),
            logits,
        })
    }

    pub fn snapshot_brain(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint_tick: Tick,
    ) -> Result<GpuBrainCheckpointSnapshot, ScaffoldContractError> {
        self.require_production()?;
        self.snapshot_brain_internal(handle, checkpoint_tick)
    }

    pub(crate) fn snapshot_brain_internal(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint_tick: Tick,
    ) -> Result<GpuBrainCheckpointSnapshot, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let (brain_slot, ranges, resident_state, learning_identity, active_side) = {
            let bucket = self
                .class_buckets
                .get(&handle.class_id().raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .bucket_for_handle(handle)?;
            let resident =
                bucket.slots[handle.slot() as usize].as_ref().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let side = bucket
                .pipelines
                .slot_active_side(handle.slot(), handle.generation())
                .map_err(map_gpu_contract_error)?;
            (
                resident.brain_slot.clone(),
                resident.ranges.clone(),
                (
                    resident.logical_dispatch_generation,
                    resident.learning_sequence_guard.last_committed(),
                    resident.pending_eligibility,
                    resident.pending_eligibility_record,
                ),
                ResidentLearningStateIdentity {
                    active_weight_generation: resident.active_weight_generation,
                    active_weight_bank: resident.active_weight_bank,
                    active_eligibility_generation: resident.active_eligibility_generation,
                    inactive_eligibility_generation: resident.inactive_eligibility_generation,
                    active_eligibility_bank: resident.active_eligibility_bank,
                    replay_journal_generation: resident.replay_journal_generation,
                    replay_journal_cursor: resident.replay_journal_cursor,
                    replay_journal_event_count: resident.replay_journal_event_count,
                    transaction_generation: resident.transaction_generation,
                },
                side,
            )
        };
        let words = self.read_slot_mutable_words(handle, &ranges)?;
        extract_checkpoint_snapshot(
            &words,
            &brain_slot,
            &ranges,
            CheckpointExtractMeta {
                organism_id: handle.organism_id(),
                phenotype_hash: handle.phenotype_hash(),
                slot: handle.slot(),
                checkpoint_tick,
                active_activation_side: active_side,
                logical_dispatch_generation: resident_state.0,
                last_learning_replay_key: resident_state.1,
                pending_eligibility: resident_state.2,
                pending_eligibility_record: resident_state.3,
                learning_identity,
            },
        )
    }

    pub fn restore_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        request: GpuBrainRestoreRequest,
    ) -> Result<GpuBrainRestoreReceipt, ScaffoldContractError> {
        self.restore_brain_direct(
            DirectRestoreInput { organism_id, phenotype, topology: DirectRestoreTopology::Fresh, request },
            false,
        )
    }

    /// Restores lifetime structural topology before applying the matching
    /// mutable neural banks. Any failure leaves the backend unchanged.
    pub fn restore_brain_with_live_topology(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        topology: GpuLiveTopologyCheckpointV1,
        request: GpuBrainRestoreRequest,
    ) -> Result<GpuBrainRestoreReceipt, ScaffoldContractError> {
        self.restore_brain_direct(
            DirectRestoreInput {
                organism_id,
                phenotype,
                topology: DirectRestoreTopology::Live(Box::new(topology)),
                request,
            },
            false,
        )
    }

    pub fn restore_research_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        request: GpuBrainRestoreRequest,
    ) -> Result<GpuBrainRestoreReceipt, ScaffoldContractError> {
        self.restore_research_brain_with_topology(organism_id, phenotype, None, request)
    }

    pub fn restore_research_brain_with_topology(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        topology: Option<GpuV11Checkpoint>,
        request: GpuBrainRestoreRequest,
    ) -> Result<GpuBrainRestoreReceipt, ScaffoldContractError> {
        self.restore_brain_direct(
            DirectRestoreInput {
                organism_id,
                phenotype,
                topology: DirectRestoreTopology::ResearchV11(topology.map(Box::new)),
                request,
            },
            true,
        )
    }

    /// Plans slot placement and compiles all restore uploads in parallel on CPU
    /// workers without mutating GPU or resident state. Item-level failures stop
    /// the valid prefix and are extracted by consuming the batch via
    /// `PreparedGpuBrainsRestoreBatch::into_first_error`.
    pub fn prepare_brains_restore_batch(
        &mut self,
        items: Vec<GpuBrainBatchRestoreItem>,
    ) -> Result<PreparedGpuBrainsRestoreBatch, ScaffoldContractError> {
        let converted = items
            .into_iter()
            .map(|item| DirectRestoreInput {
                organism_id: item.organism_id,
                phenotype: item.phenotype,
                topology: match item.live_topology {
                    Some(topology) => DirectRestoreTopology::Live(Box::new(topology)),
                    None => DirectRestoreTopology::Fresh,
                },
                request: item.request,
            })
            .collect();
        self.prepare_direct_restore_batch(converted, false)
    }

    /// Allocates any planned chunks, stages all compiled uploads, submits one
    /// GPU fence, and commits every resident in exact input order.
    pub fn commit_prepared_brains_restore_batch(
        &mut self,
        batch: PreparedGpuBrainsRestoreBatch,
    ) -> Result<Vec<GpuBrainRestoreReceipt>, ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        if let Some((_, error)) = batch.first_error {
            return Err(error);
        }
        if batch.slots.len() != batch.requested_count
            || batch.backend_instance_id != self.backend_instance_id
            || batch.expected_admission_generation != self.admission.allocation_generation
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        if batch.slots.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "hot-weight-workbench")]
        if !batch.new_chunks.is_empty() {
            self.ensure_workbench_chunk_growth(batch.max_transient_peak_physical_bytes)?;
        }
        let batch_slot_count_u64 =
            u64::try_from(batch.slots.len()).map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
        self.admission
            .allocation_generation
            .checked_add(batch_slot_count_u64)
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;

        // Re-verify all host structural preconditions before allocating GPU
        // chunks or queueing any buffer writes.
        let mut batch_organisms = BTreeSet::new();
        let mut existing_pop_counts: BTreeMap<(u16, usize), usize> = BTreeMap::new();
        let mut simulated_watermarks = self.slot_generation_watermarks.clone();
        let mut new_chunk_counts_by_class: BTreeMap<u16, usize> = BTreeMap::new();
        for slot in &batch.slots {
            let organism_raw = slot.handle.organism_id().0;
            if self.organisms.contains_key(&organism_raw) || !batch_organisms.insert(organism_raw) {
                return Err(ScaffoldContractError::BrainOwnershipMismatch);
            }
            let class_raw = slot.placement.class_raw;
            let existing_chunks = self.class_buckets.get(&class_raw).map_or(0, |pool| pool.chunks.len());
            if let Some(new_idx) = slot.placement.allocates_new_chunk {
                let chunk = batch.new_chunks.get(new_idx).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                let added = new_chunk_counts_by_class.entry(class_raw).or_insert(0);
                if chunk.class_raw != class_raw || chunk.chunk_index != existing_chunks + *added {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch);
                }
                *added += 1;
            }
            if slot.placement.new_chunk_index.is_none() {
                let bucket = self
                    .class_buckets
                    .get(&class_raw)
                    .and_then(|pool| pool.chunks.get(slot.placement.chunk_index))
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                let popped_so_far = existing_pop_counts.entry((class_raw, slot.placement.chunk_index)).or_insert(0);
                let idx_from_end = popped_so_far.checked_add(1).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                if bucket.free_slots.len() < idx_from_end
                    || bucket.free_slots[bucket.free_slots.len() - idx_from_end] != slot.placement.slot
                    || bucket.slots.get(slot.placement.slot as usize).is_none_or(Option::is_some)
                {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch);
                }
                *popped_so_far = idx_from_end;
            }
            let expected_gen = simulated_watermarks
                .get(&(class_raw, slot.placement.slot))
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            if expected_gen != slot.placement.generation || slot.handle.generation() != expected_gen {
                return Err(ScaffoldContractError::BrainOwnershipMismatch);
            }
            simulated_watermarks.insert((class_raw, slot.placement.slot), expected_gen);
        }

        let mut allocated_new_chunks = Vec::with_capacity(batch.new_chunks.len());
        for chunk in batch.new_chunks {
            let mut bucket = ClassBucketRuntime::from_plan(&self.device, Arc::clone(&self.kernels), chunk.plan)
                .map_err(map_gpu_contract_error)?;
            bucket.generations = chunk.initial_generations;
            bucket.retired = chunk.initial_retired;
            bucket.free_slots = chunk.initial_free_slots;
            allocated_new_chunks.push(Some((chunk.class_raw, chunk.chunk_index, bucket)));
        }
        // Validate every pipeline authority and upload range before issuing any
        // `queue.write_buffer`, so a non-first validation error never leaves
        // partial writes queued against an existing chunk.
        for slot in &batch.slots {
            let bucket = match slot.placement.new_chunk_index {
                Some(new_idx) => {
                    &allocated_new_chunks
                        .get(new_idx)
                        .and_then(Option::as_ref)
                        .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?
                        .2
                }
                None => self
                    .class_buckets
                    .get(&slot.placement.class_raw)
                    .and_then(|pool| pool.chunks.get(slot.placement.chunk_index))
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?,
            };
            bucket
                .pipelines
                .ensure_restore_slot_active_side_ready(slot.handle.generation(), slot.active_activation_side)
                .map_err(map_gpu_contract_error)?;
            bucket.buffers.validate_v11_topology_upload(&slot.upload).map_err(map_gpu_contract_error)?;
        }
        for slot in &batch.slots {
            let buffers = match slot.placement.new_chunk_index {
                Some(new_idx) => {
                    &allocated_new_chunks
                        .get(new_idx)
                        .and_then(Option::as_ref)
                        .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?
                        .2
                        .buffers
                }
                None => {
                    &self
                        .class_buckets
                        .get(&slot.placement.class_raw)
                        .and_then(|pool| pool.chunks.get(slot.placement.chunk_index))
                        .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                        .buffers
                }
            };
            buffers.write_v11_topology_upload(&self.queue, &slot.upload).map_err(map_gpu_contract_error)?;
        }
        let submission = self.queue.submit(std::iter::empty());
        if self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err()
            || self.device_lost.load(Ordering::Acquire)
        {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let mut receipts = Vec::with_capacity(batch.slots.len());
        for slot in batch.slots {
            if let Some(new_idx) = slot.placement.allocates_new_chunk {
                let Some((class_raw, expected_chunk_index, bucket)) =
                    allocated_new_chunks.get_mut(new_idx).and_then(Option::take)
                else {
                    self.mark_device_lost();
                    return Err(ScaffoldContractError::NeuralBackendUnavailable);
                };
                let pool = self.class_buckets.entry(class_raw).or_default();
                if pool.chunks.len() != expected_chunk_index {
                    self.mark_device_lost();
                    return Err(ScaffoldContractError::NeuralBackendUnavailable);
                }
                pool.chunks.push(bucket);
            }
            let handle = slot.handle;
            let class_raw = slot.placement.class_raw;
            let chunk_index = slot.placement.chunk_index;
            let slot_index = handle.slot();
            let generation = handle.generation();
            let next_dispatch_generation = self.next_dispatch_generation.max(slot.applied.next_dispatch_generation_min);
            {
                let Some(bucket) =
                    self.class_buckets.get_mut(&class_raw).and_then(|pool| pool.chunks.get_mut(chunk_index))
                else {
                    self.mark_device_lost();
                    return Err(ScaffoldContractError::NeuralBackendUnavailable);
                };
                if bucket.free_slots.pop() != Some(slot_index)
                    || bucket.slots.get(slot_index as usize).is_none_or(Option::is_some)
                {
                    self.mark_device_lost();
                    return Err(ScaffoldContractError::NeuralBackendUnavailable);
                }
                bucket.generations[slot_index as usize] = generation;
                if bucket
                    .pipelines
                    .restore_slot_active_side(slot_index, generation, slot.active_activation_side)
                    .is_err()
                {
                    self.mark_device_lost();
                    return Err(ScaffoldContractError::NeuralBackendUnavailable);
                }
                let mut resident = ResidentBrainSlot::fresh(
                    handle,
                    slot.phenotype,
                    &slot.upload,
                    slot.v11,
                    slot.logical_dispatch_generation,
                );
                resident.active_weight_generation = slot.active_weight_generation;
                resident.active_weight_bank = slot.active_weight_bank;
                resident.active_eligibility_generation = slot.active_eligibility_generation;
                resident.inactive_eligibility_generation = slot.inactive_eligibility_generation;
                resident.active_eligibility_bank = slot.active_eligibility_bank;
                resident.replay_journal_generation = slot.replay_journal_generation;
                resident.replay_journal_cursor = slot.replay_journal_cursor;
                resident.replay_journal_event_count = slot.replay_journal_event_count;
                resident.transaction_generation = slot.learning_transaction_generation;
                resident.logical_dispatch_generation = slot.logical_dispatch_generation;
                resident.learning_sequence_guard = slot.applied.learning_sequence_guard;
                resident.pending_eligibility = slot.applied.pending_receipt;
                resident.pending_eligibility_record = slot.applied.pending_receipt.map(|_| slot.applied.pending_record);
                bucket.slots[slot_index as usize] = Some(resident);
            }
            self.slot_generation_watermarks.insert((class_raw, slot_index), generation);
            self.organisms.insert(handle.organism_id().0, handle);
            self.next_dispatch_generation = next_dispatch_generation;
            if self
                .commit_admission_event(slot.placement.event_kind, handle, slot.placement.transient_peak_physical_bytes)
                .is_err()
            {
                self.mark_device_lost();
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            receipts.push(GpuBrainRestoreReceipt {
                handle,
                pending_eligibility: slot.applied.pending_receipt,
                active_weight_generation: slot.active_weight_generation,
                active_weight_bank: slot.active_weight_bank,
                active_eligibility_generation: slot.active_eligibility_generation,
                active_eligibility_bank: slot.active_eligibility_bank,
                learning_transaction_generation: slot.learning_transaction_generation,
                replay_journal_generation: slot.replay_journal_generation,
                replay_journal_cursor: slot.replay_journal_cursor,
                replay_journal_event_count: slot.replay_journal_event_count,
                checkpoint_digest: slot.checkpoint_digest,
            });
        }
        Ok(receipts)
    }

    fn restore_brain_direct(
        &mut self,
        item: DirectRestoreInput,
        allow_research: bool,
    ) -> Result<GpuBrainRestoreReceipt, ScaffoldContractError> {
        let prepared = self.prepare_direct_restore_batch(vec![item], allow_research)?;
        if prepared.has_error() {
            let (_, error) = prepared.into_first_error().ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            return Err(error);
        }
        let mut receipts = self.commit_prepared_brains_restore_batch(prepared)?;
        receipts.pop().ok_or(ScaffoldContractError::NeuralBackendUnavailable)
    }

    fn prepare_direct_restore_batch(
        &mut self,
        items: Vec<DirectRestoreInput>,
        allow_research: bool,
    ) -> Result<PreparedGpuBrainsRestoreBatch, ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        let requested_count = items.len();
        if items.is_empty() {
            return Ok(PreparedGpuBrainsRestoreBatch {
                requested_count: 0,
                backend_instance_id: self.backend_instance_id,
                expected_admission_generation: self.admission.allocation_generation,
                #[cfg(feature = "hot-weight-workbench")]
                max_transient_peak_physical_bytes: self.admission.physical_allocated_bytes,
                slots: Vec::new(),
                new_chunks: Vec::new(),
                first_error: None,
            });
        }
        let mut planner = RestoreSlotPlannerState::from_backend(self);
        let mut planned_organisms = BTreeSet::new();
        let mut planned_slots = Vec::with_capacity(requested_count);
        let mut plan_error = None;
        for (index, item) in items.into_iter().enumerate() {
            let planned = (|| -> Result<PlannedDirectRestoreSlot, ScaffoldContractError> {
                let DirectRestoreInput { organism_id, phenotype, topology, request } = item;
                let snapshot = request.into_snapshot();
                let checkpoint_digest = snapshot.canonical_digest();
                let parts = snapshot.into_parts();
                if organism_id != parts.organism_id
                    || phenotype.phenotype_hash() != parts.phenotype_hash
                    || phenotype.neuron_count() as usize != parts.activation_a_bits.len()
                    || (allow_research && phenotype.brain_class_id() != BrainCapacityClass::N4096_RESEARCH_ID)
                {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch);
                }
                if let DirectRestoreTopology::Live(ref live_topology) = topology {
                    if live_topology.neuron_count != phenotype.neuron_count()
                        || live_topology.phenotype_hash != phenotype.phenotype_hash()
                    {
                        return Err(ScaffoldContractError::BrainOwnershipMismatch);
                    }
                    let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
                    live_topology.validate_for_capacity(&capacity)?;
                }
                organism_id.validate().map_err(|_| ScaffoldContractError::BrainOwnershipMismatch)?;
                if self.organisms.contains_key(&organism_id.0) || planned_organisms.contains(&organism_id.0) {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch);
                }
                let class_id = phenotype.brain_class_id();
                let capacity = if allow_research {
                    if class_id != BrainCapacityClass::N4096_RESEARCH_ID {
                        return Err(ScaffoldContractError::UnsupportedProductionBrainClass);
                    }
                    capacity_for_gpu_class(class_id)?
                } else {
                    capacity_for_promoted_class(class_id)?
                };
                validate_required_gpu_layout_version(u32::from(capacity.execution().gpu_layout_version()))?;
                phenotype.validate_against(&capacity).map_err(|_| ScaffoldContractError::GpuLayoutMismatch)?;
                self.runtime_budget.validate_for(capacity.execution())?;
                GpuClassBucketPlan::validate_adapter(&phenotype, &self.runtime_budget)
                    .map_err(map_gpu_contract_error)?;
                let placement = planner.plan_next_slot(capacity, allow_research, |transient_peak| {
                    #[cfg(feature = "hot-weight-workbench")]
                    self.ensure_workbench_chunk_growth(transient_peak)?;
                    #[cfg(not(feature = "hot-weight-workbench"))]
                    let _ = transient_peak;
                    Ok(())
                })?;
                planned_organisms.insert(organism_id.0);
                let handle = GpuBrainHandle::new(
                    self.backend_instance_id,
                    class_id,
                    placement.slot,
                    placement.generation,
                    organism_id,
                    phenotype.phenotype_hash(),
                );
                Ok(PlannedDirectRestoreSlot { placement, handle, phenotype, topology, parts, checkpoint_digest })
            })();
            match planned {
                Ok(slot) => planned_slots.push(slot),
                Err(error) => {
                    plan_error = Some((index, error));
                    break;
                }
            }
        }
        let existing_plans: BTreeMap<(u16, usize), &GpuFixedClassArenaPlan> = self
            .class_buckets
            .iter()
            .flat_map(|(&class_raw, pool)| {
                pool.chunks
                    .iter()
                    .enumerate()
                    .map(move |(chunk_index, bucket)| ((class_raw, chunk_index), &bucket.plan))
            })
            .collect();
        let mut new_chunks = planner.new_chunks;
        let built_slots = build_direct_restore_slots_parallel(planned_slots, &existing_plans, &new_chunks);
        let mut ready_slots = Vec::with_capacity(built_slots.len());
        let mut first_error = None;
        for (index, outcome) in built_slots.into_iter().enumerate() {
            match outcome {
                Some(Ok(slot)) => ready_slots.push(slot),
                Some(Err(error)) => {
                    first_error = Some((index, error));
                    break;
                }
                None => unreachable!("parallel direct restore builder exited before completing earlier slot"),
            }
        }
        for (index, slot) in ready_slots.iter().enumerate() {
            let side_ready = if slot.placement.new_chunk_index.is_none() {
                self.class_buckets
                    .get(&slot.placement.class_raw)
                    .and_then(|pool| pool.chunks.get(slot.placement.chunk_index))
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
                    .and_then(|bucket| {
                        bucket
                            .pipelines
                            .ensure_restore_slot_active_side_ready(
                                slot.handle.generation(),
                                slot.active_activation_side,
                            )
                            .map_err(map_gpu_contract_error)
                    })
            } else if slot.handle.generation() == 0 || slot.active_activation_side > 1 {
                Err(ScaffoldContractError::InvalidPerceptionFrame)
            } else {
                Ok(())
            };
            if let Err(error) = side_ready {
                ready_slots.truncate(index);
                first_error = Some((index, error));
                break;
            }
        }
        if first_error.is_none() {
            first_error = plan_error;
        }
        let used_new_chunk_count = ready_slots
            .iter()
            .filter_map(|slot| slot.placement.allocates_new_chunk)
            .max()
            .map_or(0, |max_idx| max_idx + 1);
        new_chunks.truncate(used_new_chunk_count);
        #[cfg(feature = "hot-weight-workbench")]
        let max_transient_peak_physical_bytes = ready_slots
            .iter()
            .map(|slot| slot.placement.transient_peak_physical_bytes)
            .max()
            .unwrap_or(self.admission.physical_allocated_bytes);
        Ok(PreparedGpuBrainsRestoreBatch {
            requested_count,
            backend_instance_id: self.backend_instance_id,
            expected_admission_generation: self.admission.allocation_generation,
            #[cfg(feature = "hot-weight-workbench")]
            max_transient_peak_physical_bytes,
            slots: ready_slots,
            new_chunks,
            first_error,
        })
    }

    #[cfg_attr(not(feature = "hot-weight-workbench"), allow(dead_code))]
    pub(crate) fn restore_brain_inner(
        &mut self,
        handle: GpuBrainHandle,
        parts: GpuBrainCheckpointParts,
        checkpoint_digest: [u64; 4],
    ) -> Result<GpuBrainRestoreReceipt, ScaffoldContractError> {
        let (brain_slot, ranges, initialized_state) = {
            let pool = self
                .class_buckets
                .get(&handle.class_id().raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let resident = pool.resident(handle)?;
            let words = self.read_slot_mutable_words(handle, &resident.ranges)?;
            let state = record_from_range::<GpuSlotLearningStateRecord>(
                &words,
                resident.ranges.mutable_state_words.start,
                &resident.ranges.layout.learning_state_words,
            )?;
            (resident.brain_slot.clone(), resident.ranges.clone(), state)
        };
        let neuron_count = brain_slot.record().neuron_count as usize;
        let recurrent_count = brain_slot.record().recurrent_synapse_count as usize;
        let synapse_count = brain_slot.record().synapse_count as usize;
        let decoder_count =
            synapse_count.checked_sub(recurrent_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        if parts.activation_a_bits.len() != neuron_count
            || parts.neuron_homeostasis_bits.len() != neuron_count * 2
            || parts.lifetime_bank_0_bits.len() != synapse_count
            || parts.recurrent_eligibility_bank_0_bits.len() != recurrent_count
            || parts.decoder_eligibility_bank_0_bits.len() != decoder_count
            || parts.replay_events.len() != initialized_state.replay_event_capacity as usize
            || parts.replay_spans.len() != initialized_state.replay_span_count as usize
            || parts.replay_samples.len() != initialized_state.replay_sample_capacity as usize
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let (pending_record, pending_receipt) = match parts.pending_eligibility {
            Some(pending) => {
                let (record, receipt) = restored_pending_record(handle, pending)?;
                (record, Some(receipt))
            }
            None => (GpuPendingEligibilityRecord::zeroed(), None),
        };
        let joint_words = pending_receipt
            .and_then(|receipt| receipt.identity().joint_selection())
            .map(|joint| crate::pack_joint_motor_candidates(joint.candidate_slots()))
            .unwrap_or([0; 2]);
        let restored_speech_words = [0, 0, joint_words[0], joint_words[1]];
        let restored_learning_sequence_guard = LearningSequenceGuard::restore_validated(
            handle.organism_id(),
            handle.phenotype_hash(),
            parts.last_learning_replay_key,
        )?;
        let next_dispatch_generation = self.next_dispatch_generation.max(
            parts
                .logical_dispatch_generation
                .checked_add(1)
                .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?,
        );
        let mut state = initialized_state;
        state.active_weight_bank = u32::from(parts.active_weight_bank);
        state.active_eligibility_bank = u32::from(parts.active_eligibility_bank);
        state.pending_valid = u32::from(pending_receipt.is_some());
        [state.active_weight_generation_lo, state.active_weight_generation_hi] =
            split_pair(parts.active_weight_generation);
        [state.active_eligibility_generation_lo, state.active_eligibility_generation_hi] =
            split_pair(parts.active_eligibility_generation);
        [state.inactive_eligibility_generation_lo, state.inactive_eligibility_generation_hi] =
            split_pair(parts.inactive_eligibility_generation);
        [state.replay_generation_lo, state.replay_generation_hi] = split_pair(parts.replay_journal_generation);
        state.replay_cursor = parts.replay_journal_cursor;
        state.replay_event_count = parts.replay_journal_event_count;
        [state.transaction_generation_lo, state.transaction_generation_hi] =
            split_pair(parts.learning_transaction_generation);
        let buffer = self
            .class_buckets
            .get(&handle.class_id().raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .bucket_for_handle(handle)?
            .buffers
            .neural_buffers()[6];
        for (range, words) in [
            (&ranges.layout.activation_a_words, parts.activation_a_bits.as_slice()),
            (&ranges.layout.activation_b_words, parts.activation_b_bits.as_slice()),
            (&ranges.layout.homeostasis_words, parts.neuron_homeostasis_bits.as_slice()),
            (&ranges.layout.lifetime_weight_words, parts.lifetime_bank_0_bits.as_slice()),
            (&ranges.layout.lifetime_weight_bank_1_words, parts.lifetime_bank_1_bits.as_slice()),
            (&ranges.layout.fast_weight_words, parts.fast_bank_0_bits.as_slice()),
            (&ranges.layout.fast_weight_bank_1_words, parts.fast_bank_1_bits.as_slice()),
            (&ranges.layout.recurrent_eligibility_words, parts.recurrent_eligibility_bank_0_bits.as_slice()),
            (&ranges.layout.recurrent_eligibility_bank_1_words, parts.recurrent_eligibility_bank_1_bits.as_slice()),
            (&ranges.layout.decoder_eligibility_words, parts.decoder_eligibility_bank_0_bits.as_slice()),
            (&ranges.layout.decoder_eligibility_bank_1_words, parts.decoder_eligibility_bank_1_bits.as_slice()),
            (&ranges.layout.replay_event_words, bytemuck::cast_slice(parts.replay_events.as_slice())),
            (&ranges.layout.replay_span_words, bytemuck::cast_slice(parts.replay_spans.as_slice())),
            (&ranges.layout.replay_sample_words, parts.replay_samples.as_slice()),
            (&ranges.layout.speech_payload_words, restored_speech_words.as_slice()),
            (&ranges.layout.learning_state_words, state.words()),
            (&ranges.layout.pending_eligibility_words, pending_record.words()),
        ] {
            write_exact_prefix(&self.queue, buffer, range, words)?;
        }
        let submission = self.queue.submit(std::iter::empty());
        if self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err() {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        {
            let bucket = self
                .class_buckets
                .get_mut(&handle.class_id().raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .bucket_for_handle_mut(handle)?;
            bucket
                .pipelines
                .restore_slot_active_side(handle.slot(), handle.generation(), parts.active_activation_side)
                .map_err(map_gpu_contract_error)?;
            let resident =
                bucket.slots[handle.slot() as usize].as_mut().ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            resident.active_weight_generation = parts.active_weight_generation;
            resident.active_weight_bank = parts.active_weight_bank;
            resident.active_eligibility_generation = parts.active_eligibility_generation;
            resident.inactive_eligibility_generation = parts.inactive_eligibility_generation;
            resident.active_eligibility_bank = parts.active_eligibility_bank;
            resident.replay_journal_generation = parts.replay_journal_generation;
            resident.replay_journal_cursor = parts.replay_journal_cursor;
            resident.replay_journal_event_count = parts.replay_journal_event_count;
            resident.transaction_generation = parts.learning_transaction_generation;
            resident.logical_dispatch_generation = parts.logical_dispatch_generation;
            resident.learning_sequence_guard = restored_learning_sequence_guard;
            resident.pending_eligibility = pending_receipt;
            resident.pending_eligibility_record = pending_receipt.map(|_| pending_record);
        }
        self.next_dispatch_generation = next_dispatch_generation;
        Ok(GpuBrainRestoreReceipt {
            handle,
            pending_eligibility: pending_receipt,
            active_weight_generation: parts.active_weight_generation,
            active_weight_bank: parts.active_weight_bank,
            active_eligibility_generation: parts.active_eligibility_generation,
            active_eligibility_bank: parts.active_eligibility_bank,
            learning_transaction_generation: parts.learning_transaction_generation,
            replay_journal_generation: parts.replay_journal_generation,
            replay_journal_cursor: parts.replay_journal_cursor,
            replay_journal_event_count: parts.replay_journal_event_count,
            checkpoint_digest,
        })
    }

    pub fn snapshot_completed_sleep_staging(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        staged: &ConsolidationStagedOutput,
    ) -> Result<GpuCompletedSleepStagingParts, ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        request.validate_contract()?;
        let job = self
            .sleep_jobs
            .get(&staged.job_id.raw())
            .cloned()
            .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        if job.handle != handle
            || job.request != *request
            || job.receipt.staged != *staged
            || job.replay.canonical_digest != request.replay_digest
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let snapshot = self.sleep_slot_snapshot(handle)?;
        staged.validate_against(
            request,
            snapshot.sleep_plan.eligibility_reset_policy_raw(),
            snapshot.sleep_plan.replay_consume_policy_raw(),
        )?;
        let words = self.read_slot_mutable_words(handle, &snapshot.ranges)?;
        let base = snapshot.ranges.mutable_state_words.start;
        let state: GpuSlotLearningStateRecord =
            record_from_range(&words, base, &snapshot.ranges.layout.learning_state_words)?;
        let completion: GpuSleepCompletionRecord =
            record_from_absolute_start(&words, base, snapshot.ranges.layout.diagnostic_words.start)?;
        if state.active_weight_bank != u32::from(snapshot.active_weight_bank)
            || join_pair([state.active_weight_generation_lo, state.active_weight_generation_hi])
                != snapshot.active_weight_generation
            || state.replay_event_capacity != request.max_replay_events
            || state.replay_sample_capacity != request.max_replay_eligibility_samples
            || completion.schema_version != 1
            || completion.slot != handle.slot()
            || completion.slot_generation != handle.generation()
            || completion.status != 1
            || join_pair(completion.input_generation) != request.input_generation
            || join_pair(completion.output_generation) != staged.output_generation
            || completion.output_weight_bank != u32::from(staged.output_weight_bank)
            || completion.replay_span_count != state.replay_span_count
            || join_pair(completion.job_id) != staged.job_id.raw()
            || completion.reserved != [0; 2]
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let synapse_count = snapshot.brain_slot.record().synapse_count as usize;
        let recurrent_count = snapshot.brain_slot.record().recurrent_synapse_count as usize;
        let decoder_count =
            synapse_count.checked_sub(recurrent_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        let event_capacity = state.replay_event_capacity as usize;
        let sample_capacity = state.replay_sample_capacity as usize;
        let physical_spans = records_from_range::<GpuReplaySynapseSpanRecord>(
            &words,
            base,
            &snapshot.ranges.layout.replay_span_words,
            state.replay_span_count as usize,
        )?;
        let replay_spans = physical_spans
            .into_iter()
            .enumerate()
            .map(|(index, span)| {
                let sample_start = index
                    .checked_mul(event_capacity)
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
                if span.sample_start != sample_start || span.reserved != 0 {
                    return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
                }
                Ok(GpuReplaySynapseSpanRecord {
                    local_synapse_id: span.local_synapse_id,
                    sample_start,
                    sample_count: 0,
                    reserved: 0,
                })
            })
            .collect::<Result<Vec<_>, ScaffoldContractError>>()?;
        let parts = GpuCompletedSleepStagingInputParts {
            output_weight_generation: staged.output_generation,
            output_weight_bank: staged.output_weight_bank,
            lifetime_bank_0_bits: exact_bits(
                &words,
                base,
                &snapshot.ranges.layout.lifetime_weight_words,
                synapse_count,
            )?,
            lifetime_bank_1_bits: exact_bits(
                &words,
                base,
                &snapshot.ranges.layout.lifetime_weight_bank_1_words,
                synapse_count,
            )?,
            fast_bank_0_bits: exact_bits(&words, base, &snapshot.ranges.layout.fast_weight_words, synapse_count)?,
            fast_bank_1_bits: exact_bits(
                &words,
                base,
                &snapshot.ranges.layout.fast_weight_bank_1_words,
                synapse_count,
            )?,
            eligibility_reset_generation: staged.eligibility_reset_generation,
            output_eligibility_bank: staged.output_eligibility_bank,
            recurrent_eligibility_bank_0_bits: vec![0; recurrent_count],
            recurrent_eligibility_bank_1_bits: vec![0; recurrent_count],
            decoder_eligibility_bank_0_bits: vec![0; decoder_count],
            decoder_eligibility_bank_1_bits: vec![0; decoder_count],
            replay_journal_generation: staged.replay_journal_generation,
            replay_journal_cursor: staged.replay_journal_cursor,
            replay_journal_event_count: staged.replay_journal_event_count,
            replay_events: vec![GpuReplayEventRecord::zeroed(); event_capacity],
            replay_spans,
            replay_samples: vec![0; sample_capacity],
        };
        validate_completed_staging_against(
            handle,
            request,
            staged,
            &parts,
            synapse_count,
            recurrent_count,
            decoder_count,
        )?;
        GpuCompletedSleepStagingParts::recapture(parts, job.restored_staging_digest)
    }

    // Reserve every saved job before Play can submit work for any resident.
    // A Submitted job has no portable output, but its old ID must stay clear
    // until that particular resident has recovered it.
    fn next_sleep_job_id_after_restore(
        &self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        job_id: crate::GpuSleepJobId,
    ) -> Result<u64, ScaffoldContractError> {
        if self.sleep_jobs.contains_key(&job_id.raw())
            || self.restored_sleep_submissions.contains_key(&job_id.raw())
            || self.sleep_jobs.values().any(|job| job.handle == handle)
            || self.restored_sleep_submissions.values().any(|(owner, _)| *owner == handle)
            || self.committed_sleep.contains_key(&sleep_commit_key(handle, request.cycle_id))
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let next = job_id.raw().checked_add(1).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        Ok(self.next_sleep_job_id.max(next))
    }

    /// Bind a lost submission to its new residence without running replay
    /// during restore. The ordinary GPU submission revalidates both inputs.
    pub fn restore_submitted_sleep_job(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        job_id: crate::GpuSleepJobId,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        request.validate_contract()?;
        let snapshot = self.sleep_slot_snapshot(handle)?;
        if request.phenotype_hash != handle.phenotype_hash()
            || request.input_generation != snapshot.active_weight_generation
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        self.next_sleep_job_id = self.next_sleep_job_id_after_restore(handle, request, job_id)?;
        self.restored_sleep_submissions.insert(job_id.raw(), (handle, *request));
        Ok(())
    }

    pub fn restore_completed_sleep_staging(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        replay: &BoundedReplayBatch,
        staged: &ConsolidationStagedOutput,
        parts: GpuCompletedSleepStagingParts,
    ) -> Result<GpuSleepStagingReceipt, ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        request.validate_contract()?;
        parts.validate()?;
        let next_sleep_job_id = self.next_sleep_job_id_after_restore(handle, request, staged.job_id)?;
        let snapshot = self.sleep_slot_snapshot(handle)?;
        // A restored staging receipt predates this residence's transient
        // framework binding. Only locally staged selective work can commit.
        #[cfg(feature = "n4096-selective-plasticity")]
        if snapshot.developmental_plasticity.is_selective() {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        staged.validate_against(
            request,
            snapshot.sleep_plan.eligibility_reset_policy_raw(),
            snapshot.sleep_plan.replay_consume_policy_raw(),
        )?;
        replay.validate_contract(
            request.max_replay_events,
            request.max_replay_eligibility_samples,
            snapshot.brain_slot.record().synapse_count,
        )?;
        if replay.canonical_digest != request.replay_digest
            || self.build_sleep_replay_batch(handle)? != *replay
            || self.prepare_sleep_consolidation(handle, ConsolidationIntent { cycle_id: request.cycle_id }, replay)?
                != *request
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let restored_staging_digest = parts.canonical_digest();
        let parts = parts.into_parts();
        let synapse_count = snapshot.brain_slot.record().synapse_count as usize;
        let recurrent_count = snapshot.brain_slot.record().recurrent_synapse_count as usize;
        let decoder_count =
            synapse_count.checked_sub(recurrent_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
        validate_completed_staging_against(
            handle,
            request,
            staged,
            &parts,
            synapse_count,
            recurrent_count,
            decoder_count,
        )?;
        let before_words = self.read_slot_mutable_words(handle, &snapshot.ranges)?;
        let base = snapshot.ranges.mutable_state_words.start;
        let state: GpuSlotLearningStateRecord =
            record_from_range(&before_words, base, &snapshot.ranges.layout.learning_state_words)?;
        let (saved_active_lifetime, saved_active_fast) = if snapshot.active_weight_bank == 0 {
            (&parts.lifetime_bank_0_bits, &parts.fast_bank_0_bits)
        } else {
            (&parts.lifetime_bank_1_bits, &parts.fast_bank_1_bits)
        };
        let (current_active_lifetime, current_active_fast) = if snapshot.active_weight_bank == 0 {
            (
                exact_bits(&before_words, base, &snapshot.ranges.layout.lifetime_weight_words, synapse_count)?,
                exact_bits(&before_words, base, &snapshot.ranges.layout.fast_weight_words, synapse_count)?,
            )
        } else {
            (
                exact_bits(&before_words, base, &snapshot.ranges.layout.lifetime_weight_bank_1_words, synapse_count)?,
                exact_bits(&before_words, base, &snapshot.ranges.layout.fast_weight_bank_1_words, synapse_count)?,
            )
        };
        if current_active_lifetime != *saved_active_lifetime || current_active_fast != *saved_active_fast {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let buffer = self
            .class_buckets
            .get(&handle.class_id().raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .bucket_for_handle(handle)?
            .buffers
            .neural_buffers()[6];
        let (output_lifetime_range, output_fast_range, output_lifetime, output_fast) = if staged.output_weight_bank == 0
        {
            (
                &snapshot.ranges.layout.lifetime_weight_words,
                &snapshot.ranges.layout.fast_weight_words,
                parts.lifetime_bank_0_bits.as_slice(),
                parts.fast_bank_0_bits.as_slice(),
            )
        } else {
            (
                &snapshot.ranges.layout.lifetime_weight_bank_1_words,
                &snapshot.ranges.layout.fast_weight_bank_1_words,
                parts.lifetime_bank_1_bits.as_slice(),
                parts.fast_bank_1_bits.as_slice(),
            )
        };
        // Stage the inactive weights while retaining the exact input replay
        // and eligibility. The commit kernel applies their validated reset
        // only after the durable Completed permit has been admitted.
        for (range, words) in [(output_lifetime_range, output_lifetime), (output_fast_range, output_fast)] {
            write_exact_prefix(&self.queue, buffer, range, words)?;
        }
        let completion = GpuSleepCompletionRecord {
            schema_version: 1,
            slot: handle.slot(),
            slot_generation: handle.generation(),
            status: 1,
            input_generation: split_pair(request.input_generation),
            output_generation: split_pair(staged.output_generation),
            output_weight_bank: u32::from(staged.output_weight_bank),
            replay_span_count: replay.synapse_spans.len() as u32,
            promoted_fast_l1_q12: diagnostic_q12(staged.promoted_fast_l1())?,
            replay_induced_fast_l1_q12: diagnostic_q12(staged.replay_induced_fast_l1())?,
            job_id: split_pair(staged.job_id.raw()),
            reserved: [0; 2],
        };
        write_words_at_offset(
            &self.queue,
            buffer,
            snapshot.ranges.layout.diagnostic_words.start,
            snapshot.ranges.mutable_state_words.end,
            bytemuck::cast_slice(std::slice::from_ref(&completion)),
        )?;
        let (header, payload_words) = build_sleep_upload(handle, &snapshot, request, replay, staged.job_id)?;
        let reset_word_count = reset_word_count(&snapshot, &state)?;
        let receipt = GpuSleepStagingReceipt {
            handle,
            cycle_id: request.cycle_id,
            phenotype_hash: handle.phenotype_hash(),
            input_generation: request.input_generation,
            input_digest: request.input_digest,
            replay_digest: request.replay_digest,
            staged: *staged,
            hardware_receipt_generation: self.hardware.generation,
        };
        let submission = self.queue.submit(std::iter::empty());
        if self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err() {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        self.next_sleep_job_id = next_sleep_job_id;
        self.sleep_jobs.insert(
            staged.job_id.raw(),
            GpuSleepJobState {
                handle,
                request: *request,
                replay: replay.clone(),
                header,
                payload_words,
                reset_word_count,
                receipt,
                restored_staging_digest: Some(restored_staging_digest),
            },
        );
        Ok(receipt)
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_completed_staging_against(
    handle: GpuBrainHandle,
    request: &GpuConsolidationRequest,
    staged: &ConsolidationStagedOutput,
    parts: &GpuCompletedSleepStagingInputParts,
    synapse_count: usize,
    recurrent_count: usize,
    decoder_count: usize,
) -> Result<(), ScaffoldContractError> {
    validate_completed_staging_parts(parts)?;
    if request.phenotype_hash != handle.phenotype_hash()
        || parts.output_weight_generation != staged.output_generation
        || parts.output_weight_bank != staged.output_weight_bank
        || parts.lifetime_bank_0_bits.len() != synapse_count
        || parts.recurrent_eligibility_bank_0_bits.len() != recurrent_count
        || parts.decoder_eligibility_bank_0_bits.len() != decoder_count
        || parts.eligibility_reset_generation != staged.eligibility_reset_generation
        || parts.output_eligibility_bank != staged.output_eligibility_bank
        || parts.replay_journal_generation != staged.replay_journal_generation
        || parts.replay_journal_cursor != staged.replay_journal_cursor
        || parts.replay_journal_event_count != staged.replay_journal_event_count
        || parts.replay_events.len() != request.max_replay_events as usize
        || parts.replay_samples.len() != request.max_replay_eligibility_samples as usize
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let (lifetime, fast) = if staged.output_weight_bank == 0 {
        (f32_from_bits(&parts.lifetime_bank_0_bits)?, f32_from_bits(&parts.fast_bank_0_bits)?)
    } else {
        (f32_from_bits(&parts.lifetime_bank_1_bits)?, f32_from_bits(&parts.fast_bank_1_bits)?)
    };
    let output_digest = compute_gpu_sleep_output_weight_digest(
        handle.phenotype_hash(),
        handle.class_id(),
        staged.output_generation,
        staged.output_weight_bank,
        lifetime,
        fast,
    )?;
    let eligibility_digest = eligibility_reset_digest(
        staged.eligibility_reset_generation,
        staged.output_eligibility_bank,
        &parts.recurrent_eligibility_bank_0_bits,
        recurrent_count,
        &parts.recurrent_eligibility_bank_1_bits,
        recurrent_count,
        &parts.decoder_eligibility_bank_0_bits,
        decoder_count,
        &parts.decoder_eligibility_bank_1_bits,
        decoder_count,
    )?;
    let replay_digest = replay_reset_digest(
        staged.replay_journal_generation,
        staged.replay_journal_cursor,
        staged.replay_journal_event_count,
        request.max_replay_events,
        request.max_replay_eligibility_samples,
        bytemuck::cast_slice(parts.replay_events.as_slice()),
        &parts.replay_samples,
        &parts.replay_spans,
    )?;
    if output_digest != staged.output_digest
        || eligibility_digest != staged.eligibility_output_digest
        || replay_digest != staged.replay_journal_output_digest
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    Ok(())
}

fn f32_from_bits(bits: &[u32]) -> Result<&[f32], ScaffoldContractError> {
    validate_float_bits(bits)?;
    Ok(bytemuck::cast_slice(bits))
}

fn diagnostic_q12(value: f32) -> Result<u32, ScaffoldContractError> {
    if !value.is_finite() || value.is_sign_negative() || value > u32::MAX as f32 / SLEEP_DIAGNOSTIC_Q12 {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    Ok((value * SLEEP_DIAGNOSTIC_Q12).round() as u32)
}

fn build_direct_restore_slots_parallel(
    planned: Vec<PlannedDirectRestoreSlot>,
    existing_plans: &BTreeMap<(u16, usize), &GpuFixedClassArenaPlan>,
    new_chunks: &[PlannedNewChunk],
) -> Vec<Option<Result<PreparedDirectRestoreSlot, ScaffoldContractError>>> {
    let build_one = |slot: PlannedDirectRestoreSlot| -> Result<PreparedDirectRestoreSlot, ScaffoldContractError> {
        let plan = match slot.placement.new_chunk_index {
            Some(new_idx) => &new_chunks.get(new_idx).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?.plan,
            None => *existing_plans
                .get(&(slot.placement.class_raw, slot.placement.chunk_index))
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?,
        };
        build_direct_restore_slot(slot, plan)
    };
    let count = planned.len();
    let worker_count = std::thread::available_parallelism().map(usize::from).unwrap_or(1).min(8).min(count);
    if count <= 1 || worker_count <= 1 {
        let mut out = Vec::with_capacity(count);
        for slot in planned {
            let outcome = build_one(slot);
            let is_err = outcome.is_err();
            out.push(Some(outcome));
            if is_err {
                out.resize_with(count, || None);
                break;
            }
        }
        return out;
    }
    let inputs: Vec<Mutex<Option<PlannedDirectRestoreSlot>>> =
        planned.into_iter().map(|s| Mutex::new(Some(s))).collect();
    let outputs: Vec<Mutex<Option<Result<PreparedDirectRestoreSlot, ScaffoldContractError>>>> =
        (0..count).map(|_| Mutex::new(None)).collect();
    let next_index = AtomicUsize::new(0);
    let earliest_err = AtomicUsize::new(usize::MAX);
    {
        let run_worker = || loop {
            let index = next_index.fetch_add(1, Ordering::Relaxed);
            if index >= count || index >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            let input = inputs[index]
                .lock()
                .expect("direct restore input slot mutex poisoned")
                .take()
                .expect("direct restore input slot claimed once");
            let outcome = build_one(input);
            let is_err = outcome.is_err();
            *outputs[index].lock().expect("direct restore output slot mutex poisoned") = Some(outcome);
            if is_err {
                earliest_err.fetch_min(index, Ordering::Release);
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..worker_count - 1 {
                scope.spawn(run_worker);
            }
            run_worker();
        });
    }
    outputs.into_iter().map(|slot| slot.into_inner().expect("direct restore output slot mutex poisoned")).collect()
}

fn build_direct_restore_slot(
    slot: PlannedDirectRestoreSlot,
    plan: &GpuFixedClassArenaPlan,
) -> Result<PreparedDirectRestoreSlot, ScaffoldContractError> {
    let PlannedDirectRestoreSlot { placement, handle, phenotype, topology, parts, checkpoint_digest } = slot;
    let (v11, expected_live, restore_kv) = match topology {
        DirectRestoreTopology::Fresh => (GpuV11CausalState::for_phenotype(&phenotype)?, None, false),
        DirectRestoreTopology::Live(live_topology) => {
            let v11 = GpuV11CausalState::restore(live_topology.v11_checkpoint.clone())?;
            (v11, Some(live_topology), true)
        }
        DirectRestoreTopology::ResearchV11(Some(v11_checkpoint)) => {
            if v11_checkpoint.neuron_count != phenotype.neuron_count()
                || v11_checkpoint.dendritic_branches.branches().len()
                    > usize::from(phenotype.cognitive_architecture().dendritic_branch_capacity())
            {
                return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
            }
            let v11 = GpuV11CausalState::restore(*v11_checkpoint)?;
            (v11, None, true)
        }
        DirectRestoreTopology::ResearchV11(None) => (GpuV11CausalState::for_phenotype(&phenotype)?, None, false),
    };
    #[cfg(feature = "n4096-selective-plasticity")]
    if restore_kv
        && crate::GpuDevelopmentalPlasticity::for_phenotype(&phenotype).is_selective()
        && (v11.pending_lifetime_synapse().is_some() || v11.sparse_spans().iter().any(|s| !s.edges.is_empty()))
    {
        return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
    }
    let upload =
        plan.prepare_slot_upload(placement.slot, placement.generation, &phenotype).map_err(map_gpu_contract_error)?;
    let mut upload = apply_v11_state(upload, &v11).map_err(map_gpu_contract_error)?;
    if let Some(live_topology) = &expected_live {
        let matched = upload
            .matches_live_topology_checkpoint(phenotype.phenotype_hash(), &v11.checkpoint(), live_topology)
            .map_err(map_gpu_contract_error)?;
        if !matched {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
    }
    if restore_kv {
        upload = upload.with_restored_vnext_kv(v11.vnext_kv_scratchpad()).map_err(map_gpu_contract_error)?;
    }
    upload.validate_learning_layout().map_err(map_gpu_contract_error)?;
    let applied = apply_checkpoint_parts_to_upload(handle, &mut upload, &parts)?;
    Ok(PreparedDirectRestoreSlot {
        placement,
        handle,
        phenotype,
        upload,
        v11,
        applied,
        active_activation_side: parts.active_activation_side,
        logical_dispatch_generation: parts.logical_dispatch_generation,
        active_weight_generation: parts.active_weight_generation,
        active_weight_bank: parts.active_weight_bank,
        active_eligibility_generation: parts.active_eligibility_generation,
        inactive_eligibility_generation: parts.inactive_eligibility_generation,
        active_eligibility_bank: parts.active_eligibility_bank,
        replay_journal_generation: parts.replay_journal_generation,
        replay_journal_cursor: parts.replay_journal_cursor,
        replay_journal_event_count: parts.replay_journal_event_count,
        learning_transaction_generation: parts.learning_transaction_generation,
        checkpoint_digest,
    })
}

fn write_exact_prefix_into_slice(
    mutable_words: &mut [u32],
    base: u32,
    range: &std::ops::Range<u32>,
    words: &[u32],
) -> Result<(), ScaffoldContractError> {
    let capacity = range
        .end
        .checked_sub(range.start)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if words.is_empty() || words.len() > capacity {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let local_start = range
        .start
        .checked_sub(base)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let local_end =
        local_start.checked_add(words.len()).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let destination =
        mutable_words.get_mut(local_start..local_end).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    destination.copy_from_slice(words);
    Ok(())
}

fn apply_checkpoint_parts_to_upload(
    handle: GpuBrainHandle,
    upload: &mut GpuFixedSlotUpload,
    parts: &GpuBrainCheckpointParts,
) -> Result<AppliedCheckpointMutableState, ScaffoldContractError> {
    let brain_slot = upload.brain_slot().clone();
    let ranges = upload.ranges().clone();
    let base = ranges.mutable_state_words.start;
    let initialized_state: GpuSlotLearningStateRecord =
        record_from_range(upload.mutable_state_words_slice(), base, &ranges.layout.learning_state_words)?;
    let neuron_count = brain_slot.record().neuron_count as usize;
    let recurrent_count = brain_slot.record().recurrent_synapse_count as usize;
    let synapse_count = brain_slot.record().synapse_count as usize;
    let decoder_count =
        synapse_count.checked_sub(recurrent_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if parts.activation_a_bits.len() != neuron_count
        || parts.neuron_homeostasis_bits.len() != neuron_count * 2
        || parts.lifetime_bank_0_bits.len() != synapse_count
        || parts.recurrent_eligibility_bank_0_bits.len() != recurrent_count
        || parts.decoder_eligibility_bank_0_bits.len() != decoder_count
        || parts.replay_events.len() != initialized_state.replay_event_capacity as usize
        || parts.replay_spans.len() != initialized_state.replay_span_count as usize
        || parts.replay_samples.len() != initialized_state.replay_sample_capacity as usize
    {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    let (pending_record, pending_receipt) = match parts.pending_eligibility {
        Some(pending) => {
            let (record, receipt) = restored_pending_record(handle, pending)?;
            (record, Some(receipt))
        }
        None => (GpuPendingEligibilityRecord::zeroed(), None),
    };
    let joint_words = pending_receipt
        .and_then(|receipt| receipt.identity().joint_selection())
        .map(|joint| crate::pack_joint_motor_candidates(joint.candidate_slots()))
        .unwrap_or([0; 2]);
    let restored_speech_words = [0, 0, joint_words[0], joint_words[1]];
    let learning_sequence_guard = LearningSequenceGuard::restore_validated(
        handle.organism_id(),
        handle.phenotype_hash(),
        parts.last_learning_replay_key,
    )?;
    let next_dispatch_generation_min = parts
        .logical_dispatch_generation
        .checked_add(1)
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    let mut state = initialized_state;
    state.active_weight_bank = u32::from(parts.active_weight_bank);
    state.active_eligibility_bank = u32::from(parts.active_eligibility_bank);
    state.pending_valid = u32::from(pending_receipt.is_some());
    [state.active_weight_generation_lo, state.active_weight_generation_hi] = split_pair(parts.active_weight_generation);
    [state.active_eligibility_generation_lo, state.active_eligibility_generation_hi] =
        split_pair(parts.active_eligibility_generation);
    [state.inactive_eligibility_generation_lo, state.inactive_eligibility_generation_hi] =
        split_pair(parts.inactive_eligibility_generation);
    [state.replay_generation_lo, state.replay_generation_hi] = split_pair(parts.replay_journal_generation);
    state.replay_cursor = parts.replay_journal_cursor;
    state.replay_event_count = parts.replay_journal_event_count;
    [state.transaction_generation_lo, state.transaction_generation_hi] =
        split_pair(parts.learning_transaction_generation);
    let mutable_words = upload.mutable_state_words_mut();
    for (range, words) in [
        (&ranges.layout.activation_a_words, parts.activation_a_bits.as_slice()),
        (&ranges.layout.activation_b_words, parts.activation_b_bits.as_slice()),
        (&ranges.layout.homeostasis_words, parts.neuron_homeostasis_bits.as_slice()),
        (&ranges.layout.lifetime_weight_words, parts.lifetime_bank_0_bits.as_slice()),
        (&ranges.layout.lifetime_weight_bank_1_words, parts.lifetime_bank_1_bits.as_slice()),
        (&ranges.layout.fast_weight_words, parts.fast_bank_0_bits.as_slice()),
        (&ranges.layout.fast_weight_bank_1_words, parts.fast_bank_1_bits.as_slice()),
        (&ranges.layout.recurrent_eligibility_words, parts.recurrent_eligibility_bank_0_bits.as_slice()),
        (&ranges.layout.recurrent_eligibility_bank_1_words, parts.recurrent_eligibility_bank_1_bits.as_slice()),
        (&ranges.layout.decoder_eligibility_words, parts.decoder_eligibility_bank_0_bits.as_slice()),
        (&ranges.layout.decoder_eligibility_bank_1_words, parts.decoder_eligibility_bank_1_bits.as_slice()),
        (&ranges.layout.replay_event_words, bytemuck::cast_slice(parts.replay_events.as_slice())),
        (&ranges.layout.replay_span_words, bytemuck::cast_slice(parts.replay_spans.as_slice())),
        (&ranges.layout.replay_sample_words, parts.replay_samples.as_slice()),
        (&ranges.layout.speech_payload_words, restored_speech_words.as_slice()),
        (&ranges.layout.learning_state_words, state.words()),
        (&ranges.layout.pending_eligibility_words, pending_record.words()),
    ] {
        write_exact_prefix_into_slice(mutable_words, base, range, words)?;
    }
    Ok(AppliedCheckpointMutableState {
        pending_receipt,
        pending_record,
        learning_sequence_guard,
        next_dispatch_generation_min,
    })
}

fn write_exact_prefix(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    range: &std::ops::Range<u32>,
    words: &[u32],
) -> Result<(), ScaffoldContractError> {
    let capacity = range
        .end
        .checked_sub(range.start)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if words.is_empty() || words.len() > capacity {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    queue.write_buffer(buffer, u64::from(range.start) * 4, bytemuck::cast_slice(words));
    Ok(())
}

fn write_words_at_offset(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    start: u32,
    heap_end: u32,
    words: &[u32],
) -> Result<(), ScaffoldContractError> {
    let word_count = u32::try_from(words.len()).map_err(|_| ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if words.is_empty() || start.checked_add(word_count).is_none_or(|end| end > heap_end) {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    queue.write_buffer(buffer, u64::from(start) * 4, bytemuck::cast_slice(words));
    Ok(())
}

const _: () = assert!(LEARNING_STATE_WORDS == 24);
const _: () = assert!(REPLAY_EVENT_WORDS == 28);

fn validate_pending_joint_payload(
    receipt: PendingEligibilityReceipt,
    words: &[u32],
    base: u32,
    range: &std::ops::Range<u32>,
) -> Result<(), ScaffoldContractError> {
    let payload = local_slice(words, base, range)?;
    let packed = payload.get(2..4).ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
    if let Some(joint) = receipt.identity().joint_selection() {
        if packed != crate::pack_joint_motor_candidates(joint.candidate_slots()) {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
    } else if packed[1] & 0xffff_0000 == crate::GPU_JOINT_SELECTION_V1_MARKER {
        return Err(ScaffoldContractError::LearningEvidenceMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock_checkpoint() -> GpuBrainCheckpointParts {
        GpuBrainCheckpointParts {
            schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
            organism_id: OrganismId(1),
            phenotype_hash: PhenotypeHash([1; 4]),
            checkpoint_tick: Tick::new(1_000),
            active_activation_side: 0,
            logical_dispatch_generation: 1,
            activation_a_bits: vec![0],
            activation_b_bits: vec![0],
            neuron_homeostasis_bits: vec![0; 2],
            active_weight_generation: 1,
            active_weight_bank: 0,
            lifetime_bank_0_bits: vec![0; 2],
            lifetime_bank_1_bits: vec![0; 2],
            fast_bank_0_bits: vec![0; 2],
            fast_bank_1_bits: vec![0; 2],
            active_eligibility_generation: 1,
            inactive_eligibility_generation: 0,
            active_eligibility_bank: 0,
            learning_transaction_generation: 1,
            recurrent_eligibility_bank_0_bits: vec![0],
            recurrent_eligibility_bank_1_bits: vec![0],
            decoder_eligibility_bank_0_bits: vec![0],
            decoder_eligibility_bank_1_bits: vec![0],
            replay_journal_generation: 1,
            replay_journal_cursor: 0,
            replay_journal_event_count: 0,
            replay_events: vec![GpuReplayEventRecord::zeroed(); 2],
            replay_spans: vec![GpuReplaySynapseSpanRecord {
                local_synapse_id: 0,
                sample_start: 0,
                sample_count: 0,
                reserved: 0,
            }],
            replay_samples: vec![
                crate::pack_replay_eligibility_sample(0, 0),
                crate::pack_replay_eligibility_sample(1, 0),
            ],
            last_learning_replay_key: None,
            pending_eligibility: None,
        }
    }

    fn replay_event(sequence: u64, tick: u64) -> GpuReplayEventRecord {
        GpuReplayEventRecord {
            sequence_id: split_pair(sequence),
            originating_tick: split_pair(tick),
            frame_digest: [1; 8],
            candidate_feature_digest: [1; 4],
            action_id: 1,
            family: u32::from(CandidateActionFamily::Idle.raw()),
            ..GpuReplayEventRecord::zeroed()
        }
    }

    fn anchor_checkpoint(parts: &mut GpuBrainCheckpointParts, sequence: u64, tick: u64) {
        parts.replay_events[0] = replay_event(sequence, tick);
        parts.replay_journal_cursor = 1;
        parts.replay_journal_event_count = 1;
        parts.replay_spans[0].sample_count = 1;
    }

    #[test]
    fn simulation_clock_empty_journal_and_exact_restore_preserve_anchor_and_digest() {
        for bank in [0, 1] {
            for decoder in [false, true] {
                let mut parts = clock_checkpoint();
                parts.active_eligibility_bank = bank;
                let traces = match (bank, decoder) {
                    (0, false) => &mut parts.recurrent_eligibility_bank_0_bits,
                    (0, true) => &mut parts.decoder_eligibility_bank_0_bits,
                    (1, false) => &mut parts.recurrent_eligibility_bank_1_bits,
                    _ => &mut parts.decoder_eligibility_bank_1_bits,
                };
                traces[0] = 0.5_f32.to_bits();
                assert_eq!(
                    GpuBrainCheckpointSnapshot::try_from_parts(parts),
                    Err(ScaffoldContractError::LearningEvidenceMismatch)
                );
            }
        }
        let mut parts = clock_checkpoint();
        let tick = (1_u64 << 32) + 900;
        parts.checkpoint_tick = Tick::new(tick + 1);
        anchor_checkpoint(&mut parts, 1, tick);
        parts.recurrent_eligibility_bank_0_bits[0] = 0.5_f32.to_bits();
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(parts).unwrap();
        let digest = snapshot.canonical_digest();
        let mut restored = snapshot.into_parts();
        assert_eq!(join_pair(restored.replay_events[0].originating_tick), tick);
        assert_eq!(GpuBrainCheckpointSnapshot::try_from_parts(restored.clone()).unwrap().canonical_digest(), digest);
        restored.replay_events[0].originating_tick = split_pair(tick - 1);
        assert_ne!(GpuBrainCheckpointSnapshot::try_from_parts(restored).unwrap().canonical_digest(), digest);
    }

    fn test_phenotype(capacity: BrainCapacityClass, seed: u64) -> BrainPhenotype {
        let genome = alife_core::BrainGenome::scaffold(seed, capacity.id());
        let development =
            alife_core::DevelopmentState::new(genome.id, Tick::ZERO, alife_core::NormalizedScalar::new(0.35).unwrap());
        alife_core::PhenotypeCompiler::compile(
            &genome,
            &capacity,
            &development,
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap()
    }

    fn valid_parts_for_upload(
        organism_id: OrganismId,
        phenotype: &BrainPhenotype,
        upload: &GpuFixedSlotUpload,
        with_pending_joint: bool,
    ) -> GpuBrainCheckpointParts {
        let base = upload.ranges().mutable_state_words.start;
        let state: GpuSlotLearningStateRecord =
            record_from_range(upload.mutable_state_words_slice(), base, &upload.ranges().layout.learning_state_words)
                .unwrap();
        let neuron_count = upload.brain_slot().record().neuron_count as usize;
        let synapse_count = upload.brain_slot().record().synapse_count as usize;
        let recurrent_count = upload.brain_slot().record().recurrent_synapse_count as usize;
        let decoder_count = synapse_count - recurrent_count;
        let event_capacity = state.replay_event_capacity as usize;
        let span_count = state.replay_span_count as usize;
        let sample_capacity = state.replay_sample_capacity as usize;
        let mut replay_spans = records_from_range::<GpuReplaySynapseSpanRecord>(
            upload.mutable_state_words_slice(),
            base,
            &upload.ranges().layout.replay_span_words,
            span_count,
        )
        .unwrap();
        let mut replay_events = vec![GpuReplayEventRecord::zeroed(); event_capacity];
        replay_events[0] = replay_event(7, 99);
        for span in &mut replay_spans {
            span.sample_count = 1;
        }
        let mut replay_samples = vec![0_u32; sample_capacity];
        for (idx, word) in replay_samples.iter_mut().enumerate() {
            let physical_event = u16::try_from(idx % event_capacity).unwrap();
            *word = crate::pack_replay_eligibility_sample(physical_event, if physical_event == 0 { 123 } else { 0 });
        }
        let pending_eligibility = if with_pending_joint {
            let cmd = alife_core::ChannelCommand::new(
                alife_core::MotorChannel::Locomotion,
                ActionId(4),
                None,
                alife_core::Vec3f::new(1.0, 0.0, 0.0),
                alife_core::Intensity::new(1.0).unwrap(),
                alife_core::DurationTicks::new(1),
                0.0,
                alife_core::Confidence::new(0.8).unwrap(),
                0,
            )
            .unwrap();
            let bundle = alife_core::MotorCommandBundle::new(
                organism_id,
                alife_core::ExperienceSequenceId(8),
                Tick::new(100),
                vec![cmd],
            )
            .unwrap();
            let joint = alife_core::JointActionSelectionV1::new([3, 0, 0, 0, 0, 0], &bundle).unwrap();
            Some(
                PendingEligibilityRestoreParts::try_new(
                    9,
                    Tick::new(100),
                    PerceptionFrameDigest([5, 6, 7, 8]),
                    1,
                    2,
                    ActionId(4),
                    CandidateActionFamily::Approach,
                    CandidateFeatureDigest([9, 10]),
                    3,
                    4,
                )
                .unwrap()
                .with_joint_selection(Some(joint))
                .unwrap(),
            )
        } else {
            None
        };
        GpuBrainCheckpointParts {
            schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
            organism_id,
            phenotype_hash: phenotype.phenotype_hash(),
            checkpoint_tick: Tick::new(100),
            active_activation_side: 1,
            logical_dispatch_generation: 9,
            activation_a_bits: vec![0.25_f32.to_bits(); neuron_count],
            activation_b_bits: vec![(-0.125_f32).to_bits(); neuron_count],
            neuron_homeostasis_bits: vec![0.5_f32.to_bits(); neuron_count * 2],
            active_weight_generation: 2,
            active_weight_bank: 1,
            lifetime_bank_0_bits: vec![0.125_f32.to_bits(); synapse_count],
            lifetime_bank_1_bits: vec![0.25_f32.to_bits(); synapse_count],
            fast_bank_0_bits: vec![0.0625_f32.to_bits(); synapse_count],
            fast_bank_1_bits: vec![(-0.0625_f32).to_bits(); synapse_count],
            active_eligibility_generation: 3,
            inactive_eligibility_generation: if with_pending_joint { 4 } else { 0 },
            active_eligibility_bank: 1,
            learning_transaction_generation: 5,
            recurrent_eligibility_bank_0_bits: vec![0.03125_f32.to_bits(); recurrent_count],
            recurrent_eligibility_bank_1_bits: vec![0.0625_f32.to_bits(); recurrent_count],
            decoder_eligibility_bank_0_bits: vec![0.015625_f32.to_bits(); decoder_count],
            decoder_eligibility_bank_1_bits: vec![0.03125_f32.to_bits(); decoder_count],
            replay_journal_generation: 6,
            replay_journal_cursor: 1,
            replay_journal_event_count: 1,
            replay_events,
            replay_spans,
            replay_samples,
            last_learning_replay_key: Some(OutcomeCreditReplayKey {
                organism_id,
                phenotype_hash: phenotype.phenotype_hash(),
                sequence_id: alife_core::ExperienceSequenceId(7),
            }),
            pending_eligibility,
        }
    }

    #[test]
    fn direct_cpu_checkpoint_apply_matches_mutable_layout_and_preserves_extension_and_kv() {
        let capacity = BrainCapacityClass::n2048();
        let phenotype = test_phenotype(capacity, 811);
        let plan = GpuFixedClassArenaPlan::new(capacity, 1, 512 * 1024 * 1024).unwrap();
        let mut v11 = GpuV11CausalState::for_phenotype(&phenotype).unwrap();
        v11.set_vnext_config(alife_core::VNextNeuralConfig {
            kv_scratchpad_enabled: true,
            kv_write_gate_neuron: 1680,
            kv_reset_gate_neuron: 1681,
            ..alife_core::VNextNeuralConfig::default()
        })
        .unwrap();
        v11.set_vnext_kv_scratchpad(vec![0.25; alife_core::VNEXT_KV_LEN]).unwrap();
        let mut upload = apply_v11_state(plan.prepare_slot_upload(0, 1, &phenotype).unwrap(), &v11)
            .unwrap()
            .with_restored_vnext_kv(v11.vnext_kv_scratchpad())
            .unwrap();
        upload.validate_learning_layout().unwrap();
        let base = upload.ranges().mutable_state_words.start;
        let extension_before =
            local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.extension_words)
                .unwrap()
                .to_vec();
        let vnext_before =
            local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.vnext_state_words)
                .unwrap()
                .to_vec();
        assert!(vnext_before.contains(&0.25_f32.to_bits()));

        let organism_id = OrganismId(42);
        let handle = GpuBrainHandle::new(
            NonZeroU64::new(1).unwrap(),
            capacity.id(),
            0,
            1,
            organism_id,
            phenotype.phenotype_hash(),
        );
        let parts = valid_parts_for_upload(organism_id, &phenotype, &upload, true);
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(parts.clone()).unwrap();
        // Public `GpuBrainRestoreRequest::try_new` must still enforce snapshot validation and digest integrity.
        let mut tampered_snapshot = snapshot.clone();
        tampered_snapshot.canonical_digest[0] ^= 1;
        assert_eq!(
            GpuBrainRestoreRequest::try_new(tampered_snapshot),
            Err(ScaffoldContractError::ConsolidationGenerationMismatch)
        );
        let expected_digest = snapshot.canonical_digest();
        let applied = apply_checkpoint_parts_to_upload(handle, &mut upload, &parts).unwrap();
        assert_eq!(applied.next_dispatch_generation_min, 10);
        assert!(applied.pending_receipt.is_some());
        assert_eq!(
            local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.extension_words).unwrap(),
            extension_before.as_slice()
        );
        assert_eq!(
            local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.vnext_state_words).unwrap(),
            vnext_before.as_slice()
        );
        assert!(local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.accumulator_words)
            .unwrap()
            .iter()
            .all(|word| *word == 0));
        assert!(local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.selection_words)
            .unwrap()
            .iter()
            .all(|word| *word == 0));

        let roundtrip = extract_checkpoint_snapshot(
            upload.mutable_state_words_slice(),
            upload.brain_slot(),
            upload.ranges(),
            CheckpointExtractMeta {
                organism_id,
                phenotype_hash: phenotype.phenotype_hash(),
                slot: 0,
                checkpoint_tick: Tick::new(100),
                active_activation_side: parts.active_activation_side,
                logical_dispatch_generation: parts.logical_dispatch_generation,
                last_learning_replay_key: parts.last_learning_replay_key,
                pending_eligibility: applied.pending_receipt,
                pending_eligibility_record: applied.pending_receipt.map(|_| applied.pending_record),
                learning_identity: ResidentLearningStateIdentity {
                    active_weight_generation: parts.active_weight_generation,
                    active_weight_bank: parts.active_weight_bank,
                    active_eligibility_generation: parts.active_eligibility_generation,
                    inactive_eligibility_generation: parts.inactive_eligibility_generation,
                    active_eligibility_bank: parts.active_eligibility_bank,
                    replay_journal_generation: parts.replay_journal_generation,
                    replay_journal_cursor: parts.replay_journal_cursor,
                    replay_journal_event_count: parts.replay_journal_event_count,
                    transaction_generation: parts.learning_transaction_generation,
                },
            },
        )
        .unwrap();
        assert_eq!(roundtrip.canonical_digest(), expected_digest);
        assert_eq!(roundtrip.into_parts(), parts);

        for mutate in [
            (|p: &mut GpuBrainCheckpointParts| {
                p.activation_a_bits.pop();
            }) as fn(&mut GpuBrainCheckpointParts),
            |p| {
                p.lifetime_bank_0_bits.pop();
            },
            |p| {
                p.replay_events.pop();
            },
            |p| {
                p.replay_samples.pop();
            },
        ] {
            let mut bad_parts = parts.clone();
            mutate(&mut bad_parts);
            assert_eq!(
                apply_checkpoint_parts_to_upload(handle, &mut upload, &bad_parts).err(),
                Some(ScaffoldContractError::ConsolidationGenerationMismatch)
            );
        }
    }

    #[test]
    fn restore_slot_planner_matches_sequential_multi_chunk_watermarks_and_events() {
        let capacity = BrainCapacityClass::n512();
        let class_raw = capacity.id().raw();
        let mut profile = GpuRuntimeProfile::production_v1();
        profile.growth_chunk_slots = 32;
        profile.max_hot_brains = 50;
        let budget = GpuRuntimeBudget::minimum_for_testing(profile, capacity.execution()).unwrap();
        let limits = wgpu::Limits {
            max_buffer_size: budget.max_buffer_size,
            max_storage_buffer_binding_size: budget.max_storage_buffer_binding_size,
            max_compute_workgroups_per_dimension: budget.max_compute_workgroups_per_dimension,
            ..wgpu::Limits::default()
        };
        let mut planner = RestoreSlotPlannerState {
            runtime_profile: profile,
            runtime_budget: budget,
            device_limits: limits.clone(),
            allocation_generation: 0,
            live_brains: 0,
            logical_committed_bytes: 0,
            physical_allocated_bytes: 0,
            watermarks: BTreeMap::new(),
            class_pools: BTreeMap::new(),
            new_chunks: Vec::new(),
        };
        let mut placements = Vec::with_capacity(50);
        for _ in 0..50 {
            placements.push(planner.plan_next_slot(capacity, false, |_| Ok(())).unwrap());
        }
        assert_eq!(planner.new_chunks.len(), 2);
        assert_eq!(planner.live_brains, 50);
        assert_eq!(planner.allocation_generation, 50);
        for (i, placement) in placements.iter().enumerate() {
            if i < 32 {
                assert_eq!(placement.chunk_index, 0);
                assert_eq!(placement.slot, i as u32);
                assert_eq!(placement.generation, 1);
                assert_eq!(placement.new_chunk_index, Some(0));
                assert_eq!(placement.allocates_new_chunk, (i == 0).then_some(0));
                assert_eq!(
                    placement.event_kind,
                    if i == 0 {
                        GpuAllocationEventKind::AdmitFromNewChunk
                    } else {
                        GpuAllocationEventKind::AdmitFromRetainedSlot
                    }
                );
            } else {
                let local = (i - 32) as u32;
                assert_eq!(placement.chunk_index, 1);
                assert_eq!(placement.slot, local);
                assert_eq!(placement.generation, 2);
                assert_eq!(placement.new_chunk_index, Some(1));
                assert_eq!(placement.allocates_new_chunk, (i == 32).then_some(1));
                assert_eq!(
                    placement.event_kind,
                    if i == 32 {
                        GpuAllocationEventKind::AdmitFromNewChunk
                    } else {
                        GpuAllocationEventKind::AdmitFromRetainedSlot
                    }
                );
            }
        }
        // Second chunk inherits generation 1 watermarks for all slots created in chunk 0.
        assert_eq!(planner.new_chunks[1].initial_generations, vec![1; 18]);
        for slot in 0..18 {
            assert_eq!(planner.watermarks.get(&(class_raw, slot)), Some(&2));
        }
        for slot in 18..32 {
            assert_eq!(planner.watermarks.get(&(class_raw, slot)), Some(&1));
        }
        // Admission beyond max_hot_brains must fail cleanly without mutating live_brains.
        assert_eq!(
            planner.plan_next_slot(capacity, false, |_| Ok(())),
            Err(ScaffoldContractError::NeuralBackendUnavailable)
        );
        assert_eq!(planner.live_brains, 50);

        // Actual device buffer limits must be enforced during planning, not deferred to commit.
        let mut tiny_limits = limits.clone();
        tiny_limits.max_storage_buffer_binding_size = 1024;
        let mut constrained = RestoreSlotPlannerState {
            runtime_profile: profile,
            runtime_budget: budget,
            device_limits: tiny_limits,
            allocation_generation: 0,
            live_brains: 0,
            logical_committed_bytes: 0,
            physical_allocated_bytes: 0,
            watermarks: BTreeMap::new(),
            class_pools: BTreeMap::new(),
            new_chunks: Vec::new(),
        };
        assert_eq!(
            constrained.plan_next_slot(capacity, false, |_| Ok(())),
            Err(ScaffoldContractError::NeuralBackendUnavailable)
        );
        assert!(constrained.new_chunks.is_empty());

        // Allocation-generation overflow must fail cleanly during planning.
        let mut overflow_planner = RestoreSlotPlannerState {
            runtime_profile: profile,
            runtime_budget: budget,
            device_limits: limits.clone(),
            allocation_generation: u64::MAX,
            live_brains: 0,
            logical_committed_bytes: 0,
            physical_allocated_bytes: 0,
            watermarks: BTreeMap::new(),
            class_pools: BTreeMap::new(),
            new_chunks: Vec::new(),
        };
        assert_eq!(
            overflow_planner.plan_next_slot(capacity, false, |_| Ok(())),
            Err(ScaffoldContractError::NeuralBackendUnavailable)
        );

        // Pre-retired u32::MAX watermark slot must be skipped and recorded in initial_retired.
        let mut retired_planner = RestoreSlotPlannerState {
            runtime_profile: profile,
            runtime_budget: budget,
            device_limits: limits,
            allocation_generation: 0,
            live_brains: 0,
            logical_committed_bytes: 0,
            physical_allocated_bytes: 0,
            watermarks: BTreeMap::from([((class_raw, 0), u32::MAX)]),
            class_pools: BTreeMap::new(),
            new_chunks: Vec::new(),
        };
        let first = retired_planner.plan_next_slot(capacity, false, |_| Ok(())).unwrap();
        assert_eq!((first.chunk_index, first.slot, first.generation), (0, 1, 1));
        assert!(retired_planner.new_chunks[0].initial_retired.contains(&0));
    }

    #[test]
    fn parallel_direct_restore_builder_preserves_earliest_index_error_order() {
        let capacity = BrainCapacityClass::n512();
        let class_raw = capacity.id().raw();
        let plan = GpuFixedClassArenaPlan::new(capacity, 6, 512 * 1024 * 1024).unwrap();
        let existing_plans = BTreeMap::from([((class_raw, 0), &plan)]);
        let mut planned = Vec::with_capacity(6);
        for index in 0..6u32 {
            let organism_id = OrganismId(u64::from(index) + 1);
            let phenotype = test_phenotype(capacity, 900 + u64::from(index));
            let base_upload = plan.prepare_slot_upload(index, 1, &phenotype).unwrap();
            let v11 = GpuV11CausalState::for_phenotype(&phenotype).unwrap();
            let v11_upload = apply_v11_state(base_upload, &v11).unwrap();
            let mut parts = valid_parts_for_upload(organism_id, &phenotype, &v11_upload, false);
            let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(parts.clone()).unwrap();
            let digest = snapshot.canonical_digest();
            let topology = if index == 2 {
                let mut mismatched =
                    v11_upload.live_topology_checkpoint(phenotype.phenotype_hash(), v11.checkpoint()).unwrap();
                mismatched.genetic_weight_bits[0] ^= 1;
                mismatched.canonical_digest = mismatched.recompute_canonical_digest().unwrap();
                DirectRestoreTopology::Live(Box::new(mismatched))
            } else {
                DirectRestoreTopology::Fresh
            };
            if index == 4 {
                parts.activation_a_bits.pop();
            }
            planned.push(PlannedDirectRestoreSlot {
                placement: PlannedSlotPlacement {
                    class_raw,
                    chunk_index: 0,
                    slot: index,
                    generation: 1,
                    new_chunk_index: None,
                    allocates_new_chunk: None,
                    event_kind: GpuAllocationEventKind::AdmitFromRetainedSlot,
                    transient_peak_physical_bytes: 0,
                },
                handle: GpuBrainHandle::new(
                    NonZeroU64::new(1).unwrap(),
                    capacity.id(),
                    index,
                    1,
                    organism_id,
                    phenotype.phenotype_hash(),
                ),
                phenotype,
                topology,
                parts,
                checkpoint_digest: digest,
            });
        }
        let built = build_direct_restore_slots_parallel(planned, &existing_plans, &[]);
        assert!(matches!(built[0], Some(Ok(_))));
        assert!(matches!(built[1], Some(Ok(_))));
        assert!(matches!(built[2], Some(Err(ScaffoldContractError::InvalidSparseProjectionSchema))));
        let batch = PreparedGpuBrainsRestoreBatch {
            requested_count: 6,
            backend_instance_id: NonZeroU64::new(1).unwrap(),
            expected_admission_generation: 0,
            #[cfg(feature = "hot-weight-workbench")]
            max_transient_peak_physical_bytes: 0,
            slots: Vec::new(),
            new_chunks: Vec::new(),
            first_error: Some((2, ScaffoldContractError::InvalidSparseProjectionSchema)),
        };
        assert!(batch.has_error());
        assert_eq!(batch.valid_prefix_len(), 0);
        assert_eq!(batch.into_first_error(), Some((2, ScaffoldContractError::InvalidSparseProjectionSchema)));
    }
}
