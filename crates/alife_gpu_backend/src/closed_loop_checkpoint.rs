//! Exact GPU checkpoint capture, validation and atomic restore at sealed boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use alife_core::{
    checkpoint::PendingEligibilityCheckpoint, compute_gpu_sleep_output_weight_digest, reject_if, ActionId,
    BoundedReplayBatch, BrainCapacityClass, BrainPhenotype, CandidateActionFamily, CanonicalDigestBuilder,
    ConsolidationIntent, ConsolidationStagedOutput, ContractError, ContractError::LearningEvidenceMismatch,
    ContractResult, GpuConsolidationRequest, LearningSequenceGuard, OrganismId, OutcomeCreditReplayKey, PhenotypeHash,
    SchemaVersions, Tick, Validate,
};
use bytemuck::Zeroable;

use crate::closed_loop_buffers::{GpuFixedClassArenaPlan, GpuFixedSlotUpload};
use crate::closed_loop_runtime::{
    apply_v11_state, init_chunk_watermarks, single_slot_commit_bytes, validate_phenotype_for_insert,
    ClassBucketRuntime, ResidentBrainSlot, ResidentLearningBanks,
};
use crate::closed_loop_sleep::{absolute_slice as local_slice, pod_from_absolute as record_from_absolute_start};
use crate::{
    build_sleep_upload, eligibility_reset_digest, join_pair, join_u32x4, join_u32x8, join_u64, map_gpu_contract_error,
    pack_candidate_index_and_family, replay_reset_digest, reset_word_count, sleep_commit_key, split_u64, split_u64x2,
    split_u64x4, write_u32_seq, GpuAllocationEventKind, GpuBrainHandle, GpuBrainSlot, GpuClosedLoopBackend,
    GpuExactPopulationCaptureRowV1, GpuFixedSlotRanges, GpuLiveTopologyCheckpointV1, GpuPendingEligibilityRecord,
    GpuReplayEventRecord, GpuReplaySynapseSpanRecord, GpuRuntimeBudget, GpuRuntimeProfile, GpuSleepCompletionRecord,
    GpuSleepJobState, GpuSleepStagingReceipt, GpuSlotLearningStateRecord, GpuSlotWordRanges, GpuV11CausalState,
    GpuV11Checkpoint, PendingEligibilityReceipt,
};

pub const GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION: u16 = 1;
pub const GPU_COMPACT_CHECKPOINT_AUTHORITY_SCHEMA_VERSION: u16 = 1;

const CHECKPOINT_DIGEST_DOMAIN: &[u8] = b"alife.gpu.brain-checkpoint.v1";
const COMPLETED_STAGING_DIGEST_DOMAIN: &[u8] = b"alife.gpu.completed-sleep-staging.v1";
const REPLAY_EVENT_WORDS: usize = size_of::<GpuReplayEventRecord>() / 4;
const LEARNING_STATE_WORDS: usize = size_of::<GpuSlotLearningStateRecord>() / 4;
const SLEEP_DIAGNOSTIC_Q12: f32 = 4096.0;
const ERR_CGM: ContractError = ContractError::ConsolidationGenerationMismatch;
const ERR_UNAVAIL: ContractError = ContractError::NeuralBackendUnavailable;
const ERR_OWN: ContractError = ContractError::BrainOwnershipMismatch;

const _: () = assert!(LEARNING_STATE_WORDS == 24);
const _: () = assert!(REPLAY_EVENT_WORDS == 28);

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
    banks: ResidentLearningBanks,
}

fn extract_checkpoint_snapshot(
    words: &[u32],
    brain_slot: &GpuBrainSlot,
    ranges: &GpuFixedSlotRanges,
    meta: CheckpointExtractMeta,
) -> ContractResult<GpuBrainCheckpointSnapshot> {
    let base = ranges.mutable_state_words.start;
    let state: GpuSlotLearningStateRecord = record_from_range(words, base, &ranges.layout.learning_state_words)?;
    let b = meta.banks;
    bail_if!(
        state.schema_version != u32::from(SchemaVersions::CURRENT.learning.raw())
            || state.active_weight_bank > 1
            || state.active_eligibility_bank > 1
            || !b.matches_record(&state)
            || state.replay_event_capacity == 0
            || state.replay_event_capacity > 65_536
            || state.replay_span_count == 0
            || state.replay_sample_capacity
                != state.replay_event_capacity.checked_mul(state.replay_span_count).ok_or(ERR_CGM)?,
        ERR_CGM
    );
    let pending = match (meta.pending_eligibility, meta.pending_eligibility_record, state.pending_valid) {
        (Some(receipt), Some(record), 1) => {
            let gpu_rec: GpuPendingEligibilityRecord =
                record_from_range(words, base, &ranges.layout.pending_eligibility_words)?;
            bail_if!(
                gpu_rec != record
                    || PendingEligibilityReceipt::from_gpu_record(
                        gpu_rec,
                        meta.slot,
                        meta.organism_id,
                        meta.phenotype_hash,
                    )?
                    .with_joint_selection(receipt.identity().joint_selection())?
                        != receipt,
                LearningEvidenceMismatch
            );
            validate_pending_joint_payload(receipt, words, base, &ranges.layout.speech_payload_words)?;
            Some(pending_parts_from_receipt(receipt)?)
        }
        (None, None, 0) => None,
        _ => return Err(LearningEvidenceMismatch),
    };
    let n = brain_slot.record().neuron_count as usize;
    let rec = brain_slot.record().recurrent_synapse_count as usize;
    let syn = brain_slot.record().synapse_count as usize;
    let dec = syn.checked_sub(rec).ok_or(ERR_CGM)?;
    let bits = |r: &Range<u32>, c: usize| exact_bits(words, base, r, c);
    let l = &ranges.layout;
    GpuBrainCheckpointSnapshot::try_from_parts(GpuBrainCheckpointParts {
        schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
        organism_id: meta.organism_id,
        phenotype_hash: meta.phenotype_hash,
        checkpoint_tick: meta.checkpoint_tick,
        active_activation_side: meta.active_activation_side,
        logical_dispatch_generation: meta.logical_dispatch_generation,
        activation_a_bits: bits(&l.activation_a_words, n)?,
        activation_b_bits: bits(&l.activation_b_words, n)?,
        neuron_homeostasis_bits: bits(&l.homeostasis_words, n * 2)?,
        active_weight_generation: b.active_weight_generation,
        active_weight_bank: b.active_weight_bank,
        lifetime_bank_0_bits: bits(&l.lifetime_weight_words, syn)?,
        lifetime_bank_1_bits: bits(&l.lifetime_weight_bank_1_words, syn)?,
        fast_bank_0_bits: bits(&l.fast_weight_words, syn)?,
        fast_bank_1_bits: bits(&l.fast_weight_bank_1_words, syn)?,
        active_eligibility_generation: b.active_eligibility_generation,
        inactive_eligibility_generation: b.inactive_eligibility_generation,
        active_eligibility_bank: b.active_eligibility_bank,
        learning_transaction_generation: b.transaction_generation,
        recurrent_eligibility_bank_0_bits: bits(&l.recurrent_eligibility_words, rec)?,
        recurrent_eligibility_bank_1_bits: bits(&l.recurrent_eligibility_bank_1_words, rec)?,
        decoder_eligibility_bank_0_bits: bits(&l.decoder_eligibility_words, dec)?,
        decoder_eligibility_bank_1_bits: bits(&l.decoder_eligibility_bank_1_words, dec)?,
        replay_journal_generation: b.replay_journal_generation,
        replay_journal_cursor: b.replay_journal_cursor,
        replay_journal_event_count: b.replay_journal_event_count,
        replay_events: records_from_range(words, base, &l.replay_event_words, state.replay_event_capacity as usize)?,
        replay_spans: records_from_range(words, base, &l.replay_span_words, state.replay_span_count as usize)?,
        replay_samples: bits(&l.replay_sample_words, state.replay_sample_capacity as usize)?,
        last_learning_replay_key: meta.last_learning_replay_key,
        pending_eligibility: pending,
    })
}

pub fn decode_exact_population_capture_row(
    row: &GpuExactPopulationCaptureRowV1,
    checkpoint_tick: Tick,
    capacity: &BrainCapacityClass,
) -> ContractResult<(GpuLiveTopologyCheckpointV1, GpuBrainCheckpointSnapshot)> {
    let id = row.identity();
    bail_if!(
        row.brain_slot.record().slot != id.slot
            || row.brain_slot.record().slot_generation != id.slot_generation
            || row.brain_slot.record().class_id != u32::from(id.class_id.raw())
            || row.brain_slot.identity().phenotype_hash != split_u64x4(id.phenotype_hash.0),
        ERR_OWN
    );
    let upload = row.fixed_slot_upload()?;
    let mut v11 = id.v11.clone();
    upload.capture_vnext_kv(&mut v11).map_err(map_gpu_contract_error)?;
    let topology = upload.live_topology_checkpoint(id.phenotype_hash, v11).map_err(map_gpu_contract_error)?;
    topology.validate_for_capacity(capacity)?;
    let words = bytemuck::try_cast_slice::<u8, u32>(row.mutable_state_bytes()).map_err(|_| ERR_CGM)?;
    let snapshot = extract_checkpoint_snapshot(
        words,
        &row.brain_slot,
        &row.ranges,
        CheckpointExtractMeta {
            organism_id: id.organism_id,
            phenotype_hash: id.phenotype_hash,
            slot: id.slot,
            checkpoint_tick,
            active_activation_side: id.active_activation_side,
            logical_dispatch_generation: id.logical_dispatch_generation,
            last_learning_replay_key: row.last_learning_replay_key,
            pending_eligibility: row.pending_eligibility,
            pending_eligibility_record: row.pending_eligibility_record,
            banks: ResidentLearningBanks::from_capture_identity(id),
        },
    )?;
    Ok((topology, snapshot))
}

pub fn decode_exact_population_sleep_replay(
    row: &GpuExactPopulationCaptureRowV1,
    checkpoint_tick: Tick,
    capacity: &BrainCapacityClass,
) -> ContractResult<BoundedReplayBatch> {
    let (_, snapshot) = decode_exact_population_capture_row(row, checkpoint_tick, capacity)?;
    crate::closed_loop_sleep::replay_batch_from_checkpoint_parts(
        &snapshot.into_parts(),
        row.brain_slot.record().synapse_count,
    )
}

fn validate_sleep_completion_record(
    completion: &GpuSleepCompletionRecord,
    slot: u32,
    slot_gen: u32,
    request: &GpuConsolidationRequest,
    staged: &ConsolidationStagedOutput,
    replay_span_count: u32,
) -> ContractResult<()> {
    reject_if(
        completion.schema_version != 1
            || completion.slot != slot
            || completion.slot_generation != slot_gen
            || completion.status != 1
            || join_pair(completion.input_generation) != request.input_generation
            || join_pair(completion.output_generation) != staged.output_generation
            || completion.output_weight_bank != u32::from(staged.output_weight_bank)
            || completion.replay_span_count != replay_span_count
            || join_pair(completion.job_id) != staged.job_id.raw()
            || completion.reserved != [0; 2],
        ERR_CGM,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_completed_sleep_staging(
    handle: GpuBrainHandle,
    request: &GpuConsolidationRequest,
    staged: &ConsolidationStagedOutput,
    lifetime_bank_0_bits: Vec<u32>,
    lifetime_bank_1_bits: Vec<u32>,
    fast_bank_0_bits: Vec<u32>,
    fast_bank_1_bits: Vec<u32>,
    recurrent_count: usize,
    decoder_count: usize,
    event_capacity: usize,
    sample_capacity: usize,
    replay_spans: Vec<GpuReplaySynapseSpanRecord>,
    restored_digest: Option<[u64; 4]>,
) -> ContractResult<GpuCompletedSleepStagingParts> {
    let synapse_count = lifetime_bank_0_bits.len();
    let staging = GpuCompletedSleepStagingInputParts {
        output_weight_generation: staged.output_generation,
        output_weight_bank: staged.output_weight_bank,
        lifetime_bank_0_bits,
        lifetime_bank_1_bits,
        fast_bank_0_bits,
        fast_bank_1_bits,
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
        &staging,
        synapse_count,
        recurrent_count,
        decoder_count,
    )?;
    GpuCompletedSleepStagingParts::recapture(staging, restored_digest)
}

pub fn decode_exact_population_completed_sleep_staging(
    row: &GpuExactPopulationCaptureRowV1,
    checkpoint_tick: Tick,
    capacity: &BrainCapacityClass,
    request: &GpuConsolidationRequest,
    staged: &ConsolidationStagedOutput,
) -> ContractResult<GpuCompletedSleepStagingParts> {
    request.validate_contract()?;
    let job = row.completed_sleep().ok_or(ERR_CGM)?;
    let (receipt, id) = (&job.receipt, row.identity());
    bail_if!(
        job.request != *request
            || (
                receipt.handle.organism_id(),
                receipt.handle.class_id(),
                receipt.handle.phenotype_hash(),
                receipt.handle.slot(),
                receipt.handle.generation(),
            ) != (id.organism_id, id.class_id, id.phenotype_hash, id.slot, id.slot_generation)
            || receipt.input_generation != id.active_weight_generation
            || (receipt.input_generation, receipt.input_digest, receipt.replay_digest, receipt.cycle_id)
                != (request.input_generation, request.input_digest, request.replay_digest, request.cycle_id)
            || receipt.staged != *staged
            || job.restored_completed != job.restored_staging_digest.is_some(),
        ERR_CGM
    );
    let (_, snapshot) = decode_exact_population_capture_row(row, checkpoint_tick, capacity)?;
    let parts = snapshot.into_parts();
    let words = bytemuck::try_cast_slice::<u8, u32>(row.mutable_state_bytes()).map_err(|_| ERR_CGM)?;
    let base = row.ranges.mutable_state_words.start;
    let state: GpuSlotLearningStateRecord = record_from_range(words, base, &row.ranges.layout.learning_state_words)?;
    let completion: GpuSleepCompletionRecord =
        record_from_absolute_start(words, base, row.ranges.layout.diagnostic_words.start)?;
    validate_sleep_completion_record(
        &completion,
        id.slot,
        id.slot_generation,
        request,
        staged,
        state.replay_span_count,
    )?;
    let replay_spans =
        parts.replay_spans.iter().map(|s| GpuReplaySynapseSpanRecord { sample_count: 0, reserved: 0, ..*s }).collect();
    let rec = row.brain_slot.record().recurrent_synapse_count as usize;
    let dec = row.brain_slot.record().synapse_count as usize - rec;
    build_completed_sleep_staging(
        job.receipt.handle,
        request,
        staged,
        parts.lifetime_bank_0_bits,
        parts.lifetime_bank_1_bits,
        parts.fast_bank_0_bits,
        parts.fast_bank_1_bits,
        rec,
        dec,
        parts.replay_events.len(),
        parts.replay_samples.len(),
        replay_spans,
        job.restored_staging_digest,
    )
}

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
    pending_eligibility: Option<PendingEligibilityCheckpoint>,
    v11: GpuV11Checkpoint,
}

impl GpuCompactCheckpointAuthorityV1 {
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
        pending_eligibility: Option<PendingEligibilityCheckpoint>,
        v11: GpuV11Checkpoint,
    ) -> ContractResult<Self> {
        bail_if!(
            active_activation_side > 1
                || logical_dispatch_generation == 0
                || active_weight_generation == 0
                || active_weight_bank > 1
                || active_eligibility_generation == 0
                || (inactive_eligibility_generation != 0
                    && active_eligibility_generation.checked_add(1) != Some(inactive_eligibility_generation))
                || active_eligibility_bank > 1
                || replay_journal_generation == 0
                || transaction_generation == 0,
            ERR_CGM
        );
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
    pub pending_eligibility: Option<PendingEligibilityCheckpoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuBrainCheckpointSnapshot {
    parts: GpuBrainCheckpointParts,
    canonical_digest: [u64; 4],
}

impl GpuBrainCheckpointSnapshot {
    pub fn try_from_parts(parts: GpuBrainCheckpointParts) -> ContractResult<Self> {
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

    fn validate(&self) -> ContractResult<()> {
        validate_checkpoint_parts(&self.parts)?;
        reject_if(self.canonical_digest != checkpoint_digest(&self.parts)?, ERR_CGM)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuBrainRestoreRequest {
    snapshot: GpuBrainCheckpointSnapshot,
}

impl GpuBrainRestoreRequest {
    pub fn try_new(snapshot: GpuBrainCheckpointSnapshot) -> ContractResult<Self> {
        snapshot.validate()?;
        Ok(Self { snapshot })
    }
    fn into_snapshot(self) -> GpuBrainCheckpointSnapshot {
        self.snapshot
    }
}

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
                    .map(|(chunk_index, b)| ShadowChunkState {
                        chunk_index,
                        free_slots: b.free_slots.clone(),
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
        check_growth: impl FnOnce(u64) -> ContractResult<()>,
    ) -> ContractResult<PlannedSlotPlacement> {
        let next_alloc_gen = self.allocation_generation.checked_add(1).ok_or(ERR_UNAVAIL)?;
        let slot_commit_bytes = single_slot_commit_bytes(capacity, &self.runtime_budget)?;
        let next_logical = self.logical_committed_bytes.checked_add(slot_commit_bytes).ok_or(ERR_UNAVAIL)?;
        bail_if!(
            self.live_brains >= self.runtime_budget.max_hot_brains
                || next_logical > self.runtime_budget.logical_neural_heap_budget_bytes,
            ERR_UNAVAIL
        );
        let class_raw = capacity.id().raw();
        let current_physical = self.physical_allocated_bytes;
        let reusable = self.class_pools.get(&class_raw).and_then(|chunks| {
            chunks.iter().enumerate().find_map(|(pi, c)| {
                let slot = *c.free_slots.last()?;
                let generation = self.watermarks.get(&(class_raw, slot)).copied().unwrap_or(0).checked_add(1)?;
                Some((pi, c.chunk_index, slot, generation, c.new_chunk_index))
            })
        });
        let placement = if let Some((pi, chunk_index, slot, generation, new_chunk_index)) = reusable {
            bail_if!(
                self.class_pools.get_mut(&class_raw).and_then(|c| c.get_mut(pi)).and_then(|c| c.free_slots.pop())
                    != Some(slot),
                ERR_UNAVAIL
            );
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
            let remaining = self.runtime_profile.max_hot_brains.checked_sub(self.live_brains).ok_or(ERR_UNAVAIL)?;
            let slot_capacity = u32::from(self.runtime_profile.growth_chunk_slots).min(remaining);
            bail_if!(slot_capacity == 0, ERR_UNAVAIL);
            let plan = GpuFixedClassArenaPlan::new(
                capacity,
                slot_capacity,
                self.runtime_budget.physical_allocation_ceiling_bytes,
            )
            .map_err(map_gpu_contract_error)?;
            let transient_peak = current_physical.checked_add(plan.aggregate_resident_bytes()).ok_or(ERR_UNAVAIL)?;
            check_growth(transient_peak)?;
            bail_if!(
                transient_peak > self.runtime_budget.physical_allocation_ceiling_bytes
                    || !plan.fits_device_limits(&self.device_limits),
                ERR_UNAVAIL
            );
            let (initial_generations, initial_retired, mut free_slots) =
                init_chunk_watermarks(class_raw, slot_capacity, &self.watermarks)?;
            let initial_free_slots = free_slots.clone();
            let slot = free_slots.pop().ok_or(ERR_UNAVAIL)?;
            let generation =
                self.watermarks.get(&(class_raw, slot)).copied().unwrap_or(0).checked_add(1).ok_or(ERR_UNAVAIL)?;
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
        self.allocation_generation = next_alloc_gen;
        self.live_brains = self.live_brains.checked_add(1).ok_or(ERR_UNAVAIL)?;
        self.logical_committed_bytes = next_logical;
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
    banks: ResidentLearningBanks,
    checkpoint_digest: [u64; 4],
}

pub struct PreparedGpuBrainsRestoreBatch {
    requested_count: usize,
    backend_instance_id: NonZeroU64,
    expected_admission_generation: u64,
    #[cfg(feature = "hot-weight-workbench")]
    max_transient_peak_physical_bytes: u64,
    slots: Vec<PreparedDirectRestoreSlot>,
    new_chunks: Vec<PlannedNewChunk>,
    first_error: Option<(usize, ContractError)>,
}

impl PreparedGpuBrainsRestoreBatch {
    pub fn valid_prefix_len(&self) -> usize {
        self.slots.len()
    }
    pub fn has_error(&self) -> bool {
        self.first_error.is_some()
    }
    pub fn into_first_error(self) -> Option<(usize, ContractError)> {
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
    fn recapture(parts: GpuCompletedSleepStagingInputParts, restored_digest: Option<[u64; 4]>) -> ContractResult<Self> {
        let captured = Self::try_from_parts(parts)?;
        bail_if!(restored_digest.is_some_and(|d| d != captured.canonical_digest()), ERR_CGM);
        Ok(captured)
    }

    pub fn try_from_parts(parts: GpuCompletedSleepStagingInputParts) -> ContractResult<Self> {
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

    fn validate(&self) -> ContractResult<()> {
        validate_completed_staging_parts(&self.parts)?;
        reject_if(self.canonical_digest != completed_staging_digest(&self.parts), ERR_CGM)
    }
}

fn validate_replay_spans(
    spans: &[GpuReplaySynapseSpanRecord],
    ecap: usize,
    expected_count: usize,
    syn: usize,
) -> ContractResult<()> {
    let mut prev_syn = None;
    for (i, span) in spans.iter().enumerate() {
        let exp = i.checked_mul(ecap).and_then(|v| u32::try_from(v).ok()).ok_or(ERR_CGM)?;
        bail_if!(
            span.reserved != 0
                || span.sample_start != exp
                || usize::try_from(span.sample_count).ok() != Some(expected_count)
                || usize::try_from(span.local_synapse_id).ok().is_none_or(|s| s >= syn)
                || prev_syn.is_some_and(|prev| prev >= span.local_synapse_id),
            ERR_CGM
        );
        prev_syn = Some(span.local_synapse_id);
    }
    Ok(())
}

fn validate_completed_staging_parts(p: &GpuCompletedSleepStagingInputParts) -> ContractResult<()> {
    let (syn, rec, dec) = (
        p.lifetime_bank_0_bits.len(),
        p.recurrent_eligibility_bank_0_bits.len(),
        p.decoder_eligibility_bank_0_bits.len(),
    );
    let (ecap, spans) = (p.replay_events.len(), p.replay_spans.len());
    bail_if!(
        p.output_weight_generation == 0
            || p.output_weight_bank > 1
            || syn == 0
            || p.lifetime_bank_1_bits.len() != syn
            || p.fast_bank_0_bits.len() != syn
            || p.fast_bank_1_bits.len() != syn
            || p.eligibility_reset_generation == 0
            || p.output_eligibility_bank > 1
            || rec == 0
            || dec == 0
            || rec.checked_add(dec) != Some(syn)
            || p.recurrent_eligibility_bank_1_bits.len() != rec
            || p.decoder_eligibility_bank_1_bits.len() != dec
            || p.replay_journal_generation == 0
            || p.replay_journal_cursor != 0
            || p.replay_journal_event_count != 0
            || ecap == 0
            || ecap > 65_536
            || spans == 0
            || p.replay_samples.len() != ecap.saturating_mul(spans),
        ERR_CGM
    );
    for bits in [
        &p.lifetime_bank_0_bits,
        &p.lifetime_bank_1_bits,
        &p.fast_bank_0_bits,
        &p.fast_bank_1_bits,
        &p.recurrent_eligibility_bank_0_bits,
        &p.recurrent_eligibility_bank_1_bits,
        &p.decoder_eligibility_bank_0_bits,
        &p.decoder_eligibility_bank_1_bits,
    ] {
        validate_float_bits(bits)?;
    }
    bail_if!(
        [
            &p.recurrent_eligibility_bank_0_bits,
            &p.recurrent_eligibility_bank_1_bits,
            &p.decoder_eligibility_bank_0_bits,
            &p.decoder_eligibility_bank_1_bits,
        ]
        .into_iter()
        .any(|w| w.iter().any(|&v| v != 0))
            || p.replay_events
                .iter()
                .flat_map(|e| bytemuck::cast_slice::<GpuReplayEventRecord, u32>(std::slice::from_ref(e)))
                .any(|&v| v != 0)
            || p.replay_samples.iter().any(|&v| v != 0),
        ERR_CGM
    );
    validate_replay_spans(&p.replay_spans, ecap, 0, syn)
}

fn completed_staging_digest(p: &GpuCompletedSleepStagingInputParts) -> [u64; 4] {
    let mut d = CanonicalDigestBuilder::new(COMPLETED_STAGING_DIGEST_DOMAIN);
    d.write_u64(p.output_weight_generation);
    d.write_u8(p.output_weight_bank);
    for w in [&p.lifetime_bank_0_bits, &p.lifetime_bank_1_bits, &p.fast_bank_0_bits, &p.fast_bank_1_bits] {
        write_u32_seq(&mut d, w);
    }
    d.write_u64(p.eligibility_reset_generation);
    d.write_u8(p.output_eligibility_bank);
    for w in [
        &p.recurrent_eligibility_bank_0_bits,
        &p.recurrent_eligibility_bank_1_bits,
        &p.decoder_eligibility_bank_0_bits,
        &p.decoder_eligibility_bank_1_bits,
    ] {
        write_u32_seq(&mut d, w);
    }
    d.write_u64(p.replay_journal_generation);
    d.write_u32(p.replay_journal_cursor);
    d.write_u32(p.replay_journal_event_count);
    write_replay_journal_digest(&mut d, &p.replay_events, &p.replay_spans, &p.replay_samples);
    d.finish256()
}

fn validate_checkpoint_parts(p: &GpuBrainCheckpointParts) -> ContractResult<()> {
    p.organism_id.validate()?;
    let (n, syn, rec, dec) = (
        p.activation_a_bits.len(),
        p.lifetime_bank_0_bits.len(),
        p.recurrent_eligibility_bank_0_bits.len(),
        p.decoder_eligibility_bank_0_bits.len(),
    );
    let (ecap, spans) = (p.replay_events.len(), p.replay_spans.len());
    let exp_samples = ecap.checked_mul(spans).ok_or(ERR_CGM)?;
    bail_if!(
        p.schema_version != GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION
            || p.phenotype_hash == PhenotypeHash([0; 4])
            || n == 0
            || p.activation_b_bits.len() != n
            || p.neuron_homeostasis_bits.len() != n.saturating_mul(2)
            || p.active_activation_side > 1
            || p.logical_dispatch_generation == 0
            || syn == 0
            || p.lifetime_bank_1_bits.len() != syn
            || p.fast_bank_0_bits.len() != syn
            || p.fast_bank_1_bits.len() != syn
            || rec == 0
            || dec == 0
            || rec.checked_add(dec) != Some(syn)
            || p.recurrent_eligibility_bank_1_bits.len() != rec
            || p.decoder_eligibility_bank_1_bits.len() != dec
            || p.active_weight_generation == 0
            || p.active_weight_bank > 1
            || p.active_eligibility_generation == 0
            || p.active_eligibility_bank > 1
            || (p.inactive_eligibility_generation != 0
                && p.active_eligibility_generation.checked_add(1) != Some(p.inactive_eligibility_generation))
            || p.learning_transaction_generation == 0
            || p.replay_journal_generation == 0
            || ecap == 0
            || ecap > 65_536
            || spans == 0
            || p.replay_samples.len() != exp_samples
            || usize::try_from(p.replay_journal_event_count).ok().is_none_or(|c| c > ecap)
            || usize::try_from(p.replay_journal_cursor).ok().is_none_or(|c| c >= ecap)
            || (usize::try_from(p.replay_journal_event_count).ok() != Some(ecap)
                && p.replay_journal_cursor != p.replay_journal_event_count),
        ERR_CGM
    );
    for bits in [
        &p.activation_a_bits,
        &p.activation_b_bits,
        &p.neuron_homeostasis_bits,
        &p.lifetime_bank_0_bits,
        &p.lifetime_bank_1_bits,
        &p.fast_bank_0_bits,
        &p.fast_bank_1_bits,
        &p.recurrent_eligibility_bank_0_bits,
        &p.recurrent_eligibility_bank_1_bits,
        &p.decoder_eligibility_bank_0_bits,
        &p.decoder_eligibility_bank_1_bits,
    ] {
        validate_float_bits(bits)?;
    }
    validate_physical_replay(p, syn)?;
    let (active_rec, active_dec) = if p.active_eligibility_bank == 0 {
        (&p.recurrent_eligibility_bank_0_bits, &p.decoder_eligibility_bank_0_bits)
    } else {
        (&p.recurrent_eligibility_bank_1_bits, &p.decoder_eligibility_bank_1_bits)
    };
    bail_if!(
        p.replay_journal_event_count == 0 && active_rec.iter().chain(active_dec).any(|&b| f32::from_bits(b) != 0.0),
        LearningEvidenceMismatch
    );
    bail_if!(
        p.pending_eligibility.is_some_and(|pend| pend.originating_tick > p.checkpoint_tick),
        ContractError::NonMonotonicTick
    );
    if let Some(key) = p.last_learning_replay_key {
        key.organism_id.validate()?;
        key.sequence_id.validate()?;
        let newest = if p.replay_journal_cursor == 0 { ecap - 1 } else { p.replay_journal_cursor as usize - 1 };
        bail_if!(
            key.organism_id != p.organism_id
                || key.phenotype_hash != p.phenotype_hash
                || (p.replay_journal_event_count != 0
                    && join_pair(p.replay_events[newest].sequence_id) != key.sequence_id.raw()),
            LearningEvidenceMismatch
        );
    }
    match p.pending_eligibility {
        Some(pend)
            if pend.dispatch_generation == p.logical_dispatch_generation
                && pend.active_activation_side == p.active_activation_side
                && pend.active_eligibility_generation == p.active_eligibility_generation
                && pend.staging_eligibility_generation == p.inactive_eligibility_generation => {}
        None if p.inactive_eligibility_generation == 0 => {}
        _ => return Err(LearningEvidenceMismatch),
    }
    Ok(())
}

fn replay_event_floats(e: &GpuReplayEventRecord) -> [f32; 8] {
    [
        e.prediction_residual,
        e.pain,
        e.homeostatic_improvement,
        e.frustration,
        e.novelty,
        e.social_consequence,
        e.biochemical_appetitive,
        e.biochemical_aversive,
    ]
}

fn validate_physical_replay(p: &GpuBrainCheckpointParts, syn: usize) -> ContractResult<()> {
    let cap = p.replay_events.len();
    let count = usize::try_from(p.replay_journal_event_count).map_err(|_| ERR_CGM)?;
    let cursor = usize::try_from(p.replay_journal_cursor).map_err(|_| ERR_CGM)?;
    let oldest = if count == cap { cursor } else { 0 };
    let order: Vec<usize> = (0..count).map(|o| (oldest + o) % cap).collect();
    let (mut prev_seq, mut prev_tick) = (None, None);
    for &phys in &order {
        let ev = p.replay_events.get(phys).ok_or(ERR_CGM)?;
        let seq = validate_replay_event(ev)?;
        bail_if!(prev_seq.is_some_and(|prev| prev >= seq), ERR_CGM);
        let tick = Tick::new(join_pair(ev.originating_tick));
        bail_if!(
            prev_tick.is_some_and(|prev| prev > tick)
                || tick > p.checkpoint_tick
                || p.pending_eligibility.is_some_and(|pend| tick > pend.originating_tick),
            ContractError::NonMonotonicTick
        );
        (prev_seq, prev_tick) = (Some(seq), Some(tick));
    }
    for ev in &p.replay_events {
        validate_float_values(&replay_event_floats(ev))?;
    }
    validate_replay_spans(&p.replay_spans, cap, count, syn)?;
    for span in &p.replay_spans {
        for &phys in &order {
            let idx = usize::try_from(span.sample_start).ok().and_then(|s| s.checked_add(phys)).ok_or(ERR_CGM)?;
            let (se, elig) = crate::unpack_replay_eligibility_sample(*p.replay_samples.get(idx).ok_or(ERR_CGM)?);
            bail_if!(usize::from(se) != phys || elig == i16::MIN, ERR_CGM);
        }
    }
    Ok(())
}

fn validate_replay_event(e: &GpuReplayEventRecord) -> ContractResult<u64> {
    let seq = join_pair(e.sequence_id);
    ActionId(e.action_id).validate()?;
    let family = u8::try_from(e.family).ok().and_then(|r| CandidateActionFamily::try_from_raw(r).ok());
    let floats = replay_event_floats(e);
    validate_float_values(&floats)?;
    bail_if!(
        seq == 0
            || join_u32x8(e.frame_digest) == [0; 4]
            || join_u32x4(e.candidate_feature_digest) == [0; 2]
            || family.is_none()
            || floats.iter().any(|v| !(-1.0..=1.0).contains(v)),
        ERR_CGM
    );
    Ok(seq)
}

fn write_replay_journal_digest(
    d: &mut CanonicalDigestBuilder,
    events: &[GpuReplayEventRecord],
    spans: &[GpuReplaySynapseSpanRecord],
    samples: &[u32],
) {
    d.write_sequence_len(events.len());
    for e in events {
        write_u32_seq(d, bytemuck::cast_slice(std::slice::from_ref(e)));
    }
    d.write_sequence_len(spans.len());
    for s in spans {
        write_u32_seq(d, s.words());
    }
    write_u32_seq(d, samples);
}

fn checkpoint_digest(p: &GpuBrainCheckpointParts) -> ContractResult<[u64; 4]> {
    let mut d = CanonicalDigestBuilder::new(CHECKPOINT_DIGEST_DOMAIN);
    d.write_u16(p.schema_version);
    d.write_u64(p.organism_id.raw());
    d.write_u64s(&p.phenotype_hash.0);
    d.write_u64(p.checkpoint_tick.raw());
    d.write_u8(p.active_activation_side);
    d.write_u64(p.logical_dispatch_generation);
    for b in [&p.activation_a_bits, &p.activation_b_bits, &p.neuron_homeostasis_bits] {
        write_u32_seq(&mut d, b);
    }
    d.write_u64(p.active_weight_generation);
    d.write_u8(p.active_weight_bank);
    for b in [&p.lifetime_bank_0_bits, &p.lifetime_bank_1_bits, &p.fast_bank_0_bits, &p.fast_bank_1_bits] {
        write_u32_seq(&mut d, b);
    }
    d.write_u64s(&[p.active_eligibility_generation, p.inactive_eligibility_generation]);
    d.write_u8(p.active_eligibility_bank);
    d.write_u64(p.learning_transaction_generation);
    for b in [
        &p.recurrent_eligibility_bank_0_bits,
        &p.recurrent_eligibility_bank_1_bits,
        &p.decoder_eligibility_bank_0_bits,
        &p.decoder_eligibility_bank_1_bits,
    ] {
        write_u32_seq(&mut d, b);
    }
    d.write_u64(p.replay_journal_generation);
    d.write_u32(p.replay_journal_cursor);
    d.write_u32(p.replay_journal_event_count);
    write_replay_journal_digest(&mut d, &p.replay_events, &p.replay_spans, &p.replay_samples);
    match p.last_learning_replay_key {
        Some(k) => {
            d.write_u8(1);
            d.write_u64(k.organism_id.raw());
            d.write_u64s(&k.phenotype_hash.0);
            d.write_u64(k.sequence_id.raw());
        }
        None => d.write_u8(0),
    }
    match p.pending_eligibility {
        Some(pend) => {
            d.write_u8(1);
            pend.write_canonical(&mut d);
        }
        None => d.write_u8(0),
    }
    Ok(d.finish256())
}

fn validate_float_bits(bits: &[u32]) -> ContractResult<()> {
    reject_if(bits.iter().any(|&b| b == 0x8000_0000 || !f32::from_bits(b).is_finite()), ContractError::NonFiniteFloat)
}

fn validate_float_values(values: &[f32]) -> ContractResult<()> {
    reject_if(values.iter().any(|v| !v.is_finite() || v.to_bits() == 0x8000_0000), ContractError::NonFiniteFloat)
}

fn exact_bits(words: &[u32], base: u32, range: &Range<u32>, count: usize) -> ContractResult<Vec<u32>> {
    Ok(local_slice(words, base, range)?.get(..count).ok_or(ERR_CGM)?.to_vec())
}

fn record_from_range<T: bytemuck::Pod + Copy>(words: &[u32], base: u32, range: &Range<u32>) -> ContractResult<T> {
    let slice = local_slice(words, base, range)?.get(..size_of::<T>() / 4).ok_or(ERR_CGM)?;
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(slice)))
}

fn records_from_range<T: bytemuck::Pod + Copy>(
    words: &[u32],
    base: u32,
    range: &Range<u32>,
    count: usize,
) -> ContractResult<Vec<T>> {
    let wc = count.checked_mul(size_of::<T>() / 4).ok_or(ERR_CGM)?;
    Ok(bytemuck::cast_slice(local_slice(words, base, range)?.get(..wc).ok_or(ERR_CGM)?).to_vec())
}

pub(crate) fn pending_parts_from_receipt(
    receipt: PendingEligibilityReceipt,
) -> ContractResult<PendingEligibilityCheckpoint> {
    receipt.identity().checkpoint.validated()
}

fn restored_pending_record(
    handle: GpuBrainHandle,
    pending: PendingEligibilityCheckpoint,
) -> ContractResult<(GpuPendingEligibilityRecord, PendingEligibilityReceipt)> {
    let mut record = GpuPendingEligibilityRecord::template(
        handle.slot(),
        handle.generation(),
        pending.active_activation_side,
        handle.phenotype_hash(),
        handle.organism_id(),
        pending.dispatch_generation,
        pending.originating_tick,
        pending.frame_digest,
        pending.active_eligibility_generation,
        pending.staging_eligibility_generation,
    )?;
    record.candidate_index_and_family = pack_candidate_index_and_family(pending.candidate_index, pending.action_family);
    record.action_id = pending.action_id.raw();
    record.candidate_feature_digest = split_u64x2(pending.candidate_feature_digest.0);
    let receipt = PendingEligibilityReceipt::from_gpu_record(
        record,
        handle.slot(),
        handle.organism_id(),
        handle.phenotype_hash(),
    )?
    .with_joint_selection(pending.joint_selection)?;
    Ok((record, receipt))
}

fn apply_resident_restored_state(
    resident: &mut ResidentBrainSlot,
    banks: ResidentLearningBanks,
    logical_dispatch_generation: u64,
    applied: AppliedCheckpointMutableState,
) {
    resident.banks = banks;
    resident.logical_dispatch_generation = logical_dispatch_generation;
    resident.learning_sequence_guard = applied.learning_sequence_guard;
    resident.pending_eligibility = applied.pending_receipt;
    resident.pending_eligibility_record = applied.pending_receipt.map(|_| applied.pending_record);
}

fn restore_receipt(
    handle: GpuBrainHandle,
    pending_eligibility: Option<PendingEligibilityReceipt>,
    banks: ResidentLearningBanks,
    checkpoint_digest: [u64; 4],
) -> GpuBrainRestoreReceipt {
    GpuBrainRestoreReceipt {
        handle,
        pending_eligibility,
        active_weight_generation: banks.active_weight_generation,
        active_weight_bank: banks.active_weight_bank,
        active_eligibility_generation: banks.active_eligibility_generation,
        active_eligibility_bank: banks.active_eligibility_bank,
        learning_transaction_generation: banks.transaction_generation,
        replay_journal_generation: banks.replay_journal_generation,
        replay_journal_cursor: banks.replay_journal_cursor,
        replay_journal_event_count: banks.replay_journal_event_count,
        checkpoint_digest,
    }
}

impl GpuClosedLoopBackend {
    pub fn compact_checkpoint_authority(
        &mut self,
        handle: GpuBrainHandle,
    ) -> ContractResult<GpuCompactCheckpointAuthorityV1> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let bucket = self.bucket_for_handle(handle)?;
        let r = bucket.slots[handle.slot() as usize].as_ref().ok_or(ERR_OWN)?;
        let side =
            bucket.pipelines.slot_active_side(handle.slot(), handle.generation()).map_err(map_gpu_contract_error)?;
        let pending = r.pending_eligibility.map(pending_parts_from_receipt).transpose()?;
        let b = r.banks;
        GpuCompactCheckpointAuthorityV1::try_new(
            side,
            r.logical_dispatch_generation,
            b.active_weight_generation,
            b.active_weight_bank,
            b.active_eligibility_generation,
            b.inactive_eligibility_generation,
            b.active_eligibility_bank,
            b.replay_journal_generation,
            b.replay_journal_cursor,
            b.replay_journal_event_count,
            b.transaction_generation,
            r.learning_sequence_guard.last_committed(),
            pending,
            r.v11.checkpoint(),
        )
    }

    pub fn validate_compact_checkpoint_authority(
        &mut self,
        handle: GpuBrainHandle,
        expected: &GpuCompactCheckpointAuthorityV1,
    ) -> ContractResult<()> {
        let current = self.compact_checkpoint_authority(handle)?;
        let r = self.resident(handle)?;
        reject_if(
            current != *expected || r.pending_eligibility.is_some() != r.pending_eligibility_record.is_some(),
            ERR_CGM,
        )
    }

    pub fn snapshot_brain(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint_tick: Tick,
    ) -> ContractResult<GpuBrainCheckpointSnapshot> {
        self.require_production()?;
        self.snapshot_brain_internal(handle, checkpoint_tick)
    }

    pub(crate) fn snapshot_brain_internal(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint_tick: Tick,
    ) -> ContractResult<GpuBrainCheckpointSnapshot> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let (brain_slot, ranges, meta) = {
            let bucket = self.bucket_for_handle(handle)?;
            let r = bucket.slots[handle.slot() as usize].as_ref().ok_or(ERR_OWN)?;
            let side = bucket
                .pipelines
                .slot_active_side(handle.slot(), handle.generation())
                .map_err(map_gpu_contract_error)?;
            (
                r.brain_slot.clone(),
                r.ranges.clone(),
                CheckpointExtractMeta {
                    organism_id: handle.organism_id(),
                    phenotype_hash: handle.phenotype_hash(),
                    slot: handle.slot(),
                    checkpoint_tick,
                    active_activation_side: side,
                    logical_dispatch_generation: r.logical_dispatch_generation,
                    last_learning_replay_key: r.learning_sequence_guard.last_committed(),
                    pending_eligibility: r.pending_eligibility,
                    pending_eligibility_record: r.pending_eligibility_record,
                    banks: r.banks,
                },
            )
        };
        let words = self.read_slot_mutable_words(handle, &ranges)?;
        extract_checkpoint_snapshot(&words, &brain_slot, &ranges, meta)
    }

    pub fn restore_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        request: GpuBrainRestoreRequest,
    ) -> ContractResult<GpuBrainRestoreReceipt> {
        self.restore_brain_direct(DirectRestoreInput {
            organism_id,
            phenotype,
            topology: DirectRestoreTopology::Fresh,
            request,
        })
    }

    pub fn restore_brain_with_live_topology(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        topology: GpuLiveTopologyCheckpointV1,
        request: GpuBrainRestoreRequest,
    ) -> ContractResult<GpuBrainRestoreReceipt> {
        self.restore_brain_direct(DirectRestoreInput {
            organism_id,
            phenotype,
            topology: DirectRestoreTopology::Live(Box::new(topology)),
            request,
        })
    }

    pub fn prepare_brains_restore_batch(
        &mut self,
        items: Vec<GpuBrainBatchRestoreItem>,
    ) -> ContractResult<PreparedGpuBrainsRestoreBatch> {
        let converted = items
            .into_iter()
            .map(|i| DirectRestoreInput {
                organism_id: i.organism_id,
                phenotype: i.phenotype,
                topology: i
                    .live_topology
                    .map_or(DirectRestoreTopology::Fresh, |t| DirectRestoreTopology::Live(Box::new(t))),
                request: i.request,
            })
            .collect();
        self.prepare_direct_restore_batch(converted)
    }

    pub fn commit_prepared_brains_restore_batch(
        &mut self,
        batch: PreparedGpuBrainsRestoreBatch,
    ) -> ContractResult<Vec<GpuBrainRestoreReceipt>> {
        self.require_production()?;
        self.ensure_ready()?;
        if let Some((_, error)) = batch.first_error {
            return Err(error);
        }
        bail_if!(
            batch.slots.len() != batch.requested_count
                || batch.backend_instance_id != self.backend_instance_id
                || batch.expected_admission_generation != self.admission.allocation_generation,
            ERR_OWN
        );
        if batch.slots.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "hot-weight-workbench")]
        if !batch.new_chunks.is_empty() {
            self.ensure_workbench_chunk_growth(batch.max_transient_peak_physical_bytes)?;
        }
        let batch_len_u64 = u64::try_from(batch.slots.len()).map_err(|_| ERR_UNAVAIL)?;
        self.admission.allocation_generation.checked_add(batch_len_u64).ok_or(ERR_UNAVAIL)?;

        let mut batch_organisms = BTreeSet::new();
        let mut existing_pops: BTreeMap<(u16, usize), usize> = BTreeMap::new();
        let mut sim_watermarks = self.slot_generation_watermarks.clone();
        let mut new_chunks_by_class: BTreeMap<u16, usize> = BTreeMap::new();
        for s in &batch.slots {
            let org = s.handle.organism_id().0;
            bail_if!(self.organisms.contains_key(&org) || !batch_organisms.insert(org), ERR_OWN);
            let cr = s.placement.class_raw;
            let existing = self.class_buckets.get(&cr).map_or(0, |p| p.chunks.len());
            if let Some(ni) = s.placement.allocates_new_chunk {
                let chunk = batch.new_chunks.get(ni).ok_or(ERR_UNAVAIL)?;
                let added = new_chunks_by_class.entry(cr).or_insert(0);
                bail_if!(chunk.class_raw != cr || chunk.chunk_index != existing + *added, ERR_OWN);
                *added += 1;
            }
            if s.placement.new_chunk_index.is_none() {
                let bucket = self.bucket(cr, s.placement.chunk_index).ok_or(ERR_OWN)?;
                let popped = existing_pops.entry((cr, s.placement.chunk_index)).or_insert(0);
                let idx_from_end = popped.checked_add(1).ok_or(ERR_OWN)?;
                bail_if!(
                    bucket.free_slots.len() < idx_from_end
                        || bucket.free_slots[bucket.free_slots.len() - idx_from_end] != s.placement.slot
                        || bucket.slots.get(s.placement.slot as usize).is_none_or(Option::is_some),
                    ERR_OWN
                );
                *popped = idx_from_end;
            }
            let exp_gen =
                sim_watermarks.get(&(cr, s.placement.slot)).copied().unwrap_or(0).checked_add(1).ok_or(ERR_UNAVAIL)?;
            bail_if!(exp_gen != s.placement.generation || s.handle.generation() != exp_gen, ERR_OWN);
            sim_watermarks.insert((cr, s.placement.slot), exp_gen);
        }

        let mut allocated = Vec::with_capacity(batch.new_chunks.len());
        for chunk in batch.new_chunks {
            let mut b = ClassBucketRuntime::from_plan(&self.device, Arc::clone(&self.kernels), chunk.plan)
                .map_err(map_gpu_contract_error)?;
            b.generations = chunk.initial_generations;
            b.retired = chunk.initial_retired;
            b.free_slots = chunk.initial_free_slots;
            allocated.push(Some((chunk.class_raw, chunk.chunk_index, b)));
        }
        fn target_bucket<'a>(
            buckets: &'a BTreeMap<u16, crate::ClassBucketPool>,
            alloc: &'a [Option<(u16, usize, ClassBucketRuntime)>],
            slot: &PreparedDirectRestoreSlot,
        ) -> ContractResult<&'a ClassBucketRuntime> {
            match slot.placement.new_chunk_index {
                Some(ni) => Ok(&alloc.get(ni).and_then(Option::as_ref).ok_or(ERR_UNAVAIL)?.2),
                None => buckets
                    .get(&slot.placement.class_raw)
                    .and_then(|pool| pool.chunks.get(slot.placement.chunk_index))
                    .ok_or(ERR_OWN),
            }
        }
        for s in &batch.slots {
            let b = target_bucket(&self.class_buckets, &allocated, s)?;
            b.pipelines
                .ensure_restore_slot_active_side_ready(s.handle.generation(), s.active_activation_side)
                .map_err(map_gpu_contract_error)?;
            b.buffers.validate_v11_topology_upload(&s.upload).map_err(map_gpu_contract_error)?;
        }
        for s in &batch.slots {
            target_bucket(&self.class_buckets, &allocated, s)?
                .buffers
                .write_v11_topology_upload(&self.queue, &s.upload)
                .map_err(map_gpu_contract_error)?;
        }
        self.submit_empty_and_wait()?;

        let mut receipts = Vec::with_capacity(batch.slots.len());
        for s in batch.slots {
            if let Some(ni) = s.placement.allocates_new_chunk {
                let Some((cr, exp_ci, b)) = allocated.get_mut(ni).and_then(Option::take) else {
                    return self.fail_device_lost();
                };
                let pool = self.class_buckets.entry(cr).or_default();
                if pool.chunks.len() != exp_ci {
                    return self.fail_device_lost();
                }
                pool.chunks.push(b);
            }
            let (handle, cr, ci, si, generation) =
                (s.handle, s.placement.class_raw, s.placement.chunk_index, s.handle.slot(), s.handle.generation());
            let next_dispatch_gen = self.next_dispatch_generation.max(s.applied.next_dispatch_generation_min);
            let pending_eligibility = s.applied.pending_receipt;
            {
                let Some(bucket) = self.bucket_mut(cr, ci) else {
                    return self.fail_device_lost();
                };
                if bucket.free_slots.pop() != Some(si)
                    || bucket.slots.get(si as usize).is_none_or(Option::is_some)
                    || bucket.pipelines.restore_slot_active_side(si, generation, s.active_activation_side).is_err()
                {
                    return self.fail_device_lost();
                }
                bucket.generations[si as usize] = generation;
                let mut resident =
                    ResidentBrainSlot::fresh(handle, s.phenotype, &s.upload, s.v11, s.logical_dispatch_generation);
                apply_resident_restored_state(&mut resident, s.banks, s.logical_dispatch_generation, s.applied);
                bucket.slots[si as usize] = Some(resident);
            }
            self.slot_generation_watermarks.insert((cr, si), generation);
            self.organisms.insert(handle.organism_id().0, handle);
            self.next_dispatch_generation = next_dispatch_gen;
            if self
                .commit_admission_event(s.placement.event_kind, handle, s.placement.transient_peak_physical_bytes)
                .is_err()
            {
                return self.fail_device_lost();
            }
            receipts.push(restore_receipt(handle, pending_eligibility, s.banks, s.checkpoint_digest));
        }
        Ok(receipts)
    }

    fn restore_brain_direct(&mut self, item: DirectRestoreInput) -> ContractResult<GpuBrainRestoreReceipt> {
        let prepared = self.prepare_direct_restore_batch(vec![item])?;
        bail_if!(prepared.has_error(), prepared.into_first_error().ok_or(ERR_UNAVAIL)?.1);
        self.commit_prepared_brains_restore_batch(prepared)?.pop().ok_or(ERR_UNAVAIL)
    }

    fn prepare_direct_restore_batch(
        &mut self,
        items: Vec<DirectRestoreInput>,
    ) -> ContractResult<PreparedGpuBrainsRestoreBatch> {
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
        let mut planned_orgs = BTreeSet::new();
        let mut planned_slots = Vec::with_capacity(requested_count);
        let mut plan_error = None;
        for (index, item) in items.into_iter().enumerate() {
            let planned = (|| -> ContractResult<PlannedDirectRestoreSlot> {
                let DirectRestoreInput { organism_id, phenotype, topology, request } = item;
                let snapshot = request.into_snapshot();
                let checkpoint_digest = snapshot.canonical_digest();
                let parts = snapshot.into_parts();
                bail_if!(
                    organism_id != parts.organism_id
                        || phenotype.phenotype_hash() != parts.phenotype_hash
                        || phenotype.neuron_count() as usize != parts.activation_a_bits.len(),
                    ERR_OWN
                );
                if let DirectRestoreTopology::Live(ref live) = topology {
                    bail_if!(
                        live.neuron_count != phenotype.neuron_count()
                            || live.phenotype_hash != phenotype.phenotype_hash(),
                        ERR_OWN
                    );
                    live.validate_for_capacity(&BrainCapacityClass::production_for_id(phenotype.brain_class_id())?)?;
                }
                organism_id.validate().map_err(|_| ERR_OWN)?;
                bail_if!(self.organisms.contains_key(&organism_id.0) || planned_orgs.contains(&organism_id.0), ERR_OWN);
                let class_id = phenotype.brain_class_id();
                let capacity = validate_phenotype_for_insert(&phenotype, &self.runtime_budget)?;
                let placement = planner.plan_next_slot(capacity, |peak| {
                    #[cfg(feature = "hot-weight-workbench")]
                    self.ensure_workbench_chunk_growth(peak)?;
                    #[cfg(not(feature = "hot-weight-workbench"))]
                    let _ = peak;
                    Ok(())
                })?;
                planned_orgs.insert(organism_id.0);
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
                Err(err) => {
                    plan_error = Some((index, err));
                    break;
                }
            }
        }
        let existing_plans: BTreeMap<(u16, usize), &GpuFixedClassArenaPlan> = self
            .class_buckets
            .iter()
            .flat_map(|(&cr, pool)| pool.chunks.iter().enumerate().map(move |(ci, b)| ((cr, ci), &b.plan)))
            .collect();
        let mut new_chunks = planner.new_chunks;
        let built = build_direct_restore_slots_parallel(planned_slots, &existing_plans, &new_chunks);
        let mut ready_slots = Vec::with_capacity(built.len());
        let mut first_error = None;
        for (i, out) in built.into_iter().enumerate() {
            match out {
                Some(Ok(s)) => ready_slots.push(s),
                Some(Err(e)) => {
                    first_error = Some((i, e));
                    break;
                }
                None => unreachable!("parallel direct restore builder exited before completing earlier slot"),
            }
        }
        for (i, s) in ready_slots.iter().enumerate() {
            let side_ready = if s.placement.new_chunk_index.is_none() {
                self.bucket(s.placement.class_raw, s.placement.chunk_index).ok_or(ERR_OWN).and_then(|b| {
                    b.pipelines
                        .ensure_restore_slot_active_side_ready(s.handle.generation(), s.active_activation_side)
                        .map_err(map_gpu_contract_error)
                })
            } else if s.handle.generation() == 0 || s.active_activation_side > 1 {
                Err(ContractError::InvalidPerceptionFrame)
            } else {
                Ok(())
            };
            if let Err(err) = side_ready {
                ready_slots.truncate(i);
                first_error = Some((i, err));
                break;
            }
        }
        if first_error.is_none() {
            first_error = plan_error;
        }
        let used = ready_slots.iter().filter_map(|s| s.placement.allocates_new_chunk).max().map_or(0, |m| m + 1);
        new_chunks.truncate(used);
        #[cfg(feature = "hot-weight-workbench")]
        let max_transient_peak_physical_bytes = ready_slots
            .iter()
            .map(|s| s.placement.transient_peak_physical_bytes)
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
    ) -> ContractResult<GpuBrainRestoreReceipt> {
        let (brain_slot, ranges, init_state) = {
            let r = self.resident(handle)?;
            let words = self.read_slot_mutable_words(handle, &r.ranges)?;
            let state = record_from_range::<GpuSlotLearningStateRecord>(
                &words,
                r.ranges.mutable_state_words.start,
                &r.ranges.layout.learning_state_words,
            )?;
            (r.brain_slot.clone(), r.ranges.clone(), state)
        };
        let (applied, state, speech_words) = prepare_checkpoint_mutable_state(handle, &brain_slot, init_state, &parts)?;
        let buffer = self.bucket_for_handle(handle)?.buffers.neural_buffers()[6];
        for (range, words) in
            checkpoint_mutable_writes(&ranges.layout, &parts, &speech_words, &state, &applied.pending_record)
        {
            write_exact_prefix(&self.queue, buffer, range, words)?;
        }
        self.submit_empty_and_wait()?;
        let next_dispatch = self.next_dispatch_generation.max(applied.next_dispatch_generation_min);
        let pending_eligibility = applied.pending_receipt;
        let banks = ResidentLearningBanks::from_parts(&parts);
        {
            let bucket = self.bucket_for_handle_mut(handle)?;
            bucket
                .pipelines
                .restore_slot_active_side(handle.slot(), handle.generation(), parts.active_activation_side)
                .map_err(map_gpu_contract_error)?;
            let r = bucket.slots[handle.slot() as usize].as_mut().ok_or(ERR_OWN)?;
            apply_resident_restored_state(r, banks, parts.logical_dispatch_generation, applied);
        }
        self.next_dispatch_generation = next_dispatch;
        Ok(restore_receipt(handle, pending_eligibility, banks, checkpoint_digest))
    }

    pub fn snapshot_completed_sleep_staging(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        staged: &ConsolidationStagedOutput,
    ) -> ContractResult<GpuCompletedSleepStagingParts> {
        self.require_production()?;
        self.ensure_ready()?;
        request.validate_contract()?;
        let job = self.sleep_jobs.get(&staged.job_id.raw()).cloned().ok_or(ERR_CGM)?;
        bail_if!(
            job.handle != handle
                || job.request != *request
                || job.receipt.staged != *staged
                || job.replay.canonical_digest != request.replay_digest,
            ERR_CGM
        );
        let snap = self.sleep_slot_snapshot(handle)?;
        staged.validate_against(
            request,
            snap.sleep_plan.eligibility_reset_policy_raw(),
            snap.sleep_plan.replay_consume_policy_raw(),
        )?;
        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let base = snap.ranges.mutable_state_words.start;
        let state: GpuSlotLearningStateRecord =
            record_from_range(&words, base, &snap.ranges.layout.learning_state_words)?;
        let completion: GpuSleepCompletionRecord =
            record_from_absolute_start(&words, base, snap.ranges.layout.diagnostic_words.start)?;
        bail_if!(
            state.active_weight_bank != u32::from(snap.banks.active_weight_bank)
                || join_u64(state.active_weight_generation_lo, state.active_weight_generation_hi)
                    != snap.banks.active_weight_generation
                || state.replay_event_capacity != request.max_replay_events
                || state.replay_sample_capacity != request.max_replay_eligibility_samples,
            ERR_CGM
        );
        validate_sleep_completion_record(
            &completion,
            handle.slot(),
            handle.generation(),
            request,
            staged,
            state.replay_span_count,
        )?;
        let syn = snap.brain_slot.record().synapse_count as usize;
        let rec = snap.brain_slot.record().recurrent_synapse_count as usize;
        let dec = syn.checked_sub(rec).ok_or(ERR_CGM)?;
        let ecap = state.replay_event_capacity as usize;
        let replay_spans = records_from_range::<GpuReplaySynapseSpanRecord>(
            &words,
            base,
            &snap.ranges.layout.replay_span_words,
            state.replay_span_count as usize,
        )?
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let start = i.checked_mul(ecap).and_then(|v| u32::try_from(v).ok()).ok_or(ERR_CGM)?;
            bail_if!(s.sample_start != start || s.reserved != 0, ERR_CGM);
            Ok(GpuReplaySynapseSpanRecord { sample_count: 0, reserved: 0, ..s })
        })
        .collect::<Result<Vec<_>, _>>()?;
        let l = &snap.ranges.layout;
        build_completed_sleep_staging(
            handle,
            request,
            staged,
            exact_bits(&words, base, &l.lifetime_weight_words, syn)?,
            exact_bits(&words, base, &l.lifetime_weight_bank_1_words, syn)?,
            exact_bits(&words, base, &l.fast_weight_words, syn)?,
            exact_bits(&words, base, &l.fast_weight_bank_1_words, syn)?,
            rec,
            dec,
            ecap,
            state.replay_sample_capacity as usize,
            replay_spans,
            job.restored_staging_digest,
        )
    }

    fn next_sleep_job_id_after_restore(
        &self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        job_id: crate::GpuSleepJobId,
    ) -> ContractResult<u64> {
        bail_if!(
            self.sleep_jobs.contains_key(&job_id.raw())
                || self.restored_sleep_submissions.contains_key(&job_id.raw())
                || self.sleep_jobs.values().any(|j| j.handle == handle)
                || self.restored_sleep_submissions.values().any(|(o, _)| *o == handle)
                || self.committed_sleep.contains_key(&sleep_commit_key(handle, request.cycle_id)),
            ERR_CGM
        );
        Ok(self.next_sleep_job_id.max(job_id.raw().checked_add(1).ok_or(ERR_CGM)?))
    }

    pub fn restore_submitted_sleep_job(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        job_id: crate::GpuSleepJobId,
    ) -> ContractResult<()> {
        self.require_production()?;
        self.ensure_ready()?;
        request.validate_contract()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        bail_if!(
            request.phenotype_hash != handle.phenotype_hash()
                || request.input_generation != snap.banks.active_weight_generation,
            ERR_CGM
        );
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
    ) -> ContractResult<GpuSleepStagingReceipt> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        request.validate_contract()?;
        parts.validate()?;
        let next_sleep_job_id = self.next_sleep_job_id_after_restore(handle, request, staged.job_id)?;
        let snap = self.sleep_slot_snapshot(handle)?;
        staged.validate_against(
            request,
            snap.sleep_plan.eligibility_reset_policy_raw(),
            snap.sleep_plan.replay_consume_policy_raw(),
        )?;
        replay.validate_contract(
            request.max_replay_events,
            request.max_replay_eligibility_samples,
            snap.brain_slot.record().synapse_count,
        )?;
        bail_if!(
            replay.canonical_digest != request.replay_digest
                || self.build_sleep_replay_batch(handle)? != *replay
                || self.prepare_sleep_consolidation(
                    handle,
                    ConsolidationIntent { cycle_id: request.cycle_id },
                    replay
                )? != *request,
            ERR_CGM
        );
        let restored_staging_digest = parts.canonical_digest();
        let parts = parts.into_parts();
        let syn = snap.brain_slot.record().synapse_count as usize;
        let rec = snap.brain_slot.record().recurrent_synapse_count as usize;
        let dec = syn.checked_sub(rec).ok_or(ERR_CGM)?;
        validate_completed_staging_against(handle, request, staged, &parts, syn, rec, dec)?;
        let before = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let base = snap.ranges.mutable_state_words.start;
        let l = &snap.ranges.layout;
        let state: GpuSlotLearningStateRecord = record_from_range(&before, base, &l.learning_state_words)?;
        let bank_pair = |bank: u8| {
            if bank == 0 {
                (&l.lifetime_weight_words, &l.fast_weight_words, &parts.lifetime_bank_0_bits, &parts.fast_bank_0_bits)
            } else {
                (
                    &l.lifetime_weight_bank_1_words,
                    &l.fast_weight_bank_1_words,
                    &parts.lifetime_bank_1_bits,
                    &parts.fast_bank_1_bits,
                )
            }
        };
        let (cur_lt_r, cur_fa_r, saved_lt, saved_fa) = bank_pair(snap.banks.active_weight_bank);
        bail_if!(
            exact_bits(&before, base, cur_lt_r, syn)? != *saved_lt
                || exact_bits(&before, base, cur_fa_r, syn)? != *saved_fa,
            ERR_CGM
        );
        let buffer = self.bucket_for_handle(handle)?.buffers.neural_buffers()[6];
        let (out_lt_r, out_fa_r, out_lt, out_fa) = bank_pair(staged.output_weight_bank);
        write_exact_prefix(&self.queue, buffer, out_lt_r, out_lt)?;
        write_exact_prefix(&self.queue, buffer, out_fa_r, out_fa)?;
        let completion = GpuSleepCompletionRecord {
            schema_version: 1,
            slot: handle.slot(),
            slot_generation: handle.generation(),
            status: 1,
            input_generation: split_u64(request.input_generation),
            output_generation: split_u64(staged.output_generation),
            output_weight_bank: u32::from(staged.output_weight_bank),
            replay_span_count: replay.synapse_spans.len() as u32,
            promoted_fast_l1_q12: diagnostic_q12(staged.promoted_fast_l1())?,
            replay_induced_fast_l1_q12: diagnostic_q12(staged.replay_induced_fast_l1())?,
            job_id: split_u64(staged.job_id.raw()),
            reserved: [0; 2],
        };
        write_words_at_offset(
            &self.queue,
            buffer,
            l.diagnostic_words.start,
            snap.ranges.mutable_state_words.end,
            bytemuck::cast_slice(std::slice::from_ref(&completion)),
        )?;
        let (header, payload_words) = build_sleep_upload(handle, &snap, request, replay, staged.job_id)?;
        let reset_word_count = reset_word_count(&snap, &state)?;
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
        self.submit_empty_and_wait()?;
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
    syn: usize,
    rec: usize,
    dec: usize,
) -> ContractResult<()> {
    validate_completed_staging_parts(parts)?;
    bail_if!(
        request.phenotype_hash != handle.phenotype_hash()
            || (
                parts.output_weight_generation,
                parts.output_weight_bank,
                parts.eligibility_reset_generation,
                parts.output_eligibility_bank,
                parts.replay_journal_generation,
                parts.replay_journal_cursor,
                parts.replay_journal_event_count,
            ) != (
                staged.output_generation,
                staged.output_weight_bank,
                staged.eligibility_reset_generation,
                staged.output_eligibility_bank,
                staged.replay_journal_generation,
                staged.replay_journal_cursor,
                staged.replay_journal_event_count,
            )
            || parts.lifetime_bank_0_bits.len() != syn
            || parts.recurrent_eligibility_bank_0_bits.len() != rec
            || parts.decoder_eligibility_bank_0_bits.len() != dec
            || parts.replay_events.len() != request.max_replay_events as usize
            || parts.replay_samples.len() != request.max_replay_eligibility_samples as usize,
        ERR_CGM
    );
    let (lt, fa) = if staged.output_weight_bank == 0 {
        (f32_from_bits(&parts.lifetime_bank_0_bits)?, f32_from_bits(&parts.fast_bank_0_bits)?)
    } else {
        (f32_from_bits(&parts.lifetime_bank_1_bits)?, f32_from_bits(&parts.fast_bank_1_bits)?)
    };
    let output_digest = compute_gpu_sleep_output_weight_digest(
        handle.phenotype_hash(),
        handle.class_id(),
        staged.output_generation,
        staged.output_weight_bank,
        lt,
        fa,
    )?;
    let elig_digest = eligibility_reset_digest(
        staged.eligibility_reset_generation,
        staged.output_eligibility_bank,
        &parts.recurrent_eligibility_bank_0_bits,
        rec,
        &parts.recurrent_eligibility_bank_1_bits,
        rec,
        &parts.decoder_eligibility_bank_0_bits,
        dec,
        &parts.decoder_eligibility_bank_1_bits,
        dec,
    )?;
    let replay_digest = replay_reset_digest(
        staged.replay_journal_generation,
        staged.replay_journal_cursor,
        staged.replay_journal_event_count,
        request.max_replay_events,
        request.max_replay_eligibility_samples,
        bytemuck::cast_slice(&parts.replay_events),
        &parts.replay_samples,
        &parts.replay_spans,
    )?;
    reject_if(
        (output_digest, elig_digest, replay_digest)
            != (staged.output_digest, staged.eligibility_output_digest, staged.replay_journal_output_digest),
        ERR_CGM,
    )
}

fn f32_from_bits(bits: &[u32]) -> ContractResult<&[f32]> {
    validate_float_bits(bits)?;
    Ok(bytemuck::cast_slice(bits))
}

fn diagnostic_q12(v: f32) -> ContractResult<u32> {
    bail_if!(!v.is_finite() || v.is_sign_negative() || v > u32::MAX as f32 / SLEEP_DIAGNOSTIC_Q12, ERR_CGM);
    Ok((v * SLEEP_DIAGNOSTIC_Q12).round() as u32)
}

fn build_direct_restore_slots_parallel(
    planned: Vec<PlannedDirectRestoreSlot>,
    existing_plans: &BTreeMap<(u16, usize), &GpuFixedClassArenaPlan>,
    new_chunks: &[PlannedNewChunk],
) -> Vec<Option<Result<PreparedDirectRestoreSlot, ContractError>>> {
    let build_one = |slot: PlannedDirectRestoreSlot| -> ContractResult<PreparedDirectRestoreSlot> {
        let plan = match slot.placement.new_chunk_index {
            Some(ni) => &new_chunks.get(ni).ok_or(ERR_UNAVAIL)?.plan,
            None => *existing_plans.get(&(slot.placement.class_raw, slot.placement.chunk_index)).ok_or(ERR_OWN)?,
        };
        build_direct_restore_slot(slot, plan)
    };
    let count = planned.len();
    let workers = std::thread::available_parallelism().map(usize::from).unwrap_or(1).min(8).min(count);
    if count <= 1 || workers <= 1 {
        let mut out = Vec::with_capacity(count);
        for s in planned {
            let res = build_one(s);
            let is_err = res.is_err();
            out.push(Some(res));
            if is_err {
                out.resize_with(count, || None);
                break;
            }
        }
        return out;
    }
    let inputs: Vec<_> = planned.into_iter().map(|s| Mutex::new(Some(s))).collect();
    let outputs: Vec<Mutex<Option<Result<PreparedDirectRestoreSlot, ContractError>>>> =
        (0..count).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let earliest_err = AtomicUsize::new(usize::MAX);
    let run = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= count || i >= earliest_err.load(Ordering::Acquire) {
            break;
        }
        let input = inputs[i].lock().expect("restore input mutex poisoned").take().expect("slot claimed once");
        let res = build_one(input);
        let is_err = res.is_err();
        *outputs[i].lock().expect("restore output mutex poisoned") = Some(res);
        if is_err {
            earliest_err.fetch_min(i, Ordering::Release);
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..workers - 1 {
            scope.spawn(run);
        }
        run();
    });
    outputs.into_iter().map(|s| s.into_inner().expect("restore output mutex poisoned")).collect()
}

fn build_direct_restore_slot(
    slot: PlannedDirectRestoreSlot,
    plan: &GpuFixedClassArenaPlan,
) -> ContractResult<PreparedDirectRestoreSlot> {
    let PlannedDirectRestoreSlot { placement, handle, phenotype, topology, parts, checkpoint_digest } = slot;
    let (v11, expected_live, restore_kv) = match topology {
        DirectRestoreTopology::Fresh => (GpuV11CausalState::for_phenotype(&phenotype)?, None, false),
        DirectRestoreTopology::Live(live) => {
            (GpuV11CausalState::restore(live.v11_checkpoint.clone())?, Some(live), true)
        }
    };
    let mut upload = apply_v11_state(
        plan.prepare_slot_upload(placement.slot, placement.generation, &phenotype).map_err(map_gpu_contract_error)?,
        &v11,
    )
    .map_err(map_gpu_contract_error)?;
    if let Some(live) = &expected_live {
        bail_if!(
            !upload
                .matches_live_topology_checkpoint(phenotype.phenotype_hash(), &v11.checkpoint(), live)
                .map_err(map_gpu_contract_error)?,
            ContractError::InvalidSparseProjectionSchema
        );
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
        banks: ResidentLearningBanks::from_parts(&parts),
        checkpoint_digest,
    })
}

fn prepare_checkpoint_mutable_state(
    handle: GpuBrainHandle,
    brain_slot: &GpuBrainSlot,
    mut state: GpuSlotLearningStateRecord,
    parts: &GpuBrainCheckpointParts,
) -> ContractResult<(AppliedCheckpointMutableState, GpuSlotLearningStateRecord, [u32; 4])> {
    let (n, rec, syn) = (
        brain_slot.record().neuron_count as usize,
        brain_slot.record().recurrent_synapse_count as usize,
        brain_slot.record().synapse_count as usize,
    );
    let dec = syn.checked_sub(rec).ok_or(ERR_CGM)?;
    bail_if!(
        parts.activation_a_bits.len() != n
            || parts.neuron_homeostasis_bits.len() != n * 2
            || parts.lifetime_bank_0_bits.len() != syn
            || parts.recurrent_eligibility_bank_0_bits.len() != rec
            || parts.decoder_eligibility_bank_0_bits.len() != dec
            || parts.replay_events.len() != state.replay_event_capacity as usize
            || parts.replay_spans.len() != state.replay_span_count as usize
            || parts.replay_samples.len() != state.replay_sample_capacity as usize,
        ERR_CGM
    );
    let (pending_record, pending_receipt) = match parts.pending_eligibility {
        Some(p) => {
            let (rec, rcp) = restored_pending_record(handle, p)?;
            (rec, Some(rcp))
        }
        None => (GpuPendingEligibilityRecord::zeroed(), None),
    };
    let joint = pending_receipt
        .and_then(|r| r.identity().joint_selection())
        .map(|j| crate::pack_joint_motor_candidates(j.candidate_slots()))
        .unwrap_or([0; 2]);
    let speech_words = [0, 0, joint[0], joint[1]];
    let learning_sequence_guard = LearningSequenceGuard::restore_validated(
        handle.organism_id(),
        handle.phenotype_hash(),
        parts.last_learning_replay_key,
    )?;
    let next_dispatch_generation_min = parts.logical_dispatch_generation.checked_add(1).ok_or(ERR_CGM)?;
    state.pending_valid = u32::from(pending_receipt.is_some());
    ResidentLearningBanks::from_parts(parts).write_to_record(&mut state);
    Ok((
        AppliedCheckpointMutableState {
            pending_receipt,
            pending_record,
            learning_sequence_guard,
            next_dispatch_generation_min,
        },
        state,
        speech_words,
    ))
}

fn checkpoint_mutable_writes<'a>(
    l: &'a GpuSlotWordRanges,
    p: &'a GpuBrainCheckpointParts,
    speech: &'a [u32; 4],
    state: &'a GpuSlotLearningStateRecord,
    pending: &'a GpuPendingEligibilityRecord,
) -> [(&'a Range<u32>, &'a [u32]); 17] {
    [
        (&l.activation_a_words, &p.activation_a_bits),
        (&l.activation_b_words, &p.activation_b_bits),
        (&l.homeostasis_words, &p.neuron_homeostasis_bits),
        (&l.lifetime_weight_words, &p.lifetime_bank_0_bits),
        (&l.lifetime_weight_bank_1_words, &p.lifetime_bank_1_bits),
        (&l.fast_weight_words, &p.fast_bank_0_bits),
        (&l.fast_weight_bank_1_words, &p.fast_bank_1_bits),
        (&l.recurrent_eligibility_words, &p.recurrent_eligibility_bank_0_bits),
        (&l.recurrent_eligibility_bank_1_words, &p.recurrent_eligibility_bank_1_bits),
        (&l.decoder_eligibility_words, &p.decoder_eligibility_bank_0_bits),
        (&l.decoder_eligibility_bank_1_words, &p.decoder_eligibility_bank_1_bits),
        (&l.replay_event_words, bytemuck::cast_slice(&p.replay_events)),
        (&l.replay_span_words, bytemuck::cast_slice(&p.replay_spans)),
        (&l.replay_sample_words, &p.replay_samples),
        (&l.speech_payload_words, speech.as_slice()),
        (&l.learning_state_words, state.words()),
        (&l.pending_eligibility_words, pending.words()),
    ]
}

fn apply_checkpoint_parts_to_upload(
    handle: GpuBrainHandle,
    upload: &mut GpuFixedSlotUpload,
    parts: &GpuBrainCheckpointParts,
) -> ContractResult<AppliedCheckpointMutableState> {
    let brain_slot = upload.brain_slot().clone();
    let ranges = upload.ranges().clone();
    let base = ranges.mutable_state_words.start;
    let init_state: GpuSlotLearningStateRecord =
        record_from_range(upload.mutable_state_words_slice(), base, &ranges.layout.learning_state_words)?;
    let (applied, state, speech_words) = prepare_checkpoint_mutable_state(handle, &brain_slot, init_state, parts)?;
    let mutable_words = upload.mutable_state_words_mut();
    for (range, words) in
        checkpoint_mutable_writes(&ranges.layout, parts, &speech_words, &state, &applied.pending_record)
    {
        let cap = range.end.checked_sub(range.start).and_then(|v| usize::try_from(v).ok()).ok_or(ERR_CGM)?;
        bail_if!(words.is_empty() || words.len() > cap, ERR_CGM);
        let s = range.start.checked_sub(base).and_then(|v| usize::try_from(v).ok()).ok_or(ERR_CGM)?;
        mutable_words.get_mut(s..s.checked_add(words.len()).ok_or(ERR_CGM)?).ok_or(ERR_CGM)?.copy_from_slice(words);
    }
    Ok(applied)
}

fn write_exact_prefix(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    range: &Range<u32>,
    words: &[u32],
) -> ContractResult<()> {
    let cap = range.end.checked_sub(range.start).and_then(|v| usize::try_from(v).ok()).ok_or(ERR_CGM)?;
    bail_if!(words.is_empty() || words.len() > cap, ERR_CGM);
    queue.write_buffer(buffer, u64::from(range.start) * 4, bytemuck::cast_slice(words));
    Ok(())
}

fn write_words_at_offset(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    start: u32,
    heap_end: u32,
    words: &[u32],
) -> ContractResult<()> {
    let wc = u32::try_from(words.len()).map_err(|_| ERR_CGM)?;
    bail_if!(words.is_empty() || start.checked_add(wc).is_none_or(|end| end > heap_end), ERR_CGM);
    queue.write_buffer(buffer, u64::from(start) * 4, bytemuck::cast_slice(words));
    Ok(())
}

fn validate_pending_joint_payload(
    receipt: PendingEligibilityReceipt,
    words: &[u32],
    base: u32,
    range: &Range<u32>,
) -> ContractResult<()> {
    let packed = local_slice(words, base, range)?.get(2..4).ok_or(LearningEvidenceMismatch)?;
    let bad = match receipt.identity().joint_selection() {
        Some(joint) => packed != crate::pack_joint_motor_candidates(joint.candidate_slots()),
        None => packed[1] & 0xffff_0000 == crate::GPU_JOINT_SELECTION_V1_MARKER,
    };
    reject_if(bad, LearningEvidenceMismatch)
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
            sequence_id: split_u64(sequence),
            originating_tick: split_u64(tick),
            frame_digest: [1; 8],
            candidate_feature_digest: [1; 4],
            action_id: 1,
            family: u32::from(CandidateActionFamily::Idle.raw()),
            ..GpuReplayEventRecord::zeroed()
        }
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
                assert_eq!(GpuBrainCheckpointSnapshot::try_from_parts(parts), Err(LearningEvidenceMismatch));
            }
        }
        let mut parts = clock_checkpoint();
        let tick = (1_u64 << 32) + 900;
        parts.checkpoint_tick = Tick::new(tick + 1);
        parts.replay_events[0] = replay_event(1, tick);
        parts.replay_journal_cursor = 1;
        parts.replay_journal_event_count = 1;
        parts.replay_spans[0].sample_count = 1;
        parts.recurrent_eligibility_bank_0_bits[0] = 0.5_f32.to_bits();
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(parts).unwrap();
        let digest = snapshot.canonical_digest();
        let mut restored = snapshot.into_parts();
        assert_eq!(join_pair(restored.replay_events[0].originating_tick), tick);
        assert_eq!(GpuBrainCheckpointSnapshot::try_from_parts(restored.clone()).unwrap().canonical_digest(), digest);
        restored.replay_events[0].originating_tick = split_u64(tick - 1);
        assert_ne!(GpuBrainCheckpointSnapshot::try_from_parts(restored).unwrap().canonical_digest(), digest);
    }

    #[test]
    fn direct_cpu_checkpoint_apply_matches_mutable_layout_and_preserves_extension_and_kv() {
        let capacity = BrainCapacityClass::n2048();
        let genome = alife_core::BrainGenome::scaffold(811, capacity.id());
        let dev =
            alife_core::DevelopmentState::new(genome.id, Tick::ZERO, alife_core::NormalizedScalar::new(0.35).unwrap());
        let phenotype = alife_core::PhenotypeCompiler::compile(
            &genome,
            &capacity,
            &dev,
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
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
        let ext_before = local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.extension_words)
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
        let state: GpuSlotLearningStateRecord =
            record_from_range(upload.mutable_state_words_slice(), base, &upload.ranges().layout.learning_state_words)
                .unwrap();
        let (n, syn, rec) = (
            upload.brain_slot().record().neuron_count as usize,
            upload.brain_slot().record().synapse_count as usize,
            upload.brain_slot().record().recurrent_synapse_count as usize,
        );
        let (dec, ecap) = (syn - rec, state.replay_event_capacity as usize);
        let mut replay_spans = records_from_range::<GpuReplaySynapseSpanRecord>(
            upload.mutable_state_words_slice(),
            base,
            &upload.ranges().layout.replay_span_words,
            state.replay_span_count as usize,
        )
        .unwrap();
        let mut replay_events = vec![GpuReplayEventRecord::zeroed(); ecap];
        replay_events[0] = replay_event(7, 99);
        for s in &mut replay_spans {
            s.sample_count = 1;
        }
        let replay_samples = (0..state.replay_sample_capacity as usize)
            .map(|i| {
                let pe = u16::try_from(i % ecap).unwrap();
                crate::pack_replay_eligibility_sample(pe, if pe == 0 { 123 } else { 0 })
            })
            .collect();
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
        let parts = GpuBrainCheckpointParts {
            schema_version: GPU_BRAIN_CHECKPOINT_SCHEMA_VERSION,
            organism_id,
            phenotype_hash: phenotype.phenotype_hash(),
            checkpoint_tick: Tick::new(100),
            active_activation_side: 1,
            logical_dispatch_generation: 9,
            activation_a_bits: vec![0.25_f32.to_bits(); n],
            activation_b_bits: vec![(-0.125_f32).to_bits(); n],
            neuron_homeostasis_bits: vec![0.5_f32.to_bits(); n * 2],
            active_weight_generation: 2,
            active_weight_bank: 1,
            lifetime_bank_0_bits: vec![0.125_f32.to_bits(); syn],
            lifetime_bank_1_bits: vec![0.25_f32.to_bits(); syn],
            fast_bank_0_bits: vec![0.0625_f32.to_bits(); syn],
            fast_bank_1_bits: vec![(-0.0625_f32).to_bits(); syn],
            active_eligibility_generation: 3,
            inactive_eligibility_generation: 4,
            active_eligibility_bank: 1,
            learning_transaction_generation: 5,
            recurrent_eligibility_bank_0_bits: vec![0.03125_f32.to_bits(); rec],
            recurrent_eligibility_bank_1_bits: vec![0.0625_f32.to_bits(); rec],
            decoder_eligibility_bank_0_bits: vec![0.015625_f32.to_bits(); dec],
            decoder_eligibility_bank_1_bits: vec![0.03125_f32.to_bits(); dec],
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
            pending_eligibility: Some(
                PendingEligibilityCheckpoint {
                    dispatch_generation: 9,
                    originating_tick: Tick::new(100),
                    frame_digest: alife_core::PerceptionFrameDigest([5, 6, 7, 8]),
                    active_activation_side: 1,
                    candidate_index: 2,
                    action_id: ActionId(4),
                    action_family: CandidateActionFamily::Approach,
                    candidate_feature_digest: alife_core::CandidateFeatureDigest([9, 10]),
                    active_eligibility_generation: 3,
                    staging_eligibility_generation: 4,
                    joint_selection: None,
                }
                .with_joint_selection(Some(joint))
                .unwrap(),
            ),
        };
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(parts.clone()).unwrap();
        let mut tampered = snapshot.clone();
        tampered.canonical_digest[0] ^= 1;
        assert_eq!(GpuBrainRestoreRequest::try_new(tampered), Err(ERR_CGM));
        let expected_digest = snapshot.canonical_digest();
        let applied = apply_checkpoint_parts_to_upload(handle, &mut upload, &parts).unwrap();
        assert_eq!(applied.next_dispatch_generation_min, 10);
        assert!(applied.pending_receipt.is_some());
        assert_eq!(
            local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.extension_words).unwrap(),
            ext_before.as_slice()
        );
        assert_eq!(
            local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.vnext_state_words).unwrap(),
            vnext_before.as_slice()
        );
        assert!(local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.accumulator_words)
            .unwrap()
            .iter()
            .all(|&w| w == 0));
        assert!(local_slice(upload.mutable_state_words_slice(), base, &upload.ranges().layout.selection_words)
            .unwrap()
            .iter()
            .all(|&w| w == 0));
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
                banks: ResidentLearningBanks::from_parts(&parts),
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
            let mut bad = parts.clone();
            mutate(&mut bad);
            assert_eq!(apply_checkpoint_parts_to_upload(handle, &mut upload, &bad).err(), Some(ERR_CGM));
        }
    }
}
