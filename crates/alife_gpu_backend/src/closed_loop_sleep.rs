//! GPU-authoritative sleep replay, staging, and exactly-once bank commit.
//!
//! Host code validates identities, canonicalizes bounded replay, hashes complete
//! banks, and persists compact receipts. All replay-credit and weight-update
//! mathematics execute in WGSL.

use std::{ops::Range, sync::atomic::Ordering};

use alife_core::{
    compute_gpu_sleep_commit_digest, compute_gpu_sleep_input_weight_digest, compute_gpu_sleep_mutable_state_digest,
    compute_gpu_sleep_output_weight_digest, ActionId, BoundedReplayBatch, CandidateActionFamily,
    CandidateFeatureDigest, CanonicalDigestBuilder, ConsolidationIntent, ConsolidationJobId, ConsolidationStagedOutput,
    ContractError, ContractResult, ExperienceSequenceId, GpuConsolidationRequest, PerceptionFrameDigest, PhenotypeHash,
    ReplayEligibilitySample, ReplaySynapseSpan, SleepReplayEvent, Tick, Validate, BOUNDED_REPLAY_BATCH_SCHEMA_VERSION,
    GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
};
use bytemuck::{Pod, Zeroable};

use crate::closed_loop_buffers::{validate_active_range, GpuFixedSlotUpload};
use crate::closed_loop_runtime::ResidentLearningBanks;
use crate::{
    join_pair, join_u32x4, join_u32x8, join_u64, map_gpu_contract_error, pack_replay_eligibility_sample, split_u64,
    split_u64x2, split_u64x4, unpack_replay_eligibility_sample, GpuBrainCheckpointParts, GpuBrainHandle, GpuBrainSlot,
    GpuClosedLoopBackend, GpuConsolidationRequestRecord, GpuFixedSlotRanges, GpuReplayEventRecord,
    GpuReplaySynapseSpanRecord, GpuSleepHeader, GpuSlotLearningStateRecord,
};

pub type GpuSleepJobId = ConsolidationJobId;

const SLEEP_HEADER_WORDS: usize = 20;
const CONSOLIDATION_REQUEST_WORDS: usize = 44;
const REPLAY_EVENT_WORDS: usize = 28;
const REPLAY_SPAN_WORDS: usize = 4;
const SLEEP_COMPLETION_WORDS: usize = 16;
const SLEEP_STATUS_STAGED: u32 = 1;
const SLEEP_STATUS_COMMITTED: u32 = 2;
const SLEEP_DIAGNOSTIC_Q12: f32 = 4096.0;
const ELIGIBILITY_RESET_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-SLEEP-ELIGIBILITY-RESET-V1";
const REPLAY_RESET_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-SLEEP-REPLAY-RESET-V1";
const ERR_CGM: ContractError = ContractError::ConsolidationGenerationMismatch;
const ERR_UNAVAIL: ContractError = ContractError::NeuralBackendUnavailable;

#[expect(clippy::too_many_arguments)]
fn build_replay_batch_from_physical(
    events_slice: &[GpuReplayEventRecord],
    physical_spans: &[GpuReplaySynapseSpanRecord],
    sample_words: &[u32],
    capacity: u32,
    cursor: u32,
    event_count: u32,
    sample_capacity: u32,
    synapse_count: u32,
) -> ContractResult<BoundedReplayBatch> {
    bail_if!(capacity == 0 || event_count > capacity || cursor >= capacity, ERR_CGM);
    let oldest = if event_count == capacity { cursor } else { 0 };
    let order = (oldest..event_count).chain(0..oldest);
    let events = order
        .clone()
        .map(|p| events_slice.get(p as usize).copied().ok_or(ERR_CGM).and_then(SleepReplayEvent::try_from))
        .collect::<Result<Vec<_>, _>>()?;
    let mut synapse_spans = Vec::with_capacity(physical_spans.len());
    let mut eligibility_samples = Vec::with_capacity(
        usize::try_from(event_count).ok().and_then(|c| c.checked_mul(physical_spans.len())).ok_or(ERR_CGM)?,
    );
    for (ci, span) in physical_spans.iter().enumerate() {
        let exp_start = u32::try_from(ci).map_err(|_| ERR_CGM)?.checked_mul(capacity).ok_or(ERR_CGM)?;
        bail_if!(span.sample_start != exp_start || span.sample_count != event_count || span.reserved != 0, ERR_CGM);
        let compact_start = u32::try_from(eligibility_samples.len()).map_err(|_| ERR_CGM)?;
        for (li, pe) in order.clone().enumerate() {
            let idx = span.sample_start.checked_add(pe).ok_or(ERR_CGM)?;
            let (captured, elig_q15) =
                unpack_replay_eligibility_sample(*sample_words.get(idx as usize).ok_or(ERR_CGM)?);
            bail_if!(u32::from(captured) != pe || elig_q15 == i16::MIN, ERR_CGM);
            eligibility_samples.push(ReplayEligibilitySample {
                event_index: u16::try_from(li).map_err(|_| ERR_CGM)?,
                eligibility_q15: elig_q15,
            });
        }
        synapse_spans.push(ReplaySynapseSpan {
            local_synapse_id: span.local_synapse_id,
            sample_start: compact_start,
            sample_count: event_count,
            reserved: 0,
        });
    }
    let mut batch = BoundedReplayBatch {
        schema_version: BOUNDED_REPLAY_BATCH_SCHEMA_VERSION,
        events,
        synapse_spans,
        eligibility_samples,
        canonical_digest: [0; 4],
    };
    batch.canonical_digest = batch.recompute_canonical_digest()?;
    batch.validate_contract(capacity, sample_capacity, synapse_count)?;
    Ok(batch)
}

pub(crate) fn replay_batch_from_checkpoint_parts(
    parts: &GpuBrainCheckpointParts,
    synapse_count: u32,
) -> ContractResult<BoundedReplayBatch> {
    let cap = u32::try_from(parts.replay_events.len()).map_err(|_| ERR_CGM)?;
    build_replay_batch_from_physical(
        &parts.replay_events,
        &parts.replay_spans,
        &parts.replay_samples,
        cap,
        parts.replay_journal_cursor,
        parts.replay_journal_event_count,
        u32::try_from(parts.replay_samples.len()).unwrap_or(u32::MAX),
        synapse_count,
    )
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct GpuSleepCompletionRecord {
    pub(crate) schema_version: u32,
    pub(crate) slot: u32,
    pub(crate) slot_generation: u32,
    pub(crate) status: u32,
    pub(crate) input_generation: [u32; 2],
    pub(crate) output_generation: [u32; 2],
    pub(crate) output_weight_bank: u32,
    pub(crate) replay_span_count: u32,
    pub(crate) promoted_fast_l1_q12: u32,
    pub(crate) replay_induced_fast_l1_q12: u32,
    pub(crate) job_id: [u32; 2],
    pub(crate) reserved: [u32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSleepStagingReceipt {
    pub handle: GpuBrainHandle,
    pub cycle_id: u64,
    pub phenotype_hash: PhenotypeHash,
    pub input_generation: u64,
    pub input_digest: [u64; 4],
    pub replay_digest: [u64; 4],
    pub staged: ConsolidationStagedOutput,
    pub hardware_receipt_generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSleepConsolidationReceipt {
    pub staged: GpuSleepStagingReceipt,
    pub output_generation: u64,
    pub output_digest: [u64; 4],
    pub promoted_fast_l1: f32,
    pub replay_induced_fast_l1: f32,
    pub generation_swaps: u32,
    pub active_weight_bank: u8,
    pub eligibility_reset_generation: u64,
    pub active_eligibility_bank: u8,
    pub replay_journal_generation: u64,
    pub replay_journal_cursor: u32,
    pub replay_journal_event_count: u32,
    pub commit_digest: [u64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuLearningStateSnapshot {
    pub active_weight_bank: u8,
    pub active_weight_generation: u64,
    pub active_eligibility_bank: u8,
    pub active_eligibility_generation: u64,
    pub replay_journal_generation: u64,
    pub replay_journal_cursor: u32,
    pub replay_journal_event_count: u32,
    pub transaction_generation: u64,
    pub recurrent_eligibility_nonzero: usize,
    pub decoder_eligibility_nonzero: usize,
    pub replay_event_nonzero_words: usize,
    pub replay_sample_nonzero_words: usize,
    pub pending_eligibility_nonzero_words: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct GpuSleepJobState {
    pub(crate) handle: GpuBrainHandle,
    pub(crate) request: GpuConsolidationRequest,
    pub(crate) replay: BoundedReplayBatch,
    pub(crate) header: GpuSleepHeader,
    pub(crate) payload_words: Vec<u32>,
    pub(crate) reset_word_count: u32,
    pub(crate) receipt: GpuSleepStagingReceipt,
    pub(crate) restored_staging_digest: Option<[u64; 4]>,
}

#[derive(Clone)]
pub(crate) struct SleepSlotSnapshot {
    pub(crate) developmental_plasticity: crate::GpuDevelopmentalPlasticity,
    pub(crate) brain_slot: GpuBrainSlot,
    pub(crate) ranges: GpuFixedSlotRanges,
    pub(crate) banks: ResidentLearningBanks,
    pub(crate) sleep_plan: alife_core::SleepConsolidationPlan,
}

impl SleepSlotSnapshot {
    fn decoder_synapse_count(&self) -> ContractResult<u32> {
        let r = self.brain_slot.record();
        r.synapse_count.checked_sub(r.recurrent_synapse_count).ok_or(ERR_CGM)
    }
}

impl From<&GpuConsolidationRequest> for GpuConsolidationRequestRecord {
    fn from(r: &GpuConsolidationRequest) -> Self {
        let [cycle_id_lo, cycle_id_hi] = split_u64(r.cycle_id);
        let [input_generation_lo, input_generation_hi] = split_u64(r.input_generation);
        let [expected_output_generation_lo, expected_output_generation_hi] = split_u64(r.expected_output_generation);
        Self {
            schema_version: u32::from(r.schema_version),
            request_flags: u32::from(r.request_flags),
            cycle_id_lo,
            cycle_id_hi,
            phenotype_hash: split_u64x4(r.phenotype_hash.0),
            input_generation_lo,
            input_generation_hi,
            expected_output_generation_lo,
            expected_output_generation_hi,
            input_digest: split_u64x4(r.input_digest),
            replay_digest: split_u64x4(r.replay_digest),
            max_replay_events: r.max_replay_events,
            max_replay_eligibility_samples: r.max_replay_eligibility_samples,
            request_digest: split_u64x4(r.request_digest),
            reserved_tail: [0; 2],
        }
    }
}

impl GpuClosedLoopBackend {
    pub fn has_bounded_sleep_phase_data(&self, handle: GpuBrainHandle) -> ContractResult<bool> {
        self.require_production()?;
        Ok(self.sleep_slot_snapshot(handle)?.banks.replay_journal_event_count > 0)
    }

    pub fn build_sleep_replay_batch(&mut self, handle: GpuBrainHandle) -> ContractResult<BoundedReplayBatch> {
        self.require_production()?;
        self.ensure_ready()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let state = learning_state_from_slot_words(&words, &snap.ranges)?;
        validate_learning_state(&snap, &state)?;
        let base = snap.ranges.mutable_state_words.start;
        let all_events =
            pod_slice_from_absolute::<GpuReplayEventRecord>(&words, base, &snap.ranges.layout.replay_event_words)?;
        let all_spans =
            pod_slice_from_absolute::<GpuReplaySynapseSpanRecord>(&words, base, &snap.ranges.layout.replay_span_words)?;
        let physical_spans = all_spans.get(..state.replay_span_count as usize).ok_or(ERR_CGM)?;
        let sample_words = absolute_slice(&words, base, &snap.ranges.layout.replay_sample_words)?;
        build_replay_batch_from_physical(
            &all_events,
            physical_spans,
            sample_words,
            state.replay_event_capacity,
            state.replay_cursor,
            state.replay_event_count,
            state.replay_sample_capacity,
            snap.brain_slot.record().synapse_count,
        )
    }

    pub fn prepare_sleep_consolidation(
        &self,
        handle: GpuBrainHandle,
        intent: ConsolidationIntent,
        replay: &BoundedReplayBatch,
    ) -> ContractResult<GpuConsolidationRequest> {
        self.require_production()?;
        intent.validate_contract()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let state = learning_state_from_slot_words(&words, &snap.ranges)?;
        validate_learning_state(&snap, &state)?;
        replay.validate_contract(
            state.replay_event_capacity,
            state.replay_sample_capacity,
            snap.brain_slot.record().synapse_count,
        )?;
        bail_if!(replay.events.len() != state.replay_event_count as usize, ERR_CGM);
        let (lifetime, fast) = resolved_weight_banks(&words, &snap, true)?;
        let input_digest = compute_gpu_sleep_input_weight_digest(
            handle.phenotype_hash(),
            handle.class_id(),
            snap.banks.active_weight_generation,
            snap.banks.active_weight_bank,
            &lifetime,
            &fast,
        )?;
        let mut request = GpuConsolidationRequest {
            schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
            request_flags: 0,
            cycle_id: intent.cycle_id,
            phenotype_hash: handle.phenotype_hash(),
            input_generation: snap.banks.active_weight_generation,
            expected_output_generation: snap.banks.active_weight_generation.checked_add(1).ok_or(ERR_CGM)?,
            input_digest,
            replay_digest: replay.canonical_digest,
            max_replay_events: state.replay_event_capacity,
            max_replay_eligibility_samples: state.replay_sample_capacity,
            request_digest: [0; 4],
        };
        request.request_digest = request.recompute_request_digest()?;
        request.validate_contract()?;
        Ok(request)
    }

    pub fn submit_sleep_consolidation(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        replay: &BoundedReplayBatch,
    ) -> ContractResult<GpuSleepJobId> {
        self.require_production()?;
        bail_if!(self.restored_sleep_submissions.values().any(|(o, _)| *o == handle), ERR_CGM);
        self.submit_sleep_consolidation_inner(handle, request, replay)
    }

    pub fn is_restored_sleep_submission(
        &self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        job_id: GpuSleepJobId,
    ) -> bool {
        self.restored_sleep_submissions.get(&job_id.raw()) == Some(&(handle, *request))
            && !self.sleep_jobs.contains_key(&job_id.raw())
    }

    pub fn recover_submitted_sleep_consolidation(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        replay: &BoundedReplayBatch,
        lost_process_job_id: GpuSleepJobId,
    ) -> ContractResult<GpuSleepJobId> {
        self.require_production()?;
        bail_if!(!self.is_restored_sleep_submission(handle, request, lost_process_job_id), ERR_CGM);
        let fresh = self.submit_sleep_consolidation_inner(handle, request, replay)?;
        self.restored_sleep_submissions.remove(&lost_process_job_id.raw());
        Ok(fresh)
    }

    pub fn poll_sleep_consolidation(
        &mut self,
        handle: GpuBrainHandle,
        job_id: GpuSleepJobId,
    ) -> ContractResult<Option<GpuSleepStagingReceipt>> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        self.resident(handle)?;
        let job = self.sleep_jobs.get(&job_id.raw()).ok_or(ERR_CGM)?;
        bail_if!(job.handle != handle || job.receipt.staged.job_id != job_id, ERR_CGM);
        Ok(Some(job.receipt))
    }

    pub fn commit_sleep_consolidation(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        staged: &ConsolidationStagedOutput,
    ) -> ContractResult<GpuSleepConsolidationReceipt> {
        self.require_production()?;
        let mut started = false;
        let result = self.commit_sleep_consolidation_inner(handle, request, staged, &mut started);
        if result.is_err() && started {
            return self.fail_device_lost();
        }
        result
    }

    fn commit_sleep_consolidation_inner(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        staged: &ConsolidationStagedOutput,
        submission_started: &mut bool,
    ) -> ContractResult<GpuSleepConsolidationReceipt> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        request.validate_contract()?;
        self.resident(handle)?;
        bail_if!(request.phenotype_hash != handle.phenotype_hash(), ERR_CGM);
        let key = sleep_commit_key(handle, request.cycle_id);
        if let Some(receipt) = self.committed_sleep.get(&key).copied() {
            bail_if!(
                receipt.staged.handle != handle
                    || receipt.staged.phenotype_hash != request.phenotype_hash
                    || receipt.staged.staged != *staged
                    || receipt.staged.input_digest != request.input_digest
                    || receipt.staged.replay_digest != request.replay_digest,
                ERR_CGM
            );
            return Ok(receipt);
        }
        let job = self.sleep_jobs.get(&staged.job_id.raw()).cloned().ok_or(ERR_CGM)?;
        bail_if!(
            job.handle != handle
                || job.request != *request
                || job.receipt.staged != *staged
                || job.replay.canonical_digest != request.replay_digest,
            ERR_CGM
        );
        let snap = self.sleep_slot_snapshot(handle)?;
        let pending_synapse = self.resident(handle)?.v11.pending_lifetime_synapse();
        staged.validate_against(
            request,
            snap.sleep_plan.eligibility_reset_policy_raw(),
            snap.sleep_plan.replay_consume_policy_raw(),
        )?;
        bail_if!(
            job.restored_staging_digest.is_none()
                && self.prepare_sleep_consolidation(
                    handle,
                    ConsolidationIntent { cycle_id: request.cycle_id },
                    &job.replay,
                )? != *request,
            ERR_CGM
        );
        let dispatch_result = {
            let (device, queue) = (&self.device, &self.queue);
            let bucket = self
                .class_buckets
                .get_mut(&handle.class_id().raw())
                .ok_or(ContractError::BrainOwnershipMismatch)?
                .bucket_for_handle_mut(handle)?;
            bucket.pipelines.dispatch_sleep_commit(
                device,
                queue,
                &bucket.buffers,
                &job.header,
                &job.payload_words,
                job.reset_word_count,
                submission_started,
            )
        };
        if self.device_lost.load(Ordering::Acquire) {
            return self.fail_device_lost();
        }
        dispatch_result.map_err(map_gpu_contract_error)?;

        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let completion = completion_from_slot_words(&words, &snap.ranges)?;
        let state = learning_state_from_slot_words(&words, &snap.ranges)?;
        if completion.status != SLEEP_STATUS_COMMITTED
            || completion.slot != handle.slot()
            || completion.slot_generation != handle.generation()
            || join_pair(completion.output_generation) != staged.output_generation
            || state.active_weight_bank != u32::from(staged.output_weight_bank)
            || join_u64(state.active_weight_generation_lo, state.active_weight_generation_hi)
                != staged.output_generation
            || state.active_eligibility_bank != 0
            || join_u64(state.active_eligibility_generation_lo, state.active_eligibility_generation_hi)
                != staged.eligibility_reset_generation
            || join_u64(state.replay_generation_lo, state.replay_generation_hi) != staged.replay_journal_generation
            || state.replay_cursor != 0
            || state.replay_event_count != 0
            || state.replay_event_capacity != request.max_replay_events
            || state.replay_sample_capacity != request.max_replay_eligibility_samples
            || state.pending_valid != 0
        {
            return self.fail_device_lost();
        }
        let (lifetime, fast) = resolved_weight_banks(&words, &snap, false)?;
        let output_digest = compute_gpu_sleep_output_weight_digest(
            handle.phenotype_hash(),
            handle.class_id(),
            staged.output_generation,
            staged.output_weight_bank,
            &lifetime,
            &fast,
        )?;
        let elig_digest = eligibility_reset_digest_from_words(
            &words,
            &snap,
            staged.eligibility_reset_generation,
            staged.output_eligibility_bank,
        )?;
        let replay_digest =
            replay_reset_digest_from_words(&words, &snap.ranges, &state, staged.replay_journal_generation)?;
        if output_digest != staged.output_digest
            || elig_digest != staged.eligibility_output_digest
            || replay_digest != staged.replay_journal_output_digest
        {
            return self.fail_device_lost();
        }
        let pending_upload = if let Some(synapse) = pending_synapse.as_ref() {
            let bucket = self.bucket_for_handle(handle)?;
            let mut bufs = read_gpu_word_ranges(
                &self.device,
                &self.queue,
                &[
                    (bucket.buffers.neural_buffers()[2], snap.ranges.immutable_plan_words.clone()),
                    (bucket.buffers.neural_buffers()[3], snap.ranges.immutable_weight_words.clone()),
                ],
                "closed-loop-sleep-synaptogenesis-readback",
                None,
                &self.readback_staging_pool,
            )?;
            let weight_words = bufs.pop().ok_or(ERR_UNAVAIL)?;
            let plan_words = bufs.pop().ok_or(ERR_UNAVAIL)?;
            Some(
                GpuFixedSlotUpload::from_existing_slot(
                    snap.brain_slot.clone(),
                    snap.ranges.clone(),
                    plan_words,
                    weight_words,
                    words.clone(),
                )
                .with_added_lifetime_synapse(synapse)
                .map_err(map_gpu_contract_error)?,
            )
        } else {
            None
        };
        let commit_digest = compute_gpu_sleep_commit_digest(
            staged.staging_digest,
            handle.phenotype_hash(),
            handle.organism_id(),
            request.cycle_id,
            staged.output_generation,
            staged.output_weight_bank,
            staged.eligibility_reset_generation,
            staged.output_eligibility_bank,
            staged.replay_journal_generation,
            staged.replay_journal_cursor,
            staged.replay_journal_event_count,
            compute_gpu_sleep_mutable_state_digest(&words),
        )?;
        let receipt = GpuSleepConsolidationReceipt {
            staged: job.receipt,
            output_generation: staged.output_generation,
            output_digest,
            promoted_fast_l1: staged.promoted_fast_l1(),
            replay_induced_fast_l1: staged.replay_induced_fast_l1(),
            generation_swaps: 1,
            active_weight_bank: staged.output_weight_bank,
            eligibility_reset_generation: staged.eligibility_reset_generation,
            active_eligibility_bank: staged.output_eligibility_bank,
            replay_journal_generation: staged.replay_journal_generation,
            replay_journal_cursor: staged.replay_journal_cursor,
            replay_journal_event_count: staged.replay_journal_event_count,
            commit_digest,
        };
        if let Some(upload) = pending_upload.as_ref() {
            let bucket = self.bucket_for_handle(handle)?;
            bucket.buffers.write_slot_upload(&self.queue, upload).map_err(map_gpu_contract_error)?;
            bucket.buffers.write_mutable_slot_upload(&self.queue, upload).map_err(map_gpu_contract_error)?;
        }
        let r = self.resident_mut(handle)?;
        r.banks = ResidentLearningBanks {
            active_weight_bank: staged.output_weight_bank,
            active_weight_generation: staged.output_generation,
            active_eligibility_bank: staged.output_eligibility_bank,
            active_eligibility_generation: staged.eligibility_reset_generation,
            inactive_eligibility_generation: 0,
            replay_journal_generation: staged.replay_journal_generation,
            replay_journal_cursor: staged.replay_journal_cursor,
            replay_journal_event_count: staged.replay_journal_event_count,
            transaction_generation: join_u64(state.transaction_generation_lo, state.transaction_generation_hi),
        };
        if let Some(upload) = pending_upload.as_ref() {
            r.brain_slot = upload.brain_slot().clone();
        }
        r.pending_eligibility = None;
        r.pending_eligibility_record = None;
        if let Some(synapse) = pending_synapse.as_ref() {
            r.v11.clear_pending_lifetime_synapse(synapse)?;
        }
        if self.sleep_jobs.remove(&staged.job_id.raw()).is_none() {
            return self.fail_device_lost();
        }
        self.committed_sleep.insert(key, receipt);
        Ok(receipt)
    }

    fn submit_sleep_consolidation_inner(
        &mut self,
        handle: GpuBrainHandle,
        request: &GpuConsolidationRequest,
        replay: &BoundedReplayBatch,
    ) -> ContractResult<GpuSleepJobId> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        bail_if!(
            self.sleep_jobs.contains_key(&self.next_sleep_job_id)
                || self.restored_sleep_submissions.contains_key(&self.next_sleep_job_id)
                || self.sleep_jobs.values().any(|j| j.handle == handle)
                || self.committed_sleep.contains_key(&sleep_commit_key(handle, request.cycle_id))
                || self.build_sleep_replay_batch(handle)? != *replay
                || self.prepare_sleep_consolidation(
                    handle,
                    ConsolidationIntent { cycle_id: request.cycle_id },
                    replay
                )? != *request,
            ERR_CGM
        );
        let snap = self.sleep_slot_snapshot(handle)?;
        let before = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let state = learning_state_from_slot_words(&before, &snap.ranges)?;
        let job_id = ConsolidationJobId::try_from_raw(self.next_sleep_job_id)?;
        self.next_sleep_job_id = self.next_sleep_job_id.checked_add(1).ok_or(ERR_CGM)?;
        let (header, payload_words) = build_sleep_upload(handle, &snap, request, replay, job_id)?;
        let reset_word_count = reset_word_count(&snap, &state)?;
        let dispatch_res = {
            let (device, queue) = (&self.device, &self.queue);
            let bucket = self
                .class_buckets
                .get_mut(&handle.class_id().raw())
                .ok_or(ContractError::BrainOwnershipMismatch)?
                .bucket_for_handle_mut(handle)?;
            bucket.pipelines.dispatch_sleep_staging(device, queue, &bucket.buffers, &header, &payload_words)
        };
        if dispatch_res.is_err() || self.device_lost.load(Ordering::Acquire) {
            return self.fail_device_lost();
        }
        let staged_words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let completion = completion_from_slot_words(&staged_words, &snap.ranges)?;
        let output_bank = snap.banks.active_weight_bank ^ 1;
        if completion.schema_version != 1
            || completion.slot != handle.slot()
            || completion.slot_generation != handle.generation()
            || completion.status != SLEEP_STATUS_STAGED
            || join_pair(completion.input_generation) != request.input_generation
            || join_pair(completion.output_generation) != request.expected_output_generation
            || completion.output_weight_bank != u32::from(output_bank)
            || completion.replay_span_count != replay.synapse_spans.len() as u32
            || join_pair(completion.job_id) != job_id.raw()
            || completion.reserved != [0; 2]
        {
            return self.fail_device_lost();
        }
        let (lifetime, fast) = resolved_weight_banks(&staged_words, &snap, false)?;
        let output_digest = compute_gpu_sleep_output_weight_digest(
            handle.phenotype_hash(),
            handle.class_id(),
            request.expected_output_generation,
            output_bank,
            &lifetime,
            &fast,
        )?;
        let elig_gen = snap.banks.active_eligibility_generation.checked_add(1).ok_or(ERR_CGM)?;
        let replay_gen = snap.banks.replay_journal_generation.checked_add(1).ok_or(ERR_CGM)?;
        let promoted_fast_l1 = completion.promoted_fast_l1_q12 as f32 / SLEEP_DIAGNOSTIC_Q12;
        let replay_induced_fast_l1 = completion.replay_induced_fast_l1_q12 as f32 / SLEEP_DIAGNOSTIC_Q12;
        bail_if!(!promoted_fast_l1.is_finite() || !replay_induced_fast_l1.is_finite(), ContractError::NonFiniteFloat);
        let mut staged = ConsolidationStagedOutput {
            job_id,
            output_generation: request.expected_output_generation,
            output_weight_bank: output_bank,
            output_digest,
            eligibility_reset_generation: elig_gen,
            output_eligibility_bank: 0,
            eligibility_output_digest: expected_eligibility_reset_digest(&snap, elig_gen, 0)?,
            replay_journal_generation: replay_gen,
            replay_journal_cursor: 0,
            replay_journal_event_count: 0,
            replay_journal_output_digest: expected_replay_reset_digest(&state, replay_gen, replay)?,
            staging_digest: [0; 4],
            promoted_fast_l1_bits: promoted_fast_l1.to_bits(),
            replay_induced_fast_l1_bits: replay_induced_fast_l1.to_bits(),
        };
        staged.staging_digest = staged.recompute_staging_digest(
            request,
            snap.sleep_plan.eligibility_reset_policy_raw(),
            snap.sleep_plan.replay_consume_policy_raw(),
        )?;
        let receipt = GpuSleepStagingReceipt {
            handle,
            cycle_id: request.cycle_id,
            phenotype_hash: handle.phenotype_hash(),
            input_generation: request.input_generation,
            input_digest: request.input_digest,
            replay_digest: request.replay_digest,
            staged,
            hardware_receipt_generation: self.hardware.generation,
        };
        self.sleep_jobs.insert(
            job_id.raw(),
            GpuSleepJobState {
                handle,
                request: *request,
                replay: replay.clone(),
                header,
                payload_words,
                reset_word_count,
                receipt,
                restored_staging_digest: None,
            },
        );
        Ok(job_id)
    }

    pub(crate) fn sleep_slot_snapshot(&self, handle: GpuBrainHandle) -> ContractResult<SleepSlotSnapshot> {
        bail_if!(
            self.device_lost.load(Ordering::Acquire) || !matches!(self.state, crate::GpuBackendState::Ready),
            ERR_UNAVAIL
        );
        self.validate_handle_backend(handle)?;
        let r = self.resident(handle)?;
        bail_if!(
            r.pending_eligibility.is_some() || r.pending_eligibility_record.is_some(),
            ContractError::LearningReplayRejected
        );
        r.sleep_plan.validate_contract()?;
        Ok(SleepSlotSnapshot {
            developmental_plasticity: r.developmental_plasticity.clone(),
            brain_slot: r.brain_slot.clone(),
            ranges: r.ranges.clone(),
            banks: r.banks,
            sleep_plan: r.sleep_plan,
        })
    }

    pub(crate) fn read_slot_mutable_words(
        &self,
        handle: GpuBrainHandle,
        ranges: &GpuFixedSlotRanges,
    ) -> ContractResult<Vec<u32>> {
        read_gpu_words(
            &self.device,
            &self.queue,
            self.bucket_for_handle(handle)?.buffers.neural_buffers()[6],
            ranges.mutable_state_words.clone(),
            "closed-loop-sleep-mutable-readback",
            Some(&self.mutable_slot_readback_counters),
            &self.readback_staging_pool,
        )
    }

    #[cfg(feature = "gpu-tests")]
    pub fn read_immutable_genetic_weights_for_test(&mut self, handle: GpuBrainHandle) -> ContractResult<Vec<f32>> {
        self.ensure_ready()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        let words = read_gpu_words(
            &self.device,
            &self.queue,
            self.bucket_for_handle(handle)?.buffers.neural_buffers()[3],
            snap.ranges.layout.genetic_weight_words.clone(),
            "closed-loop-test-genetic-readback",
            None,
            &self.readback_staging_pool,
        )?;
        finite_f32_words(words.get(..snap.brain_slot.record().synapse_count as usize).ok_or(ERR_CGM)?)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn read_active_lifetime_weights_for_test(&mut self, handle: GpuBrainHandle) -> ContractResult<Vec<f32>> {
        self.ensure_ready()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        resolved_weight_banks(&words, &snap, true).map(|(lt, _)| lt)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn learning_state_snapshot_for_test(
        &mut self,
        handle: GpuBrainHandle,
    ) -> ContractResult<GpuLearningStateSnapshot> {
        self.ensure_ready()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let state = learning_state_from_slot_words(&words, &snap.ranges)?;
        validate_learning_state(&snap, &state)?;
        let (base, l) = (snap.ranges.mutable_state_words.start, &snap.ranges.layout);
        let (rec, dec) =
            (snap.brain_slot.record().recurrent_synapse_count as usize, snap.decoder_synapse_count()? as usize);
        let count_nz = |r: &Range<u32>, len: Option<usize>| -> ContractResult<usize> {
            let s = absolute_slice(&words, base, r)?;
            let s = match len {
                Some(n) => s.get(..n).ok_or(ERR_CGM)?,
                None => s,
            };
            Ok(s.iter().filter(|&&v| v != 0).count())
        };
        let ev_words = usize::try_from(state.replay_event_capacity)
            .ok()
            .and_then(|c| c.checked_mul(REPLAY_EVENT_WORDS))
            .ok_or(ERR_CGM)?;
        Ok(GpuLearningStateSnapshot {
            active_weight_bank: state.active_weight_bank as u8,
            active_weight_generation: join_u64(state.active_weight_generation_lo, state.active_weight_generation_hi),
            active_eligibility_bank: state.active_eligibility_bank as u8,
            active_eligibility_generation: join_u64(
                state.active_eligibility_generation_lo,
                state.active_eligibility_generation_hi,
            ),
            replay_journal_generation: join_u64(state.replay_generation_lo, state.replay_generation_hi),
            replay_journal_cursor: state.replay_cursor,
            replay_journal_event_count: state.replay_event_count,
            transaction_generation: join_u64(state.transaction_generation_lo, state.transaction_generation_hi),
            recurrent_eligibility_nonzero: count_nz(&l.recurrent_eligibility_words, Some(rec))?
                + count_nz(&l.recurrent_eligibility_bank_1_words, Some(rec))?,
            decoder_eligibility_nonzero: count_nz(&l.decoder_eligibility_words, Some(dec))?
                + count_nz(&l.decoder_eligibility_bank_1_words, Some(dec))?,
            replay_event_nonzero_words: count_nz(&l.replay_event_words, Some(ev_words))?,
            replay_sample_nonzero_words: count_nz(&l.replay_sample_words, Some(state.replay_sample_capacity as usize))?,
            pending_eligibility_nonzero_words: count_nz(&l.pending_eligibility_words, None)?,
        })
    }

    #[cfg(feature = "gpu-tests")]
    pub fn zero_replay_eligibility_samples_for_test(&mut self, handle: GpuBrainHandle) -> ContractResult<()> {
        self.require_production()?;
        self.ensure_ready()?;
        let snap = self.sleep_slot_snapshot(handle)?;
        let words = self.read_slot_mutable_words(handle, &snap.ranges)?;
        let state = learning_state_from_slot_words(&words, &snap.ranges)?;
        validate_learning_state(&snap, &state)?;
        let range = snap.ranges.layout.replay_sample_words.clone();
        let mut replacement = absolute_slice(&words, snap.ranges.mutable_state_words.start, &range)?.to_vec();
        let (cap, spans) = (
            usize::try_from(state.replay_event_capacity).map_err(|_| ERR_CGM)?,
            usize::try_from(state.replay_span_count).map_err(|_| ERR_CGM)?,
        );
        let oldest = if state.replay_event_count == state.replay_event_capacity { state.replay_cursor } else { 0 };
        for ci in 0..spans {
            for lo in 0..state.replay_event_count {
                let pe = (oldest + lo) % state.replay_event_capacity;
                let idx = ci.checked_mul(cap).and_then(|b| b.checked_add(pe as usize)).ok_or(ERR_CGM)?;
                *replacement.get_mut(idx).ok_or(ERR_CGM)? =
                    pack_replay_eligibility_sample(u16::try_from(pe).map_err(|_| ERR_CGM)?, 0);
            }
        }
        self.queue.write_buffer(
            self.bucket_for_handle(handle)?.buffers.neural_buffers()[6],
            u64::from(range.start) * 4,
            bytemuck::cast_slice(&replacement),
        );
        Ok(())
    }
}

pub(crate) fn sleep_commit_key(handle: GpuBrainHandle, cycle_id: u64) -> (u16, u32, u32, u64) {
    (handle.class_id().raw(), handle.slot(), handle.generation(), cycle_id)
}

fn validate_learning_state(snap: &SleepSlotSnapshot, s: &GpuSlotLearningStateRecord) -> ContractResult<()> {
    let b = snap.banks;
    alife_core::reject_if(
        s.schema_version != u32::from(alife_core::SchemaVersions::CURRENT.learning.raw())
            || s.active_weight_bank != u32::from(b.active_weight_bank)
            || s.active_eligibility_bank != u32::from(b.active_eligibility_bank)
            || s.pending_valid != 0
            || join_u64(s.active_weight_generation_lo, s.active_weight_generation_hi) != b.active_weight_generation
            || join_u64(s.active_eligibility_generation_lo, s.active_eligibility_generation_hi)
                != b.active_eligibility_generation
            || join_u64(s.replay_generation_lo, s.replay_generation_hi) != b.replay_journal_generation
            || join_u64(s.transaction_generation_lo, s.transaction_generation_hi) != b.transaction_generation
            || s.replay_event_capacity == 0
            || s.replay_event_capacity > 65_536
            || s.replay_cursor >= s.replay_event_capacity
            || s.replay_event_count > s.replay_event_capacity
            || s.replay_span_count == 0
            || s.replay_sample_capacity != s.replay_event_capacity.checked_mul(s.replay_span_count).ok_or(ERR_CGM)?,
        ERR_CGM,
    )
}

pub(crate) fn build_sleep_upload(
    handle: GpuBrainHandle,
    snap: &SleepSlotSnapshot,
    request: &GpuConsolidationRequest,
    replay: &BoundedReplayBatch,
    job_id: GpuSleepJobId,
) -> ContractResult<(GpuSleepHeader, Vec<u32>)> {
    let replay_event_offset = CONSOLIDATION_REQUEST_WORDS as u32;
    let event_words = u32::try_from(replay.events.len())
        .map_err(|_| ERR_CGM)?
        .checked_mul(REPLAY_EVENT_WORDS as u32)
        .ok_or(ERR_CGM)?;
    let replay_span_offset = replay_event_offset.checked_add(event_words).ok_or(ERR_CGM)?;
    let span_words = u32::try_from(replay.synapse_spans.len())
        .map_err(|_| ERR_CGM)?
        .checked_mul(REPLAY_SPAN_WORDS as u32)
        .ok_or(ERR_CGM)?;
    let replay_sample_offset = replay_span_offset.checked_add(span_words).ok_or(ERR_CGM)?;
    let mut payload = Vec::new();
    payload.extend_from_slice(GpuConsolidationRequestRecord::from(request).words());
    for &ev in &replay.events {
        payload.extend_from_slice(GpuReplayEventRecord::from(ev).words());
    }
    for sp in &replay.synapse_spans {
        payload.extend_from_slice(
            GpuReplaySynapseSpanRecord {
                local_synapse_id: sp.local_synapse_id,
                sample_start: sp.sample_start,
                sample_count: sp.sample_count,
                reserved: sp.reserved,
            }
            .words(),
        );
    }
    payload.extend(
        replay.eligibility_samples.iter().map(|s| pack_replay_eligibility_sample(s.event_index, s.eligibility_q15)),
    );
    let ([job_id_lo, job_id_hi], [cycle_id_lo, cycle_id_hi]) = (split_u64(job_id.raw()), split_u64(request.cycle_id));
    let header = GpuSleepHeader {
        schema_version: u32::from(GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION),
        class_id: u32::from(handle.class_id().raw()),
        slot: handle.slot(),
        slot_generation: handle.generation(),
        brain_slot_index: snap.brain_slot.brain_slot_index(),
        request_offset: 0,
        replay_event_offset,
        replay_event_count: replay.events.len() as u32,
        replay_span_offset,
        replay_span_count: replay.synapse_spans.len() as u32,
        replay_sample_offset,
        replay_sample_count: replay.eligibility_samples.len() as u32,
        synapse_count: snap.brain_slot.record().synapse_count,
        completion_offset: snap.brain_slot.record().diagnostic_offset,
        job_id_lo,
        job_id_hi,
        cycle_id_lo,
        cycle_id_hi,
        flags: 0,
        reserved: 0,
    };
    debug_assert_eq!(std::mem::size_of::<GpuSleepHeader>() / 4, SLEEP_HEADER_WORDS);
    crate::closed_loop_development::append_sleep_development(
        &mut payload,
        header.replay_sample_offset,
        header.replay_sample_count,
        &snap.developmental_plasticity,
    )?;
    Ok((header, payload))
}

pub(crate) fn reset_word_count(snap: &SleepSlotSnapshot, state: &GpuSlotLearningStateRecord) -> ContractResult<u32> {
    let dec = snap.decoder_synapse_count()?;
    let ev = state.replay_event_capacity.checked_mul(REPLAY_EVENT_WORDS as u32).ok_or(ERR_CGM)?;
    Ok([
        snap.brain_slot.record().recurrent_synapse_count,
        dec,
        ev,
        state.replay_sample_capacity,
        state.replay_span_count,
        36,
    ]
    .into_iter()
    .max()
    .unwrap_or(0))
}

fn resolved_weight_banks(
    words: &[u32],
    snap: &SleepSlotSnapshot,
    active: bool,
) -> ContractResult<(Vec<f32>, Vec<f32>)> {
    let (lt_r, fa_r) = if (snap.banks.active_weight_bank == 1) == active {
        (&snap.ranges.layout.lifetime_weight_bank_1_words, &snap.ranges.layout.fast_weight_bank_1_words)
    } else {
        (&snap.ranges.layout.lifetime_weight_words, &snap.ranges.layout.fast_weight_words)
    };
    let (syn, base) = (snap.brain_slot.record().synapse_count as usize, snap.ranges.mutable_state_words.start);
    Ok((
        finite_f32_words(absolute_slice(words, base, lt_r)?.get(..syn).ok_or(ERR_CGM)?)?,
        finite_f32_words(absolute_slice(words, base, fa_r)?.get(..syn).ok_or(ERR_CGM)?)?,
    ))
}

fn expected_eligibility_reset_digest(snap: &SleepSlotSnapshot, generation: u64, bank: u8) -> ContractResult<[u64; 4]> {
    let (rec, dec) =
        (snap.brain_slot.record().recurrent_synapse_count as usize, snap.decoder_synapse_count()? as usize);
    eligibility_reset_digest(generation, bank, &[], rec, &[], rec, &[], dec, &[], dec)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eligibility_reset_digest(
    generation: u64,
    bank: u8,
    r0: &[u32],
    r0_len: usize,
    r1: &[u32],
    r1_len: usize,
    d0: &[u32],
    d0_len: usize,
    d1: &[u32],
    d1_len: usize,
) -> ContractResult<[u64; 4]> {
    bail_if!(generation == 0 || bank > 1, ERR_CGM);
    let mut d = CanonicalDigestBuilder::new(ELIGIBILITY_RESET_DIGEST_DOMAIN);
    d.write_u64(generation);
    d.write_u8(bank);
    for (vals, len) in [(r0, r0_len), (r1, r1_len), (d0, d0_len), (d1, d1_len)] {
        write_zero_or_words(&mut d, vals, len)?;
    }
    Ok(d.finish256())
}

fn write_zero_or_words(d: &mut CanonicalDigestBuilder, vals: &[u32], len: usize) -> ContractResult<()> {
    bail_if!(!vals.is_empty() && vals.len() != len, ERR_CGM);
    d.write_sequence_len(len);
    if vals.is_empty() {
        for _ in 0..len {
            d.write_u32(0);
        }
    } else {
        for &v in vals {
            d.write_u32(v);
        }
    }
    Ok(())
}

fn eligibility_reset_digest_from_words(
    words: &[u32],
    snap: &SleepSlotSnapshot,
    generation: u64,
    bank: u8,
) -> ContractResult<[u64; 4]> {
    let (base, l) = (snap.ranges.mutable_state_words.start, &snap.ranges.layout);
    let (rec, dec) =
        (snap.brain_slot.record().recurrent_synapse_count as usize, snap.decoder_synapse_count()? as usize);
    let slice = |r: &Range<u32>, n: usize| absolute_slice(words, base, r)?.get(..n).ok_or(ERR_CGM);
    let (r0, r1, d0, d1) = (
        slice(&l.recurrent_eligibility_words, rec)?,
        slice(&l.recurrent_eligibility_bank_1_words, rec)?,
        slice(&l.decoder_eligibility_words, dec)?,
        slice(&l.decoder_eligibility_bank_1_words, dec)?,
    );
    eligibility_reset_digest(generation, bank, r0, r0.len(), r1, r1.len(), d0, d0.len(), d1, d1.len())
}

fn expected_replay_reset_digest(
    state: &GpuSlotLearningStateRecord,
    generation: u64,
    replay: &BoundedReplayBatch,
) -> ContractResult<[u64; 4]> {
    let spans = replay
        .synapse_spans
        .iter()
        .enumerate()
        .map(|(i, s)| {
            Ok(GpuReplaySynapseSpanRecord {
                local_synapse_id: s.local_synapse_id,
                sample_start: u32::try_from(i)
                    .map_err(|_| ERR_CGM)?
                    .checked_mul(state.replay_event_capacity)
                    .ok_or(ERR_CGM)?,
                sample_count: 0,
                reserved: 0,
            })
        })
        .collect::<Result<Vec<_>, ContractError>>()?;
    replay_reset_digest(generation, 0, 0, state.replay_event_capacity, state.replay_sample_capacity, &[], &[], &spans)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn replay_reset_digest(
    generation: u64,
    cursor: u32,
    event_count: u32,
    event_capacity: u32,
    sample_capacity: u32,
    event_words: &[u32],
    sample_words: &[u32],
    spans: &[GpuReplaySynapseSpanRecord],
) -> ContractResult<[u64; 4]> {
    bail_if!(generation == 0 || cursor >= event_capacity || event_count > event_capacity, ERR_CGM);
    let mut d = CanonicalDigestBuilder::new(REPLAY_RESET_DIGEST_DOMAIN);
    d.write_u64(generation);
    for v in [cursor, event_count, event_capacity, sample_capacity] {
        d.write_u32(v);
    }
    write_zero_or_words(&mut d, event_words, event_capacity as usize * REPLAY_EVENT_WORDS)?;
    write_zero_or_words(&mut d, sample_words, sample_capacity as usize)?;
    d.write_sequence_len(spans.len());
    for s in spans {
        for v in [s.local_synapse_id, s.sample_start, s.sample_count, s.reserved] {
            d.write_u32(v);
        }
    }
    Ok(d.finish256())
}

fn replay_reset_digest_from_words(
    words: &[u32],
    ranges: &GpuFixedSlotRanges,
    state: &GpuSlotLearningStateRecord,
    generation: u64,
) -> ContractResult<[u64; 4]> {
    let active = |r: &Range<u32>, n: usize| {
        validate_active_range(words, ranges.mutable_state_words.start, r, n).map_err(|_| ERR_CGM)
    };
    let ev_words = (state.replay_event_capacity as usize).checked_mul(REPLAY_EVENT_WORDS).ok_or(ERR_CGM)?;
    let events = active(&ranges.layout.replay_event_words, ev_words)?;
    let samples = active(&ranges.layout.replay_sample_words, state.replay_sample_capacity as usize)?;
    let all_spans = pod_slice_from_absolute::<GpuReplaySynapseSpanRecord>(
        words,
        ranges.mutable_state_words.start,
        &ranges.layout.replay_span_words,
    )?;
    let spans = all_spans.get(..state.replay_span_count as usize).ok_or(ERR_CGM)?;
    replay_reset_digest(
        generation,
        state.replay_cursor,
        state.replay_event_count,
        state.replay_event_capacity,
        state.replay_sample_capacity,
        events,
        samples,
        spans,
    )
}

fn learning_state_from_slot_words(
    words: &[u32],
    ranges: &GpuFixedSlotRanges,
) -> ContractResult<GpuSlotLearningStateRecord> {
    pod_from_absolute(words, ranges.mutable_state_words.start, ranges.layout.learning_state_words.start)
}

fn completion_from_slot_words(words: &[u32], ranges: &GpuFixedSlotRanges) -> ContractResult<GpuSleepCompletionRecord> {
    debug_assert_eq!(std::mem::size_of::<GpuSleepCompletionRecord>() / 4, SLEEP_COMPLETION_WORDS);
    pod_from_absolute(words, ranges.mutable_state_words.start, ranges.layout.diagnostic_words.start)
}

pub(crate) fn pod_from_absolute<T: Pod + Copy>(words: &[u32], base: u32, start: u32) -> ContractResult<T> {
    let local = start.checked_sub(base).ok_or(ERR_CGM)? as usize;
    let slice = words.get(local..local + std::mem::size_of::<T>() / 4).ok_or(ERR_CGM)?;
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(slice)))
}

pub(crate) fn pod_slice_from_absolute<T: Pod + Copy>(
    words: &[u32],
    base: u32,
    range: &Range<u32>,
) -> ContractResult<Vec<T>> {
    let slice = absolute_slice(words, base, range)?;
    bail_if!(slice.len() % (std::mem::size_of::<T>() / 4) != 0, ERR_CGM);
    Ok(bytemuck::cast_slice::<u32, T>(slice).to_vec())
}

pub(crate) fn absolute_slice<'a>(words: &'a [u32], base: u32, range: &Range<u32>) -> ContractResult<&'a [u32]> {
    let start = range.start.checked_sub(base).ok_or(ERR_CGM)? as usize;
    let end = range.end.checked_sub(base).ok_or(ERR_CGM)? as usize;
    words.get(start..end).ok_or(ERR_CGM)
}

pub(crate) fn read_gpu_words(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    words: Range<u32>,
    label: &'static str,
    metrics: Option<&crate::closed_loop_runtime::GpuMutableSlotReadbackCounters>,
    pool: &crate::ReusableReadbackPool,
) -> ContractResult<Vec<u32>> {
    read_gpu_word_ranges(device, queue, &[(source, words)], label, metrics, pool)?.pop().ok_or(ERR_UNAVAIL)
}

pub(crate) fn read_gpu_word_ranges(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sources: &[(&wgpu::Buffer, Range<u32>)],
    label: &'static str,
    metrics: Option<&crate::closed_loop_runtime::GpuMutableSlotReadbackCounters>,
    pool: &crate::ReusableReadbackPool,
) -> ContractResult<Vec<Vec<u32>>> {
    if sources.is_empty() {
        return Ok(Vec::new());
    }
    let mut size = 0_u64;
    let mut destinations = Vec::with_capacity(sources.len());
    for (source, words) in sources {
        let bytes = u64::from(words.end.checked_sub(words.start).filter(|&c| c > 0).ok_or(ERR_UNAVAIL)?) * 4;
        bail_if!(u64::from(words.end) * 4 > source.size(), ERR_UNAVAIL);
        let end = size.checked_add(bytes).filter(|&e| e <= device.limits().max_buffer_size).ok_or(ERR_UNAVAIL)?;
        destinations.push(size..end);
        size = end;
    }
    let (res, poll_ns, recv_ns) = pool.read_mapped(
        device,
        queue,
        size,
        label,
        |encoder, readback| {
            for ((source, words), dst) in sources.iter().zip(&destinations) {
                encoder.copy_buffer_to_buffer(
                    source,
                    u64::from(words.start) * 4,
                    readback,
                    dst.start,
                    dst.end - dst.start,
                );
            }
            Ok(())
        },
        |mapped| {
            Ok(destinations
                .iter()
                .map(|r| bytemuck::cast_slice::<u8, u32>(&mapped[r.start as usize..r.end as usize]).to_vec())
                .collect())
        },
    );
    if let Some(m) = metrics {
        m.record(size, poll_ns, recv_ns);
    }
    res.map_err(|_| ERR_UNAVAIL)
}

fn finite_f32_words(words: &[u32]) -> ContractResult<Vec<f32>> {
    let values: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
    bail_if!(values.iter().any(|v| !v.is_finite()), ContractError::NonFiniteFloat);
    Ok(values)
}

impl From<SleepReplayEvent> for GpuReplayEventRecord {
    fn from(e: SleepReplayEvent) -> Self {
        let l = e.modulator.lanes();
        GpuReplayEventRecord {
            sequence_id: split_u64(e.sequence_id.raw()),
            originating_tick: split_u64(e.originating_tick.raw()),
            frame_digest: split_u64x4(e.frame_digest.0),
            candidate_feature_digest: split_u64x2(e.candidate_feature_digest.0),
            action_id: e.action_id.raw(),
            family: u32::from(e.family.raw()),
            prediction_residual: l[0],
            pain: l[1],
            homeostatic_improvement: l[2],
            frustration: l[3],
            novelty: l[4],
            social_consequence: l[5],
            biochemical_appetitive: l[6],
            biochemical_aversive: l[7],
            reserved: [0; 2],
        }
    }
}

impl TryFrom<GpuReplayEventRecord> for SleepReplayEvent {
    type Error = ContractError;
    fn try_from(row: GpuReplayEventRecord) -> Result<Self, Self::Error> {
        bail_if!(row.reserved != [0; 2], ERR_CGM);
        let modulator = alife_core::NeuromodulatoryFrame::try_new([
            row.prediction_residual,
            row.pain,
            row.homeostatic_improvement,
            row.frustration,
            row.novelty,
            row.social_consequence,
            row.biochemical_appetitive,
            row.biochemical_aversive,
        ])?;
        Ok(SleepReplayEvent {
            sequence_id: ExperienceSequenceId(join_pair(row.sequence_id)),
            originating_tick: Tick::new(join_pair(row.originating_tick)),
            frame_digest: PerceptionFrameDigest(join_u32x8(row.frame_digest)),
            candidate_feature_digest: CandidateFeatureDigest(join_u32x4(row.candidate_feature_digest)),
            action_id: ActionId(row.action_id),
            family: CandidateActionFamily::try_from_raw(u8::try_from(row.family).map_err(|_| ERR_CGM)?)?,
            modulator,
        })
    }
}

#[test]
fn inherited_sleep_journal_hashes_identically_in_native_and_doubled_arenas() {
    use crate::closed_loop_buffers::GpuFixedClassArenaPlan;
    use alife_core::BrainCapacityClass;

    let source = BrainCapacityClass::n2048();
    let (events, samples) =
        (source.execution().max_replay_events(), source.execution().max_replay_eligibility_samples());
    let state = GpuSlotLearningStateRecord {
        replay_event_capacity: events,
        replay_sample_capacity: samples,
        replay_span_count: samples / events,
        ..GpuSlotLearningStateRecord::zeroed()
    };
    let spans: Vec<_> = (0..state.replay_span_count)
        .map(|i| GpuReplaySynapseSpanRecord {
            local_synapse_id: i,
            sample_start: i * events,
            sample_count: 0,
            reserved: 0,
        })
        .collect();
    let expected = replay_reset_digest(2, 0, 0, events, samples, &[], &[], &spans).unwrap();
    let ranges = GpuFixedClassArenaPlan::new(source, 2, 512 * 1024 * 1024).unwrap().slot_ranges(1).unwrap();
    let mut words = vec![0; ranges.mutable_state_words.len()];
    let local = |offset: u32| (offset - ranges.mutable_state_words.start) as usize;
    let start = local(ranges.layout.replay_span_words.start);
    let encoded = bytemuck::cast_slice::<_, u32>(&spans);
    words[start..start + encoded.len()].copy_from_slice(encoded);
    assert_eq!(replay_reset_digest_from_words(&words, &ranges, &state, 2).unwrap(), expected);
    for (range, len) in [
        (&ranges.layout.replay_event_words, events as usize * REPLAY_EVENT_WORDS),
        (&ranges.layout.replay_sample_words, samples as usize),
    ] {
        let end = local(range.start) + len;
        words[end - 1] = 1;
        assert_ne!(
            replay_reset_digest_from_words(&words, &ranges, &state, 2).unwrap(),
            expected,
            "last logical word was skipped"
        );
        words[end - 1] = 0;
        if end < local(range.end) {
            words[end] = 1;
            assert_eq!(replay_reset_digest_from_words(&words, &ranges, &state, 2), Err(ERR_CGM));
            words[end] = 0;
        }
    }
}
