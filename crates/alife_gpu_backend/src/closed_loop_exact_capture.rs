//! Nonblocking exact-population GPU checkpoint capture.
//!
//! Copies one immutable view of every admitted resident into one staging arena
//! and maps that arena once.

use std::{
    ops::Range,
    sync::mpsc::{self, TryRecvError},
};

use alife_core::{
    BrainClassId, BrainWorkReceipt, CanonicalDigestBuilder, ContractError, ContractResult, GpuConsolidationRequest,
    NeuralThrottleDecision, OrganismId, OutcomeCreditReplayKey, PhenotypeHash, Tick,
};

use crate::{
    closed_loop_buffers::{GpuBrainSlot, GpuFixedSlotRanges, GpuFixedSlotUpload},
    closed_loop_runtime::ResidentLearningBanks,
    GpuActivityRuntimeSnapshot, GpuBrainHandle, GpuClosedLoopBackend, GpuCompactCheckpointAuthorityV1,
    GpuPendingEligibilityRecord, GpuSleepStagingReceipt, GpuSlotLearningStateRecord, GpuV11Checkpoint,
    PendingEligibilityReceipt,
};

pub const GPU_EXACT_POPULATION_CAPTURE_SCHEMA_VERSION: u16 = 1;
const GPU_EXACT_POPULATION_SET_DIGEST_DOMAIN: &[u8] = b"alife.gpu.exact-population-set.v1";
const ERR_OWN: ContractError = ContractError::BrainOwnershipMismatch;
const ERR_CGM: ContractError = ContractError::ConsolidationGenerationMismatch;
const ERR_UNAVAIL: ContractError = ContractError::NeuralBackendUnavailable;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuExactPopulationCaptureMetricsV1 {
    pub gpu_copy_submissions: u64,
    pub map_operations: u64,
    pub poll_calls: u64,
    pub bytes_copied: u64,
    pub completed_captures: u64,
    pub released_staging_bytes: u64,
}

/// Backend-owned authority bound to one captured fixed-slot row.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuExactPopulationCaptureIdentityV1 {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub class_id: BrainClassId,
    pub phenotype_hash: PhenotypeHash,
    pub slot: u32,
    pub slot_generation: u32,
    /// Monotonic resident transaction epoch that also fences graph mutation.
    pub graph_epoch: u64,
    pub active_activation_side: u8,
    pub logical_dispatch_generation: u64,
    pub active_weight_generation: u64,
    pub active_weight_bank: u8,
    pub active_eligibility_generation: u64,
    pub inactive_eligibility_generation: u64,
    pub active_eligibility_bank: u8,
    pub replay_journal_generation: u64,
    pub replay_journal_cursor: u32,
    pub replay_journal_event_count: u32,
    pub transaction_generation: u64,
    pub activity_sequence_cursor: u64,
    pub brain_atp_q16: u32,
    pub last_world_atp_tick: Option<u64>,
    pub last_activity_dispatch_generation: u64,
    pub last_activity_frame_digest: [u64; 4],
    pub last_completed_gpu_time_ns: u64,
    pub last_throttle: Option<NeuralThrottleDecision>,
    pub last_work: Option<BrainWorkReceipt>,
    pub v11: GpuV11Checkpoint,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuExactPopulationCaptureRowV1 {
    identity: GpuExactPopulationCaptureIdentityV1,
    pub(crate) brain_slot: GpuBrainSlot,
    pub(crate) ranges: GpuFixedSlotRanges,
    pub(crate) last_learning_replay_key: Option<OutcomeCreditReplayKey>,
    pub(crate) pending_eligibility: Option<PendingEligibilityReceipt>,
    pub(crate) pending_eligibility_record: Option<GpuPendingEligibilityRecord>,
    activity_snapshot: GpuActivityRuntimeSnapshot,
    completed_sleep: Option<GpuExactCompletedSleepCaptureV1>,
    brain_slot_bytes: Vec<u8>,
    phenotype_identity_bytes: Vec<u8>,
    immutable_plan_bytes: Vec<u8>,
    immutable_weight_bytes: Vec<u8>,
    mutable_state_bytes: Vec<u8>,
}

impl GpuExactPopulationCaptureRowV1 {
    pub const fn identity(&self) -> &GpuExactPopulationCaptureIdentityV1 {
        &self.identity
    }
    alife_core::slice_getters! {
        brain_slot_bytes: &[u8],
        phenotype_identity_bytes: &[u8],
        immutable_plan_bytes: &[u8],
        immutable_weight_bytes: &[u8],
        mutable_state_bytes: &[u8],
    }
    pub const fn activity_snapshot(&self) -> &GpuActivityRuntimeSnapshot {
        &self.activity_snapshot
    }
    pub const fn completed_sleep(&self) -> Option<&GpuExactCompletedSleepCaptureV1> {
        self.completed_sleep.as_ref()
    }

    pub fn compact_checkpoint_authority(&self) -> ContractResult<GpuCompactCheckpointAuthorityV1> {
        let pending =
            self.pending_eligibility.map(crate::closed_loop_checkpoint::pending_parts_from_receipt).transpose()?;
        let id = &self.identity;
        GpuCompactCheckpointAuthorityV1::try_new(
            id.active_activation_side,
            id.logical_dispatch_generation,
            id.active_weight_generation,
            id.active_weight_bank,
            id.active_eligibility_generation,
            id.inactive_eligibility_generation,
            id.active_eligibility_bank,
            id.replay_journal_generation,
            id.replay_journal_cursor,
            id.replay_journal_event_count,
            id.transaction_generation,
            self.last_learning_replay_key,
            pending,
            id.v11.clone(),
        )
    }

    pub(crate) fn fixed_slot_upload(&self) -> ContractResult<GpuFixedSlotUpload> {
        let words = |b: &[u8]| bytemuck::try_cast_slice::<u8, u32>(b).map(<[u32]>::to_vec).map_err(|_| ERR_CGM);
        Ok(GpuFixedSlotUpload::from_existing_slot(
            self.brain_slot.clone(),
            self.ranges.clone(),
            words(&self.immutable_plan_bytes)?,
            words(&self.immutable_weight_bytes)?,
            words(&self.mutable_state_bytes)?,
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuExactCompletedSleepCaptureV1 {
    pub request: GpuConsolidationRequest,
    pub receipt: GpuSleepStagingReceipt,
    pub restored_completed: bool,
    pub(crate) restored_staging_digest: Option<[u64; 4]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuExactPopulationCaptureV1 {
    schema_version: u16,
    capture_transaction_generation: u64,
    population_set_digest: [u64; 4],
    checkpoint_tick: Tick,
    rows: Vec<GpuExactPopulationCaptureRowV1>,
    bytes_copied: u64,
}

impl GpuExactPopulationCaptureV1 {
    alife_core::copy_getters! {
        checkpoint_tick: Tick,
        capture_transaction_generation: u64,
        population_set_digest: [u64; 4],
    }
    pub fn rows(&self) -> &[GpuExactPopulationCaptureRowV1] {
        &self.rows
    }
    pub const fn bytes_copied(&self) -> u64 {
        self.bytes_copied
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuExactPopulationCaptureFailureStageV1 {
    DevicePoll,
    MapCallback,
    DecodeIdentity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuExactPopulationCaptureFailureV1 {
    pub capture_transaction_generation: u64,
    pub stage: GpuExactPopulationCaptureFailureStageV1,
}

pub enum GpuExactPopulationCapturePollV1 {
    Pending,
    Ready(GpuExactPopulationCaptureV1),
    Failed(GpuExactPopulationCaptureFailureV1),
}

#[derive(Debug, Clone)]
struct CapturedRowLayout {
    identity: GpuExactPopulationCaptureIdentityV1,
    brain_slot_model: GpuBrainSlot,
    ranges: GpuFixedSlotRanges,
    last_learning_replay_key: Option<OutcomeCreditReplayKey>,
    pending_eligibility: Option<PendingEligibilityReceipt>,
    pending_eligibility_record: Option<GpuPendingEligibilityRecord>,
    activity_snapshot: GpuActivityRuntimeSnapshot,
    completed_sleep: Option<GpuExactCompletedSleepCaptureV1>,
    expected_brain_slot_bytes: Vec<u8>,
    expected_phenotype_identity_bytes: Vec<u8>,
    brain_slot: Range<u64>,
    phenotype_identity: Range<u64>,
    immutable_plan: Range<u64>,
    immutable_weight: Range<u64>,
    mutable_state: Range<u64>,
    learning_state: Range<u64>,
}

pub struct GpuExactPopulationCaptureTicketV1 {
    backend_instance_id: std::num::NonZeroU64,
    capture_transaction_generation: u64,
    population_set_digest: [u64; 4],
    checkpoint_tick: Tick,
    staging: Option<wgpu::Buffer>,
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    rows: Vec<CapturedRowLayout>,
    staging_bytes: u64,
    completed: bool,
    failure: Option<GpuExactPopulationCaptureFailureV1>,
}

impl GpuExactPopulationCaptureTicketV1 {
    pub const fn gpu_copy_submissions(&self) -> u64 {
        if self.staging_bytes == 0 {
            0
        } else {
            1
        }
    }
    pub const fn map_operations(&self) -> u64 {
        self.gpu_copy_submissions()
    }
    alife_core::copy_getters! {
        staging_bytes: u64,
        capture_transaction_generation: u64,
        population_set_digest: [u64; 4],
    }
    pub fn retained_staging_bytes(&self) -> u64 {
        if self.staging.is_some() {
            self.staging_bytes
        } else {
            0
        }
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_decode_identity_failure_for_test(&mut self) {
        if let Some(row) = self.rows.first_mut() {
            row.identity.transaction_generation = row.identity.transaction_generation.saturating_add(1);
        }
    }
}

impl GpuClosedLoopBackend {
    /// A restored Completed sleep permit occupies a checkpoint transaction
    /// even though its capture already resides on disk.
    pub fn reserve_restored_recommit_generation(&mut self, generation: u64) -> ContractResult<()> {
        self.require_production()?;
        self.ensure_ready()?;
        bail_if!(
            generation != self.next_exact_population_capture_generation
                || !self.sleep_jobs.values().any(|job| job.restored_staging_digest.is_some()),
            ERR_CGM
        );
        self.next_exact_population_capture_generation = generation.checked_add(1).ok_or(ERR_CGM)?;
        Ok(())
    }

    pub fn exact_population_capture_metrics(&self) -> GpuExactPopulationCaptureMetricsV1 {
        self.exact_population_capture_metrics
    }

    pub fn validate_exact_population_residents(
        &self,
        handles: impl ExactSizeIterator<Item = GpuBrainHandle>,
    ) -> ContractResult<()> {
        bail_if!(handles.len() != self.organisms.len(), ERR_OWN);
        for (handle, resident) in handles.zip(self.organisms.values()) {
            bail_if!(handle != *resident, ERR_OWN);
            self.validate_handle_backend(handle)?;
            self.resident(handle)?;
        }
        Ok(())
    }

    pub fn submit_exact_population_capture(
        &mut self,
        checkpoint_tick: Tick,
        capture_transaction_generation: u64,
        handles: &[GpuBrainHandle],
    ) -> ContractResult<GpuExactPopulationCaptureTicketV1> {
        self.require_production()?;
        self.ensure_ready()?;
        bail_if!(
            capture_transaction_generation == 0
                || capture_transaction_generation != self.next_exact_population_capture_generation
                || handles.windows(2).any(|p| p[0].organism_id().raw() >= p[1].organism_id().raw()),
            ERR_OWN
        );
        let next_gen = capture_transaction_generation.checked_add(1).ok_or(ERR_UNAVAIL)?;
        self.validate_exact_population_residents(handles.iter().copied())?;
        let population_set_digest = population_set_digest(handles);

        if handles.is_empty() {
            let (_, receiver) = mpsc::channel();
            self.next_exact_population_capture_generation = next_gen;
            return Ok(GpuExactPopulationCaptureTicketV1 {
                backend_instance_id: self.backend_instance_id,
                capture_transaction_generation,
                population_set_digest,
                checkpoint_tick,
                staging: None,
                receiver,
                rows: Vec::new(),
                staging_bytes: 0,
                completed: false,
                failure: None,
            });
        }

        let mut cursor = 0_u64;
        let mut rows = Vec::with_capacity(handles.len());
        for &handle in handles {
            let bucket = self.bucket_for_handle(handle)?;
            let resident = bucket.slots.get(handle.slot() as usize).and_then(Option::as_ref).ok_or(ERR_OWN)?;
            let active_activation_side = bucket
                .pipelines
                .slot_active_side(handle.slot(), handle.generation())
                .map_err(super::closed_loop_runtime::map_gpu_contract_error)?;
            let activity_snapshot = self.snapshot_activity_state(handle)?;
            let mut matching_sleep = self.sleep_jobs.values().filter(|j| j.handle == handle);
            let completed_sleep = matching_sleep.next().map(|j| GpuExactCompletedSleepCaptureV1 {
                request: j.request,
                receipt: j.receipt,
                restored_completed: j.restored_staging_digest.is_some(),
                restored_staging_digest: j.restored_staging_digest,
            });
            bail_if!(matching_sleep.next().is_some(), ERR_CGM);
            let b = resident.banks;
            let identity = GpuExactPopulationCaptureIdentityV1 {
                schema_version: GPU_EXACT_POPULATION_CAPTURE_SCHEMA_VERSION,
                organism_id: handle.organism_id(),
                class_id: handle.class_id(),
                phenotype_hash: handle.phenotype_hash(),
                slot: handle.slot(),
                slot_generation: handle.generation(),
                graph_epoch: b.transaction_generation,
                active_activation_side,
                logical_dispatch_generation: resident.logical_dispatch_generation,
                active_weight_generation: b.active_weight_generation,
                active_weight_bank: b.active_weight_bank,
                active_eligibility_generation: b.active_eligibility_generation,
                inactive_eligibility_generation: b.inactive_eligibility_generation,
                active_eligibility_bank: b.active_eligibility_bank,
                replay_journal_generation: b.replay_journal_generation,
                replay_journal_cursor: b.replay_journal_cursor,
                replay_journal_event_count: b.replay_journal_event_count,
                transaction_generation: b.transaction_generation,
                activity_sequence_cursor: resident.activity_sequence_cursor,
                brain_atp_q16: resident.brain_atp_q16,
                last_world_atp_tick: resident.last_world_atp_tick,
                last_activity_dispatch_generation: activity_snapshot.pressure.map_or(0, |p| p.dispatch_generation),
                last_activity_frame_digest: activity_snapshot.pressure.map_or([0; 4], |p| p.frame_digest),
                last_completed_gpu_time_ns: resident.last_completed_gpu_time_ns,
                last_throttle: activity_snapshot.throttle.clone(),
                last_work: activity_snapshot.work.clone(),
                v11: resident.v11.checkpoint(),
            };
            validate_capture_identity(&identity)?;
            let r = &resident.ranges;
            let brain_slot = reserve_destination(&r.brain_slot_bytes, &mut cursor)?;
            let phenotype_identity = reserve_destination(&r.identity_bytes, &mut cursor)?;
            let immutable_plan = reserve_destination(&words_to_bytes(&r.immutable_plan_words)?, &mut cursor)?;
            let immutable_weight = reserve_destination(&words_to_bytes(&r.immutable_weight_words)?, &mut cursor)?;
            let mutable_state = reserve_destination(&words_to_bytes(&r.mutable_state_words)?, &mut cursor)?;
            let learning_state =
                destination_subrange(&mutable_state, r.mutable_state_words.start, &r.layout.learning_state_words)?;
            rows.push(CapturedRowLayout {
                identity,
                brain_slot_model: resident.brain_slot.clone(),
                ranges: r.clone(),
                last_learning_replay_key: resident.learning_sequence_guard.last_committed(),
                pending_eligibility: resident.pending_eligibility,
                pending_eligibility_record: resident.pending_eligibility_record,
                activity_snapshot,
                completed_sleep,
                expected_brain_slot_bytes: bytemuck::bytes_of(resident.brain_slot.record()).to_vec(),
                expected_phenotype_identity_bytes: bytemuck::bytes_of(resident.brain_slot.identity()).to_vec(),
                brain_slot,
                phenotype_identity,
                immutable_plan,
                immutable_weight,
                mutable_state,
                learning_state,
            });
        }
        bail_if!(cursor == 0 || cursor > self.device.limits().max_buffer_size, ERR_UNAVAIL);
        let staging =
            self.exact_capture_staging_pool.take(&self.device, cursor, "alife-exact-population-checkpoint-staging-v1");
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("alife-exact-population-checkpoint-copy-v1"),
        });
        for (&handle, layout) in handles.iter().zip(&rows) {
            let bucket = self.bucket_for_handle(handle)?;
            let resident = bucket.slots.get(handle.slot() as usize).and_then(Option::as_ref).ok_or(ERR_OWN)?;
            record_row_copies(&mut encoder, &bucket.buffers.neural_buffers(), &resident.ranges, &staging, layout)?;
        }
        let command = encoder.finish();
        let (sender, receiver) = mpsc::channel();
        command.map_buffer_on_submit(&staging, wgpu::MapMode::Read, 0..cursor, move |res| {
            let _ = sender.send(res);
        });
        self.queue.submit(Some(command));
        self.next_exact_population_capture_generation = next_gen;
        let m = &mut self.exact_population_capture_metrics;
        m.gpu_copy_submissions = m.gpu_copy_submissions.saturating_add(1);
        m.map_operations = m.map_operations.saturating_add(1);
        m.bytes_copied = m.bytes_copied.saturating_add(cursor);
        Ok(GpuExactPopulationCaptureTicketV1 {
            backend_instance_id: self.backend_instance_id,
            capture_transaction_generation,
            population_set_digest,
            checkpoint_tick,
            staging: Some(staging),
            receiver,
            rows,
            staging_bytes: cursor,
            completed: false,
            failure: None,
        })
    }

    pub fn poll_exact_population_capture(
        &mut self,
        ticket: &mut GpuExactPopulationCaptureTicketV1,
    ) -> ContractResult<GpuExactPopulationCapturePollV1> {
        use GpuExactPopulationCaptureFailureStageV1 as Stage;
        self.ensure_ready()?;
        bail_if!(ticket.backend_instance_id != self.backend_instance_id, ERR_OWN);
        if let Some(failure) = ticket.failure {
            return Ok(GpuExactPopulationCapturePollV1::Failed(failure));
        }
        bail_if!(ticket.completed, ERR_OWN);
        self.exact_population_capture_metrics.poll_calls =
            self.exact_population_capture_metrics.poll_calls.saturating_add(1);
        if ticket.rows.is_empty() {
            return Ok(self.finish_exact_capture(ticket, Vec::new(), 0));
        }
        if self.device.poll(wgpu::PollType::Poll).is_err() {
            return Ok(self.fail_exact_population_capture(ticket, Stage::DevicePoll));
        }
        match ticket.receiver.try_recv() {
            Err(TryRecvError::Empty) => return Ok(GpuExactPopulationCapturePollV1::Pending),
            Err(TryRecvError::Disconnected) | Ok(Err(_)) => {
                return Ok(self.fail_exact_population_capture(ticket, Stage::MapCallback));
            }
            Ok(Ok(())) => {}
        }
        let staging = ticket.staging.take().ok_or(ERR_OWN)?;
        let Ok(mapped) = staging.slice(..ticket.staging_bytes).get_mapped_range() else {
            ticket.staging = Some(staging);
            return Ok(self.fail_exact_population_capture(ticket, Stage::MapCallback));
        };
        let decoded = ticket.rows.iter().map(|layout| decode_row(&mapped, layout)).collect::<Result<Vec<_>, _>>();
        drop(mapped);
        staging.unmap();
        self.exact_capture_staging_pool.put(staging);
        self.exact_population_capture_metrics.released_staging_bytes =
            self.exact_population_capture_metrics.released_staging_bytes.saturating_add(ticket.staging_bytes);
        let Ok(rows) = decoded else {
            return Ok(self.fail_exact_population_capture(ticket, Stage::DecodeIdentity));
        };
        let bytes = ticket.staging_bytes;
        Ok(self.finish_exact_capture(ticket, rows, bytes))
    }

    fn finish_exact_capture(
        &mut self,
        ticket: &mut GpuExactPopulationCaptureTicketV1,
        rows: Vec<GpuExactPopulationCaptureRowV1>,
        bytes_copied: u64,
    ) -> GpuExactPopulationCapturePollV1 {
        ticket.completed = true;
        self.exact_population_capture_metrics.completed_captures =
            self.exact_population_capture_metrics.completed_captures.saturating_add(1);
        GpuExactPopulationCapturePollV1::Ready(GpuExactPopulationCaptureV1 {
            schema_version: GPU_EXACT_POPULATION_CAPTURE_SCHEMA_VERSION,
            capture_transaction_generation: ticket.capture_transaction_generation,
            population_set_digest: ticket.population_set_digest,
            checkpoint_tick: ticket.checkpoint_tick,
            rows,
            bytes_copied,
        })
    }

    fn fail_exact_population_capture(
        &mut self,
        ticket: &mut GpuExactPopulationCaptureTicketV1,
        stage: GpuExactPopulationCaptureFailureStageV1,
    ) -> GpuExactPopulationCapturePollV1 {
        if let Some(staging) = ticket.staging.take() {
            staging.unmap();
            self.exact_population_capture_metrics.released_staging_bytes =
                self.exact_population_capture_metrics.released_staging_bytes.saturating_add(ticket.staging_bytes);
        }
        let failure = GpuExactPopulationCaptureFailureV1 {
            capture_transaction_generation: ticket.capture_transaction_generation,
            stage,
        };
        ticket.completed = true;
        ticket.failure = Some(failure);
        GpuExactPopulationCapturePollV1::Failed(failure)
    }
}

fn validate_capture_identity(id: &GpuExactPopulationCaptureIdentityV1) -> ContractResult<()> {
    id.organism_id.validate()?;
    alife_core::reject_if(
        id.schema_version != GPU_EXACT_POPULATION_CAPTURE_SCHEMA_VERSION
            || id.slot_generation == 0
            || id.graph_epoch == 0
            || id.active_activation_side > 1
            || id.logical_dispatch_generation == 0
            || id.active_weight_generation == 0
            || id.active_weight_bank > 1
            || id.active_eligibility_generation == 0
            || id.active_eligibility_bank > 1
            || id.replay_journal_generation == 0
            || id.transaction_generation == 0
            || id.graph_epoch != id.transaction_generation,
        ERR_CGM,
    )
}

fn words_to_bytes(words: &Range<u32>) -> ContractResult<Range<u64>> {
    Ok(u64::from(words.start).checked_mul(4).ok_or(ERR_UNAVAIL)?
        ..u64::from(words.end).checked_mul(4).ok_or(ERR_UNAVAIL)?)
}

fn destination_subrange(dst: &Range<u64>, base: u32, sub: &Range<u32>) -> ContractResult<Range<u64>> {
    let rel = |w: u32| w.checked_sub(base).and_then(|v| u64::from(v).checked_mul(4)).ok_or(ERR_UNAVAIL);
    let start = dst.start.checked_add(rel(sub.start)?).ok_or(ERR_UNAVAIL)?;
    let end = dst.start.checked_add(rel(sub.end)?).filter(|&end| end <= dst.end).ok_or(ERR_UNAVAIL)?;
    Ok(start..end)
}

fn population_set_digest(handles: &[GpuBrainHandle]) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(GPU_EXACT_POPULATION_SET_DIGEST_DOMAIN);
    digest.write_sequence_len(handles.len());
    for h in handles {
        digest.write_u64(h.organism_id().raw());
        digest.write_u16(h.class_id().raw());
        digest.write_u32(h.slot());
        digest.write_u32(h.generation());
        for w in h.phenotype_hash().0 {
            digest.write_u64(w);
        }
    }
    digest.finish256()
}

fn reserve_destination(source: &Range<u64>, cursor: &mut u64) -> ContractResult<Range<u64>> {
    let size = source.end.checked_sub(source.start).filter(|&s| s > 0 && s % 4 == 0).ok_or(ERR_UNAVAIL)?;
    let start = *cursor;
    let end = start.checked_add(size).ok_or(ERR_UNAVAIL)?;
    *cursor = end;
    Ok(start..end)
}

fn record_row_copies(
    encoder: &mut wgpu::CommandEncoder,
    buffers: &[&wgpu::Buffer; 7],
    ranges: &GpuFixedSlotRanges,
    staging: &wgpu::Buffer,
    layout: &CapturedRowLayout,
) -> ContractResult<()> {
    for ((src, sr), dst) in [
        ((buffers[0], ranges.brain_slot_bytes.clone()), &layout.brain_slot),
        ((buffers[1], ranges.identity_bytes.clone()), &layout.phenotype_identity),
        ((buffers[2], words_to_bytes(&ranges.immutable_plan_words)?), &layout.immutable_plan),
        ((buffers[3], words_to_bytes(&ranges.immutable_weight_words)?), &layout.immutable_weight),
        ((buffers[6], words_to_bytes(&ranges.mutable_state_words)?), &layout.mutable_state),
    ] {
        let size = sr.end.checked_sub(sr.start).ok_or(ERR_UNAVAIL)?;
        bail_if!(dst.end.checked_sub(dst.start) != Some(size), ERR_UNAVAIL);
        encoder.copy_buffer_to_buffer(src, sr.start, staging, dst.start, size);
    }
    Ok(())
}

fn decode_row(mapped: &[u8], layout: &CapturedRowLayout) -> ContractResult<GpuExactPopulationCaptureRowV1> {
    let take = |r: &Range<u64>| -> ContractResult<Vec<u8>> {
        let (s, end) =
            (usize::try_from(r.start).map_err(|_| ERR_UNAVAIL)?, usize::try_from(r.end).map_err(|_| ERR_UNAVAIL)?);
        mapped.get(s..end).map(<[u8]>::to_vec).ok_or(ERR_UNAVAIL)
    };
    let brain_slot_bytes = take(&layout.brain_slot)?;
    let phenotype_identity_bytes = take(&layout.phenotype_identity)?;
    bail_if!(
        brain_slot_bytes != layout.expected_brain_slot_bytes
            || phenotype_identity_bytes != layout.expected_phenotype_identity_bytes,
        ERR_OWN
    );
    let ls_bytes = take(&layout.learning_state)?;
    bail_if!(ls_bytes.len() != std::mem::size_of::<GpuSlotLearningStateRecord>(), ERR_CGM);
    let ls = bytemuck::pod_read_unaligned::<GpuSlotLearningStateRecord>(&ls_bytes);
    bail_if!(!ResidentLearningBanks::from_capture_identity(&layout.identity).matches_record(&ls), ERR_CGM);
    Ok(GpuExactPopulationCaptureRowV1 {
        identity: layout.identity.clone(),
        brain_slot: layout.brain_slot_model.clone(),
        ranges: layout.ranges.clone(),
        last_learning_replay_key: layout.last_learning_replay_key,
        pending_eligibility: layout.pending_eligibility,
        pending_eligibility_record: layout.pending_eligibility_record,
        activity_snapshot: layout.activity_snapshot.clone(),
        completed_sleep: layout.completed_sleep.clone(),
        brain_slot_bytes,
        phenotype_identity_bytes,
        immutable_plan_bytes: take(&layout.immutable_plan)?,
        immutable_weight_bytes: take(&layout.immutable_weight)?,
        mutable_state_bytes: take(&layout.mutable_state)?,
    })
}
