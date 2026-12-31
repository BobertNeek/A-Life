//! WGSL perception, recurrent, selection and eligibility dispatch with bounded readback.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU64,
    sync::{mpsc, Arc},
};

use alife_core::{
    reject_if, ActionKind, BrainCapacityClass, BrainPhenotype, Confidence, LanguageTokenId, NeuralThrottleDecision,
    PerceptionFrame, SchemaVersions, SpeechActKind, SpeechMotorPayload, CANDIDATE_FEATURE_COUNT, MAX_ACTION_CANDIDATES,
};
use bytemuck::Zeroable;

use crate::{
    add_u32, add_usize, join_pair, join_u64, mul_u32, mul_usize, phenotype_hash_from_gpu_words, split_u64x2, to_u32,
    to_usize, GpuActivityDispatchHeader, GpuBrainSlot, GpuCandidateMemoryRecord, GpuCandidateRecord,
    GpuClosedLoopError, GpuCognitiveProjectionRecord, GpuEligibilityDiscardRecord, GpuFastPlasticityCommitRecord,
    GpuFixedClassArenaBuffers, GpuLearningHeader, GpuMemoryContextDispatchReceipt, GpuMemoryContextHeader,
    GpuMemoryContextUpload, GpuNeuralReceptorEffectsRecord, GpuOutcomeCreditRecord, GpuPendingEligibilityRecord,
    GpuPerceptionHeader, GpuPerceptionUpload, GpuResult, GpuSelectionRecord, GpuSpeechPayloadRecord,
    CLOSED_LOOP_ELIGIBILITY_WGSL, CLOSED_LOOP_MEMORY_CONTEXT_WGSL, GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
    GPU_FAST_PLASTICITY_COMMIT_BYTES, GPU_FAST_PLASTICITY_COMMIT_WORDS, GPU_LEARNING_HEADER_WORDS,
    GPU_OUTCOME_CREDIT_WORDS,
};

const BAD: GpuClosedLoopError = GpuClosedLoopError::MalformedUpload;
const CAP: GpuClosedLoopError = GpuClosedLoopError::CapacityExceeded;
const STALE: GpuClosedLoopError = GpuClosedLoopError::StaleOrForeignHandle;
const FAIL: GpuClosedLoopError = GpuClosedLoopError::SubmissionFailed;

pub const GPU_PERCEPTION_DISPATCH_ROW_WORDS: usize = 272;
pub const GPU_ACTIVE_DISPATCH_ROW_WORDS: usize = GPU_PERCEPTION_DISPATCH_ROW_WORDS
    + GPU_LEARNING_HEADER_WORDS
    + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS
    + crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS;
const GPU_PERCEPTION_HEADER_WORDS: usize = 16;
const GPU_CANDIDATE_RECORD_WORDS: usize = 8;
const WORKGROUP_SIZE: u32 = 64;
const GPU_REQUIRED_MAX_BUFFER_WORDS: usize = 268_435_456 / 4;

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
pub const CLOSED_LOOP_PLASTICITY_WGSL: &str =
    concat!(include_str!("../shaders/closed_loop_abi.wgsl"), include_str!("../shaders/closed_loop_plasticity.wgsl"));
pub const CLOSED_LOOP_CONSOLIDATE_WGSL: &str =
    concat!(include_str!("../shaders/closed_loop_abi.wgsl"), include_str!("../shaders/closed_loop_consolidate.wgsl"));
pub const CLOSED_LOOP_REPLAY_LEARNING_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_replay_learning.wgsl")
);

fn base_learning_header(
    slot: &GpuBrainSlot,
    active_activation_side: u32,
    dispatch_gen: [u32; 2],
    selection_offset: u32,
    decoder_synapse_count: u32,
) -> GpuLearningHeader {
    let rec = slot.record();
    GpuLearningHeader {
        schema_version: u32::from(SchemaVersions::CURRENT.learning.raw()),
        class_id: rec.class_id,
        slot: rec.slot,
        slot_generation: rec.slot_generation,
        brain_slot_index: slot.brain_slot_index(),
        active_activation_side,
        dispatch_generation_lo: dispatch_gen[0],
        dispatch_generation_hi: dispatch_gen[1],
        candidate_count: 0,
        candidate_offset: 0,
        decoder_learning_input_offset: 0,
        selection_offset,
        outcome_offset: 0,
        recurrent_synapse_count: rec.recurrent_synapse_count,
        decoder_synapse_count,
        decoder_input_stride: 0,
        pending_eligibility_offset: slot.word_ranges().pending_eligibility_words.start,
        scheduled_tile_visits: 0,
        scheduled_synapse_ops: 0,
        scheduled_work_checksum: 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchLifecycleStage {
    Built,
    EncodeRecorded,
    RecurrentRecorded,
    SelectionRecorded,
    EligibilityRecorded,
}

/// Borrow a mapped result in place. Release the view before unmapping, even
/// when a malformed row causes an early return from the decoder.
fn decode_readback<T, E>(
    buffer: &wgpu::Buffer,
    bytes: u64,
    map_err: E,
    decode: impl FnOnce(&[u32]) -> Result<T, E>,
) -> Result<T, E> {
    let result = {
        let view = buffer.slice(..bytes).get_mapped_range().map_err(|_| {
            buffer.unmap();
            map_err
        })?;
        decode(bytemuck::cast_slice(&view))
    };
    buffer.unmap();
    result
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
        Self { query_set, resolve_buffer, readback_buffer }
    }

    pub(crate) fn pass_writes(&self) -> wgpu::ComputePassTimestampWrites<'a> {
        wgpu::ComputePassTimestampWrites {
            query_set: self.query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    pub(crate) fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(self.query_set, 0..2, self.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(self.resolve_buffer, 0, self.readback_buffer, 0, 16);
    }

    pub(crate) fn begin(&self, encoder: &mut wgpu::CommandEncoder) {
        let _ts = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("closed-loop-fast-plasticity-timestamp-start"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: self.query_set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: None,
            }),
        });
    }

    pub(crate) fn finish(&self, encoder: &mut wgpu::CommandEncoder) {
        {
            let _ts = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-fast-plasticity-timestamp-end"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: self.query_set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                }),
            });
        }
        self.resolve(encoder);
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
    fn ensure_healthy(&self) -> GpuResult<()> {
        reject_if(self.poisoned_nonce.is_some(), FAIL)
    }

    fn pending_mut(&mut self, nonce: u64) -> GpuResult<&mut PendingBatchAuthority> {
        self.ensure_healthy()?;
        self.pending.as_mut().filter(|p| p.nonce == nonce).ok_or(STALE)
    }

    fn require_stage(&self, nonce: u64, stage: BatchLifecycleStage) -> GpuResult<()> {
        self.ensure_healthy()?;
        reject_if(self.pending != Some(PendingBatchAuthority { nonce, stage }), BAD)
    }

    fn begin(&mut self, nonce: u64) -> GpuResult<()> {
        self.ensure_healthy()?;
        bail_if!(self.pending.is_some(), BAD);
        self.pending = Some(PendingBatchAuthority { nonce, stage: BatchLifecycleStage::Built });
        Ok(())
    }

    fn transition(&mut self, nonce: u64, expected: BatchLifecycleStage, next: BatchLifecycleStage) -> GpuResult<()> {
        let pending = self.pending_mut(nonce)?;
        bail_if!(pending.stage != expected, BAD);
        pending.stage = next;
        Ok(())
    }

    fn recording_failed(&mut self, nonce: u64) -> GpuResult<()> {
        self.pending_mut(nonce)?.stage = BatchLifecycleStage::Built;
        Ok(())
    }

    fn submission_indeterminate(&mut self, nonce: u64) -> GpuResult<()> {
        let stage = self.pending_mut(nonce)?.stage;
        bail_if!(
            !matches!(
                stage,
                BatchLifecycleStage::RecurrentRecorded
                    | BatchLifecycleStage::SelectionRecorded
                    | BatchLifecycleStage::EligibilityRecorded
            ),
            BAD
        );
        self.poisoned_nonce = Some(nonce);
        Ok(())
    }

    fn abandon_unsubmitted(&mut self, nonce: u64) -> GpuResult<()> {
        bail_if!(self.pending_mut(nonce)?.stage != BatchLifecycleStage::Built, BAD);
        self.pending = None;
        Ok(())
    }

    fn submission_succeeded(&mut self, nonce: u64, final_sides: &[(u32, u32, u32)]) -> GpuResult<()> {
        bail_if!(self.pending_mut(nonce)?.stage != BatchLifecycleStage::EligibilityRecorded, BAD);
        for &(slot, generation, side) in final_sides {
            self.active_sides.insert((slot, generation), side);
        }
        self.pending = None;
        Ok(())
    }

    fn retire_active_side(&mut self, slot: u32, generation: u32) -> GpuResult<()> {
        self.ensure_healthy()?;
        bail_if!(self.pending.is_some(), BAD);
        self.active_sides.remove(&(slot, generation));
        Ok(())
    }
}

pub(crate) struct GpuFastPlasticityBatchEntry<'a> {
    pub developmental_plasticity: &'a crate::GpuDevelopmentalPlasticity,
    pub slot: &'a GpuBrainSlot,
    pub pending: &'a GpuPendingEligibilityRecord,
    pub outcome: GpuOutcomeCreditRecord,
    pub active_weight_generation: u64,
    pub replay_generation: u64,
    pub transaction_generation: u64,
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
        Self { frame, slot, phenotype, activity, memory_upload: None, active_eligibility_generation: 1 }
    }

    pub const fn with_memory(
        frame: &'a PerceptionFrame,
        slot: &'a GpuBrainSlot,
        phenotype: &'a BrainPhenotype,
        activity: &'a NeuralThrottleDecision,
        memory_upload: &'a GpuMemoryContextUpload,
    ) -> Self {
        Self { frame, slot, phenotype, activity, memory_upload: Some(memory_upload), active_eligibility_generation: 1 }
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
        self.0.store(max_neurons, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "training-rollout")]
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
    #[cfg(feature = "training-rollout")]
    candidate_logit_offsets: Vec<u32>,
    #[cfg(feature = "training-rollout")]
    training_decoder_input_offsets: Vec<u32>,
    #[cfg(feature = "training-rollout")]
    training_decoder_input_words: Vec<u32>,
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
    ) -> GpuResult<()> {
        bail_if!(
            configs.len() != self.headers.len()
                || self
                    .frame_payload_words
                    .len()
                    .checked_add(configs.len() * 11)
                    .is_none_or(|n| n > capacity || n >= 0x8000_0000)
                || self
                    .headers
                    .iter()
                    .zip(&self.joint_motor_modes)
                    .any(|(h, mode)| h.reserved != 0 || h.candidate_count == 0 || h.candidate_count > 32 || *mode == 0)
                || configs.iter().any(|c| c.validate().is_err()),
            GpuClosedLoopError::MalformedUpload
        );
        for (row, config) in configs.iter().enumerate() {
            let offset = self.frame_payload_words.len() as u32;
            self.frame_payload_words.extend([
                config.seed,
                config.counter,
                config.temperature.to_bits(),
                u32::from(config.demonstrator.is_some()),
                config.demonstrator.map_or(u32::MAX, |a| u32::from(a.representative_index)),
            ]);
            self.frame_payload_words.extend(config.demonstrator.map_or([u16::MAX; 6], |a| a.motor_indices).map(|i| {
                if i == u16::MAX {
                    u32::MAX
                } else {
                    u32::from(i)
                }
            }));
            self.training_decoder_input_offsets[row] = self.learning_headers[row].decoder_learning_input_offset;
            self.training_decoder_input_words[row] =
                self.headers[row].candidate_count * self.learning_headers[row].decoder_input_stride;
            self.headers[row].reserved = offset | crate::training_rollout::TRAINING_PAYLOAD_TAG;
            self.dispatch_header_words[row * GPU_ACTIVE_DISPATCH_ROW_WORDS + 15] = self.headers[row].reserved;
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
    ) -> GpuResult<Self> {
        bail_if!(entries.is_empty(), GpuClosedLoopError::CapacityExceeded);
        let dispatch_words = mul_usize(entries.len(), GPU_ACTIVE_DISPATCH_ROW_WORDS)?;
        let base_usize = frame_base_words as usize;
        bail_if!(
            dispatch_words > GPU_REQUIRED_MAX_BUFFER_WORDS
                || dispatch_words > dispatch_capacity_words
                || base_usize > GPU_REQUIRED_MAX_BUFFER_WORDS
                || base_usize > frame_payload_capacity_words,
            GpuClosedLoopError::CapacityExceeded
        );
        let n = entries.len();
        let mut dispatch_header_words = vec![0_u32; dispatch_words];
        let mut frame_payload_words =
            Vec::with_capacity(base_usize.saturating_add(n.saturating_mul(2560)).min(frame_payload_capacity_words));
        frame_payload_words.resize(base_usize, 0);
        let (mut frame_payload_row_ends, mut headers, mut learning_headers, mut activity_headers) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut pending_templates, mut candidate_exploration_identities, mut memory_context_bindings) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut seen_slots = BTreeSet::new();
        let class_id = entries[0].slot.record().class_id;

        for (row, entry) in entries.iter().enumerate() {
            let slot_rec = entry.slot.record();
            bail_if!(
                slot_rec.class_id != class_id
                    || slot_rec.slot_generation == 0
                    || !seen_slots.insert(entry.slot.brain_slot_index()),
                GpuClosedLoopError::StaleOrForeignHandle
            );
            bail_if!(entry.frame.candidates().len() > MAX_ACTION_CANDIDATES, GpuClosedLoopError::CapacityExceeded);
            let side =
                active_sides.get(&(entry.slot.brain_slot_index(), slot_rec.slot_generation)).copied().unwrap_or(0);
            let mut upload = GpuPerceptionUpload::try_from_frame(entry.frame, entry.slot, side)?;
            let row_base = mul_usize(row, GPU_ACTIVE_DISPATCH_ROW_WORDS)?;
            upload.rebase(to_u32(row_base)?, to_u32(frame_payload_words.len())?)?;
            if let Some(memory) = entry.memory_upload {
                memory.validate_borrowed_for_batch(entry.frame, entry.slot)?;
            }
            let memory_upload = entry.memory_upload;
            let cand_words = mul_usize(upload.candidates.len(), GPU_CANDIDATE_RECORD_WORDS)?;
            if add_usize(GPU_PERCEPTION_HEADER_WORDS, cand_words)? > GPU_PERCEPTION_DISPATCH_ROW_WORDS {
                return Err(GpuClosedLoopError::CapacityExceeded);
            }
            dispatch_header_words[row_base..row_base + GPU_PERCEPTION_HEADER_WORDS]
                .copy_from_slice(upload.header.words());
            for (ci, c) in upload.candidates.iter().enumerate() {
                let s = row_base + GPU_PERCEPTION_HEADER_WORDS + ci * GPU_CANDIDATE_RECORD_WORDS;
                dispatch_header_words[s..s + GPU_CANDIDATE_RECORD_WORDS].copy_from_slice(c.words());
            }
            let memory_record_words = memory_upload
                .map_or(Ok(0), |m| mul_usize(m.records.len(), crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS))?;
            let cognitive_record_words = memory_upload.map_or(Ok(0), |m| {
                mul_usize(m.cognitive_records.len(), crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS)
            })?;
            let extra_words = [
                upload.frame_payload_words.len(),
                mul_usize(upload.candidates.len(), 4)?,
                crate::GPU_PENDING_ELIGIBILITY_WORDS,
                mul_usize(upload.candidates.len(), crate::GAME_EXPLORATION_IDENTITY_WORDS)?,
                memory_record_words,
                cognitive_record_words,
                if memory_upload.is_some() { crate::GPU_NEURAL_RECEPTOR_EFFECTS_WORDS } else { 0 },
                memory_upload.map_or(0, |m| m.blockage_support.len()),
            ];
            let payload_end = extra_words.into_iter().try_fold(frame_payload_words.len(), add_usize)?;
            if payload_end > GPU_REQUIRED_MAX_BUFFER_WORDS || payload_end > frame_payload_capacity_words {
                return Err(GpuClosedLoopError::CapacityExceeded);
            }
            let object_words =
                if entry.frame.sensor_profile() == alife_core::SensorProfile::GroundedTerrainObjectPortsV2 {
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
            let decoder_learning_input_offset =
                upload.candidates.first().map(|c| c.feature_offset).ok_or(GpuClosedLoopError::MalformedUpload)?;
            let decoder_input_stride = entry.slot.decoder_input_stride();
            let expected_digest_base = add_u32(
                decoder_learning_input_offset,
                mul_u32(to_u32(upload.candidates.len())?, decoder_input_stride)?,
            )?;
            if to_usize(expected_digest_base)? != frame_payload_words.len() {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
            if let Some(digests) = memory_upload
                .map(|m| &*m.candidate_feature_digests)
                .filter(|d| d.len() == entry.frame.candidates().len())
            {
                for d in digests {
                    frame_payload_words.extend_from_slice(&split_u64x2(d.0));
                }
            } else {
                for c in entry.frame.candidates() {
                    let d = c.feature_digest().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
                    frame_payload_words.extend_from_slice(&split_u64x2(d.0));
                }
            }
            frame_payload_words.extend_from_slice(&upload.frame_payload_words[context_start..]);
            upload.header.microstep_count = u32::from(entry.activity.microsteps);
            let pending_template_offset = to_u32(frame_payload_words.len())?;
            let final_side = upload.header.active_activation_side ^ (upload.header.microstep_count & 1);
            let active_activation_side = u8::try_from(final_side).map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            let staging_elig_gen =
                entry.active_eligibility_generation.checked_add(1).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let pending_template = GpuPendingEligibilityRecord::template(
                slot_rec.slot,
                slot_rec.slot_generation,
                active_activation_side,
                phenotype_hash_from_gpu_words(entry.slot.identity().phenotype_hash),
                entry.frame.organism_id(),
                dispatch_generation.get(),
                entry.frame.tick(),
                entry.frame.frame_digest(),
                entry.active_eligibility_generation,
                staging_elig_gen,
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            frame_payload_words.extend_from_slice(pending_template.words());
            let identities = if let Some(pre) = memory_upload
                .map(|m| &*m.candidate_exploration_identities)
                .filter(|ids| ids.len() == entry.frame.candidates().len())
            {
                pre.to_vec()
            } else {
                entry
                    .frame
                    .candidates()
                    .iter()
                    .map(crate::game_candidate_exploration_identity)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| GpuClosedLoopError::MalformedUpload)?
            };
            for id in &identities {
                frame_payload_words.extend_from_slice(id);
            }
            candidate_exploration_identities.push(identities);
            let (memory_header, memory_binding) = if let Some(memory) = memory_upload {
                let mem_off = to_u32(frame_payload_words.len())?;
                let cog_off = add_u32(mem_off, to_u32(memory_record_words)?)?;
                let rec_off = add_u32(cog_off, to_u32(cognitive_record_words)?)?;
                let (header, receipt) = memory.rebased_header_and_receipt(
                    upload.frame_binding,
                    mem_off,
                    upload.header.candidate_offset,
                    decoder_learning_input_offset,
                    rec_off,
                )?;
                for r in &memory.records {
                    frame_payload_words.extend_from_slice(r.words());
                }
                for r in &memory.cognitive_records {
                    frame_payload_words.extend_from_slice(r.words());
                }
                let rec = GpuNeuralReceptorEffectsRecord::try_from_effects(
                    memory.neural_receptor_effects.ok_or(GpuClosedLoopError::MalformedUpload)?,
                )?;
                frame_payload_words.extend_from_slice(rec.words());
                frame_payload_words.extend(memory.blockage_support.iter().map(|p| p.to_bits()));
                (Some(header), Some(receipt))
            } else {
                (None, None)
            };
            bail_if!(frame_payload_words.len() != payload_end, GpuClosedLoopError::MalformedUpload);
            upload.header.dispatch_generation_lo = dispatch_generation.get() as u32;
            upload.header.dispatch_generation_hi = (dispatch_generation.get() >> 32) as u32;
            let capacity = BrainCapacityClass::production_for_id(entry.phenotype.brain_class_id())
                .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            bail_if!(
                entry.activity.organism_id_raw != entry.frame.organism_id().raw()
                    || entry.activity.tick != entry.frame.tick().0
                    || entry.activity.dispatch_generation != dispatch_generation.get()
                    || entry.activity.frame_digest != entry.frame.frame_digest().0
                    || phenotype_hash_from_gpu_words(entry.slot.identity().phenotype_hash)
                        != entry.phenotype.phenotype_hash(),
                GpuClosedLoopError::MalformedUpload
            );
            let activity_header = GpuActivityDispatchHeader::try_from_decision(
                entry.activity,
                entry.phenotype,
                capacity.execution(),
                entry.slot,
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            dispatch_header_words[row_base..row_base + GPU_PERCEPTION_HEADER_WORDS]
                .copy_from_slice(upload.header.words());
            let decoder_synapse_count = slot_rec
                .synapse_count
                .checked_sub(slot_rec.recurrent_synapse_count)
                .ok_or(GpuClosedLoopError::MalformedUpload)?;
            let scheduled_work = crate::derive_executed_work(
                entry.phenotype,
                entry.activity.microsteps,
                &entry.activity.enabled_route_ids,
                upload.header.candidate_count,
                memory_header.as_ref().map_or(0, |h| h.candidate_count),
            )
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            let scheduled_tile_visits =
                u32::try_from(scheduled_work.tile_visits).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
            let scheduled_synapse_ops =
                u32::try_from(scheduled_work.synapse_ops).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
            let learning_header = GpuLearningHeader {
                candidate_count: upload.header.candidate_count,
                candidate_offset: upload.header.candidate_offset,
                decoder_learning_input_offset,
                outcome_offset: pending_template_offset,
                decoder_input_stride,
                scheduled_tile_visits,
                scheduled_synapse_ops,
                scheduled_work_checksum: activity_header
                    .scheduled_work_checksum(scheduled_tile_visits, scheduled_synapse_ops),
                ..base_learning_header(
                    entry.slot,
                    final_side,
                    crate::split_u64(dispatch_generation.get()),
                    slot_rec.selection_offset,
                    decoder_synapse_count,
                )
            };
            let learning_start = row_base + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
            dispatch_header_words[learning_start..learning_start + GPU_LEARNING_HEADER_WORDS]
                .copy_from_slice(learning_header.words());
            if let Some(header) = &memory_header {
                let s = learning_start + GPU_LEARNING_HEADER_WORDS;
                dispatch_header_words[s..s + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS].copy_from_slice(header.words());
            }
            let act_start = learning_start + GPU_LEARNING_HEADER_WORDS + crate::GPU_MEMORY_CONTEXT_HEADER_WORDS;
            dispatch_header_words[act_start..act_start + crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS]
                .copy_from_slice(activity_header.words());
            frame_payload_row_ends.push(payload_end);
            headers.push(upload.header);
            learning_headers.push(learning_header);
            activity_headers.push(activity_header);
            pending_templates.push(pending_template);
            memory_context_bindings.push(memory_binding);
        }

        Ok(Self {
            headers,
            joint_motor_modes: entries.iter().map(|e| e.slot.record().reserved[0]).collect(),
            learning_headers,
            activity_headers,
            pending_templates,
            candidate_exploration_identities,
            frame_payload_row_ends,
            dispatch_header_words,
            frame_payload_words,
            bucket_ownership_token,
            authority_nonce,
            selection_offsets: entries.iter().map(|e| e.slot.record().selection_offset).collect(),
            speech_payload_offsets: entries.iter().map(|e| e.slot.word_ranges().speech_payload_words.start).collect(),
            #[cfg(feature = "training-rollout")]
            candidate_logit_offsets: entries.iter().map(|e| e.slot.record().candidate_logit_offset).collect(),
            #[cfg(feature = "training-rollout")]
            training_decoder_input_offsets: vec![0; n],
            #[cfg(feature = "training-rollout")]
            training_decoder_input_words: vec![0; n],
            memory_context_bindings,
            object_input_counts: entries
                .iter()
                .map(|e| {
                    if e.frame.sensor_profile() == alife_core::SensorProfile::GroundedTerrainObjectPortsV2 {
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
    alife_core::slice_getters! {
        headers: &[GpuPerceptionHeader],
        learning_headers: &[GpuLearningHeader],
        activity_headers: &[GpuActivityDispatchHeader],
        dispatch_header_words: &[u32],
        frame_payload_words: &[u32],
        memory_context_bindings: &[Option<GpuMemoryContextDispatchReceipt>],
    }

    #[cfg(feature = "training-rollout")]
    pub(crate) fn selector_diagnostic_bytes(&self) -> GpuResult<u64> {
        let logit_words = self
            .headers
            .iter()
            .try_fold(0_u64, |acc, h| acc.checked_add(u64::from(h.candidate_count)))
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let detail_words = self
            .training_decoder_input_words
            .iter()
            .try_fold(0_u64, |acc, &w| acc.checked_add(u64::from(w)))
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        logit_words
            .checked_add(detail_words)
            .and_then(|w| w.checked_mul(4))
            .filter(|&b| b != 0)
            .ok_or(GpuClosedLoopError::ArithmeticOverflow)
    }
}

pub(crate) struct GpuPreparedActiveBatch {
    batch: GpuActiveBatchUpload,
}

pub(crate) struct GpuCompactMapTicket {
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl GpuCompactMapTicket {
    pub(crate) fn register(command: &wgpu::CommandBuffer, buffer: &wgpu::Buffer, bytes: u64) -> Self {
        let (sender, receiver) = mpsc::channel();
        command.map_buffer_on_submit(buffer, wgpu::MapMode::Read, 0..bytes, move |r| {
            let _ = sender.send(r);
        });
        Self { receiver }
    }
    pub(crate) fn wait_for_mapping(self) -> bool {
        matches!(self.receiver.recv(), Ok(Ok(())))
    }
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
    pub(crate) fn factorized_motor_candidates(&self) -> &[[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]] {
        &self.factorized_motor_candidates
    }
}

#[cfg(feature = "training-rollout")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuSelectorLogitCapture {
    pub(crate) training_decoder_input_bits: Vec<u32>,
    pub(crate) final_logit_bits: Vec<u32>,
}

pub(crate) struct GpuCommittedClassBatch {
    pub(crate) records: Vec<GpuSelectionRecord>,
    pub(crate) speech_payloads: Vec<Option<SpeechMotorPayload>>,
    pub(crate) factorized_motor_candidates: Vec<[u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT]>,
    pub(crate) pending_records: Vec<GpuPendingEligibilityRecord>,
    pub(crate) readback_bytes: u64,
}

fn decode_speech_payload_record(record: GpuSpeechPayloadRecord) -> GpuResult<Option<SpeechMotorPayload>> {
    let (w0, w1) = (record.packed_header_and_tokens, record.packed_tokens_and_confidence);
    match w0 & 0b11 {
        0 => (w0 == 0 && w1 == 0).then_some(None).ok_or(GpuClosedLoopError::MalformedUpload),
        1 => {
            let speech_act = SpeechActKind::try_from_raw(((w0 >> 2) & 0b111) as u8)
                .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            let count = ((w0 >> 5) & 0b111) as usize;
            bail_if!(!(1..=6).contains(&count), GpuClosedLoopError::MalformedUpload);
            let raw = [
                (w0 >> 8) & 0xff,
                (w0 >> 16) & 0xff,
                (w0 >> 24) & 0xff,
                w1 & 0xff,
                (w1 >> 8) & 0xff,
                (w1 >> 16) & 0xff,
            ];
            if raw[..count].contains(&0) || raw[count..].iter().any(|&t| t != 0) {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
            let tokens = raw[..count]
                .iter()
                .map(|&t| LanguageTokenId::new(t as u16).map_err(|_| GpuClosedLoopError::MalformedUpload))
                .collect::<Result<Vec<_>, _>>()?;
            let conf =
                Confidence::new(((w1 >> 24) & 0xff) as f32 / 255.0).map_err(|_| GpuClosedLoopError::MalformedUpload)?;
            SpeechMotorPayload::try_new(speech_act, tokens, conf)
                .map(Some)
                .map_err(|_| GpuClosedLoopError::MalformedUpload)
        }
        _ => Err(GpuClosedLoopError::MalformedUpload),
    }
}

#[cfg(feature = "hot-shaders")]
type HotShaderDiskState = [(std::time::SystemTime, u64); HOT_SHADER_FILES.len()];

#[cfg(feature = "hot-shaders")]
const HOT_SHADER_FILES: &[&str] = &[
    "closed_loop_abi.wgsl",
    "closed_loop_activity_validation.wgsl",
    "closed_loop_encode.wgsl",
    "closed_loop_clear_diagnostics.wgsl",
    "closed_loop_recurrent.wgsl",
    "closed_loop_decode.wgsl",
    "closed_loop_memory_context.wgsl",
    "closed_loop_eligibility.wgsl",
    "closed_loop_plasticity.wgsl",
    "closed_loop_consolidate.wgsl",
    "closed_loop_replay_learning.wgsl",
    #[cfg(feature = "training-rollout")]
    "training_rollout.wgsl",
];

#[cfg(feature = "hot-shaders")]
fn default_shaders_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders")
}

#[cfg(feature = "hot-shaders")]
fn shader_disk_state(dir: &std::path::Path) -> GpuResult<HotShaderDiskState> {
    let mut state = [(std::time::UNIX_EPOCH, 0); HOT_SHADER_FILES.len()];
    let mut path = dir.to_path_buf();
    for (stamp, file) in state.iter_mut().zip(HOT_SHADER_FILES) {
        path.push(file);
        *stamp = std::fs::metadata(&path)
            .and_then(|m| Ok((m.modified()?, m.len())))
            .map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
        path.pop();
    }
    Ok(state)
}

#[cfg(feature = "hot-shaders")]
fn load_shader_sources_from_dir(dir: &std::path::Path) -> GpuResult<[String; 9]> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|_| GpuClosedLoopError::LayoutMismatch);
    let abi = crate::closed_loop_buffers::CLOSED_LOOP_ABI_WGSL;
    bail_if!(read("closed_loop_abi.wgsl")? != abi, GpuClosedLoopError::LayoutMismatch);
    let activity = read("closed_loop_activity_validation.wgsl")?;
    #[cfg(feature = "training-rollout")]
    let sampler = read("training_rollout.wgsl")?;
    let assemble = |with_activity: bool, file: &str| -> GpuResult<String> {
        let body = read(file)?;
        let mut combined = String::with_capacity(abi.len() + usize::from(with_activity) * activity.len() + body.len());
        combined.push_str(abi);
        if with_activity {
            combined.push_str(&activity);
        }
        combined.push_str(&body);
        #[cfg(feature = "training-rollout")]
        let combined = crate::training_rollout::compose_training_source(&combined, &sampler);
        Ok(combined)
    };
    Ok([
        assemble(true, "closed_loop_encode.wgsl")?,
        assemble(true, "closed_loop_recurrent.wgsl")?,
        assemble(true, "closed_loop_clear_diagnostics.wgsl")?,
        assemble(true, "closed_loop_decode.wgsl")?,
        assemble(true, "closed_loop_memory_context.wgsl")?,
        assemble(true, "closed_loop_eligibility.wgsl")?,
        assemble(false, "closed_loop_plasticity.wgsl")?,
        assemble(false, "closed_loop_consolidate.wgsl")?,
        assemble(false, "closed_loop_replay_learning.wgsl")?,
    ])
}

#[repr(usize)]
#[derive(Clone, Copy)]
enum Kernel {
    Encode = 0,
    Recurrent0 = 1,
    UpdateKvScratchpad = 9,
    ClearV11Work = 10,
    ClearDiagnostics = 11,
    Decode = 12,
    MemoryContext = 13,
    ConsequenceRolloutTop2 = 14,
    Select = 15,
    SpeechDecode = 16,
    PrevalidateEligibility = 17,
    RecurrentEligibility = 18,
    DecoderEligibility = 19,
    FinalizePendingEligibility = 20,
    DiscardPendingEligibilityArrays = 21,
    FinalizeDiscardPendingEligibility = 22,
    InitializeFastPlasticity = 23,
    ApplyFastPlasticity = 24,
    CaptureFastPlasticityReplay = 25,
    FinalizeFastPlasticity = 26,
    InitializeSleepTransaction = 27,
    CopySleepWeightBanks = 28,
    ReplaySleepLearning = 29,
    ConsolidateFastWeights = 30,
    FinalizeSleepStaging = 31,
    ResetSleepMutableState = 32,
    FinalizeSleepCommit = 33,
}

/// Device-owned immutable WGSL kernels shared by every class arena.
pub(crate) struct GpuClosedLoopKernelSet {
    bind_group_layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 34],
    #[cfg(feature = "hot-shaders")]
    hot_shader_state: Option<HotShaderDiskState>,
}

impl GpuClosedLoopKernelSet {
    fn pipeline(&self, kernel: Kernel) -> &wgpu::ComputePipeline {
        &self.pipelines[kernel as usize]
    }
    fn recurrent_pipeline(&self, step: usize) -> &wgpu::ComputePipeline {
        &self.pipelines[Kernel::Recurrent0 as usize + step]
    }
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

#[cfg(any(test, debug_assertions, feature = "hot-shaders"))]
const SHADER_REQUIRED_ENTRIES: [&[&str]; 9] = [
    &["encode_perception"],
    &["clear_v11_work", "recurrent_microstep"],
    &["clear_diagnostics"],
    &["decode_candidates", "select_candidate", "decode_speech_payload"],
    &["add_candidate_memory_context"],
    &[
        "prevalidate_eligibility",
        "accumulate_recurrent_eligibility",
        "accumulate_decoder_eligibility",
        "finalize_pending_eligibility",
        "discard_pending_eligibility_arrays",
        "finalize_discard_pending_eligibility",
    ],
    &[
        "initialize_fast_plasticity",
        "apply_fast_plasticity",
        "capture_fast_plasticity_replay",
        "finalize_fast_plasticity",
    ],
    &[
        "initialize_sleep_transaction",
        "copy_sleep_weight_banks",
        "consolidate_fast_weights",
        "finalize_sleep_staging",
        "reset_sleep_mutable_state",
        "finalize_sleep_commit",
    ],
    &["replay_sleep_learning"],
];

const SHADER_LABELS: [&str; 9] = [
    "closed-loop-encode-wgsl",
    "closed-loop-recurrent-wgsl",
    "closed-loop-clear-diagnostics-wgsl",
    "closed-loop-decode-wgsl",
    "closed-loop-memory-context-wgsl",
    "closed-loop-eligibility-wgsl",
    "closed-loop-plasticity-wgsl",
    "closed-loop-consolidate-wgsl",
    "closed-loop-replay-learning-wgsl",
];

const KERNEL_PIPELINE_SPECS: [(usize, &str, Option<u32>); 34] = [
    (0, "encode_perception", None),
    (1, "recurrent_microstep", Some(0)),
    (1, "recurrent_microstep", Some(1)),
    (1, "recurrent_microstep", Some(2)),
    (1, "recurrent_microstep", Some(3)),
    (1, "recurrent_microstep", Some(4)),
    (1, "recurrent_microstep", Some(5)),
    (1, "recurrent_microstep", Some(6)),
    (1, "recurrent_microstep", Some(7)),
    (1, "update_kv_scratchpad", None),
    (1, "clear_v11_work", None),
    (2, "clear_diagnostics", None),
    (3, "decode_candidates", None),
    (4, "add_candidate_memory_context", None),
    (3, "consequence_rollout_top2", None),
    (3, "select_candidate", None),
    (3, "decode_speech_payload", None),
    (5, "prevalidate_eligibility", None),
    (5, "accumulate_recurrent_eligibility", None),
    (5, "accumulate_decoder_eligibility", None),
    (5, "finalize_pending_eligibility", None),
    (5, "discard_pending_eligibility_arrays", None),
    (5, "finalize_discard_pending_eligibility", None),
    (6, "initialize_fast_plasticity", None),
    (6, "apply_fast_plasticity", None),
    (6, "capture_fast_plasticity_replay", None),
    (6, "finalize_fast_plasticity", None),
    (7, "initialize_sleep_transaction", None),
    (7, "copy_sleep_weight_banks", None),
    (8, "replay_sleep_learning", None),
    (7, "consolidate_fast_weights", None),
    (7, "finalize_sleep_staging", None),
    (7, "reset_sleep_mutable_state", None),
    (7, "finalize_sleep_commit", None),
];

pub(crate) fn parallel_kernel_compile_allowed(backend: wgpu::Backend, device_type: wgpu::DeviceType) -> bool {
    backend == wgpu::Backend::Vulkan && device_type != wgpu::DeviceType::Cpu
}

fn compile_indexed_parallel<T: Send>(count: usize, parallel: bool, build: &(impl Fn(usize) -> T + Sync)) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let avail = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
    let workers = if parallel { avail.clamp(1, 8).min(count) } else { 1 };
    if workers <= 1 {
        return (0..count).map(build).collect();
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let run = || {
        let mut out = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            out.push((i, build(i)));
        }
        out
    };
    let chunks: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers)
            .filter_map(|_| {
                std::thread::Builder::new()
                    .name("alife-gpu-kernel-compile".into())
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, run)
                    .ok()
            })
            .collect();
        let mut results = Vec::with_capacity(handles.len() + 1);
        results.push(run());
        let mut panic = None;
        for h in handles {
            match h.join() {
                Ok(c) => results.push(c),
                Err(p) => {
                    panic.get_or_insert(p);
                }
            }
        }
        if let Some(p) = panic {
            std::panic::resume_unwind(p);
        }
        results
    });
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for chunk in chunks {
        for (i, item) in chunk {
            slots[i] = Some(item);
        }
    }
    slots.into_iter().map(|s| s.expect("every indexed kernel item must be built")).collect()
}

impl GpuClosedLoopKernelSet {
    pub(crate) fn new(device: &wgpu::Device, parallel: bool) -> GpuResult<Arc<Self>> {
        let sources = [
            CLOSED_LOOP_ENCODE_WGSL,
            CLOSED_LOOP_RECURRENT_WGSL,
            CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
            CLOSED_LOOP_DECODE_WGSL,
            CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
            CLOSED_LOOP_ELIGIBILITY_WGSL,
            CLOSED_LOOP_PLASTICITY_WGSL,
            CLOSED_LOOP_CONSOLIDATE_WGSL,
            CLOSED_LOOP_REPLAY_LEARNING_WGSL,
        ]
        .map(runtime_shader_source);
        #[cfg(any(test, debug_assertions))]
        for (source, entries) in sources.iter().zip(SHADER_REQUIRED_ENTRIES) {
            validate_production_shader_contract(source, entries)?;
        }
        #[cfg(feature = "hot-shaders")]
        let hot_shader_state = {
            let dir = default_shaders_dir();
            shader_disk_state(&dir).ok().filter(|_| {
                load_shader_sources_from_dir(&dir)
                    .is_ok_and(|disk| disk.iter().zip(&sources).all(|(a, b)| a.as_str() == b.as_ref()))
            })
        };
        let layout = create_neural_bind_group_layout(device);
        let source_refs: [&str; 9] = std::array::from_fn(|i| sources[i].as_ref());
        Ok(Arc::new(Self::build_from_sources(
            device,
            layout,
            &source_refs,
            parallel,
            #[cfg(feature = "hot-shaders")]
            hot_shader_state,
        )))
    }

    fn build_from_sources(
        device: &wgpu::Device,
        bind_group_layout: wgpu::BindGroupLayout,
        sources: &[&str; 9],
        parallel: bool,
        #[cfg(feature = "hot-shaders")] hot_shader_state: Option<HotShaderDiskState>,
    ) -> Self {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("closed-loop-neural-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shaders = compile_indexed_parallel(sources.len(), parallel, &|i| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(SHADER_LABELS[i]),
                source: wgpu::ShaderSource::Wgsl(sources[i].into()),
            })
        });
        let pipelines: [wgpu::ComputePipeline; 34] =
            compile_indexed_parallel(KERNEL_PIPELINE_SPECS.len(), parallel, &|i| {
                let (shader_idx, entry, microstep) = KERNEL_PIPELINE_SPECS[i];
                let step_const;
                let constants: &[(&str, f64)] = match microstep {
                    Some(step) => {
                        step_const = [("microstep_index", step as f64)];
                        &step_const
                    }
                    None => &[],
                };
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shaders[shader_idx],
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        zero_initialize_workgroup_memory: true,
                    },
                    cache: None,
                })
            })
            .try_into()
            .unwrap_or_else(|_| panic!("all closed-loop compute pipelines must be compiled"));
        Self {
            bind_group_layout,
            pipelines,
            #[cfg(feature = "hot-shaders")]
            hot_shader_state,
        }
    }

    #[cfg(feature = "hot-shaders")]
    pub(crate) fn reload_shaders_from_disk_if_changed(&self, device: &wgpu::Device) -> GpuResult<Option<Arc<Self>>> {
        self.reload_shaders_from_dir_if_changed(device, &default_shaders_dir())
    }

    #[cfg(feature = "hot-shaders")]
    pub(crate) fn reload_shaders_from_dir_if_changed(
        &self,
        device: &wgpu::Device,
        dir: &std::path::Path,
    ) -> GpuResult<Option<Arc<Self>>> {
        let current = shader_disk_state(dir)?;
        if self.hot_shader_state == Some(current) {
            return Ok(None);
        }
        let owned = load_shader_sources_from_dir(dir)?;
        for (source, entries) in owned.iter().zip(SHADER_REQUIRED_ENTRIES) {
            validate_production_shader_contract(source, entries)?;
        }
        let source_refs: [&str; 9] = std::array::from_fn(|i| owned[i].as_str());
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let rebuilt =
            Self::build_from_sources(device, self.bind_group_layout.clone(), &source_refs, false, Some(current));
        bail_if!(pollster::block_on(error_scope.pop()).is_some(), GpuClosedLoopError::LayoutMismatch);
        Ok(Some(Arc::new(rebuilt)))
    }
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
}

pub(crate) struct PreparedFastPlasticityChunk {
    rows: u32,
    dispatch_words: Vec<u32>,
    frame_words: Vec<u32>,
    synapse_groups: u32,
    replay_groups: u32,
    pub(crate) readback_bytes: usize,
}

impl GpuClosedLoopPipelines {
    #[cfg(feature = "hot-shaders")]
    pub(crate) fn replace_kernels(&mut self, kernels: Arc<GpuClosedLoopKernelSet>) {
        self.kernels = kernels;
    }

    pub const fn next_dispatch_generation(&self) -> u64 {
        self.next_authority_nonce
    }

    pub(crate) fn from_shared_kernel_set_for_fixed_arena(
        device: &wgpu::Device,
        buffers: &GpuFixedClassArenaBuffers,
        kernels: Arc<GpuClosedLoopKernelSet>,
    ) -> GpuResult<Self> {
        let neural = buffers.neural_buffers();
        let entries = std::array::from_fn::<_, 7, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: neural[i].as_entire_binding(),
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
            max_compute_workgroups_per_dimension: device.limits().max_compute_workgroups_per_dimension,
            authority: BatchAuthority::default(),
            dispatch_capacity_words: buffers.dispatch_capacity_words(),
            frame_payload_capacity_words: buffers.frame_payload_capacity_words(),
            next_authority_nonce: 1,
        })
    }

    fn dispatch_on_pass<'p>(
        &'p self,
        pass: &mut wgpu::ComputePass<'p>,
        pipeline: &'p wgpu::ComputePipeline,
        x: u32,
        y: u32,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(x.max(1), y, 1);
    }

    fn record_single_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        pipeline: &wgpu::ComputePipeline,
        x: u32,
    ) {
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        self.dispatch_on_pass(&mut pass, pipeline, x, 1);
    }

    fn submit_sleep_passes(
        &self,
        (device, queue, buffers): (&wgpu::Device, &wgpu::Queue, &GpuFixedClassArenaBuffers),
        header: &crate::GpuSleepHeader,
        payload_words: &[u32],
        label: &'static str,
        passes: &[(&wgpu::ComputePipeline, u32)],
        submission_started: Option<&mut bool>,
    ) -> GpuResult<()> {
        self.authority.ensure_healthy()?;
        bail_if!(
            self.authority.pending.is_some()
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
                || header.brain_slot_index != header.slot,
            BAD
        );
        queue.write_buffer(buffers.neural_buffers()[4], 0, bytemuck::bytes_of(header));
        queue.write_buffer(buffers.neural_buffers()[5], 0, bytemuck::cast_slice(payload_words));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        for &(pipeline, x) in passes {
            self.record_single_pass(&mut encoder, "closed-loop-sleep-pass", pipeline, x);
        }
        if let Some(flag) = submission_started {
            *flag = true;
        }
        let submission = queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).map_err(|_| FAIL)?;
        Ok(())
    }

    pub(crate) fn dispatch_sleep_staging(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        header: &crate::GpuSleepHeader,
        payload_words: &[u32],
    ) -> GpuResult<()> {
        let syn_groups = header.synapse_count.div_ceil(WORKGROUP_SIZE);
        let replay_groups = header.replay_span_count.div_ceil(WORKGROUP_SIZE).max(1);
        self.submit_sleep_passes(
            (device, queue, buffers),
            header,
            payload_words,
            "closed-loop-sleep-staging",
            &[
                (self.kernels.pipeline(Kernel::InitializeSleepTransaction), 1),
                (self.kernels.pipeline(Kernel::CopySleepWeightBanks), syn_groups),
                (self.kernels.pipeline(Kernel::ReplaySleepLearning), replay_groups),
                (self.kernels.pipeline(Kernel::ConsolidateFastWeights), syn_groups),
                (self.kernels.pipeline(Kernel::FinalizeSleepStaging), 1),
            ],
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_sleep_commit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        header: &crate::GpuSleepHeader,
        payload_words: &[u32],
        reset_word_count: u32,
        submission_started: &mut bool,
    ) -> GpuResult<()> {
        *submission_started = false;
        bail_if!(reset_word_count == 0, BAD);
        self.submit_sleep_passes(
            (device, queue, buffers),
            header,
            payload_words,
            "closed-loop-sleep-commit",
            &[
                (self.kernels.pipeline(Kernel::ResetSleepMutableState), reset_word_count.div_ceil(WORKGROUP_SIZE)),
                (self.kernels.pipeline(Kernel::FinalizeSleepCommit), 1),
            ],
            Some(submission_started),
        )
    }

    pub(crate) fn preflight_fixed_active_batch(
        &self,
        entries: &[GpuActiveBatchEntry<'_>],
        frame_base_words: u32,
        dispatch_generation: NonZeroU64,
    ) -> GpuResult<GpuPreparedActiveBatch> {
        self.authority.ensure_healthy()?;
        bail_if!(
            self.authority.pending.is_some()
                || entries.is_empty()
                || entries.iter().any(|e| {
                    e.slot.record().slot != e.slot.brain_slot_index()
                        || e.slot.record().neuron_count != self.max_neurons
                        || !(2..=8).contains(&e.slot.record().microstep_count)
                }),
            BAD
        );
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

    pub(crate) fn begin_prepared_batch(
        &mut self,
        mut prepared: GpuPreparedActiveBatch,
    ) -> GpuResult<GpuActiveBatchUpload> {
        self.authority.ensure_healthy()?;
        bail_if!(
            self.authority.pending.is_some() || prepared.batch.bucket_ownership_token != self.bucket_ownership_token,
            STALE
        );
        for h in &prepared.batch.headers {
            let side = self.authority.active_sides.get(&(h.brain_slot_index, h.slot_generation)).copied().unwrap_or(0);
            bail_if!(side != h.active_activation_side, STALE);
        }
        let nonce = self.next_authority_nonce;
        let next_nonce = nonce.checked_add(1).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        self.authority.begin(nonce)?;
        for h in &prepared.batch.headers {
            self.authority.active_sides.entry((h.brain_slot_index, h.slot_generation)).or_insert(0);
        }
        prepared.batch.authority_nonce = nonce;
        self.next_authority_nonce = next_nonce;
        Ok(prepared.batch)
    }

    pub fn abandon_unsubmitted_batch(&mut self, batch: GpuActiveBatchUpload) -> GpuResult<()> {
        bail_if!(batch.bucket_ownership_token != self.bucket_ownership_token, STALE);
        self.authority.abandon_unsubmitted(batch.authority_nonce)
    }

    pub(crate) fn rollback_recorded_batch(&mut self, batch: &GpuActiveBatchUpload) -> GpuResult<()> {
        self.validate_batch_identity(batch)?;
        self.authority.recording_failed(batch.authority_nonce)
    }

    pub(crate) fn mark_post_submit_poison(&mut self, batch: &GpuActiveBatchUpload) -> GpuResult<()> {
        self.validate_batch_identity(batch)?;
        self.authority.submission_indeterminate(batch.authority_nonce)
    }

    pub(crate) fn retire_slot_active_side(&mut self, slot: u32, generation: u32) -> GpuResult<()> {
        self.authority.retire_active_side(slot, generation)
    }

    pub(crate) fn slot_active_side(&self, slot: u32, generation: u32) -> GpuResult<u8> {
        self.authority.ensure_healthy()?;
        bail_if!(self.authority.pending.is_some(), BAD);
        u8::try_from(self.authority.active_sides.get(&(slot, generation)).copied().unwrap_or(0))
            .ok()
            .filter(|&s| s <= 1)
            .ok_or(BAD)
    }

    pub(crate) fn ensure_restore_slot_active_side_ready(&self, generation: u32, side: u8) -> GpuResult<()> {
        self.authority.ensure_healthy()?;
        reject_if(self.authority.pending.is_some() || generation == 0 || side > 1, BAD)
    }

    pub(crate) fn restore_slot_active_side(&mut self, slot: u32, generation: u32, side: u8) -> GpuResult<()> {
        self.ensure_restore_slot_active_side_ready(generation, side)?;
        self.authority.active_sides.insert((slot, generation), u32::from(side));
        Ok(())
    }

    pub fn validate_microstep_count(microsteps: u32) -> GpuResult<()> {
        reject_if(!(2..=8).contains(&microsteps), BAD)
    }

    pub fn final_activation_side(initial_side: u32, microsteps: u32) -> GpuResult<u32> {
        Self::validate_microstep_count(microsteps)?;
        bail_if!(initial_side > 1, BAD);
        Ok(initial_side ^ (microsteps & 1))
    }

    pub(crate) fn write_staged_uploads(
        &self,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
    ) -> GpuResult<()> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        let neural = buffers.neural_buffers();
        queue.write_buffer(neural[4], 0, bytemuck::cast_slice(batch.dispatch_header_words()));
        queue.write_buffer(neural[5], 0, bytemuck::cast_slice(batch.frame_payload_words()));
        Ok(())
    }

    pub(crate) fn prepare_fast_plasticity_chunk(
        &self,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
    ) -> GpuResult<PreparedFastPlasticityChunk> {
        self.authority.ensure_healthy()?;
        bail_if!(
            self.authority.pending.is_some()
                || entries.is_empty()
                || buffers.ownership_token() != self.bucket_ownership_token
                || buffers.buffer_set_token() != self.buffer_set_token,
            STALE
        );
        let rows = u32::try_from(entries.len()).map_err(|_| CAP)?;
        bail_if!(rows == 0 || rows > self.max_compute_workgroups_per_dimension, CAP);
        let learning_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
        let mut seen = BTreeSet::new();
        let mut dispatch_words = vec![0_u32; entries.len() * GPU_ACTIVE_DISPATCH_ROW_WORDS];
        let mut frame_words = Vec::with_capacity(entries.len() * GPU_OUTCOME_CREDIT_WORDS);
        let (mut max_synapses, mut max_spans) = (0_u32, 0_u32);
        for (row, entry) in entries.iter().enumerate() {
            let (rec, pend, out) = (entry.slot.record(), entry.pending, entry.outcome);
            let expected_staging = join_pair(pend.active_eligibility_generation)
                .checked_add(1)
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            let replay_range = &entry.slot.word_ranges().replay_span_words;
            let replay_words = replay_range.end.checked_sub(replay_range.start).ok_or(BAD)?;
            bail_if!(
                entry.slot.brain_slot_index() != rec.slot
                    || !seen.insert((rec.slot, rec.slot_generation))
                    || (pend.slot, pend.slot_generation, pend.schema_version)
                        != (rec.slot, rec.slot_generation, learning_schema)
                    || rec.schema_version != crate::GPU_CLOSED_LOOP_LAYOUT_VERSION
                    || rec.selection_offset != add_u32(rec.diagnostic_offset, 4)?
                    || rec.synapse_count == 0
                    || rec.recurrent_synapse_count == 0
                    || rec.recurrent_synapse_count >= rec.synapse_count
                    || out.schema_version != learning_schema
                    || out.active_activation_side > 1
                    || (
                        out.active_activation_side,
                        out.organism_id,
                        out.phenotype_hash,
                        out.dispatch_generation,
                        out.originating_tick,
                        out.frame_digest,
                        out.candidate_feature_digest,
                        out.selected_candidate_and_family,
                        out.selected_action,
                    ) != (
                        pend.active_activation_side,
                        pend.organism_id,
                        pend.phenotype_hash,
                        pend.dispatch_generation,
                        pend.originating_tick,
                        pend.frame_digest,
                        pend.candidate_feature_digest,
                        pend.candidate_index_and_family,
                        pend.action_id,
                    )
                    || join_pair(pend.staging_eligibility_generation) != expected_staging
                    || entry.active_weight_generation == 0
                    || entry.replay_generation == 0
                    || entry.transaction_generation == 0
                    || replay_words == 0
                    || replay_words % 4 != 0,
                BAD
            );
            max_synapses = max_synapses.max(rec.synapse_count);
            max_spans = max_spans.max(replay_words / 4);
            let outcome_offset = crate::closed_loop_development::append_developmental_outcome(
                &mut frame_words,
                &out,
                entry.developmental_plasticity,
            )?;
            let header = GpuLearningHeader {
                outcome_offset,
                ..base_learning_header(
                    entry.slot,
                    out.active_activation_side,
                    out.dispatch_generation,
                    rec.diagnostic_offset,
                    rec.synapse_count - rec.recurrent_synapse_count,
                )
            };
            let base = row * GPU_ACTIVE_DISPATCH_ROW_WORDS + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
            dispatch_words[base..base + GPU_LEARNING_HEADER_WORDS].copy_from_slice(header.words());
        }
        let readback_bytes = mul_usize(entries.len(), GPU_FAST_PLASTICITY_COMMIT_BYTES)?;
        let (synapse_groups, replay_groups) =
            (max_synapses.div_ceil(WORKGROUP_SIZE), max_spans.div_ceil(WORKGROUP_SIZE));
        bail_if!(
            dispatch_words.len() > buffers.dispatch_capacity_words()
                || frame_words.len() > buffers.frame_payload_capacity_words()
                || readback_bytes as u64 > buffers.compact_readback_capacity_bytes()
                || synapse_groups == 0
                || replay_groups == 0
                || synapse_groups > self.max_compute_workgroups_per_dimension
                || replay_groups > self.max_compute_workgroups_per_dimension,
            CAP
        );
        Ok(PreparedFastPlasticityChunk {
            rows,
            dispatch_words,
            frame_words,
            synapse_groups,
            replay_groups,
            readback_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_fast_plasticity_chunk(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
        prepared: &PreparedFastPlasticityChunk,
        timestamp: Option<&GpuTimestampQueryResources<'_>>,
    ) {
        let neural = buffers.neural_buffers();
        queue.write_buffer(neural[4], 0, bytemuck::cast_slice(&prepared.dispatch_words));
        queue.write_buffer(neural[5], 0, bytemuck::cast_slice(&prepared.frame_words));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("closed-loop-fast-plasticity-fused-pass"),
                timestamp_writes: timestamp.map(GpuTimestampQueryResources::pass_writes),
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            for (kernel, groups) in [
                (Kernel::InitializeFastPlasticity, 1),
                (Kernel::ApplyFastPlasticity, prepared.synapse_groups),
                (Kernel::CaptureFastPlasticityReplay, prepared.replay_groups),
                (Kernel::FinalizeFastPlasticity, 1),
            ] {
                pass.set_pipeline(self.kernels.pipeline(kernel));
                pass.dispatch_workgroups(groups, prepared.rows, 1);
            }
        }
        if let Some(ts) = timestamp {
            ts.resolve(encoder);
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
    }

    /// Returns `Err((error, guard_rejected))` where `guard_rejected` is true
    /// only when the GPU commit record carried an explicit guard rejection.
    pub(crate) fn decode_mapped_fast_plasticity_chunk(
        &self,
        buffers: &GpuFixedClassArenaBuffers,
        entries: &[GpuFastPlasticityBatchEntry<'_>],
        readback_bytes: usize,
    ) -> Result<Vec<GpuFastPlasticityCommitRecord>, (GpuClosedLoopError, bool)> {
        decode_readback(
            buffers.compact_readback(),
            readback_bytes as u64,
            (GpuClosedLoopError::SubmissionFailed, false),
            |words| {
                if words.len() != entries.len() * GPU_FAST_PLASTICITY_COMMIT_WORDS {
                    return Err((GpuClosedLoopError::SubmissionFailed, false));
                }
                let learning_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
                let mut records = Vec::with_capacity(entries.len());
                for (row, entry) in words.as_chunks::<GPU_FAST_PLASTICITY_COMMIT_WORDS>().0.iter().zip(entries) {
                    let record = GpuFastPlasticityCommitRecord::from_words(row).map_err(|e| (e, false))?;
                    bail_if!(record.guard_rejection_payload().is_some(), (GpuClosedLoopError::MalformedUpload, true));
                    let expected_fast = entry
                        .active_weight_generation
                        .checked_add(1)
                        .ok_or((GpuClosedLoopError::ArithmeticOverflow, false))?;
                    let expected_replay = entry
                        .replay_generation
                        .checked_add(1)
                        .ok_or((GpuClosedLoopError::ArithmeticOverflow, false))?;
                    let expected_tx = entry
                        .transaction_generation
                        .checked_add(1)
                        .ok_or((GpuClosedLoopError::ArithmeticOverflow, false))?;
                    let expected_elig = join_u64(
                        entry.pending.staging_eligibility_generation[0],
                        entry.pending.staging_eligibility_generation[1],
                    );
                    let delta = record.max_abs_delta();
                    bail_if!(
                        record.schema_version != learning_schema
                            || record.slot != entry.slot.record().slot
                            || record.slot_generation != entry.slot.record().slot_generation
                            || record.status != 1
                            || record.input_fast_generation() != entry.active_weight_generation
                            || record.output_fast_generation() != expected_fast
                            || record.output_eligibility_generation() != expected_elig
                            || record.replay_generation() != expected_replay
                            || record.transaction_generation() != expected_tx
                            || record.fast_weights_changed > entry.slot.record().synapse_count
                            || !delta.is_finite()
                            || delta < 0.0
                            || (record.fast_weights_changed == 0 && delta != 0.0)
                            || (record.fast_weights_changed > 0 && delta <= 0.0),
                        (GpuClosedLoopError::MalformedUpload, false)
                    );
                    records.push(record);
                }
                Ok(records)
            },
        )
    }

    pub(crate) fn discard_pending_eligibility(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &GpuFixedClassArenaBuffers,
        slot: &GpuBrainSlot,
        pending: &GpuPendingEligibilityRecord,
        expected_transaction_generation: u64,
    ) -> GpuResult<GpuEligibilityDiscardRecord> {
        let sel_words = to_u32(crate::GPU_SELECTION_RECORD_BYTES / 4)?;
        let sel_bytes = crate::GPU_SELECTION_RECORD_BYTES as u64;
        self.authority.ensure_healthy()?;
        let rec = slot.record();
        bail_if!(
            self.authority.pending.is_some()
                || buffers.ownership_token() != self.bucket_ownership_token
                || buffers.buffer_set_token() != self.buffer_set_token
                || rec.slot != slot.brain_slot_index()
                || rec.slot != pending.slot
                || rec.slot_generation != pending.slot_generation
                || rec.selection_offset.checked_add(sel_words).is_none()
                || expected_transaction_generation == 0,
            STALE
        );
        let next_tx = expected_transaction_generation.checked_add(1).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        let decoder_synapses = rec.synapse_count.checked_sub(rec.recurrent_synapse_count).ok_or(BAD)?;
        bail_if!(rec.recurrent_synapse_count == 0 || decoder_synapses == 0, BAD);
        let learning_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
        let header = base_learning_header(
            slot,
            pending.active_activation_side,
            pending.dispatch_generation,
            rec.selection_offset,
            decoder_synapses,
        );
        let mut dispatch_words = vec![0_u32; GPU_ACTIVE_DISPATCH_ROW_WORDS];
        dispatch_words
            [GPU_PERCEPTION_DISPATCH_ROW_WORDS..GPU_PERCEPTION_DISPATCH_ROW_WORDS + GPU_LEARNING_HEADER_WORDS]
            .copy_from_slice(header.words());
        let total_groups = rec.synapse_count.div_ceil(WORKGROUP_SIZE);
        bail_if!(
            dispatch_words.len() > buffers.dispatch_capacity_words()
                || crate::GPU_PENDING_ELIGIBILITY_WORDS > buffers.frame_payload_capacity_words()
                || buffers.compact_readback_capacity_bytes() < sel_bytes
                || total_groups == 0
                || total_groups > self.max_compute_workgroups_per_dimension,
            CAP
        );
        let neural = buffers.neural_buffers();
        queue.write_buffer(neural[4], 0, bytemuck::cast_slice(&dispatch_words));
        queue.write_buffer(neural[5], 0, bytemuck::cast_slice(pending.words()));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-discard-pending-eligibility"),
        });
        self.record_single_pass(
            &mut encoder,
            "closed-loop-discard-eligibility-arrays-pass",
            self.kernels.pipeline(Kernel::DiscardPendingEligibilityArrays),
            total_groups,
        );
        self.record_single_pass(
            &mut encoder,
            "closed-loop-finalize-discard-eligibility-pass",
            self.kernels.pipeline(Kernel::FinalizeDiscardPendingEligibility),
            1,
        );
        encoder.copy_buffer_to_buffer(
            neural[6],
            u64::from(rec.selection_offset) * 4,
            buffers.compact_readback(),
            0,
            sel_bytes,
        );
        let cmd = encoder.finish();
        let mapping = GpuCompactMapTicket::register(&cmd, buffers.compact_readback(), sel_bytes);
        let submission = queue.submit(Some(cmd));
        bail_if!(
            device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err()
                || !mapping.wait_for_mapping(),
            FAIL
        );
        let record = decode_readback(buffers.compact_readback(), sel_bytes, FAIL, |words| {
            let n = std::mem::size_of::<GpuEligibilityDiscardRecord>() / 4;
            GpuEligibilityDiscardRecord::from_words(words.get(..n).ok_or(FAIL)?)
        })?;
        bail_if!(
            record.schema_version != learning_schema
                || record.slot != rec.slot
                || record.slot_generation != rec.slot_generation
                || record.status != 1
                || record.active_eligibility_bank > 1
                || record.reserved != 0
                || record.active_eligibility_generation() != join_pair(pending.active_eligibility_generation)
                || record.discarded_staging_generation() != join_pair(pending.staging_eligibility_generation)
                || record.transaction_generation() != next_tx,
            FAIL
        );
        Ok(record)
    }

    pub(crate) fn record_staged_closed_loop(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
        timestamp: Option<&GpuTimestampQueryResources<'_>>,
    ) -> GpuResult<u64> {
        self.record_staged_closed_loop_inner(encoder, buffers, batch, None, timestamp)
    }

    #[cfg(feature = "training-rollout")]
    pub(crate) fn record_staged_closed_loop_with_selector_diagnostics(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
        selector_readback: &wgpu::Buffer,
        timestamp: Option<&GpuTimestampQueryResources<'_>>,
    ) -> GpuResult<u64> {
        self.record_staged_closed_loop_inner(encoder, buffers, batch, Some(selector_readback), timestamp)
    }

    fn record_staged_closed_loop_inner(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
        selector_readback: Option<&wgpu::Buffer>,
        timestamp: Option<&GpuTimestampQueryResources<'_>>,
    ) -> GpuResult<u64> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        let readback_bytes = self.readback_bytes(buffers, batch)?;
        self.authority.transition(
            batch.authority_nonce,
            BatchLifecycleStage::Built,
            BatchLifecycleStage::EncodeRecorded,
        )?;
        let result = (|| {
            self.record_staged_compute_pass(encoder, batch, timestamp)?;
            if let Some(ts) = timestamp {
                ts.resolve(encoder);
            }
            #[cfg(feature = "training-rollout")]
            if let Some(readback) = selector_readback {
                self.record_training_logit_copy(encoder, buffers, batch, readback)?;
            }
            #[cfg(not(feature = "training-rollout"))]
            let _ = selector_readback;
            use BatchLifecycleStage::*;
            for (expected, next) in [
                (EncodeRecorded, RecurrentRecorded),
                (RecurrentRecorded, SelectionRecorded),
                (SelectionRecorded, EligibilityRecorded),
            ] {
                self.authority.transition(batch.authority_nonce, expected, next)?;
            }
            let neural = buffers.neural_buffers();
            let sel_words = (crate::GPU_SELECTION_RECORD_BYTES / 4) as u32;
            for (row, (&sel_off, &sp_off)) in
                batch.selection_offsets.iter().zip(&batch.speech_payload_offsets).enumerate()
            {
                let dst = row as u64 * GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64;
                if sp_off == sel_off + sel_words {
                    encoder.copy_buffer_to_buffer(
                        neural[6],
                        u64::from(sel_off) * 4,
                        buffers.compact_readback(),
                        dst,
                        GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64,
                    );
                } else {
                    encoder.copy_buffer_to_buffer(
                        neural[6],
                        u64::from(sel_off) * 4,
                        buffers.compact_readback(),
                        dst,
                        crate::GPU_SELECTION_RECORD_BYTES as u64,
                    );
                    encoder.copy_buffer_to_buffer(
                        neural[6],
                        u64::from(sp_off) * 4,
                        buffers.compact_readback(),
                        dst + crate::GPU_SELECTION_RECORD_BYTES as u64,
                        crate::GPU_SPEECH_PAYLOAD_RECORD_BYTES as u64,
                    );
                }
            }
            Ok(readback_bytes)
        })();
        if result.is_err() {
            self.authority.recording_failed(batch.authority_nonce)?;
        }
        result
    }

    #[cfg(feature = "training-rollout")]
    fn record_training_logit_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
        readback: &wgpu::Buffer,
    ) -> GpuResult<()> {
        let neural = buffers.neural_buffers();
        let mut dst = 0_u64;
        for (h, &src) in batch.headers.iter().zip(&batch.candidate_logit_offsets) {
            let bytes = u64::from(h.candidate_count).checked_mul(4).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            encoder.copy_buffer_to_buffer(neural[6], u64::from(src) * 4, readback, dst, bytes);
            dst = dst.checked_add(bytes).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        }
        for (&src, &words) in batch.training_decoder_input_offsets.iter().zip(&batch.training_decoder_input_words) {
            let bytes = u64::from(words).checked_mul(4).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            encoder.copy_buffer_to_buffer(neural[5], u64::from(src) * 4, readback, dst, bytes);
            dst = dst.checked_add(bytes).ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
        }
        Ok(())
    }

    fn record_staged_compute_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &GpuActiveBatchUpload,
        timestamp: Option<&GpuTimestampQueryResources<'_>>,
    ) -> GpuResult<()> {
        let rows = u32::try_from(batch.row_count()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        let max_microsteps =
            batch.headers.iter().map(|h| h.microstep_count).max().ok_or(GpuClosedLoopError::MalformedUpload)?;
        Self::validate_microstep_count(max_microsteps)?;
        let rec_syn = batch
            .learning_headers
            .iter()
            .map(|h| h.recurrent_synapse_count)
            .max()
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        let dec_syn = batch
            .learning_headers
            .iter()
            .map(|h| h.decoder_synapse_count)
            .max()
            .ok_or(GpuClosedLoopError::MalformedUpload)?;
        let (rec_groups, dec_groups) = (rec_syn.div_ceil(WORKGROUP_SIZE), dec_syn.div_ceil(WORKGROUP_SIZE));
        let limit = self.max_compute_workgroups_per_dimension;
        if rec_groups == 0 || dec_groups == 0 || rec_groups > limit || dec_groups > limit || rows > limit {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        let neuron_groups = self.max_neurons.div_ceil(WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("closed-loop-authoritative-compute-pass"),
            timestamp_writes: timestamp.map(GpuTimestampQueryResources::pass_writes),
        });
        let k = &self.kernels;
        for (kernel, x) in [(Kernel::ClearDiagnostics, 1), (Kernel::Encode, neuron_groups), (Kernel::ClearV11Work, 1)] {
            self.dispatch_on_pass(&mut pass, k.pipeline(kernel), x, rows);
        }
        for step in 0..max_microsteps as usize {
            self.dispatch_on_pass(&mut pass, k.recurrent_pipeline(step), neuron_groups, rows);
        }
        for (kernel, x) in [
            (Kernel::UpdateKvScratchpad, 4),
            (Kernel::Decode, 1),
            (Kernel::MemoryContext, 1),
            (Kernel::ConsequenceRolloutTop2, 1),
            (Kernel::Select, 1),
            (Kernel::SpeechDecode, 1),
            (Kernel::PrevalidateEligibility, 1),
            (Kernel::RecurrentEligibility, rec_groups),
            (Kernel::DecoderEligibility, dec_groups),
            (Kernel::FinalizePendingEligibility, 1),
        ] {
            self.dispatch_on_pass(&mut pass, k.pipeline(kernel), x, rows);
        }
        Ok(())
    }

    pub(crate) fn register_compact_mapping(
        &self,
        command_buffer: &wgpu::CommandBuffer,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
    ) -> GpuResult<GpuCompactMapTicket> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        self.authority.require_stage(batch.authority_nonce, BatchLifecycleStage::EligibilityRecorded)?;
        Ok(GpuCompactMapTicket::register(
            command_buffer,
            buffers.compact_readback(),
            self.readback_bytes(buffers, batch)?,
        ))
    }

    #[cfg(feature = "training-rollout")]
    pub(crate) fn register_selector_diagnostic_mapping(
        &self,
        command_buffer: &wgpu::CommandBuffer,
        readback: &wgpu::Buffer,
        batch: &GpuActiveBatchUpload,
    ) -> GpuResult<GpuCompactMapTicket> {
        Ok(GpuCompactMapTicket::register(command_buffer, readback, batch.selector_diagnostic_bytes()?))
    }

    #[cfg(feature = "training-rollout")]
    pub(crate) fn decode_mapped_selector_diagnostics(
        &self,
        readback: &wgpu::Buffer,
        batch: &GpuActiveBatchUpload,
    ) -> GpuResult<Vec<GpuSelectorLogitCapture>> {
        let bytes = batch.selector_diagnostic_bytes()?;
        decode_readback(readback, bytes, GpuClosedLoopError::SubmissionFailed, |words| {
            let logit_words = batch
                .headers
                .iter()
                .try_fold(0_usize, |acc, h| acc.checked_add(usize::try_from(h.candidate_count).ok()?))
                .ok_or(GpuClosedLoopError::ArithmeticOverflow)?;
            bail_if!(words.len() < logit_words, GpuClosedLoopError::SubmissionFailed);
            let (final_logits, details) = words.split_at(logit_words);
            let mut captures = Vec::with_capacity(batch.row_count());
            let (mut cursor, mut detail_cursor) = (0_usize, 0_usize);
            for (row, header) in batch.headers.iter().enumerate() {
                let count = to_usize(header.candidate_count)?;
                let end = add_usize(cursor, count)?;
                let detail_count = to_usize(batch.training_decoder_input_words[row])?;
                let detail_end = add_usize(detail_cursor, detail_count)?;
                bail_if!(
                    end > logit_words
                        || detail_end > details.len()
                        || header.reserved & crate::training_rollout::TRAINING_PAYLOAD_TAG == 0
                        || detail_count != count * batch.learning_headers[row].decoder_input_stride as usize,
                    GpuClosedLoopError::SubmissionFailed
                );
                captures.push(GpuSelectorLogitCapture {
                    training_decoder_input_bits: details[detail_cursor..detail_end].to_vec(),
                    final_logit_bits: final_logits[cursor..end].to_vec(),
                });
                cursor = end;
                detail_cursor = detail_end;
            }
            bail_if!(cursor != logit_words || detail_cursor != details.len(), GpuClosedLoopError::SubmissionFailed);
            Ok(captures)
        })
    }

    pub(crate) fn decode_validate_mapped_records(
        &mut self,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
    ) -> GpuResult<GpuValidatedClassBatch> {
        self.validate_buffers_and_dispatch(buffers, batch)?;
        self.authority.require_stage(batch.authority_nonce, BatchLifecycleStage::EligibilityRecorded)?;
        let readback_bytes = self.readback_bytes(buffers, batch)?;
        decode_readback(buffers.compact_readback(), readback_bytes, GpuClosedLoopError::SubmissionFailed, |words| {
            self.decode_compact_records(batch, words, readback_bytes)
        })
    }

    fn decode_compact_records(
        &self,
        batch: &GpuActiveBatchUpload,
        words: &[u32],
        readback_bytes: u64,
    ) -> GpuResult<GpuValidatedClassBatch> {
        const ROW_WORDS: usize = GPU_CLOSED_LOOP_TICK_READBACK_BYTES / 4;
        bail_if!(words.len() != batch.row_count() * ROW_WORDS, GpuClosedLoopError::SubmissionFailed);
        let sel_words = crate::GPU_SELECTION_RECORD_BYTES / 4;
        let n = batch.row_count();
        let (mut records, mut speech_payloads, mut motor_candidates) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for (i, row) in words.as_chunks::<ROW_WORDS>().0.iter().enumerate() {
            let rec = GpuSelectionRecord::from_words(&row[..sel_words])?;
            let sp = GpuSpeechPayloadRecord::from_words(&row[sel_words..])?;
            let mode = *batch.joint_motor_modes.get(i).ok_or(GpuClosedLoopError::MalformedUpload)?;
            let expected_marker = if mode != 0 && rec.status == 3 { crate::GPU_JOINT_SELECTION_V1_MARKER } else { 0 };
            bail_if!(sp.reserved[1] & 0xffff_0000 != expected_marker, GpuClosedLoopError::SubmissionFailed);
            records.push(rec);
            motor_candidates.push(sp.factorized_motor_candidates());
            speech_payloads.push(decode_speech_payload_record(sp)?);
        }
        bail_if!(
            !self.validate_selections(batch, &records)
                || !self.validate_speech_payloads(batch, &records, &speech_payloads, &motor_candidates)
                || !motor_candidates
                    .iter()
                    .zip(&batch.headers)
                    .all(|(r, h)| r.iter().all(|&e| e == 0 || usize::from(e - 1) < h.candidate_count as usize)),
            GpuClosedLoopError::SubmissionFailed
        );
        let pending_records =
            self.build_pending_eligibility_records(batch, &records).ok_or(GpuClosedLoopError::SubmissionFailed)?;
        let final_sides = batch
            .headers
            .iter()
            .zip(&records)
            .map(|(h, r)| (h.brain_slot_index, h.slot_generation, r.active_activation_side))
            .collect();
        for r in &mut records {
            if r.status == 3 {
                r.status = 1;
            }
        }
        Ok(GpuValidatedClassBatch {
            bucket_ownership_token: self.bucket_ownership_token,
            authority_nonce: batch.authority_nonce,
            records,
            speech_payloads,
            factorized_motor_candidates: motor_candidates,
            pending_records,
            final_sides,
            readback_bytes,
        })
    }

    pub(crate) fn commit_validated_batch(
        &mut self,
        validated: GpuValidatedClassBatch,
    ) -> GpuResult<GpuCommittedClassBatch> {
        if validated.bucket_ownership_token != self.bucket_ownership_token {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        self.authority.submission_succeeded(validated.authority_nonce, &validated.final_sides)?;
        Ok(GpuCommittedClassBatch {
            records: validated.records,
            speech_payloads: validated.speech_payloads,
            factorized_motor_candidates: validated.factorized_motor_candidates,
            pending_records: validated.pending_records,
            readback_bytes: validated.readback_bytes,
        })
    }

    pub(crate) fn prevalidate_commit_validated_batch(&self, validated: &GpuValidatedClassBatch) -> GpuResult<()> {
        if validated.bucket_ownership_token != self.bucket_ownership_token {
            return Err(GpuClosedLoopError::StaleOrForeignHandle);
        }
        self.authority.require_stage(validated.authority_nonce, BatchLifecycleStage::EligibilityRecorded)
    }

    fn validate_selections(&self, batch: &GpuActiveBatchUpload, records: &[GpuSelectionRecord]) -> bool {
        records.len() == batch.headers.len()
            && records.iter().zip(&batch.headers).all(|(r, h)| {
                let dispatch_gen = join_u64(r.dispatch_generation_lo, r.dispatch_generation_hi);
                let exp_gen = join_u64(h.dispatch_generation_lo, h.dispatch_generation_hi);
                let exp_side = Self::final_activation_side(h.active_activation_side, h.microstep_count).ok();
                if r.slot != h.slot
                    || r.slot_generation != h.slot_generation
                    || dispatch_gen == 0
                    || dispatch_gen != exp_gen
                    || Some(r.active_activation_side) != exp_side
                    || r.active_tiles == 0
                    || r.active_synapses == 0
                    || r.dendritic_gated_branches > r.dendritic_branches_evaluated
                {
                    return false;
                }
                match r.status {
                    3 => {
                        if r.candidate_index >= h.candidate_count || !f32::from_bits(r.logit_bits).is_finite() {
                            return false;
                        }
                        let base =
                            h.candidate_offset as usize + r.candidate_index as usize * GPU_CANDIDATE_RECORD_WORDS;
                        GpuCandidateRecord::from_words(
                            &batch.dispatch_header_words[base..base + GPU_CANDIDATE_RECORD_WORDS],
                        )
                        .is_ok_and(|c| c.confidence_q16 == r.confidence_q16)
                    }
                    2 => r.candidate_index == u32::MAX && r.logit_bits == 0 && r.confidence_q16 == 0,
                    _ => false,
                }
            })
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
            && selections.iter().zip(payloads).zip(&batch.headers).enumerate().all(|(row, ((sel, payload), h))| {
                if sel.status != 3 || sel.candidate_index >= h.candidate_count {
                    return payload.is_none();
                }
                if payload.is_none() {
                    return true;
                }
                let ci = if batch.joint_motor_modes[row] != 0 {
                    let Some(idx) = motor_candidates[row][3].checked_sub(1) else { return false };
                    u32::from(idx)
                } else {
                    sel.candidate_index
                };
                if ci >= h.candidate_count {
                    return false;
                }
                let base = h.candidate_offset as usize + ci as usize * GPU_CANDIDATE_RECORD_WORDS;
                GpuCandidateRecord::from_words(&batch.dispatch_header_words[base..base + GPU_CANDIDATE_RECORD_WORDS])
                    .is_ok_and(|c| c.kind == u32::from(ActionKind::Vocalize.raw()))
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
        let mut out = Vec::with_capacity(batch.row_count());
        for ((sel, template), lh) in selections.iter().zip(&batch.pending_templates).zip(&batch.learning_headers) {
            if sel.status == 2 {
                if sel.candidate_index != u32::MAX {
                    return None;
                }
                out.push(GpuPendingEligibilityRecord::zeroed());
                continue;
            }
            if sel.status != 3 || sel.candidate_index >= lh.candidate_count {
                return None;
            }
            let c_base = usize::try_from(lh.candidate_offset)
                .ok()?
                .checked_add(usize::try_from(sel.candidate_index).ok()?.checked_mul(GPU_CANDIDATE_RECORD_WORDS)?)?;
            let c_slice = batch.dispatch_header_words.get(c_base..c_base.checked_add(GPU_CANDIDATE_RECORD_WORDS)?)?;
            let cand = GpuCandidateRecord::from_words(c_slice).ok()?;
            let d_base = usize::try_from(lh.decoder_learning_input_offset)
                .ok()?
                .checked_add(usize::try_from(lh.candidate_count).ok()?.checked_mul(lh.decoder_input_stride as usize)?)?
                .checked_add(usize::try_from(sel.candidate_index).ok()?.checked_mul(4)?)?;
            let d_slice = batch.frame_payload_words.get(d_base..d_base.checked_add(4)?)?;
            let family =
                u8::try_from(cand.family).ok().and_then(|r| alife_core::CandidateActionFamily::try_from_raw(r).ok())?;
            let mut expected = *template;
            expected.candidate_index_and_family =
                crate::pack_candidate_index_and_family(u16::try_from(sel.candidate_index).ok()?, family);
            expected.action_id = cand.action_id;
            expected.candidate_feature_digest.copy_from_slice(d_slice);
            out.push(expected);
        }
        Some(out)
    }

    fn validate_batch_identity(&self, batch: &GpuActiveBatchUpload) -> GpuResult<()> {
        self.authority.ensure_healthy()?;
        reject_if(
            batch.bucket_ownership_token != self.bucket_ownership_token
                || self.authority.pending.map(|p| p.nonce) != Some(batch.authority_nonce),
            STALE,
        )
    }

    fn validate_buffers_and_dispatch(
        &self,
        buffers: &GpuFixedClassArenaBuffers,
        batch: &GpuActiveBatchUpload,
    ) -> GpuResult<()> {
        bail_if!(
            buffers.ownership_token() != self.bucket_ownership_token
                || buffers.buffer_set_token() != self.buffer_set_token,
            STALE
        );
        self.validate_dispatch(batch)
    }

    fn readback_bytes(&self, buffers: &GpuFixedClassArenaBuffers, batch: &GpuActiveBatchUpload) -> GpuResult<u64> {
        let bytes = u64::try_from(mul_usize(batch.row_count(), GPU_CLOSED_LOOP_TICK_READBACK_BYTES)?)
            .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
        if bytes == 0 || bytes > buffers.compact_readback_capacity_bytes() {
            return Err(GpuClosedLoopError::CapacityExceeded);
        }
        Ok(bytes)
    }

    fn validate_dispatch(&self, batch: &GpuActiveBatchUpload) -> GpuResult<()> {
        self.validate_batch_identity(batch)?;
        bail_if!(
            batch.headers.iter().any(|h| {
                self.authority.active_sides.get(&(h.brain_slot_index, h.slot_generation)).copied()
                    != Some(h.active_activation_side)
            }),
            GpuClosedLoopError::StaleOrForeignHandle
        );
        validate_dispatch_dimensions(self.max_neurons, batch.row_count(), self.max_compute_workgroups_per_dimension)?;
        if batch.validated_dispatch_max_neurons.is_validated(self.max_neurons) {
            return Ok(());
        }
        validate_dispatch(self.max_neurons, batch)?;
        batch.validated_dispatch_max_neurons.mark_validated(self.max_neurons);
        Ok(())
    }
}

pub fn validate_dispatch_dimensions(max_neurons: u32, row_count: usize, limit: u32) -> GpuResult<[u32; 3]> {
    bail_if!(max_neurons == 0 || row_count == 0, GpuClosedLoopError::MalformedUpload);
    let y = u32::try_from(row_count).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
    let dims = [max_neurons.div_ceil(WORKGROUP_SIZE), y, 1];
    bail_if!(dims.into_iter().any(|v| v > limit), GpuClosedLoopError::CapacityExceeded);
    Ok(dims)
}

fn validate_dispatch(max_neurons: u32, batch: &GpuActiveBatchUpload) -> GpuResult<()> {
    let n = batch.headers.len();
    bail_if!(
        max_neurons == 0
            || n == 0
            || [
                batch.learning_headers.len(),
                batch.activity_headers.len(),
                batch.pending_templates.len(),
                batch.candidate_exploration_identities.len(),
                batch.selection_offsets.len(),
                batch.speech_payload_offsets.len(),
                batch.memory_context_bindings.len(),
                batch.frame_payload_row_ends.len(),
                batch.object_input_counts.len(),
            ]
            .into_iter()
            .any(|len| len != n)
            || batch
                .object_input_counts
                .iter()
                .any(|&c| c != 0 && c != alife_core::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES as u32)
            || batch
                .headers
                .iter()
                .any(|h| h.neuron_count == 0 || h.neuron_count != max_neurons || h.active_activation_side > 1)
            || batch.dispatch_header_words.len() != n * GPU_ACTIVE_DISPATCH_ROW_WORDS,
        GpuClosedLoopError::MalformedUpload
    );
    let expected_schema = u32::from(SchemaVersions::CURRENT.learning.raw());
    for row in 0..n {
        let (h, l, act, pend) = (
            &batch.headers[row],
            &batch.learning_headers[row],
            &batch.activity_headers[row],
            &batch.pending_templates[row],
        );
        let exp_side = h.active_activation_side ^ (h.microstep_count & 1);
        bail_if!(
            l.schema_version != expected_schema
                || (
                    act.class_id(),
                    act.slot(),
                    act.slot_generation(),
                    act.brain_slot_index(),
                    u32::from(act.microsteps())
                ) != (h.class_id, h.slot, h.slot_generation, h.brain_slot_index, h.microstep_count)
                || (l.class_id, l.slot, l.slot_generation, l.brain_slot_index, l.active_activation_side)
                    != (h.class_id, h.slot, h.slot_generation, h.brain_slot_index, exp_side)
                || (
                    l.dispatch_generation_lo,
                    l.dispatch_generation_hi,
                    l.candidate_count,
                    l.candidate_offset,
                    l.selection_offset,
                ) != (
                    h.dispatch_generation_lo,
                    h.dispatch_generation_hi,
                    h.candidate_count,
                    h.candidate_offset,
                    batch.selection_offsets[row],
                )
                || l.dispatch_generation() == 0
                || l.recurrent_synapse_count == 0
                || l.decoder_synapse_count == 0
                || !(CANDIDATE_FEATURE_COUNT as u32..=64).contains(&l.decoder_input_stride)
                || l.scheduled_tile_visits == 0
                || l.scheduled_synapse_ops == 0
                || l.scheduled_work_checksum
                    != act.scheduled_work_checksum(l.scheduled_tile_visits, l.scheduled_synapse_ops)
                || (
                    pend.schema_version,
                    pend.slot,
                    pend.slot_generation,
                    pend.active_activation_side,
                    pend.dispatch_generation,
                ) != (
                    expected_schema,
                    h.slot,
                    h.slot_generation,
                    exp_side,
                    [h.dispatch_generation_lo, h.dispatch_generation_hi],
                ),
            GpuClosedLoopError::MalformedUpload
        );
        let cand_count = to_usize(l.candidate_count)?;
        let cand_off = to_usize(l.candidate_offset)?;
        for ci in 0..cand_count {
            let cs = add_usize(cand_off, mul_usize(ci, GPU_CANDIDATE_RECORD_WORDS)?)?;
            let slice = batch
                .dispatch_header_words
                .get(cs..add_usize(cs, GPU_CANDIDATE_RECORD_WORDS)?)
                .ok_or(GpuClosedLoopError::MalformedUpload)?;
            let c = GpuCandidateRecord::from_words(slice)?;
            let exp_feat = add_u32(l.decoder_learning_input_offset, mul_u32(to_u32(ci)?, l.decoder_input_stride)?)?;
            if c.candidate_index != to_u32(ci)? || c.feature_offset != exp_feat {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
        }
        let exp_out_off = add_u32(
            add_u32(
                add_u32(
                    add_u32(l.decoder_learning_input_offset, mul_u32(l.candidate_count, l.decoder_input_stride)?)?,
                    mul_u32(l.candidate_count, 4)?,
                )?,
                256,
            )?,
            batch.object_input_counts[row],
        )?;
        let row_end = batch.frame_payload_row_ends[row];
        bail_if!(
            l.outcome_offset != exp_out_off
                || row_end > batch.frame_payload_words.len()
                || batch.headers.get(row + 1).is_some_and(|next| next.sensory_offset as usize != row_end)
                || h.sensory_offset > l.outcome_offset,
            GpuClosedLoopError::MalformedUpload
        );
        let p_start = to_usize(l.outcome_offset)?;
        let p_end = add_usize(p_start, crate::GPU_PENDING_ELIGIBILITY_WORDS)?;
        if p_end > row_end || batch.frame_payload_words[p_start..p_end] != *pend.words() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let identities = &batch.candidate_exploration_identities[row];
        let id_end = add_usize(p_end, mul_usize(cand_count, crate::GAME_EXPLORATION_IDENTITY_WORDS)?)?;
        bail_if!(
            identities.len() != cand_count
                || id_end > row_end
                || identities.iter().enumerate().any(|(i, id)| {
                    let s = p_end + i * crate::GAME_EXPLORATION_IDENTITY_WORDS;
                    batch.frame_payload_words[s..s + crate::GAME_EXPLORATION_IDENTITY_WORDS] != *id
                }),
            GpuClosedLoopError::MalformedUpload
        );
        let row_base = mul_usize(row, GPU_ACTIVE_DISPATCH_ROW_WORDS)?;
        let l_start = row_base + GPU_PERCEPTION_DISPATCH_ROW_WORDS;
        let m_start = l_start + GPU_LEARNING_HEADER_WORDS;
        let m_end = add_usize(m_start, crate::GPU_MEMORY_CONTEXT_HEADER_WORDS)?;
        if batch.dispatch_header_words[l_start..m_start] != *l.words() || m_end > batch.dispatch_header_words.len() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let mem_words = &batch.dispatch_header_words[m_start..m_end];
        match &batch.memory_context_bindings[row] {
            None => {
                bail_if!(id_end != row_end || mem_words.iter().any(|&w| w != 0), GpuClosedLoopError::MalformedUpload);
            }
            Some(mb) => {
                let mh = GpuMemoryContextHeader::from_words(mem_words)?;
                let h_tick = join_u64(h.tick_lo, h.tick_hi);
                let final_words = crate::split_u64x4(mb.final_frame_digest.0);
                bail_if!(
                    mh.schema_version == 0
                        || (
                            mh.class_id,
                            mh.slot,
                            mh.slot_generation,
                            mh.tick(),
                            mh.candidate_count,
                            mh.candidate_offset,
                            mh.brain_slot_index,
                            mh.decoder_learning_input_offset,
                        ) != (
                            h.class_id,
                            h.slot,
                            h.slot_generation,
                            h_tick,
                            h.candidate_count,
                            h.candidate_offset,
                            h.brain_slot_index,
                            l.decoder_learning_input_offset,
                        )
                        || to_usize(mh.perception_header_index)? != row_base
                        || mh.profile_id == 0
                        || mh.profile_schema_version == 0
                        || mh.sensory_abi_version == 0
                        || mh.neural_receptor_effects_offset == 0
                        || (mb.slot, mb.slot_generation, mb.perception_header_index, u32::from(mb.candidate_count))
                            != (mh.slot, mh.slot_generation, mh.perception_header_index, mh.candidate_count)
                        || mb.base_frame_digest.0 == [0; 4]
                        || mb.context_digest.0 == [0; 4]
                        || mb.final_frame_digest.0 == [0; 4]
                        || pend.frame_digest != final_words,
                    BAD
                );
                let mr_start = to_usize(mh.memory_context_offset)?;
                let mr_end = add_usize(
                    mr_start,
                    mul_usize(to_usize(mh.candidate_count)?, crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS)?,
                )?;
                let cr_end = add_usize(
                    mr_end,
                    mul_usize(to_usize(mh.candidate_count)?, crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS)?,
                )?;
                let rec_start = to_usize(mh.neural_receptor_effects_offset)?;
                let rec_end = add_usize(rec_start, crate::GPU_NEURAL_RECEPTOR_EFFECTS_WORDS)?;
                let blk_end = add_usize(rec_end, cand_count)?;
                if mr_start != id_end || cr_end > row_end || rec_start != cr_end || blk_end != row_end {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                for ci in 0..mh.candidate_count {
                    let ms = mr_start + to_usize(ci)? * crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS;
                    let mr = GpuCandidateMemoryRecord::from_words(
                        &batch.frame_payload_words[ms..ms + crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS],
                    )?;
                    bail_if!(
                        mr.candidate_index != ci
                            || !(0.0..=1.0).contains(&mr.target_confidence)
                            || !(0.0..=1.0).contains(&mr.family_confidence)
                            || mr.target_latent.iter().chain(&mr.family_value).any(|v| !v.is_finite()),
                        GpuClosedLoopError::NonFinitePayload
                    );
                    let cs = mr_end + to_usize(ci)? * crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS;
                    let cr = GpuCognitiveProjectionRecord::from_words(
                        &batch.frame_payload_words[cs..cs + crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS],
                    )?;
                    bail_if!(
                        cr.candidate_index != ci
                            || cr.reserved != 0
                            || cr.reserved_tail != [0; 2]
                            || cr.forecast_available > 1
                            || (cr.schema_version == 1
                                && l.decoder_input_stride < u32::from(alife_core::COGNITIVE_CHANNEL_LANE_END))
                            || cr.values.iter().any(|v| !v.is_finite())
                            || (cr.schema_version == 0
                                && (cr.forecast_available != 0 || cr.values.iter().any(|&v| v != 0.0)))
                            || cr.schema_version > 1,
                        GpuClosedLoopError::MalformedUpload
                    );
                }
                let rec = GpuNeuralReceptorEffectsRecord::from_words(&batch.frame_payload_words[rec_start..rec_end])?;
                bail_if!(
                    rec.schema_version != 1
                        || rec.source_chemistry_version == 0
                        || join_u64(rec.tick_lo, rec.tick_hi) != mh.tick()
                        || rec.reserved != [0; 2]
                        || rec.words()[4..14].iter().any(|&w| !f32::from_bits(w).is_finite()),
                    GpuClosedLoopError::MalformedUpload
                );
                bail_if!(
                    batch.frame_payload_words[rec_end..blk_end]
                        .iter()
                        .any(|&w| !(0.0..=1.0).contains(&f32::from_bits(w))),
                    GpuClosedLoopError::NonFinitePayload
                );
            }
        }
        let a_end = add_usize(m_end, crate::GPU_ACTIVITY_DISPATCH_HEADER_WORDS)?;
        if a_end > batch.dispatch_header_words.len() || batch.dispatch_header_words[m_end..a_end] != *act.words() {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
    }
    Ok(())
}

fn create_neural_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries = crate::neural_binding_manifest().map(|m| wgpu::BindGroupLayoutEntry {
        binding: m.binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: matches!(m.access, crate::GpuBufferAccess::ReadOnly) },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(m.minimum_binding_size_bytes),
        },
        count: None,
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("closed-loop-neural-bind-group-layout"),
        entries: &entries,
    })
}

#[cfg(any(test, debug_assertions, feature = "hot-shaders"))]
fn validate_production_shader_contract(source: &str, required_entries: &[&str]) -> GpuResult<()> {
    let module = naga::front::wgsl::parse_str(source).map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
    let version = module.constants.iter().find_map(|(_, c)| {
        (c.name.as_deref() == Some("GPU_CLOSED_LOOP_LAYOUT_VERSION")).then(|| &module.global_expressions[c.init])
    });
    if !matches!(version, Some(naga::Expression::Literal(naga::Literal::U32(v))) if *v == crate::GPU_CLOSED_LOOP_LAYOUT_VERSION)
    {
        return Err(GpuClosedLoopError::LayoutMismatch);
    }
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
    let mut reflected = BTreeMap::new();
    for (_, g) in module.global_variables.iter() {
        let Some(b) = g.binding.as_ref() else { continue };
        let naga::AddressSpace::Storage { access } = g.space else { return Err(GpuClosedLoopError::LayoutMismatch) };
        bail_if!(reflected.insert((b.group, b.binding), access).is_some(), GpuClosedLoopError::LayoutMismatch);
    }
    let manifest = crate::neural_binding_manifest();
    bail_if!(reflected.len() != manifest.len(), GpuClosedLoopError::LayoutMismatch);
    for exp in manifest {
        let access = match exp.access {
            crate::GpuBufferAccess::ReadOnly => naga::StorageAccess::LOAD,
            crate::GpuBufferAccess::ReadWrite => naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
        };
        if exp.minimum_binding_size_bytes == 0 || reflected.get(&(exp.group, exp.binding)) != Some(&access) {
            return Err(GpuClosedLoopError::LayoutMismatch);
        }
    }
    for &req in required_entries {
        if module.entry_points.iter().filter(|e| e.name == req && e.stage == naga::ShaderStage::Compute).count() != 1 {
            return Err(GpuClosedLoopError::LayoutMismatch);
        }
    }
    Ok(())
}
