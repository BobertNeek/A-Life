//! GPU device ownership and closed-loop transaction state.
//!
//! The world supplies current perception and unscored candidates. This module
//! owns the one authoritative device, fixed class arenas, generation-checked
//! capabilities, bounded selection readback, and fail-stop transaction state.

#[cfg(feature = "hot-weight-workbench")]
mod hot_weight_workbench;
#[cfg(feature = "hot-weight-workbench")]
pub use hot_weight_workbench::*;
#[cfg(feature = "training-rollout")]
mod live_policy;
#[cfg(feature = "gpu-tests")]
mod software_training_test;
mod tick;
#[cfg(feature = "training-rollout")]
pub use live_policy::GpuLivePolicyInstallReceipt;
#[cfg(feature = "training-rollout")]
mod training_capture;
#[cfg(feature = "training-rollout")]
pub use training_capture::GpuTrainingCaptureMetrics;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use alife_core::{
    ActionId, ActionTarget, Blake3Digest, BrainActivityPolicyV1, BrainCapacityClass, BrainClassId,
    BrainDispatchIdentity, BrainPhenotype, BrainWorkCounters, BrainWorkReceipt, CandidateActionFamily,
    CanonicalDigestBuilder, CoactivationEvidence, Confidence, DendriticBranchSet, ExperiencePatch,
    FinalizedMemoryRecall, GpuPressureSample, GpuPressureSampleInput, LearningCommitToken, LearningSequenceGuard,
    NeuralActionSelection, NeuralReceptorFrame, NeuralThrottleDecision, NeuralThrottleLevel, OrganismId,
    OutcomeCreditPacket, PerceptionBaseDigest, PerceptionFrame, PerceptionFrameDigest, PhenotypeHash,
    ScaffoldContractError, SensorProfile, SpeechMotorPayload, Validate, BRAIN_ATP_BASAL_DEBIT_Q16, BRAIN_ATP_Q16_MAX,
    BRAIN_ATP_SLEEP_RECOVERY_Q16, REQUIRED_GPU_FEATURE_MASK,
};
use serde::{Deserialize, Serialize};

use crate::closed_loop_buffers::GpuFixedSlotUpload;
use crate::closed_loop_pipeline::{parallel_kernel_compile_allowed, GpuFastPlasticityMalformedReceipt};
use crate::{
    derive_executed_work, AddLifetimeSynapse, GpuActiveBatchEntry, GpuActiveBatchUpload, GpuAdmissionReceipt,
    GpuAllocationEventKind, GpuAllocationEventReceipt, GpuAuthorityReceiptV1, GpuBrainSlot, GpuClosedLoopError,
    GpuClosedLoopKernelSet, GpuClosedLoopPipelines, GpuCompactMapTicket, GpuFastPlasticityBatchEntry,
    GpuFixedClassArenaBuffers, GpuFixedClassArenaPlan, GpuFixedSlotRanges, GpuLearningReceipt,
    GpuLiveTopologyCheckpointV1, GpuMemoryContextDispatchReceipt, GpuMemoryContextUpload, GpuOutcomeCreditRecord,
    GpuPendingEligibilityRecord, GpuPerceptionUpload, GpuPreparedActiveBatch, GpuRuntimeBudget, GpuRuntimeProfile,
    GpuSelectorLogitCapture, GpuTimestampQueryResources, GpuV11CausalState, GpuV11Checkpoint, GpuV11WorkReceipt,
    GpuValidatedClassBatch, PendingEligibilityDiscardReceipt, PendingEligibilityIdentity, PendingEligibilityReceipt,
    GPU_CLOSED_LOOP_LAYOUT_VERSION,
};

pub const GPU_HARDWARE_RECEIPT_SCHEMA_VERSION: u16 = 1;

/// Raw device evidence retained after an injected plasticity rejection.
#[cfg(feature = "gpu-tests")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPlasticityProbeForTest {
    pub receipt: Vec<u32>,
    pub learning: Vec<u32>,
    pub pending: Vec<u32>,
    pub active_lifetime: Vec<u32>,
    pub active_fast: Vec<u32>,
    pub replay_spans: Vec<u32>,
    pub replay_samples: Vec<u32>,
    pub replay_events: Vec<u32>,
    pub synapse_count: u32,
    pub host_generations: [u64; 6],
}
pub const GPU_DRIVER_DIGEST_DOMAIN: &[u8] = b"alife.gpu.hardware.driver.v1";
pub const GPU_FEATURE_DIGEST_DOMAIN: &[u8] = b"alife.gpu.hardware.features.v1";
pub const GPU_LIMITS_DIGEST_DOMAIN: &[u8] = b"alife.gpu.hardware.limits.v1";

const BACKEND_VERSION: &str = env!("CARGO_PKG_VERSION");
static NEXT_BACKEND_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_HARDWARE_RECEIPT_GENERATION: AtomicU64 = AtomicU64::new(1);
const GPU_TIMESTAMP_QUERY_COUNT: u32 = 2;
const GPU_TIMESTAMP_READBACK_BYTES: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactGpuTimestampPeriod {
    significand: u32,
    binary_exponent: i16,
}

impl ExactGpuTimestampPeriod {
    fn try_from_f32_bits(bits: u32) -> Result<Self, ScaffoldContractError> {
        let sign = bits >> 31;
        let exponent_bits = (bits >> 23) & 0xff;
        let mantissa = bits & 0x7f_ffff;
        if sign != 0 || exponent_bits == 0xff || (exponent_bits == 0 && mantissa == 0) {
            return Err(ScaffoldContractError::GpuTimestampQueryUnavailable);
        }
        let (significand, binary_exponent) = if exponent_bits == 0 {
            (mantissa, -149)
        } else {
            (
                (1 << 23) | mantissa,
                i16::try_from(exponent_bits).map_err(|_| ScaffoldContractError::GpuTimestampQueryUnavailable)?
                    - 127
                    - 23,
            )
        };
        Ok(Self { significand, binary_exponent })
    }

    fn elapsed_ns(self, begin: u64, end: u64) -> Result<u64, ScaffoldContractError> {
        let ticks = self.delta_ticks(begin, end)?;
        let scaled = u128::from(ticks)
            .checked_mul(u128::from(self.significand))
            .ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)?;
        let nanoseconds = if self.binary_exponent >= 0 {
            scaled
                .checked_shl(u32::from(self.binary_exponent.unsigned_abs()))
                .ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)?
        } else {
            let shift = u32::from(self.binary_exponent.unsigned_abs());
            if shift >= u128::BITS {
                1
            } else {
                let quotient = scaled >> shift;
                let remainder_mask = (1_u128 << shift) - 1;
                quotient
                    .checked_add(u128::from(scaled & remainder_mask != 0))
                    .ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)?
            }
        };
        u64::try_from(nanoseconds).map_err(|_| ScaffoldContractError::GpuTimestampQueryUnavailable)
    }

    fn delta_ticks(self, begin: u64, end: u64) -> Result<u64, ScaffoldContractError> {
        end.checked_sub(begin).filter(|ticks| *ticks != 0).ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)
    }

    fn period_ns_q24(self) -> Result<u64, ScaffoldContractError> {
        let exponent = i32::from(self.binary_exponent) + 24;
        let scaled = u128::from(self.significand);
        let rounded = if exponent >= 0 {
            scaled.checked_shl(exponent as u32).ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)?
        } else {
            let shift = exponent.unsigned_abs();
            if shift >= u128::BITS {
                0
            } else {
                scaled.checked_add(1_u128 << (shift - 1)).ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)?
                    >> shift
            }
        };
        u64::try_from(rounded)
            .ok()
            .filter(|value| *value != 0)
            .ok_or(ScaffoldContractError::GpuTimestampQueryUnavailable)
    }
}

fn timestamp_mapping_completed(receiver: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>) -> bool {
    matches!(receiver.try_recv(), Ok(Ok(())))
}

struct GpuTimestampResources {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    period: ExactGpuTimestampPeriod,
}

impl GpuTimestampResources {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self, ScaffoldContractError> {
        validate_required_device_features(device.features())?;
        let period = ExactGpuTimestampPeriod::try_from_f32_bits(queue.get_timestamp_period().to_bits())?;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("closed-loop-runtime-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: GPU_TIMESTAMP_QUERY_COUNT,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("closed-loop-runtime-timestamp-resolve"),
            size: GPU_TIMESTAMP_READBACK_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("closed-loop-runtime-timestamp-readback"),
            size: GPU_TIMESTAMP_READBACK_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self { query_set, resolve_buffer, readback_buffer, period })
    }

    fn read_range(&self) -> Result<(u64, u64), ScaffoldContractError> {
        let mapped = self.readback_buffer.slice(..GPU_TIMESTAMP_READBACK_BYTES).get_mapped_range().map_err(|_| {
            self.readback_buffer.unmap();
            ScaffoldContractError::GpuTimestampQueryUnavailable
        })?;
        let bytes: &[u8] = &mapped;
        let begin = u64::from_le_bytes(
            bytes[0..8].try_into().map_err(|_| ScaffoldContractError::GpuTimestampQueryUnavailable)?,
        );
        let end = u64::from_le_bytes(
            bytes[8..16].try_into().map_err(|_| ScaffoldContractError::GpuTimestampQueryUnavailable)?,
        );
        drop(mapped);
        self.readback_buffer.unmap();
        Ok((begin, end))
    }

    fn read_delta_and_elapsed_ns(&self) -> Result<(u64, u64), ScaffoldContractError> {
        let (begin, end) = self.read_range()?;
        Ok((self.period.delta_ticks(begin, end)?, self.period.elapsed_ns(begin, end)?))
    }

    fn period_ns_q24(&self) -> Result<u64, ScaffoldContractError> {
        self.period.period_ns_q24()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuHardwareReceipt {
    pub schema_version: u16,
    pub generation: u64,
    pub backend_api: String,
    pub adapter_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_digest: [u64; 4],
    pub feature_digest: [u64; 4],
    pub limits_digest: [u64; 4],
    pub gpu_layout_version: u16,
    pub backend_version: String,
}

/// Activity snapshot whose runtime handle fields are
/// validated before the app canonicalizes this into portable world records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuActivityRuntimeSnapshot {
    pub next_sequence_cursor: u64,
    pub brain_atp_q16: u32,
    pub last_world_atp_tick: Option<u64>,
    pub next_completed_gpu_time_ns: u64,
    pub pressure: Option<GpuPressureSample>,
    pub throttle: Option<NeuralThrottleDecision>,
    pub work: Option<BrainWorkReceipt>,
}

/// Portable activity record accepted only as data for rebinding to a newly
/// allocated handle. It carries no backend instance, slot, or generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPortableActivityRestoreRecord {
    pub policy_version: u16,
    pub organism_id_raw: u64,
    pub tick: u64,
    pub class_id_raw: u16,
    pub sequence_cursor: u64,
    pub dispatch_generation: u64,
    pub frame_digest: [u64; 4],
    pub source_dispatch_generation: u64,
    pub source_frame_digest: [u64; 4],
    pub completed_gpu_time_ns: u64,
    pub queue_depth: u32,
    pub logical_heap_pressure_q16: u32,
    pub brain_atp_fraction_q16: u32,
    pub level: NeuralThrottleLevel,
    pub microsteps: u8,
    pub enabled_route_ids: Vec<u16>,
    pub route_schedule_digest: [u64; 4],
    pub work: BrainWorkCounters,
    pub neural_cost_q24: u64,
    pub atp_before_q16: u32,
    pub atp_debit_q16: u32,
    pub atp_after_q16: u32,
    pub policy_digest: [u64; 4],
}

/// Portable activity continuation rebound only after a new opaque handle exists.
/// Runtime slots and generations are deliberately absent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuActivityRestoreInput {
    pub next_sequence_cursor: u64,
    pub checkpoint_tick: u64,
    pub next_completed_gpu_time_ns: u64,
    pub brain_atp_q16: u32,
    pub last_world_atp_tick: Option<u64>,
    pub record: Option<GpuPortableActivityRestoreRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuBackendState {
    Ready,
    DeviceLost { last_checkpoint_digest: Option<[u64; 4]> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuBrainHandle {
    backend_instance_id: NonZeroU64,
    class_id: BrainClassId,
    slot: u32,
    generation: u32,
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
}

impl GpuBrainHandle {
    pub(crate) const fn new(
        backend_instance_id: NonZeroU64,
        class_id: BrainClassId,
        slot: u32,
        generation: u32,
        organism_id: OrganismId,
        phenotype_hash: PhenotypeHash,
    ) -> Self {
        Self { backend_instance_id, class_id, slot, generation, organism_id, phenotype_hash }
    }

    pub const fn class_id(self) -> BrainClassId {
        self.class_id
    }

    pub const fn slot(self) -> u32 {
        self.slot
    }

    pub const fn generation(self) -> u32 {
        self.generation
    }

    pub const fn organism_id(self) -> OrganismId {
        self.organism_id
    }

    pub const fn phenotype_hash(self) -> PhenotypeHash {
        self.phenotype_hash
    }

    #[cfg(test)]
    pub(crate) fn authority_receipt_test_fixture(
        class_id: BrainClassId,
        slot: u32,
        generation: u32,
        organism_id: OrganismId,
        phenotype_hash: PhenotypeHash,
    ) -> Self {
        Self {
            backend_instance_id: NonZeroU64::new(1).expect("non-zero test backend id"),
            class_id,
            slot,
            generation,
            organism_id,
            phenotype_hash,
        }
    }
}

/// First value that disagrees between a sealed outcome packet and the
/// decision evidence currently installed for its resident GPU brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuLearningEvidenceMismatchField {
    OutcomeTickAfterOriginating,
    ActiveActivationSide,
    DispatchGeneration,
    PhenotypeHashNonZero,
    FrameDigestNonZero,
    CandidateFeatureDigestNonZero,
    PredictionResidualRange,
    PainRange,
    HomeostaticImprovementRange,
    FrustrationRange,
    NoveltyRange,
    NeuromodulatoryLaneRange,
    PendingEligibilityPresent,
    PendingEligibilityRecordPresent,
    OrganismId,
    PhenotypeHash,
    HandleGeneration,
    PendingPhenotypeHash,
    DispatchGenerationIdentity,
    OriginatingTick,
    FrameDigest,
    ActiveActivationSideIdentity,
    CandidateIndex,
    ActionId,
    ActionFamily,
    CandidateFeatureDigest,
    JointActionSelection,
    ActiveEligibilityGeneration,
    StagingEligibilityGeneration,
    ActiveWeightGenerationNonZero,
    ReplayJournalGenerationNonZero,
    TransactionGenerationNonZero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLearningEvidenceMismatchReceipt {
    pub field: GpuLearningEvidenceMismatchField,
    pub expected: [u64; 4],
    pub actual: [u64; 4],
}

impl GpuLearningEvidenceMismatchReceipt {
    const fn scalar(field: GpuLearningEvidenceMismatchField, expected: u64, actual: u64) -> Self {
        Self { field, expected: [expected, 0, 0, 0], actual: [actual, 0, 0, 0] }
    }

    const fn words(field: GpuLearningEvidenceMismatchField, expected: [u64; 4], actual: [u64; 4]) -> Self {
        Self { field, expected, actual }
    }
}

impl std::fmt::Display for GpuLearningEvidenceMismatchReceipt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "sealed outcome credit mismatch at {:?}: expected={:x?}, actual={:x?}",
            self.field, self.expected, self.actual
        )
    }
}

/// The bounded failure classes produced by the GPU fast-plasticity apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuRuntimeApplyFastPlasticityFailureClass {
    MalformedUpload,
    StaleOrForeignHandle,
}

pub use crate::closed_loop_pipeline::GpuFastPlasticityMalformedField as GpuRuntimeApplyFastPlasticityMalformedField;

/// Lossless identity for a rejected fast-plasticity submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeApplyFastPlasticityFailureReceipt {
    pub class: GpuRuntimeApplyFastPlasticityFailureClass,
    pub class_id: u16,
    pub chunk_index: usize,
    /// Original batch index of the first entry in the rejected GPU submission.
    pub submitted_entry: usize,
    pub malformed_field: Option<GpuRuntimeApplyFastPlasticityMalformedField>,
    pub expected: Option<[u64; 4]>,
    pub actual: Option<[u64; 4]>,
}

impl std::fmt::Display for GpuRuntimeApplyFastPlasticityFailureReceipt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "apply_fast_plasticity {:?}: class_id={}, chunk_index={}, submitted_entry={}",
            self.class, self.class_id, self.chunk_index, self.submitted_entry
        )?;
        if let (Some(field), Some(expected), Some(actual)) = (self.malformed_field, self.expected, self.actual) {
            write!(formatter, ", field={field:?}, expected={expected:x?}, actual={actual:x?}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuClosedLoopTick {
    pub handle: GpuBrainHandle,
    pub dispatch_generation: u64,
    pub base_digest: PerceptionBaseDigest,
    pub frame_digest: PerceptionFrameDigest,
    pub memory_context_binding: Option<GpuMemoryContextDispatchReceipt>,
    pub active_activation_side: u8,
    pub selection: NeuralActionSelection,
    pub speech_payload: Option<SpeechMotorPayload>,
    pub factorized_motor_candidates: [u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT],
    pub pending_eligibility: PendingEligibilityReceipt,
    pub pressure: GpuPressureSample,
    pub throttle: NeuralThrottleDecision,
    pub work: BrainWorkReceipt,
    pub v11_work: GpuV11WorkReceipt,
    pub compact_readback_bytes: usize,
    pub hardware_receipt_generation: u64,
    #[cfg(feature = "training-rollout")]
    pub training_rollout: Option<crate::GpuTrainingRolloutReceipt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuNeuralTimingSample {
    pub dispatch_generation: u64,
    pub class_id_raw: u16,
    pub population: u32,
    pub inference_timestamp_ticks: u64,
    pub plasticity_timestamp_ticks: u64,
    pub timestamp_period_ns_q24: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingInferenceTiming {
    dispatch_generation: u64,
    class_id_raw: Option<u16>,
    population: u32,
    inference_timestamp_ticks: u64,
}

/// One finalized candidate-memory context bound to an exact live brain handle
/// and immutable perception frame.
#[derive(Debug, Clone, Copy)]
pub struct GpuClosedLoopMemoryTickInput<'a> {
    handle: GpuBrainHandle,
    frame: &'a PerceptionFrame,
    memory_upload: &'a GpuMemoryContextUpload,
}

impl<'a> GpuClosedLoopMemoryTickInput<'a> {
    pub fn try_new(
        handle: GpuBrainHandle,
        frame: &'a PerceptionFrame,
        memory_upload: &'a GpuMemoryContextUpload,
    ) -> Result<Self, ScaffoldContractError> {
        frame.validate()?;
        Self::try_new_runtime(handle, frame, memory_upload)
    }

    pub fn try_new_runtime(
        handle: GpuBrainHandle,
        frame: &'a PerceptionFrame,
        memory_upload: &'a GpuMemoryContextUpload,
    ) -> Result<Self, ScaffoldContractError> {
        if handle.organism_id != frame.organism_id()
            || memory_upload.header.class_id != u32::from(handle.class_id.raw())
            || memory_upload.header.slot != handle.slot
            || memory_upload.header.slot_generation != handle.generation
            || memory_upload.header.tick() != frame.tick().raw()
            || memory_upload.base_frame_digest != frame.base_digest()
            || memory_upload.context_digest != frame.context().canonical_digest()
            || memory_upload.final_frame_digest != frame.frame_digest()
            || memory_upload.neural_receptor_effects.is_none()
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        Ok(Self { handle, frame, memory_upload })
    }
}

/// Mixed-class memory-aware runtime tick input. The backend still groups rows
/// by class internally and submits all class pipelines in one command buffer.
#[derive(Debug)]
pub struct GpuClosedLoopMemoryBatchInput<'a> {
    members: Vec<GpuClosedLoopMemoryTickInput<'a>>,
}

impl<'a> GpuClosedLoopMemoryBatchInput<'a> {
    pub fn try_new(members: Vec<GpuClosedLoopMemoryTickInput<'a>>) -> Result<Self, ScaffoldContractError> {
        if members.is_empty() {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        Ok(Self { members })
    }
}

#[derive(Clone, Copy)]
struct GpuRuntimeTickInput<'a> {
    handle: GpuBrainHandle,
    frame: &'a PerceptionFrame,
    memory_upload: Option<&'a GpuMemoryContextUpload>,
}

fn take_atomic_nonzero(allocator: &AtomicU64) -> Result<NonZeroU64, GpuClosedLoopError> {
    let value = allocator
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| current.checked_add(1))
        .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
    NonZeroU64::new(value).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}

fn next_backend_instance_id() -> Result<NonZeroU64, GpuClosedLoopError> {
    take_atomic_nonzero(&NEXT_BACKEND_INSTANCE_ID)
}

fn next_hardware_receipt_generation() -> Result<NonZeroU64, GpuClosedLoopError> {
    take_atomic_nonzero(&NEXT_HARDWARE_RECEIPT_GENERATION)
}

fn canonical_driver_digest(driver: &str, driver_info: &str) -> [u64; 4] {
    let mut digest = CanonicalDigestBuilder::new(GPU_DRIVER_DIGEST_DOMAIN);
    digest.write_sequence_len(2);
    digest.write_utf8(driver);
    digest.write_utf8(driver_info);
    digest.finish256()
}

fn canonical_feature_digest(requested: wgpu::Features, enabled: wgpu::Features) -> [u64; 4] {
    let requested = requested.bits().0;
    let enabled = enabled.bits().0;
    let mut digest = CanonicalDigestBuilder::new(GPU_FEATURE_DIGEST_DOMAIN);
    digest.write_sequence_len(4);
    for word in [requested[0], requested[1], enabled[0], enabled[1]] {
        digest.write_u64(word);
    }
    digest.finish256()
}

fn canonical_limit_words(limits: &wgpu::Limits) -> [u64; 57] {
    [
        u64::from(limits.max_texture_dimension_1d),
        u64::from(limits.max_texture_dimension_2d),
        u64::from(limits.max_texture_dimension_3d),
        u64::from(limits.max_texture_array_layers),
        u64::from(limits.max_bind_groups),
        u64::from(limits.max_bind_groups_plus_vertex_buffers),
        u64::from(limits.max_bindings_per_bind_group),
        u64::from(limits.max_dynamic_uniform_buffers_per_pipeline_layout),
        u64::from(limits.max_dynamic_storage_buffers_per_pipeline_layout),
        u64::from(limits.max_sampled_textures_per_shader_stage),
        u64::from(limits.max_samplers_per_shader_stage),
        u64::from(limits.max_storage_buffers_per_shader_stage),
        u64::from(limits.max_storage_textures_per_shader_stage),
        u64::from(limits.max_uniform_buffers_per_shader_stage),
        u64::from(limits.max_binding_array_elements_per_shader_stage),
        u64::from(limits.max_binding_array_acceleration_structure_elements_per_shader_stage),
        u64::from(limits.max_binding_array_sampler_elements_per_shader_stage),
        limits.max_uniform_buffer_binding_size,
        limits.max_storage_buffer_binding_size,
        u64::from(limits.max_vertex_buffers),
        limits.max_buffer_size,
        u64::from(limits.max_vertex_attributes),
        u64::from(limits.max_vertex_buffer_array_stride),
        u64::from(limits.max_inter_stage_shader_variables),
        u64::from(limits.min_uniform_buffer_offset_alignment),
        u64::from(limits.min_storage_buffer_offset_alignment),
        u64::from(limits.max_color_attachments),
        u64::from(limits.max_color_attachment_bytes_per_sample),
        u64::from(limits.max_compute_workgroup_storage_size),
        u64::from(limits.max_compute_invocations_per_workgroup),
        u64::from(limits.max_compute_workgroup_size_x),
        u64::from(limits.max_compute_workgroup_size_y),
        u64::from(limits.max_compute_workgroup_size_z),
        u64::from(limits.max_compute_workgroups_per_dimension),
        u64::from(limits.max_immediate_size),
        u64::from(limits.max_non_sampler_bindings),
        u64::from(limits.max_task_workgroup_total_count),
        u64::from(limits.max_task_workgroups_per_dimension),
        u64::from(limits.max_mesh_workgroup_total_count),
        u64::from(limits.max_mesh_workgroups_per_dimension),
        u64::from(limits.max_task_invocations_per_workgroup),
        u64::from(limits.max_task_invocations_per_dimension),
        u64::from(limits.max_mesh_invocations_per_workgroup),
        u64::from(limits.max_mesh_invocations_per_dimension),
        u64::from(limits.max_task_payload_size),
        u64::from(limits.max_mesh_output_vertices),
        u64::from(limits.max_mesh_output_primitives),
        u64::from(limits.max_mesh_output_layers),
        u64::from(limits.max_mesh_multiview_view_count),
        u64::from(limits.max_blas_primitive_count),
        u64::from(limits.max_blas_geometry_count),
        u64::from(limits.max_tlas_instance_count),
        u64::from(limits.max_acceleration_structures_per_shader_stage),
        u64::from(limits.max_buffers_and_acceleration_structures_per_shader_stage),
        u64::from(limits.max_multiview_view_count),
        u64::from(limits.max_ray_dispatch_count),
        u64::from(limits.max_ray_recursion_depth),
    ]
}

fn canonical_limits_digest(limits: &wgpu::Limits) -> [u64; 4] {
    let words = canonical_limit_words(limits);
    let mut digest = CanonicalDigestBuilder::new(GPU_LIMITS_DIGEST_DOMAIN);
    digest.write_sequence_len(words.len());
    for word in words {
        digest.write_u64(word);
    }
    digest.finish256()
}

pub(crate) fn validate_required_gpu_layout_version(version: u32) -> Result<(), ScaffoldContractError> {
    if version == GPU_CLOSED_LOOP_LAYOUT_VERSION {
        Ok(())
    } else {
        Err(ScaffoldContractError::GpuLayoutMismatch)
    }
}

fn truncate_utf8(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let mut end = max_bytes;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}

fn backend_slug(backend: wgpu::Backend) -> Result<&'static str, ScaffoldContractError> {
    match backend {
        wgpu::Backend::Vulkan => Ok("vulkan"),
        wgpu::Backend::Metal => Ok("metal"),
        wgpu::Backend::Dx12 => Ok("dx12"),
        wgpu::Backend::Gl => Ok("gl"),
        wgpu::Backend::BrowserWebGpu => Ok("webgpu"),
        wgpu::Backend::Noop => Err(ScaffoldContractError::NeuralBackendUnavailable),
    }
}

fn build_hardware_receipt(
    info: &wgpu::AdapterInfo,
    requested_features: wgpu::Features,
    enabled_features: wgpu::Features,
    enabled_limits: &wgpu::Limits,
) -> Result<GpuHardwareReceipt, ScaffoldContractError> {
    let generation = next_hardware_receipt_generation().map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
    hardware_receipt_for_generation(info, requested_features, enabled_features, enabled_limits, generation.get())
}

fn hardware_receipt_for_generation(
    info: &wgpu::AdapterInfo,
    requested_features: wgpu::Features,
    enabled_features: wgpu::Features,
    enabled_limits: &wgpu::Limits,
    generation: u64,
) -> Result<GpuHardwareReceipt, ScaffoldContractError> {
    // Cargo validates CARGO_PKG_VERSION as SemVer; the receipt additionally
    // enforces its transport bound before consuming a process-local ID.
    if !BACKEND_VERSION.is_ascii() || BACKEND_VERSION.len() > 64 {
        return Err(ScaffoldContractError::NeuralBackendUnavailable);
    }
    Ok(GpuHardwareReceipt {
        schema_version: GPU_HARDWARE_RECEIPT_SCHEMA_VERSION,
        generation,
        backend_api: backend_slug(info.backend)?.to_owned(),
        adapter_name: truncate_utf8(&info.name, 256),
        vendor_id: info.vendor,
        device_id: info.device,
        driver_digest: canonical_driver_digest(
            &truncate_utf8(&info.driver, 256),
            &truncate_utf8(&info.driver_info, 256),
        ),
        feature_digest: canonical_feature_digest(requested_features, enabled_features),
        limits_digest: canonical_limits_digest(enabled_limits),
        gpu_layout_version: GPU_CLOSED_LOOP_LAYOUT_VERSION as u16,
        backend_version: BACKEND_VERSION.to_owned(),
    })
}

enum GpuAdapterCandidate {
    Hardware(wgpu::Adapter),
    #[cfg(test)]
    Software,
}

trait GpuDeviceFactory {
    fn request_adapters(&self) -> Result<Vec<GpuAdapterCandidate>, ScaffoldContractError>;

    fn request_device(
        &self,
        adapter: &wgpu::Adapter,
        descriptor: &wgpu::DeviceDescriptor<'_>,
    ) -> Result<(wgpu::Device, wgpu::Queue), ScaffoldContractError>;
}

struct WgpuDeviceFactory;

fn requested_backends(value: Option<std::ffi::OsString>) -> Result<wgpu::Backends, ScaffoldContractError> {
    match value.as_deref() {
        None => Ok(wgpu::Backends::PRIMARY | wgpu::Backends::SECONDARY),
        Some(value) if value == "vulkan" => Ok(wgpu::Backends::VULKAN),
        Some(value) if value == "dx12" => Ok(wgpu::Backends::DX12),
        Some(_) => Err(ScaffoldContractError::NeuralBackendUnavailable),
    }
}

fn requested_dx12_compiler(
    backends: wgpu::Backends,
    value: Option<std::ffi::OsString>,
) -> Result<wgpu::Dx12Compiler, ScaffoldContractError> {
    if value.is_some_and(|v| v != "dxc" || backends != wgpu::Backends::DX12) {
        return Err(ScaffoldContractError::NeuralBackendUnavailable);
    }
    // Auto falls back to FXC, which can reset the device during a neural
    // dispatch. Missing DXC must only make the DX12 adapter unavailable.
    if !backends.contains(wgpu::Backends::DX12) {
        return Ok(wgpu::Dx12Compiler::default());
    }
    #[cfg(windows)]
    if let Some(compiler) = crate::installed_dx12_compiler() {
        return Ok(compiler);
    }
    Ok(wgpu::Dx12Compiler::default_dynamic_dxc())
}

/// Apply the same explicit compiler request as the production device factory.
/// Test harnesses retain their own strict adapter/backend selection.
#[cfg(feature = "gpu-tests")]
pub fn configure_gpu_test_dx12_compiler(
    descriptor: &mut wgpu::InstanceDescriptor,
) -> Result<(), ScaffoldContractError> {
    descriptor.backend_options.dx12.shader_compiler =
        requested_dx12_compiler(descriptor.backends, std::env::var_os("ALIFE_GPU_DX12_COMPILER"))?;
    Ok(())
}

impl GpuDeviceFactory for WgpuDeviceFactory {
    fn request_adapters(&self) -> Result<Vec<GpuAdapterCandidate>, ScaffoldContractError> {
        let backends = requested_backends(std::env::var_os("ALIFE_GPU_BACKEND"))?;
        let compiler = requested_dx12_compiler(backends, std::env::var_os("ALIFE_GPU_DX12_COMPILER"))?;
        pollster::block_on(async {
            let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
            descriptor.backends = backends;
            descriptor.backend_options.dx12.shader_compiler = compiler;
            let instance = wgpu::Instance::new(descriptor);
            let required_features = wgpu::Features::empty();
            let required_limits = required_device_limits();
            let mut adapters = instance
                .enumerate_adapters(backends)
                .await
                .into_iter()
                .filter(|adapter| {
                    let info = adapter.get_info();
                    backends.contains(wgpu::Backends::from(info.backend))
                        && info.device_type != wgpu::DeviceType::Cpu
                        && info.backend != wgpu::Backend::Noop
                        && backend_slug(info.backend).is_ok()
                        && adapter.features().contains(required_features)
                        && required_limits.check_limits(&adapter.limits())
                })
                .collect::<Vec<_>>();
            adapters.sort_by_key(|adapter| {
                let info = adapter.get_info();
                let backend_rank = match info.backend {
                    wgpu::Backend::Vulkan => 0,
                    wgpu::Backend::Metal => 1,
                    wgpu::Backend::Dx12 => 2,
                    wgpu::Backend::BrowserWebGpu => 3,
                    wgpu::Backend::Gl => 4,
                    wgpu::Backend::Noop => 5,
                };
                let device_rank = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    _ => 2,
                };
                (
                    backend_rank,
                    device_rank,
                    info.vendor,
                    info.device,
                    info.device_pci_bus_id.clone(),
                    info.name.clone(),
                    info.driver.clone(),
                    info.driver_info.clone(),
                )
            });
            if adapters.is_empty() {
                Err(ScaffoldContractError::NeuralBackendUnavailable)
            } else {
                Ok(adapters.into_iter().map(GpuAdapterCandidate::Hardware).collect())
            }
        })
    }

    fn request_device(
        &self,
        adapter: &wgpu::Adapter,
        descriptor: &wgpu::DeviceDescriptor<'_>,
    ) -> Result<(wgpu::Device, wgpu::Queue), ScaffoldContractError> {
        crate::startup_diagnostics::prepare();
        crate::startup_diagnostics::request_device_result(
            pollster::block_on(adapter.request_device(descriptor)),
            || crate::startup_diagnostics::AdapterContext::from_info(&adapter.get_info()),
            descriptor.label.unwrap_or("unlabeled"),
            crate::startup_diagnostics::emit,
        )
    }
}

struct RequiredGpuDevice {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    hardware: GpuHardwareReceipt,
    lost: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GpuBrainSlotOwnership {
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    sensor_profile: SensorProfile,
}

pub(crate) struct ResidentBrainSlot {
    pub(crate) developmental_plasticity: crate::GpuDevelopmentalPlasticity,
    ownership: GpuBrainSlotOwnership,
    pub(crate) phenotype: BrainPhenotype,
    pub(crate) cached_factorized_motor_channels: Option<Vec<alife_core::MotorChannel>>,
    #[cfg(feature = "training-rollout")]
    training_phenotype: Option<TrainingPhenotypeCache>,
    pub(crate) brain_slot: GpuBrainSlot,
    pub(crate) ranges: GpuFixedSlotRanges,
    pub(crate) active_eligibility_bank: u8,
    pub(crate) active_eligibility_generation: u64,
    pub(crate) inactive_eligibility_generation: u64,
    pub(crate) active_weight_bank: u8,
    pub(crate) active_weight_generation: u64,
    pub(crate) replay_journal_generation: u64,
    pub(crate) replay_journal_cursor: u32,
    pub(crate) replay_journal_event_count: u32,
    pub(crate) transaction_generation: u64,
    pub(crate) logical_dispatch_generation: u64,
    pub(crate) activity_sequence_cursor: u64,
    pub(crate) brain_atp_q16: u32,
    pub(crate) last_world_atp_tick: Option<u64>,
    pub(crate) last_completed_gpu_time_ns: u64,
    pub(crate) last_activity: Option<ResidentActivity>,
    pub(crate) v11: GpuV11CausalState,
    pub(crate) sleep_plan: alife_core::SleepConsolidationPlan,
    pub(crate) learning_sequence_guard: LearningSequenceGuard,
    pub(crate) pending_eligibility: Option<PendingEligibilityReceipt>,
    pub(crate) pending_eligibility_record: Option<GpuPendingEligibilityRecord>,
}

#[cfg_attr(feature = "hot-weight-workbench", derive(Clone))]
pub(crate) struct ResidentActivity {
    pub(crate) throttle: NeuralThrottleDecision,
    pub(crate) work: BrainWorkReceipt,
}

impl ResidentBrainSlot {
    pub(crate) fn fresh(
        handle: GpuBrainHandle,
        phenotype: BrainPhenotype,
        upload: &GpuFixedSlotUpload,
        v11: GpuV11CausalState,
        logical_dispatch_generation: u64,
    ) -> Self {
        let cached_factorized_motor_channels = phenotype.candidate_decoder().factorized_motor_channels(&phenotype).ok();
        Self {
            developmental_plasticity: crate::GpuDevelopmentalPlasticity::for_phenotype(&phenotype),
            ownership: GpuBrainSlotOwnership {
                organism_id: handle.organism_id,
                phenotype_hash: handle.phenotype_hash,
                sensor_profile: phenotype.sensor_profile(),
            },
            cached_factorized_motor_channels,
            #[cfg(feature = "training-rollout")]
            training_phenotype: None,
            brain_slot: upload.brain_slot().clone(),
            ranges: upload.ranges().clone(),
            active_eligibility_generation: 1,
            inactive_eligibility_generation: 0,
            active_eligibility_bank: 0,
            active_weight_bank: 0,
            active_weight_generation: 1,
            replay_journal_generation: 1,
            replay_journal_cursor: 0,
            replay_journal_event_count: 0,
            transaction_generation: 1,
            logical_dispatch_generation,
            activity_sequence_cursor: 1,
            brain_atp_q16: BRAIN_ATP_Q16_MAX,
            last_world_atp_tick: None,
            last_completed_gpu_time_ns: 0,
            last_activity: None,
            v11,
            sleep_plan: *phenotype.sleep_consolidation_plan(),
            phenotype,
            learning_sequence_guard: LearningSequenceGuard::new(handle.organism_id, handle.phenotype_hash),
            pending_eligibility: None,
            pending_eligibility_record: None,
        }
    }

    fn last_activity_source(&self) -> (u64, [u64; 4]) {
        self.last_activity.as_ref().map_or((0, [0; 4]), |activity| {
            let pressure = activity.throttle.pressure;
            (pressure.dispatch_generation, pressure.frame_digest)
        })
    }
}

#[cfg(feature = "training-rollout")]
struct TrainingPhenotypeCache {
    handle: GpuBrainHandle,
    phenotype: Arc<BrainPhenotype>,
}

#[cfg(feature = "training-rollout")]
fn shared_training_phenotype(
    cache: &mut Option<TrainingPhenotypeCache>,
    handle: GpuBrainHandle,
    phenotype: &BrainPhenotype,
) -> Arc<BrainPhenotype> {
    // A replacement or changed compiled graph cannot rewrite an older capture.
    // The cache lives with the resident, so retirement releases its ownership.
    if cache.as_ref().is_none_or(|cached| cached.handle != handle || cached.phenotype.as_ref() != phenotype) {
        *cache = Some(TrainingPhenotypeCache { handle, phenotype: Arc::new(phenotype.clone()) });
    }
    Arc::clone(&cache.as_ref().expect("training phenotype cached").phenotype)
}

struct PreparedLearningApply {
    developmental_plasticity: crate::GpuDevelopmentalPlasticity,
    chunk_index: usize,
    handle: GpuBrainHandle,
    packet: OutcomeCreditPacket,
    outcome: GpuOutcomeCreditRecord,
    brain_slot: GpuBrainSlot,
    pending_receipt: PendingEligibilityReceipt,
    pending_record: GpuPendingEligibilityRecord,
    active_weight_generation: u64,
    active_eligibility_generation: u64,
    replay_journal_generation: u64,
    transaction_generation: u64,
    expected_last_committed: Option<alife_core::OutcomeCreditReplayKey>,
    commit_token: LearningCommitToken,
}

pub(crate) struct ClassBucketRuntime {
    pub(crate) plan: GpuFixedClassArenaPlan,
    pub(crate) buffers: GpuFixedClassArenaBuffers,
    pub(crate) pipelines: GpuClosedLoopPipelines,
    pub(crate) slots: Vec<Option<ResidentBrainSlot>>,
    pub(crate) generations: Vec<u32>,
    pub(crate) retired: BTreeSet<u32>,
    pub(crate) free_slots: Vec<u32>,
}

impl ClassBucketRuntime {
    pub(crate) fn from_plan(
        device: &wgpu::Device,
        kernels: Arc<GpuClosedLoopKernelSet>,
        plan: GpuFixedClassArenaPlan,
    ) -> Result<Self, GpuClosedLoopError> {
        let slot_capacity = plan.slot_capacity();
        let buffers = GpuFixedClassArenaBuffers::allocate(device, &plan)?;
        let pipelines = GpuClosedLoopPipelines::from_shared_kernel_set_for_fixed_arena(device, &buffers, kernels)?;
        let slot_count = usize::try_from(slot_capacity).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        let mut free_slots = (0..slot_capacity).collect::<Vec<_>>();
        free_slots.reverse();
        Ok(Self {
            plan,
            buffers,
            pipelines,
            slots: (0..slot_count).map(|_| None).collect(),
            generations: vec![0; slot_count],
            retired: BTreeSet::new(),
            free_slots,
        })
    }

    pub(crate) fn contains(&self, handle: GpuBrainHandle) -> bool {
        self.slots.get(handle.slot as usize).and_then(Option::as_ref).is_some_and(|resident| {
            resident.brain_slot.record().slot_generation == handle.generation
                && resident.ownership.organism_id == handle.organism_id
                && resident.ownership.phenotype_hash == handle.phenotype_hash
        })
    }
}

#[derive(Default)]
pub(crate) struct ClassBucketPool {
    pub(crate) chunks: Vec<ClassBucketRuntime>,
}

impl ClassBucketPool {
    pub(crate) fn bucket_index_for_handle(&self, handle: GpuBrainHandle) -> Option<usize> {
        self.chunks.iter().position(|bucket| bucket.contains(handle))
    }

    pub(crate) fn bucket_for_handle(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<&ClassBucketRuntime, ScaffoldContractError> {
        self.bucket_index_for_handle(handle)
            .and_then(|index| self.chunks.get(index))
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    pub(crate) fn bucket_for_handle_mut(
        &mut self,
        handle: GpuBrainHandle,
    ) -> Result<&mut ClassBucketRuntime, ScaffoldContractError> {
        let index = self.bucket_index_for_handle(handle).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        self.chunks.get_mut(index).ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    pub(crate) fn resident(&self, handle: GpuBrainHandle) -> Result<&ResidentBrainSlot, ScaffoldContractError> {
        self.bucket_for_handle(handle)?
            .slots
            .get(handle.slot as usize)
            .and_then(Option::as_ref)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    pub(crate) fn resident_mut(
        &mut self,
        handle: GpuBrainHandle,
    ) -> Result<&mut ResidentBrainSlot, ScaffoldContractError> {
        self.bucket_for_handle_mut(handle)?
            .slots
            .get_mut(handle.slot as usize)
            .and_then(Option::as_mut)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    fn reusable_slot(&self, class_raw: u16, watermarks: &BTreeMap<(u16, u32), u32>) -> Option<(usize, u32, u32)> {
        self.chunks.iter().enumerate().find_map(|(chunk_index, bucket)| {
            let slot = *bucket.free_slots.last()?;
            let generation = watermarks.get(&(class_raw, slot)).copied().unwrap_or(0).checked_add(1)?;
            Some((chunk_index, slot, generation))
        })
    }
}

struct PreparedClassDispatch {
    class_id: u16,
    chunk_index: usize,
    original_indices: Vec<usize>,
    prepared: Option<GpuPreparedActiveBatch>,
    batch: Option<GpuActiveBatchUpload>,
    recorded: bool,
    map_ticket: Option<GpuCompactMapTicket>,
    selector_readback: Option<wgpu::Buffer>,
    selector_map_ticket: Option<GpuCompactMapTicket>,
    selector_captures: Option<Vec<GpuSelectorLogitCapture>>,
    validated: Option<GpuValidatedClassBatch>,
}

pub(crate) fn capacity_for_promoted_class(class_id: BrainClassId) -> Result<BrainCapacityClass, ScaffoldContractError> {
    BrainCapacityClass::production_for_id(class_id)
}

pub(crate) fn capacity_for_gpu_class(class_id: BrainClassId) -> Result<BrainCapacityClass, ScaffoldContractError> {
    BrainCapacityClass::supported_for_id(class_id)
}

fn pack_outcome_joint_selection(
    credit: &mut GpuOutcomeCreditRecord,
    identity: &PendingEligibilityIdentity,
    patch: &ExperiencePatch,
) -> Result<(), ScaffoldContractError> {
    if let Some(joint) = identity.joint_selection() {
        joint.validate_decision(patch.decision())?;
        credit.reserved = crate::pack_joint_motor_candidates(joint.candidate_slots());
    }
    Ok(())
}

fn prepare_activity_restore(
    policy: &BrainActivityPolicyV1,
    organism_id: OrganismId,
    class_id: BrainClassId,
    slot: u32,
    generation: u32,
    phenotype: &BrainPhenotype,
    input: &GpuActivityRestoreInput,
) -> Result<Option<ResidentActivity>, ScaffoldContractError> {
    if input.brain_atp_q16 > BRAIN_ATP_Q16_MAX
        || input.last_world_atp_tick.is_some_and(|tick| tick > input.checkpoint_tick)
    {
        return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
    }
    let rebound = match &input.record {
        Some(record) => {
            let record_policy =
                BrainActivityPolicyV1::for_version_and_digest(record.policy_version, record.policy_digest)?;
            if record_policy.policy_version > policy.policy_version
                || record.organism_id_raw != organism_id.raw()
                || record.class_id_raw != class_id.raw()
                || record.tick > input.checkpoint_tick
                || input.next_sequence_cursor != record.sequence_cursor.checked_add(1).unwrap_or(0)
                || record.brain_atp_fraction_q16 > BRAIN_ATP_Q16_MAX
            {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
            let identity = BrainDispatchIdentity {
                organism_id_raw: record.organism_id_raw,
                tick: record.tick,
                class_id_raw: record.class_id_raw,
                handle_slot: slot,
                handle_generation: generation,
                sequence_cursor: record.sequence_cursor,
                dispatch_generation: record.dispatch_generation,
                frame_digest: record.frame_digest,
            };
            let pressure = GpuPressureSample::try_new(
                &record_policy,
                GpuPressureSampleInput {
                    identity,
                    source_dispatch_generation: record.source_dispatch_generation,
                    source_frame_digest: record.source_frame_digest,
                    completed_gpu_time_ns: record.completed_gpu_time_ns,
                    queue_depth: record.queue_depth,
                    logical_heap_used: u64::from(record.logical_heap_pressure_q16),
                    logical_heap_capacity: u64::from(BRAIN_ATP_Q16_MAX),
                    brain_atp_remaining_q16: record.brain_atp_fraction_q16,
                    brain_atp_capacity_q16: BRAIN_ATP_Q16_MAX,
                },
            )?;
            let capacity = capacity_for_gpu_class(class_id)?;
            let requested_ponder = (record.level == NeuralThrottleLevel::Full
                && record.microsteps > phenotype.microstep_count()
                && record.microsteps <= alife_core::VNEXT_MAX_MICROSTEPS)
                .then_some(record.microsteps);
            let throttle = NeuralThrottleDecision::derive_with_ponder(
                &record_policy,
                phenotype,
                capacity.execution(),
                identity,
                pressure,
                requested_ponder,
            )?;
            if throttle.level != record.level
                || throttle.microsteps != record.microsteps
                || throttle.enabled_route_ids != record.enabled_route_ids
                || throttle.route_schedule_digest != record.route_schedule_digest
            {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
            let work = BrainWorkReceipt::try_new(&record_policy, &throttle, record.work, record.atp_before_q16)?;
            if work.neural_cost_q24 != record.neural_cost_q24
                || work.atp_debit_q16 != record.atp_debit_q16
                || work.atp_after_q16 != record.atp_after_q16
            {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
            Some(ResidentActivity { throttle, work })
        }
        None if input.next_sequence_cursor == 1 && input.next_completed_gpu_time_ns == 0 => None,
        None => return Err(ScaffoldContractError::BrainActivitySequenceMismatch),
    };

    Ok(rebound)
}

pub fn validate_activity_restore_device_free(
    policy: &BrainActivityPolicyV1,
    organism_id: OrganismId,
    class_id: BrainClassId,
    phenotype: &BrainPhenotype,
    input: &GpuActivityRestoreInput,
) -> Result<(), ScaffoldContractError> {
    prepare_activity_restore(policy, organism_id, class_id, 0, 1, phenotype, input).map(|_| ())
}

fn live_pressure_sample(
    policy: &BrainActivityPolicyV1,
    identity: BrainDispatchIdentity,
    resident: &ResidentBrainSlot,
    admission: &GpuAdmissionReceipt,
    runtime_budget: &GpuRuntimeBudget,
    #[cfg(feature = "hot-weight-workbench")] control: Option<WorkbenchPressureControl>,
) -> Result<GpuPressureSample, ScaffoldContractError> {
    let input = GpuPressureSampleInput {
        identity,
        source_dispatch_generation: resident.last_activity_source().0,
        source_frame_digest: resident.last_activity_source().1,
        completed_gpu_time_ns: resident.last_completed_gpu_time_ns,
        // The runtime waits for the submitted mixed-class batch before it
        // accepts another neural dispatch, so no older neural work is queued.
        queue_depth: 0,
        logical_heap_used: admission.logical_committed_bytes,
        logical_heap_capacity: runtime_budget.logical_neural_heap_budget_bytes,
        brain_atp_remaining_q16: resident.brain_atp_q16,
        brain_atp_capacity_q16: BRAIN_ATP_Q16_MAX,
    };
    #[cfg(feature = "hot-weight-workbench")]
    let input = match control {
        Some(control) => GpuPressureSampleInput {
            completed_gpu_time_ns: control.completed_gpu_time_ns,
            queue_depth: 0,
            logical_heap_used: control.logical_heap_used_bytes,
            logical_heap_capacity: control.logical_heap_capacity_bytes,
            ..input
        },
        None => input,
    };
    GpuPressureSample::try_new(policy, input)
}

pub(crate) fn map_gpu_contract_error(error: GpuClosedLoopError) -> ScaffoldContractError {
    match error {
        GpuClosedLoopError::LayoutMismatch => ScaffoldContractError::GpuLayoutMismatch,
        GpuClosedLoopError::StaleOrForeignHandle => ScaffoldContractError::BrainOwnershipMismatch,
        GpuClosedLoopError::MalformedUpload
        | GpuClosedLoopError::NonFinitePayload
        | GpuClosedLoopError::InvalidOffsetDomain => ScaffoldContractError::InvalidPerceptionFrame,
        GpuClosedLoopError::CapacityExceeded
        | GpuClosedLoopError::ArithmeticOverflow
        | GpuClosedLoopError::SubmissionFailed => ScaffoldContractError::NeuralBackendUnavailable,
    }
}

fn compile_v11_slot_upload(
    plan: &GpuFixedClassArenaPlan,
    slot: &GpuBrainSlot,
    phenotype: &BrainPhenotype,
    state: &GpuV11CausalState,
) -> Result<GpuFixedSlotUpload, GpuClosedLoopError> {
    let upload = plan.prepare_slot_upload(slot.record().slot, slot.record().slot_generation, phenotype)?;
    apply_v11_state(upload, state)
}

// Admission and portable recompile already prepared the validated base upload.
// Consume it directly instead of compiling the entire phenotype a second time.
pub(crate) fn apply_v11_state(
    mut upload: GpuFixedSlotUpload,
    state: &GpuV11CausalState,
) -> Result<GpuFixedSlotUpload, GpuClosedLoopError> {
    upload = upload.with_dendritic_branches(state.dendritic_branches())?;
    upload = upload.with_vnext_state(state.vnext_config(), state.vnext_sparse_edges(), state.vnext_kv_scratchpad())?;
    for span in state.sparse_spans() {
        for edge in &span.edges {
            upload = upload.with_added_lifetime_synapse(&AddLifetimeSynapse {
                source: edge.source,
                target: edge.target,
                route: edge.route,
                initial_weight: edge.weight,
                evidence: CoactivationEvidence {
                    region: u16::try_from(edge.route).map_err(|_| GpuClosedLoopError::MalformedUpload)?,
                    source: edge.source,
                    target: edge.target,
                    coactivation: 1,
                    eligibility: 0,
                    concept_gap_support: 0,
                },
            })?;
        }
    }
    Ok(upload)
}

impl GpuLiveTopologyCheckpointV1 {
    /// Device-free projection through the same fixed-slot compiler used by
    /// native restore. Physical offsets and slot generations are not identities.
    pub fn recompile_for_phenotype(
        phenotype: &BrainPhenotype,
        checkpoint: GpuV11Checkpoint,
    ) -> Result<Self, ScaffoldContractError> {
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        Self::compile_for_capacity(phenotype, checkpoint, capacity)
    }

    /// Device-free research projection. No admission, selection or gameplay path.
    #[cfg(feature = "training-rollout")]
    pub fn recompile_n4096_research(
        phenotype: &BrainPhenotype,
        checkpoint: GpuV11Checkpoint,
    ) -> Result<Self, ScaffoldContractError> {
        if checkpoint.dendritic_branches.branches().len()
            > usize::from(phenotype.cognitive_architecture().dendritic_branch_capacity())
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Self::compile_for_capacity(phenotype, checkpoint, BrainCapacityClass::n4096_research())
    }

    fn compile_for_capacity(
        phenotype: &BrainPhenotype,
        checkpoint: GpuV11Checkpoint,
        capacity: BrainCapacityClass,
    ) -> Result<Self, ScaffoldContractError> {
        phenotype.validate_against(&capacity)?;
        // One bounded CPU plan only; native admission still enforces its actual
        // device budget. This method creates no device or GPU allocation.
        let plan = GpuFixedClassArenaPlan::new(capacity, 1, u64::MAX).map_err(map_gpu_contract_error)?;
        let base = plan.prepare_slot_upload(0, 1, phenotype).map_err(map_gpu_contract_error)?;
        let state = GpuV11CausalState::restore(checkpoint)?;
        let upload = apply_v11_state(base, &state).map_err(map_gpu_contract_error)?;
        let result = upload
            .live_topology_checkpoint(phenotype.phenotype_hash(), state.checkpoint())
            .map_err(map_gpu_contract_error)?;
        result.validate_for_capacity(&capacity)?;
        Ok(result)
    }
}

enum V11TopologyUpdate<'a> {
    Rewire,
    Restore(Option<&'a GpuLiveTopologyCheckpointV1>),
}

/// Cooperative GPU-queue priority gate preventing uncapped 3D rendering on a
/// separate Vulkan/WDDM device from starving neural compute dispatches.
///
/// Engages unconditionally on medium/large inference and plasticity batches
/// (`>= 16` brains) so uncapped rendering cannot starve 20 Hz simulation ticks,
/// and requires sustained contention (`2` consecutive submits `>= 24 ms` or a
/// single submit `>= 32 ms`) before briefly gating small 4-8 creature worlds so
/// transient render overlaps do not trigger 60 Hz frame drops.
#[derive(Clone, Default)]
pub struct GpuComputePriorityGate {
    active: Arc<AtomicBool>,
    wait: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    starvation_cooldown: Arc<AtomicU8>,
    consecutive_slow_submits: Arc<AtomicU8>,
}

const COMPUTE_PRIORITY_MIN_BATCH_ROWS: usize = 16;
const COMPUTE_LARGE_BATCH_STARVATION_THRESHOLD: std::time::Duration = std::time::Duration::from_millis(14);
const COMPUTE_LARGE_BATCH_COOLDOWN_SUBMITS: u8 = 8;
const COMPUTE_SMALL_BATCH_SOFT_STARVATION_THRESHOLD: std::time::Duration = std::time::Duration::from_millis(24);
const COMPUTE_SMALL_BATCH_HARD_STARVATION_THRESHOLD: std::time::Duration = std::time::Duration::from_millis(32);
const COMPUTE_SMALL_BATCH_CONSECUTIVE_SLOW_TRIGGER: u8 = 2;
const COMPUTE_SMALL_BATCH_COOLDOWN_SUBMITS: u8 = 6;

impl std::fmt::Debug for GpuComputePriorityGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuComputePriorityGate")
            .field("active", &self.active.load(Ordering::Relaxed))
            .field("starvation_cooldown", &self.starvation_cooldown.load(Ordering::Relaxed))
            .field("consecutive_slow_submits", &self.consecutive_slow_submits.load(Ordering::Relaxed))
            .finish()
    }
}

pub(crate) struct GpuComputePriorityGuard<'a> {
    gate: &'a GpuComputePriorityGate,
}

impl Drop for GpuComputePriorityGuard<'_> {
    fn drop(&mut self) {
        self.gate.active.store(false, Ordering::Release);
        let (lock, cv) = &*self.gate.wait;
        if let Ok(mut active) = lock.lock() {
            *active = false;
            cv.notify_all();
        }
    }
}

impl GpuComputePriorityGate {
    pub(crate) fn enter(&self) -> GpuComputePriorityGuard<'_> {
        let (lock, _) = &*self.wait;
        if let Ok(mut active) = lock.lock() {
            *active = true;
        }
        self.active.store(true, Ordering::Release);
        GpuComputePriorityGuard { gate: self }
    }

    pub(crate) fn enter_for_inference_batch(&self, batch_rows: usize) -> Option<GpuComputePriorityGuard<'_>> {
        if batch_rows >= COMPUTE_PRIORITY_MIN_BATCH_ROWS || self.starvation_cooldown.load(Ordering::Relaxed) > 0 {
            Some(self.enter())
        } else {
            None
        }
    }

    pub(crate) fn enter_for_learning_batch(&self, batch_rows: usize) -> Option<GpuComputePriorityGuard<'_>> {
        if batch_rows >= COMPUTE_PRIORITY_MIN_BATCH_ROWS || self.starvation_cooldown.load(Ordering::Relaxed) > 0 {
            Some(self.enter())
        } else {
            None
        }
    }

    pub(crate) fn observe_inference_submit_elapsed(&self, batch_rows: usize, elapsed: std::time::Duration) {
        self.observe_submit_elapsed(batch_rows, elapsed, true);
    }

    pub(crate) fn observe_learning_submit_elapsed(&self, batch_rows: usize, elapsed: std::time::Duration) {
        self.observe_submit_elapsed(batch_rows, elapsed, false);
    }

    fn observe_submit_elapsed(&self, batch_rows: usize, elapsed: std::time::Duration, reset_streak_on_fast: bool) {
        if batch_rows >= COMPUTE_PRIORITY_MIN_BATCH_ROWS {
            self.consecutive_slow_submits.store(0, Ordering::Relaxed);
            if elapsed >= COMPUTE_LARGE_BATCH_STARVATION_THRESHOLD {
                self.starvation_cooldown.store(COMPUTE_LARGE_BATCH_COOLDOWN_SUBMITS, Ordering::Relaxed);
            } else {
                let current = self.starvation_cooldown.load(Ordering::Relaxed);
                if current > 0 {
                    self.starvation_cooldown.store(current - 1, Ordering::Relaxed);
                }
            }
            return;
        }
        if elapsed >= COMPUTE_SMALL_BATCH_HARD_STARVATION_THRESHOLD {
            self.consecutive_slow_submits.store(0, Ordering::Relaxed);
            self.starvation_cooldown.store(COMPUTE_SMALL_BATCH_COOLDOWN_SUBMITS, Ordering::Relaxed);
        } else if elapsed >= COMPUTE_SMALL_BATCH_SOFT_STARVATION_THRESHOLD {
            let streak = self.consecutive_slow_submits.load(Ordering::Relaxed).saturating_add(1);
            if streak >= COMPUTE_SMALL_BATCH_CONSECUTIVE_SLOW_TRIGGER {
                self.consecutive_slow_submits.store(0, Ordering::Relaxed);
                self.starvation_cooldown.store(COMPUTE_SMALL_BATCH_COOLDOWN_SUBMITS, Ordering::Relaxed);
            } else {
                self.consecutive_slow_submits.store(streak, Ordering::Relaxed);
            }
        } else {
            if reset_streak_on_fast {
                self.consecutive_slow_submits.store(0, Ordering::Relaxed);
            }
            let current = self.starvation_cooldown.load(Ordering::Relaxed);
            if current > 0 {
                self.starvation_cooldown.store(current - 1, Ordering::Relaxed);
            }
        }
    }

    /// Yields the calling render thread briefly while a neural compute submit is
    /// in flight on the GPU, bounded by `max_wait` so rendering can never hang.
    pub fn yield_if_compute_active(&self, max_wait: std::time::Duration) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let deadline = std::time::Instant::now() + max_wait;
        let (lock, cv) = &*self.wait;
        let Ok(mut active) = lock.lock() else {
            return;
        };
        while *active {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let Ok((next, _)) = cv.wait_timeout(active, deadline.saturating_duration_since(now)) else {
                break;
            };
            active = next;
        }
    }
}

pub struct GpuClosedLoopBackend {
    #[cfg(feature = "hot-weight-workbench")]
    workbench: Option<WorkbenchResidency>,
    #[cfg(feature = "hot-weight-workbench")]
    workbench_pressure: Option<WorkbenchPressureControl>,
    pub(crate) priority_gate: GpuComputePriorityGate,
    pub(crate) backend_instance_id: NonZeroU64,
    pub(crate) hardware: GpuHardwareReceipt,
    adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    timestamp_resources: GpuTimestampResources,
    plasticity_timestamp_resources: GpuTimestampResources,
    pub(crate) device_lost: Arc<AtomicBool>,
    pub(crate) kernels: Arc<GpuClosedLoopKernelSet>,
    pub(crate) state: GpuBackendState,
    pub(crate) runtime_profile: GpuRuntimeProfile,
    #[cfg(feature = "gpu-tests")]
    offline_software_training_test: bool,
    #[cfg(feature = "gpu-tests")]
    offline_software_runtime_test: bool,
    pub(crate) runtime_budget: GpuRuntimeBudget,
    activity_policy: BrainActivityPolicyV1,
    pub(crate) admission: GpuAdmissionReceipt,
    pub(crate) class_buckets: BTreeMap<u16, ClassBucketPool>,
    pub(crate) slot_generation_watermarks: BTreeMap<(u16, u32), u32>,
    pub(crate) organisms: BTreeMap<u64, GpuBrainHandle>,
    pub(crate) next_dispatch_generation: u64,
    force_device_lost_after_submit: bool,
    #[cfg(feature = "gpu-tests")]
    forced_learning_rejections_remaining: u8,
    #[cfg(feature = "gpu-tests")]
    forced_discard_rejections_remaining: u8,
    recorded_pressure_replay: VecDeque<GpuPressureSample>,
    completed_dispatch_count: u64,
    perception_upload_count: u64,
    completed_selection_count: u64,
    last_compact_readback_bytes: usize,
    inference_submit_wall_ns: u64,
    learning_submit_wall_ns: u64,
    pending_inference_timing: Option<PendingInferenceTiming>,
    completed_neural_timing: Option<GpuNeuralTimingSample>,
    pub(crate) mutable_slot_readback_counters: GpuMutableSlotReadbackCounters,
    pub(crate) readback_staging_pool: crate::ReusableReadbackPool,
    pub(crate) exact_capture_staging_pool: crate::ReusableReadbackPool,
    pub(crate) exact_population_capture_metrics: crate::GpuExactPopulationCaptureMetricsV1,
    pub(crate) next_exact_population_capture_generation: u64,
    last_apply_fast_plasticity_failure: Option<GpuRuntimeApplyFastPlasticityFailureReceipt>,
    pub(crate) next_sleep_job_id: u64,
    pub(crate) restored_sleep_submissions: BTreeMap<u64, (GpuBrainHandle, alife_core::GpuConsolidationRequest)>,
    pub(crate) sleep_jobs: BTreeMap<u64, crate::GpuSleepJobState>,
    pub(crate) committed_sleep: BTreeMap<(u16, u32, u32, u64), crate::GpuSleepConsolidationReceipt>,
    #[cfg(feature = "training-rollout")]
    training_capture_metrics: GpuTrainingCaptureMetrics,
    #[cfg(feature = "training-rollout")]
    training_structural_cache: BTreeMap<(u16, u32, u32, u64), TrainingStructuralCache>,
}

#[cfg(feature = "training-rollout")]
struct TrainingStructuralCache {
    slot: GpuBrainSlot,
    structural: alife_core::StructuralPlasticityState,
    synapses: Vec<crate::training_rollout::GpuTrainingStructuralSynapse>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuMutableSlotReadbackMetrics {
    pub calls: u64,
    pub bytes: u64,
    pub poll_wait_ns: u64,
    pub map_receive_wait_ns: u64,
}

#[derive(Debug, Default)]
pub(crate) struct GpuMutableSlotReadbackCounters {
    calls: AtomicU64,
    bytes: AtomicU64,
    poll_wait_ns: AtomicU64,
    map_receive_wait_ns: AtomicU64,
}

impl GpuMutableSlotReadbackCounters {
    pub(crate) fn record(&self, bytes: u64, poll_wait_ns: u64, map_receive_wait_ns: u64) {
        self.record_many(1, bytes, poll_wait_ns, map_receive_wait_ns);
    }

    pub(crate) fn record_many(&self, calls: u64, bytes: u64, poll_wait_ns: u64, map_receive_wait_ns: u64) {
        self.calls.fetch_add(calls, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.poll_wait_ns.fetch_add(poll_wait_ns, Ordering::Relaxed);
        self.map_receive_wait_ns.fetch_add(map_receive_wait_ns, Ordering::Relaxed);
    }

    fn snapshot(&self) -> GpuMutableSlotReadbackMetrics {
        GpuMutableSlotReadbackMetrics {
            calls: self.calls.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            poll_wait_ns: self.poll_wait_ns.load(Ordering::Relaxed),
            map_receive_wait_ns: self.map_receive_wait_ns.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EphemeralBackendStatePlan {
    backend_instance_id: NonZeroU64,
    state: GpuBackendState,
    next_dispatch_generation: u64,
    next_sleep_job_id: u64,
}

fn new_ephemeral_backend_state_plan() -> Result<EphemeralBackendStatePlan, ScaffoldContractError> {
    let backend_instance_id =
        next_backend_instance_id().map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
    Ok(EphemeralBackendStatePlan {
        backend_instance_id,
        state: GpuBackendState::Ready,
        next_dispatch_generation: 1,
        next_sleep_job_id: 1,
    })
}

impl GpuClosedLoopBackend {
    pub(crate) fn require_production(&self) -> Result<(), ScaffoldContractError> {
        #[cfg(feature = "hot-weight-workbench")]
        if self.workbench.is_some() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        Ok(())
    }

    pub fn new_required(profile: GpuRuntimeProfile) -> Result<Self, ScaffoldContractError> {
        Self::new_with_factory_and_profile(&WgpuDeviceFactory, profile)
    }

    /// Share hardware and immutable kernels between ordinary GPU fixtures.
    /// Each caller gets fresh ownership, buffers, replay state and counters.
    /// Device-loss and adapter admission tests must acquire their own device.
    #[cfg(feature = "gpu-tests")]
    pub fn new_test_session() -> Result<Self, ScaffoldContractError> {
        static TEMPLATE: std::sync::Mutex<Option<GpuClosedLoopBackend>> = std::sync::Mutex::new(None);
        let mut template = TEMPLATE.lock().map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
        if template.is_none() {
            *template = Some(Self::new_required(GpuRuntimeProfile::production_v1())?);
        }
        template.as_ref().expect("initialized GPU fixture").new_staging_like_live()
    }

    #[cfg(test)]
    fn new_with_factory(factory: &impl GpuDeviceFactory) -> Result<Self, ScaffoldContractError> {
        Self::new_with_factory_and_profile(factory, GpuRuntimeProfile::production_v1())
    }

    fn new_with_factory_and_profile(
        factory: &impl GpuDeviceFactory,
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        profile.validate_contract()?;
        let required = acquire_required_gpu(factory)?;
        Self::from_required_gpu(required, profile)
    }

    fn from_required_gpu(
        required: RequiredGpuDevice,
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        Self::empty_on_device(required, profile, None)
    }

    fn empty_on_device(
        required: RequiredGpuDevice,
        profile: GpuRuntimeProfile,
        live: Option<&Self>,
    ) -> Result<Self, ScaffoldContractError> {
        let plan = new_ephemeral_backend_state_plan()?;
        let (runtime_budget, activity_policy) = if let Some(live) = live {
            (live.runtime_budget, live.activity_policy)
        } else {
            let budget = GpuRuntimeBudget::from_device(
                profile,
                required.device.features(),
                &required.device.limits(),
                required.hardware.limits_digest,
            )?;
            let policy = BrainActivityPolicyV1::production_current();
            policy.validate_contract()?;
            (budget, policy)
        };
        let timestamp_resources = GpuTimestampResources::new(&required.device, &required.queue)?;
        let plasticity_timestamp_resources = GpuTimestampResources::new(&required.device, &required.queue)?;
        let kernels = match live {
            Some(live) => Arc::clone(&live.kernels),
            None => {
                let info = required.adapter.get_info();
                let parallel = parallel_kernel_compile_allowed(info.backend, info.device_type);
                GpuClosedLoopKernelSet::new(&required.device, parallel).map_err(map_gpu_contract_error)?
            }
        };
        Ok(Self {
            #[cfg(feature = "hot-weight-workbench")]
            workbench: None,
            #[cfg(feature = "hot-weight-workbench")]
            workbench_pressure: None,
            priority_gate: live.map_or_else(GpuComputePriorityGate::default, |backend| backend.priority_gate.clone()),
            backend_instance_id: plan.backend_instance_id,
            hardware: required.hardware,
            adapter: required.adapter,
            device: required.device,
            queue: required.queue,
            timestamp_resources,
            plasticity_timestamp_resources,
            device_lost: required.lost,
            kernels,
            state: plan.state,
            runtime_profile: profile,
            #[cfg(feature = "gpu-tests")]
            offline_software_training_test: false,
            #[cfg(feature = "gpu-tests")]
            offline_software_runtime_test: live.is_some_and(|backend| backend.offline_software_runtime_test),
            runtime_budget,
            activity_policy,
            admission: GpuAdmissionReceipt::empty(runtime_budget),
            class_buckets: BTreeMap::new(),
            slot_generation_watermarks: BTreeMap::new(),
            organisms: BTreeMap::new(),
            next_dispatch_generation: plan.next_dispatch_generation,
            force_device_lost_after_submit: false,
            #[cfg(feature = "gpu-tests")]
            forced_learning_rejections_remaining: 0,
            #[cfg(feature = "gpu-tests")]
            forced_discard_rejections_remaining: 0,
            recorded_pressure_replay: VecDeque::new(),
            completed_dispatch_count: 0,
            perception_upload_count: 0,
            completed_selection_count: 0,
            last_compact_readback_bytes: 0,
            inference_submit_wall_ns: 0,
            learning_submit_wall_ns: 0,
            pending_inference_timing: None,
            completed_neural_timing: None,
            mutable_slot_readback_counters: GpuMutableSlotReadbackCounters::default(),
            readback_staging_pool: crate::ReusableReadbackPool::default(),
            exact_capture_staging_pool: crate::ReusableReadbackPool::default(),
            exact_population_capture_metrics: crate::GpuExactPopulationCaptureMetricsV1::default(),
            next_exact_population_capture_generation: 1,
            last_apply_fast_plasticity_failure: None,
            next_sleep_job_id: plan.next_sleep_job_id,
            restored_sleep_submissions: BTreeMap::new(),
            sleep_jobs: BTreeMap::new(),
            committed_sleep: BTreeMap::new(),
            #[cfg(feature = "training-rollout")]
            training_capture_metrics: GpuTrainingCaptureMetrics::default(),
            #[cfg(feature = "training-rollout")]
            training_structural_cache: BTreeMap::new(),
        })
    }

    /// Check the live device without polling it or mutating backend state.
    /// The loss callback can fire while a CPU checkpoint worker owns the save.
    pub fn ensure_live_device_ready(&self) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        #[cfg(feature = "gpu-tests")]
        if self.offline_software_training_test {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        if !matches!(self.state, GpuBackendState::Ready) || self.device_lost.load(Ordering::Acquire) {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        Ok(())
    }

    /// Creates a fresh restore target on this backend's exact GPU context.
    ///
    /// The adapter, device, queue, hardware receipt, immutable kernel set, and
    /// device-loss signal remain tied to this backend. Resident brains,
    /// admission, generations, counters, and replay state are new and cannot
    /// accept handles issued by the live backend.
    pub fn new_staging_like_live(&self) -> Result<Self, ScaffoldContractError> {
        self.ensure_live_device_ready()?;
        let required = RequiredGpuDevice {
            hardware: self.hardware.clone(),
            adapter: self.adapter.clone(),
            device: self.device.clone(),
            queue: self.queue.clone(),
            lost: Arc::clone(&self.device_lost),
        };
        Self::empty_on_device(required, self.runtime_profile, Some(self))
    }

    pub const fn hardware_receipt(&self) -> &GpuHardwareReceipt {
        &self.hardware
    }

    pub fn priority_gate(&self) -> GpuComputePriorityGate {
        self.priority_gate.clone()
    }

    /// Checks `crates/alife_gpu_backend/shaders/*.wgsl` mtimes and rebuilds all
    /// compute pipelines in-place without dropping resident VRAM arena buffers.
    /// Returns `Ok(true)` if shaders were reloaded, `Ok(false)` if unchanged.
    #[cfg(feature = "hot-shaders")]
    pub fn reload_shaders_from_disk_if_changed(&mut self) -> Result<bool, ScaffoldContractError> {
        self.apply_hot_shader_reload(self.kernels.reload_shaders_from_disk_if_changed(&self.device))
    }

    #[cfg(feature = "hot-shaders")]
    pub fn reload_shaders_from_dir_if_changed(&mut self, dir: &std::path::Path) -> Result<bool, ScaffoldContractError> {
        self.apply_hot_shader_reload(self.kernels.reload_shaders_from_dir_if_changed(&self.device, dir))
    }

    #[cfg(feature = "hot-shaders")]
    fn apply_hot_shader_reload(
        &mut self,
        reloaded: Result<Option<Arc<GpuClosedLoopKernelSet>>, GpuClosedLoopError>,
    ) -> Result<bool, ScaffoldContractError> {
        if !matches!(self.state, GpuBackendState::Ready) || self.device_lost.load(Ordering::Acquire) {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let Some(kernels) = reloaded.map_err(map_gpu_contract_error)? else {
            return Ok(false);
        };
        self.kernels = kernels;
        for pool in self.class_buckets.values_mut() {
            for bucket in &mut pool.chunks {
                bucket.pipelines.replace_kernels(Arc::clone(&self.kernels));
            }
        }
        Ok(true)
    }

    /// Returns the shared authoritative device only for quiescent offline
    /// training work. Training pipelines remain owned by `alife_training` and
    /// are never packaged into the gameplay backend.
    pub fn offline_training_device_queue(&self) -> Result<(&wgpu::Device, &wgpu::Queue), ScaffoldContractError> {
        self.require_production()?;
        if !matches!(self.state, GpuBackendState::Ready) || self.device_lost.load(Ordering::Acquire) {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        Ok((&self.device, &self.queue))
    }

    /// Installs an exact pressure sequence for same-adapter evidence replay.
    ///
    /// This exact-replay boundary replaces only the host pressure sample;
    /// perception, recurrent execution, logits, selection, world outcomes, and
    /// learning remain GPU-authoritative and run through the production path.
    pub fn install_recorded_pressure_replay(
        &mut self,
        samples: Vec<GpuPressureSample>,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        if samples.is_empty() || !self.recorded_pressure_replay.is_empty() {
            return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
        }
        for sample in &samples {
            sample.validate_for(&self.activity_policy)?;
        }
        self.recorded_pressure_replay = samples.into();
        Ok(())
    }

    pub fn recorded_pressure_replay_remaining(&self) -> usize {
        self.recorded_pressure_replay.len()
    }

    pub const fn runtime_profile(&self) -> &GpuRuntimeProfile {
        &self.runtime_profile
    }

    pub const fn runtime_budget(&self) -> &GpuRuntimeBudget {
        &self.runtime_budget
    }

    pub const fn activity_policy(&self) -> &BrainActivityPolicyV1 {
        &self.activity_policy
    }

    pub const fn admission_receipt(&self) -> &GpuAdmissionReceipt {
        &self.admission
    }

    pub const fn state(&self) -> &GpuBackendState {
        &self.state
    }

    pub const fn completed_dispatch_count(&self) -> u64 {
        self.completed_dispatch_count
    }

    pub const fn perception_upload_count(&self) -> u64 {
        self.perception_upload_count
    }

    pub const fn completed_selection_count(&self) -> u64 {
        self.completed_selection_count
    }

    pub fn take_completed_neural_timing_sample(&mut self) -> Option<GpuNeuralTimingSample> {
        self.completed_neural_timing.take()
    }

    /// Cumulative host time from priority admission through queue submission and
    /// device polling. This is inside the inference transaction, not GPU timestamps.
    pub const fn inference_submit_wall_ns(&self) -> u64 {
        self.inference_submit_wall_ns
    }

    /// As above for learning, including work overlapped between submit and poll.
    pub const fn learning_submit_wall_ns(&self) -> u64 {
        self.learning_submit_wall_ns
    }

    pub fn mutable_slot_readback_metrics(&self) -> GpuMutableSlotReadbackMetrics {
        self.mutable_slot_readback_counters.snapshot()
    }

    pub fn brain_atp_q16(&self, handle: GpuBrainHandle) -> Result<u32, ScaffoldContractError> {
        self.validate_handle_backend(handle)?;
        self.class_buckets
            .get(&handle.class_id.raw())
            .and_then(|pool| pool.resident(handle).ok())
            .map(|resident| resident.brain_atp_q16)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    /// Checks whether the resident ATP ledger can fund the next bounded
    /// production-v1 neural opportunity without submitting or mutating device
    /// work. Candidate and memory terms use the admitted execution maxima, so
    /// an accepted result covers every valid frame admitted by this phenotype.
    pub fn next_bounded_activity_is_affordable(
        &mut self,
        handle: GpuBrainHandle,
    ) -> Result<bool, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let dispatch_generation =
            NonZeroU64::new(self.next_dispatch_generation).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        let frame_digest = resident.phenotype.phenotype_hash().0;
        if frame_digest == [0; 4] {
            return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
        }
        let identity = BrainDispatchIdentity {
            organism_id_raw: handle.organism_id.raw(),
            tick: resident.last_world_atp_tick.ok_or(ScaffoldContractError::BrainActivitySequenceMismatch)?,
            class_id_raw: handle.class_id.raw(),
            handle_slot: handle.slot,
            handle_generation: handle.generation,
            sequence_cursor: resident.activity_sequence_cursor,
            dispatch_generation: dispatch_generation.get(),
            frame_digest,
        };
        let pressure = GpuPressureSample::try_new(
            &self.activity_policy,
            GpuPressureSampleInput {
                identity,
                source_dispatch_generation: resident.last_activity_source().0,
                source_frame_digest: resident.last_activity_source().1,
                completed_gpu_time_ns: 0,
                queue_depth: 0,
                logical_heap_used: 0,
                logical_heap_capacity: 1,
                brain_atp_remaining_q16: resident.brain_atp_q16,
                brain_atp_capacity_q16: BRAIN_ATP_Q16_MAX,
            },
        )?;
        let capacity = capacity_for_gpu_class(handle.class_id)?;
        let decision = NeuralThrottleDecision::derive(
            &self.activity_policy,
            &resident.phenotype,
            capacity.execution(),
            identity,
            pressure,
        )?;
        let work = derive_executed_work(
            &resident.phenotype,
            decision.microsteps,
            &decision.enabled_route_ids,
            u32::from(capacity.execution().max_candidates()),
            u32::from(capacity.execution().max_memory_context_records()),
        )?;
        let cost_q24 = self.activity_policy.cost.neural_cost_q24(&work)?;
        let debit_q16 = self.activity_policy.cost.q24_to_atp_q16_round_half_up(cost_q24)?;
        Ok(resident.brain_atp_q16 >= debit_q16)
    }

    /// Returns the bounded v1.1 work receipt attached to a resident brain.
    pub fn v11_work(&self, handle: GpuBrainHandle) -> Result<GpuV11WorkReceipt, ScaffoldContractError> {
        self.validate_handle_backend(handle)?;
        self.class_buckets
            .get(&handle.class_id.raw())
            .and_then(|pool| pool.resident(handle).ok())
            .map(|resident| resident.v11.last_work())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    fn compile_resident_upload(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<(&ClassBucketRuntime, &ResidentBrainSlot, GpuFixedSlotUpload), ScaffoldContractError> {
        self.validate_handle_backend(handle)?;
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        let bucket = pool.bucket_for_handle(handle)?;
        let expected_upload =
            compile_v11_slot_upload(&bucket.plan, &resident.brain_slot, &resident.phenotype, &resident.v11)
                .map_err(map_gpu_contract_error)?;
        Ok((bucket, resident, expected_upload))
    }

    #[cfg(feature = "gpu-tests")]
    pub fn read_v11_mutable_state_for_test(
        &mut self,
        handle: GpuBrainHandle,
        decoder_local: u32,
        neuron: u32,
    ) -> Result<crate::GpuV11MutableStateProbe, ScaffoldContractError> {
        let (bucket, _, upload) = self.compile_resident_upload(handle)?;
        bucket
            .buffers
            .read_v11_mutable_probe(&self.device, &self.queue, &upload, decoder_local, neuron)
            .map_err(map_gpu_contract_error)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn seed_v11_mutable_state_for_test(
        &mut self,
        handle: GpuBrainHandle,
        decoder_local: u32,
        neuron: u32,
        probe: crate::GpuV11MutableStateProbe,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        let (bucket, _, upload) = self.compile_resident_upload(handle)?;
        bucket
            .buffers
            .seed_v11_mutable_probe(&self.queue, &upload, decoder_local, neuron, probe)
            .map_err(map_gpu_contract_error)
    }

    /// Runs bounded sparse structural plasticity from the live sleep replay.
    pub fn apply_v11_sleep_structural_phase(
        &mut self,
        handle: GpuBrainHandle,
        evidence: &alife_core::sleep::SleepReplayEvidence,
    ) -> Result<(), ScaffoldContractError> {
        self.apply_v11_sleep_structural_phase_with_reserve_scope(handle, evidence, false)
    }

    /// Restrict replay-supported recruitment to the flexible reserve. Existing
    /// founder routing and base genetic synapses are preserved.
    pub fn apply_v11_sleep_structural_phase_with_reserve_scope(
        &mut self,
        handle: GpuBrainHandle,
        evidence: &alife_core::sleep::SleepReplayEvidence,
        reserve_only: bool,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        evidence.validate_contract()?;
        if evidence.prediction_targets.iter().any(|target| target.organism_id != handle.organism_id()) {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        let phenotype = &self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident(handle)?
            .phenotype;
        let replay = &evidence.batch;
        let reserve = if reserve_only {
            Some(
                phenotype
                    .lobe_layout()
                    .region(alife_core::LobeKind::FlexibleReserve)
                    .filter(|region| region.enabled && region.len >= 2)
                    .ok_or(ScaffoldContractError::PhenotypeCompile)?,
            )
        } else {
            None
        };
        let live_topology = self.checkpoint_live_topology(handle)?;
        let live_synapses = bytemuck::try_cast_slice::<u32, crate::GpuSynapseLearningMetadata>(
            &live_topology.synapse_learning_metadata_words,
        )
        .map_err(|_| ScaffoldContractError::InvalidSparseProjectionSchema)?;
        replay.validate_contract(
            phenotype.replay_capture_plan().event_capacity(),
            phenotype.replay_capture_plan().sample_capacity(),
            live_topology.total_synapse_count,
        )?;
        // Replay names packed live coordinates, which can diverge from the
        // immutable phenotype after a structural insertion.
        let structural_evidence = replay.structural_evidence(phenotype, !reserve_only, |index| {
            let synapse = live_synapses.get(index)?;
            if reserve.is_some_and(|region| !region.contains_neuron(synapse.target_neuron)) {
                return None;
            }
            Some((synapse.source_neuron, synapse.target_neuron))
        });
        if reserve_only && structural_evidence.is_empty() {
            return Ok(());
        }
        self.apply_v11_structural_phase(handle, &structural_evidence)?;
        Ok(())
    }

    pub fn set_v11_dendritic_branches(
        &mut self,
        handle: GpuBrainHandle,
        branches: DendriticBranchSet,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.update_v11_topology(handle, V11TopologyUpdate::Rewire, |resident| {
            let capacity = resident.phenotype.cognitive_architecture().dendritic_branch_capacity();
            if branches.branches().len() > usize::from(capacity) {
                return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
            }
            let mut next = resident.v11.clone();
            next.set_dendritic_branches(branches)?;
            Ok((next, ()))
        })
    }

    /// Applies bounded local structural evidence and atomically rebuilds the
    /// resident's affected sparse spans.
    pub fn apply_v11_structural_phase(
        &mut self,
        handle: GpuBrainHandle,
        evidence: &[CoactivationEvidence],
    ) -> Result<GpuV11WorkReceipt, ScaffoldContractError> {
        self.require_production()?;
        self.update_v11_topology(handle, V11TopologyUpdate::Rewire, |resident| {
            let mut next = resident.v11.clone();
            let work = next.apply_structural_phase(evidence)?;
            if let Some(pending) = next.pending_lifetime_synapse() {
                next.clear_pending_lifetime_synapse(&pending)?;
            }
            Ok((next, work))
        })
    }

    pub fn checkpoint_v11(&self, handle: GpuBrainHandle) -> Result<GpuV11Checkpoint, ScaffoldContractError> {
        self.validate_handle_backend(handle)?;
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        let mut checkpoint = resident.v11.checkpoint();
        // Mutable K/V entries are written by the shader, never mirrored on
        // every tick. Read only those entries when this feature is active.
        if checkpoint.vnext_config.kv_scratchpad_enabled {
            let raw = crate::closed_loop_sleep::read_gpu_words(
                &self.device,
                &self.queue,
                pool.bucket_for_handle(handle)?.buffers.neural_buffers()[6],
                resident.ranges.kv_words().map_err(map_gpu_contract_error)?,
                "closed-loop-v11-kv-readback",
                Some(&self.mutable_slot_readback_counters),
                &self.readback_staging_pool,
            )?;
            checkpoint.vnext_kv_scratchpad = raw.into_iter().map(f32::from_bits).collect();
            if checkpoint.vnext_kv_scratchpad.iter().any(|v| !v.is_finite()) {
                return Err(ScaffoldContractError::NonFiniteFloat);
            }
        }
        Ok(checkpoint)
    }

    /// Captures the exact semantic fixed-slot topology plan. The V11 host
    /// record is accepted only when recompilation reproduces the resident
    /// slot's full active plan and metadata.
    pub fn checkpoint_live_topology(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<GpuLiveTopologyCheckpointV1, ScaffoldContractError> {
        self.require_production()?;
        self.checkpoint_live_topology_internal(handle)
    }

    pub(crate) fn checkpoint_live_topology_internal(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<GpuLiveTopologyCheckpointV1, ScaffoldContractError> {
        let (bucket, resident, expected_upload) = self.compile_resident_upload(handle)?;
        if expected_upload.brain_slot() != &resident.brain_slot {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        let (actual_upload, readback_bytes, poll_wait_ns, map_receive_wait_ns) = bucket
            .buffers
            .snapshot_fixed_slot_upload(
                &self.device,
                &self.queue,
                resident.brain_slot.clone(),
                resident.ranges.clone(),
                resident.v11.vnext_config().kv_scratchpad_enabled,
            )
            .map_err(map_gpu_contract_error)?;
        self.mutable_slot_readback_counters.record_many(1, readback_bytes, poll_wait_ns, map_receive_wait_ns);
        let mut v11_checkpoint = resident.v11.checkpoint();
        actual_upload.capture_vnext_kv(&mut v11_checkpoint).map_err(map_gpu_contract_error)?;
        let expected = expected_upload
            .live_topology_checkpoint(resident.phenotype.phenotype_hash(), v11_checkpoint.clone())
            .map_err(map_gpu_contract_error)?;
        let checkpoint = actual_upload
            .live_topology_checkpoint(resident.phenotype.phenotype_hash(), v11_checkpoint)
            .map_err(map_gpu_contract_error)?;
        if checkpoint != expected {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        let capacity = capacity_for_gpu_class(handle.class_id)?;
        checkpoint.validate_for_capacity(&capacity)?;
        Ok(checkpoint)
    }

    pub fn restore_v11(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint: GpuV11Checkpoint,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.update_v11_topology(handle, V11TopologyUpdate::Restore(None), |resident| {
            let phenotype = &resident.phenotype;
            if checkpoint.neuron_count != phenotype.neuron_count()
                || checkpoint.dendritic_branches.branches().len()
                    > usize::from(phenotype.cognitive_architecture().dendritic_branch_capacity())
            {
                return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
            }
            Ok((GpuV11CausalState::restore(checkpoint)?, ()))
        })
    }

    pub fn restore_live_topology_checkpoint(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint: &GpuLiveTopologyCheckpointV1,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.restore_live_topology_checkpoint_internal(handle, checkpoint)
    }

    pub(crate) fn restore_live_topology_checkpoint_internal(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint: &GpuLiveTopologyCheckpointV1,
    ) -> Result<(), ScaffoldContractError> {
        self.update_v11_topology(handle, V11TopologyUpdate::Restore(Some(checkpoint)), |resident| {
            if checkpoint.phenotype_hash != resident.phenotype.phenotype_hash()
                || checkpoint.neuron_count != resident.phenotype.neuron_count()
            {
                return Err(ScaffoldContractError::BrainOwnershipMismatch);
            }
            Ok((GpuV11CausalState::restore(checkpoint.v11_checkpoint.clone())?, ()))
        })
    }

    /// Recompile both layouts before moving live weights and eligibility. The
    /// host switches to the new layout only after a successful device write.
    fn update_v11_topology<R>(
        &mut self,
        handle: GpuBrainHandle,
        mode: V11TopologyUpdate<'_>,
        update: impl FnOnce(&ResidentBrainSlot) -> Result<(GpuV11CausalState, R), ScaffoldContractError>,
    ) -> Result<R, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let expected = match mode {
            V11TopologyUpdate::Rewire => None,
            V11TopologyUpdate::Restore(checkpoint) => checkpoint,
        };
        if let Some(checkpoint) = expected {
            checkpoint.validate_for_capacity(&capacity_for_gpu_class(handle.class_id)?)?;
        }
        let pool =
            self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        let (next, result) = update(resident)?;
        let bucket = pool.bucket_for_handle(handle)?;
        let compile = |state: &GpuV11CausalState| {
            compile_v11_slot_upload(&bucket.plan, &resident.brain_slot, &resident.phenotype, state)
                .map_err(map_gpu_contract_error)
        };
        let previous = compile(&resident.v11)?;
        let compiled = compile(&next)?;
        if let Some(checkpoint) = expected {
            let projection = compiled
                .live_topology_checkpoint(resident.phenotype.phenotype_hash(), next.checkpoint())
                .map_err(map_gpu_contract_error)?;
            if &projection != checkpoint {
                return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
            }
        }
        let live = bucket
            .buffers
            .read_live_mutable_slot(&self.device, &self.queue, compiled.ranges())
            .map_err(map_gpu_contract_error)?;
        let mut upload = compiled.with_remapped_live_mutable_state(&previous, live).map_err(map_gpu_contract_error)?;
        // Rewiring keeps the running device's memory. Restoring a checkpoint
        // must instead replace it, even on a newly admitted blank slot.
        if matches!(mode, V11TopologyUpdate::Restore(_)) {
            upload = upload.with_restored_vnext_kv(next.vnext_kv_scratchpad()).map_err(map_gpu_contract_error)?;
        }
        if let Some(checkpoint) = expected {
            upload = upload.with_live_topology_checkpoint(checkpoint).map_err(map_gpu_contract_error)?;
        }
        bucket.buffers.write_v11_topology_upload(&self.queue, &upload).map_err(map_gpu_contract_error)?;
        let resident = pool.resident_mut(handle)?;
        resident.brain_slot = upload.brain_slot().clone();
        resident.ranges = upload.ranges().clone();
        resident.v11 = next;
        Ok(result)
    }

    pub fn snapshot_activity_state(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<GpuActivityRuntimeSnapshot, ScaffoldContractError> {
        self.validate_handle_backend(handle)?;
        let resident = self
            .class_buckets
            .get(&handle.class_id.raw())
            .and_then(|pool| pool.resident(handle).ok())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if resident.activity_sequence_cursor == 0 || resident.brain_atp_q16 > BRAIN_ATP_Q16_MAX {
            return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
        }
        if let Some(activity) = &resident.last_activity {
            let throttle = &activity.throttle;
            let pressure = throttle.pressure;
            let work = &activity.work;
            let record_policy =
                BrainActivityPolicyV1::for_version_and_digest(throttle.policy_version, throttle.policy_digest)?;
            if record_policy.policy_version > self.activity_policy.policy_version {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
            pressure.validate_for(&record_policy)?;
            let capacity = capacity_for_gpu_class(handle.class_id)?;
            throttle.validate_for(&resident.phenotype, capacity.execution())?;
            work.validate_for(&record_policy, throttle)?;
            if pressure.handle_slot != handle.slot || pressure.handle_generation != handle.generation {
                return Err(ScaffoldContractError::BrainOwnershipMismatch);
            }
            throttle.validate_runtime_binding(handle.slot, handle.generation)?;
            work.validate_runtime_binding(handle.slot, handle.generation)?;
            if resident.activity_sequence_cursor != pressure.sequence_cursor.checked_add(1).unwrap_or(0) {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
        } else if resident.activity_sequence_cursor != 1 || resident.last_completed_gpu_time_ns != 0 {
            return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
        }
        Ok(GpuActivityRuntimeSnapshot {
            next_sequence_cursor: resident.activity_sequence_cursor,
            brain_atp_q16: resident.brain_atp_q16,
            last_world_atp_tick: resident.last_world_atp_tick,
            next_completed_gpu_time_ns: resident.last_completed_gpu_time_ns,
            pressure: resident.last_activity.as_ref().map(|activity| activity.throttle.pressure),
            throttle: resident.last_activity.as_ref().map(|activity| activity.throttle.clone()),
            work: resident.last_activity.as_ref().map(|activity| activity.work.clone()),
        })
    }

    pub fn restore_activity_state(
        &mut self,
        handle: GpuBrainHandle,
        input: GpuActivityRestoreInput,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.restore_activity_state_internal(handle, input)
    }

    fn restore_activity_state_internal(
        &mut self,
        handle: GpuBrainHandle,
        input: GpuActivityRestoreInput,
    ) -> Result<(), ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let phenotype = self
            .class_buckets
            .get(&handle.class_id.raw())
            .and_then(|pool| pool.resident(handle).ok())
            .map(|resident| resident.phenotype.clone())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;

        let rebound = prepare_activity_restore(
            &self.activity_policy,
            handle.organism_id,
            handle.class_id,
            handle.slot,
            handle.generation,
            &phenotype,
            &input,
        )?;
        let resident = self
            .class_buckets
            .get_mut(&handle.class_id.raw())
            .and_then(|pool| pool.resident_mut(handle).ok())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        resident.activity_sequence_cursor = input.next_sequence_cursor;
        resident.brain_atp_q16 = input.brain_atp_q16;
        resident.last_world_atp_tick = input.last_world_atp_tick;
        resident.last_completed_gpu_time_ns = input.next_completed_gpu_time_ns;
        resident.last_activity = rebound;
        Ok(())
    }

    /// Binds the current canonical biochemical BrainATP signal as this world's
    /// per-tick neural affordability budget. This is a derived projection, not
    /// another material reserve: actual work pays body energy in the world.
    /// Work receipts still debit this budget exactly within the tick. A repeated
    /// binding cannot refill it after a dispatch or alter a restored boundary.
    pub fn bind_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        canonical_brain_atp: f32,
    ) -> Result<u32, ScaffoldContractError> {
        self.require_production()?;
        self.bind_canonical_brain_atp(handle, world_tick, canonical_brain_atp)
    }

    fn bind_canonical_brain_atp(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        canonical_brain_atp: f32,
    ) -> Result<u32, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        if !canonical_brain_atp.is_finite() {
            return Err(ScaffoldContractError::NonFiniteFloat);
        }
        if !(0.0..=1.0).contains(&canonical_brain_atp) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        let pool =
            self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident_mut(handle)?;
        if let Some(last) = resident.last_world_atp_tick {
            if last == world_tick {
                return Ok(resident.brain_atp_q16);
            }
            if last.checked_add(1) != Some(world_tick) {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
        }
        // Round available capacity down; never authorize work beyond the signal.
        resident.brain_atp_q16 = (f64::from(canonical_brain_atp) * f64::from(BRAIN_ATP_Q16_MAX)).floor() as u32;
        resident.last_world_atp_tick = Some(world_tick);
        Ok(resident.brain_atp_q16)
    }

    /// Applies the explicit legacy/laboratory ATP policy before neural dispatch.
    ///
    /// The monotonic tick guard makes basal cost replay-safe. Sleep recovery is
    /// a distinct credit in the same fixed-point transaction and never alters
    /// the neural work receipt's independently computed debit.
    pub fn charge_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        began_tick_asleep: bool,
    ) -> Result<u32, ScaffoldContractError> {
        self.require_production()?;
        self.advance_world_brain_atp_tick(handle, world_tick, Some(began_tick_asleep))
    }

    /// Advances the replay-protected world ATP cursor without applying either
    /// basal debit or sleep credit. This is reserved for a durable Completed
    /// hold whose duration is controlled by persistence latency, not biology.
    pub fn hold_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
    ) -> Result<u32, ScaffoldContractError> {
        self.require_production()?;
        self.advance_world_brain_atp_tick(handle, world_tick, None)
    }

    fn advance_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        began_tick_asleep: Option<bool>,
    ) -> Result<u32, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let pool =
            self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident_mut(handle)?;
        if let Some(last) = resident.last_world_atp_tick {
            if last == world_tick {
                return Ok(resident.brain_atp_q16);
            }
            if last.checked_add(1) != Some(world_tick) {
                return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
            }
        }
        if let Some(began_tick_asleep) = began_tick_asleep {
            let after_basal = resident.brain_atp_q16.saturating_sub(BRAIN_ATP_BASAL_DEBIT_Q16);
            resident.brain_atp_q16 = if began_tick_asleep {
                after_basal.saturating_add(BRAIN_ATP_SLEEP_RECOVERY_Q16).min(BRAIN_ATP_Q16_MAX)
            } else {
                after_basal
            };
        }
        resident.last_world_atp_tick = Some(world_tick);
        Ok(resident.brain_atp_q16)
    }

    pub fn pending_eligibility(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<Option<PendingEligibilityReceipt>, ScaffoldContractError> {
        if self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready) {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        self.validate_handle_backend(handle)?;
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        Ok(resident.pending_eligibility)
    }

    /// Emits compact authority for one sealed outcome from backend-owned live
    /// residency metadata. This performs no neural-state snapshot or readback.
    pub fn authority_receipt_for_sealed_outcome(
        &self,
        handle: GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        patch: &ExperiencePatch,
    ) -> Result<GpuAuthorityReceiptV1, ScaffoldContractError> {
        self.authority_receipt_for_sealed_outcome_inner(handle, pending, learning, patch, false)
    }

    /// Emits compact authority for a sealed outcome freshly validated by the
    /// live runtime in the current tick, skipping redundant recursive patch
    /// re-validation while preserving every handle, residency, and digest check.
    pub fn authority_receipt_for_sealed_outcome_runtime(
        &self,
        handle: GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        patch: &ExperiencePatch,
    ) -> Result<GpuAuthorityReceiptV1, ScaffoldContractError> {
        self.authority_receipt_for_sealed_outcome_inner(handle, pending, learning, patch, true)
    }

    fn authority_receipt_for_sealed_outcome_inner(
        &self,
        handle: GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        patch: &ExperiencePatch,
        trusted_validated: bool,
    ) -> Result<GpuAuthorityReceiptV1, ScaffoldContractError> {
        self.require_production()?;
        if patch.has_workbench_row_seal() {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        if self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready) {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        self.validate_handle_backend(handle)?;
        if !trusted_validated {
            patch.validate_contract()?;
        }
        let identity = pending.identity();
        if handle.generation() != identity.handle_generation()
            || handle.phenotype_hash() != identity.phenotype_hash()
            || handle.organism_id() != patch.header().organism_id
            || patch.header().sequence_id.raw() == 0
            || patch.header().world_tick != identity.originating_tick()
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        match learning {
            Some(receipt)
                if resident.pending_eligibility.is_none()
                    && resident.pending_eligibility_record.is_none()
                    && receipt.handle == handle
                    && receipt.sequence_id == patch.header().sequence_id
                    && receipt.dispatch_generation == identity.dispatch_generation()
                    && receipt.active_activation_side == identity.active_activation_side()
                    && resident.active_weight_generation == receipt.output_fast_generation
                    && resident.active_eligibility_generation == receipt.output_eligibility_generation
                    && resident.replay_journal_generation == receipt.replay_journal_generation
                    && resident.transaction_generation == receipt.transaction_generation
                    && receipt.hardware_receipt_generation == self.hardware.generation => {}
            None if resident.pending_eligibility == Some(*pending) && resident.pending_eligibility_record.is_some() => {
            }
            _ => return Err(ScaffoldContractError::LearningEvidenceMismatch),
        }
        let causal_digest = if trusted_validated { patch.causal_digest_runtime()? } else { patch.causal_digest()? };
        GpuAuthorityReceiptV1::from_backend_validated(
            handle,
            pending,
            learning,
            resident.transaction_generation,
            self.hardware.generation,
            patch.header().sequence_id,
            patch.outcome().outcome_tick,
            causal_digest,
        )
    }

    /// Apply one sealed measured outcome to the pending waking eligibility.
    pub fn apply_sealed_outcome(
        &mut self,
        handle: GpuBrainHandle,
        patch: &ExperiencePatch,
        receptors: &NeuralReceptorFrame,
    ) -> Result<GpuLearningReceipt, ScaffoldContractError> {
        let mut receipts = self.apply_sealed_outcome_batch(&[(handle, patch, receptors)])?;
        receipts.pop().ok_or(ScaffoldContractError::LearningEvidenceMismatch)
    }

    /// Takes the diagnostic receipt from the most recent sealed-outcome apply.
    pub fn take_apply_fast_plasticity_failure_receipt(
        &mut self,
    ) -> Option<GpuRuntimeApplyFastPlasticityFailureReceipt> {
        self.last_apply_fast_plasticity_failure.take()
    }

    /// Read-only field receipt for the exact evidence contract enforced by
    /// `apply_sealed_outcome`. `None` means the sealed packet matches the
    /// currently installed pending decision evidence.
    pub fn sealed_outcome_credit_mismatch_receipt(
        &self,
        handle: GpuBrainHandle,
        patch: &ExperiencePatch,
    ) -> Result<Option<GpuLearningEvidenceMismatchReceipt>, ScaffoldContractError> {
        use GpuLearningEvidenceMismatchField as F;
        self.validate_handle_backend(handle)?;
        let packet = OutcomeCreditPacket::from_sealed_patch(patch)?;
        let scalar = GpuLearningEvidenceMismatchReceipt::scalar;
        let words = GpuLearningEvidenceMismatchReceipt::words;
        let originating_tick = packet.originating_tick().raw();
        let outcome_tick = packet.outcome_tick().raw();
        if outcome_tick <= originating_tick {
            return Ok(Some(scalar(F::OutcomeTickAfterOriginating, originating_tick.saturating_add(1), outcome_tick)));
        }
        if packet.active_activation_side() > 1 {
            return Ok(Some(scalar(F::ActiveActivationSide, 1, u64::from(packet.active_activation_side()))));
        }
        if packet.dispatch_generation() == 0 {
            return Ok(Some(scalar(F::DispatchGeneration, 1, 0)));
        }
        for (field, actual) in [
            (F::PhenotypeHashNonZero, packet.phenotype_hash().0),
            (F::FrameDigestNonZero, packet.frame_digest().0),
            (
                F::CandidateFeatureDigestNonZero,
                [packet.candidate_feature_digest().0[0], packet.candidate_feature_digest().0[1], 0, 0],
            ),
        ] {
            if actual == [0; 4] {
                return Ok(Some(words(field, [1, 0, 0, 0], actual)));
            }
        }
        let m = packet.modulator();
        let frame = m.frame();
        let lanes = frame.lanes();
        for (field, value) in [
            (F::PredictionResidualRange, m.prediction_residual()),
            (F::PainRange, m.pain()),
            (F::HomeostaticImprovementRange, m.homeostatic_improvement()),
            (F::FrustrationRange, m.frustration()),
            (F::NoveltyRange, m.novelty()),
            (F::NeuromodulatoryLaneRange, lanes[5]),
            (F::NeuromodulatoryLaneRange, lanes[6]),
            (F::NeuromodulatoryLaneRange, lanes[7]),
        ] {
            if !(-1.0..=1.0).contains(&value) {
                return Ok(Some(words(
                    field,
                    [u64::from((-1.0_f32).to_bits()), u64::from(1.0_f32.to_bits()), 0, 0],
                    [u64::from(value.to_bits()), 0, 0, 0],
                )));
            }
        }
        let _ = GpuOutcomeCreditRecord::try_from(&packet)?;
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        if packet.organism_id() != handle.organism_id {
            return Ok(Some(scalar(F::OrganismId, handle.organism_id.raw(), packet.organism_id().raw())));
        }
        if packet.phenotype_hash() != handle.phenotype_hash {
            return Ok(Some(words(F::PhenotypeHash, handle.phenotype_hash.0, packet.phenotype_hash().0)));
        }
        resident.learning_sequence_guard.validate_next(packet.replay_key())?;
        let Some(pending_receipt) = resident.pending_eligibility else {
            return Ok(Some(scalar(F::PendingEligibilityPresent, 1, 0)));
        };
        if resident.pending_eligibility_record.is_none() {
            return Ok(Some(scalar(F::PendingEligibilityRecordPresent, 1, 0)));
        }
        let id = pending_receipt.identity();
        if id.joint_selection().is_some_and(|joint| joint.validate_decision(patch.decision()).is_err()) {
            return Ok(Some(scalar(F::JointActionSelection, 1, 0)));
        }
        if id.handle_generation() != handle.generation {
            return Ok(Some(scalar(
                F::HandleGeneration,
                u64::from(handle.generation),
                u64::from(id.handle_generation()),
            )));
        }
        if id.phenotype_hash() != packet.phenotype_hash() {
            return Ok(Some(words(F::PendingPhenotypeHash, id.phenotype_hash().0, packet.phenotype_hash().0)));
        }
        for (field, expected, actual) in [
            (F::DispatchGenerationIdentity, id.dispatch_generation(), packet.dispatch_generation()),
            (F::OriginatingTick, id.originating_tick().raw(), packet.originating_tick().raw()),
        ] {
            if expected != actual {
                return Ok(Some(scalar(field, expected, actual)));
            }
        }
        if id.frame_digest() != packet.frame_digest() {
            return Ok(Some(words(F::FrameDigest, id.frame_digest().0, packet.frame_digest().0)));
        }
        for (field, expected, actual) in [
            (
                F::ActiveActivationSideIdentity,
                u64::from(id.active_activation_side()),
                u64::from(packet.active_activation_side()),
            ),
            (F::CandidateIndex, u64::from(id.candidate_index()), u64::from(packet.selected_candidate())),
            (F::ActionId, u64::from(id.action_id().raw()), u64::from(packet.selected_action().raw())),
            (F::ActionFamily, u64::from(id.action_family().raw()), u64::from(packet.selected_family().raw())),
        ] {
            if expected != actual {
                return Ok(Some(scalar(field, expected, actual)));
            }
        }
        if id.candidate_feature_digest() != packet.candidate_feature_digest() {
            let (e, a) = (id.candidate_feature_digest().0, packet.candidate_feature_digest().0);
            return Ok(Some(words(F::CandidateFeatureDigest, [e[0], e[1], 0, 0], [a[0], a[1], 0, 0])));
        }
        let expected_staging = resident
            .active_eligibility_generation
            .checked_add(1)
            .ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
        for (field, expected, actual) in [
            (
                F::ActiveEligibilityGeneration,
                resident.active_eligibility_generation,
                id.active_eligibility_generation(),
            ),
            (F::StagingEligibilityGeneration, expected_staging, id.staging_eligibility_generation()),
        ] {
            if actual != expected {
                return Ok(Some(scalar(field, expected, actual)));
            }
        }
        for (field, actual) in [
            (F::ActiveWeightGenerationNonZero, resident.active_weight_generation),
            (F::ReplayJournalGenerationNonZero, resident.replay_journal_generation),
            (F::TransactionGenerationNonZero, resident.transaction_generation),
        ] {
            if actual == 0 {
                return Ok(Some(scalar(field, 1, actual)));
            }
        }
        Ok(None)
    }

    /// Bind derived current-age metadata for the next learning or replay submission.
    /// No GPU banks or immutable phenotype data are modified.
    pub fn set_developmental_plasticity(
        &mut self,
        handle: GpuBrainHandle,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.set_developmental_plasticity_internal(handle, development, parameters)
    }

    fn set_developmental_plasticity_internal(
        &mut self,
        handle: GpuBrainHandle,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
    ) -> Result<(), ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let resident = self
            .class_buckets
            .get_mut(&handle.class_id().raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident_mut(handle)?;
        resident.developmental_plasticity.update(&resident.phenotype, development, parameters)?;
        Ok(())
    }

    /// Apply a same-class batch. Rows may span fixed arenas, but every row is
    /// bound to its arena-local slot, durable pending eligibility, and a
    /// core-owned sequence token before any command is submitted.
    pub fn apply_sealed_outcome_batch(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        self.require_production()?;
        if batch.iter().any(|(_, patch, _)| patch.has_workbench_row_seal()) {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        self.apply_sealed_outcome_batch_internal(batch)
    }

    fn apply_sealed_outcome_batch_internal(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        self.apply_sealed_outcome_batch_internal_with_trust(batch, false)
    }

    fn apply_sealed_outcome_batch_internal_with_trust(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        trusted_validated: bool,
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        self.apply_sealed_outcome_batch_internal_with_trust_and_overlap(batch, trusted_validated, None::<fn()>)
    }

    fn apply_sealed_outcome_batch_internal_with_trust_and_overlap<F: FnOnce()>(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        trusted_validated: bool,
        after_submit: Option<F>,
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        let mut published = false;
        let result = self.apply_sealed_outcome_batch_inner(batch, trusted_validated, &mut published, after_submit);
        if result.is_err() && published {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        result
    }

    /// Applies sealed outcomes whose `ExperiencePatch` values were freshly
    /// constructed and validated in-memory by the live runtime, skipping
    /// redundant recursive patch re-validation while preserving all handle,
    /// replay-key, eligibility, and receipt checks.
    pub fn apply_sealed_outcome_batch_runtime(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        self.require_production()?;
        self.apply_sealed_outcome_batch_internal_with_trust(batch, true)
    }

    /// Same contract as `apply_sealed_outcome_batch_runtime`, invoking
    /// `after_submit` immediately after `queue.submit` and before blocking on
    /// `device.poll(Wait)` so independent CPU sidecar work overlaps GPU execution.
    pub fn apply_sealed_outcome_batch_runtime_with_overlap<F: FnOnce()>(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        after_submit: F,
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        self.require_production()?;
        self.apply_sealed_outcome_batch_internal_with_trust_and_overlap(batch, true, Some(after_submit))
    }

    fn plasticity_failure(
        &mut self,
        class_id: u16,
        chunk_index: usize,
        submitted_entry: usize,
        error: GpuClosedLoopError,
        detail: Option<GpuFastPlasticityMalformedReceipt>,
    ) -> ScaffoldContractError {
        let class = match error {
            GpuClosedLoopError::MalformedUpload => GpuRuntimeApplyFastPlasticityFailureClass::MalformedUpload,
            GpuClosedLoopError::StaleOrForeignHandle => GpuRuntimeApplyFastPlasticityFailureClass::StaleOrForeignHandle,
            _ => {
                self.mark_device_lost();
                return ScaffoldContractError::NeuralBackendUnavailable;
            }
        };
        self.last_apply_fast_plasticity_failure = Some(GpuRuntimeApplyFastPlasticityFailureReceipt {
            class,
            class_id,
            chunk_index,
            submitted_entry,
            malformed_field: detail.map(|receipt| receipt.field),
            expected: detail.map(|receipt| receipt.expected),
            actual: detail.map(|receipt| receipt.actual),
        });
        ScaffoldContractError::LearningEvidenceMismatch
    }

    /// Keep class submission atomic across chunks, with one queue submit and
    /// one device poll. Before publishing, every chunk must pass preparation.
    fn submit_plasticity<F: FnOnce()>(
        &mut self,
        class_id: u16,
        prepared: &[PreparedLearningApply],
        published: &mut bool,
        after_submit: Option<F>,
    ) -> Result<(Vec<crate::GpuFastPlasticityCommitRecord>, u64), ScaffoldContractError> {
        struct Chunk<'a> {
            index: usize,
            indices: Vec<usize>,
            first: usize,
            entries: Vec<GpuFastPlasticityBatchEntry<'a>>,
            plan: crate::closed_loop_pipeline::PreparedFastPlasticityChunk,
        }

        let mut grouped_indices = BTreeMap::<usize, Vec<usize>>::new();
        for (index, entry) in prepared.iter().enumerate() {
            grouped_indices.entry(entry.chunk_index).or_default().push(index);
        }
        let pool = self.class_buckets.get_mut(&class_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let mut chunks = Vec::with_capacity(grouped_indices.len());
        for (index, indices) in grouped_indices {
            let first = indices.first().copied().ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
            let entries = indices
                .iter()
                .map(|index| {
                    let entry = &prepared[*index];
                    GpuFastPlasticityBatchEntry {
                        developmental_plasticity: &entry.developmental_plasticity,
                        slot: &entry.brain_slot,
                        pending: &entry.pending_record,
                        outcome: entry.outcome,
                        active_weight_generation: entry.active_weight_generation,
                        replay_generation: entry.replay_journal_generation,
                        transaction_generation: entry.transaction_generation,
                    }
                })
                .collect::<Vec<_>>();
            // The pool stays exclusively borrowed through decode. A checked
            // chunk index continues to identify exactly this bucket.
            let bucket = pool.chunks.get_mut(index).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let result = bucket.pipelines.prepare_fast_plasticity_chunk(&bucket.buffers, &entries);
            let detail = bucket.pipelines.take_fast_plasticity_malformed_receipt();
            let plan = match result {
                Ok(plan) => plan,
                Err(error) => return Err(self.plasticity_failure(class_id, index, first, error, detail)),
            };
            chunks.push(Chunk { index, indices, first, entries, plan });
        }

        let single = chunks.len() == 1;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(if single {
                "closed-loop-fast-plasticity-batch"
            } else {
                "closed-loop-fast-plasticity-multichunk-batch"
            }),
        });
        let timer = &self.plasticity_timestamp_resources;
        let timestamps =
            GpuTimestampQueryResources::new(&timer.query_set, &timer.resolve_buffer, &timer.readback_buffer);
        // A single chunk times only its kernels. A multichunk batch also
        // includes its interleaved readback copies in the original interval.
        if !single {
            timestamps.begin(&mut encoder);
        }
        for chunk in &chunks {
            let bucket = &pool.chunks[chunk.index];
            if let Err(error) = bucket.pipelines.encode_fast_plasticity_chunk(
                &self.device,
                &self.queue,
                &mut encoder,
                &bucket.buffers,
                &chunk.entries,
                &chunk.plan,
                single.then_some(&timestamps),
            ) {
                return Err(self.plasticity_failure(class_id, chunk.index, chunk.first, error, None));
            }
        }
        if !single {
            timestamps.finish(&mut encoder);
        }
        let command = encoder.finish();
        let mappings = chunks
            .iter()
            .map(|chunk| {
                let buffer = pool.chunks[chunk.index].buffers.compact_readback();
                GpuCompactMapTicket::register(&command, buffer, chunk.plan.readback_bytes as u64)
            })
            .collect::<Vec<_>>();
        let timestamp_map =
            GpuCompactMapTicket::register(&command, &timer.readback_buffer, GPU_TIMESTAMP_READBACK_BYTES);
        let submit_started = std::time::Instant::now();
        let _compute_gate = self.priority_gate.enter_for_learning_batch(prepared.len());
        let submission = self.queue.submit(Some(command));
        let can_reject_guard = !*published && prepared.len() == 1;
        *published = true;
        #[cfg(feature = "hot-weight-workbench")]
        if let Some(state) = self.workbench.as_mut() {
            state.telemetry.learning_queue_submits += 1;
        }
        if let Some(after_submit) = after_submit {
            after_submit();
        }
        let unmap = |pool: &ClassBucketPool, pending: &[Chunk<'_>]| {
            for chunk in pending {
                pool.chunks[chunk.index].buffers.compact_readback().unmap();
            }
        };
        let poll_started = std::time::Instant::now();
        let poll_err =
            self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err();
        drop(_compute_gate);
        let poll_elapsed = poll_started.elapsed();
        let submit_elapsed = submit_started.elapsed();
        self.priority_gate.observe_learning_submit_elapsed(prepared.len(), poll_elapsed);
        self.learning_submit_wall_ns =
            self.learning_submit_wall_ns.saturating_add(u64::try_from(submit_elapsed.as_nanos()).unwrap_or(u64::MAX));
        if poll_err
            || !mappings.into_iter().all(GpuCompactMapTicket::wait_for_mapping)
            || !timestamp_map.wait_for_mapping()
            || (!single && self.device_lost.load(Ordering::Acquire))
        {
            unmap(pool, &chunks);
            timer.readback_buffer.unmap();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let Ok(ticks) = timer.read_range().and_then(|(begin, end)| timer.period.delta_ticks(begin, end)) else {
            unmap(pool, &chunks);
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        };

        let mut ordered = if single { Vec::new() } else { vec![None; prepared.len()] };
        for (position, chunk) in chunks.iter().enumerate() {
            let bucket = &mut pool.chunks[chunk.index];
            let decoded = bucket.pipelines.decode_mapped_fast_plasticity_chunk(
                &bucket.buffers,
                &chunk.entries,
                chunk.plan.readback_bytes,
            );
            let detail = bucket.pipelines.take_fast_plasticity_malformed_receipt();
            match decoded {
                Ok(records) if records.len() == chunk.indices.len() => {
                    if single {
                        return Ok((records, ticks));
                    }
                    for (&index, record) in chunk.indices.iter().zip(records) {
                        ordered[index] = Some(record);
                    }
                }
                result => {
                    unmap(pool, &chunks[position + 1..]);
                    let Err(error) = result else {
                        return Err(ScaffoldContractError::NeuralBackendUnavailable);
                    };
                    // A sole guard rejection proves that no row committed.
                    // Every other failure after submit must poison the backend.
                    if can_reject_guard
                        && detail.is_some_and(|receipt| {
                            receipt.field == GpuRuntimeApplyFastPlasticityMalformedField::CommitGuardRejected
                        })
                    {
                        *published = false;
                    }
                    return Err(self.plasticity_failure(class_id, chunk.index, chunk.first, error, detail));
                }
            }
        }
        let records =
            ordered.into_iter().collect::<Option<Vec<_>>>().ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        Ok((records, ticks))
    }

    fn apply_sealed_outcome_batch_inner<F: FnOnce()>(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        trusted_validated: bool,
        published: &mut bool,
        after_submit: Option<F>,
    ) -> Result<Vec<GpuLearningReceipt>, ScaffoldContractError> {
        self.last_apply_fast_plasticity_failure = None;
        self.ensure_ready()?;
        if batch.is_empty() {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        #[cfg(feature = "gpu-tests")]
        if self.forced_learning_rejections_remaining > 0 {
            self.forced_learning_rejections_remaining -= 1;
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        let class_id = batch[0].0.class_id.raw();
        let mut seen = BTreeSet::new();
        let mut prepared = Vec::with_capacity(batch.len());
        for (handle, patch, receptors) in batch {
            self.validate_handle_backend(*handle)?;
            if handle.class_id.raw() != class_id
                || !seen.insert((handle.slot, handle.generation, handle.organism_id.raw()))
            {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
            let packet = if trusted_validated {
                OutcomeCreditPacket::from_sealed_patch_runtime(patch)?
            } else {
                OutcomeCreditPacket::from_sealed_patch(patch)?
            }
            .with_biochemical_receptors(receptors)?;
            let mut outcome = GpuOutcomeCreditRecord::try_from(&packet)?;
            let pool = self.class_buckets.get(&class_id).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let chunk_index =
                pool.bucket_index_for_handle(*handle).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let resident = pool.resident(*handle)?;
            let expected_last_committed = resident.learning_sequence_guard.last_committed();
            let commit_token = resident.learning_sequence_guard.validate_next(packet.replay_key())?;
            let pending_receipt =
                resident.pending_eligibility.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
            let pending_record =
                resident.pending_eligibility_record.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
            let identity = pending_receipt.identity();
            pack_outcome_joint_selection(&mut outcome, identity, patch)?;
            if packet.organism_id() != handle.organism_id
                || packet.phenotype_hash() != handle.phenotype_hash
                || identity.handle_generation() != handle.generation
                || identity.phenotype_hash() != packet.phenotype_hash()
                || identity.dispatch_generation() != packet.dispatch_generation()
                || identity.originating_tick() != packet.originating_tick()
                || identity.frame_digest() != packet.frame_digest()
                || identity.active_activation_side() != packet.active_activation_side()
                || identity.candidate_index() != packet.selected_candidate()
                || identity.action_id() != packet.selected_action()
                || identity.action_family() != packet.selected_family()
                || identity.candidate_feature_digest() != packet.candidate_feature_digest()
                || identity.active_eligibility_generation() != resident.active_eligibility_generation
                || identity.staging_eligibility_generation()
                    != resident
                        .active_eligibility_generation
                        .checked_add(1)
                        .ok_or(ScaffoldContractError::LearningEvidenceMismatch)?
                || resident.active_weight_generation == 0
                || resident.replay_journal_generation == 0
                || resident.transaction_generation == 0
            {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
            prepared.push(PreparedLearningApply {
                developmental_plasticity: resident.developmental_plasticity.clone(),
                chunk_index,
                handle: *handle,
                packet,
                outcome,
                brain_slot: resident.brain_slot.clone(),
                pending_receipt,
                pending_record,
                active_weight_generation: resident.active_weight_generation,
                active_eligibility_generation: resident.active_eligibility_generation,
                replay_journal_generation: resident.replay_journal_generation,
                transaction_generation: resident.transaction_generation,
                expected_last_committed,
                commit_token,
            });
        }
        let (gpu_records, plasticity_timestamp_ticks) =
            self.submit_plasticity(class_id, &prepared, published, after_submit)?;
        let host_precommit_valid = prepared.iter().zip(&gpu_records).all(|(entry, record)| {
            self.class_buckets.get(&class_id).and_then(|pool| pool.resident(entry.handle).ok()).is_some_and(
                |resident| {
                    resident.pending_eligibility == Some(entry.pending_receipt)
                        && resident.pending_eligibility_record == Some(entry.pending_record)
                        && resident.active_weight_generation == entry.active_weight_generation
                        && resident.active_eligibility_generation == entry.active_eligibility_generation
                        && resident.replay_journal_generation == entry.replay_journal_generation
                        && resident.transaction_generation == entry.transaction_generation
                        && resident.learning_sequence_guard.last_committed() == entry.expected_last_committed
                        && record.input_fast_generation() == entry.active_weight_generation
                        && record.output_eligibility_generation()
                            == entry.pending_receipt.identity().staging_eligibility_generation()
                },
            )
        });
        if !host_precommit_valid {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let hardware_receipt_generation = self.hardware.generation;
        let readback_bytes = prepared
            .len()
            .checked_mul(crate::GPU_FAST_PLASTICITY_COMMIT_BYTES)
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let mut receipts = Vec::with_capacity(prepared.len());
        for (entry, record) in prepared.into_iter().zip(gpu_records) {
            let resident = self
                .class_buckets
                .get_mut(&class_id)
                .and_then(|pool| pool.resident_mut(entry.handle).ok())
                .expect("learning host commit was prevalidated");
            if resident.learning_sequence_guard.commit_validated(entry.commit_token).is_err() {
                self.mark_device_lost();
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            resident.active_weight_bank ^= 1;
            resident.active_eligibility_bank ^= 1;
            resident.active_weight_generation = record.output_fast_generation();
            resident.active_eligibility_generation = record.output_eligibility_generation();
            resident.inactive_eligibility_generation = 0;
            resident.replay_journal_generation = record.replay_generation();
            let replay_capacity = resident.phenotype.replay_capture_plan().event_capacity();
            resident.replay_journal_cursor =
                resident.replay_journal_cursor.checked_add(1).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?
                    % replay_capacity;
            resident.replay_journal_event_count =
                resident.replay_journal_event_count.saturating_add(1).min(replay_capacity);
            resident.transaction_generation = record.transaction_generation();
            resident.pending_eligibility = None;
            resident.pending_eligibility_record = None;
            receipts.push(GpuLearningReceipt {
                handle: entry.handle,
                sequence_id: entry.packet.sequence_id(),
                dispatch_generation: entry.packet.dispatch_generation(),
                active_activation_side: entry.packet.active_activation_side(),
                input_fast_generation: record.input_fast_generation(),
                output_fast_generation: record.output_fast_generation(),
                output_eligibility_generation: record.output_eligibility_generation(),
                replay_journal_generation: record.replay_generation(),
                transaction_generation: record.transaction_generation(),
                fast_weights_changed: record.fast_weights_changed,
                max_abs_delta: record.max_abs_delta(),
                hardware_receipt_generation,
            });
        }
        self.last_compact_readback_bytes = readback_bytes;
        if let Some(pending) = self.pending_inference_timing {
            let dispatch_generation = receipts.first().map(|receipt| receipt.dispatch_generation).unwrap_or(0);
            if pending.dispatch_generation == dispatch_generation
                && pending.class_id_raw == Some(class_id)
                && usize::try_from(pending.population).ok() == Some(receipts.len())
            {
                let inference_period_ns_q24 = self.timestamp_resources.period_ns_q24()?;
                let plasticity_period_ns_q24 = self.plasticity_timestamp_resources.period_ns_q24()?;
                if inference_period_ns_q24 != plasticity_period_ns_q24 {
                    return Err(ScaffoldContractError::GpuTimestampQueryUnavailable);
                }
                self.completed_neural_timing = Some(GpuNeuralTimingSample {
                    dispatch_generation,
                    class_id_raw: class_id,
                    population: pending.population,
                    inference_timestamp_ticks: pending.inference_timestamp_ticks,
                    plasticity_timestamp_ticks,
                    timestamp_period_ns_q24: inference_period_ns_q24,
                });
                self.pending_inference_timing = None;
            }
        }
        Ok(receipts)
    }

    pub fn discard_pending_eligibility(
        &mut self,
        handle: GpuBrainHandle,
        identity: &PendingEligibilityIdentity,
    ) -> Result<PendingEligibilityDiscardReceipt, ScaffoldContractError> {
        self.require_production()?;
        self.discard_pending_eligibility_internal(handle, identity)
    }

    fn discard_pending_eligibility_internal(
        &mut self,
        handle: GpuBrainHandle,
        identity: &PendingEligibilityIdentity,
    ) -> Result<PendingEligibilityDiscardReceipt, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let (brain_slot, pending_receipt, pending_record, transaction_generation) = {
            let pool =
                self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let resident = pool.resident(handle)?;
            (
                resident.brain_slot.clone(),
                resident.pending_eligibility.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?,
                resident.pending_eligibility_record.ok_or(ScaffoldContractError::LearningEvidenceMismatch)?,
                resident.transaction_generation,
            )
        };
        if pending_receipt.identity() != identity
            || identity.handle_generation() != handle.generation
            || identity.phenotype_hash() != handle.phenotype_hash
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        #[cfg(feature = "gpu-tests")]
        if self.forced_discard_rejections_remaining > 0 {
            self.forced_discard_rejections_remaining -= 1;
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        let discard_result = {
            let bucket = self
                .class_buckets
                .get_mut(&handle.class_id.raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .bucket_for_handle_mut(handle)?;
            bucket.pipelines.discard_pending_eligibility(
                &self.device,
                &self.queue,
                &bucket.buffers,
                &brain_slot,
                &pending_record,
                transaction_generation,
            )
        };
        let discard_record = match discard_result {
            Ok(record) => record,
            Err(_) => {
                self.mark_device_lost();
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
        };
        let next_transaction_generation =
            transaction_generation.checked_add(1).ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
        if discard_record.active_eligibility_generation() != identity.active_eligibility_generation()
            || discard_record.discarded_staging_generation() != identity.staging_eligibility_generation()
            || discard_record.transaction_generation() != next_transaction_generation
        {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let resident = self
            .class_buckets
            .get_mut(&handle.class_id.raw())
            .and_then(|pool| pool.resident_mut(handle).ok())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        resident.transaction_generation = next_transaction_generation;
        resident.inactive_eligibility_generation = 0;
        resident.pending_eligibility = None;
        resident.pending_eligibility_record = None;
        if self
            .pending_inference_timing
            .is_some_and(|pending| pending.dispatch_generation == identity.dispatch_generation())
        {
            self.pending_inference_timing = None;
        }
        Ok(PendingEligibilityDiscardReceipt::new(*identity, self.hardware.generation))
    }

    /// Admit an owned CPU encoding view without exposing device or neural state.
    /// Call again before submission to reject changed slot metadata or device health.
    pub fn memory_context_slot(
        &mut self,
        handle: GpuBrainHandle,
        organism_id: OrganismId,
        sensor_profile: SensorProfile,
    ) -> Result<GpuBrainSlot, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let resident = self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident(handle)?;
        if resident.ownership.organism_id != organism_id
            || handle.organism_id != organism_id
            || resident.ownership.sensor_profile != sensor_profile
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        Ok(resident.brain_slot.clone())
    }

    pub fn prepare_memory_context_upload(
        &mut self,
        handle: GpuBrainHandle,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
    ) -> Result<GpuMemoryContextUpload, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        frame.validate()?;
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        if resident.ownership.organism_id != frame.organism_id()
            || handle.organism_id != frame.organism_id()
            || resident.ownership.sensor_profile != frame.sensor_profile()
            || resident.brain_slot.grounded_orientation_repertoire() != frame.grounded_orientation_repertoire()
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        let perception =
            GpuPerceptionUpload::try_from_frame(frame, &resident.brain_slot, 0).map_err(map_gpu_contract_error)?;
        GpuMemoryContextUpload::try_from_finalized(frame, recall, perception.frame_binding, &resident.brain_slot)
            .map_err(map_gpu_contract_error)
    }

    pub fn tick_batch(
        &mut self,
        batch: &[(GpuBrainHandle, PerceptionFrame)],
    ) -> Result<Vec<GpuClosedLoopTick>, ScaffoldContractError> {
        self.require_production()?;
        let inputs = batch
            .iter()
            .map(|(handle, frame)| GpuRuntimeTickInput { handle: *handle, frame, memory_upload: None })
            .collect::<Vec<_>>();
        self.tick_inputs(&inputs)
    }

    pub fn tick_memory_batch(
        &mut self,
        batch: &GpuClosedLoopMemoryBatchInput<'_>,
    ) -> Result<Vec<GpuClosedLoopTick>, ScaffoldContractError> {
        self.require_production()?;
        let inputs = batch
            .members
            .iter()
            .map(|member| GpuRuntimeTickInput {
                handle: member.handle,
                frame: member.frame,
                memory_upload: Some(member.memory_upload),
            })
            .collect::<Vec<_>>();
        self.tick_inputs(&inputs)
    }

    #[cfg(feature = "training-rollout")]
    pub fn training_enabled_motor_channels(&self, handle: GpuBrainHandle) -> Result<u32, ScaffoldContractError> {
        self.validate_handle_backend(handle)?;
        Ok(self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident(handle)?
            .brain_slot
            .record()
            .reserved[0]
            & 255)
    }

    /// Explicit training request; ordinary ticks use bounded game exploration.
    #[cfg(feature = "training-rollout")]
    pub fn tick_memory_batch_training(
        &mut self,
        batch: &GpuClosedLoopMemoryBatchInput<'_>,
        sampling: &[crate::GpuTrainingSamplingConfig],
    ) -> Result<Vec<GpuClosedLoopTick>, ScaffoldContractError> {
        self.require_production()?;
        let inputs = batch
            .members
            .iter()
            .map(|member| GpuRuntimeTickInput {
                handle: member.handle,
                frame: member.frame,
                memory_upload: Some(member.memory_upload),
            })
            .collect::<Vec<_>>();
        self.tick_inputs_batch(&inputs, Some(sampling))
    }

    fn tick_inputs(&mut self, batch: &[GpuRuntimeTickInput<'_>]) -> Result<Vec<GpuClosedLoopTick>, ScaffoldContractError> {
        self.tick_inputs_batch(
            batch,
            #[cfg(feature = "training-rollout")]
            None,
        )
    }

    fn current_admission_snapshot(&self) -> Result<GpuAdmissionReceipt, ScaffoldContractError> {
        let mut logical_committed_bytes = 0_u64;
        let mut physical_allocated_bytes = 0_u64;
        let mut physical_unused_retained_bytes = 0_u64;
        let mut physical_shared_bytes = 0_u64;
        let mut physical_alignment_slack_bytes = 0_u64;
        let mut live_brains = 0_u32;
        for pool in self.class_buckets.values() {
            for bucket in &pool.chunks {
                let receipt = bucket.plan.slot_allocation_receipt().map_err(map_gpu_contract_error)?;
                let live = u64::try_from(bucket.slots.iter().filter(|slot| slot.is_some()).count())
                    .map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
                let slots = u64::from(bucket.plan.slot_capacity());
                let unused = slots.checked_sub(live).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                logical_committed_bytes = logical_committed_bytes
                    .checked_add(
                        receipt
                            .logical_slot_commit_bytes
                            .checked_mul(live)
                            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?,
                    )
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                physical_unused_retained_bytes = physical_unused_retained_bytes
                    .checked_add(
                        receipt
                            .logical_slot_commit_bytes
                            .checked_mul(unused)
                            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?,
                    )
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                physical_shared_bytes = physical_shared_bytes
                    .checked_add(receipt.shared_class_bytes)
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                physical_alignment_slack_bytes = physical_alignment_slack_bytes
                    .checked_add(
                        receipt
                            .alignment_padding_bytes
                            .checked_mul(slots)
                            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?,
                    )
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                physical_allocated_bytes = physical_allocated_bytes
                    .checked_add(bucket.plan.aggregate_resident_bytes())
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                live_brains = live_brains
                    .checked_add(u32::try_from(live).map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?)
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
            }
        }
        let logical_available_bytes = self
            .runtime_budget
            .logical_neural_heap_budget_bytes
            .checked_sub(logical_committed_bytes)
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let receipt = GpuAdmissionReceipt {
            schema_version: 1,
            runtime: self.runtime_budget,
            logical_committed_bytes,
            logical_available_bytes,
            physical_allocated_bytes,
            physical_unused_retained_bytes,
            physical_shared_bytes,
            physical_alignment_slack_bytes,
            peak_logical_committed_bytes: self.admission.peak_logical_committed_bytes.max(logical_committed_bytes),
            peak_physical_allocated_bytes: self.admission.peak_physical_allocated_bytes.max(physical_allocated_bytes),
            live_brains,
            max_hot_brains: self.runtime_budget.max_hot_brains,
            allocation_generation: 0,
            last_event: None,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn ensure_workbench_chunk_growth(&self, physical: u64) -> Result<(), ScaffoldContractError> {
        self.check_workbench_chunk_growth(physical)
    }

    pub(crate) fn commit_admission_event(
        &mut self,
        kind: GpuAllocationEventKind,
        handle: GpuBrainHandle,
        transient_peak_physical_bytes: u64,
    ) -> Result<(), ScaffoldContractError> {
        let before = self.admission.clone();
        let mut after = self.current_admission_snapshot()?;
        after.allocation_generation =
            before.allocation_generation.checked_add(1).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        after.peak_logical_committed_bytes = before.peak_logical_committed_bytes.max(after.logical_committed_bytes);
        after.peak_physical_allocated_bytes =
            before.peak_physical_allocated_bytes.max(after.physical_allocated_bytes).max(transient_peak_physical_bytes);
        after.last_event = Some(GpuAllocationEventReceipt::new(
            kind,
            handle.class_id.raw(),
            handle.slot,
            handle.generation,
            &before,
            &after,
        )?);
        after.validate_contract()?;
        self.admission = after;
        Ok(())
    }

    fn validate_logical_admission(
        &self,
        slot_receipt: &crate::GpuSlotAllocationReceipt,
    ) -> Result<(), ScaffoldContractError> {
        if self.admission.live_brains >= self.runtime_budget.max_hot_brains
            || self
                .admission
                .logical_committed_bytes
                .checked_add(slot_receipt.logical_slot_commit_bytes)
                .is_none_or(|bytes| bytes > self.runtime_budget.logical_neural_heap_budget_bytes)
        {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        Ok(())
    }

    pub fn insert_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
    ) -> Result<GpuBrainHandle, ScaffoldContractError> {
        self.require_production()?;
        self.insert_brain_inner(organism_id, phenotype, false, None)
    }

    /// Research-only insertion used by sealed, equivalence-checked growth.
    pub fn insert_research_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
    ) -> Result<GpuBrainHandle, ScaffoldContractError> {
        self.require_production()?;
        self.insert_brain_inner(organism_id, phenotype, true, None)
    }

    fn insert_brain_inner(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        allow_research: bool,
        clone_generation: Option<u32>,
    ) -> Result<GpuBrainHandle, ScaffoldContractError> {
        self.ensure_ready()?;
        organism_id.validate().map_err(|_| ScaffoldContractError::BrainOwnershipMismatch)?;
        if clone_generation.is_none() && self.organisms.contains_key(&organism_id.0) {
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
        crate::GpuClassBucketPlan::validate_adapter(&phenotype, &self.runtime_budget)
            .map_err(map_gpu_contract_error)?;
        let slot_receipt =
            GpuFixedClassArenaPlan::new(capacity, 1, self.runtime_budget.physical_allocation_ceiling_bytes)
                .map_err(map_gpu_contract_error)?
                .slot_allocation_receipt()
                .map_err(map_gpu_contract_error)?;
        self.validate_logical_admission(&slot_receipt)?;
        let class_raw = class_id.raw();
        let current_physical = self.admission.physical_allocated_bytes;
        let reusable = self
            .class_buckets
            .get(&class_raw)
            .and_then(|pool| pool.reusable_slot(class_raw, &self.slot_generation_watermarks));
        let (chunk_index, slot, generation, upload, event_kind, transient_peak_physical_bytes) =
            if let Some((chunk_index, slot, generation)) = reusable {
                let generation = clone_generation.unwrap_or(generation);
                let bucket = self
                    .class_buckets
                    .get(&class_raw)
                    .and_then(|pool| pool.chunks.get(chunk_index))
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                let upload =
                    bucket.plan.prepare_slot_upload(slot, generation, &phenotype).map_err(map_gpu_contract_error)?;
                (chunk_index, slot, generation, upload, GpuAllocationEventKind::AdmitFromRetainedSlot, current_physical)
            } else {
                let remaining_hot = self
                    .runtime_profile
                    .max_hot_brains
                    .checked_sub(self.admission.live_brains)
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                // Research growth admits an individual life. A production
                // cohort-sized N4096 arena can exceed a single storage binding
                // even when the individual slot fits the device.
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
                #[cfg(feature = "hot-weight-workbench")]
                self.check_workbench_chunk_growth(transient_peak)?;
                if transient_peak > self.runtime_budget.physical_allocation_ceiling_bytes {
                    return Err(ScaffoldContractError::NeuralBackendUnavailable);
                }
                let mut bucket = ClassBucketRuntime::from_plan(&self.device, Arc::clone(&self.kernels), plan)
                    .map_err(map_gpu_contract_error)?;
                for candidate_slot in 0..slot_capacity {
                    if let Some(previous) = self.slot_generation_watermarks.get(&(class_raw, candidate_slot)).copied() {
                        bucket.generations[candidate_slot as usize] = previous;
                        if previous == u32::MAX {
                            bucket.retired.insert(candidate_slot);
                            bucket.free_slots.retain(|free_slot| *free_slot != candidate_slot);
                        }
                    }
                }
                let slot = *bucket.free_slots.last().ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                let generation = self
                    .slot_generation_watermarks
                    .get(&(class_raw, slot))
                    .copied()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
                let generation = clone_generation.unwrap_or(generation);
                let upload =
                    bucket.plan.prepare_slot_upload(slot, generation, &phenotype).map_err(map_gpu_contract_error)?;
                let pool = self.class_buckets.entry(class_raw).or_default();
                let chunk_index = pool.chunks.len();
                pool.chunks.push(bucket);
                (chunk_index, slot, generation, upload, GpuAllocationEventKind::AdmitFromNewChunk, transient_peak)
            };
        let v11 = GpuV11CausalState::for_phenotype(&phenotype)?;
        let upload = apply_v11_state(upload, &v11).map_err(map_gpu_contract_error)?;
        let bucket = self
            .class_buckets
            .get_mut(&class_raw)
            .and_then(|pool| pool.chunks.get_mut(chunk_index))
            .ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        // `upload.mutable_state_words` already covers the entire slot mutable
        // range with zeroed padding and initialized header/extension/learning
        // records, so an extra clear_buffer + Wait fence before writing it is
        // completely overwritten.
        bucket.buffers.write_v11_topology_upload(&self.queue, &upload).map_err(map_gpu_contract_error)?;
        let initialization_submission = self.queue.submit(std::iter::empty());
        if self
            .device
            .poll(wgpu::PollType::Wait { submission_index: Some(initialization_submission), timeout: None })
            .is_err()
            || self.device_lost.load(Ordering::Acquire)
        {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        let handle = GpuBrainHandle {
            backend_instance_id: self.backend_instance_id,
            class_id,
            slot,
            generation,
            organism_id,
            phenotype_hash: phenotype.phenotype_hash(),
        };
        let popped = bucket.free_slots.pop();
        debug_assert_eq!(popped, Some(slot));
        bucket.generations[slot as usize] = generation;
        bucket.slots[slot as usize] =
            Some(ResidentBrainSlot::fresh(handle, phenotype, &upload, v11, self.next_dispatch_generation));
        self.slot_generation_watermarks.insert((class_raw, slot), generation);
        if clone_generation.is_none() {
            self.organisms.insert(organism_id.0, handle);
        }
        if self.commit_admission_event(event_kind, handle, transient_peak_physical_bytes).is_err() {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        Ok(handle)
    }

    pub fn rebind_brain_for_restore(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
    ) -> Result<GpuBrainHandle, ScaffoldContractError> {
        self.insert_brain(organism_id, phenotype)
    }

    pub fn remove_brain(&mut self, handle: GpuBrainHandle) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.remove_brain_inner(handle, true)
    }

    fn remove_brain_inner(
        &mut self,
        handle: GpuBrainHandle,
        unregister_organism: bool,
    ) -> Result<(), ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let class_raw = handle.class_id.raw();
        let transient_peak_physical_bytes = self.admission.physical_allocated_bytes;
        let chunk_index = self
            .class_buckets
            .get(&class_raw)
            .and_then(|pool| pool.bucket_index_for_handle(handle))
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        {
            let bucket = self
                .class_buckets
                .get_mut(&class_raw)
                .and_then(|pool| pool.chunks.get_mut(chunk_index))
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let resident = bucket.slots[handle.slot as usize].as_ref().expect("validated occupied slot");
            if resident.pending_eligibility.is_some() || resident.pending_eligibility_record.is_some() {
                return Err(ScaffoldContractError::LearningReplayRejected);
            }
            let ranges = resident.ranges.clone();
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("closed-loop-runtime-slot-scrub"),
            });
            bucket.buffers.record_full_slot_scrub(&mut encoder, &ranges).map_err(map_gpu_contract_error)?;
            let submission = self.queue.submit(Some(encoder.finish()));
            if self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err()
                || self.device_lost.load(Ordering::Acquire)
            {
                self.mark_device_lost();
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            if bucket.pipelines.retire_slot_active_side(handle.slot, handle.generation).is_err() {
                self.mark_device_lost();
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            bucket.slots[handle.slot as usize] = None;
            if handle.generation == u32::MAX {
                bucket.retired.insert(handle.slot);
            } else {
                bucket.free_slots.push(handle.slot);
            }
        }
        self.restored_sleep_submissions.retain(|_, (owner, _)| *owner != handle);
        if unregister_organism {
            self.organisms.remove(&handle.organism_id.0);
        }
        let drop_empty_chunk = self.runtime_profile.retain_empty_chunks == 0
            && self
                .class_buckets
                .get(&class_raw)
                .and_then(|pool| pool.chunks.get(chunk_index))
                .is_some_and(|bucket| bucket.slots.iter().all(Option::is_none));
        let event_kind = if drop_empty_chunk {
            let pool = self.class_buckets.get_mut(&class_raw).expect("validated class pool exists");
            pool.chunks.remove(chunk_index);
            if pool.chunks.is_empty() {
                self.class_buckets.remove(&class_raw);
            }
            GpuAllocationEventKind::ReleaseAndDropEmptyChunk
        } else {
            GpuAllocationEventKind::ReleaseToRetainedSlot
        };
        if self.commit_admission_event(event_kind, handle, transient_peak_physical_bytes).is_err() {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        Ok(())
    }

    pub(crate) fn ensure_ready(&mut self) -> Result<(), ScaffoldContractError> {
        // Explicit software fixtures expose only the quiescent offline queue.
        // They cannot mint resident handles, live dispatches or restore targets.
        #[cfg(feature = "gpu-tests")]
        if self.offline_software_training_test {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        if self.device_lost.load(Ordering::Acquire) {
            self.mark_device_lost();
        }
        if matches!(self.state, GpuBackendState::Ready) {
            Ok(())
        } else {
            Err(ScaffoldContractError::NeuralBackendUnavailable)
        }
    }

    pub(crate) fn validate_handle_backend(&self, handle: GpuBrainHandle) -> Result<(), ScaffoldContractError> {
        if handle.backend_instance_id == self.backend_instance_id {
            Ok(())
        } else {
            Err(ScaffoldContractError::BrainOwnershipMismatch)
        }
    }

    pub(crate) fn mark_device_lost(&mut self) {
        self.state = GpuBackendState::DeviceLost { last_checkpoint_digest: None };
    }

    fn poison_submitted_dispatches(&mut self, dispatches: &[PreparedClassDispatch]) {
        for dispatch in dispatches {
            if let Some(batch) = dispatch.batch.as_ref() {
                if let Some(bucket) = self
                    .class_buckets
                    .get_mut(&dispatch.class_id)
                    .and_then(|pool| pool.chunks.get_mut(dispatch.chunk_index))
                {
                    let _ = bucket.pipelines.mark_post_submit_poison(batch);
                }
            }
        }
        self.mark_device_lost();
    }

    fn cleanup_unsubmitted_dispatches(&mut self, dispatches: &mut [PreparedClassDispatch]) {
        for dispatch in dispatches.iter_mut() {
            if dispatch.recorded {
                if let Some(batch) = dispatch.batch.as_ref() {
                    let _ = self
                        .class_buckets
                        .get_mut(&dispatch.class_id)
                        .and_then(|pool| pool.chunks.get_mut(dispatch.chunk_index))
                        .expect("transaction bucket exists")
                        .pipelines
                        .rollback_recorded_batch(batch);
                }
                dispatch.recorded = false;
            }
        }
        for dispatch in dispatches.iter_mut() {
            if let Some(batch) = dispatch.batch.take() {
                let _ = self
                    .class_buckets
                    .get_mut(&dispatch.class_id)
                    .and_then(|pool| pool.chunks.get_mut(dispatch.chunk_index))
                    .expect("transaction bucket exists")
                    .pipelines
                    .abandon_unsubmitted_batch(batch);
            }
        }
    }

    #[cfg(feature = "gpu-tests")]
    pub fn allocated_class_arena_count_for_test(&self) -> usize {
        self.class_buckets.values().map(|pool| pool.chunks.len()).sum()
    }

    #[cfg(feature = "gpu-tests")]
    pub const fn runtime_counters_for_test(&self) -> (u64, u64, u64) {
        (self.completed_dispatch_count, self.perception_upload_count, self.completed_selection_count)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn contains_organism_for_test(&self, organism_id: OrganismId) -> bool {
        self.organisms.contains_key(&organism_id.0)
    }

    #[cfg(feature = "gpu-tests")]
    pub const fn last_compact_readback_bytes_for_test(&self) -> usize {
        self.last_compact_readback_bytes
    }

    #[cfg(feature = "gpu-tests")]
    pub fn read_active_fast_weights_for_test(
        &mut self,
        handle: GpuBrainHandle,
    ) -> Result<Vec<f32>, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let bucket = self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .bucket_for_handle(handle)?;
        let resident = bucket
            .slots
            .get(handle.slot as usize)
            .and_then(Option::as_ref)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let words = if resident.active_weight_bank == 0 {
            resident.ranges.layout.fast_weight_words.clone()
        } else {
            resident.ranges.layout.fast_weight_bank_1_words.clone()
        };
        let range_word_count =
            words.end.checked_sub(words.start).ok_or(ScaffoldContractError::NeuralBackendUnavailable)?;
        let word_count = resident.brain_slot.record().synapse_count;
        if word_count == 0 || range_word_count < word_count {
            return Err(ScaffoldContractError::GpuLayoutMismatch);
        }
        let end = words.start.checked_add(word_count).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        let raw = crate::closed_loop_sleep::read_gpu_words(
            &self.device,
            &self.queue,
            bucket.buffers.neural_buffers()[6],
            words.start..end,
            "closed-loop-test-active-fast-readback",
            None,
            &self.readback_staging_pool,
        )?;
        let values: Vec<f32> = bytemuck::cast_slice::<u32, f32>(&raw).to_vec();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ScaffoldContractError::NonFiniteFloat);
        }
        Ok(values)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn plasticity_probe_for_test(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<GpuPlasticityProbeForTest, ScaffoldContractError> {
        // Deliberately read-only: a failed commit must remain inspectable.
        self.validate_handle_backend(handle)?;
        let resident = self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident(handle)?;
        let ranges = &resident.ranges;
        let words = self.read_slot_mutable_words(handle, ranges)?;
        let read = |range: &std::ops::Range<u32>| -> Result<Vec<u32>, ScaffoldContractError> {
            let start = range
                .start
                .checked_sub(ranges.mutable_state_words.start)
                .ok_or(ScaffoldContractError::GpuLayoutMismatch)? as usize;
            let end = range
                .end
                .checked_sub(ranges.mutable_state_words.start)
                .ok_or(ScaffoldContractError::GpuLayoutMismatch)? as usize;
            words.get(start..end).map(<[u32]>::to_vec).ok_or(ScaffoldContractError::GpuLayoutMismatch)
        };
        let layout = &ranges.layout;
        let learning = read(&layout.learning_state_words)?;
        let bank = *learning.get(1).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        if bank > 1 {
            return Err(ScaffoldContractError::GpuLayoutMismatch);
        }
        let receipt_end =
            layout.diagnostic_words.start.checked_add(16).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        Ok(GpuPlasticityProbeForTest {
            receipt: read(&(layout.diagnostic_words.start..receipt_end))?,
            learning,
            pending: read(&layout.pending_eligibility_words)?,
            active_lifetime: read(if bank == 0 {
                &layout.lifetime_weight_words
            } else {
                &layout.lifetime_weight_bank_1_words
            })?,
            active_fast: read(if bank == 0 { &layout.fast_weight_words } else { &layout.fast_weight_bank_1_words })?,
            replay_spans: read(&layout.replay_span_words)?,
            replay_samples: read(&layout.replay_sample_words)?,
            replay_events: read(&layout.replay_event_words)?,
            synapse_count: resident.brain_slot.record().synapse_count,
            host_generations: [
                u64::from(resident.active_weight_bank),
                u64::from(resident.active_eligibility_bank),
                resident.active_weight_generation,
                resident.active_eligibility_generation,
                resident.replay_journal_generation,
                resident.transaction_generation,
            ],
        })
    }

    /// Inject only the three parallel guard faults, once, into a pending native transaction.
    #[cfg(feature = "gpu-tests")]
    pub fn inject_plasticity_guard_faults_for_test(
        &mut self,
        handle: GpuBrainHandle,
        nonfinite_synapses_before_apply: &[u32],
        invalid_replay_spans: &[u32],
        nonfinite_replay_eligibility: &[u32],
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let count = nonfinite_synapses_before_apply
            .len()
            .checked_add(invalid_replay_spans.len())
            .and_then(|count| count.checked_add(nonfinite_replay_eligibility.len()))
            .ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        if count == 0 || count > 128 {
            return Err(ScaffoldContractError::GpuLayoutMismatch);
        }
        let pool =
            self.class_buckets.get(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let resident = pool.resident(handle)?;
        if resident.pending_eligibility.is_none() || resident.pending_eligibility_record.is_none() {
            return Err(ScaffoldContractError::LearningReplayRejected);
        }
        let ranges = &resident.ranges;
        let layout = &ranges.layout;
        let probe = self.plasticity_probe_for_test(handle)?;
        let eligibility_bank = *probe.learning.get(2).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        let replay_count = *probe.learning.get(16).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        if eligibility_bank > 1 {
            return Err(ScaffoldContractError::GpuLayoutMismatch);
        }
        let bounded_offset = |range: &std::ops::Range<u32>, local: u32| {
            let offset = range.start.checked_add(local).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            let end = offset.checked_add(1).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            if range.start < ranges.mutable_state_words.start
                || end > range.end
                || range.end > ranges.mutable_state_words.end
            {
                return Err(ScaffoldContractError::GpuLayoutMismatch);
            }
            Ok(offset)
        };
        let eligibility_offset = |synapse: u32| {
            let record = resident.brain_slot.record();
            if synapse >= record.synapse_count {
                return Err(ScaffoldContractError::GpuLayoutMismatch);
            }
            let (range, local) = if synapse < record.recurrent_synapse_count {
                (
                    if eligibility_bank == 0 {
                        &layout.recurrent_eligibility_bank_1_words
                    } else {
                        &layout.recurrent_eligibility_words
                    },
                    synapse,
                )
            } else {
                (
                    if eligibility_bank == 0 {
                        &layout.decoder_eligibility_bank_1_words
                    } else {
                        &layout.decoder_eligibility_words
                    },
                    synapse - record.recurrent_synapse_count,
                )
            };
            bounded_offset(range, local)
        };
        let mut before_apply = Vec::new();
        let mut before_replay = Vec::new();
        for &synapse in nonfinite_synapses_before_apply {
            before_apply.push((eligibility_offset(synapse)?, f32::INFINITY.to_bits()));
        }
        for &span in invalid_replay_spans {
            if span >= replay_count {
                return Err(ScaffoldContractError::GpuLayoutMismatch);
            }
            let local = span
                .checked_mul(4)
                .and_then(|base| base.checked_add(3))
                .ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            before_replay.push((bounded_offset(&layout.replay_span_words, local)?, 1));
        }
        for &span in nonfinite_replay_eligibility {
            if span >= replay_count {
                return Err(ScaffoldContractError::GpuLayoutMismatch);
            }
            let local = span.checked_mul(4).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            let synapse = *probe.replay_spans.get(local as usize).ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            before_replay.push((eligibility_offset(synapse)?, f32::INFINITY.to_bits()));
        }
        let pipeline = &mut self
            .class_buckets
            .get_mut(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .bucket_for_handle_mut(handle)?
            .pipelines;
        if pipeline.fast_plasticity_faults_for_test.is_some() {
            return Err(ScaffoldContractError::LearningReplayRejected);
        }
        pipeline.fast_plasticity_faults_for_test = Some(crate::closed_loop_pipeline::FastPlasticityFaultsForTest {
            slot: handle.slot,
            generation: handle.generation,
            before_apply,
            before_replay,
        });
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_all_invalid_after_next_decode_for_test(&mut self, handle: GpuBrainHandle) {
        if self.require_production().is_err() {
            return;
        }
        if handle.backend_instance_id == self.backend_instance_id {
            if let Some(bucket) = self
                .class_buckets
                .get_mut(&handle.class_id.raw())
                .and_then(|pool| pool.bucket_for_handle_mut(handle).ok())
            {
                bucket.pipelines.force_all_invalid_record_for_test(handle.slot, handle.generation);
            }
        }
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_pending_identity_mismatch_after_next_decode_for_test(&mut self, handle: GpuBrainHandle) {
        if self.require_production().is_err() {
            return;
        }
        if handle.backend_instance_id == self.backend_instance_id {
            if let Some(bucket) = self
                .class_buckets
                .get_mut(&handle.class_id.raw())
                .and_then(|pool| pool.bucket_for_handle_mut(handle).ok())
            {
                bucket.pipelines.force_pending_identity_mismatch_for_test(handle.slot, handle.generation);
            }
        }
    }

    /// Mirror the device callback without a dispatch or a session state transition.
    #[cfg(feature = "gpu-tests")]
    pub fn signal_device_loss_for_test(&self) {
        self.device_lost.store(true, Ordering::Release);
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_device_lost_after_next_submit_for_test(&mut self) {
        self.force_device_lost_after_submit = true;
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_activity_sequence_cursor_for_test(
        &mut self,
        handle: GpuBrainHandle,
        cursor: u64,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let pool =
            self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        pool.resident_mut(handle)?.activity_sequence_cursor = cursor;
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn set_brain_atp_q16_for_test(
        &mut self,
        handle: GpuBrainHandle,
        brain_atp_q16: u32,
    ) -> Result<(), ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        if brain_atp_q16 > BRAIN_ATP_Q16_MAX {
            return Err(ScaffoldContractError::BrainActivitySequenceMismatch);
        }
        let pool =
            self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        pool.resident_mut(handle)?.brain_atp_q16 = brain_atp_q16;
        Ok(())
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_learning_rejections_for_test(&mut self, rejection_count: u8) {
        self.forced_learning_rejections_remaining = rejection_count;
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_discard_rejections_for_test(&mut self, rejection_count: u8) {
        self.forced_discard_rejections_remaining = rejection_count;
    }
}

#[allow(clippy::infallible_destructuring_match)]
fn acquire_required_gpu(factory: &impl GpuDeviceFactory) -> Result<RequiredGpuDevice, ScaffoldContractError> {
    let required_features = required_device_features();
    let required_limits = required_device_limits();
    let mut found_base_compatible_without_timestamps = false;
    for candidate in factory.request_adapters()? {
        let adapter = match candidate {
            GpuAdapterCandidate::Hardware(adapter) => adapter,
            #[cfg(test)]
            GpuAdapterCandidate::Software => continue,
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            || info.backend == wgpu::Backend::Noop
            || backend_slug(info.backend).is_err()
            || !required_limits.check_limits(&adapter.limits())
        {
            continue;
        }
        if validate_required_device_features(adapter.features()).is_err() {
            found_base_compatible_without_timestamps = true;
            continue;
        }
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("alife-required-closed-loop-device"),
            required_features,
            required_limits: required_limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        };
        let Ok((device, queue)) = factory.request_device(&adapter, &descriptor) else {
            continue;
        };
        let lost = Arc::new(AtomicBool::new(false));
        let callback_lost = Arc::clone(&lost);
        let callback_context = crate::startup_diagnostics::AdapterContext::from_info(&info);
        device.set_device_lost_callback(move |reason, _message| {
            crate::startup_diagnostics::device_lost(
                &callback_lost,
                callback_context,
                reason,
                crate::startup_diagnostics::emit,
            );
        });
        let hardware = build_hardware_receipt(&info, required_features, device.features(), &device.limits())?;
        return Ok(RequiredGpuDevice { adapter, device, queue, hardware, lost });
    }
    Err(if found_base_compatible_without_timestamps {
        ScaffoldContractError::GpuTimestampQueryUnavailable
    } else {
        ScaffoldContractError::NeuralBackendUnavailable
    })
}

pub(crate) fn required_device_features() -> wgpu::Features {
    wgpu::Features::TIMESTAMP_QUERY
}

fn validate_required_device_features(available: wgpu::Features) -> Result<(), ScaffoldContractError> {
    let required = required_device_features();
    if REQUIRED_GPU_FEATURE_MASK != 1 {
        return Err(ScaffoldContractError::GpuLayoutMismatch);
    }
    if available.contains(required) {
        Ok(())
    } else {
        Err(ScaffoldContractError::GpuTimestampQueryUnavailable)
    }
}

pub(crate) fn required_device_limits() -> wgpu::Limits {
    let mut required = wgpu::Limits::downlevel_defaults();
    required.max_storage_buffers_per_shader_stage = required.max_storage_buffers_per_shader_stage.max(10);
    required.max_buffer_size = required.max_buffer_size.max(268_435_456);
    required.max_storage_buffer_binding_size = required.max_storage_buffer_binding_size.max(134_217_728);
    required
}

#[cfg(test)]
struct UnavailableGpuFactory;

#[cfg(test)]
impl GpuDeviceFactory for UnavailableGpuFactory {
    fn request_adapters(&self) -> Result<Vec<GpuAdapterCandidate>, ScaffoldContractError> {
        Err(ScaffoldContractError::NeuralBackendUnavailable)
    }

    fn request_device(
        &self,
        _adapter: &wgpu::Adapter,
        _descriptor: &wgpu::DeviceDescriptor<'_>,
    ) -> Result<(wgpu::Device, wgpu::Queue), ScaffoldContractError> {
        unreachable!("unavailable adapter must stop before device request")
    }
}

#[cfg(test)]
#[derive(Default)]
struct SoftwareAdapterGpuFactory {
    device_requests: std::cell::Cell<u32>,
}

#[cfg(test)]
impl SoftwareAdapterGpuFactory {
    fn device_request_count(&self) -> u32 {
        self.device_requests.get()
    }
}

#[cfg(test)]
impl GpuDeviceFactory for SoftwareAdapterGpuFactory {
    fn request_adapters(&self) -> Result<Vec<GpuAdapterCandidate>, ScaffoldContractError> {
        Ok(vec![GpuAdapterCandidate::Software])
    }

    fn request_device(
        &self,
        _adapter: &wgpu::Adapter,
        _descriptor: &wgpu::DeviceDescriptor<'_>,
    ) -> Result<(wgpu::Device, wgpu::Queue), ScaffoldContractError> {
        self.device_requests.set(self.device_requests.get() + 1);
        Err(ScaffoldContractError::NeuralBackendUnavailable)
    }
}

#[cfg(test)]
mod task7_private_tests {
    use super::*;

    #[test]
    fn hardware_identity_distinguishes_independent_gpu_limits() {
        let base = wgpu::Limits::default();
        let mut digests = BTreeSet::from([canonical_limits_digest(&base)]);
        // A changed adapter capability must not look like a different change, or go unnoticed.
        for change in [
            |l: &mut wgpu::Limits| l.max_bind_groups_plus_vertex_buffers ^= 1,
            |l: &mut wgpu::Limits| l.max_task_workgroup_total_count ^= 1,
            |l: &mut wgpu::Limits| l.max_task_workgroups_per_dimension ^= 1,
            |l: &mut wgpu::Limits| l.max_mesh_workgroup_total_count ^= 1,
            |l: &mut wgpu::Limits| l.max_mesh_workgroups_per_dimension ^= 1,
            |l: &mut wgpu::Limits| l.max_buffers_and_acceleration_structures_per_shader_stage ^= 1,
            |l: &mut wgpu::Limits| l.max_ray_dispatch_count ^= 1,
            |l: &mut wgpu::Limits| l.max_ray_recursion_depth ^= 1,
        ] {
            let mut limits = base.clone();
            change(&mut limits);
            assert!(digests.insert(canonical_limits_digest(&limits)));
        }
    }

    #[test]
    fn required_gpu_preflight_rejects_invalid_devices_masks_and_stale_layout() {
        assert!(matches!(
            GpuClosedLoopBackend::new_with_factory(&UnavailableGpuFactory),
            Err(ScaffoldContractError::NeuralBackendUnavailable)
        ));
        let factory = SoftwareAdapterGpuFactory::default();
        assert!(matches!(
            GpuClosedLoopBackend::new_with_factory(&factory),
            Err(ScaffoldContractError::NeuralBackendUnavailable)
        ));
        assert_eq!(factory.device_request_count(), 0);
        assert_eq!(required_device_features(), wgpu::Features::TIMESTAMP_QUERY);
        assert_eq!(
            validate_required_device_features(wgpu::Features::empty()),
            Err(ScaffoldContractError::GpuTimestampQueryUnavailable)
        );
        assert_eq!(validate_required_device_features(wgpu::Features::TIMESTAMP_QUERY), Ok(()));
        assert_eq!(
            validate_required_gpu_layout_version(GPU_CLOSED_LOOP_LAYOUT_VERSION - 1),
            Err(ScaffoldContractError::GpuLayoutMismatch)
        );
        assert_eq!(requested_backends(None).unwrap(), wgpu::Backends::PRIMARY | wgpu::Backends::SECONDARY);
        assert_eq!(requested_backends(Some("vulkan".into())).unwrap(), wgpu::Backends::VULKAN);
        assert_eq!(requested_backends(Some("dx12".into())).unwrap(), wgpu::Backends::DX12);
        for selection in [None, Some("dxc".into())] {
            assert!(matches!(
                requested_dx12_compiler(wgpu::Backends::DX12, selection),
                Ok(wgpu::Dx12Compiler::DynamicDxc { .. })
            ));
        }
        assert!(requested_dx12_compiler(wgpu::Backends::DX12, Some("fxc".into())).is_err());
        assert!(requested_dx12_compiler(wgpu::Backends::VULKAN, Some("dxc".into())).is_err());
        for invalid in ["", "auto", "cpu", "VULKAN", "dx12,vulkan", " dx12"] {
            assert!(requested_backends(Some(invalid.into())).is_err());
        }
    }
}

