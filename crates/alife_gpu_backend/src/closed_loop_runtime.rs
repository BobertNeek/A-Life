//! GPU device ownership and closed-loop transaction state.
//!
//! The world supplies current perception and unscored candidates. This module
//! owns the one authoritative device, fixed class arenas, generation-checked
//! capabilities, bounded selection readback, and fail-stop transaction state.

#[cfg(feature = "hot-weight-workbench")]
mod hot_weight_workbench;
#[cfg(feature = "hot-weight-workbench")]
pub use hot_weight_workbench::*;
#[cfg(feature = "gpu-tests")]
mod software_training_test;
mod tick;
#[cfg(feature = "training-rollout")]
mod training_capture;
#[cfg(feature = "training-rollout")]
pub use training_capture::GpuTrainingCaptureMetrics;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use alife_core::activity::{PortableThrottleCheckpoint, PORTABLE_THROTTLE_CHECKPOINT_SCHEMA_VERSION};
use alife_core::{
    reject_if, BrainActivityPolicyV1, BrainCapacityClass, BrainClassId, BrainDispatchIdentity, BrainPhenotype,
    BrainWorkReceipt, CanonicalDigestBuilder, CoactivationEvidence, Confidence, ContractError,
    ContractError::{GpuLayoutMismatch, GpuTimestampQueryUnavailable, InvalidSparseProjectionSchema},
    ContractResult, DendriticBranchSet, ExperiencePatch, FinalizedMemoryRecall, GpuPressureSample,
    GpuPressureSampleInput, LearningCommitToken, LearningSequenceGuard, NeuralActionSelection, NeuralReceptorFrame,
    NeuralThrottleDecision, NeuralThrottleLevel, OrganismId, OutcomeCreditPacket, PerceptionBaseDigest,
    PerceptionFrame, PerceptionFrameDigest, PhenotypeHash, SensorProfile, SpeechMotorPayload, Validate,
    BRAIN_ATP_BASAL_DEBIT_Q16, BRAIN_ATP_Q16_MAX, BRAIN_ATP_SLEEP_RECOVERY_Q16, REQUIRED_GPU_FEATURE_MASK,
};
use serde::{Deserialize, Serialize};

use crate::closed_loop_buffers::GpuFixedSlotUpload;
use crate::closed_loop_pipeline::parallel_kernel_compile_allowed;
#[cfg(feature = "training-rollout")]
use crate::GpuSelectorLogitCapture;
use crate::{
    derive_executed_work, AddLifetimeSynapse, GpuActiveBatchEntry, GpuActiveBatchUpload, GpuAdmissionReceipt,
    GpuAllocationEventKind, GpuAllocationEventReceipt, GpuAuthorityReceiptV1, GpuBrainSlot, GpuClosedLoopError,
    GpuClosedLoopKernelSet, GpuClosedLoopPipelines, GpuCompactMapTicket, GpuFastPlasticityBatchEntry,
    GpuFixedClassArenaBuffers, GpuFixedClassArenaPlan, GpuFixedSlotRanges, GpuLearningReceipt,
    GpuLiveTopologyCheckpointV1, GpuMemoryContextDispatchReceipt, GpuMemoryContextUpload, GpuOutcomeCreditRecord,
    GpuPendingEligibilityRecord, GpuPerceptionUpload, GpuPreparedActiveBatch, GpuRuntimeBudget, GpuRuntimeProfile,
    GpuSlotLearningStateRecord, GpuTimestampQueryResources, GpuV11CausalState, GpuV11Checkpoint, GpuV11WorkReceipt,
    GpuValidatedClassBatch, PendingEligibilityDiscardReceipt, PendingEligibilityIdentity, PendingEligibilityReceipt,
    GPU_CLOSED_LOOP_LAYOUT_VERSION,
};

const ERR_UNAVAIL: ContractError = ContractError::NeuralBackendUnavailable;
const ERR_OWN: ContractError = ContractError::BrainOwnershipMismatch;
const ERR_LEARN: ContractError = ContractError::LearningEvidenceMismatch;
const ERR_ACT: ContractError = ContractError::BrainActivitySequenceMismatch;
const ERR_PERC: ContractError = ContractError::InvalidPerceptionFrame;

pub const GPU_HARDWARE_RECEIPT_SCHEMA_VERSION: u16 = 1;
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
    fn try_from_f32_bits(bits: u32) -> ContractResult<Self> {
        let (sign, exp, mantissa) = (bits >> 31, (bits >> 23) & 0xff, bits & 0x7f_ffff);
        bail_if!(sign != 0 || exp == 0xff || (exp == 0 && mantissa == 0), GpuTimestampQueryUnavailable);
        let (significand, binary_exponent) = if exp == 0 {
            (mantissa, -149)
        } else {
            ((1 << 23) | mantissa, i16::try_from(exp).map_err(|_| GpuTimestampQueryUnavailable)? - 150)
        };
        Ok(Self { significand, binary_exponent })
    }

    fn elapsed_ns(self, begin: u64, end: u64) -> ContractResult<u64> {
        let err = GpuTimestampQueryUnavailable;
        let scaled = u128::from(self.delta_ticks(begin, end)?).checked_mul(u128::from(self.significand)).ok_or(err)?;
        let ns = if self.binary_exponent >= 0 {
            scaled.checked_shl(u32::from(self.binary_exponent.unsigned_abs())).ok_or(err)?
        } else {
            let shift = u32::from(self.binary_exponent.unsigned_abs());
            if shift >= u128::BITS {
                1
            } else {
                let rem_mask = (1_u128 << shift) - 1;
                (scaled >> shift).checked_add(u128::from(scaled & rem_mask != 0)).ok_or(err)?
            }
        };
        u64::try_from(ns).map_err(|_| err)
    }

    fn delta_ticks(self, begin: u64, end: u64) -> ContractResult<u64> {
        end.checked_sub(begin).filter(|&t| t != 0).ok_or(GpuTimestampQueryUnavailable)
    }

    fn period_ns_q24(self) -> ContractResult<u64> {
        let err = GpuTimestampQueryUnavailable;
        let exp = i32::from(self.binary_exponent) + 24;
        let scaled = u128::from(self.significand);
        let rounded = if exp >= 0 {
            scaled.checked_shl(exp as u32).ok_or(err)?
        } else {
            let shift = exp.unsigned_abs();
            if shift >= u128::BITS {
                0
            } else {
                scaled.checked_add(1_u128 << (shift - 1)).ok_or(err)? >> shift
            }
        };
        u64::try_from(rounded).ok().filter(|&v| v != 0).ok_or(err)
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
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> ContractResult<Self> {
        validate_required_device_features(device.features())?;
        let period = ExactGpuTimestampPeriod::try_from_f32_bits(queue.get_timestamp_period().to_bits())?;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("closed-loop-runtime-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: GPU_TIMESTAMP_QUERY_COUNT,
        });
        let make_buf = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: GPU_TIMESTAMP_READBACK_BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            query_set,
            resolve_buffer: make_buf(
                "closed-loop-runtime-timestamp-resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readback_buffer: make_buf(
                "closed-loop-runtime-timestamp-readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            period,
        })
    }

    fn read_range(&self) -> ContractResult<(u64, u64)> {
        let err = GpuTimestampQueryUnavailable;
        let mapped = self.readback_buffer.slice(..GPU_TIMESTAMP_READBACK_BYTES).get_mapped_range().map_err(|_| {
            self.readback_buffer.unmap();
            err
        })?;
        let bytes: &[u8] = &mapped;
        let begin = u64::from_le_bytes(bytes[0..8].try_into().map_err(|_| err)?);
        let end = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| err)?);
        drop(mapped);
        self.readback_buffer.unmap();
        Ok((begin, end))
    }

    fn read_delta_and_elapsed_ns(&self) -> ContractResult<(u64, u64)> {
        let (begin, end) = self.read_range()?;
        Ok((self.period.delta_ticks(begin, end)?, self.period.elapsed_ns(begin, end)?))
    }

    fn period_ns_q24(&self) -> ContractResult<u64> {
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

impl GpuActivityRuntimeSnapshot {
    pub fn portable_checkpoint(&self) -> ContractResult<Option<PortableThrottleCheckpoint>> {
        match (self.pressure, self.throttle.as_ref(), self.work.as_ref()) {
            (Some(p), Some(t), Some(w)) => {
                bail_if!(self.next_sequence_cursor != p.sequence_cursor.checked_add(1).unwrap_or(0), ERR_ACT);
                Ok(Some(
                    PortableThrottleCheckpoint {
                        schema_version: PORTABLE_THROTTLE_CHECKPOINT_SCHEMA_VERSION,
                        policy_version: t.policy_version,
                        organism_id_raw: p.organism_id_raw,
                        tick: p.tick,
                        class_id_raw: p.class_id_raw,
                        sequence_cursor: p.sequence_cursor,
                        dispatch_generation: p.dispatch_generation,
                        frame_digest: p.frame_digest,
                        source_dispatch_generation: p.source_dispatch_generation,
                        source_frame_digest: p.source_frame_digest,
                        completed_gpu_time_ns: p.completed_gpu_time_ns,
                        queue_depth: p.queue_depth,
                        logical_heap_pressure_q16: p.logical_heap_pressure_q16,
                        brain_atp_fraction_q16: p.brain_atp_fraction_q16,
                        level: t.level,
                        microsteps: t.microsteps,
                        enabled_route_ids: t.enabled_route_ids.clone(),
                        route_schedule_digest: t.route_schedule_digest,
                        work: w.counters,
                        neural_cost_q24: w.neural_cost_q24,
                        atp_before_q16: w.atp_before_q16,
                        atp_debit_q16: w.atp_debit_q16,
                        atp_after_q16: w.atp_after_q16,
                        policy_digest: t.policy_digest,
                        portable_digest: [0; 4],
                    }
                    .seal()?,
                ))
            }
            (None, None, None) if self.next_sequence_cursor == 1 => Ok(None),
            _ => Err(ERR_ACT),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuActivityRestoreInput {
    pub next_sequence_cursor: u64,
    pub checkpoint_tick: u64,
    pub next_completed_gpu_time_ns: u64,
    pub brain_atp_q16: u32,
    pub last_world_atp_tick: Option<u64>,
    pub record: Option<PortableThrottleCheckpoint>,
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
    ) -> ContractResult<Self> {
        frame.validate()?;
        Self::try_new_runtime(handle, frame, memory_upload)
    }

    pub fn try_new_runtime(
        handle: GpuBrainHandle,
        frame: &'a PerceptionFrame,
        memory_upload: &'a GpuMemoryContextUpload,
    ) -> ContractResult<Self> {
        bail_if!(
            handle.organism_id != frame.organism_id()
                || memory_upload.header.class_id != u32::from(handle.class_id.raw())
                || memory_upload.header.slot != handle.slot
                || memory_upload.header.slot_generation != handle.generation
                || memory_upload.header.tick() != frame.tick().raw()
                || memory_upload.base_frame_digest != frame.base_digest()
                || memory_upload.context_digest != frame.context().canonical_digest()
                || memory_upload.final_frame_digest != frame.frame_digest()
                || memory_upload.neural_receptor_effects.is_none(),
            ERR_PERC
        );
        Ok(Self { handle, frame, memory_upload })
    }
}

#[derive(Debug)]
pub struct GpuClosedLoopMemoryBatchInput<'a> {
    members: Vec<GpuClosedLoopMemoryTickInput<'a>>,
}

impl<'a> GpuClosedLoopMemoryBatchInput<'a> {
    pub fn try_new(members: Vec<GpuClosedLoopMemoryTickInput<'a>>) -> ContractResult<Self> {
        bail_if!(members.is_empty(), ERR_PERC);
        Ok(Self { members })
    }
}

#[derive(Clone, Copy)]
struct GpuRuntimeTickInput<'a> {
    handle: GpuBrainHandle,
    frame: &'a PerceptionFrame,
    memory_upload: Option<&'a GpuMemoryContextUpload>,
}

fn take_atomic_nonzero(allocator: &AtomicU64) -> crate::GpuResult<NonZeroU64> {
    let value = allocator
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| current.checked_add(1))
        .map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
    NonZeroU64::new(value).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}

fn canonical_driver_digest(driver: &str, driver_info: &str) -> [u64; 4] {
    let mut d = CanonicalDigestBuilder::new(GPU_DRIVER_DIGEST_DOMAIN);
    d.write_sequence_len(2);
    d.write_utf8(driver);
    d.write_utf8(driver_info);
    d.finish256()
}

fn canonical_feature_digest(requested: wgpu::Features, enabled: wgpu::Features) -> [u64; 4] {
    let (r, e) = (requested.bits().0, enabled.bits().0);
    let mut d = CanonicalDigestBuilder::new(GPU_FEATURE_DIGEST_DOMAIN);
    d.write_sequence_len(4);
    for word in [r[0], r[1], e[0], e[1]] {
        d.write_u64(word);
    }
    d.finish256()
}

trait LimitU64 {
    fn to_u64(self) -> u64;
}
impl LimitU64 for u32 {
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
}
impl LimitU64 for u64 {
    fn to_u64(self) -> u64 {
        self
    }
}

fn canonical_limit_words(l: &wgpu::Limits) -> [u64; 57] {
    macro_rules! lim {
        ($($f:ident),+ $(,)?) => { [$(LimitU64::to_u64(l.$f)),+] };
    }
    lim!(
        max_texture_dimension_1d,
        max_texture_dimension_2d,
        max_texture_dimension_3d,
        max_texture_array_layers,
        max_bind_groups,
        max_bind_groups_plus_vertex_buffers,
        max_bindings_per_bind_group,
        max_dynamic_uniform_buffers_per_pipeline_layout,
        max_dynamic_storage_buffers_per_pipeline_layout,
        max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage,
        max_binding_array_elements_per_shader_stage,
        max_binding_array_acceleration_structure_elements_per_shader_stage,
        max_binding_array_sampler_elements_per_shader_stage,
        max_uniform_buffer_binding_size,
        max_storage_buffer_binding_size,
        max_vertex_buffers,
        max_buffer_size,
        max_vertex_attributes,
        max_vertex_buffer_array_stride,
        max_inter_stage_shader_variables,
        min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment,
        max_color_attachments,
        max_color_attachment_bytes_per_sample,
        max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x,
        max_compute_workgroup_size_y,
        max_compute_workgroup_size_z,
        max_compute_workgroups_per_dimension,
        max_immediate_size,
        max_non_sampler_bindings,
        max_task_workgroup_total_count,
        max_task_workgroups_per_dimension,
        max_mesh_workgroup_total_count,
        max_mesh_workgroups_per_dimension,
        max_task_invocations_per_workgroup,
        max_task_invocations_per_dimension,
        max_mesh_invocations_per_workgroup,
        max_mesh_invocations_per_dimension,
        max_task_payload_size,
        max_mesh_output_vertices,
        max_mesh_output_primitives,
        max_mesh_output_layers,
        max_mesh_multiview_view_count,
        max_blas_primitive_count,
        max_blas_geometry_count,
        max_tlas_instance_count,
        max_acceleration_structures_per_shader_stage,
        max_buffers_and_acceleration_structures_per_shader_stage,
        max_multiview_view_count,
        max_ray_dispatch_count,
        max_ray_recursion_depth
    )
}

fn canonical_limits_digest(limits: &wgpu::Limits) -> [u64; 4] {
    let words = canonical_limit_words(limits);
    let mut d = CanonicalDigestBuilder::new(GPU_LIMITS_DIGEST_DOMAIN);
    d.write_sequence_len(words.len());
    for word in words {
        d.write_u64(word);
    }
    d.finish256()
}

pub(crate) fn validate_required_gpu_layout_version(version: u32) -> ContractResult<()> {
    reject_if(version != GPU_CLOSED_LOOP_LAYOUT_VERSION, GpuLayoutMismatch)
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

fn backend_slug(backend: wgpu::Backend) -> ContractResult<&'static str> {
    match backend {
        wgpu::Backend::Vulkan => Ok("vulkan"),
        wgpu::Backend::Metal => Ok("metal"),
        wgpu::Backend::Dx12 => Ok("dx12"),
        wgpu::Backend::Gl => Ok("gl"),
        wgpu::Backend::BrowserWebGpu => Ok("webgpu"),
        wgpu::Backend::Noop => Err(ContractError::NeuralBackendUnavailable),
    }
}

fn build_hardware_receipt(
    info: &wgpu::AdapterInfo,
    requested_features: wgpu::Features,
    enabled_features: wgpu::Features,
    enabled_limits: &wgpu::Limits,
) -> ContractResult<GpuHardwareReceipt> {
    let generation =
        take_atomic_nonzero(&NEXT_HARDWARE_RECEIPT_GENERATION).map_err(|_| ContractError::NeuralBackendUnavailable)?;
    hardware_receipt_for_generation(info, requested_features, enabled_features, enabled_limits, generation.get())
}

fn hardware_receipt_for_generation(
    info: &wgpu::AdapterInfo,
    requested_features: wgpu::Features,
    enabled_features: wgpu::Features,
    enabled_limits: &wgpu::Limits,
    generation: u64,
) -> ContractResult<GpuHardwareReceipt> {
    bail_if!(!BACKEND_VERSION.is_ascii() || BACKEND_VERSION.len() > 64, ERR_UNAVAIL);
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

fn is_supported_hardware_adapter(adapter: &wgpu::Adapter, required_limits: &wgpu::Limits) -> bool {
    let info = adapter.get_info();
    info.device_type != wgpu::DeviceType::Cpu
        && info.backend != wgpu::Backend::Noop
        && backend_slug(info.backend).is_ok()
        && required_limits.check_limits(&adapter.limits())
}

struct WgpuDeviceFactory;

fn requested_backends(value: Option<std::ffi::OsString>) -> ContractResult<wgpu::Backends> {
    match value.as_deref() {
        None => Ok(wgpu::Backends::PRIMARY | wgpu::Backends::SECONDARY),
        Some(v) if v == "vulkan" => Ok(wgpu::Backends::VULKAN),
        Some(v) if v == "dx12" => Ok(wgpu::Backends::DX12),
        Some(_) => Err(ERR_UNAVAIL),
    }
}

fn requested_dx12_compiler(
    backends: wgpu::Backends,
    value: Option<std::ffi::OsString>,
) -> ContractResult<wgpu::Dx12Compiler> {
    bail_if!(value.is_some_and(|v| v != "dxc" || backends != wgpu::Backends::DX12), ERR_UNAVAIL);
    if !backends.contains(wgpu::Backends::DX12) {
        return Ok(wgpu::Dx12Compiler::default());
    }
    #[cfg(windows)]
    if let Some(compiler) = crate::installed_dx12_compiler() {
        return Ok(compiler);
    }
    Ok(wgpu::Dx12Compiler::default_dynamic_dxc())
}

impl WgpuDeviceFactory {
    fn request_adapters(&self) -> ContractResult<Vec<wgpu::Adapter>> {
        let backends = requested_backends(std::env::var_os("ALIFE_GPU_BACKEND"))?;
        let compiler = requested_dx12_compiler(backends, std::env::var_os("ALIFE_GPU_DX12_COMPILER"))?;
        pollster::block_on(async {
            let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
            descriptor.backends = backends;
            descriptor.backend_options.dx12.shader_compiler = compiler;
            let instance = wgpu::Instance::new(descriptor);
            let required_limits = required_device_limits();
            let mut adapters: Vec<_> = instance
                .enumerate_adapters(backends)
                .await
                .into_iter()
                .filter(|a| {
                    backends.contains(wgpu::Backends::from(a.get_info().backend))
                        && is_supported_hardware_adapter(a, &required_limits)
                })
                .collect();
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
                    info.device_pci_bus_id,
                    info.name,
                    info.driver,
                    info.driver_info,
                )
            });
            bail_if!(adapters.is_empty(), ERR_UNAVAIL);
            Ok(adapters)
        })
    }

    fn request_device(
        &self,
        adapter: &wgpu::Adapter,
        descriptor: &wgpu::DeviceDescriptor<'_>,
    ) -> ContractResult<(wgpu::Device, wgpu::Queue)> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentLearningBanks {
    pub(crate) active_weight_bank: u8,
    pub(crate) active_weight_generation: u64,
    pub(crate) active_eligibility_bank: u8,
    pub(crate) active_eligibility_generation: u64,
    pub(crate) inactive_eligibility_generation: u64,
    pub(crate) replay_journal_generation: u64,
    pub(crate) replay_journal_cursor: u32,
    pub(crate) replay_journal_event_count: u32,
    pub(crate) transaction_generation: u64,
}

impl ResidentLearningBanks {
    pub(crate) const FRESH: Self = Self {
        active_weight_bank: 0,
        active_weight_generation: 1,
        active_eligibility_bank: 0,
        active_eligibility_generation: 1,
        inactive_eligibility_generation: 0,
        replay_journal_generation: 1,
        replay_journal_cursor: 0,
        replay_journal_event_count: 0,
        transaction_generation: 1,
    };

    pub(crate) fn matches_record(self, s: &GpuSlotLearningStateRecord) -> bool {
        use crate::join_u64;
        (
            s.active_weight_bank,
            join_u64(s.active_weight_generation_lo, s.active_weight_generation_hi),
            s.active_eligibility_bank,
            join_u64(s.active_eligibility_generation_lo, s.active_eligibility_generation_hi),
            join_u64(s.inactive_eligibility_generation_lo, s.inactive_eligibility_generation_hi),
            join_u64(s.replay_generation_lo, s.replay_generation_hi),
            s.replay_cursor,
            s.replay_event_count,
            join_u64(s.transaction_generation_lo, s.transaction_generation_hi),
        ) == (
            u32::from(self.active_weight_bank),
            self.active_weight_generation,
            u32::from(self.active_eligibility_bank),
            self.active_eligibility_generation,
            self.inactive_eligibility_generation,
            self.replay_journal_generation,
            self.replay_journal_cursor,
            self.replay_journal_event_count,
            self.transaction_generation,
        )
    }

    pub(crate) fn write_to_record(self, s: &mut GpuSlotLearningStateRecord) {
        use crate::split_u64;
        s.active_weight_bank = u32::from(self.active_weight_bank);
        s.active_eligibility_bank = u32::from(self.active_eligibility_bank);
        [s.active_weight_generation_lo, s.active_weight_generation_hi] = split_u64(self.active_weight_generation);
        [s.active_eligibility_generation_lo, s.active_eligibility_generation_hi] =
            split_u64(self.active_eligibility_generation);
        [s.inactive_eligibility_generation_lo, s.inactive_eligibility_generation_hi] =
            split_u64(self.inactive_eligibility_generation);
        [s.replay_generation_lo, s.replay_generation_hi] = split_u64(self.replay_journal_generation);
        s.replay_cursor = self.replay_journal_cursor;
        s.replay_event_count = self.replay_journal_event_count;
        [s.transaction_generation_lo, s.transaction_generation_hi] = split_u64(self.transaction_generation);
    }

    pub(crate) fn from_parts(p: &crate::GpuBrainCheckpointParts) -> Self {
        Self {
            active_weight_bank: p.active_weight_bank,
            active_weight_generation: p.active_weight_generation,
            active_eligibility_bank: p.active_eligibility_bank,
            active_eligibility_generation: p.active_eligibility_generation,
            inactive_eligibility_generation: p.inactive_eligibility_generation,
            replay_journal_generation: p.replay_journal_generation,
            replay_journal_cursor: p.replay_journal_cursor,
            replay_journal_event_count: p.replay_journal_event_count,
            transaction_generation: p.learning_transaction_generation,
        }
    }

    pub(crate) fn from_capture_identity(id: &crate::GpuExactPopulationCaptureIdentityV1) -> Self {
        Self {
            active_weight_bank: id.active_weight_bank,
            active_weight_generation: id.active_weight_generation,
            active_eligibility_bank: id.active_eligibility_bank,
            active_eligibility_generation: id.active_eligibility_generation,
            inactive_eligibility_generation: id.inactive_eligibility_generation,
            replay_journal_generation: id.replay_journal_generation,
            replay_journal_cursor: id.replay_journal_cursor,
            replay_journal_event_count: id.replay_journal_event_count,
            transaction_generation: id.transaction_generation,
        }
    }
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
    pub(crate) banks: ResidentLearningBanks,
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
            banks: ResidentLearningBanks::FRESH,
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
        self.last_activity
            .as_ref()
            .map_or((0, [0; 4]), |a| (a.throttle.pressure.dispatch_generation, a.throttle.pressure.frame_digest))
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
    if cache.as_ref().is_none_or(|c| c.handle != handle || c.phenotype.as_ref() != phenotype) {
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
    banks: ResidentLearningBanks,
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
    ) -> crate::GpuResult<Self> {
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
        self.slots.get(handle.slot as usize).and_then(Option::as_ref).is_some_and(|r| {
            r.brain_slot.record().slot_generation == handle.generation
                && r.ownership.organism_id == handle.organism_id
                && r.ownership.phenotype_hash == handle.phenotype_hash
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

    pub(crate) fn bucket_for_handle(&self, handle: GpuBrainHandle) -> ContractResult<&ClassBucketRuntime> {
        self.bucket_index_for_handle(handle).and_then(|i| self.chunks.get(i)).ok_or(ERR_OWN)
    }

    pub(crate) fn bucket_for_handle_mut(&mut self, handle: GpuBrainHandle) -> ContractResult<&mut ClassBucketRuntime> {
        let i = self.bucket_index_for_handle(handle).ok_or(ERR_OWN)?;
        self.chunks.get_mut(i).ok_or(ERR_OWN)
    }

    pub(crate) fn resident(&self, handle: GpuBrainHandle) -> ContractResult<&ResidentBrainSlot> {
        self.bucket_for_handle(handle)?.slots.get(handle.slot as usize).and_then(Option::as_ref).ok_or(ERR_OWN)
    }

    pub(crate) fn resident_mut(&mut self, handle: GpuBrainHandle) -> ContractResult<&mut ResidentBrainSlot> {
        self.bucket_for_handle_mut(handle)?.slots.get_mut(handle.slot as usize).and_then(Option::as_mut).ok_or(ERR_OWN)
    }

    fn reusable_slot(&self, class_raw: u16, watermarks: &BTreeMap<(u16, u32), u32>) -> Option<(usize, u32, u32)> {
        self.chunks.iter().enumerate().find_map(|(chunk_index, bucket)| {
            let slot = *bucket.free_slots.last()?;
            let generation = watermarks.get(&(class_raw, slot)).copied().unwrap_or(0).checked_add(1)?;
            Some((chunk_index, slot, generation))
        })
    }
}

pub(crate) fn init_chunk_watermarks(
    class_raw: u16,
    slot_capacity: u32,
    watermarks: &BTreeMap<(u16, u32), u32>,
) -> ContractResult<(Vec<u32>, BTreeSet<u32>, Vec<u32>)> {
    let slot_count = usize::try_from(slot_capacity).map_err(|_| ERR_UNAVAIL)?;
    let mut free_slots: Vec<u32> = (0..slot_capacity).rev().collect();
    let mut generations = vec![0; slot_count];
    let mut retired = BTreeSet::new();
    for s in 0..slot_capacity {
        if let Some(&prev) = watermarks.get(&(class_raw, s)) {
            generations[s as usize] = prev;
            if prev == u32::MAX {
                retired.insert(s);
                free_slots.retain(|&f| f != s);
            }
        }
    }
    Ok((generations, retired, free_slots))
}

pub(crate) fn validate_phenotype_for_insert(
    phenotype: &BrainPhenotype,
    budget: &GpuRuntimeBudget,
) -> ContractResult<BrainCapacityClass> {
    let capacity = capacity_for_promoted_class(phenotype.brain_class_id())?;
    validate_required_gpu_layout_version(u32::from(capacity.execution().gpu_layout_version()))?;
    phenotype.validate_against(&capacity).map_err(|_| GpuLayoutMismatch)?;
    budget.validate_for(capacity.execution())?;
    crate::GpuClassBucketPlan::validate_adapter(phenotype, budget).map_err(map_gpu_contract_error)?;
    Ok(capacity)
}

pub(crate) fn single_slot_commit_bytes(capacity: BrainCapacityClass, budget: &GpuRuntimeBudget) -> ContractResult<u64> {
    Ok(GpuFixedClassArenaPlan::new(capacity, 1, budget.physical_allocation_ceiling_bytes)
        .map_err(map_gpu_contract_error)?
        .slot_allocation_receipt()
        .map_err(map_gpu_contract_error)?
        .logical_slot_commit_bytes)
}

struct PreparedClassDispatch {
    class_id: u16,
    chunk_index: usize,
    original_indices: Vec<usize>,
    prepared: Option<GpuPreparedActiveBatch>,
    batch: Option<GpuActiveBatchUpload>,
    recorded: bool,
    map_ticket: Option<GpuCompactMapTicket>,
    #[cfg(feature = "training-rollout")]
    selector_readback: Option<wgpu::Buffer>,
    #[cfg(feature = "training-rollout")]
    selector_map_ticket: Option<GpuCompactMapTicket>,
    #[cfg(feature = "training-rollout")]
    selector_captures: Option<Vec<GpuSelectorLogitCapture>>,
    validated: Option<GpuValidatedClassBatch>,
}

pub(crate) fn capacity_for_promoted_class(class_id: BrainClassId) -> ContractResult<BrainCapacityClass> {
    BrainCapacityClass::production_for_id(class_id)
}

pub(crate) fn capacity_for_gpu_class(class_id: BrainClassId) -> ContractResult<BrainCapacityClass> {
    BrainCapacityClass::production_for_id(class_id)
}

fn pack_outcome_joint_selection(
    credit: &mut GpuOutcomeCreditRecord,
    identity: &PendingEligibilityIdentity,
    patch: &ExperiencePatch,
) -> ContractResult<()> {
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
) -> ContractResult<Option<ResidentActivity>> {
    bail_if!(
        input.brain_atp_q16 > BRAIN_ATP_Q16_MAX
            || input.last_world_atp_tick.is_some_and(|tick| tick > input.checkpoint_tick),
        ERR_ACT
    );
    match &input.record {
        Some(record) => {
            let record_policy =
                BrainActivityPolicyV1::for_version_and_digest(record.policy_version, record.policy_digest)?;
            bail_if!(
                record_policy.policy_version > policy.policy_version
                    || record.organism_id_raw != organism_id.raw()
                    || record.class_id_raw != class_id.raw()
                    || record.tick > input.checkpoint_tick
                    || input.next_sequence_cursor != record.sequence_cursor.checked_add(1).unwrap_or(0)
                    || record.brain_atp_fraction_q16 > BRAIN_ATP_Q16_MAX,
                ERR_ACT
            );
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
            bail_if!(
                (throttle.level, throttle.microsteps, &throttle.enabled_route_ids, throttle.route_schedule_digest)
                    != (record.level, record.microsteps, &record.enabled_route_ids, record.route_schedule_digest),
                ERR_ACT
            );
            let work = BrainWorkReceipt::try_new(&record_policy, &throttle, record.work, record.atp_before_q16)?;
            bail_if!(
                (work.neural_cost_q24, work.atp_debit_q16, work.atp_after_q16)
                    != (record.neural_cost_q24, record.atp_debit_q16, record.atp_after_q16),
                ERR_ACT
            );
            Ok(Some(ResidentActivity { throttle, work }))
        }
        None if input.next_sequence_cursor == 1 && input.next_completed_gpu_time_ns == 0 => Ok(None),
        None => Err(ERR_ACT),
    }
}

pub fn validate_activity_restore_device_free(
    policy: &BrainActivityPolicyV1,
    organism_id: OrganismId,
    class_id: BrainClassId,
    phenotype: &BrainPhenotype,
    input: &GpuActivityRestoreInput,
) -> ContractResult<()> {
    prepare_activity_restore(policy, organism_id, class_id, 0, 1, phenotype, input).map(|_| ())
}

fn live_pressure_sample(
    policy: &BrainActivityPolicyV1,
    identity: BrainDispatchIdentity,
    resident: &ResidentBrainSlot,
    admission: &GpuAdmissionReceipt,
    runtime_budget: &GpuRuntimeBudget,
    #[cfg(feature = "hot-weight-workbench")] control: Option<WorkbenchPressureControl>,
) -> ContractResult<GpuPressureSample> {
    let input = GpuPressureSampleInput {
        identity,
        source_dispatch_generation: resident.last_activity_source().0,
        source_frame_digest: resident.last_activity_source().1,
        completed_gpu_time_ns: resident.last_completed_gpu_time_ns,
        queue_depth: 0,
        logical_heap_used: admission.logical_committed_bytes,
        logical_heap_capacity: runtime_budget.logical_neural_heap_budget_bytes,
        brain_atp_remaining_q16: resident.brain_atp_q16,
        brain_atp_capacity_q16: BRAIN_ATP_Q16_MAX,
    };
    #[cfg(feature = "hot-weight-workbench")]
    let input = match control {
        Some(c) => GpuPressureSampleInput {
            completed_gpu_time_ns: c.completed_gpu_time_ns,
            queue_depth: 0,
            logical_heap_used: c.logical_heap_used_bytes,
            logical_heap_capacity: c.logical_heap_capacity_bytes,
            ..input
        },
        None => input,
    };
    GpuPressureSample::try_new(policy, input)
}

pub(crate) fn map_gpu_contract_error(error: GpuClosedLoopError) -> ContractError {
    match error {
        GpuClosedLoopError::LayoutMismatch => GpuLayoutMismatch,
        GpuClosedLoopError::StaleOrForeignHandle => ContractError::BrainOwnershipMismatch,
        GpuClosedLoopError::MalformedUpload
        | GpuClosedLoopError::NonFinitePayload
        | GpuClosedLoopError::InvalidOffsetDomain => ContractError::InvalidPerceptionFrame,
        GpuClosedLoopError::CapacityExceeded
        | GpuClosedLoopError::ArithmeticOverflow
        | GpuClosedLoopError::SubmissionFailed => ContractError::NeuralBackendUnavailable,
    }
}

fn compile_v11_slot_upload(
    plan: &GpuFixedClassArenaPlan,
    slot: &GpuBrainSlot,
    phenotype: &BrainPhenotype,
    state: &GpuV11CausalState,
) -> crate::GpuResult<GpuFixedSlotUpload> {
    apply_v11_state(plan.prepare_slot_upload(slot.record().slot, slot.record().slot_generation, phenotype)?, state)
}

pub(crate) fn apply_v11_state(
    mut upload: GpuFixedSlotUpload,
    state: &GpuV11CausalState,
) -> crate::GpuResult<GpuFixedSlotUpload> {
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
    pub fn recompile_for_phenotype(phenotype: &BrainPhenotype, checkpoint: GpuV11Checkpoint) -> ContractResult<Self> {
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        phenotype.validate_against(&capacity)?;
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
#[derive(Clone, Default)]
pub struct GpuComputePriorityGate {
    active: Arc<AtomicBool>,
    wait: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    starvation_cooldown: Arc<AtomicU8>,
    consecutive_slow_submits: Arc<AtomicU8>,
}

const COMPUTE_PRIORITY_MIN_BATCH_ROWS: usize = 16;
const COMPUTE_LARGE_BATCH_STARVATION_THRESHOLD: Duration = Duration::from_millis(14);
const COMPUTE_LARGE_BATCH_COOLDOWN_SUBMITS: u8 = 8;
const COMPUTE_SMALL_BATCH_SOFT_STARVATION_THRESHOLD: Duration = Duration::from_millis(24);
const COMPUTE_SMALL_BATCH_HARD_STARVATION_THRESHOLD: Duration = Duration::from_millis(32);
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
        if let Ok(mut active) = self.wait.0.lock() {
            *active = true;
        }
        self.active.store(true, Ordering::Release);
        GpuComputePriorityGuard { gate: self }
    }

    pub(crate) fn enter_for_batch(&self, batch_rows: usize) -> Option<GpuComputePriorityGuard<'_>> {
        (batch_rows >= COMPUTE_PRIORITY_MIN_BATCH_ROWS || self.starvation_cooldown.load(Ordering::Relaxed) > 0)
            .then(|| self.enter())
    }

    pub(crate) fn observe_submit_elapsed(&self, batch_rows: usize, elapsed: Duration, reset_streak_on_fast: bool) {
        let dec_cooldown = || {
            let cur = self.starvation_cooldown.load(Ordering::Relaxed);
            if cur > 0 {
                self.starvation_cooldown.store(cur - 1, Ordering::Relaxed);
            }
        };
        if batch_rows >= COMPUTE_PRIORITY_MIN_BATCH_ROWS {
            self.consecutive_slow_submits.store(0, Ordering::Relaxed);
            if elapsed >= COMPUTE_LARGE_BATCH_STARVATION_THRESHOLD {
                self.starvation_cooldown.store(COMPUTE_LARGE_BATCH_COOLDOWN_SUBMITS, Ordering::Relaxed);
            } else {
                dec_cooldown();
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
            dec_cooldown();
        }
    }

    pub fn yield_if_compute_active(&self, max_wait: Duration) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let deadline = Instant::now() + max_wait;
        let (lock, cv) = &*self.wait;
        let Ok(mut active) = lock.lock() else { return };
        while *active {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let Ok((next, _)) = cv.wait_timeout(active, deadline.saturating_duration_since(now)) else { break };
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

impl GpuClosedLoopBackend {
    pub(crate) fn require_production(&self) -> ContractResult<()> {
        #[cfg(feature = "hot-weight-workbench")]
        bail_if!(self.workbench.is_some(), ERR_OWN);
        Ok(())
    }

    pub(crate) fn resident(&self, handle: GpuBrainHandle) -> ContractResult<&ResidentBrainSlot> {
        self.class_buckets.get(&handle.class_id.raw()).ok_or(ERR_OWN)?.resident(handle)
    }

    pub(crate) fn resident_mut(&mut self, handle: GpuBrainHandle) -> ContractResult<&mut ResidentBrainSlot> {
        self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ERR_OWN)?.resident_mut(handle)
    }

    pub(crate) fn bucket(&self, class_id: u16, chunk_index: usize) -> Option<&ClassBucketRuntime> {
        self.class_buckets.get(&class_id).and_then(|pool| pool.chunks.get(chunk_index))
    }

    pub(crate) fn bucket_mut(&mut self, class_id: u16, chunk_index: usize) -> Option<&mut ClassBucketRuntime> {
        self.class_buckets.get_mut(&class_id).and_then(|pool| pool.chunks.get_mut(chunk_index))
    }

    pub(crate) fn bucket_for_handle(&self, handle: GpuBrainHandle) -> ContractResult<&ClassBucketRuntime> {
        self.class_buckets.get(&handle.class_id.raw()).ok_or(ERR_OWN)?.bucket_for_handle(handle)
    }

    pub(crate) fn bucket_for_handle_mut(&mut self, handle: GpuBrainHandle) -> ContractResult<&mut ClassBucketRuntime> {
        self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ERR_OWN)?.bucket_for_handle_mut(handle)
    }

    pub fn new_required(profile: GpuRuntimeProfile) -> ContractResult<Self> {
        profile.validate_contract()?;
        Self::from_required_gpu(acquire_required_gpu()?, profile)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn new_test_session() -> ContractResult<Self> {
        static TEMPLATE: std::sync::Mutex<Option<GpuClosedLoopBackend>> = std::sync::Mutex::new(None);
        let mut template = TEMPLATE.lock().map_err(|_| ERR_UNAVAIL)?;
        if template.is_none() {
            *template = Some(Self::new_required(GpuRuntimeProfile::production_v1())?);
        }
        template.as_ref().expect("initialized GPU fixture").new_staging_like_live()
    }

    fn from_required_gpu(required: RequiredGpuDevice, profile: GpuRuntimeProfile) -> ContractResult<Self> {
        Self::empty_on_device(required, profile, None)
    }

    fn empty_on_device(
        required: RequiredGpuDevice,
        profile: GpuRuntimeProfile,
        live: Option<&Self>,
    ) -> ContractResult<Self> {
        let backend_instance_id = take_atomic_nonzero(&NEXT_BACKEND_INSTANCE_ID).map_err(|_| ERR_UNAVAIL)?;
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
            priority_gate: live.map_or_else(GpuComputePriorityGate::default, |b| b.priority_gate.clone()),
            backend_instance_id,
            hardware: required.hardware,
            adapter: required.adapter,
            device: required.device,
            queue: required.queue,
            timestamp_resources,
            plasticity_timestamp_resources,
            device_lost: required.lost,
            kernels,
            state: GpuBackendState::Ready,
            runtime_profile: profile,
            #[cfg(feature = "gpu-tests")]
            offline_software_training_test: false,
            #[cfg(feature = "gpu-tests")]
            offline_software_runtime_test: live.is_some_and(|b| b.offline_software_runtime_test),
            runtime_budget,
            activity_policy,
            admission: GpuAdmissionReceipt::empty(runtime_budget),
            class_buckets: BTreeMap::new(),
            slot_generation_watermarks: BTreeMap::new(),
            organisms: BTreeMap::new(),
            next_dispatch_generation: 1,
            force_device_lost_after_submit: false,
            #[cfg(feature = "gpu-tests")]
            forced_learning_rejections_remaining: 0,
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
            next_sleep_job_id: 1,
            restored_sleep_submissions: BTreeMap::new(),
            sleep_jobs: BTreeMap::new(),
            committed_sleep: BTreeMap::new(),
            #[cfg(feature = "training-rollout")]
            training_capture_metrics: GpuTrainingCaptureMetrics::default(),
            #[cfg(feature = "training-rollout")]
            training_structural_cache: BTreeMap::new(),
        })
    }

    pub fn ensure_live_device_ready(&self) -> ContractResult<()> {
        self.require_production()?;
        #[cfg(feature = "gpu-tests")]
        bail_if!(self.offline_software_training_test, ERR_UNAVAIL);
        reject_if(
            !matches!(self.state, GpuBackendState::Ready) || self.device_lost.load(Ordering::Acquire),
            ERR_UNAVAIL,
        )
    }

    pub fn new_staging_like_live(&self) -> ContractResult<Self> {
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
    alife_core::ref_getters! {
        runtime_profile: &GpuRuntimeProfile,
        runtime_budget: &GpuRuntimeBudget,
        activity_policy: &BrainActivityPolicyV1,
    }
    pub const fn admission_receipt(&self) -> &GpuAdmissionReceipt {
        &self.admission
    }
    pub const fn state(&self) -> &GpuBackendState {
        &self.state
    }
    alife_core::copy_getters! {
        completed_dispatch_count: u64,
        perception_upload_count: u64,
        completed_selection_count: u64,
    }
    pub fn take_completed_neural_timing_sample(&mut self) -> Option<GpuNeuralTimingSample> {
        self.completed_neural_timing.take()
    }
    alife_core::copy_getters! { inference_submit_wall_ns: u64, learning_submit_wall_ns: u64 }
    pub fn mutable_slot_readback_metrics(&self) -> GpuMutableSlotReadbackMetrics {
        self.mutable_slot_readback_counters.snapshot()
    }

    #[cfg(feature = "hot-shaders")]
    pub fn reload_shaders_from_disk_if_changed(&mut self) -> ContractResult<bool> {
        self.apply_hot_shader_reload(self.kernels.reload_shaders_from_disk_if_changed(&self.device))
    }

    #[cfg(feature = "hot-shaders")]
    pub fn reload_shaders_from_dir_if_changed(&mut self, dir: &std::path::Path) -> ContractResult<bool> {
        self.apply_hot_shader_reload(self.kernels.reload_shaders_from_dir_if_changed(&self.device, dir))
    }

    #[cfg(feature = "hot-shaders")]
    fn apply_hot_shader_reload(
        &mut self,
        reloaded: Result<Option<Arc<GpuClosedLoopKernelSet>>, GpuClosedLoopError>,
    ) -> ContractResult<bool> {
        bail_if!(
            !matches!(self.state, GpuBackendState::Ready) || self.device_lost.load(Ordering::Acquire),
            ERR_UNAVAIL
        );
        let Some(kernels) = reloaded.map_err(map_gpu_contract_error)? else { return Ok(false) };
        self.kernels = kernels;
        for pool in self.class_buckets.values_mut() {
            for bucket in &mut pool.chunks {
                bucket.pipelines.replace_kernels(Arc::clone(&self.kernels));
            }
        }
        Ok(true)
    }

    pub fn install_recorded_pressure_replay(&mut self, samples: Vec<GpuPressureSample>) -> ContractResult<()> {
        self.require_production()?;
        bail_if!(samples.is_empty() || !self.recorded_pressure_replay.is_empty(), ERR_ACT);
        for sample in &samples {
            sample.validate_for(&self.activity_policy)?;
        }
        self.recorded_pressure_replay = samples.into();
        Ok(())
    }

    pub fn brain_atp_q16(&self, handle: GpuBrainHandle) -> ContractResult<u32> {
        self.validate_handle_backend(handle)?;
        Ok(self.resident(handle)?.brain_atp_q16)
    }

    pub fn next_bounded_activity_is_affordable(&mut self, handle: GpuBrainHandle) -> ContractResult<bool> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let dispatch_generation = NonZeroU64::new(self.next_dispatch_generation).ok_or(ERR_UNAVAIL)?;
        let resident = self.resident(handle)?;
        let frame_digest = resident.phenotype.phenotype_hash().0;
        bail_if!(frame_digest == [0; 4], ERR_ACT);
        let identity = BrainDispatchIdentity {
            organism_id_raw: handle.organism_id.raw(),
            tick: resident.last_world_atp_tick.ok_or(ERR_ACT)?,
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
        Ok(resident.brain_atp_q16 >= self.activity_policy.cost.q24_to_atp_q16_round_half_up(cost_q24)?)
    }

    pub fn v11_work(&self, handle: GpuBrainHandle) -> ContractResult<GpuV11WorkReceipt> {
        self.validate_handle_backend(handle)?;
        Ok(self.resident(handle)?.v11.last_work())
    }

    fn compile_resident_upload(
        &self,
        handle: GpuBrainHandle,
    ) -> ContractResult<(&ClassBucketRuntime, &ResidentBrainSlot, GpuFixedSlotUpload)> {
        self.validate_handle_backend(handle)?;
        let pool = self.class_buckets.get(&handle.class_id.raw()).ok_or(ERR_OWN)?;
        let resident = pool.resident(handle)?;
        let bucket = pool.bucket_for_handle(handle)?;
        let upload = compile_v11_slot_upload(&bucket.plan, &resident.brain_slot, &resident.phenotype, &resident.v11)
            .map_err(map_gpu_contract_error)?;
        Ok((bucket, resident, upload))
    }

    #[cfg(feature = "gpu-tests")]
    pub fn read_v11_mutable_state_for_test(
        &mut self,
        handle: GpuBrainHandle,
        decoder_local: u32,
        neuron: u32,
    ) -> ContractResult<crate::GpuV11MutableStateProbe> {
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
    ) -> ContractResult<()> {
        self.require_production()?;
        let (bucket, _, upload) = self.compile_resident_upload(handle)?;
        bucket
            .buffers
            .seed_v11_mutable_probe(&self.queue, &upload, decoder_local, neuron, probe)
            .map_err(map_gpu_contract_error)
    }

    pub fn apply_v11_sleep_structural_phase(
        &mut self,
        handle: GpuBrainHandle,
        evidence: &alife_core::sleep::SleepReplayEvidence,
    ) -> ContractResult<()> {
        self.apply_v11_sleep_structural_phase_with_reserve_scope(handle, evidence, false)
    }

    pub fn apply_v11_sleep_structural_phase_with_reserve_scope(
        &mut self,
        handle: GpuBrainHandle,
        evidence: &alife_core::sleep::SleepReplayEvidence,
        reserve_only: bool,
    ) -> ContractResult<()> {
        self.require_production()?;
        evidence.validate_contract()?;
        bail_if!(evidence.prediction_targets.iter().any(|t| t.organism_id != handle.organism_id()), ERR_OWN);
        let phenotype = &self.resident(handle)?.phenotype;
        let reserve = if reserve_only {
            Some(
                phenotype
                    .lobe_layout()
                    .region(alife_core::LobeKind::FlexibleReserve)
                    .filter(|r| r.enabled && r.len >= 2)
                    .ok_or(ContractError::PhenotypeCompile)?,
            )
        } else {
            None
        };
        let live_topology = self.checkpoint_live_topology(handle)?;
        let live_synapses = bytemuck::try_cast_slice::<u32, crate::GpuSynapseLearningMetadata>(
            &live_topology.synapse_learning_metadata_words,
        )
        .map_err(|_| InvalidSparseProjectionSchema)?;
        evidence.batch.validate_contract(
            phenotype.replay_capture_plan().event_capacity(),
            phenotype.replay_capture_plan().sample_capacity(),
            live_topology.total_synapse_count,
        )?;
        let structural_evidence = evidence.batch.structural_evidence(phenotype, !reserve_only, |index| {
            let synapse = live_synapses.get(index)?;
            (!reserve.is_some_and(|r| !r.contains_neuron(synapse.target_neuron)))
                .then_some((synapse.source_neuron, synapse.target_neuron))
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
    ) -> ContractResult<()> {
        self.require_production()?;
        self.update_v11_topology(handle, V11TopologyUpdate::Rewire, |resident| {
            bail_if!(
                branches.branches().len()
                    > usize::from(resident.phenotype.cognitive_architecture().dendritic_branch_capacity()),
                InvalidSparseProjectionSchema
            );
            let mut next = resident.v11.clone();
            next.set_dendritic_branches(branches)?;
            Ok((next, ()))
        })
    }

    pub fn apply_v11_structural_phase(
        &mut self,
        handle: GpuBrainHandle,
        evidence: &[CoactivationEvidence],
    ) -> ContractResult<GpuV11WorkReceipt> {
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

    pub fn checkpoint_v11(&self, handle: GpuBrainHandle) -> ContractResult<GpuV11Checkpoint> {
        self.validate_handle_backend(handle)?;
        let resident = self.resident(handle)?;
        let mut checkpoint = resident.v11.checkpoint();
        if checkpoint.vnext_config.kv_scratchpad_enabled {
            let raw = crate::closed_loop_sleep::read_gpu_words(
                &self.device,
                &self.queue,
                self.bucket_for_handle(handle)?.buffers.neural_buffers()[6],
                resident.ranges.kv_words().map_err(map_gpu_contract_error)?,
                "closed-loop-v11-kv-readback",
                Some(&self.mutable_slot_readback_counters),
                &self.readback_staging_pool,
            )?;
            checkpoint.vnext_kv_scratchpad = raw.into_iter().map(f32::from_bits).collect();
            bail_if!(checkpoint.vnext_kv_scratchpad.iter().any(|v| !v.is_finite()), ContractError::NonFiniteFloat);
        }
        Ok(checkpoint)
    }

    pub fn checkpoint_live_topology(&self, handle: GpuBrainHandle) -> ContractResult<GpuLiveTopologyCheckpointV1> {
        self.require_production()?;
        self.checkpoint_live_topology_internal(handle)
    }

    pub(crate) fn checkpoint_live_topology_internal(
        &self,
        handle: GpuBrainHandle,
    ) -> ContractResult<GpuLiveTopologyCheckpointV1> {
        let (bucket, resident, expected_upload) = self.compile_resident_upload(handle)?;
        bail_if!(expected_upload.brain_slot() != &resident.brain_slot, InvalidSparseProjectionSchema);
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
        let hash = resident.phenotype.phenotype_hash();
        let expected =
            expected_upload.live_topology_checkpoint(hash, v11_checkpoint.clone()).map_err(map_gpu_contract_error)?;
        let checkpoint =
            actual_upload.live_topology_checkpoint(hash, v11_checkpoint).map_err(map_gpu_contract_error)?;
        bail_if!(checkpoint != expected, InvalidSparseProjectionSchema);
        checkpoint.validate_for_capacity(&capacity_for_gpu_class(handle.class_id)?)?;
        Ok(checkpoint)
    }

    pub fn restore_v11(&mut self, handle: GpuBrainHandle, checkpoint: GpuV11Checkpoint) -> ContractResult<()> {
        self.require_production()?;
        self.update_v11_topology(handle, V11TopologyUpdate::Restore(None), |resident| {
            let p = &resident.phenotype;
            bail_if!(
                checkpoint.neuron_count != p.neuron_count()
                    || checkpoint.dendritic_branches.branches().len()
                        > usize::from(p.cognitive_architecture().dendritic_branch_capacity()),
                InvalidSparseProjectionSchema
            );
            Ok((GpuV11CausalState::restore(checkpoint)?, ()))
        })
    }

    pub fn restore_live_topology_checkpoint(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint: &GpuLiveTopologyCheckpointV1,
    ) -> ContractResult<()> {
        self.require_production()?;
        self.restore_live_topology_checkpoint_internal(handle, checkpoint)
    }

    pub(crate) fn restore_live_topology_checkpoint_internal(
        &mut self,
        handle: GpuBrainHandle,
        checkpoint: &GpuLiveTopologyCheckpointV1,
    ) -> ContractResult<()> {
        self.update_v11_topology(handle, V11TopologyUpdate::Restore(Some(checkpoint)), |resident| {
            bail_if!(
                checkpoint.phenotype_hash != resident.phenotype.phenotype_hash()
                    || checkpoint.neuron_count != resident.phenotype.neuron_count(),
                ERR_OWN
            );
            Ok((GpuV11CausalState::restore(checkpoint.v11_checkpoint.clone())?, ()))
        })
    }

    fn update_v11_topology<R>(
        &mut self,
        handle: GpuBrainHandle,
        mode: V11TopologyUpdate<'_>,
        update: impl FnOnce(&ResidentBrainSlot) -> ContractResult<(GpuV11CausalState, R)>,
    ) -> ContractResult<R> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let expected = match mode {
            V11TopologyUpdate::Rewire => None,
            V11TopologyUpdate::Restore(checkpoint) => checkpoint,
        };
        if let Some(checkpoint) = expected {
            checkpoint.validate_for_capacity(&capacity_for_gpu_class(handle.class_id)?)?;
        }
        let pool = self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ERR_OWN)?;
        let resident = pool.resident(handle)?;
        let (next, result) = update(resident)?;
        let bucket = pool.bucket_for_handle(handle)?;
        let compile = |state: &GpuV11CausalState| {
            compile_v11_slot_upload(&bucket.plan, &resident.brain_slot, &resident.phenotype, state)
                .map_err(map_gpu_contract_error)
        };
        let (previous, compiled) = (compile(&resident.v11)?, compile(&next)?);
        if let Some(checkpoint) = expected {
            let projection = compiled
                .live_topology_checkpoint(resident.phenotype.phenotype_hash(), next.checkpoint())
                .map_err(map_gpu_contract_error)?;
            bail_if!(&projection != checkpoint, InvalidSparseProjectionSchema);
        }
        let live = bucket
            .buffers
            .read_live_mutable_slot(&self.device, &self.queue, compiled.ranges())
            .map_err(map_gpu_contract_error)?;
        let mut upload = compiled.with_remapped_live_mutable_state(&previous, live).map_err(map_gpu_contract_error)?;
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

    pub fn snapshot_activity_state(&self, handle: GpuBrainHandle) -> ContractResult<GpuActivityRuntimeSnapshot> {
        self.validate_handle_backend(handle)?;
        let resident = self.resident(handle)?;
        bail_if!(resident.activity_sequence_cursor == 0 || resident.brain_atp_q16 > BRAIN_ATP_Q16_MAX, ERR_ACT);
        if let Some(activity) = &resident.last_activity {
            let (throttle, pressure, work) = (&activity.throttle, activity.throttle.pressure, &activity.work);
            let record_policy =
                BrainActivityPolicyV1::for_version_and_digest(throttle.policy_version, throttle.policy_digest)?;
            bail_if!(record_policy.policy_version > self.activity_policy.policy_version, ERR_ACT);
            pressure.validate_for(&record_policy)?;
            throttle.validate_for(&resident.phenotype, capacity_for_gpu_class(handle.class_id)?.execution())?;
            work.validate_for(&record_policy, throttle)?;
            bail_if!(pressure.handle_slot != handle.slot || pressure.handle_generation != handle.generation, ERR_OWN);
            throttle.validate_runtime_binding(handle.slot, handle.generation)?;
            work.validate_runtime_binding(handle.slot, handle.generation)?;
            bail_if!(
                resident.activity_sequence_cursor != pressure.sequence_cursor.checked_add(1).unwrap_or(0),
                ERR_ACT
            );
        } else {
            bail_if!(resident.activity_sequence_cursor != 1 || resident.last_completed_gpu_time_ns != 0, ERR_ACT);
        }
        Ok(GpuActivityRuntimeSnapshot {
            next_sequence_cursor: resident.activity_sequence_cursor,
            brain_atp_q16: resident.brain_atp_q16,
            last_world_atp_tick: resident.last_world_atp_tick,
            next_completed_gpu_time_ns: resident.last_completed_gpu_time_ns,
            pressure: resident.last_activity.as_ref().map(|a| a.throttle.pressure),
            throttle: resident.last_activity.as_ref().map(|a| a.throttle.clone()),
            work: resident.last_activity.as_ref().map(|a| a.work.clone()),
        })
    }

    pub fn restore_activity_state(
        &mut self,
        handle: GpuBrainHandle,
        input: GpuActivityRestoreInput,
    ) -> ContractResult<()> {
        self.require_production()?;
        self.restore_activity_state_internal(handle, input)
    }

    fn restore_activity_state_internal(
        &mut self,
        handle: GpuBrainHandle,
        input: GpuActivityRestoreInput,
    ) -> ContractResult<()> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let phenotype = self.resident(handle)?.phenotype.clone();
        let rebound = prepare_activity_restore(
            &self.activity_policy,
            handle.organism_id,
            handle.class_id,
            handle.slot,
            handle.generation,
            &phenotype,
            &input,
        )?;
        let resident = self.resident_mut(handle)?;
        resident.activity_sequence_cursor = input.next_sequence_cursor;
        resident.brain_atp_q16 = input.brain_atp_q16;
        resident.last_world_atp_tick = input.last_world_atp_tick;
        resident.last_completed_gpu_time_ns = input.next_completed_gpu_time_ns;
        resident.last_activity = rebound;
        Ok(())
    }

    pub fn bind_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        canonical_brain_atp: f32,
    ) -> ContractResult<u32> {
        self.require_production()?;
        self.bind_canonical_brain_atp(handle, world_tick, canonical_brain_atp)
    }

    fn bind_canonical_brain_atp(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        canonical_brain_atp: f32,
    ) -> ContractResult<u32> {
        bail_if!(!canonical_brain_atp.is_finite(), ContractError::NonFiniteFloat);
        bail_if!(!(0.0..=1.0).contains(&canonical_brain_atp), ContractError::ScalarOutOfRange);
        let target_q16 = (f64::from(canonical_brain_atp) * f64::from(BRAIN_ATP_Q16_MAX)).floor() as u32;
        self.update_world_brain_atp(handle, world_tick, |_| target_q16)
    }

    pub fn charge_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        began_tick_asleep: bool,
    ) -> ContractResult<u32> {
        self.require_production()?;
        self.advance_world_brain_atp_tick(handle, world_tick, Some(began_tick_asleep))
    }

    pub fn hold_world_brain_atp_tick(&mut self, handle: GpuBrainHandle, world_tick: u64) -> ContractResult<u32> {
        self.require_production()?;
        self.advance_world_brain_atp_tick(handle, world_tick, None)
    }

    fn advance_world_brain_atp_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        began_tick_asleep: Option<bool>,
    ) -> ContractResult<u32> {
        self.update_world_brain_atp(handle, world_tick, |cur| match began_tick_asleep {
            Some(true) => cur
                .saturating_sub(BRAIN_ATP_BASAL_DEBIT_Q16)
                .saturating_add(BRAIN_ATP_SLEEP_RECOVERY_Q16)
                .min(BRAIN_ATP_Q16_MAX),
            Some(false) => cur.saturating_sub(BRAIN_ATP_BASAL_DEBIT_Q16),
            None => cur,
        })
    }

    fn update_world_brain_atp(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: u64,
        next_atp: impl FnOnce(u32) -> u32,
    ) -> ContractResult<u32> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let resident = self.resident_mut(handle)?;
        if let Some(last) = resident.last_world_atp_tick {
            if last == world_tick {
                return Ok(resident.brain_atp_q16);
            }
            bail_if!(last.checked_add(1) != Some(world_tick), ERR_ACT);
        }
        resident.brain_atp_q16 = next_atp(resident.brain_atp_q16);
        resident.last_world_atp_tick = Some(world_tick);
        Ok(resident.brain_atp_q16)
    }

    pub fn pending_eligibility(&self, handle: GpuBrainHandle) -> ContractResult<Option<PendingEligibilityReceipt>> {
        bail_if!(
            self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready),
            ERR_UNAVAIL
        );
        self.validate_handle_backend(handle)?;
        Ok(self.resident(handle)?.pending_eligibility)
    }

    pub fn authority_receipt_for_sealed_outcome(
        &self,
        handle: GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        patch: &ExperiencePatch,
    ) -> ContractResult<GpuAuthorityReceiptV1> {
        self.authority_receipt_for_sealed_outcome_inner(handle, pending, learning, patch, false)
    }

    pub fn authority_receipt_for_sealed_outcome_runtime(
        &self,
        handle: GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        patch: &ExperiencePatch,
    ) -> ContractResult<GpuAuthorityReceiptV1> {
        self.authority_receipt_for_sealed_outcome_inner(handle, pending, learning, patch, true)
    }

    fn authority_receipt_for_sealed_outcome_inner(
        &self,
        handle: GpuBrainHandle,
        pending: &PendingEligibilityReceipt,
        learning: Option<&GpuLearningReceipt>,
        patch: &ExperiencePatch,
        trusted_validated: bool,
    ) -> ContractResult<GpuAuthorityReceiptV1> {
        self.require_production()?;
        bail_if!(patch.has_workbench_row_seal(), ERR_LEARN);
        bail_if!(
            self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready),
            ERR_UNAVAIL
        );
        self.validate_handle_backend(handle)?;
        if !trusted_validated {
            patch.validate_contract()?;
        }
        let id = pending.identity();
        bail_if!(
            handle.generation() != id.handle_generation()
                || handle.phenotype_hash() != id.phenotype_hash()
                || handle.organism_id() != patch.header().organism_id
                || patch.header().sequence_id.raw() == 0
                || patch.header().world_tick != id.originating_tick(),
            ERR_LEARN
        );
        let r = self.resident(handle)?;
        match learning {
            Some(l)
                if r.pending_eligibility.is_none()
                    && r.pending_eligibility_record.is_none()
                    && l.handle == handle
                    && l.sequence_id == patch.header().sequence_id
                    && l.dispatch_generation == id.dispatch_generation()
                    && l.active_activation_side == id.active_activation_side()
                    && r.banks.active_weight_generation == l.output_fast_generation
                    && r.banks.active_eligibility_generation == l.output_eligibility_generation
                    && r.banks.replay_journal_generation == l.replay_journal_generation
                    && r.banks.transaction_generation == l.transaction_generation
                    && l.hardware_receipt_generation == self.hardware.generation => {}
            None if r.pending_eligibility == Some(*pending) && r.pending_eligibility_record.is_some() => {}
            _ => return Err(ERR_LEARN),
        }
        let causal_digest = if trusted_validated { patch.causal_digest_runtime()? } else { patch.causal_digest()? };
        GpuAuthorityReceiptV1::from_backend_validated(
            handle,
            pending,
            learning,
            r.banks.transaction_generation,
            self.hardware.generation,
            patch.header().sequence_id,
            patch.outcome().outcome_tick,
            causal_digest,
        )
    }

    pub fn apply_sealed_outcome(
        &mut self,
        handle: GpuBrainHandle,
        patch: &ExperiencePatch,
        receptors: &NeuralReceptorFrame,
    ) -> ContractResult<GpuLearningReceipt> {
        self.apply_sealed_outcome_batch(&[(handle, patch, receptors)])?.pop().ok_or(ERR_LEARN)
    }

    pub fn set_developmental_plasticity(
        &mut self,
        handle: GpuBrainHandle,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
    ) -> ContractResult<()> {
        self.require_production()?;
        self.set_developmental_plasticity_internal(handle, development, parameters)
    }

    fn set_developmental_plasticity_internal(
        &mut self,
        handle: GpuBrainHandle,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
    ) -> ContractResult<()> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let resident = self.resident_mut(handle)?;
        resident.developmental_plasticity.update(&resident.phenotype, development, parameters)?;
        Ok(())
    }

    pub fn apply_sealed_outcome_batch(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
    ) -> ContractResult<Vec<GpuLearningReceipt>> {
        self.require_production()?;
        bail_if!(batch.iter().any(|(_, patch, _)| patch.has_workbench_row_seal()), ERR_LEARN);
        self.apply_sealed_outcome_batch_internal_with_trust(batch, false)
    }

    fn apply_sealed_outcome_batch_internal_with_trust(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        trusted_validated: bool,
    ) -> ContractResult<Vec<GpuLearningReceipt>> {
        self.apply_sealed_outcome_batch_internal_with_trust_and_overlap(batch, trusted_validated, None::<fn()>)
    }

    fn apply_sealed_outcome_batch_internal_with_trust_and_overlap<F: FnOnce()>(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        trusted_validated: bool,
        after_submit: Option<F>,
    ) -> ContractResult<Vec<GpuLearningReceipt>> {
        let mut published = false;
        let result = self.apply_sealed_outcome_batch_inner(batch, trusted_validated, &mut published, after_submit);
        if result.is_err() && published {
            return self.fail_device_lost();
        }
        result
    }

    pub fn apply_sealed_outcome_batch_runtime_with_overlap<F: FnOnce()>(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        after_submit: F,
    ) -> ContractResult<Vec<GpuLearningReceipt>> {
        self.require_production()?;
        self.apply_sealed_outcome_batch_internal_with_trust_and_overlap(batch, true, Some(after_submit))
    }

    fn map_plasticity_error(&mut self, error: GpuClosedLoopError) -> ContractError {
        match error {
            GpuClosedLoopError::MalformedUpload | GpuClosedLoopError::StaleOrForeignHandle => ERR_LEARN,
            _ => {
                self.mark_device_lost();
                ERR_UNAVAIL
            }
        }
    }

    fn submit_plasticity<F: FnOnce()>(
        &mut self,
        class_id: u16,
        prepared: &[PreparedLearningApply],
        published: &mut bool,
        after_submit: Option<F>,
    ) -> ContractResult<(Vec<crate::GpuFastPlasticityCommitRecord>, u64)> {
        struct Chunk<'a> {
            index: usize,
            indices: Vec<usize>,
            entries: Vec<GpuFastPlasticityBatchEntry<'a>>,
            plan: crate::closed_loop_pipeline::PreparedFastPlasticityChunk,
        }

        let mut grouped = BTreeMap::<usize, Vec<usize>>::new();
        for (i, entry) in prepared.iter().enumerate() {
            grouped.entry(entry.chunk_index).or_default().push(i);
        }
        let mut chunks = Vec::with_capacity(grouped.len());
        for (index, indices) in grouped {
            let entries = indices
                .iter()
                .map(|&i| {
                    let e = &prepared[i];
                    GpuFastPlasticityBatchEntry {
                        developmental_plasticity: &e.developmental_plasticity,
                        slot: &e.brain_slot,
                        pending: &e.pending_record,
                        outcome: e.outcome,
                        active_weight_generation: e.banks.active_weight_generation,
                        replay_generation: e.banks.replay_journal_generation,
                        transaction_generation: e.banks.transaction_generation,
                    }
                })
                .collect::<Vec<_>>();
            let plan = {
                let bucket = self.bucket(class_id, index).ok_or(ERR_OWN)?;
                bucket.pipelines.prepare_fast_plasticity_chunk(&bucket.buffers, &entries)
            };
            let plan = match plan {
                Ok(plan) => plan,
                Err(error) => return Err(self.map_plasticity_error(error)),
            };
            chunks.push(Chunk { index, indices, entries, plan });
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
        if !single {
            timestamps.begin(&mut encoder);
        }
        let pool = self.class_buckets.get(&class_id).ok_or(ERR_OWN)?;
        for chunk in &chunks {
            let bucket = &pool.chunks[chunk.index];
            bucket.pipelines.encode_fast_plasticity_chunk(
                &self.queue,
                &mut encoder,
                &bucket.buffers,
                &chunk.entries,
                &chunk.plan,
                single.then_some(&timestamps),
            );
        }
        if !single {
            timestamps.finish(&mut encoder);
        }
        let command = encoder.finish();
        let mappings = chunks
            .iter()
            .map(|c| {
                GpuCompactMapTicket::register(
                    &command,
                    pool.chunks[c.index].buffers.compact_readback(),
                    c.plan.readback_bytes as u64,
                )
            })
            .collect::<Vec<_>>();
        let timestamp_map =
            GpuCompactMapTicket::register(&command, &timer.readback_buffer, GPU_TIMESTAMP_READBACK_BYTES);

        let submit_started = Instant::now();
        let _compute_gate = self.priority_gate.enter_for_batch(prepared.len());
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
        let poll_started = Instant::now();
        let poll_err =
            self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err();
        drop(_compute_gate);
        self.priority_gate.observe_submit_elapsed(prepared.len(), poll_started.elapsed(), false);
        self.learning_submit_wall_ns = self
            .learning_submit_wall_ns
            .saturating_add(u64::try_from(submit_started.elapsed().as_nanos()).unwrap_or(u64::MAX));

        let unmap_chunks = |buckets: &BTreeMap<u16, ClassBucketPool>, pending: &[Chunk<'_>]| {
            if let Some(pool) = buckets.get(&class_id) {
                for c in pending {
                    pool.chunks[c.index].buffers.compact_readback().unmap();
                }
            }
        };
        if poll_err
            || !mappings.into_iter().all(GpuCompactMapTicket::wait_for_mapping)
            || !timestamp_map.wait_for_mapping()
            || (!single && self.device_lost.load(Ordering::Acquire))
        {
            unmap_chunks(&self.class_buckets, &chunks);
            self.plasticity_timestamp_resources.readback_buffer.unmap();
            return Err(ERR_UNAVAIL);
        }
        let Ok(ticks) = self
            .plasticity_timestamp_resources
            .read_range()
            .and_then(|(b, e)| self.plasticity_timestamp_resources.period.delta_ticks(b, e))
        else {
            unmap_chunks(&self.class_buckets, &chunks);
            return Err(ERR_UNAVAIL);
        };

        let mut ordered = if single { Vec::new() } else { vec![None; prepared.len()] };
        for (pos, chunk) in chunks.iter().enumerate() {
            let decoded = {
                let bucket = &self.class_buckets[&class_id].chunks[chunk.index];
                bucket.pipelines.decode_mapped_fast_plasticity_chunk(
                    &bucket.buffers,
                    &chunk.entries,
                    chunk.plan.readback_bytes,
                )
            };
            match decoded {
                Ok(records) if records.len() == chunk.indices.len() => {
                    if single {
                        return Ok((records, ticks));
                    }
                    for (&i, record) in chunk.indices.iter().zip(records) {
                        ordered[i] = Some(record);
                    }
                }
                result => {
                    unmap_chunks(&self.class_buckets, &chunks[pos + 1..]);
                    let Err((error, guard_rejected)) = result else { return Err(ERR_UNAVAIL) };
                    // A sole guard rejection proves no row committed; other post-submit failures poison.
                    if can_reject_guard && guard_rejected {
                        *published = false;
                    }
                    return Err(self.map_plasticity_error(error));
                }
            }
        }
        Ok((ordered.into_iter().collect::<Option<Vec<_>>>().ok_or(ERR_UNAVAIL)?, ticks))
    }

    fn apply_sealed_outcome_batch_inner<F: FnOnce()>(
        &mut self,
        batch: &[(GpuBrainHandle, &ExperiencePatch, &NeuralReceptorFrame)],
        trusted_validated: bool,
        published: &mut bool,
        after_submit: Option<F>,
    ) -> ContractResult<Vec<GpuLearningReceipt>> {
        self.ensure_ready()?;
        bail_if!(batch.is_empty(), ERR_LEARN);
        #[cfg(feature = "gpu-tests")]
        if self.forced_learning_rejections_remaining > 0 {
            self.forced_learning_rejections_remaining -= 1;
            return Err(ERR_LEARN);
        }
        let class_id = batch[0].0.class_id.raw();
        let mut seen = BTreeSet::new();
        let mut prepared = Vec::with_capacity(batch.len());
        for &(handle, patch, receptors) in batch {
            self.validate_handle_backend(handle)?;
            bail_if!(
                handle.class_id.raw() != class_id
                    || !seen.insert((handle.slot, handle.generation, handle.organism_id.raw())),
                ERR_LEARN
            );
            let packet = if trusted_validated {
                OutcomeCreditPacket::from_sealed_patch_runtime(patch)?
            } else {
                OutcomeCreditPacket::from_sealed_patch(patch)?
            }
            .with_biochemical_receptors(receptors)?;
            let mut outcome = GpuOutcomeCreditRecord::try_from(&packet)?;
            let pool = self.class_buckets.get(&class_id).ok_or(ERR_OWN)?;
            let chunk_index = pool.bucket_index_for_handle(handle).ok_or(ERR_OWN)?;
            let r = pool.resident(handle)?;
            let expected_last_committed = r.learning_sequence_guard.last_committed();
            let commit_token = r.learning_sequence_guard.validate_next(packet.replay_key())?;
            let pending_receipt = r.pending_eligibility.ok_or(ERR_LEARN)?;
            let pending_record = r.pending_eligibility_record.ok_or(ERR_LEARN)?;
            let id = pending_receipt.identity();
            pack_outcome_joint_selection(&mut outcome, id, patch)?;
            bail_if!(
                packet.organism_id() != handle.organism_id
                    || packet.phenotype_hash() != handle.phenotype_hash
                    || id.handle_generation() != handle.generation
                    || id.phenotype_hash() != packet.phenotype_hash()
                    || id.dispatch_generation() != packet.dispatch_generation()
                    || id.originating_tick() != packet.originating_tick()
                    || id.frame_digest() != packet.frame_digest()
                    || id.active_activation_side() != packet.active_activation_side()
                    || id.candidate_index() != packet.selected_candidate()
                    || id.action_id() != packet.selected_action()
                    || id.action_family() != packet.selected_family()
                    || id.candidate_feature_digest() != packet.candidate_feature_digest()
                    || id.active_eligibility_generation() != r.banks.active_eligibility_generation
                    || id.staging_eligibility_generation()
                        != r.banks.active_eligibility_generation.checked_add(1).ok_or(ERR_LEARN)?
                    || r.banks.active_weight_generation == 0
                    || r.banks.replay_journal_generation == 0
                    || r.banks.transaction_generation == 0,
                ERR_LEARN
            );
            prepared.push(PreparedLearningApply {
                developmental_plasticity: r.developmental_plasticity.clone(),
                chunk_index,
                handle,
                packet,
                outcome,
                brain_slot: r.brain_slot.clone(),
                pending_receipt,
                pending_record,
                banks: r.banks,
                expected_last_committed,
                commit_token,
            });
        }
        let (gpu_records, plasticity_timestamp_ticks) =
            self.submit_plasticity(class_id, &prepared, published, after_submit)?;
        let host_precommit_valid = prepared.iter().zip(&gpu_records).all(|(e, rec)| {
            self.resident(e.handle).is_ok_and(|r| {
                r.pending_eligibility == Some(e.pending_receipt)
                    && r.pending_eligibility_record == Some(e.pending_record)
                    && r.banks.active_weight_generation == e.banks.active_weight_generation
                    && r.banks.active_eligibility_generation == e.banks.active_eligibility_generation
                    && r.banks.replay_journal_generation == e.banks.replay_journal_generation
                    && r.banks.transaction_generation == e.banks.transaction_generation
                    && r.learning_sequence_guard.last_committed() == e.expected_last_committed
                    && rec.input_fast_generation() == e.banks.active_weight_generation
                    && rec.output_eligibility_generation()
                        == e.pending_receipt.identity().staging_eligibility_generation()
            })
        });
        if !host_precommit_valid {
            return self.fail_device_lost();
        }
        let hardware_receipt_generation = self.hardware.generation;
        let readback_bytes = prepared.len().checked_mul(crate::GPU_FAST_PLASTICITY_COMMIT_BYTES).ok_or(ERR_UNAVAIL)?;
        let mut receipts = Vec::with_capacity(prepared.len());
        for (entry, record) in prepared.into_iter().zip(gpu_records) {
            let r = self.resident_mut(entry.handle).expect("learning host commit was prevalidated");
            if r.learning_sequence_guard.commit_validated(entry.commit_token).is_err() {
                return self.fail_device_lost();
            }
            let b = &mut r.banks;
            b.active_weight_bank ^= 1;
            b.active_eligibility_bank ^= 1;
            b.active_weight_generation = record.output_fast_generation();
            b.active_eligibility_generation = record.output_eligibility_generation();
            b.inactive_eligibility_generation = 0;
            b.replay_journal_generation = record.replay_generation();
            let replay_capacity = r.phenotype.replay_capture_plan().event_capacity();
            b.replay_journal_cursor = b.replay_journal_cursor.checked_add(1).ok_or(ERR_UNAVAIL)? % replay_capacity;
            b.replay_journal_event_count = b.replay_journal_event_count.saturating_add(1).min(replay_capacity);
            b.transaction_generation = record.transaction_generation();
            r.pending_eligibility = None;
            r.pending_eligibility_record = None;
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
            let dispatch_generation = receipts.first().map_or(0, |r| r.dispatch_generation);
            if pending.dispatch_generation == dispatch_generation
                && pending.class_id_raw == Some(class_id)
                && usize::try_from(pending.population).ok() == Some(receipts.len())
            {
                let period = self.timestamp_resources.period_ns_q24()?;
                if period != self.plasticity_timestamp_resources.period_ns_q24()? {
                    return Err(GpuTimestampQueryUnavailable);
                }
                self.completed_neural_timing = Some(GpuNeuralTimingSample {
                    dispatch_generation,
                    class_id_raw: class_id,
                    population: pending.population,
                    inference_timestamp_ticks: pending.inference_timestamp_ticks,
                    plasticity_timestamp_ticks,
                    timestamp_period_ns_q24: period,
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
    ) -> ContractResult<PendingEligibilityDiscardReceipt> {
        self.require_production()?;
        self.discard_pending_eligibility_internal(handle, identity)
    }

    fn discard_pending_eligibility_internal(
        &mut self,
        handle: GpuBrainHandle,
        identity: &PendingEligibilityIdentity,
    ) -> ContractResult<PendingEligibilityDiscardReceipt> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let (brain_slot, pending_receipt, pending_record, tx_gen) = {
            let r = self.resident(handle)?;
            (
                r.brain_slot.clone(),
                r.pending_eligibility.ok_or(ERR_LEARN)?,
                r.pending_eligibility_record.ok_or(ERR_LEARN)?,
                r.banks.transaction_generation,
            )
        };
        bail_if!(
            pending_receipt.identity() != identity
                || identity.handle_generation() != handle.generation
                || identity.phenotype_hash() != handle.phenotype_hash,
            ERR_LEARN
        );
        let discard_result = {
            let (device, queue) = (&self.device, &self.queue);
            let bucket =
                self.class_buckets.get_mut(&handle.class_id.raw()).ok_or(ERR_OWN)?.bucket_for_handle_mut(handle)?;
            bucket.pipelines.discard_pending_eligibility(
                device,
                queue,
                &bucket.buffers,
                &brain_slot,
                &pending_record,
                tx_gen,
            )
        };
        let Ok(discard_record) = discard_result else { return self.fail_device_lost() };
        let next_tx = tx_gen.checked_add(1).ok_or(ERR_LEARN)?;
        if discard_record.active_eligibility_generation() != identity.active_eligibility_generation()
            || discard_record.discarded_staging_generation() != identity.staging_eligibility_generation()
            || discard_record.transaction_generation() != next_tx
        {
            return self.fail_device_lost();
        }
        let r = self.resident_mut(handle)?;
        r.banks.transaction_generation = next_tx;
        r.banks.inactive_eligibility_generation = 0;
        r.pending_eligibility = None;
        r.pending_eligibility_record = None;
        if self.pending_inference_timing.is_some_and(|p| p.dispatch_generation == identity.dispatch_generation()) {
            self.pending_inference_timing = None;
        }
        Ok(PendingEligibilityDiscardReceipt::new(*identity, self.hardware.generation))
    }

    pub fn memory_context_slot(
        &mut self,
        handle: GpuBrainHandle,
        organism_id: OrganismId,
        sensor_profile: SensorProfile,
    ) -> ContractResult<GpuBrainSlot> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let r = self.resident(handle)?;
        bail_if!(
            r.ownership.organism_id != organism_id
                || handle.organism_id != organism_id
                || r.ownership.sensor_profile != sensor_profile,
            ERR_OWN
        );
        Ok(r.brain_slot.clone())
    }

    pub fn prepare_memory_context_upload(
        &mut self,
        handle: GpuBrainHandle,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
    ) -> ContractResult<GpuMemoryContextUpload> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        frame.validate()?;
        let r = self.resident(handle)?;
        bail_if!(
            r.ownership.organism_id != frame.organism_id()
                || handle.organism_id != frame.organism_id()
                || r.ownership.sensor_profile != frame.sensor_profile()
                || r.brain_slot.grounded_orientation_repertoire() != frame.grounded_orientation_repertoire(),
            ERR_OWN
        );
        let perception =
            GpuPerceptionUpload::try_from_frame(frame, &r.brain_slot, 0).map_err(map_gpu_contract_error)?;
        GpuMemoryContextUpload::try_from_finalized(frame, recall, perception.frame_binding, &r.brain_slot)
            .map_err(map_gpu_contract_error)
    }

    pub fn tick_batch(
        &mut self,
        batch: &[(GpuBrainHandle, PerceptionFrame)],
    ) -> ContractResult<Vec<GpuClosedLoopTick>> {
        self.require_production()?;
        let inputs: Vec<_> =
            batch.iter().map(|(h, f)| GpuRuntimeTickInput { handle: *h, frame: f, memory_upload: None }).collect();
        self.tick_inputs(&inputs)
    }

    pub fn tick_memory_batch(
        &mut self,
        batch: &GpuClosedLoopMemoryBatchInput<'_>,
    ) -> ContractResult<Vec<GpuClosedLoopTick>> {
        self.require_production()?;
        let inputs = Self::memory_batch_inputs(batch);
        self.tick_inputs(&inputs)
    }

    #[cfg(feature = "training-rollout")]
    pub fn tick_memory_batch_training(
        &mut self,
        batch: &GpuClosedLoopMemoryBatchInput<'_>,
        sampling: &[crate::GpuTrainingSamplingConfig],
    ) -> ContractResult<Vec<GpuClosedLoopTick>> {
        self.require_production()?;
        let inputs = Self::memory_batch_inputs(batch);
        self.tick_inputs_batch(&inputs, Some(sampling))
    }

    fn memory_batch_inputs<'a>(batch: &'a GpuClosedLoopMemoryBatchInput<'a>) -> Vec<GpuRuntimeTickInput<'a>> {
        batch
            .members
            .iter()
            .map(|m| GpuRuntimeTickInput { handle: m.handle, frame: m.frame, memory_upload: Some(m.memory_upload) })
            .collect()
    }

    fn tick_inputs(&mut self, batch: &[GpuRuntimeTickInput<'_>]) -> ContractResult<Vec<GpuClosedLoopTick>> {
        self.tick_inputs_batch(
            batch,
            #[cfg(feature = "training-rollout")]
            None,
        )
    }

    fn current_admission_snapshot(&self) -> ContractResult<GpuAdmissionReceipt> {
        let add = |a: u64, b| a.checked_add(b).ok_or(ERR_UNAVAIL);
        let mul = |a: u64, b| a.checked_mul(b).ok_or(ERR_UNAVAIL);
        let (mut logical, mut physical, mut unused_b, mut shared_b, mut slack_b) = (0_u64, 0, 0, 0, 0);
        let mut live_brains = 0_u32;
        for pool in self.class_buckets.values() {
            for bucket in &pool.chunks {
                let r = bucket.plan.slot_allocation_receipt().map_err(map_gpu_contract_error)?;
                let live =
                    u64::try_from(bucket.slots.iter().filter(|s| s.is_some()).count()).map_err(|_| ERR_UNAVAIL)?;
                let slots = u64::from(bucket.plan.slot_capacity());
                let unused = slots.checked_sub(live).ok_or(ERR_UNAVAIL)?;
                logical = add(logical, mul(r.logical_slot_commit_bytes, live)?)?;
                unused_b = add(unused_b, mul(r.logical_slot_commit_bytes, unused)?)?;
                shared_b = add(shared_b, r.shared_class_bytes)?;
                slack_b = add(slack_b, mul(r.alignment_padding_bytes, slots)?)?;
                physical = add(physical, bucket.plan.aggregate_resident_bytes())?;
                live_brains =
                    live_brains.checked_add(u32::try_from(live).map_err(|_| ERR_UNAVAIL)?).ok_or(ERR_UNAVAIL)?;
            }
        }
        let receipt = GpuAdmissionReceipt {
            schema_version: 1,
            runtime: self.runtime_budget,
            logical_committed_bytes: logical,
            logical_available_bytes: self
                .runtime_budget
                .logical_neural_heap_budget_bytes
                .checked_sub(logical)
                .ok_or(ERR_UNAVAIL)?,
            physical_allocated_bytes: physical,
            physical_unused_retained_bytes: unused_b,
            physical_shared_bytes: shared_b,
            physical_alignment_slack_bytes: slack_b,
            peak_logical_committed_bytes: self.admission.peak_logical_committed_bytes.max(logical),
            peak_physical_allocated_bytes: self.admission.peak_physical_allocated_bytes.max(physical),
            live_brains,
            max_hot_brains: self.runtime_budget.max_hot_brains,
            allocation_generation: 0,
            last_event: None,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn ensure_workbench_chunk_growth(&self, physical: u64) -> ContractResult<()> {
        self.check_workbench_chunk_growth(physical)
    }

    pub(crate) fn commit_admission_event(
        &mut self,
        kind: GpuAllocationEventKind,
        handle: GpuBrainHandle,
        transient_peak_physical_bytes: u64,
    ) -> ContractResult<()> {
        let before = self.admission.clone();
        let mut after = self.current_admission_snapshot()?;
        after.allocation_generation = before.allocation_generation.checked_add(1).ok_or(ERR_UNAVAIL)?;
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

    pub fn insert_brain(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
    ) -> ContractResult<GpuBrainHandle> {
        self.require_production()?;
        self.insert_brain_inner(organism_id, phenotype, None)
    }

    fn insert_brain_inner(
        &mut self,
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
        clone_generation: Option<u32>,
    ) -> ContractResult<GpuBrainHandle> {
        self.ensure_ready()?;
        organism_id.validate().map_err(|_| ERR_OWN)?;
        bail_if!(clone_generation.is_none() && self.organisms.contains_key(&organism_id.0), ERR_OWN);
        let class_id = phenotype.brain_class_id();
        let capacity = validate_phenotype_for_insert(&phenotype, &self.runtime_budget)?;
        let slot_commit_bytes = single_slot_commit_bytes(capacity, &self.runtime_budget)?;
        bail_if!(
            self.admission.live_brains >= self.runtime_budget.max_hot_brains
                || self
                    .admission
                    .logical_committed_bytes
                    .checked_add(slot_commit_bytes)
                    .is_none_or(|b| b > self.runtime_budget.logical_neural_heap_budget_bytes),
            ERR_UNAVAIL
        );
        let class_raw = class_id.raw();
        let current_physical = self.admission.physical_allocated_bytes;
        let reusable = self
            .class_buckets
            .get(&class_raw)
            .and_then(|pool| pool.reusable_slot(class_raw, &self.slot_generation_watermarks));
        let (chunk_index, slot, generation, upload, event_kind, transient_peak) =
            if let Some((chunk_index, slot, generation)) = reusable {
                let generation = clone_generation.unwrap_or(generation);
                let bucket = self.bucket(class_raw, chunk_index).ok_or(ERR_OWN)?;
                let upload =
                    bucket.plan.prepare_slot_upload(slot, generation, &phenotype).map_err(map_gpu_contract_error)?;
                (chunk_index, slot, generation, upload, GpuAllocationEventKind::AdmitFromRetainedSlot, current_physical)
            } else {
                let remaining_hot =
                    self.runtime_profile.max_hot_brains.checked_sub(self.admission.live_brains).ok_or(ERR_UNAVAIL)?;
                let slot_capacity = u32::from(self.runtime_profile.growth_chunk_slots).min(remaining_hot);
                bail_if!(slot_capacity == 0, ERR_UNAVAIL);
                let plan = GpuFixedClassArenaPlan::new(
                    capacity,
                    slot_capacity,
                    self.runtime_budget.physical_allocation_ceiling_bytes,
                )
                .map_err(map_gpu_contract_error)?;
                let transient_peak =
                    current_physical.checked_add(plan.aggregate_resident_bytes()).ok_or(ERR_UNAVAIL)?;
                #[cfg(feature = "hot-weight-workbench")]
                self.check_workbench_chunk_growth(transient_peak)?;
                bail_if!(transient_peak > self.runtime_budget.physical_allocation_ceiling_bytes, ERR_UNAVAIL);
                let mut bucket = ClassBucketRuntime::from_plan(&self.device, Arc::clone(&self.kernels), plan)
                    .map_err(map_gpu_contract_error)?;
                (bucket.generations, bucket.retired, bucket.free_slots) =
                    init_chunk_watermarks(class_raw, slot_capacity, &self.slot_generation_watermarks)?;
                let slot = *bucket.free_slots.last().ok_or(ERR_UNAVAIL)?;
                let generation = clone_generation.unwrap_or(
                    self.slot_generation_watermarks
                        .get(&(class_raw, slot))
                        .copied()
                        .unwrap_or(0)
                        .checked_add(1)
                        .ok_or(ERR_UNAVAIL)?,
                );
                let upload =
                    bucket.plan.prepare_slot_upload(slot, generation, &phenotype).map_err(map_gpu_contract_error)?;
                let pool = self.class_buckets.entry(class_raw).or_default();
                let chunk_index = pool.chunks.len();
                pool.chunks.push(bucket);
                (chunk_index, slot, generation, upload, GpuAllocationEventKind::AdmitFromNewChunk, transient_peak)
            };
        let v11 = GpuV11CausalState::for_phenotype(&phenotype)?;
        let upload = apply_v11_state(upload, &v11).map_err(map_gpu_contract_error)?;
        self.bucket(class_raw, chunk_index)
            .ok_or(ERR_UNAVAIL)?
            .buffers
            .write_v11_topology_upload(&self.queue, &upload)
            .map_err(map_gpu_contract_error)?;
        self.submit_empty_and_wait()?;
        let handle = GpuBrainHandle {
            backend_instance_id: self.backend_instance_id,
            class_id,
            slot,
            generation,
            organism_id,
            phenotype_hash: phenotype.phenotype_hash(),
        };
        let next_gen = self.next_dispatch_generation;
        let bucket = self.bucket_mut(class_raw, chunk_index).ok_or(ERR_UNAVAIL)?;
        let popped = bucket.free_slots.pop();
        debug_assert_eq!(popped, Some(slot));
        bucket.generations[slot as usize] = generation;
        bucket.slots[slot as usize] = Some(ResidentBrainSlot::fresh(handle, phenotype, &upload, v11, next_gen));
        self.slot_generation_watermarks.insert((class_raw, slot), generation);
        if clone_generation.is_none() {
            self.organisms.insert(organism_id.0, handle);
        }
        if self.commit_admission_event(event_kind, handle, transient_peak).is_err() {
            return self.fail_device_lost();
        }
        Ok(handle)
    }

    pub fn remove_brain(&mut self, handle: GpuBrainHandle) -> ContractResult<()> {
        self.require_production()?;
        self.remove_brain_inner(handle, true)
    }

    fn remove_brain_inner(&mut self, handle: GpuBrainHandle, unregister_organism: bool) -> ContractResult<()> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let class_raw = handle.class_id.raw();
        let transient_peak = self.admission.physical_allocated_bytes;
        let chunk_index =
            self.class_buckets.get(&class_raw).and_then(|pool| pool.bucket_index_for_handle(handle)).ok_or(ERR_OWN)?;
        {
            let bucket = self
                .class_buckets
                .get_mut(&class_raw)
                .and_then(|pool| pool.chunks.get_mut(chunk_index))
                .ok_or(ERR_OWN)?;
            let resident = bucket.slots[handle.slot as usize].as_ref().expect("validated occupied slot");
            bail_if!(
                resident.pending_eligibility.is_some() || resident.pending_eligibility_record.is_some(),
                ContractError::LearningReplayRejected
            );
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("closed-loop-runtime-slot-scrub"),
            });
            bucket.buffers.record_full_slot_scrub(&mut encoder, &resident.ranges).map_err(map_gpu_contract_error)?;
            let submission = self.queue.submit(Some(encoder.finish()));
            if self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err()
                || self.device_lost.load(Ordering::Acquire)
                || bucket.pipelines.retire_slot_active_side(handle.slot, handle.generation).is_err()
            {
                return self.fail_device_lost();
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
        let drop_empty = self.runtime_profile.retain_empty_chunks == 0
            && self.bucket(class_raw, chunk_index).is_some_and(|b| b.slots.iter().all(Option::is_none));
        let event_kind = if drop_empty {
            let pool = self.class_buckets.get_mut(&class_raw).expect("validated class pool exists");
            pool.chunks.remove(chunk_index);
            if pool.chunks.is_empty() {
                self.class_buckets.remove(&class_raw);
            }
            GpuAllocationEventKind::ReleaseAndDropEmptyChunk
        } else {
            GpuAllocationEventKind::ReleaseToRetainedSlot
        };
        if self.commit_admission_event(event_kind, handle, transient_peak).is_err() {
            return self.fail_device_lost();
        }
        Ok(())
    }

    pub(crate) fn ensure_ready(&mut self) -> ContractResult<()> {
        #[cfg(feature = "gpu-tests")]
        bail_if!(self.offline_software_training_test, ERR_UNAVAIL);
        if self.device_lost.load(Ordering::Acquire) {
            self.mark_device_lost();
        }
        reject_if(!matches!(self.state, GpuBackendState::Ready), ERR_UNAVAIL)
    }

    pub(crate) fn validate_handle_backend(&self, handle: GpuBrainHandle) -> ContractResult<()> {
        reject_if(handle.backend_instance_id != self.backend_instance_id, ERR_OWN)
    }

    pub(crate) fn mark_device_lost(&mut self) {
        self.state = GpuBackendState::DeviceLost { last_checkpoint_digest: None };
    }

    pub(crate) fn fail_device_lost<T>(&mut self) -> ContractResult<T> {
        self.mark_device_lost();
        Err(ERR_UNAVAIL)
    }

    pub(crate) fn submit_empty_and_wait(&mut self) -> ContractResult<()> {
        let sub = self.queue.submit(std::iter::empty());
        if self.device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None }).is_err()
            || self.device_lost.load(Ordering::Acquire)
        {
            return self.fail_device_lost();
        }
        Ok(())
    }

    fn poison_submitted_dispatches(&mut self, dispatches: &[PreparedClassDispatch]) {
        for d in dispatches {
            if let (Some(batch), Some(bucket)) = (d.batch.as_ref(), self.bucket_mut(d.class_id, d.chunk_index)) {
                let _ = bucket.pipelines.mark_post_submit_poison(batch);
            }
        }
        self.mark_device_lost();
    }

    fn cleanup_unsubmitted_dispatches(&mut self, dispatches: &mut [PreparedClassDispatch]) {
        for d in dispatches.iter_mut() {
            if d.recorded {
                if let Some(batch) = d.batch.as_ref() {
                    let _ = self
                        .bucket_mut(d.class_id, d.chunk_index)
                        .expect("transaction bucket exists")
                        .pipelines
                        .rollback_recorded_batch(batch);
                }
                d.recorded = false;
            }
        }
        for d in dispatches.iter_mut() {
            if let Some(batch) = d.batch.take() {
                let _ = self
                    .bucket_mut(d.class_id, d.chunk_index)
                    .expect("transaction bucket exists")
                    .pipelines
                    .abandon_unsubmitted_batch(batch);
            }
        }
    }

    #[cfg(feature = "gpu-tests")]
    pub const fn runtime_counters_for_test(&self) -> (u64, u64, u64) {
        (self.completed_dispatch_count, self.perception_upload_count, self.completed_selection_count)
    }

    #[cfg(feature = "gpu-tests")]
    pub const fn last_compact_readback_bytes_for_test(&self) -> usize {
        self.last_compact_readback_bytes
    }

    #[cfg(feature = "gpu-tests")]
    pub fn read_active_fast_weights_for_test(&mut self, handle: GpuBrainHandle) -> ContractResult<Vec<f32>> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let bucket = self.bucket_for_handle(handle)?;
        let r = bucket.slots.get(handle.slot as usize).and_then(Option::as_ref).ok_or(ERR_OWN)?;
        let words = if r.banks.active_weight_bank == 0 {
            &r.ranges.layout.fast_weight_words
        } else {
            &r.ranges.layout.fast_weight_bank_1_words
        };
        let word_count = r.brain_slot.record().synapse_count;
        bail_if!(
            word_count == 0 || words.end.checked_sub(words.start).ok_or(ERR_UNAVAIL)? < word_count,
            GpuLayoutMismatch
        );
        let end = words.start.checked_add(word_count).ok_or(GpuLayoutMismatch)?;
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
        bail_if!(values.iter().any(|v| !v.is_finite()), ContractError::NonFiniteFloat);
        Ok(values)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_device_lost_after_next_submit_for_test(&mut self) {
        self.force_device_lost_after_submit = true;
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_learning_rejections_for_test(&mut self, rejection_count: u8) {
        self.forced_learning_rejections_remaining = rejection_count;
    }
}

pub(crate) fn required_device_descriptor(label: &'static str) -> wgpu::DeviceDescriptor<'static> {
    wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: required_device_features(),
        required_limits: required_device_limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        trace: wgpu::Trace::Off,
    }
}

fn acquire_required_gpu() -> ContractResult<RequiredGpuDevice> {
    let required_features = required_device_features();
    let required_limits = required_device_limits();
    let mut found_without_timestamps = false;
    for adapter in WgpuDeviceFactory.request_adapters()? {
        let info = adapter.get_info();
        if !is_supported_hardware_adapter(&adapter, &required_limits) {
            continue;
        }
        if validate_required_device_features(adapter.features()).is_err() {
            found_without_timestamps = true;
            continue;
        }
        let descriptor = required_device_descriptor("alife-required-closed-loop-device");
        let Ok((device, queue)) = WgpuDeviceFactory.request_device(&adapter, &descriptor) else { continue };
        let lost = Arc::new(AtomicBool::new(false));
        let callback_lost = Arc::clone(&lost);
        let callback_context = crate::startup_diagnostics::AdapterContext::from_info(&info);
        device.set_device_lost_callback(move |reason, _| {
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
    Err(if found_without_timestamps { GpuTimestampQueryUnavailable } else { ERR_UNAVAIL })
}

pub(crate) fn required_device_features() -> wgpu::Features {
    wgpu::Features::TIMESTAMP_QUERY
}

fn validate_required_device_features(available: wgpu::Features) -> ContractResult<()> {
    bail_if!(REQUIRED_GPU_FEATURE_MASK != 1, GpuLayoutMismatch);
    reject_if(!available.contains(required_device_features()), GpuTimestampQueryUnavailable)
}

pub(crate) fn required_device_limits() -> wgpu::Limits {
    let mut required = wgpu::Limits::downlevel_defaults();
    required.max_storage_buffers_per_shader_stage = required.max_storage_buffers_per_shader_stage.max(10);
    required.max_buffer_size = required.max_buffer_size.max(268_435_456);
    required.max_storage_buffer_binding_size = required.max_storage_buffer_binding_size.max(134_217_728);
    required
}
