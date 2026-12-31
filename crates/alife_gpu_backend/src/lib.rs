//! wgpu backend for sparse GPU-authoritative neural compute.

#[macro_use(bail_if)]
extern crate alife_core;

pub(crate) const fn join_u64(lo: u32, hi: u32) -> u64 {
    lo as u64 | ((hi as u64) << 32)
}
pub(crate) const fn join_pair(v: [u32; 2]) -> u64 {
    join_u64(v[0], v[1])
}
pub(crate) const fn split_u64(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}
pub(crate) fn split_u64x2(v: [u64; 2]) -> [u32; 4] {
    std::array::from_fn(|i| (v[i / 2] >> ((i % 2) * 32)) as u32)
}
pub(crate) fn split_u64x4(v: [u64; 4]) -> [u32; 8] {
    std::array::from_fn(|i| (v[i / 2] >> ((i % 2) * 32)) as u32)
}
pub(crate) fn join_u32x4(v: [u32; 4]) -> [u64; 2] {
    std::array::from_fn(|i| join_u64(v[i * 2], v[i * 2 + 1]))
}
pub(crate) fn join_u32x8(v: [u32; 8]) -> [u64; 4] {
    std::array::from_fn(|i| join_u64(v[i * 2], v[i * 2 + 1]))
}
pub(crate) fn add_u32(a: u32, b: u32) -> crate::GpuResult<u32> {
    a.checked_add(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn mul_u32(a: u32, b: u32) -> crate::GpuResult<u32> {
    a.checked_mul(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn add_u64(a: u64, b: u64) -> crate::GpuResult<u64> {
    a.checked_add(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn sub_u64(a: u64, b: u64) -> crate::GpuResult<u64> {
    a.checked_sub(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn mul_u64(a: u64, b: u64) -> crate::GpuResult<u64> {
    a.checked_mul(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn sum_u64(vals: &[u64]) -> crate::GpuResult<u64> {
    vals.iter().copied().try_fold(0_u64, add_u64)
}
pub(crate) fn add_usize(a: usize, b: usize) -> crate::GpuResult<usize> {
    a.checked_add(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn mul_usize(a: usize, b: usize) -> crate::GpuResult<usize> {
    a.checked_mul(b).ok_or(GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn to_u32<T: TryInto<u32>>(v: T) -> crate::GpuResult<u32> {
    v.try_into().map_err(|_| GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn to_usize<T: TryInto<usize>>(v: T) -> crate::GpuResult<usize> {
    v.try_into().map_err(|_| GpuClosedLoopError::ArithmeticOverflow)
}
pub(crate) fn read_pod_words<T: bytemuck::Pod>(words: &[u32]) -> crate::GpuResult<T> {
    bail_if!(words.len() != std::mem::size_of::<T>() / 4, GpuClosedLoopError::MalformedUpload);
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
}
pub(crate) fn write_u32_seq(d: &mut alife_core::CanonicalDigestBuilder, vals: &[u32]) {
    d.write_sequence_len(vals.len());
    d.write_u32s(vals);
}

pub mod closed_loop_activity;
pub mod closed_loop_admission;
pub mod closed_loop_buffers;
pub mod closed_loop_checkpoint;
pub mod closed_loop_development;
pub mod closed_loop_exact_capture;
mod closed_loop_exploration;
pub mod closed_loop_learning;
pub mod closed_loop_memory;
pub mod closed_loop_pipeline;
pub mod closed_loop_runtime;
pub mod closed_loop_sleep;
pub mod closed_loop_v11;
#[cfg(windows)]
mod dx12;
#[cfg(windows)]
pub use dx12::installed_dx12_compiler;
pub mod runtime;
mod startup_diagnostics;
#[cfg(feature = "training-rollout")]
pub mod training_rollout;
#[cfg(feature = "training-rollout")]
pub use training_rollout::{
    GpuTrainingBehaviorKind, GpuTrainingDemonstratorAction, GpuTrainingRolloutReceipt, GpuTrainingSamplingConfig,
};

pub use closed_loop_activity::*;
pub use closed_loop_admission::*;
pub use closed_loop_buffers::*;
pub use closed_loop_checkpoint::*;
pub use closed_loop_development::*;
pub use closed_loop_exact_capture::*;
pub(crate) use closed_loop_exploration::{game_candidate_exploration_identity, GAME_EXPLORATION_IDENTITY_WORDS};
pub use closed_loop_learning::*;
pub use closed_loop_memory::*;
pub use closed_loop_pipeline::*;
pub use closed_loop_runtime::*;
pub use closed_loop_sleep::*;
pub use closed_loop_v11::*;
pub use runtime::{
    probe_local_wgpu_runtime_for_graphics_backend, required_storage_buffers, GpuRuntimeBackendKind,
    GpuRuntimeHardwareProbe, P29_RUNTIME_SCHEMA_VERSION,
};

#[cfg(feature = "hot-weight-workbench")]
pub use closed_loop_runtime::{
    GpuSameSlotHotSnapshot, GpuTypedCutSnapshot, PreselectedGpuAdapter, SnapshotCacheBacking, WorkbenchActivation,
    WorkbenchAdapterSelector, WorkbenchGpuError, WorkbenchOutcomeBinding, WorkbenchPlasticity,
    WorkbenchPressureControl, WorkbenchRowToken, WorkbenchSubmissionTelemetry, WorkbenchTickInput,
};

pub type GpuResult<T> = Result<T, GpuClosedLoopError>;
