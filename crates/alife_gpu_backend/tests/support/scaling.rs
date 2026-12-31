//! Runtime-profile fixture for scaling tests.

use alife_gpu_backend::GpuRuntimeProfile;

pub fn bounded_profile(
    logical_bytes: u64,
    physical_bytes: u64,
    max_hot_brains: u32,
    growth_chunk_slots: u16,
) -> GpuRuntimeProfile {
    GpuRuntimeProfile {
        schema_version: 1,
        profile_id: 65_000,
        logical_neural_heap_budget_bytes: logical_bytes,
        physical_allocation_ceiling_bytes: physical_bytes,
        max_hot_brains,
        max_in_flight_batches: 4,
        growth_chunk_slots,
        retain_empty_chunks: 1,
        reserved: [0; 7],
    }
}
