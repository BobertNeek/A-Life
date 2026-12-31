//! Production runtime-profile, adapter-budget, and GPU admission receipts.

use alife_core::{
    reject_if, BrainCapacityClass, BrainExecutionBudget, CanonicalDigestBuilder, ContractError, ContractResult,
};
use serde::{Deserialize, Serialize};

const ADMISSION_SCHEMA_VERSION: u16 = 1;
const PROFILE_DIGEST_DOMAIN: &[u8] = b"alife.gpu.runtime-profile.v1";
const ALLOCATION_EVENT_DIGEST_DOMAIN: &[u8] = b"alife.gpu.allocation-event.v1";
const REQUIRED_FEATURES_DIGEST_DOMAIN: &[u8] = b"alife.gpu.required-features.v1";
const REQUIRED_LIMITS_DIGEST_DOMAIN: &[u8] = b"alife.gpu.required-limits.v1";
const ERR_UNAVAIL: ContractError = ContractError::NeuralBackendUnavailable;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeProfile {
    pub schema_version: u16,
    pub profile_id: u16,
    pub logical_neural_heap_budget_bytes: u64,
    pub physical_allocation_ceiling_bytes: u64,
    pub max_hot_brains: u32,
    pub max_in_flight_batches: u16,
    pub growth_chunk_slots: u16,
    pub retain_empty_chunks: u8,
    pub reserved: [u8; 7],
}

impl GpuRuntimeProfile {
    pub const fn production_v1() -> Self {
        Self {
            schema_version: ADMISSION_SCHEMA_VERSION,
            profile_id: 1,
            logical_neural_heap_budget_bytes: 2 * 1024 * 1024 * 1024,
            physical_allocation_ceiling_bytes: 2 * 1024 * 1024 * 1024,
            max_hot_brains: 500,
            max_in_flight_batches: 8,
            growth_chunk_slots: 32,
            retain_empty_chunks: 1,
            reserved: [0; 7],
        }
    }

    pub fn validate_contract(&self) -> ContractResult<()> {
        reject_if(
            self.schema_version != ADMISSION_SCHEMA_VERSION
                || self.profile_id == 0
                || self.logical_neural_heap_budget_bytes == 0
                || self.physical_allocation_ceiling_bytes == 0
                || self.max_hot_brains == 0
                || self.max_in_flight_batches == 0
                || self.growth_chunk_slots == 0
                || u32::from(self.growth_chunk_slots) > self.max_hot_brains
                || self.retain_empty_chunks > 1
                || self.reserved != [0; 7],
            ERR_UNAVAIL,
        )
    }

    pub fn canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.validate_contract()?;
        let mut d = CanonicalDigestBuilder::new(PROFILE_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u16(self.profile_id);
        d.write_u64(self.logical_neural_heap_budget_bytes);
        d.write_u64(self.physical_allocation_ceiling_bytes);
        d.write_u32(self.max_hot_brains);
        d.write_u16(self.max_in_flight_batches);
        d.write_u16(self.growth_chunk_slots);
        d.write_u8(self.retain_empty_chunks);
        for b in self.reserved {
            d.write_u8(b);
        }
        Ok(d.finish256())
    }

    /// Accepts a checkpoint envelope only when its runtime packing can be
    /// deterministically re-admitted without changing portable brain state.
    pub fn accepts_portable_checkpoint_profile(
        &self,
        saved_profile_id: u16,
        saved_profile_digest: [u64; 4],
    ) -> ContractResult<bool> {
        self.validate_contract()?;
        if saved_profile_id != self.profile_id {
            return Ok(false);
        }
        if saved_profile_digest == self.canonical_digest()? {
            return Ok(true);
        }
        if *self != Self::production_v1() {
            return Ok(false);
        }
        let previous_v1 = Self {
            logical_neural_heap_budget_bytes: 512 * 1024 * 1024,
            physical_allocation_ceiling_bytes: 1024 * 1024 * 1024,
            growth_chunk_slots: 4,
            ..Self::production_v1()
        };
        Ok(saved_profile_digest == previous_v1.canonical_digest()?)
    }
}

impl Default for GpuRuntimeProfile {
    fn default() -> Self {
        Self::production_v1()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeBudget {
    pub schema_version: u16,
    pub profile_id: u16,
    pub gpu_layout_version: u16,
    pub required_limits_schema_version: u16,
    pub logical_neural_heap_budget_bytes: u64,
    pub physical_allocation_ceiling_bytes: u64,
    pub max_hot_brains: u32,
    pub max_in_flight_batches: u16,
    pub growth_chunk_slots: u16,
    pub storage_alignment_bytes: u32,
    pub uniform_alignment_bytes: u32,
    pub copy_buffer_alignment_bytes: u32,
    pub copy_bytes_per_row_alignment: u32,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_bind_groups: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_uniform_buffers_per_shader_stage: u32,
    pub max_dynamic_storage_buffers_per_pipeline_layout: u32,
    pub max_dynamic_uniform_buffers_per_pipeline_layout: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub required_feature_mask_words: u8,
    pub required_feature_mask: u64,
    pub available_feature_mask: u64,
    pub profile_digest: [u64; 4],
    pub adapter_limits_digest: [u64; 4],
}

fn required_u32_limits(ex: &BrainExecutionBudget) -> [u32; 12] {
    [
        ex.required_max_bind_groups(),
        ex.required_max_bindings_per_bind_group(),
        ex.required_max_storage_buffers_per_shader_stage(),
        ex.required_max_uniform_buffers_per_shader_stage(),
        ex.required_max_dynamic_storage_buffers_per_pipeline_layout(),
        ex.required_max_dynamic_uniform_buffers_per_pipeline_layout(),
        ex.required_max_compute_workgroup_storage_size(),
        ex.required_max_compute_workgroup_size_x(),
        ex.required_max_compute_workgroup_size_y(),
        ex.required_max_compute_workgroup_size_z(),
        ex.required_max_compute_invocations_per_workgroup(),
        ex.required_max_compute_workgroups_per_dimension(),
    ]
}

impl GpuRuntimeBudget {
    fn actual_u32_limits(&self) -> [u32; 12] {
        [
            self.max_bind_groups,
            self.max_bindings_per_bind_group,
            self.max_storage_buffers_per_shader_stage,
            self.max_uniform_buffers_per_shader_stage,
            self.max_dynamic_storage_buffers_per_pipeline_layout,
            self.max_dynamic_uniform_buffers_per_pipeline_layout,
            self.max_compute_workgroup_storage_size,
            self.max_compute_workgroup_size_x,
            self.max_compute_workgroup_size_y,
            self.max_compute_workgroup_size_z,
            self.max_compute_invocations_per_workgroup,
            self.max_compute_workgroups_per_dimension,
        ]
    }

    pub(crate) fn from_device(
        profile: GpuRuntimeProfile,
        features: wgpu::Features,
        limits: &wgpu::Limits,
        adapter_limits_digest: [u64; 4],
    ) -> ContractResult<Self> {
        profile.validate_contract()?;
        let ex = BrainCapacityClass::n512().execution().to_owned();
        let budget = Self {
            schema_version: ADMISSION_SCHEMA_VERSION,
            profile_id: profile.profile_id,
            gpu_layout_version: ex.gpu_layout_version(),
            required_limits_schema_version: ex.required_limits_schema_version(),
            logical_neural_heap_budget_bytes: profile.logical_neural_heap_budget_bytes,
            physical_allocation_ceiling_bytes: profile.physical_allocation_ceiling_bytes,
            max_hot_brains: profile.max_hot_brains,
            max_in_flight_batches: profile.max_in_flight_batches,
            growth_chunk_slots: profile.growth_chunk_slots,
            storage_alignment_bytes: limits.min_storage_buffer_offset_alignment,
            uniform_alignment_bytes: limits.min_uniform_buffer_offset_alignment,
            copy_buffer_alignment_bytes: ex.copy_buffer_alignment_bytes(),
            copy_bytes_per_row_alignment: ex.copy_bytes_per_row_alignment(),
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_bind_groups: limits.max_bind_groups,
            max_bindings_per_bind_group: limits.max_bindings_per_bind_group,
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_uniform_buffers_per_shader_stage: limits.max_uniform_buffers_per_shader_stage,
            max_dynamic_storage_buffers_per_pipeline_layout: limits.max_dynamic_storage_buffers_per_pipeline_layout,
            max_dynamic_uniform_buffers_per_pipeline_layout: limits.max_dynamic_uniform_buffers_per_pipeline_layout,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: limits.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: limits.max_compute_workgroup_size_z,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            required_feature_mask_words: ex.required_feature_mask_words(),
            required_feature_mask: ex.required_feature_mask(),
            available_feature_mask: u64::from(features.contains(wgpu::Features::TIMESTAMP_QUERY)),
            profile_digest: profile.canonical_digest()?,
            adapter_limits_digest,
        };
        for capacity in BrainCapacityClass::production_classes() {
            budget.validate_for(capacity.execution())?;
        }
        Ok(budget)
    }

    pub fn validate_for(&self, ex: &BrainExecutionBudget) -> ContractResult<()> {
        reject_if(
            self.schema_version != ADMISSION_SCHEMA_VERSION
                || self.profile_id == 0
                || self.gpu_layout_version != ex.gpu_layout_version()
                || self.required_limits_schema_version != ex.required_limits_schema_version()
                || self.logical_neural_heap_budget_bytes == 0
                || self.physical_allocation_ceiling_bytes == 0
                || self.max_hot_brains == 0
                || self.max_in_flight_batches == 0
                || self.growth_chunk_slots == 0
                || u32::from(self.growth_chunk_slots) > self.max_hot_brains
                || self.required_feature_mask_words != 1
                || self.required_feature_mask_words != ex.required_feature_mask_words()
                || self.required_feature_mask != ex.required_feature_mask()
                || self.available_feature_mask & self.required_feature_mask != self.required_feature_mask
                || self.max_buffer_size < ex.required_max_buffer_size()
                || self.max_storage_buffer_binding_size < ex.required_max_storage_buffer_binding_size()
                || self.actual_u32_limits().into_iter().zip(required_u32_limits(ex)).any(|(a, r)| a < r)
                || self.storage_alignment_bytes > ex.storage_offset_alignment_bytes()
                || self.uniform_alignment_bytes > ex.uniform_offset_alignment_bytes()
                || self.copy_buffer_alignment_bytes != ex.copy_buffer_alignment_bytes()
                || self.copy_bytes_per_row_alignment != ex.copy_bytes_per_row_alignment()
                || self.profile_digest == [0; 4]
                || self.adapter_limits_digest == [0; 4],
            ERR_UNAVAIL,
        )
    }

    pub fn required_features_digest(&self) -> ContractResult<[u64; 4]> {
        bail_if!(self.required_feature_mask_words != 1 || self.required_feature_mask == 0, ERR_UNAVAIL);
        let mut d = CanonicalDigestBuilder::new(REQUIRED_FEATURES_DIGEST_DOMAIN);
        d.write_u8(self.required_feature_mask_words);
        d.write_u64(self.required_feature_mask);
        Ok(d.finish256())
    }

    pub fn required_limits_digest_for(&self, ex: &BrainExecutionBudget) -> ContractResult<[u64; 4]> {
        self.validate_for(ex)?;
        let mut d = CanonicalDigestBuilder::new(REQUIRED_LIMITS_DIGEST_DOMAIN);
        d.write_u16(ex.required_limits_schema_version());
        d.write_u16(ex.gpu_layout_version());
        for v in [
            ex.storage_offset_alignment_bytes(),
            ex.uniform_offset_alignment_bytes(),
            ex.copy_buffer_alignment_bytes(),
            ex.copy_bytes_per_row_alignment(),
        ] {
            d.write_u32(v);
        }
        d.write_u64(ex.required_max_buffer_size());
        d.write_u64(ex.required_max_storage_buffer_binding_size());
        for v in required_u32_limits(ex) {
            d.write_u32(v);
        }
        Ok(d.finish256())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSlotComponentBytes {
    pub immutable_topology_bytes: u64,
    pub activation_bytes: u64,
    pub learning_bytes: u64,
    pub candidate_and_memory_bytes: u64,
    pub diagnostic_and_readback_bytes: u64,
    pub staging_bytes: u64,
}

impl GpuSlotComponentBytes {
    pub fn checked_sum(self) -> Option<u64> {
        [
            self.immutable_topology_bytes,
            self.activation_bytes,
            self.learning_bytes,
            self.candidate_and_memory_bytes,
            self.diagnostic_and_readback_bytes,
            self.staging_bytes,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuSlotAllocationReceipt {
    pub schema_version: u16,
    pub class_id_raw: u16,
    pub immutable_topology_bytes: u64,
    pub activation_bytes: u64,
    pub learning_bytes: u64,
    pub candidate_and_memory_bytes: u64,
    pub diagnostic_and_readback_bytes: u64,
    pub staging_bytes: u64,
    pub alignment_padding_bytes: u64,
    pub shared_class_bytes: u64,
    pub logical_slot_commit_bytes: u64,
}

impl GpuSlotAllocationReceipt {
    pub const fn per_slot_component_bytes(self) -> GpuSlotComponentBytes {
        GpuSlotComponentBytes {
            immutable_topology_bytes: self.immutable_topology_bytes,
            activation_bytes: self.activation_bytes,
            learning_bytes: self.learning_bytes,
            candidate_and_memory_bytes: self.candidate_and_memory_bytes,
            diagnostic_and_readback_bytes: self.diagnostic_and_readback_bytes,
            staging_bytes: self.staging_bytes,
        }
    }

    pub fn validate_contract(&self) -> ContractResult<()> {
        BrainCapacityClass::production_for_id(alife_core::BrainClassId(self.class_id_raw))?;
        reject_if(
            self.schema_version != ADMISSION_SCHEMA_VERSION
                || [
                    self.immutable_topology_bytes,
                    self.activation_bytes,
                    self.learning_bytes,
                    self.candidate_and_memory_bytes,
                    self.diagnostic_and_readback_bytes,
                    self.staging_bytes,
                    self.shared_class_bytes,
                ]
                .contains(&0)
                || self.per_slot_component_bytes().checked_sum() != Some(self.logical_slot_commit_bytes),
            ERR_UNAVAIL,
        )
    }

    pub(crate) fn new(
        class_id_raw: u16,
        c: GpuSlotComponentBytes,
        alignment_padding_bytes: u64,
        shared_class_bytes: u64,
    ) -> ContractResult<Self> {
        let receipt = Self {
            schema_version: ADMISSION_SCHEMA_VERSION,
            class_id_raw,
            immutable_topology_bytes: c.immutable_topology_bytes,
            activation_bytes: c.activation_bytes,
            learning_bytes: c.learning_bytes,
            candidate_and_memory_bytes: c.candidate_and_memory_bytes,
            diagnostic_and_readback_bytes: c.diagnostic_and_readback_bytes,
            staging_bytes: c.staging_bytes,
            alignment_padding_bytes,
            shared_class_bytes,
            logical_slot_commit_bytes: c.checked_sum().ok_or(ERR_UNAVAIL)?,
        };
        receipt.validate_contract()?;
        Ok(receipt)
    }
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuAllocationEventKind {
    AdmitFromNewChunk = 1,
    AdmitFromRetainedSlot = 2,
    ReleaseToRetainedSlot = 3,
    ReleaseAndDropEmptyChunk = 4,
    ReplaceCuratedCohort = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAllocationEventReceipt {
    pub schema_version: u16,
    pub event_kind_raw: u16,
    pub class_id_raw: u16,
    pub handle_slot: u32,
    pub handle_generation: u32,
    pub logical_committed_before_bytes: u64,
    pub logical_committed_after_bytes: u64,
    pub physical_allocated_before_bytes: u64,
    pub physical_allocated_after_bytes: u64,
    pub physical_unused_before_bytes: u64,
    pub physical_unused_after_bytes: u64,
    pub physical_shared_before_bytes: u64,
    pub physical_shared_after_bytes: u64,
    pub event_digest: [u64; 4],
}

impl GpuAllocationEventReceipt {
    pub(crate) fn new(
        kind: GpuAllocationEventKind,
        class_id_raw: u16,
        handle_slot: u32,
        handle_generation: u32,
        before: &GpuAdmissionReceipt,
        after: &GpuAdmissionReceipt,
    ) -> ContractResult<Self> {
        let mut r = Self {
            schema_version: ADMISSION_SCHEMA_VERSION,
            event_kind_raw: kind as u16,
            class_id_raw,
            handle_slot,
            handle_generation,
            logical_committed_before_bytes: before.logical_committed_bytes,
            logical_committed_after_bytes: after.logical_committed_bytes,
            physical_allocated_before_bytes: before.physical_allocated_bytes,
            physical_allocated_after_bytes: after.physical_allocated_bytes,
            physical_unused_before_bytes: before.physical_unused_retained_bytes,
            physical_unused_after_bytes: after.physical_unused_retained_bytes,
            physical_shared_before_bytes: before.physical_shared_bytes,
            physical_shared_after_bytes: after.physical_shared_bytes,
            event_digest: [0; 4],
        };
        r.event_digest = r.recompute_digest();
        Ok(r)
    }

    pub fn validate_contract(&self) -> ContractResult<()> {
        BrainCapacityClass::production_for_id(alife_core::BrainClassId(self.class_id_raw))?;
        let valid = match self.event_kind_raw {
            v if v == GpuAllocationEventKind::AdmitFromNewChunk as u16 => {
                self.logical_committed_after_bytes > self.logical_committed_before_bytes
                    && self.physical_allocated_after_bytes > self.physical_allocated_before_bytes
            }
            v if v == GpuAllocationEventKind::AdmitFromRetainedSlot as u16 => {
                self.logical_committed_after_bytes > self.logical_committed_before_bytes
                    && self.physical_allocated_after_bytes == self.physical_allocated_before_bytes
                    && self.physical_unused_after_bytes < self.physical_unused_before_bytes
            }
            v if v == GpuAllocationEventKind::ReleaseToRetainedSlot as u16 => {
                self.logical_committed_after_bytes < self.logical_committed_before_bytes
                    && self.physical_allocated_after_bytes == self.physical_allocated_before_bytes
                    && self.physical_unused_after_bytes > self.physical_unused_before_bytes
            }
            v if v == GpuAllocationEventKind::ReleaseAndDropEmptyChunk as u16 => {
                self.logical_committed_after_bytes < self.logical_committed_before_bytes
                    && self.physical_allocated_after_bytes < self.physical_allocated_before_bytes
                    && self.physical_unused_after_bytes <= self.physical_unused_before_bytes
            }
            v if v == GpuAllocationEventKind::ReplaceCuratedCohort as u16 => {
                let before = self.logical_committed_before_bytes.checked_add(self.physical_unused_before_bytes);
                let after = self.logical_committed_after_bytes.checked_add(self.physical_unused_after_bytes);
                self.class_id_raw == BrainCapacityClass::N512_ID.raw()
                    && self.logical_committed_after_bytes > 0
                    && self.logical_committed_after_bytes <= self.physical_unused_before_bytes
                    && self.physical_allocated_after_bytes == self.physical_allocated_before_bytes
                    && self.physical_shared_after_bytes == self.physical_shared_before_bytes
                    && before == after
                    && before
                        .and_then(|b| b.checked_add(self.physical_shared_before_bytes))
                        .is_some_and(|b| b <= self.physical_allocated_before_bytes)
            }
            _ => false,
        };
        reject_if(
            self.schema_version != ADMISSION_SCHEMA_VERSION
                || self.handle_generation == 0
                || !valid
                || self.event_digest != self.recompute_digest(),
            ERR_UNAVAIL,
        )
    }

    fn reconciles_after(&self, r: &GpuAdmissionReceipt) -> bool {
        (
            self.logical_committed_after_bytes,
            self.physical_allocated_after_bytes,
            self.physical_unused_after_bytes,
            self.physical_shared_after_bytes,
        ) == (
            r.logical_committed_bytes,
            r.physical_allocated_bytes,
            r.physical_unused_retained_bytes,
            r.physical_shared_bytes,
        )
    }

    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(ALLOCATION_EVENT_DIGEST_DOMAIN);
        for v in [self.schema_version, self.event_kind_raw, self.class_id_raw] {
            d.write_u16(v);
        }
        d.write_u32(self.handle_slot);
        d.write_u32(self.handle_generation);
        for v in [
            self.logical_committed_before_bytes,
            self.logical_committed_after_bytes,
            self.physical_allocated_before_bytes,
            self.physical_allocated_after_bytes,
            self.physical_unused_before_bytes,
            self.physical_unused_after_bytes,
            self.physical_shared_before_bytes,
            self.physical_shared_after_bytes,
        ] {
            d.write_u64(v);
        }
        d.finish256()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdmissionReceipt {
    pub schema_version: u16,
    pub runtime: GpuRuntimeBudget,
    pub logical_committed_bytes: u64,
    pub logical_available_bytes: u64,
    pub physical_allocated_bytes: u64,
    pub physical_unused_retained_bytes: u64,
    pub physical_shared_bytes: u64,
    pub physical_alignment_slack_bytes: u64,
    pub peak_logical_committed_bytes: u64,
    pub peak_physical_allocated_bytes: u64,
    pub live_brains: u32,
    pub max_hot_brains: u32,
    pub allocation_generation: u64,
    pub last_event: Option<GpuAllocationEventReceipt>,
}

impl GpuAdmissionReceipt {
    pub(crate) fn empty(runtime: GpuRuntimeBudget) -> Self {
        Self {
            schema_version: ADMISSION_SCHEMA_VERSION,
            runtime,
            logical_committed_bytes: 0,
            logical_available_bytes: runtime.logical_neural_heap_budget_bytes,
            physical_allocated_bytes: 0,
            physical_unused_retained_bytes: 0,
            physical_shared_bytes: 0,
            physical_alignment_slack_bytes: 0,
            peak_logical_committed_bytes: 0,
            peak_physical_allocated_bytes: 0,
            live_brains: 0,
            max_hot_brains: runtime.max_hot_brains,
            allocation_generation: 0,
            last_event: None,
        }
    }

    pub fn validate_contract(&self) -> ContractResult<()> {
        let physical_sum = [
            self.physical_shared_bytes,
            self.logical_committed_bytes,
            self.physical_unused_retained_bytes,
            self.physical_alignment_slack_bytes,
        ]
        .into_iter()
        .try_fold(0_u64, u64::checked_add);
        reject_if(
            self.schema_version != ADMISSION_SCHEMA_VERSION
                || self.max_hot_brains != self.runtime.max_hot_brains
                || self.live_brains > self.max_hot_brains
                || self.logical_committed_bytes > self.runtime.logical_neural_heap_budget_bytes
                || self.runtime.logical_neural_heap_budget_bytes.checked_sub(self.logical_committed_bytes)
                    != Some(self.logical_available_bytes)
                || physical_sum != Some(self.physical_allocated_bytes)
                || self.physical_allocated_bytes > self.runtime.physical_allocation_ceiling_bytes
                || self.peak_logical_committed_bytes < self.logical_committed_bytes
                || self.peak_physical_allocated_bytes < self.physical_allocated_bytes
                || (self.allocation_generation == 0) != self.last_event.is_none()
                || self
                    .last_event
                    .as_ref()
                    .is_some_and(|e| e.validate_contract().is_err() || !e.reconciles_after(self)),
            ERR_UNAVAIL,
        )
    }
}
