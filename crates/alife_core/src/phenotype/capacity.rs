//! Canonical production capacity and GPU ABI budgets.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{BrainClassId, CanonicalDigestBuilder, ScaffoldContractError, CANDIDATE_FEATURE_COUNT};

const CAPACITY_SCHEMA_VERSION: u16 = 1;
const GPU_LAYOUT_VERSION: u16 = 4;
const REQUIRED_LIMITS_SCHEMA_VERSION: u16 = 1;
const CAPACITY_DIGEST_DOMAIN: &[u8] = b"alife.brain.capacity.v1";
/// Engine-neutral production GPU capability bit for timestamp queries.
///
/// Backend-specific feature layouts are deliberately not serialized into core
/// contracts. GPU backends map their native timestamp-query capability to bit
/// zero before admission evidence is created.
pub const REQUIRED_GPU_FEATURE_MASK: u64 = 1;

// Field order is part of both the serialized GPU ABI and its canonical digest.
// Only BrainCapacityClass admits the wire data, after comparing all limits.
macro_rules! execution_budget {
    ($($field:ident: $ty:ty => $write:ident,)+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
        pub struct BrainExecutionBudget {
            $($field: $ty,)+
        }

        #[derive(Debug, Deserialize)]
        struct BrainExecutionBudgetWire {
            $($field: $ty,)+
        }

        impl From<BrainExecutionBudgetWire> for BrainExecutionBudget {
            fn from(wire: BrainExecutionBudgetWire) -> Self {
                Self { $($field: wire.$field,)+ }
            }
        }

        impl BrainExecutionBudget {
            fn write_canonical(&self, digest: &mut CanonicalDigestBuilder) {
                $(digest.$write(self.$field);)+
            }
        }
    };
}

execution_budget! {
    schema_version: u16 => write_u16,
    gpu_layout_version: u16 => write_u16,
    max_neurons: u32 => write_u32,
    max_total_synapses: u32 => write_u32,
    max_recurrent_synapses: u32 => write_u32,
    max_action_decoder_synapses: u32 => write_u32,
    max_memory_decoder_synapses: u32 => write_u32,
    max_active_tiles: u32 => write_u32,
    max_candidates: u16 => write_u16,
    max_object_slots: u16 => write_u16,
    max_memory_context_records: u16 => write_u16,
    min_microsteps: u8 => write_u8,
    max_microsteps: u8 => write_u8,
    max_replay_events: u32 => write_u32,
    max_replay_eligibility_samples: u32 => write_u32,
    max_compact_readback_bytes: u32 => write_u32,
    microtile_edge: u16 => write_u16,
    supertile_edge: u16 => write_u16,
    candidate_feature_count: u16 => write_u16,
    max_decoder_input_lanes: u16 => write_u16,
    required_limits_schema_version: u16 => write_u16,
    required_feature_mask_words: u8 => write_u8,
    required_feature_mask: u64 => write_u64,
    required_max_buffer_size: u64 => write_u64,
    required_max_storage_buffer_binding_size: u64 => write_u64,
    required_max_bind_groups: u32 => write_u32,
    required_max_bindings_per_bind_group: u32 => write_u32,
    required_max_storage_buffers_per_shader_stage: u32 => write_u32,
    required_max_uniform_buffers_per_shader_stage: u32 => write_u32,
    required_max_dynamic_storage_buffers_per_pipeline_layout: u32 => write_u32,
    required_max_dynamic_uniform_buffers_per_pipeline_layout: u32 => write_u32,
    required_max_compute_workgroup_storage_size: u32 => write_u32,
    required_max_compute_workgroup_size_x: u32 => write_u32,
    required_max_compute_workgroup_size_y: u32 => write_u32,
    required_max_compute_workgroup_size_z: u32 => write_u32,
    required_max_compute_invocations_per_workgroup: u32 => write_u32,
    required_max_compute_workgroups_per_dimension: u32 => write_u32,
    storage_offset_alignment_bytes: u32 => write_u32,
    uniform_offset_alignment_bytes: u32 => write_u32,
    copy_buffer_alignment_bytes: u32 => write_u32,
    copy_bytes_per_row_alignment: u32 => write_u32,
}

impl BrainExecutionBudget {
    #[allow(clippy::too_many_arguments)]
    const fn production(
        max_neurons: u32,
        max_total_synapses: u32,
        max_recurrent_synapses: u32,
        max_action_decoder_synapses: u32,
        max_memory_decoder_synapses: u32,
        max_active_tiles: u32,
        max_replay_events: u32,
        max_replay_eligibility_samples: u32,
    ) -> Self {
        Self {
            schema_version: CAPACITY_SCHEMA_VERSION,
            gpu_layout_version: GPU_LAYOUT_VERSION,
            max_neurons,
            max_total_synapses,
            max_recurrent_synapses,
            max_action_decoder_synapses,
            max_memory_decoder_synapses,
            max_active_tiles,
            max_candidates: 32,
            max_object_slots: 16,
            max_memory_context_records: 16,
            min_microsteps: 2,
            max_microsteps: 4,
            max_replay_events,
            max_replay_eligibility_samples,
            max_compact_readback_bytes: 64,
            microtile_edge: 16,
            supertile_edge: 128,
            candidate_feature_count: CANDIDATE_FEATURE_COUNT as u16,
            max_decoder_input_lanes: 64,
            required_limits_schema_version: REQUIRED_LIMITS_SCHEMA_VERSION,
            required_feature_mask_words: 1,
            required_feature_mask: REQUIRED_GPU_FEATURE_MASK,
            required_max_buffer_size: 268_435_456,
            required_max_storage_buffer_binding_size: 134_217_728,
            required_max_bind_groups: 4,
            required_max_bindings_per_bind_group: 1_000,
            required_max_storage_buffers_per_shader_stage: 8,
            required_max_uniform_buffers_per_shader_stage: 12,
            required_max_dynamic_storage_buffers_per_pipeline_layout: 4,
            required_max_dynamic_uniform_buffers_per_pipeline_layout: 8,
            required_max_compute_workgroup_storage_size: 16_352,
            required_max_compute_workgroup_size_x: 256,
            required_max_compute_workgroup_size_y: 256,
            required_max_compute_workgroup_size_z: 64,
            required_max_compute_invocations_per_workgroup: 256,
            required_max_compute_workgroups_per_dimension: 65_535,
            storage_offset_alignment_bytes: 256,
            uniform_offset_alignment_bytes: 256,
            copy_buffer_alignment_bytes: 4,
            copy_bytes_per_row_alignment: 256,
        }
    }
    copy_getters! {
        schema_version: u16,
        gpu_layout_version: u16,
        max_neurons: u32,
        max_total_synapses: u32,
        max_recurrent_synapses: u32,
        max_action_decoder_synapses: u32,
        max_memory_decoder_synapses: u32,
        max_active_tiles: u32,
        max_candidates: u16,
        max_object_slots: u16,
        max_memory_context_records: u16,
    }
    pub const fn microstep_range(&self) -> (u8, u8) {
        (self.min_microsteps, self.max_microsteps)
    }
    copy_getters! {
        max_replay_events: u32,
        max_replay_eligibility_samples: u32,
        max_compact_readback_bytes: u32,
        microtile_edge: u16,
        supertile_edge: u16,
        candidate_feature_count: u16,
        max_decoder_input_lanes: u16,
        required_limits_schema_version: u16,
        required_feature_mask_words: u8,
        required_feature_mask: u64,
        required_max_buffer_size: u64,
        required_max_storage_buffer_binding_size: u64,
        required_max_bind_groups: u32,
        required_max_bindings_per_bind_group: u32,
        required_max_storage_buffers_per_shader_stage: u32,
        required_max_uniform_buffers_per_shader_stage: u32,
        required_max_dynamic_storage_buffers_per_pipeline_layout: u32,
        required_max_dynamic_uniform_buffers_per_pipeline_layout: u32,
        required_max_compute_workgroup_storage_size: u32,
        required_max_compute_workgroup_size_x: u32,
        required_max_compute_workgroup_size_y: u32,
        required_max_compute_workgroup_size_z: u32,
        required_max_compute_invocations_per_workgroup: u32,
        required_max_compute_workgroups_per_dimension: u32,
        storage_offset_alignment_bytes: u32,
        uniform_offset_alignment_bytes: u32,
        copy_buffer_alignment_bytes: u32,
        copy_bytes_per_row_alignment: u32,
    }
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        let canonical = BrainCapacityClass::supported_classes();
        if canonical.iter().any(|capacity| capacity.execution == *self) {
            Ok(())
        } else {
            Err(ScaffoldContractError::PhenotypeCompile)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BrainCapacityClass {
    id: BrainClassId,
    execution: BrainExecutionBudget,
}

impl BrainCapacityClass {
    pub const N512_ID: BrainClassId = BrainClassId(1);
    pub const N1024_ID: BrainClassId = BrainClassId(2);
    pub const N2048_ID: BrainClassId = BrainClassId(3);
    pub const N4096_RESEARCH_ID: BrainClassId = BrainClassId(4);
    pub const fn n512() -> Self {
        Self {
            id: Self::N512_ID,
            execution: BrainExecutionBudget::production(512, 8_192, 6_144, 1_024, 1_024, 64, 32, 2_048),
        }
    }
    pub const fn n1024() -> Self {
        Self {
            id: Self::N1024_ID,
            execution: BrainExecutionBudget::production(1_024, 16_384, 12_288, 2_048, 2_048, 128, 64, 4_096),
        }
    }
    pub const fn n2048() -> Self {
        // The fixed genetic layout fills 32,768 synapses. Reserve physical GPU
        // room for the bounded lifetime structural edges without changing the
        // inherited foundation coordinates.
        const STRUCTURAL_RESERVE: u32 = crate::MAX_STRUCTURAL_EDGES as u32;
        Self {
            id: Self::N2048_ID,
            execution: BrainExecutionBudget::production(
                2_048,
                32_768 + STRUCTURAL_RESERVE,
                24_576 + STRUCTURAL_RESERVE,
                4_096,
                4_096,
                192,
                128,
                8_192,
            ),
        }
    }
    pub const fn n4096_research() -> Self {
        const STRUCTURAL_RESERVE: u32 = crate::MAX_STRUCTURAL_EDGES as u32;
        Self {
            id: Self::N4096_RESEARCH_ID,
            execution: BrainExecutionBudget::production(
                4_096,
                65_536 + STRUCTURAL_RESERVE,
                49_152 + STRUCTURAL_RESERVE,
                8_192,
                8_192,
                384,
                256,
                16_384,
            ),
        }
    }
    pub fn production_for_id(id: BrainClassId) -> Result<Self, ScaffoldContractError> {
        match id {
            Self::N512_ID => Ok(Self::n512()),
            Self::N1024_ID => Ok(Self::n1024()),
            Self::N2048_ID => Ok(Self::n2048()),
            _ => Err(ScaffoldContractError::UnsupportedProductionBrainClass),
        }
    }

    /// Returns every GPU layout understood by this build, including explicitly
    /// unpromoted research classes.
    pub fn supported_for_id(id: BrainClassId) -> Result<Self, ScaffoldContractError> {
        match id {
            Self::N4096_RESEARCH_ID => Ok(Self::n4096_research()),
            _ => Self::production_for_id(id),
        }
    }
    pub const fn supported_classes() -> [Self; 4] {
        [Self::n512(), Self::n1024(), Self::n2048(), Self::n4096_research()]
    }
    pub const fn production_classes() -> [Self; 3] {
        [Self::n512(), Self::n1024(), Self::n2048()]
    }
    pub const fn id(&self) -> BrainClassId {
        self.id
    }
    pub const fn execution(&self) -> &BrainExecutionBudget {
        &self.execution
    }
    pub fn canonical_digest(&self) -> [u64; 4] {
        let mut digest = CanonicalDigestBuilder::new(CAPACITY_DIGEST_DOMAIN);
        digest.write_u16(self.id.raw());
        self.execution.write_canonical(&mut digest);
        digest.finish256()
    }
    pub fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        let canonical = Self::supported_for_id(self.id)?;
        if *self != canonical {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        self.execution.validate_contract()
    }
}

#[derive(Debug, Deserialize)]
struct BrainCapacityClassWire {
    id: BrainClassId,
    execution: BrainExecutionBudgetWire,
}

impl<'de> Deserialize<'de> for BrainCapacityClass {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = BrainCapacityClassWire::deserialize(deserializer)?;
        let canonical = Self::supported_for_id(wire.id).map_err(D::Error::custom)?;
        let execution = BrainExecutionBudget::from(wire.execution);
        if execution != *canonical.execution() {
            return Err(D::Error::custom("noncanonical brain execution budget"));
        }
        Ok(canonical)
    }
}
