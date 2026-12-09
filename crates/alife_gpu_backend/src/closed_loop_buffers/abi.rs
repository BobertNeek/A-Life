use bytemuck::{Pod, Zeroable};

use super::GpuClosedLoopError;

pub const GPU_PERCEPTION_HEADER_BYTES: usize = 64;
pub const GPU_BRAIN_SLOT_RECORD_BYTES: usize = 144;
pub const GPU_CANDIDATE_RECORD_BYTES: usize = 32;
pub const GPU_SELECTION_RECORD_BYTES: usize = 64;
pub const GPU_SPEECH_PAYLOAD_RECORD_BYTES: usize = 16;
/// Six fixed channel slots fit in the two reserved words without changing the
/// closed-loop readback size. Slots 1 and 5 are reserved by the current world
/// adapter for orientation and species-specific channels.
pub const GPU_MOTOR_CHANNEL_SLOT_COUNT: usize = 6;
/// Exact number of storage-buffer bindings shared by every production neural pass.
pub const GPU_CLOSED_LOOP_STORAGE_BINDINGS: u32 = 7;
/// Exact executable ordering/layout ABI understood by the current closed-loop shaders.
pub const GPU_CLOSED_LOOP_LAYOUT_VERSION: u32 = 4;
pub const GPU_SLEEP_PARAMETER_SCHEMA_VERSION: u32 = 1;
pub const GPU_NO_EXTENSION_SENTINEL: u32 = u32::MAX;
pub const GPU_DENDRITIC_BRANCH_RECORD_WORDS: u32 = 8;
pub const GPU_DENDRITIC_INPUT_RECORD_WORDS: u32 = 4;
pub const GPU_VNEXT_MAGIC_V1: u32 = 0x564e_0001;
pub const GPU_VNEXT_CONFIG_WORDS: u32 = 16;
pub const GPU_VNEXT_SPARSE_EDGE_WORDS: u32 = 4;
pub const GPU_VNEXT_MAX_SPARSE_EDGES: u32 = alife_core::MAX_VNEXT_SPARSE_EDGES as u32;
pub const GPU_VNEXT_KV_WORDS: u32 = alife_core::VNEXT_KV_LEN as u32;
pub const GPU_VNEXT_SCRATCH_WORDS: u32 = 16;
pub const GPU_VNEXT_STATE_WORDS: u32 = GPU_VNEXT_KV_WORDS + GPU_VNEXT_SCRATCH_WORDS;
pub const CLOSED_LOOP_ABI_WGSL: &str = include_str!("../../shaders/closed_loop_abi.wgsl");

macro_rules! gpu_record {
    ($(#[$meta:meta])* $name:ident { $($field:ident : $ty:ty),+ $(,)? }) => {
        $(#[$meta])*
        #[repr(C, align(16))]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
        pub struct $name { $(pub $field: $ty),+ }

        impl $name {
            pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
                let expected = std::mem::size_of::<Self>() / 4;
                if words.len() != expected { return Err(GpuClosedLoopError::MalformedUpload); }
                Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
            }

            pub fn words(&self) -> &[u32] { bytemuck::cast_slice(std::slice::from_ref(self)) }
        }
    };
}

gpu_record!(GpuPerceptionHeader {
    schema_version: u32,
    class_id: u32,
    slot: u32,
    slot_generation: u32,
    neuron_count: u32,
    candidate_count: u32,
    microstep_count: u32,
    active_activation_side: u32,
    tick_lo: u32,
    tick_hi: u32,
    sensory_offset: u32,
    candidate_offset: u32,
    brain_slot_index: u32,
    dispatch_generation_lo: u32,
    dispatch_generation_hi: u32,
    reserved: u32
});
gpu_record!(GpuBrainSlotRecord {
    schema_version: u32,
    class_id: u32,
    slot: u32,
    slot_generation: u32,
    neuron_count: u32,
    microstep_count: u32,
    synapse_count: u32,
    recurrent_synapse_count: u32,
    encoder_plan_offset: u32,
    neuron_dynamics_offset: u32,
    projection_offset: u32,
    route_metadata_offset: u32,
    target_offsets_offset: u32,
    source_indices_offset: u32,
    route_indices_offset: u32,
    decoder_plan_offset: u32,
    decoder_family_offset: u32,
    decoder_weight_indices_offset: u32,
    genetic_weight_offset: u32,
    alpha_offset: u32,
    activation_a_offset: u32,
    activation_b_offset: u32,
    accumulator_offset: u32,
    lifetime_weight_offset: u32,
    fast_weight_offset: u32,
    recurrent_eligibility_offset: u32,
    decoder_eligibility_offset: u32,
    encoded_input_offset: u32,
    candidate_logit_offset: u32,
    diagnostic_offset: u32,
    selection_offset: u32,
    neuron_homeostasis_offset: u32,
    extension_record_offset: u32,
    reserved: [u32; 3]
});
gpu_record!(GpuPhenotypeIdentityRecord {
    phenotype_hash: [u32; 8]
});
gpu_record!(GpuCandidateRecord {
    action_id: u32,
    kind: u32,
    family: u32,
    candidate_index: u32,
    feature_offset: u32,
    observation_slot_or_max: u32,
    confidence_q16: u32,
    effort_q16: u32
});
gpu_record!(GpuSelectionRecord {
    slot: u32,
    slot_generation: u32,
    candidate_index: u32,
    logit_bits: u32,
    confidence_q16: u32,
    status: u32,
    active_tiles: u32,
    active_synapses: u32,
    finite_rejections: u32,
    dispatch_generation_lo: u32,
    dispatch_generation_hi: u32,
    active_activation_side: u32,
    dendritic_branches_evaluated: u32,
    dendritic_inputs_evaluated: u32,
    dendritic_gated_branches: u32,
    structural_edges_evaluated: u32
});
gpu_record!(GpuSpeechPayloadRecord {
    packed_header_and_tokens: u32,
    packed_tokens_and_confidence: u32,
    reserved: [u32; 2]
});

impl GpuSpeechPayloadRecord {
    pub fn factorized_motor_candidates(&self) -> [u16; GPU_MOTOR_CHANNEL_SLOT_COUNT] {
        let words = self.reserved;
        let mut candidates = [0_u16; GPU_MOTOR_CHANNEL_SLOT_COUNT];
        for (index, candidate) in candidates.iter_mut().enumerate() {
            let word = words[index / 4];
            *candidate = ((word >> ((index % 4) * 8)) & 0xff) as u16;
        }
        candidates
    }
}
gpu_record!(GpuEncoderPlanRecord {
    schema_version: u32,
    sensor_profile_raw: u32,
    assignment_offset: u32,
    assignment_count: u32,
    target_offsets_offset: u32,
    sensory_lane_count: u32,
    body_lane_count: u32,
    homeostasis_lane_count: u32
});
gpu_record!(GpuEncoderAssignmentRecord {
    source_group_raw: u32,
    source_index: u32,
    target_neuron: u32,
    reserved0: u32,
    scale_bits: u32,
    bias_bits: u32,
    clamp_min_bits: u32,
    clamp_max_bits: u32
});
gpu_record!(GpuNeuronDynamicsRecord {
    bias_bits: u32,
    leak_bits: u32,
    activation_raw: u32,
    homeostatic_gain_bits: u32,
    activity_ema_decay_bits: u32,
    metabolic_decay_bits: u32,
    reserved0: u32,
    reserved1: u32
});
gpu_record!(GpuProjectionRecord {
    route_index: u32,
    source_lobe_raw: u32,
    target_lobe_raw: u32,
    synapse_start: u32,
    synapse_count: u32,
    active_tile_count: u32,
    reserved0: u32,
    reserved1: u32
});
gpu_record!(GpuRouteMetadataRecord {
    route_index: u32,
    projection_type_raw: u32,
    active_tile_policy_raw: u32,
    update_cadence_raw: u32,
    biological_priority_raw: u32,
    delay_microsteps: u32,
    source_start: u32,
    source_count: u32,
    target_start: u32,
    target_count: u32,
    reserved0: u32,
    reserved1: u32
});
gpu_record!(GpuDecoderPlanRecord {
    schema_version: u32,
    motor_start: u32,
    motor_width: u32,
    feature_count: u32,
    flattened_input_lane_count: u32,
    family_offset: u32,
    family_count: u32,
    decoder_synapse_count: u32
});
gpu_record!(GpuDecoderFamilyRecord {
    family_raw: u32,
    bias_bits: u32,
    decoder_synapse_start: u32,
    decoder_synapse_count: u32,
    weight_index_start: u32,
    weight_index_count: u32,
    reserved0: u32,
    reserved1: u32
});
gpu_record!(GpuDecoderWeightIndexRecord {
    global_synapse_id: u32,
    input_lane: u32,
    motor_index: u32,
    reserved0: u32
});
gpu_record!(GpuBrainSlotExtensionRecord {
    schema_version: u32,
    projection_count: u32,
    decoder_synapse_local_start: u32,
    decoder_synapse_count: u32,
    receptor_offset: u32,
    decoder_input_plan_offset: u32,
    decoder_metadata_offset: u32,
    synapse_metadata_offset: u32,
    recurrent_eligibility_bank_1_offset: u32,
    decoder_eligibility_bank_1_offset: u32,
    fast_bank_1_offset: u32,
    lifetime_bank_1_offset: u32,
    sleep_parameter_offset: u32,
    memory_plan_offset: u32,
    memory_weight_map_offset: u32,
    learning_state_offset: u32,
    pending_eligibility_offset: u32,
    replay_plan_identity_offset: u32,
    reserved0: u32,
    reserved1: u32
});
// Slot-local bounded dendritic descriptor. The descriptor and its inputs live
// in the immutable target-major plan heap so a normal recurrent dispatch can
// evaluate them without a CPU neural shadow.
gpu_record!(GpuDendriticBranchRecord {
    target: u32,
    threshold_bits: u32,
    output_gain_bits: u32,
    input_offset: u32,
    input_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32
});
gpu_record!(GpuDendriticInputRecord {
    source: u32,
    weight_bits: u32,
    reserved0: u32,
    reserved1: u32
});
gpu_record!(GpuVNextConfigRecord {
    magic_version: u32,
    flags: u32,
    max_ponder_microsteps: u32,
    ponder_conflict_margin_bits: u32,
    inner_speech_gain_bits: u32,
    kv_decay_bits: u32,
    kv_write_gain_bits: u32,
    kv_read_gain_bits: u32,
    kv_write_gate_neuron: u32,
    kv_reset_gate_neuron: u32,
    consequence_rollout_gain_bits: u32,
    sparse_edge_count: u32,
    semantic_role_gain_bits: u32,
    lexical_mirror_gain_bits: u32,
    reserved: [u32; 2]
});
gpu_record!(GpuVNextSparseEdgeRecord {
    source: u32,
    target: u32,
    weight_bits: u32,
    route: u32
});
gpu_record!(GpuSynapseLearningMetadata {
    global_synapse_id: u32,
    kind: u32,
    source_neuron: u32,
    target_neuron: u32,
    receptor_index: u32,
    eligibility_local_index: u32,
    decoder_metadata_local_or_max: u32,
    reserved: u32
});
gpu_record!(GpuDecoderEligibilityMetadata {
    global_synapse_id: u32,
    decoder_head: u32,
    family: u32,
    input_lane: u32,
    motor_index: u32,
    receptor_index: u32,
    eligibility_local_index: u32,
    reserved: u32
});

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuPlasticityReceptorRecord {
    pub eligibility_decay: f32,
    pub learning_rate: f32,
    pub sleep_replay_rate: f32,
    pub normalization_rate: f32,
    pub receptor_weights: [f32; 8],
    pub fast_min: f32,
    pub fast_max: f32,
    pub reserved: [f32; 2],
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuSleepParameterRecord {
    pub schema_version: u32,
    pub staging_rate: f32,
    pub weight_limit: f32,
    pub fast_decay_rate: f32,
    pub eligibility_reset_policy: u32,
    pub replay_consume_policy: u32,
    pub reserved: [u32; 2],
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, serde::Serialize, serde::Deserialize)]
pub struct GpuReplayEventRecord {
    pub sequence_id: [u32; 2],
    pub originating_tick: [u32; 2],
    pub frame_digest: [u32; 8],
    pub candidate_feature_digest: [u32; 4],
    pub action_id: u32,
    pub family: u32,
    pub prediction_residual: f32,
    pub pain: f32,
    pub homeostatic_improvement: f32,
    pub frustration: f32,
    pub novelty: f32,
    pub social_consequence: f32,
    pub biochemical_appetitive: f32,
    pub biochemical_aversive: f32,
    pub reserved: [u32; 2],
}

impl GpuReplayEventRecord {
    pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
        if words.len() != std::mem::size_of::<Self>() / 4 {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
    }
}

/// Sleep-dispatch row stored in binding 4. Offsets address binding 5 except
/// `completion_offset`, which addresses the slot-local mutable-state heap.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuSleepHeader {
    pub schema_version: u32,
    pub class_id: u32,
    pub slot: u32,
    pub slot_generation: u32,
    pub brain_slot_index: u32,
    pub request_offset: u32,
    pub replay_event_offset: u32,
    pub replay_event_count: u32,
    pub replay_span_offset: u32,
    pub replay_span_count: u32,
    pub replay_sample_offset: u32,
    pub replay_sample_count: u32,
    pub synapse_count: u32,
    pub completion_offset: u32,
    pub job_id_lo: u32,
    pub job_id_hi: u32,
    pub cycle_id_lo: u32,
    pub cycle_id_hi: u32,
    pub flags: u32,
    pub reserved: u32,
}

/// Portable consolidation request mirrored into binding 5 for GPU guards.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuConsolidationRequestRecord {
    pub schema_version: u32,
    pub request_flags: u32,
    pub cycle_id_lo: u32,
    pub cycle_id_hi: u32,
    pub phenotype_hash: [u32; 8],
    pub input_generation_lo: u32,
    pub input_generation_hi: u32,
    pub expected_output_generation_lo: u32,
    pub expected_output_generation_hi: u32,
    pub input_digest: [u32; 8],
    pub replay_digest: [u32; 8],
    pub max_replay_events: u32,
    pub max_replay_eligibility_samples: u32,
    pub request_digest: [u32; 8],
    pub reserved_tail: [u32; 2],
}

gpu_record!(
    #[derive(serde::Serialize, serde::Deserialize)]
    GpuReplaySynapseSpanRecord {
        local_synapse_id: u32,
        sample_start: u32,
        sample_count: u32,
        reserved: u32
    }
);
gpu_record!(GpuSlotLearningStateRecord {
    schema_version: u32,
    active_weight_bank: u32,
    active_eligibility_bank: u32,
    pending_valid: u32,
    active_weight_generation_lo: u32,
    active_weight_generation_hi: u32,
    active_eligibility_generation_lo: u32,
    active_eligibility_generation_hi: u32,
    inactive_eligibility_generation_lo: u32,
    inactive_eligibility_generation_hi: u32,
    replay_generation_lo: u32,
    replay_generation_hi: u32,
    replay_cursor: u32,
    replay_event_count: u32,
    replay_event_capacity: u32,
    replay_sample_capacity: u32,
    replay_span_count: u32,
    replay_event_rows_offset: u32,
    replay_sample_offset: u32,
    replay_span_offset: u32,
    replay_plan_identity_offset: u32,
    pending_eligibility_offset: u32,
    transaction_generation_lo: u32,
    transaction_generation_hi: u32
});
gpu_record!(GpuReplayCaptureIdentityRecord {
    replay_capture_plan_digest: [u32; 8]
});

pub const fn pack_replay_eligibility_sample(event_index: u16, eligibility_q15: i16) -> u32 {
    event_index as u32 | ((eligibility_q15 as u16 as u32) << 16)
}

pub const fn unpack_replay_eligibility_sample(word: u32) -> (u16, i16) {
    (word as u16, (word >> 16) as u16 as i16)
}

impl GpuBrainSlotRecord {
    pub fn validate_slice_a(&self) -> Result<(), GpuClosedLoopError> {
        if self.schema_version != GPU_CLOSED_LOOP_LAYOUT_VERSION
            || !valid_joint_motor_mode(self.reserved[0])
            || self.extension_record_offset == GPU_NO_EXTENSION_SENTINEL
            || self.slot_generation == 0
            || self.microstep_count == 0
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(())
    }
}

/// Explicit extension tag. Zero retains historical global-only eligibility.
pub const GPU_JOINT_SELECTION_V1_MARKER: u32 = 0x4a31_0000;
/// Brain configuration policy only. Packed six-slot selection/eligibility receipts
/// remain V1; their slot meanings and representation have not changed.
pub const GPU_ORIENTATION_LAYOUT_V2_MARKER: u32 = 0x4a32_0000;
pub fn valid_joint_motor_mode(mode: u32) -> bool {
    mode == 0
        || (mode & 0xffff_ff00 == GPU_JOINT_SELECTION_V1_MARKER
            && matches!(mode & 0xff, 1 | 5 | 13 | 29))
        || (mode & 0xffff_ff00 == GPU_ORIENTATION_LAYOUT_V2_MARKER
            && matches!(mode & 0xff, 1 | 3 | 7 | 15 | 31))
}
pub fn pack_joint_motor_candidates(candidates: [u16; 6]) -> [u32; 2] {
    let mut words = [0, GPU_JOINT_SELECTION_V1_MARKER];
    for (slot, encoded) in candidates.into_iter().enumerate() {
        words[slot / 4] |= u32::from(encoded) << ((slot % 4) * 8);
    }
    words
}
