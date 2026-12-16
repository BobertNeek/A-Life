use std::collections::BTreeMap;

use alife_gpu_backend::{
    GpuBrainSlotExtensionRecord, GpuBrainSlotRecord, GpuCandidateRecord, GpuDecoderFamilyRecord, GpuDecoderPlanRecord,
    GpuDecoderWeightIndexRecord, GpuEncoderAssignmentRecord, GpuEncoderPlanRecord, GpuNeuronDynamicsRecord,
    GpuPerceptionHeader, GpuPhenotypeIdentityRecord, GpuProjectionRecord, GpuRouteMetadataRecord, GpuSelectionRecord,
    GpuSlotLearningStateRecord, CLOSED_LOOP_ABI_WGSL, GPU_BRAIN_SLOT_RECORD_BYTES, GPU_CANDIDATE_RECORD_BYTES,
    GPU_CLOSED_LOOP_LAYOUT_VERSION, GPU_PERCEPTION_HEADER_BYTES, GPU_SELECTION_RECORD_BYTES,
};

type ReflectedRecordLayout<'a> = (&'a [(&'a str, u32)], u32);

macro_rules! assert_record_offsets {
    ($record:ty, $expected:ident; $($field:ident),+ $(,)?) => {{
        let actual = [$(
            (stringify!($field), std::mem::offset_of!($record, $field) as u32),
        )+];
        assert_eq!(actual.as_slice(), &$expected, "{} Rust offsets", stringify!($record));
    }};
}

fn assert_pod_zeroable<T: bytemuck::Pod + bytemuck::Zeroable>() {}

fn assert_all_records_pod_zeroable() {
    assert_pod_zeroable::<GpuPerceptionHeader>();
    assert_pod_zeroable::<GpuBrainSlotRecord>();
    assert_pod_zeroable::<GpuPhenotypeIdentityRecord>();
    assert_pod_zeroable::<GpuCandidateRecord>();
    assert_pod_zeroable::<GpuSelectionRecord>();
    assert_pod_zeroable::<GpuEncoderPlanRecord>();
    assert_pod_zeroable::<GpuEncoderAssignmentRecord>();
    assert_pod_zeroable::<GpuNeuronDynamicsRecord>();
    assert_pod_zeroable::<GpuProjectionRecord>();
    assert_pod_zeroable::<GpuRouteMetadataRecord>();
    assert_pod_zeroable::<GpuDecoderPlanRecord>();
    assert_pod_zeroable::<GpuDecoderFamilyRecord>();
    assert_pod_zeroable::<GpuDecoderWeightIndexRecord>();
    assert_pod_zeroable::<GpuBrainSlotExtensionRecord>();
    assert_pod_zeroable::<GpuSlotLearningStateRecord>();
}

#[test]
fn closed_loop_records_have_stable_aligned_sizes_and_offsets() {
    assert_all_records_pod_zeroable();
    assert_eq!(GPU_CLOSED_LOOP_LAYOUT_VERSION, 4);
    assert!(CLOSED_LOOP_ABI_WGSL.contains("const GPU_CLOSED_LOOP_LAYOUT_VERSION:u32 = 4u;"));
    assert!(CLOSED_LOOP_ABI_WGSL.contains("header.dispatch_generation_lo != 0u || header.dispatch_generation_hi != 0u"));
    assert_eq!(std::mem::size_of::<GpuPerceptionHeader>(), GPU_PERCEPTION_HEADER_BYTES);
    assert_eq!(std::mem::size_of::<GpuBrainSlotRecord>(), GPU_BRAIN_SLOT_RECORD_BYTES);
    assert_eq!(std::mem::size_of::<GpuCandidateRecord>(), GPU_CANDIDATE_RECORD_BYTES);
    assert_eq!(std::mem::size_of::<GpuSelectionRecord>(), GPU_SELECTION_RECORD_BYTES);
    assert_eq!(std::mem::size_of::<GpuPhenotypeIdentityRecord>(), 32);
    assert_eq!(GPU_PERCEPTION_HEADER_BYTES, 64);
    assert_eq!(GPU_BRAIN_SLOT_RECORD_BYTES, 144);
    assert_eq!(GPU_CANDIDATE_RECORD_BYTES, 32);
    assert_eq!(GPU_SELECTION_RECORD_BYTES, 64);

    assert_eq!(std::mem::align_of::<GpuPerceptionHeader>(), 16);
    assert_eq!(std::mem::align_of::<GpuBrainSlotRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuCandidateRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuSelectionRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuPhenotypeIdentityRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuEncoderPlanRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuEncoderAssignmentRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuNeuronDynamicsRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuProjectionRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuRouteMetadataRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuDecoderPlanRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuDecoderFamilyRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuDecoderWeightIndexRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuBrainSlotExtensionRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuSlotLearningStateRecord>(), 16);

    assert_eq!(std::mem::size_of::<GpuEncoderPlanRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuEncoderAssignmentRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuNeuronDynamicsRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuProjectionRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuRouteMetadataRecord>(), 48);
    assert_eq!(std::mem::size_of::<GpuDecoderPlanRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuDecoderFamilyRecord>(), 32);
    assert_eq!(std::mem::size_of::<GpuDecoderWeightIndexRecord>(), 16);
    assert_eq!(std::mem::size_of::<GpuBrainSlotExtensionRecord>(), 80);
    assert_eq!(std::mem::size_of::<GpuSlotLearningStateRecord>(), 96);

    assert_record_offsets!(GpuPerceptionHeader, PERCEPTION_FIELDS;
        schema_version, class_id, slot, slot_generation, neuron_count, candidate_count,
        microstep_count, active_activation_side, tick_lo, tick_hi, sensory_offset,
        candidate_offset, brain_slot_index, dispatch_generation_lo, dispatch_generation_hi,
        reserved);
    assert_record_offsets!(GpuBrainSlotRecord, BRAIN_SLOT_FIELDS;
        schema_version, class_id, slot, slot_generation, neuron_count, microstep_count,
        synapse_count, recurrent_synapse_count, encoder_plan_offset, neuron_dynamics_offset,
        projection_offset, route_metadata_offset, target_offsets_offset, source_indices_offset,
        route_indices_offset, decoder_plan_offset, decoder_family_offset,
        decoder_weight_indices_offset, genetic_weight_offset, alpha_offset, activation_a_offset,
        activation_b_offset, accumulator_offset, lifetime_weight_offset, fast_weight_offset,
        recurrent_eligibility_offset, decoder_eligibility_offset, encoded_input_offset,
        candidate_logit_offset, diagnostic_offset, selection_offset, neuron_homeostasis_offset,
        extension_record_offset, reserved);
    assert_record_offsets!(GpuPhenotypeIdentityRecord, IDENTITY_FIELDS; phenotype_hash);
    assert_record_offsets!(GpuCandidateRecord, CANDIDATE_FIELDS;
        action_id, kind, family, candidate_index, feature_offset, observation_slot_or_max,
        confidence_q16, effort_q16);
    assert_record_offsets!(GpuSelectionRecord, SELECTION_FIELDS;
        slot, slot_generation, candidate_index, logit_bits, confidence_q16, status, active_tiles,
        active_synapses, finite_rejections, dispatch_generation_lo, dispatch_generation_hi,
        active_activation_side, dendritic_branches_evaluated, dendritic_inputs_evaluated,
        dendritic_gated_branches, structural_edges_evaluated);
    assert_record_offsets!(GpuEncoderPlanRecord, ENCODER_PLAN_FIELDS;
        schema_version, sensor_profile_raw, assignment_offset, assignment_count,
        target_offsets_offset, sensory_lane_count, body_lane_count, homeostasis_lane_count);
    assert_record_offsets!(GpuEncoderAssignmentRecord, ENCODER_ASSIGNMENT_FIELDS;
        source_group_raw, source_index, target_neuron, reserved0, scale_bits, bias_bits,
        clamp_min_bits, clamp_max_bits);
    assert_record_offsets!(GpuNeuronDynamicsRecord, DYNAMICS_FIELDS;
        bias_bits, leak_bits, activation_raw, homeostatic_gain_bits, activity_ema_decay_bits,
        metabolic_decay_bits, reserved0, reserved1);
    assert_record_offsets!(GpuProjectionRecord, PROJECTION_FIELDS;
        route_index, source_lobe_raw, target_lobe_raw, synapse_start, synapse_count,
        active_tile_count, reserved0, reserved1);
    assert_record_offsets!(GpuRouteMetadataRecord, ROUTE_FIELDS;
        route_index, projection_type_raw, active_tile_policy_raw, update_cadence_raw,
        biological_priority_raw, delay_microsteps, source_start, source_count, target_start,
        target_count, reserved0, reserved1);
    assert_record_offsets!(GpuDecoderPlanRecord, DECODER_PLAN_FIELDS;
        schema_version, motor_start, motor_width, feature_count, flattened_input_lane_count,
        family_offset, family_count, decoder_synapse_count);
    assert_record_offsets!(GpuDecoderFamilyRecord, DECODER_FAMILY_FIELDS;
        family_raw, bias_bits, decoder_synapse_start, decoder_synapse_count, weight_index_start,
        weight_index_count, reserved0, reserved1);
    assert_record_offsets!(GpuDecoderWeightIndexRecord, DECODER_WEIGHT_FIELDS;
        global_synapse_id, input_lane, motor_index, reserved0);
    assert_record_offsets!(GpuBrainSlotExtensionRecord, SLOT_EXTENSION_FIELDS;
        schema_version, projection_count, decoder_synapse_local_start, decoder_synapse_count,
        receptor_offset, decoder_input_plan_offset, decoder_metadata_offset,
        synapse_metadata_offset, recurrent_eligibility_bank_1_offset,
        decoder_eligibility_bank_1_offset, fast_bank_1_offset, lifetime_bank_1_offset,
        sleep_parameter_offset, memory_plan_offset, memory_weight_map_offset,
        learning_state_offset, pending_eligibility_offset, replay_plan_identity_offset,
        reserved0, reserved1);
    assert_record_offsets!(GpuSlotLearningStateRecord, LEARNING_STATE_FIELDS;
        schema_version, active_weight_bank, active_eligibility_bank, pending_valid,
        active_weight_generation_lo, active_weight_generation_hi,
        active_eligibility_generation_lo, active_eligibility_generation_hi,
        inactive_eligibility_generation_lo, inactive_eligibility_generation_hi,
        replay_generation_lo, replay_generation_hi, replay_cursor, replay_event_count,
        replay_event_capacity, replay_sample_capacity, replay_span_count,
        replay_event_rows_offset, replay_sample_offset, replay_span_offset,
        replay_plan_identity_offset, pending_eligibility_offset,
        transaction_generation_lo, transaction_generation_hi);
}

#[test]
fn naga_reflection_matches_every_closed_loop_wgsl_record() {
    let module = naga::front::wgsl::parse_str(CLOSED_LOOP_ABI_WGSL).unwrap();
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();

    let expected: BTreeMap<&str, ReflectedRecordLayout<'_>> = [
        ("GpuPerceptionHeader", (&PERCEPTION_FIELDS[..], 64)),
        ("GpuBrainSlotRecord", (&BRAIN_SLOT_FIELDS[..], 144)),
        ("GpuPhenotypeIdentityRecord", (&IDENTITY_FIELDS[..], 32)),
        ("GpuCandidateRecord", (&CANDIDATE_FIELDS[..], 32)),
        ("GpuSelectionRecord", (&SELECTION_FIELDS[..], 64)),
        ("GpuEncoderPlanRecord", (&ENCODER_PLAN_FIELDS[..], 32)),
        ("GpuEncoderAssignmentRecord", (&ENCODER_ASSIGNMENT_FIELDS[..], 32)),
        ("GpuNeuronDynamicsRecord", (&DYNAMICS_FIELDS[..], 32)),
        ("GpuProjectionRecord", (&PROJECTION_FIELDS[..], 32)),
        ("GpuRouteMetadataRecord", (&ROUTE_FIELDS[..], 48)),
        ("GpuDecoderPlanRecord", (&DECODER_PLAN_FIELDS[..], 32)),
        ("GpuDecoderFamilyRecord", (&DECODER_FAMILY_FIELDS[..], 32)),
        ("GpuDecoderWeightIndexRecord", (&DECODER_WEIGHT_FIELDS[..], 16)),
        ("GpuBrainSlotExtensionRecord", (&SLOT_EXTENSION_FIELDS[..], 80)),
        ("GpuSlotLearningStateRecord", (&LEARNING_STATE_FIELDS[..], 96)),
    ]
    .into_iter()
    .collect();

    for (handle, ty) in module.types.iter() {
        let Some(name) = ty.name.as_deref() else {
            continue;
        };
        let Some((fields, size)) = expected.get(name) else {
            continue;
        };
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("{name} is not a WGSL struct");
        };
        assert_eq!(*span, *size, "{name} declared span");
        assert_eq!(layouter[handle].size, *size, "{name} reflected size");
        assert_eq!(members.len(), fields.len(), "{name} member count");
        for (member, (field_name, offset)) in members.iter().zip(fields.iter()) {
            assert_eq!(member.name.as_deref(), Some(*field_name), "{name} field name");
            assert_eq!(member.offset, *offset, "{name}.{field_name} offset");
        }
    }
    for name in expected.keys() {
        assert!(module.types.iter().any(|(_, ty)| ty.name.as_deref() == Some(name)), "missing {name}");
    }
}

const PERCEPTION_FIELDS: [(&str, u32); 16] = sequential(&[
    "schema_version",
    "class_id",
    "slot",
    "slot_generation",
    "neuron_count",
    "candidate_count",
    "microstep_count",
    "active_activation_side",
    "tick_lo",
    "tick_hi",
    "sensory_offset",
    "candidate_offset",
    "brain_slot_index",
    "dispatch_generation_lo",
    "dispatch_generation_hi",
    "reserved",
]);
const BRAIN_SLOT_FIELDS: [(&str, u32); 34] = sequential(&[
    "schema_version",
    "class_id",
    "slot",
    "slot_generation",
    "neuron_count",
    "microstep_count",
    "synapse_count",
    "recurrent_synapse_count",
    "encoder_plan_offset",
    "neuron_dynamics_offset",
    "projection_offset",
    "route_metadata_offset",
    "target_offsets_offset",
    "source_indices_offset",
    "route_indices_offset",
    "decoder_plan_offset",
    "decoder_family_offset",
    "decoder_weight_indices_offset",
    "genetic_weight_offset",
    "alpha_offset",
    "activation_a_offset",
    "activation_b_offset",
    "accumulator_offset",
    "lifetime_weight_offset",
    "fast_weight_offset",
    "recurrent_eligibility_offset",
    "decoder_eligibility_offset",
    "encoded_input_offset",
    "candidate_logit_offset",
    "diagnostic_offset",
    "selection_offset",
    "neuron_homeostasis_offset",
    "extension_record_offset",
    "reserved",
]);
const IDENTITY_FIELDS: [(&str, u32); 1] = [("phenotype_hash", 0)];
const CANDIDATE_FIELDS: [(&str, u32); 8] = sequential(&[
    "action_id",
    "kind",
    "family",
    "candidate_index",
    "feature_offset",
    "observation_slot_or_max",
    "confidence_q16",
    "effort_q16",
]);
const SELECTION_FIELDS: [(&str, u32); 16] = sequential(&[
    "slot",
    "slot_generation",
    "candidate_index",
    "logit_bits",
    "confidence_q16",
    "status",
    "active_tiles",
    "active_synapses",
    "finite_rejections",
    "dispatch_generation_lo",
    "dispatch_generation_hi",
    "active_activation_side",
    "dendritic_branches_evaluated",
    "dendritic_inputs_evaluated",
    "dendritic_gated_branches",
    "structural_edges_evaluated",
]);
const ENCODER_PLAN_FIELDS: [(&str, u32); 8] = sequential(&[
    "schema_version",
    "sensor_profile_raw",
    "assignment_offset",
    "assignment_count",
    "target_offsets_offset",
    "sensory_lane_count",
    "body_lane_count",
    "homeostasis_lane_count",
]);
const ENCODER_ASSIGNMENT_FIELDS: [(&str, u32); 8] = sequential(&[
    "source_group_raw",
    "source_index",
    "target_neuron",
    "reserved0",
    "scale_bits",
    "bias_bits",
    "clamp_min_bits",
    "clamp_max_bits",
]);
const DYNAMICS_FIELDS: [(&str, u32); 8] = sequential(&[
    "bias_bits",
    "leak_bits",
    "activation_raw",
    "homeostatic_gain_bits",
    "activity_ema_decay_bits",
    "metabolic_decay_bits",
    "reserved0",
    "reserved1",
]);
const PROJECTION_FIELDS: [(&str, u32); 8] = sequential(&[
    "route_index",
    "source_lobe_raw",
    "target_lobe_raw",
    "synapse_start",
    "synapse_count",
    "active_tile_count",
    "reserved0",
    "reserved1",
]);
const ROUTE_FIELDS: [(&str, u32); 12] = sequential(&[
    "route_index",
    "projection_type_raw",
    "active_tile_policy_raw",
    "update_cadence_raw",
    "biological_priority_raw",
    "delay_microsteps",
    "source_start",
    "source_count",
    "target_start",
    "target_count",
    "reserved0",
    "reserved1",
]);
const DECODER_PLAN_FIELDS: [(&str, u32); 8] = sequential(&[
    "schema_version",
    "motor_start",
    "motor_width",
    "feature_count",
    "flattened_input_lane_count",
    "family_offset",
    "family_count",
    "decoder_synapse_count",
]);
const DECODER_FAMILY_FIELDS: [(&str, u32); 8] = sequential(&[
    "family_raw",
    "bias_bits",
    "decoder_synapse_start",
    "decoder_synapse_count",
    "weight_index_start",
    "weight_index_count",
    "reserved0",
    "reserved1",
]);
const DECODER_WEIGHT_FIELDS: [(&str, u32); 4] =
    sequential(&["global_synapse_id", "input_lane", "motor_index", "reserved0"]);
const SLOT_EXTENSION_FIELDS: [(&str, u32); 20] = sequential(&[
    "schema_version",
    "projection_count",
    "decoder_synapse_local_start",
    "decoder_synapse_count",
    "receptor_offset",
    "decoder_input_plan_offset",
    "decoder_metadata_offset",
    "synapse_metadata_offset",
    "recurrent_eligibility_bank_1_offset",
    "decoder_eligibility_bank_1_offset",
    "fast_bank_1_offset",
    "lifetime_bank_1_offset",
    "sleep_parameter_offset",
    "memory_plan_offset",
    "memory_weight_map_offset",
    "learning_state_offset",
    "pending_eligibility_offset",
    "replay_plan_identity_offset",
    "reserved0",
    "reserved1",
]);
const LEARNING_STATE_FIELDS: [(&str, u32); 24] = sequential(&[
    "schema_version",
    "active_weight_bank",
    "active_eligibility_bank",
    "pending_valid",
    "active_weight_generation_lo",
    "active_weight_generation_hi",
    "active_eligibility_generation_lo",
    "active_eligibility_generation_hi",
    "inactive_eligibility_generation_lo",
    "inactive_eligibility_generation_hi",
    "replay_generation_lo",
    "replay_generation_hi",
    "replay_cursor",
    "replay_event_count",
    "replay_event_capacity",
    "replay_sample_capacity",
    "replay_span_count",
    "replay_event_rows_offset",
    "replay_sample_offset",
    "replay_span_offset",
    "replay_plan_identity_offset",
    "pending_eligibility_offset",
    "transaction_generation_lo",
    "transaction_generation_hi",
]);

const fn sequential<const N: usize>(names: &[&'static str; N]) -> [(&'static str, u32); N] {
    let mut out = [("", 0); N];
    let mut index = 0;
    while index < N {
        out[index] = (names[index], index as u32 * 4);
        index += 1;
    }
    out
}

#[test]
fn all_production_wgsl_shaders_parse_validate_and_match_bindings() {
    use alife_core::SchemaVersions;
    use alife_gpu_backend::{
        neural_binding_manifest, GpuBufferAccess, GpuClosedLoopPipelines, CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
        CLOSED_LOOP_CONSOLIDATE_WGSL, CLOSED_LOOP_DECODE_WGSL, CLOSED_LOOP_ELIGIBILITY_WGSL, CLOSED_LOOP_ENCODE_WGSL,
        CLOSED_LOOP_MEMORY_CONTEXT_WGSL, CLOSED_LOOP_PLASTICITY_WGSL, CLOSED_LOOP_RECURRENT_WGSL,
        CLOSED_LOOP_REPLAY_LEARNING_WGSL,
    };
    use naga::{AddressSpace, Expression, ShaderStage, StorageAccess};

    let validate = |source: &str| {
        let module = naga::front::wgsl::parse_str(source).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
        module
    };
    let manifest = neural_binding_manifest();
    assert_eq!(manifest.len(), 7);
    for (source, required_entries) in [
        (CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL, &["clear_diagnostics"][..]),
        (CLOSED_LOOP_ENCODE_WGSL, &["encode_perception"][..]),
        (CLOSED_LOOP_RECURRENT_WGSL, &["clear_v11_work", "recurrent_microstep", "update_kv_scratchpad"][..]),
        (
            CLOSED_LOOP_DECODE_WGSL,
            &["decode_candidates", "consequence_rollout_top2", "select_candidate", "decode_speech_payload"][..],
        ),
        (CLOSED_LOOP_MEMORY_CONTEXT_WGSL, &["add_candidate_memory_context"][..]),
        (
            CLOSED_LOOP_ELIGIBILITY_WGSL,
            &[
                "prevalidate_eligibility",
                "accumulate_recurrent_eligibility",
                "accumulate_decoder_eligibility",
                "finalize_pending_eligibility",
                "discard_pending_eligibility_arrays",
                "finalize_discard_pending_eligibility",
            ][..],
        ),
        (
            CLOSED_LOOP_PLASTICITY_WGSL,
            &[
                "initialize_fast_plasticity",
                "apply_fast_plasticity",
                "capture_fast_plasticity_replay",
                "finalize_fast_plasticity",
            ][..],
        ),
        (
            CLOSED_LOOP_CONSOLIDATE_WGSL,
            &[
                "initialize_sleep_transaction",
                "copy_sleep_weight_banks",
                "consolidate_fast_weights",
                "finalize_sleep_staging",
                "reset_sleep_mutable_state",
                "finalize_sleep_commit",
            ][..],
        ),
        (CLOSED_LOOP_REPLAY_LEARNING_WGSL, &["replay_sleep_learning"][..]),
    ] {
        let module = validate(source);
        for &entry in required_entries {
            assert!(
                module.entry_points.iter().any(|ep| ep.name == entry && ep.stage == ShaderStage::Compute),
                "missing compute entry {entry}"
            );
        }
        let mut reflected = BTreeMap::new();
        for (_, global) in module.global_variables.iter() {
            let Some(binding) = global.binding.as_ref() else {
                continue;
            };
            let AddressSpace::Storage { access } = global.space else {
                panic!("bound global must be storage: {:?}", global.name);
            };
            assert!(reflected.insert((binding.group, binding.binding), access).is_none());
        }
        assert_eq!(reflected.len(), 7);
        for expected in manifest {
            let expected_access = match expected.access {
                GpuBufferAccess::ReadOnly => StorageAccess::LOAD,
                GpuBufferAccess::ReadWrite => StorageAccess::LOAD | StorageAccess::STORE,
            };
            assert_eq!(
                reflected.get(&(expected.group, expected.binding)),
                Some(&expected_access),
                "{:?}",
                expected.role
            );
            assert!(!expected.role.is_staging_or_readback());
            assert!(expected.neural_pipeline_bindable);
        }
    }
    let recurrent = validate(CLOSED_LOOP_RECURRENT_WGSL);
    assert!(recurrent.overrides.iter().any(|(_, v)| v.name.as_deref() == Some("microstep_index")));
    for count in 2..=8 {
        assert!(GpuClosedLoopPipelines::validate_microstep_count(count).is_ok());
    }
    assert!(GpuClosedLoopPipelines::validate_microstep_count(1).is_err());
    assert!(GpuClosedLoopPipelines::validate_microstep_count(9).is_err());
    let abi_mod = validate(CLOSED_LOOP_ABI_WGSL);
    let (_, value) =
        abi_mod.constants.iter().find(|(_, c)| c.name.as_deref() == Some("GPU_LEARNING_SCHEMA_VERSION")).unwrap();
    assert!(matches!(
        abi_mod.global_expressions[value.init],
        Expression::Literal(naga::Literal::U32(actual))
            if actual == u32::from(SchemaVersions::CURRENT.learning.raw())
    ));
}

#[test]
fn dispatch_dimension_boundaries_and_sleep_learning_abi_match_wgsl() {
    use alife_gpu_backend::{
        validate_dispatch_dimensions, GpuClosedLoopError, GpuLearningHeader, GpuOutcomeCreditRecord,
        GpuPendingEligibilityRecord, GpuSleepHeader, CLOSED_LOOP_ENCODE_WGSL, GPU_ACTIVE_DISPATCH_ROW_WORDS,
    };
    assert_eq!(validate_dispatch_dimensions(512, 65_535, 65_535).unwrap(), [8, 65_535, 1]);
    assert_eq!(validate_dispatch_dimensions(512, 65_536, 65_535), Err(GpuClosedLoopError::CapacityExceeded));
    assert_eq!(validate_dispatch_dimensions(u32::MAX, 1, 65_535), Err(GpuClosedLoopError::CapacityExceeded));
    assert_eq!(GPU_ACTIVE_DISPATCH_ROW_WORDS, 332);
    let module = naga::front::wgsl::parse_str(CLOSED_LOOP_ENCODE_WGSL).unwrap();
    let (_, row_const) =
        module.constants.iter().find(|(_, c)| c.name.as_deref() == Some("ACTIVE_DISPATCH_ROW_WORDS")).unwrap();
    assert!(matches!(
        module.global_expressions[row_const.init],
        naga::Expression::Literal(naga::Literal::U32(actual))
            if actual == GPU_ACTIVE_DISPATCH_ROW_WORDS as u32
    ));
    assert_eq!(std::mem::size_of::<GpuLearningHeader>(), 80);
    assert_eq!(
        std::mem::size_of::<GpuPendingEligibilityRecord>(),
        alife_gpu_backend::GPU_PENDING_ELIGIBILITY_WORDS * 4
    );
    assert_eq!(std::mem::size_of::<GpuOutcomeCreditRecord>(), alife_gpu_backend::GPU_OUTCOME_CREDIT_WORDS * 4);
    assert_eq!(std::mem::size_of::<GpuSleepHeader>(), 80);
}
