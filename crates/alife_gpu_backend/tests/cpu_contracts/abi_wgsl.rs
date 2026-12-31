use std::collections::BTreeMap;

use alife_gpu_backend::{
    GpuBrainSlotExtensionRecord, GpuBrainSlotRecord, GpuCandidateRecord, GpuDecoderFamilyRecord, GpuDecoderPlanRecord,
    GpuDecoderWeightIndexRecord, GpuEncoderAssignmentRecord, GpuEncoderPlanRecord, GpuNeuronDynamicsRecord,
    GpuPerceptionHeader, GpuPhenotypeIdentityRecord, GpuProjectionRecord, GpuRouteMetadataRecord, GpuSelectionRecord,
    GpuSlotLearningStateRecord, CLOSED_LOOP_ABI_WGSL, GPU_BRAIN_SLOT_RECORD_BYTES, GPU_CANDIDATE_RECORD_BYTES,
    GPU_CLOSED_LOOP_LAYOUT_VERSION, GPU_PERCEPTION_HEADER_BYTES, GPU_SELECTION_RECORD_BYTES,
};

macro_rules! assert_record_layout {
    ($record:ty => $size:expr; $($field:ident),+ $(,)?) => {{
        const _: fn() = || { fn pod<T: bytemuck::Pod + bytemuck::Zeroable>() {} pod::<$record>(); };
        assert_eq!((std::mem::size_of::<$record>(), std::mem::align_of::<$record>()), ($size, 16));
        let mut expected = 0_u32;
        $(
            assert_eq!(std::mem::offset_of!($record, $field) as u32, expected, "{}::{}", stringify!($record), stringify!($field));
            expected += 4;
        )+
        let _ = expected;
    }};
}

#[test]
fn closed_loop_records_have_stable_aligned_sizes_and_offsets() {
    assert_eq!(
        (
            GPU_CLOSED_LOOP_LAYOUT_VERSION,
            GPU_PERCEPTION_HEADER_BYTES,
            GPU_BRAIN_SLOT_RECORD_BYTES,
            GPU_CANDIDATE_RECORD_BYTES,
            GPU_SELECTION_RECORD_BYTES,
        ),
        (4, 64, 144, 32, 64)
    );
    assert!(CLOSED_LOOP_ABI_WGSL.contains("const GPU_CLOSED_LOOP_LAYOUT_VERSION:u32 = 4u;"));
    assert!(CLOSED_LOOP_ABI_WGSL.contains("header.dispatch_generation_lo != 0u || header.dispatch_generation_hi != 0u"));

    assert_record_layout!(GpuPerceptionHeader => GPU_PERCEPTION_HEADER_BYTES;
        schema_version, class_id, slot, slot_generation, neuron_count, candidate_count,
        microstep_count, active_activation_side, tick_lo, tick_hi, sensory_offset,
        candidate_offset, brain_slot_index, dispatch_generation_lo, dispatch_generation_hi, reserved);
    assert_record_layout!(GpuBrainSlotRecord => GPU_BRAIN_SLOT_RECORD_BYTES;
        schema_version, class_id, slot, slot_generation, neuron_count, microstep_count,
        synapse_count, recurrent_synapse_count, encoder_plan_offset, neuron_dynamics_offset,
        projection_offset, route_metadata_offset, target_offsets_offset, source_indices_offset,
        route_indices_offset, decoder_plan_offset, decoder_family_offset,
        decoder_weight_indices_offset, genetic_weight_offset, alpha_offset, activation_a_offset,
        activation_b_offset, accumulator_offset, lifetime_weight_offset, fast_weight_offset,
        recurrent_eligibility_offset, decoder_eligibility_offset, encoded_input_offset,
        candidate_logit_offset, diagnostic_offset, selection_offset, neuron_homeostasis_offset,
        extension_record_offset, reserved);
    assert_record_layout!(GpuPhenotypeIdentityRecord => 32; phenotype_hash);
    assert_record_layout!(GpuCandidateRecord => GPU_CANDIDATE_RECORD_BYTES;
        action_id, kind, family, candidate_index, feature_offset, observation_slot_or_max, confidence_q16, effort_q16);
    assert_record_layout!(GpuSelectionRecord => GPU_SELECTION_RECORD_BYTES;
        slot, slot_generation, candidate_index, logit_bits, confidence_q16, status, active_tiles,
        active_synapses, finite_rejections, dispatch_generation_lo, dispatch_generation_hi,
        active_activation_side, dendritic_branches_evaluated, dendritic_inputs_evaluated,
        dendritic_gated_branches, structural_edges_evaluated);
    assert_record_layout!(GpuEncoderPlanRecord => 32;
        schema_version, sensor_profile_raw, assignment_offset, assignment_count,
        target_offsets_offset, sensory_lane_count, body_lane_count, homeostasis_lane_count);
    assert_record_layout!(GpuEncoderAssignmentRecord => 32;
        source_group_raw, source_index, target_neuron, reserved0, scale_bits, bias_bits, clamp_min_bits, clamp_max_bits);
    assert_record_layout!(GpuNeuronDynamicsRecord => 32;
        bias_bits, leak_bits, activation_raw, homeostatic_gain_bits, activity_ema_decay_bits,
        metabolic_decay_bits, reserved0, reserved1);
    assert_record_layout!(GpuProjectionRecord => 32;
        route_index, source_lobe_raw, target_lobe_raw, synapse_start, synapse_count, active_tile_count, reserved0, reserved1);
    assert_record_layout!(GpuRouteMetadataRecord => 48;
        route_index, projection_type_raw, active_tile_policy_raw, update_cadence_raw,
        biological_priority_raw, delay_microsteps, source_start, source_count, target_start, target_count, reserved0, reserved1);
    assert_record_layout!(GpuDecoderPlanRecord => 32;
        schema_version, motor_start, motor_width, feature_count, flattened_input_lane_count,
        family_offset, family_count, decoder_synapse_count);
    assert_record_layout!(GpuDecoderFamilyRecord => 32;
        family_raw, bias_bits, decoder_synapse_start, decoder_synapse_count, weight_index_start,
        weight_index_count, reserved0, reserved1);
    assert_record_layout!(GpuDecoderWeightIndexRecord => 16; global_synapse_id, input_lane, motor_index, reserved0);
    assert_record_layout!(GpuBrainSlotExtensionRecord => 80;
        schema_version, projection_count, decoder_synapse_local_start, decoder_synapse_count,
        receptor_offset, decoder_input_plan_offset, decoder_metadata_offset, synapse_metadata_offset,
        recurrent_eligibility_bank_1_offset, decoder_eligibility_bank_1_offset, fast_bank_1_offset,
        lifetime_bank_1_offset, sleep_parameter_offset, memory_plan_offset, memory_weight_map_offset,
        learning_state_offset, pending_eligibility_offset, replay_plan_identity_offset, reserved0, reserved1);
    assert_record_layout!(GpuSlotLearningStateRecord => 96;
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
    let shaders: [(&str, &[&str]); 9] = [
        (CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL, &["clear_diagnostics"]),
        (CLOSED_LOOP_ENCODE_WGSL, &["encode_perception"]),
        (CLOSED_LOOP_RECURRENT_WGSL, &["clear_v11_work", "recurrent_microstep", "update_kv_scratchpad"]),
        (
            CLOSED_LOOP_DECODE_WGSL,
            &["decode_candidates", "consequence_rollout_top2", "select_candidate", "decode_speech_payload"],
        ),
        (CLOSED_LOOP_MEMORY_CONTEXT_WGSL, &["add_candidate_memory_context"]),
        (
            CLOSED_LOOP_ELIGIBILITY_WGSL,
            &[
                "prevalidate_eligibility",
                "accumulate_recurrent_eligibility",
                "accumulate_decoder_eligibility",
                "finalize_pending_eligibility",
                "discard_pending_eligibility_arrays",
                "finalize_discard_pending_eligibility",
            ],
        ),
        (
            CLOSED_LOOP_PLASTICITY_WGSL,
            &[
                "initialize_fast_plasticity",
                "apply_fast_plasticity",
                "capture_fast_plasticity_replay",
                "finalize_fast_plasticity",
            ],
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
            ],
        ),
        (CLOSED_LOOP_REPLAY_LEARNING_WGSL, &["replay_sleep_learning"]),
    ];
    for (source, required_entries) in shaders {
        let module = validate(source);
        for &entry in required_entries {
            assert!(
                module.entry_points.iter().any(|ep| ep.name == entry && ep.stage == ShaderStage::Compute),
                "missing compute entry {entry}"
            );
        }
        let mut reflected = BTreeMap::new();
        for (_, global) in module.global_variables.iter() {
            let Some(binding) = global.binding.as_ref() else { continue };
            let AddressSpace::Storage { access } = global.space else {
                panic!("bound global must be storage: {:?}", global.name)
            };
            assert!(reflected.insert((binding.group, binding.binding), access).is_none());
        }
        assert_eq!(reflected.len(), 7);
        for expected in manifest {
            let access = match expected.access {
                GpuBufferAccess::ReadOnly => StorageAccess::LOAD,
                GpuBufferAccess::ReadWrite => StorageAccess::LOAD | StorageAccess::STORE,
            };
            assert_eq!(reflected.get(&(expected.group, expected.binding)), Some(&access), "{:?}", expected.role);
            assert!(!expected.role.is_staging_or_readback() && expected.neural_pipeline_bindable);
        }
    }
    assert!(validate(CLOSED_LOOP_RECURRENT_WGSL)
        .overrides
        .iter()
        .any(|(_, v)| v.name.as_deref() == Some("microstep_index")));
    for count in 2..=8 {
        assert!(GpuClosedLoopPipelines::validate_microstep_count(count).is_ok());
    }
    assert!(
        GpuClosedLoopPipelines::validate_microstep_count(1).is_err()
            && GpuClosedLoopPipelines::validate_microstep_count(9).is_err()
    );
    let abi_mod = validate(CLOSED_LOOP_ABI_WGSL);
    let (_, value) =
        abi_mod.constants.iter().find(|(_, c)| c.name.as_deref() == Some("GPU_LEARNING_SCHEMA_VERSION")).unwrap();
    assert!(matches!(
        abi_mod.global_expressions[value.init],
        Expression::Literal(naga::Literal::U32(actual)) if actual == u32::from(SchemaVersions::CURRENT.learning.raw())
    ));
}
