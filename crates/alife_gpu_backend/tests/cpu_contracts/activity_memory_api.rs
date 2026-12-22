use alife_core::DecoderHeadKind;
use alife_gpu_backend::{
    GpuBrainSlotExtensionRecord, GpuCandidateMemoryRecord, GpuMemoryChannelPlan, GpuMemoryContextHeader,
    GpuPhenotypeUpload, CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
};

// GPU work accounting, throttling and exact replay tests.

use super::support;

use alife_core::{
    BrainActivityPolicyV1, BrainCapacityClass, BrainDispatchIdentity, GpuPressureSample, GpuPressureSampleInput,
    NeuralThrottleDecision, SensorProfile,
};
use alife_gpu_backend::{GpuActivityDispatchHeader, GpuClassBucketPlan, GPU_ACTIVITY_DISPATCH_HEADER_WORDS};

fn identity(phenotype: &alife_core::BrainPhenotype, slot: u32, generation: u32, cursor: u64) -> BrainDispatchIdentity {
    BrainDispatchIdentity {
        organism_id_raw: u64::from(slot) + 1,
        tick: cursor + 100,
        class_id_raw: phenotype.brain_class_id().raw(),
        handle_slot: slot,
        handle_generation: generation,
        sequence_cursor: cursor,
        dispatch_generation: cursor + 1,
        frame_digest: [cursor + 11, cursor + 12, cursor + 13, cursor + 14],
    }
}

#[allow(clippy::too_many_arguments)]
fn pressure(
    policy: &BrainActivityPolicyV1,
    identity: BrainDispatchIdentity,
    completed_gpu_time_ns: u64,
    queue_depth: u32,
    logical_heap_pressure_q16: u32,
    brain_atp_fraction_q16: u32,
) -> GpuPressureSample {
    GpuPressureSample::try_new(
        policy,
        GpuPressureSampleInput {
            identity,
            source_dispatch_generation: identity.dispatch_generation.saturating_sub(1),
            source_frame_digest: if identity.dispatch_generation == 1 {
                [0; 4]
            } else {
                identity.frame_digest.map(|word| word - 1)
            },
            completed_gpu_time_ns,
            queue_depth,
            logical_heap_used: u64::from(logical_heap_pressure_q16),
            logical_heap_capacity: 65_535,
            brain_atp_remaining_q16: brain_atp_fraction_q16,
            brain_atp_capacity_q16: 65_535,
        },
    )
    .unwrap()
}

fn decision_for(
    phenotype: &alife_core::BrainPhenotype,
    slot: u32,
    generation: u32,
    cursor: u64,
    pressure_inputs: (u64, u32, u32, u32),
) -> NeuralThrottleDecision {
    let (completed_gpu_time_ns, queue_depth, logical_heap_pressure_q16, brain_atp_fraction_q16) = pressure_inputs;
    let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id()).unwrap();
    let policy = BrainActivityPolicyV1::production_v1();
    let identity = identity(phenotype, slot, generation, cursor);
    let sample = pressure(
        &policy,
        identity,
        completed_gpu_time_ns,
        queue_depth,
        logical_heap_pressure_q16,
        brain_atp_fraction_q16,
    );
    NeuralThrottleDecision::derive(&policy, phenotype, capacity.execution(), identity, sample).unwrap()
}

#[test]
fn activity_dispatch_header_binds_the_validated_route_schedule_exactly() {
    let capacity = BrainCapacityClass::n512();
    let phenotype =
        support::phenotype_for_capacity_at_maturation(capacity, 4_506, 0.35, SensorProfile::GroundedObjectSlotsV1);
    let mut plan = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let slot = plan.insert_phenotype(0, 7, &phenotype).unwrap();
    let decision = decision_for(&phenotype, 0, 7, 1, (0, 0, 0, 65_535));

    let header =
        GpuActivityDispatchHeader::try_from_decision(&decision, &phenotype, capacity.execution(), &slot).unwrap();

    assert_eq!(std::mem::size_of::<GpuActivityDispatchHeader>() / 4, GPU_ACTIVITY_DISPATCH_HEADER_WORDS);
    assert_eq!(header.enabled_route_count(), decision.enabled_route_ids.len());
    assert_eq!(header.microsteps(), decision.microsteps);
    assert_eq!(header.route_schedule_digest_words(), decision.route_schedule_digest_words());
    for route in phenotype.projections() {
        assert_eq!(
            header.route_is_enabled(route.route_index()),
            decision.enabled_route_ids.contains(&route.route_index())
        );
    }
    header.validate_for(&decision, &phenotype, capacity.execution(), &slot).unwrap();

    let mut wrong_digest = decision.clone();
    wrong_digest.route_schedule_digest[0] ^= 1;
    assert!(
        GpuActivityDispatchHeader::try_from_decision(&wrong_digest, &phenotype, capacity.execution(), &slot,).is_err()
    );
}

fn wgsl_struct_members_and_size(source: &str, name: &str) -> (Vec<String>, u32) {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .expect("memory context WGSL must validate");
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing WGSL struct {name}"));
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("{name} is not a WGSL struct");
    };
    assert_eq!(layouter[handle].size, *span, "{name} reflected size");
    (members.iter().map(|member| member.name.clone().unwrap()).collect(), *span)
}

#[test]
fn candidate_memory_records_have_the_frozen_host_layout() {
    assert_eq!(std::mem::size_of::<GpuCandidateMemoryRecord>(), 64);
    assert_eq!(std::mem::size_of::<GpuMemoryContextHeader>(), 64);
    assert_eq!(std::mem::size_of::<GpuBrainSlotExtensionRecord>(), 80);
    assert_eq!(std::mem::size_of::<GpuMemoryChannelPlan>(), 32);
    assert_eq!(std::mem::align_of::<GpuCandidateMemoryRecord>(), 16);
    assert_eq!(std::mem::align_of::<GpuMemoryContextHeader>(), 16);
    assert_eq!(std::mem::align_of::<GpuMemoryChannelPlan>(), 16);
    assert_eq!(std::mem::offset_of!(GpuCandidateMemoryRecord, target_latent), 16,);
    assert_eq!(std::mem::offset_of!(GpuCandidateMemoryRecord, family_value), 48,);
    assert_eq!(std::mem::offset_of!(GpuMemoryContextHeader, brain_slot_index), 48,);
    assert_eq!(std::mem::offset_of!(GpuMemoryContextHeader, decoder_learning_input_offset), 52,);
    assert_eq!(std::mem::offset_of!(GpuMemoryContextHeader, perception_header_index), 56,);
    assert_eq!(std::mem::offset_of!(GpuMemoryChannelPlan, max_candidate_gain), 16,);
    assert_eq!(std::mem::offset_of!(GpuMemoryChannelPlan, reserved), 24);
    assert_memory_wgsl_struct_lane_order();
}

fn assert_memory_wgsl_struct_lane_order() {
    let (members, size) = wgsl_struct_members_and_size(CLOSED_LOOP_MEMORY_CONTEXT_WGSL, "GpuCandidateMemoryRecord");
    assert_eq!(
        members,
        [
            "candidate_index",
            "target_confidence",
            "family_confidence",
            "source_counts_packed",
            "target_latent",
            "family_value",
        ]
    );
    assert_eq!(size, 64);

    let (members, size) = wgsl_struct_members_and_size(CLOSED_LOOP_MEMORY_CONTEXT_WGSL, "GpuMemoryContextHeader");
    assert_eq!(
        members,
        [
            "schema_version",
            "class_id",
            "slot",
            "slot_generation",
            "tick_lo",
            "tick_hi",
            "candidate_count",
            "memory_context_offset",
            "candidate_offset",
            "profile_id",
            "profile_schema_version",
            "sensory_abi_version",
            "brain_slot_index",
            "decoder_learning_input_offset",
            "perception_header_index",
            "neural_receptor_effects_offset",
        ]
    );
    assert_eq!(size, 64);

    let (members, size) = wgsl_struct_members_and_size(CLOSED_LOOP_MEMORY_CONTEXT_WGSL, "GpuMemoryChannelPlan");
    assert_eq!(
        members,
        [
            "schema_version",
            "target_latent_lane_start",
            "family_value_lane_start",
            "decoder_input_stride",
            "max_candidate_gain",
            "memory_decoder_synapse_count",
            "reserved",
        ]
    );
    assert_eq!(size, 32);
}

#[test]
fn phenotype_upload_owns_a_complete_family_major_memory_weight_map() {
    for (capacity, expected_memory_rows) in [
        (BrainCapacityClass::n512(), 96_usize),
        (BrainCapacityClass::n1024(), 96),
        (BrainCapacityClass::n2048(), 4_096),
    ] {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            capacity,
            0xC600_0001,
            0.35,
            SensorProfile::GroundedObjectSlotsV1,
        );
        let upload = GpuPhenotypeUpload::try_from(&phenotype).unwrap();
        assert_eq!(upload.memory_channel_plans.len(), 1);
        let plan = upload.memory_channel_plans[0];
        assert_eq!(plan.target_latent_lane_start, 24);
        assert_eq!(plan.family_value_lane_start, 32);
        assert_eq!(plan.decoder_input_stride, 36);
        assert_eq!(plan.memory_decoder_synapse_count as usize, expected_memory_rows,);
        assert_eq!(upload.memory_weight_indices.len(), expected_memory_rows);
        assert_eq!(
            upload
                .decoder_eligibility_metadata
                .iter()
                .filter(|row| row.decoder_head == DecoderHeadKind::MemoryContext.raw())
                .count(),
            expected_memory_rows,
        );

        let rows_per_family = expected_memory_rows / 8;
        let recurrent = upload.source_indices.len() as u32;
        let mut unique = std::collections::BTreeSet::new();
        for family in 0_u32..8 {
            for &local_synapse in &upload.memory_weight_indices
                [family as usize * rows_per_family..(family as usize + 1) * rows_per_family]
            {
                assert!(unique.insert(local_synapse));
                assert!(local_synapse >= recurrent);
                let metadata = upload.decoder_eligibility_metadata[(local_synapse - recurrent) as usize];
                assert_eq!(metadata.global_synapse_id, local_synapse);
                assert_eq!(metadata.decoder_head, DecoderHeadKind::MemoryContext.raw());
                assert_eq!(metadata.family, family);
                assert!((24..36).contains(&metadata.input_lane));
            }
        }
    }
}

#[test]
fn required_gpu_api_is_public_without_constructing_a_device() {
    use alife_core::ScaffoldContractError;
    use alife_gpu_backend::{GpuBrainHandle, GpuClosedLoopBackend, GpuRuntimeProfile};
    let _factory: fn(GpuRuntimeProfile) -> Result<GpuClosedLoopBackend, ScaffoldContractError> =
        GpuClosedLoopBackend::new_required;
    let _opaque_capability = std::mem::size_of::<GpuBrainHandle>();
    let profile = GpuRuntimeProfile::production_v1();
    assert_eq!(profile.logical_neural_heap_budget_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(profile.physical_allocation_ceiling_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(profile.max_hot_brains, 500);
    assert_eq!(profile.growth_chunk_slots, 32);
}

#[test]
fn activity_policy_v2_eliminates_hardware_and_essential_only_throttling_while_v1_stays_valid() {
    use alife_core::{BrainWorkCounters, BrainWorkReceipt, NeuralThrottleLevel};
    let capacity = BrainCapacityClass::n2048();
    let phenotype =
        support::phenotype_for_capacity_at_maturation(capacity, 4_510, 1.0, SensorProfile::GroundedObjectSlotsV1);
    let id = identity(&phenotype, 0, 1, 1);

    let v2 = BrainActivityPolicyV1::production_v2();
    // High ATP stays Full even under extreme GPU/queue/heap pressure, with zero ATP debit.
    let fresh_v2 = pressure(&v2, id, u64::MAX, u32::MAX, 65_535, 49_152);
    assert_eq!(fresh_v2.completed_gpu_time_bucket, 0);
    assert_eq!(fresh_v2.queue_depth_bucket, 0);
    assert_eq!(fresh_v2.neural_heap_pressure_bucket, 0);
    assert_eq!(fresh_v2.brain_atp_bucket, 0);
    assert_eq!(fresh_v2.throttle_level(), NeuralThrottleLevel::Full);
    let decision_full =
        NeuralThrottleDecision::derive_with_ponder(&v2, &phenotype, capacity.execution(), id, fresh_v2, Some(6))
            .unwrap();
    assert_eq!(decision_full.level, NeuralThrottleLevel::Full);
    assert_eq!(decision_full.microsteps, 6);
    assert_eq!(decision_full.enabled_route_ids.len(), phenotype.projections().len());
    decision_full.validate_for(&phenotype, capacity.execution()).unwrap();

    // Even at zero ATP + extreme hardware pressure, v2 stays at Reduced (3 steps, all N2048 routes),
    // never collapsing to EssentialOnly (2 steps, dropping Executive/Memory/Association), with zero debit.
    let low_atp_v2 = pressure(&v2, id, u64::MAX, u32::MAX, 65_535, 0);
    assert_eq!(low_atp_v2.completed_gpu_time_bucket, 0);
    assert_eq!(low_atp_v2.queue_depth_bucket, 0);
    assert_eq!(low_atp_v2.neural_heap_pressure_bucket, 0);
    assert_eq!(low_atp_v2.brain_atp_bucket, 1);
    assert_eq!(low_atp_v2.throttle_level(), NeuralThrottleLevel::Reduced);
    let decision_reduced =
        NeuralThrottleDecision::derive_with_ponder(&v2, &phenotype, capacity.execution(), id, low_atp_v2, Some(6))
            .unwrap();
    assert_eq!(decision_reduced.level, NeuralThrottleLevel::Reduced);
    assert_eq!(decision_reduced.microsteps, 3);
    assert_eq!(decision_reduced.enabled_route_ids.len(), phenotype.projections().len());
    decision_reduced.validate_for(&phenotype, capacity.execution()).unwrap();
    let work = BrainWorkCounters {
        microsteps: 3,
        neuron_updates: 6_144,
        tile_visits: 150,
        synapse_ops: 51_200,
        decoder_candidate_ops: 16,
        memory_context_ops: 16,
    };
    let receipt_v2 = BrainWorkReceipt::try_new(&v2, &decision_reduced, work, 0).unwrap();
    assert_eq!(receipt_v2.neural_cost_q24, 0);
    assert_eq!(receipt_v2.atp_debit_q16, 0);
    assert_eq!(receipt_v2.atp_after_q16, 0);

    // Frozen v1 remains valid for historical checkpoint/save verification.
    let v1 = BrainActivityPolicyV1::production_v1();
    let high_v1 = pressure(&v1, id, 5_000_000, 0, 0, 30_000);
    assert_eq!(high_v1.throttle_level(), NeuralThrottleLevel::EssentialOnly);
    let decision_v1 = NeuralThrottleDecision::derive(&v1, &phenotype, capacity.execution(), id, high_v1).unwrap();
    decision_v1.validate_for(&phenotype, capacity.execution()).unwrap();
    let work_v1 = BrainWorkCounters { microsteps: u32::from(decision_v1.microsteps), ..work };
    let receipt_v1 = BrainWorkReceipt::try_new(&v1, &decision_v1, work_v1, 30_000).unwrap();
    assert!(receipt_v1.atp_debit_q16 > 0);
}
