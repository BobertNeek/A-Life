//! GPU work accounting, throttling and exact replay tests.

mod support;

use alife_core::{
    BrainActivityPolicyV1, BrainCapacityClass, BrainDispatchIdentity, GpuPressureSample,
    GpuPressureSampleInput, NeuralThrottleDecision, SensorProfile,
};
#[cfg(feature = "gpu-tests")]
use alife_core::{NeuralThrottleLevel, OrganismId};
#[cfg(feature = "gpu-tests")]
use alife_gpu_backend::{derive_executed_work, GpuActivityRestoreInput};
use alife_gpu_backend::{
    GpuActivityDispatchHeader, GpuClassBucketPlan, GPU_ACTIVITY_DISPATCH_HEADER_WORDS,
};

fn identity(
    phenotype: &alife_core::BrainPhenotype,
    slot: u32,
    generation: u32,
    cursor: u64,
) -> BrainDispatchIdentity {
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
    let (completed_gpu_time_ns, queue_depth, logical_heap_pressure_q16, brain_atp_fraction_q16) =
        pressure_inputs;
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
    NeuralThrottleDecision::derive(&policy, phenotype, capacity.execution(), identity, sample)
        .unwrap()
}

#[test]
fn activity_dispatch_header_binds_the_validated_route_schedule_exactly() {
    let capacity = BrainCapacityClass::n512();
    let phenotype = support::phenotype_for_capacity_at_maturation(
        capacity,
        4_506,
        0.35,
        SensorProfile::GroundedObjectSlotsV1,
    );
    let mut plan = GpuClassBucketPlan::new(capacity, 1).unwrap();
    let slot = plan.insert_phenotype(0, 7, &phenotype).unwrap();
    let decision = decision_for(&phenotype, 0, 7, 1, (0, 0, 0, 65_535));

    let header = GpuActivityDispatchHeader::try_from_decision(
        &decision,
        &phenotype,
        capacity.execution(),
        &slot,
    )
    .unwrap();

    assert_eq!(
        std::mem::size_of::<GpuActivityDispatchHeader>() / 4,
        GPU_ACTIVITY_DISPATCH_HEADER_WORDS
    );
    assert_eq!(
        header.enabled_route_count(),
        decision.enabled_route_ids.len()
    );
    assert_eq!(header.microsteps(), decision.microsteps);
    assert_eq!(
        header.route_schedule_digest_words(),
        decision.route_schedule_digest_words()
    );
    for route in phenotype.projections() {
        assert_eq!(
            header.route_is_enabled(route.route_index()),
            decision.enabled_route_ids.contains(&route.route_index())
        );
    }
    header
        .validate_for(&decision, &phenotype, capacity.execution(), &slot)
        .unwrap();

    let mut wrong_digest = decision.clone();
    wrong_digest.route_schedule_digest[0] ^= 1;
    assert!(GpuActivityDispatchHeader::try_from_decision(
        &wrong_digest,
        &phenotype,
        capacity.execution(),
        &slot,
    )
    .is_err());
}

#[cfg(feature = "gpu-tests")]
#[test]
fn real_gpu_executes_only_the_validated_throttle_schedule() {
    pollster::block_on(async {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n512(),
            4_507,
            0.35,
            SensorProfile::GroundedObjectSlotsV1,
        );
        let frame =
            support::perception_frame_for_profile(1, SensorProfile::GroundedObjectSlotsV1, true, 2);
        let mut fixture = support::GpuPipelineFixture::new(&phenotype).await;

        let (full, full_decision) = fixture
            .run_slot_with_pressure(0, &frame, 0, 0, 0, 65_535)
            .await;
        fixture.restore_mutable_checkpoint();
        let (essential, essential_decision) = fixture
            .run_slot_with_pressure(0, &frame, 8_000_000, 4, 58_982, 0)
            .await;

        assert_eq!(full_decision.level, NeuralThrottleLevel::Full);
        assert_eq!(essential_decision.level, NeuralThrottleLevel::EssentialOnly);
        let full_work = derive_executed_work(
            &phenotype,
            full_decision.microsteps,
            &full_decision.enabled_route_ids,
            frame.candidates().len() as u32,
            frame.candidates().len() as u32,
        )
        .unwrap();
        let essential_work = derive_executed_work(
            &phenotype,
            essential_decision.microsteps,
            &essential_decision.enabled_route_ids,
            frame.candidates().len() as u32,
            frame.candidates().len() as u32,
        )
        .unwrap();
        assert_eq!(u64::from(full.record.active_tiles), full_work.tile_visits);
        assert_eq!(
            u64::from(full.record.active_synapses),
            full_work.synapse_ops
        );
        assert_eq!(
            u64::from(essential.record.active_tiles),
            essential_work.tile_visits
        );
        assert_eq!(
            u64::from(essential.record.active_synapses),
            essential_work.synapse_ops
        );
        assert!(essential.record.active_tiles < full.record.active_tiles);
        assert!(essential.record.active_synapses < full.record.active_synapses);
    });
}

#[cfg(feature = "gpu-tests")]
#[test]
fn runtime_uses_prior_gpu_timestamps_and_debits_exact_atp_once() {
    let phenotype = support::phenotype_for_capacity_at_maturation(
        BrainCapacityClass::n512(),
        4_509,
        0.35,
        SensorProfile::GroundedObjectSlotsV1,
    );
    let mut brain = support::GpuTestBrain::from_phenotype(OrganismId(1), phenotype).unwrap();
    let initial = brain.backend.snapshot_activity_state(brain.handle).unwrap();
    for invalid in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
        assert!(brain
            .backend
            .bind_world_brain_atp_tick(brain.handle, 500, invalid)
            .is_err());
        assert_eq!(
            brain.backend.snapshot_activity_state(brain.handle).unwrap(),
            initial
        );
    }
    let first_world_atp = brain
        .backend
        .bind_world_brain_atp_tick(brain.handle, 500, 0.75)
        .unwrap();
    assert_eq!(first_world_atp, 49_151);
    assert!(brain
        .backend
        .next_bounded_activity_is_affordable(brain.handle)
        .unwrap());
    assert_eq!(
        brain
            .backend
            .bind_world_brain_atp_tick(brain.handle, 500, 1.0),
        Ok(first_world_atp)
    );
    // Restoring an exact pre-dispatch boundary must preserve the bound cursor
    // and budget; a duplicate bind after restore still cannot refill it.
    let bound = brain.backend.snapshot_activity_state(brain.handle).unwrap();
    brain
        .backend
        .restore_activity_state(
            brain.handle,
            GpuActivityRestoreInput {
                next_sequence_cursor: bound.next_sequence_cursor,
                checkpoint_tick: 500,
                next_completed_gpu_time_ns: bound.next_completed_gpu_time_ns,
                brain_atp_q16: bound.brain_atp_q16,
                last_world_atp_tick: bound.last_world_atp_tick,
                record: None,
            },
        )
        .unwrap();
    assert_eq!(
        brain.backend.snapshot_activity_state(brain.handle).unwrap(),
        bound
    );
    assert_eq!(
        brain
            .backend
            .bind_world_brain_atp_tick(brain.handle, 500, 1.0)
            .unwrap(),
        first_world_atp
    );
    let first_frame = support::perception_frame_for_profile_at_tick(
        1,
        500,
        SensorProfile::GroundedObjectSlotsV1,
        true,
        2,
    );
    let first = brain.tick(&first_frame).unwrap();
    assert!(first.work.atp_debit_q16 > 0);
    assert_eq!(
        brain
            .backend
            .bind_world_brain_atp_tick(brain.handle, 500, 1.0)
            .unwrap(),
        first.work.atp_after_q16
    );
    let before_rejected_tick = brain.backend.snapshot_activity_state(brain.handle).unwrap();
    for invalid_tick in [499, 502] {
        assert!(brain
            .backend
            .bind_world_brain_atp_tick(brain.handle, invalid_tick, 1.0)
            .is_err());
        assert_eq!(
            brain.backend.snapshot_activity_state(brain.handle).unwrap(),
            before_rejected_tick
        );
    }
    assert_eq!(first.pressure.source_dispatch_generation, 0);
    assert_eq!(first.pressure.completed_gpu_time_ns, 0);
    assert_eq!(first.work.atp_before_q16, first_world_atp);
    assert_eq!(
        first.work.atp_after_q16,
        first
            .work
            .atp_before_q16
            .checked_sub(first.work.atp_debit_q16)
            .unwrap()
    );
    brain
        .backend
        .discard_pending_eligibility(first.handle, first.pending_eligibility.identity())
        .unwrap();
    let second_world_atp = brain
        .backend
        .bind_world_brain_atp_tick(brain.handle, 501, 0.5)
        .unwrap();
    assert_eq!(second_world_atp, 32_767);

    let second_frame = support::perception_frame_for_profile_at_tick(
        1,
        501,
        SensorProfile::GroundedObjectSlotsV1,
        true,
        2,
    );
    let second = brain.tick(&second_frame).unwrap();
    assert_eq!(
        second.pressure.source_dispatch_generation,
        first.dispatch_generation
    );
    assert_eq!(second.pressure.source_frame_digest, first.frame_digest.0);
    assert!(second.pressure.completed_gpu_time_ns > 0);
    assert_eq!(second.work.atp_before_q16, second_world_atp);
    assert_eq!(
        brain.backend.brain_atp_q16(brain.handle).unwrap(),
        second.work.atp_after_q16
    );
    brain
        .backend
        .discard_pending_eligibility(second.handle, second.pending_eligibility.identity())
        .unwrap();
    assert_eq!(
        brain
            .backend
            .bind_world_brain_atp_tick(brain.handle, 502, 0.0)
            .unwrap(),
        0
    );
    assert!(!brain
        .backend
        .next_bounded_activity_is_affordable(brain.handle)
        .unwrap());
}
