//! Real-hardware acceptance for GPU replay and exactly-once sleep consolidation.
#![cfg(feature = "gpu-tests")]

use crate::support;

use alife_core::{BodyEventDelta, ConsolidationIntent};
use alife_gpu_backend::GpuClosedLoopBackend;

use crate::{install_full_recorded_pressures, sealed_reward};

fn paired_chemistry_tick(
    backend: &mut GpuClosedLoopBackend,
    handles: [alife_gpu_backend::GpuBrainHandle; 2],
    brain: &alife_core::BrainPhenotype,
    physiologies: [&alife_core::CreaturePhenotype; 2],
    sources: [&alife_core::PerceptionFrame; 2],
) -> Result<[(alife_core::PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick); 2], alife_core::ScaffoldContractError>
{
    let final_frames = [support::empty_recall(sources[0]).0, support::empty_recall(sources[1]).0];
    let dispatch_generation = backend.runtime_counters_for_test().0 + 1;
    install_full_recorded_pressures(
        backend,
        &[(handles[0], &final_frames[0]), (handles[1], &final_frames[1])],
        final_frames[0].tick(),
        dispatch_generation,
    );
    let mut ticks = support::tick_chemistry_batch(
        backend,
        &[(handles[0], brain, physiologies[0], sources[0]), (handles[1], brain, physiologies[1], sources[1])],
    )?;
    if ticks.len() != 2 {
        return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
    }
    let first = ticks.remove(0);
    let second = ticks.remove(0);
    let result = [first, second];
    for (index, (frame, tick)) in result.iter().enumerate() {
        assert_eq!(frame.frame_digest(), final_frames[index].frame_digest());
        assert_eq!(tick.pressure.dispatch_generation, dispatch_generation);
        assert_eq!(tick.pressure.frame_digest, final_frames[index].frame_digest().0);
        assert_eq!(tick.throttle.level, alife_core::NeuralThrottleLevel::Full);
        assert_eq!(tick.pressure.completed_gpu_time_ns, 0);
        assert_eq!(tick.pressure.queue_depth, 0);
    }
    assert_eq!(result[0].1.throttle.microsteps, result[1].1.throttle.microsteps);
    assert_eq!(result[0].1.throttle.enabled_route_ids, result[1].1.throttle.enabled_route_ids);
    Ok(result)
}

fn learned_backend(
    organism_raw: u64,
) -> (GpuClosedLoopBackend, alife_gpu_backend::GpuBrainHandle, alife_core::BrainPhenotype) {
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap();
    let handle = backend.insert_brain(alife_core::OrganismId(organism_raw), phenotype.clone()).unwrap();
    let source = support::perception_frame_for_profile_at_tick(
        organism_raw,
        2_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let physiology = support::test_physiology(organism_raw, &phenotype).unwrap();
    let (frame, tick) = support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &source).unwrap();
    let (patch, receptors) = sealed_reward(
        handle,
        &phenotype,
        &physiology,
        &frame,
        &tick,
        1,
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
    );
    let receipt = backend.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
    assert!(receipt.fast_weights_changed > 0);
    (backend, handle, phenotype)
}

fn stage_sleep(
    backend: &mut GpuClosedLoopBackend,
    handle: alife_gpu_backend::GpuBrainHandle,
    cycle_id: u64,
) -> (alife_core::BoundedReplayBatch, alife_core::GpuConsolidationRequest, alife_gpu_backend::GpuSleepStagingReceipt) {
    let replay = backend.build_sleep_replay_batch(handle).unwrap();
    let request = backend.prepare_sleep_consolidation(handle, ConsolidationIntent { cycle_id }, &replay).unwrap();
    let job = backend.submit_sleep_consolidation(handle, &request, &replay).unwrap();
    let staged =
        backend.poll_sleep_consolidation(handle, job).unwrap().expect("synchronous real-GPU staging must be pollable");
    (replay, request, staged)
}

#[test]
fn consolidation_promotes_fast_preserves_genetic_and_commits_once() {
    let (mut backend, handle, phenotype) = learned_backend(5_001);
    let genetic_before = backend.read_immutable_genetic_weights_for_test(handle).unwrap();
    let fast_before = backend.read_active_fast_weights_for_test(handle).unwrap();
    assert!(fast_before.iter().any(|value| *value != 0.0));
    let lifetime_before = backend.read_active_lifetime_weights_for_test(handle).unwrap();
    let (replay, request, staged) = stage_sleep(&mut backend, handle, 1);
    assert!(
        replay.eligibility_samples.iter().any(|sample| sample.eligibility_q15 != 0),
        "sleep replay must carry nonzero captured eligibility: {replay:?}"
    );
    assert!(
        replay.events.iter().any(|event| event.modulator.frame().lanes().iter().any(|value| *value != 0.0)),
        "sleep replay must carry a nonzero outcome modulator: {replay:?}"
    );
    staged.staged.validate_against(&request, 1, 1).unwrap();
    assert_eq!(
        backend.prepare_sleep_consolidation(handle, ConsolidationIntent { cycle_id: 1 }, &replay).unwrap(),
        request
    );

    let receipt = backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap_or_else(|error| {
        panic!("commit failed after staging: {error:?}; state={:?}", backend.learning_state_snapshot_for_test(handle))
    });
    assert_eq!(receipt.generation_swaps, 1);
    assert_eq!(receipt.output_generation, request.expected_output_generation);
    let lifetime_after = backend.read_active_lifetime_weights_for_test(handle).unwrap();
    let measured_promoted_l1 =
        lifetime_before.iter().zip(&lifetime_after).map(|(before, after)| (after - before).abs()).sum::<f32>();
    assert!(receipt.promoted_fast_l1 > 0.0, "receipt={receipt:?}; measured_promoted_l1={measured_promoted_l1}");
    assert!(
        receipt.replay_induced_fast_l1 > 0.0,
        "receipt={receipt:?}; nonzero_replay_samples={:?}",
        replay.eligibility_samples.iter().filter(|sample| sample.eligibility_q15 != 0).collect::<Vec<_>>()
    );
    assert_eq!(backend.read_immutable_genetic_weights_for_test(handle).unwrap(), genetic_before);
    assert_eq!(genetic_before.len(), phenotype.synapses().len());
    assert!(lifetime_after.iter().any(|value| *value != 0.0));
    let fast_after = backend.read_active_fast_weights_for_test(handle).unwrap();
    for value in lifetime_after.iter().chain(&fast_after) {
        assert!(value.is_finite());
        assert_ne!(value.to_bits(), (-0.0_f32).to_bits());
    }
    assert!(matches!(
        backend.poll_sleep_consolidation(handle, staged.staged.job_id),
        Err(alife_core::ScaffoldContractError::ConsolidationGenerationMismatch)
    ));

    let retry = backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap();
    assert_eq!(retry, receipt);
}

#[test]
fn invalid_staging_rolls_back_and_valid_staging_still_commits() {
    let (mut backend, handle, _) = learned_backend(5_002);
    let before = backend.learning_state_snapshot_for_test(handle).unwrap();
    let (_replay, request, staged) = stage_sleep(&mut backend, handle, 2);
    let mut tampered = staged.staged;
    tampered.output_digest[0] ^= 1;

    assert!(backend.commit_sleep_consolidation(handle, &request, &tampered).is_err());
    assert_eq!(backend.learning_state_snapshot_for_test(handle).unwrap(), before);
    let receipt = backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap();
    assert_eq!(receipt.generation_swaps, 1);
}

#[test]
fn replay_learning_payload_changes_behavior_within_post_wake_probe_window() {
    const LOGIT_TOLERANCE: f32 = 1.0e-5;
    const POST_WAKE_PROBE_TICKS: u64 = 32;
    // Durable organism identities intentionally retain ordinary exploration.
    // One legal opportunity makes learning attribution and post-wake logits
    // comparable without disabling exploration or overwriting learned state.
    const MATCHED_CANDIDATE_COUNT: usize = 1;

    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let organisms = [alife_core::OrganismId(5_008), alife_core::OrganismId(5_009)];
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap();
    let handles = organisms.map(|organism| backend.insert_brain(organism, phenotype.clone()).unwrap());
    let physiology_fixture = support::test_physiology(5_008, &phenotype).unwrap();

    for exposure in 0_u64..8 {
        let tick_raw = 5_000 + exposure * 2;
        let sources = organisms.map(|organism| {
            support::perception_frame_for_profile_at_tick(
                organism.raw(),
                tick_raw,
                alife_core::SensorProfile::PrivilegedAffordanceV1,
                true,
                MATCHED_CANDIDATE_COUNT,
            )
        });
        let [(frame_a, tick_a), (frame_b, tick_b)] = paired_chemistry_tick(
            &mut backend,
            handles,
            &phenotype,
            [&physiology_fixture, &physiology_fixture],
            [&sources[0], &sources[1]],
        )
        .unwrap();
        assert_eq!(frame_a.candidates().len(), MATCHED_CANDIDATE_COUNT);
        assert_eq!(frame_b.candidates().len(), MATCHED_CANDIDATE_COUNT);
        assert_eq!(tick_a.selection.candidate_index, 0);
        assert_eq!(tick_b.selection.candidate_index, 0);
        assert_eq!(tick_a.selection, tick_b.selection);
        assert_eq!(tick_a.factorized_motor_candidates, tick_b.factorized_motor_candidates);
        let (patch_a, receptors_a) = sealed_reward(
            handles[0],
            &phenotype,
            &physiology_fixture,
            &frame_a,
            &tick_a,
            exposure + 1,
            BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
        );
        let (patch_b, receptors_b) = sealed_reward(
            handles[1],
            &phenotype,
            &physiology_fixture,
            &frame_b,
            &tick_b,
            exposure + 1,
            BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
        );
        backend
            .apply_sealed_outcome_batch(&[(handles[0], &patch_a, &receptors_a), (handles[1], &patch_b, &receptors_b)])
            .unwrap();
    }

    assert_eq!(
        backend.read_active_fast_weights_for_test(handles[0]).unwrap(),
        backend.read_active_fast_weights_for_test(handles[1]).unwrap(),
        "identically trained slots must enter sleep with identical fast weights"
    );

    backend.zero_replay_eligibility_samples_for_test(handles[1]).unwrap();
    let replayed_batch = backend.build_sleep_replay_batch(handles[0]).unwrap();
    let ablated_batch = backend.build_sleep_replay_batch(handles[1]).unwrap();
    assert!(replayed_batch.eligibility_samples.iter().any(|sample| sample.eligibility_q15 != 0));
    assert!(ablated_batch.eligibility_samples.iter().all(|sample| sample.eligibility_q15 == 0));

    let (_replayed_batch, replayed_request, replayed_staged) = stage_sleep(&mut backend, handles[0], 1);
    let (_ablated_batch, ablated_request, ablated_staged) = stage_sleep(&mut backend, handles[1], 1);
    let replayed_receipt =
        backend.commit_sleep_consolidation(handles[0], &replayed_request, &replayed_staged.staged).unwrap();
    let ablated_receipt =
        backend.commit_sleep_consolidation(handles[1], &ablated_request, &ablated_staged.staged).unwrap();
    assert!(replayed_receipt.replay_induced_fast_l1 > 0.0);
    assert_eq!(ablated_receipt.replay_induced_fast_l1, 0.0);

    let mut max_post_wake_delta = 0.0_f32;
    for offset in 0..POST_WAKE_PROBE_TICKS {
        let sources = organisms.map(|organism| {
            support::perception_frame_for_profile_at_tick(
                organism.raw(),
                5_100 + offset,
                alife_core::SensorProfile::PrivilegedAffordanceV1,
                true,
                MATCHED_CANDIDATE_COUNT,
            )
        });
        let ticks = paired_chemistry_tick(
            &mut backend,
            handles,
            &phenotype,
            [&physiology_fixture, &physiology_fixture],
            [&sources[0], &sources[1]],
        )
        .unwrap();
        for (frame, tick) in &ticks {
            assert_eq!(frame.candidates().len(), MATCHED_CANDIDATE_COUNT);
            assert_eq!(tick.selection.candidate_index, 0);
        }
        max_post_wake_delta = max_post_wake_delta.max((ticks[0].1.selection.logit - ticks[1].1.selection.logit).abs());
        for (_, tick) in &ticks {
            backend.discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity()).unwrap();
        }
    }
    eprintln!(
        "replay-causality: replay_fast_l1={} ablated_fast_l1={} max_post_wake_same_candidate_logit_delta={} probe_ticks={POST_WAKE_PROBE_TICKS}",
        replayed_receipt.replay_induced_fast_l1,
        ablated_receipt.replay_induced_fast_l1,
        max_post_wake_delta,
    );
    assert!(
        max_post_wake_delta > LOGIT_TOLERANCE,
        "GPU replay payload must causally alter the selected logit within the bounded post-wake probe window: max_delta={max_post_wake_delta}",
    );
}
