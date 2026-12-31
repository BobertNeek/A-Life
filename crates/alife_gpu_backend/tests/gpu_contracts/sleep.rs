//! Real-hardware acceptance for GPU replay and exactly-once sleep consolidation.
use crate::{discard_tick, learned_n512, matched_chemistry_tick, sealed_reward, support};
use alife_core::{BodyEventDelta, ConsolidationIntent, OrganismId, SensorProfile};
use alife_gpu_backend::{GpuBrainHandle, GpuClosedLoopBackend};

fn paired_chemistry_tick(
    backend: &mut GpuClosedLoopBackend,
    handles: [GpuBrainHandle; 2],
    brain: &alife_core::BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    sources: &[alife_core::PerceptionFrame; 2],
) -> [(alife_core::PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick); 2] {
    let mut ticks = matched_chemistry_tick(
        backend,
        &[(handles[0], brain, physiology, &sources[0]), (handles[1], brain, physiology, &sources[1])],
    )
    .unwrap();
    let second = ticks.pop().unwrap();
    [ticks.pop().unwrap(), second]
}

pub(super) fn stage_sleep(
    backend: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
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
    let (mut backend, handle, phenotype, _, _) = learned_n512(5_001, 2_000);
    let genetic_before = backend.read_immutable_genetic_weights_for_test(handle).unwrap();
    assert!(backend.read_active_fast_weights_for_test(handle).unwrap().iter().any(|&v| v != 0.0));
    let lifetime_before = backend.read_active_lifetime_weights_for_test(handle).unwrap();
    let (replay, request, staged) = stage_sleep(&mut backend, handle, 1);
    assert!(
        replay.eligibility_samples.iter().any(|s| s.eligibility_q15 != 0),
        "sleep replay must carry nonzero captured eligibility: {replay:?}"
    );
    assert!(
        replay.events.iter().any(|e| e.modulator.lanes().iter().any(|&v| v != 0.0)),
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
    assert_eq!((receipt.generation_swaps, receipt.output_generation), (1, request.expected_output_generation));
    let lifetime_after = backend.read_active_lifetime_weights_for_test(handle).unwrap();
    let measured_promoted_l1 = lifetime_before.iter().zip(&lifetime_after).map(|(b, a)| (a - b).abs()).sum::<f32>();
    assert!(receipt.promoted_fast_l1 > 0.0, "receipt={receipt:?}; measured_promoted_l1={measured_promoted_l1}");
    assert!(
        receipt.replay_induced_fast_l1 > 0.0,
        "receipt={receipt:?}; nonzero_replay_samples={:?}",
        replay.eligibility_samples.iter().filter(|s| s.eligibility_q15 != 0).collect::<Vec<_>>()
    );
    assert_eq!(backend.read_immutable_genetic_weights_for_test(handle).unwrap(), genetic_before);
    assert_eq!(genetic_before.len(), phenotype.synapses().len());
    assert!(lifetime_after.iter().any(|&v| v != 0.0));
    let fast_after = backend.read_active_fast_weights_for_test(handle).unwrap();
    for v in lifetime_after.iter().chain(&fast_after) {
        assert!(v.is_finite() && v.to_bits() != (-0.0_f32).to_bits());
    }
    assert!(matches!(
        backend.poll_sleep_consolidation(handle, staged.staged.job_id),
        Err(alife_core::ContractError::ConsolidationGenerationMismatch)
    ));
    assert_eq!(backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap(), receipt);
}

#[test]
fn invalid_staging_rolls_back_and_valid_staging_still_commits() {
    let (mut backend, handle, _, _, _) = learned_n512(5_002, 2_000);
    let before = backend.learning_state_snapshot_for_test(handle).unwrap();
    let (_replay, request, staged) = stage_sleep(&mut backend, handle, 2);
    let mut tampered = staged.staged;
    tampered.output_digest[0] ^= 1;

    assert!(backend.commit_sleep_consolidation(handle, &request, &tampered).is_err());
    assert_eq!(backend.learning_state_snapshot_for_test(handle).unwrap(), before);
    assert_eq!(backend.commit_sleep_consolidation(handle, &request, &staged.staged).unwrap().generation_swaps, 1);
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
    let organisms = [OrganismId(5_008), OrganismId(5_009)];
    let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
    let handles = organisms.map(|o| backend.insert_brain(o, phenotype.clone()).unwrap());
    let physiology = support::test_physiology(5_008, &phenotype).unwrap();
    let sources_at = |tick_raw| {
        organisms.map(|o| {
            support::perception_frame_for_profile_at_tick(
                o.raw(),
                tick_raw,
                SensorProfile::PrivilegedAffordanceV1,
                true,
                MATCHED_CANDIDATE_COUNT,
            )
        })
    };

    for exposure in 0_u64..8 {
        let sources = sources_at(5_000 + exposure * 2);
        let [(frame_a, tick_a), (frame_b, tick_b)] =
            paired_chemistry_tick(&mut backend, handles, &phenotype, &physiology, &sources);
        assert_eq!(
            (
                frame_a.candidates().len(),
                frame_b.candidates().len(),
                tick_a.selection.candidate_index,
                tick_b.selection.candidate_index
            ),
            (MATCHED_CANDIDATE_COUNT, MATCHED_CANDIDATE_COUNT, 0, 0)
        );
        assert_eq!(tick_a.selection, tick_b.selection);
        assert_eq!(tick_a.factorized_motor_candidates, tick_b.factorized_motor_candidates);
        let nutrition = BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() };
        let (patch_a, rec_a) =
            sealed_reward(handles[0], &phenotype, &physiology, &frame_a, &tick_a, exposure + 1, nutrition);
        let (patch_b, rec_b) =
            sealed_reward(handles[1], &phenotype, &physiology, &frame_b, &tick_b, exposure + 1, nutrition);
        backend.apply_sealed_outcome_batch(&[(handles[0], &patch_a, &rec_a), (handles[1], &patch_b, &rec_b)]).unwrap();
    }

    assert_eq!(
        backend.read_active_fast_weights_for_test(handles[0]).unwrap(),
        backend.read_active_fast_weights_for_test(handles[1]).unwrap(),
        "identically trained slots must enter sleep with identical fast weights"
    );

    backend.zero_replay_eligibility_samples_for_test(handles[1]).unwrap();
    assert!(backend
        .build_sleep_replay_batch(handles[0])
        .unwrap()
        .eligibility_samples
        .iter()
        .any(|s| s.eligibility_q15 != 0));
    assert!(backend
        .build_sleep_replay_batch(handles[1])
        .unwrap()
        .eligibility_samples
        .iter()
        .all(|s| s.eligibility_q15 == 0));

    let [replayed_receipt, ablated_receipt] = handles.map(|h| {
        let (_, req, staged) = stage_sleep(&mut backend, h, 1);
        backend.commit_sleep_consolidation(h, &req, &staged.staged).unwrap()
    });
    assert!(replayed_receipt.replay_induced_fast_l1 > 0.0 && ablated_receipt.replay_induced_fast_l1 == 0.0);

    let mut max_post_wake_delta = 0.0_f32;
    for offset in 0..POST_WAKE_PROBE_TICKS {
        let sources = sources_at(5_100 + offset);
        let ticks = paired_chemistry_tick(&mut backend, handles, &phenotype, &physiology, &sources);
        for (frame, tick) in &ticks {
            assert_eq!((frame.candidates().len(), tick.selection.candidate_index), (MATCHED_CANDIDATE_COUNT, 0));
        }
        max_post_wake_delta = max_post_wake_delta.max((ticks[0].1.selection.logit - ticks[1].1.selection.logit).abs());
        for (_, tick) in &ticks {
            discard_tick(&mut backend, tick);
        }
    }
    eprintln!(
        "replay-causality: replay_fast_l1={} ablated_fast_l1={} max_post_wake_same_candidate_logit_delta={} probe_ticks={POST_WAKE_PROBE_TICKS}",
        replayed_receipt.replay_induced_fast_l1, ablated_receipt.replay_induced_fast_l1, max_post_wake_delta,
    );
    assert!(
        max_post_wake_delta > LOGIT_TOLERANCE,
        "GPU replay payload must causally alter the selected logit within the bounded post-wake probe window: max_delta={max_post_wake_delta}",
    );
}
