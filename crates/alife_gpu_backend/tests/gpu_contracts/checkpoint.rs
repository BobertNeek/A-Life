//! Real-hardware exact checkpoint/restore acceptance for the GPU-authoritative brain.
use crate::{
    install_single_recorded_pressure, learned_n512, poll_capture_ready, poll_capture_until_done, sealed_reward,
    sleep::stage_sleep, support,
};
use alife_core::{BodyEventDelta, OrganismId, SensorProfile, Tick};
use alife_gpu_backend::{GpuBrainRestoreRequest, GpuClosedLoopBackend, GpuExactPopulationCapturePollV1};

fn assert_pending_checkpoint_roundtrip() {
    let organism = OrganismId(71_001);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4_000,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let mut source = GpuClosedLoopBackend::new_test_session().unwrap();
    let physiology = support::test_physiology(71_001, &phenotype).unwrap();
    let source_handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &frame).unwrap();
    let snapshot = source.snapshot_brain(source_handle, Tick::new(4_000)).unwrap();
    let checkpoint_digest = snapshot.canonical_digest();
    let compact = source.compact_checkpoint_authority(source_handle).unwrap();
    let mut capture_ticket = source.submit_exact_population_capture(Tick::new(4_000), 1, &[source_handle]).unwrap();
    let capture = poll_capture_ready(&mut source, &mut capture_ticket);
    assert_eq!(capture.rows()[0].compact_checkpoint_authority().unwrap(), compact);

    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let receipt = restored
        .restore_brain(organism, phenotype.clone(), GpuBrainRestoreRequest::try_new(snapshot).unwrap())
        .unwrap();
    assert_eq!(receipt.checkpoint_digest, checkpoint_digest);
    assert_eq!(
        restored.snapshot_brain(receipt.handle, Tick::new(4_000)).unwrap().canonical_digest(),
        checkpoint_digest
    );

    let pending = receipt.pending_eligibility.expect("pending checkpoint must mint a new-process receipt");
    let identity = *pending.identity();
    restored.discard_pending_eligibility(receipt.handle, &identity).unwrap();
    assert!(restored.discard_pending_eligibility(receipt.handle, &identity).is_err());

    let next_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4_001,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (_, next_tick) =
        support::tick_with_receptors(&mut restored, receipt.handle, &phenotype, &physiology, &next_frame).unwrap();
    assert_eq!(next_tick.handle, receipt.handle);
}

fn assert_learned_checkpoint_roundtrip() {
    let organism = OrganismId(71_002);
    let (mut source, source_handle, phenotype, physiology, learning_tick) = learned_n512(71_002, 5_000);
    let snapshot = source.snapshot_brain(source_handle, Tick::new(5_001)).unwrap();
    let digest = snapshot.canonical_digest();
    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let restore = restored
        .restore_brain(organism, phenotype.clone(), GpuBrainRestoreRequest::try_new(snapshot).unwrap())
        .unwrap();
    assert_eq!(restore.checkpoint_digest, digest);
    assert!(restore.pending_eligibility.is_none());

    let probe = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        5_002,
        SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (final_probe, _) = support::empty_recall(&probe);
    install_single_recorded_pressure(&mut source, source_handle, &final_probe, Tick::new(5_001), Some(&learning_tick));
    install_single_recorded_pressure(&mut restored, restore.handle, &final_probe, Tick::new(5_001), None);
    let (source_probe, source_tick) =
        support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &probe).unwrap();
    let (probe, restored_tick) =
        support::tick_with_receptors(&mut restored, restore.handle, &phenotype, &physiology, &probe).unwrap();
    assert_eq!(
        (
            source_probe.frame_digest(),
            probe.frame_digest(),
            source_tick.throttle.level,
            restored_tick.throttle.level,
            restored_tick.throttle.microsteps,
            source_tick.pressure.completed_gpu_time_ns,
            source_tick.pressure.queue_depth,
            restored_tick.pressure.completed_gpu_time_ns,
            restored_tick.pressure.queue_depth,
            source_tick.selection.candidate_index,
            source_tick.selection.logit.to_bits(),
        ),
        (
            final_probe.frame_digest(),
            final_probe.frame_digest(),
            alife_core::NeuralThrottleLevel::Full,
            source_tick.throttle.level,
            source_tick.throttle.microsteps,
            0,
            0,
            0,
            0,
            restored_tick.selection.candidate_index,
            restored_tick.selection.logit.to_bits(),
        )
    );
    assert_eq!(restored_tick.throttle.enabled_route_ids, source_tick.throttle.enabled_route_ids);

    let (duplicate, duplicate_receptors) = sealed_reward(
        restore.handle,
        &phenotype,
        &physiology,
        &probe,
        &restored_tick,
        1,
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
    );
    assert!(restored.apply_sealed_outcome(restore.handle, &duplicate, &duplicate_receptors).is_err());
}

fn assert_completed_sleep_staging_restore() {
    let organism = OrganismId(71_003);
    let (mut source, handle, phenotype, _, _) = learned_n512(71_003, 6_000);
    let (replay, request, staged) = stage_sleep(&mut source, handle, 1);
    let completed_parts = source.snapshot_completed_sleep_staging(handle, &request, &staged.staged).unwrap();
    let snapshot = source.snapshot_brain(handle, Tick::new(6_001)).unwrap();

    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let restore =
        restored.restore_brain(organism, phenotype, GpuBrainRestoreRequest::try_new(snapshot).unwrap()).unwrap();
    let restored_staging = restored
        .restore_completed_sleep_staging(restore.handle, &request, &replay, &staged.staged, completed_parts.clone())
        .unwrap();
    assert_eq!(restored_staging.staged, staged.staged);
    assert_eq!(
        restored.snapshot_completed_sleep_staging(restore.handle, &request, &staged.staged).unwrap(),
        completed_parts
    );
    assert_eq!(restored.build_sleep_replay_batch(restore.handle).unwrap(), replay);
    let mut other_request = request;
    other_request.input_digest[0] ^= 1;
    assert!(restored.snapshot_completed_sleep_staging(restore.handle, &other_request, &staged.staged).is_err());

    let first = restored.commit_sleep_consolidation(restore.handle, &request, &restored_staging.staged).unwrap();
    let second = restored.commit_sleep_consolidation(restore.handle, &request, &restored_staging.staged).unwrap();
    assert_eq!(
        (first.commit_digest, first.output_generation, first.generation_swaps),
        (second.commit_digest, request.expected_output_generation, 1)
    );
}

#[test]
fn checkpoint_roundtrips_preserve_pending_learned_and_completed_sleep_state() {
    assert_pending_checkpoint_roundtrip();
    assert_learned_checkpoint_roundtrip();
    assert_completed_sleep_staging_restore();
}

#[test]
fn exact_population_capture_is_one_nonblocking_identity_bound_gpu_transaction() {
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let organisms = [OrganismId(5_105), OrganismId(5_106)];
    let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
    println!(
        "PHASE31_GPU_ADAPTER={} BACKEND={:?}",
        backend.hardware_receipt().adapter_name,
        backend.hardware_receipt().backend_api
    );
    let handles = organisms.map(|organism| backend.insert_brain(organism, phenotype.clone()).unwrap());
    let submissions_before_rejection = backend.exact_population_capture_metrics().gpu_copy_submissions;
    let mut foreign_backend = GpuClosedLoopBackend::new_test_session().unwrap();
    let foreign = foreign_backend.insert_brain(OrganismId(71_103), phenotype.clone()).unwrap();
    let stale = backend.insert_brain(OrganismId(71_104), phenotype).unwrap();
    backend.remove_brain(stale).unwrap();
    for bad in [&[foreign][..], &[stale][..], &handles[..1]] {
        assert!(backend.submit_exact_population_capture(Tick::new(100), 1, bad).is_err());
    }
    assert_eq!(
        backend.exact_population_capture_metrics().gpu_copy_submissions,
        submissions_before_rejection,
        "foreign and stale identity must fail before GPU submission"
    );

    let mut tick_t = backend.submit_exact_population_capture(Tick::new(100), 1, &handles).unwrap();
    assert_eq!(
        (tick_t.capture_transaction_generation(), tick_t.gpu_copy_submissions(), tick_t.map_operations()),
        (1, 1, 1)
    );
    assert_ne!(tick_t.population_set_digest(), [0; 4]);
    assert!(tick_t.staging_bytes() > 0);

    // The later topology upload is queued after the capture copy. It may
    // advance the live resident before mapping completes, but cannot change
    // the already ordered tick-T bytes.
    backend.set_v11_dendritic_branches(handles[0], alife_core::DendriticBranchSet::default()).unwrap();

    let captured_t = poll_capture_ready(&mut backend, &mut tick_t);
    assert_eq!(
        (
            captured_t.checkpoint_tick(),
            captured_t.capture_transaction_generation(),
            captured_t.population_set_digest(),
            captured_t.rows().len()
        ),
        (Tick::new(100), 1, tick_t.population_set_digest(), handles.len())
    );
    for (row, handle) in captured_t.rows().iter().zip(handles) {
        let id = row.identity();
        assert_eq!(
            (id.organism_id, id.class_id, id.slot, id.slot_generation, id.phenotype_hash, id.activity_sequence_cursor),
            (handle.organism_id(), handle.class_id(), handle.slot(), handle.generation(), handle.phenotype_hash(), 1)
        );
        assert!(
            id.graph_epoch > 0
                && id.logical_dispatch_generation > 0
                && id.active_activation_side <= 1
                && id.active_weight_generation > 0
                && id.active_weight_bank <= 1
                && id.active_eligibility_generation > 0
                && id.active_eligibility_bank <= 1
                && id.replay_journal_generation > 0
                && id.transaction_generation > 0
                && id.last_throttle.is_none()
                && id.last_work.is_none()
                && !row.immutable_plan_bytes().is_empty()
                && !row.immutable_weight_bytes().is_empty()
                && !row.mutable_state_bytes().is_empty()
        );
    }

    let mut after_advance = backend.submit_exact_population_capture(Tick::new(101), 2, &handles).unwrap();
    let captured_after = poll_capture_ready(&mut backend, &mut after_advance);
    assert_ne!(
        captured_t.rows()[0].immutable_plan_bytes(),
        captured_after.rows()[0].immutable_plan_bytes(),
        "the first capture must retain immutable tick-T bytes after live advance"
    );
    assert_ne!(
        captured_t.rows()[0].identity().v11,
        captured_after.rows()[0].identity().v11,
        "the capture identity must bind the graph state paired with the copied plan"
    );
    assert_eq!(captured_t.rows()[1], captured_after.rows()[1]);
    assert_eq!((tick_t.retained_staging_bytes(), after_advance.retained_staging_bytes()), (0, 0));

    let released_before_failure = backend.exact_population_capture_metrics().released_staging_bytes;
    let mut forced_failure = backend.submit_exact_population_capture(Tick::new(101), 3, &handles).unwrap();
    let forced_bytes = forced_failure.staging_bytes();
    forced_failure.force_decode_identity_failure_for_test();
    let failure = match poll_capture_until_done(&mut backend, &mut forced_failure) {
        GpuExactPopulationCapturePollV1::Failed(failure) => failure,
        other => panic!("forced identity mismatch did not fail as expected: {other:?}"),
    };
    assert_eq!(failure.stage, alife_gpu_backend::GpuExactPopulationCaptureFailureStageV1::DecodeIdentity);
    assert_eq!(forced_failure.retained_staging_bytes(), 0);
    assert_eq!(
        backend.exact_population_capture_metrics().released_staging_bytes,
        released_before_failure + forced_bytes
    );
    assert!(matches!(
        backend.poll_exact_population_capture(&mut forced_failure).unwrap(),
        GpuExactPopulationCapturePollV1::Failed(repeated) if repeated == failure
    ));
    assert_eq!(
        backend.exact_population_capture_metrics().released_staging_bytes,
        released_before_failure + forced_bytes,
        "terminal failure polling must not release or account staging twice"
    );
}
