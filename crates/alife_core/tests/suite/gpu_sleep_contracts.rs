use crate::fx::ns;
use alife_core::*;

#[test]
fn sleep_phase_and_consolidation_state_raw_values_are_frozen() {
    for (phase, raw) in [
        (SleepPhase::Awake, 1),
        (SleepPhase::EnteringSleep, 2),
        (SleepPhase::Consolidating, 3),
        (SleepPhase::Waking, 4),
        (SleepPhase::ForcedRecoverySleep, 5),
    ] {
        assert_eq!((phase.raw(), SleepPhase::try_from_raw(raw).unwrap()), (raw, phase));
    }
    assert!(
        SleepPhase::try_from_raw(0).is_err()
            && SleepPhase::try_from_raw(6).is_err()
            && ConsolidationState::None.kind_raw() == 0
    );
}

#[test]
fn driver_events_are_ordered_replay_protected_and_commit_exactly_once() {
    let mut ctrl = SleepController::new(SleepConsolidationConfig {
        fatigue_threshold: ns(0.8),
        sleep_pressure_threshold: ns(0.8),
        entering_duration: DurationTicks::new(1),
        waking_duration: DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    })
    .unwrap();
    let fatigued = HomeostaticSnapshot::new(
        Tick::ZERO,
        DriveSnapshot { fatigue: 0.99, ..DriveSnapshot::baseline() },
        EndocrineSnapshot { sleep_pressure: 0.99, ..EndocrineSnapshot::baseline() },
    )
    .unwrap();
    ctrl.evaluate_homeostasis(&fatigued, HomeostaticParameters::reference(), Tick::ZERO).unwrap();
    ctrl.advance(Tick::new(1)).unwrap();
    let (intent, replay_digest, job_id) =
        (ConsolidationIntent { cycle_id: 1 }, [61, 62, 63, 64], ConsolidationJobId::try_from_raw(9).unwrap());
    let mut request = GpuConsolidationRequest {
        schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
        request_flags: 0,
        cycle_id: 1,
        phenotype_hash: PhenotypeHash([1, 2, 3, 4]),
        input_generation: 9,
        expected_output_generation: 10,
        input_digest: [5, 6, 7, 8],
        replay_digest,
        max_replay_events: 8,
        max_replay_eligibility_samples: 32,
        request_digest: [0; 4],
    };
    request.request_digest = request.recompute_request_digest().unwrap();
    let mut staged = ConsolidationStagedOutput {
        job_id,
        output_generation: 10,
        output_weight_bank: 1,
        output_digest: [13, 14, 15, 16],
        eligibility_reset_generation: 8,
        output_eligibility_bank: 0,
        eligibility_output_digest: [17, 18, 19, 20],
        replay_journal_generation: 7,
        replay_journal_cursor: 0,
        replay_journal_event_count: 0,
        replay_journal_output_digest: [21, 22, 23, 24],
        staging_digest: [0; 4],
        promoted_fast_l1_bits: 0.5_f32.to_bits(),
        replay_induced_fast_l1_bits: 0.25_f32.to_bits(),
    };
    staged.staging_digest = staged.recompute_staging_digest(&request, 1, 1).unwrap();

    let before = ctrl.state();
    assert!(
        ctrl.apply_consolidation_driver_event(ConsolidationDriverEvent::Submitted { request, job_id }).is_err()
            && ctrl.state() == before
    );
    let replay_ev = ConsolidationDriverEvent::ReplayAssetPersisted {
        intent,
        replay_digest,
        replay_event_count: 1,
        replay_eligibility_sample_count: 1,
    };
    let prepared_ev = ConsolidationDriverEvent::Prepared { request };
    let committed_ev =
        ConsolidationDriverEvent::Committed { cycle_id: 1, output_generation: 10, output_digest: staged.output_digest };
    for ev in [replay_ev, prepared_ev] {
        ctrl.apply_consolidation_driver_event(ev).unwrap();
        let s = ctrl.state();
        assert!(ctrl.apply_consolidation_driver_event(ev).is_err() && ctrl.state() == s);
    }
    ctrl.apply_consolidation_driver_event(ConsolidationDriverEvent::Submitted { request, job_id }).unwrap();
    ctrl.apply_consolidation_driver_event(ConsolidationDriverEvent::Completed { request, staged }).unwrap();
    ctrl.apply_consolidation_driver_event(committed_ev).unwrap();
    let committed_state = ctrl.state();
    assert!(ctrl.apply_consolidation_driver_event(committed_ev).is_err() && ctrl.state() == committed_state);
    ctrl.advance(Tick::new(2)).unwrap();
    ctrl.advance(Tick::new(3)).unwrap();
    let awake = ctrl.state();
    assert_eq!((awake.phase, awake.cycles_completed, awake.last_consolidated_cycle_id), (SleepPhase::Awake, 1, 1));
    assert!(ctrl.apply_consolidation_driver_event(committed_ev).is_err() && ctrl.state() == awake);
}
