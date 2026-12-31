use alife_core::{
    ActionId, CandidateActionFamily, CandidateFeatureDigest, ConsolidationDriverEvent, ConsolidationIntent,
    ConsolidationJobId, ConsolidationStagedOutput, ConsolidationState, DurationTicks, GpuConsolidationRequest,
    HomeostaticParameters, HomeostaticSnapshot, NeuromodulatorSample, NormalizedScalar, PerceptionFrameDigest,
    PhenotypeHash, ReplayCapturePlan, SleepConsolidationConfig, SleepController, SleepPhase, SleepReplayEvent,
    SleepReplayJournal, SleepState, Tick, Validate, GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
};

fn replay_event(sequence: u64) -> SleepReplayEvent {
    SleepReplayEvent {
        sequence_id: alife_core::ExperienceSequenceId(sequence),
        originating_tick: Tick::new(sequence - 1),
        frame_digest: PerceptionFrameDigest([sequence, 2, 3, 4]),
        candidate_feature_digest: CandidateFeatureDigest([sequence, 9]),
        action_id: ActionId(200 + sequence as u32),
        family: CandidateActionFamily::Contact,
        modulator: NeuromodulatorSample::from_components(0.4, 0.1, 0.2, 0.0, 0.3).unwrap(),
    }
}

#[test]
fn sleep_phase_and_consolidation_state_raw_values_are_frozen() {
    for (phase, raw) in [
        (SleepPhase::Awake, 1),
        (SleepPhase::EnteringSleep, 2),
        (SleepPhase::Consolidating, 3),
        (SleepPhase::Waking, 4),
        (SleepPhase::ForcedRecoverySleep, 5),
    ] {
        assert_eq!(phase.raw(), raw);
        assert_eq!(SleepPhase::try_from_raw(raw).unwrap(), phase);
    }
    assert!(SleepPhase::try_from_raw(0).is_err());
    assert!(SleepPhase::try_from_raw(6).is_err());
    assert_eq!(ConsolidationState::None.kind_raw(), 0);
}

fn valid_request_for(cycle_id: u64, replay_digest: [u64; 4]) -> GpuConsolidationRequest {
    let mut request = GpuConsolidationRequest {
        schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
        request_flags: 0,
        cycle_id,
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
    request
}

fn automatic_test_controller() -> SleepController {
    SleepController::new(SleepConsolidationConfig {
        fatigue_threshold: NormalizedScalar::new(0.8).unwrap(),
        sleep_pressure_threshold: NormalizedScalar::new(0.8).unwrap(),
        entering_duration: DurationTicks::new(1),
        waking_duration: DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    })
    .unwrap()
}

fn fatigued_homeostasis(tick: Tick) -> HomeostaticSnapshot {
    let mut drives = alife_core::DriveSnapshot::baseline();
    drives.fatigue = 0.99;
    let mut hormones = alife_core::EndocrineSnapshot::baseline();
    hormones.sleep_pressure = 0.99;
    HomeostaticSnapshot::new(tick, drives, hormones).unwrap()
}

fn assert_sleep_state_round_trip(state: SleepState) {
    state.validate_contract().unwrap();
    let json = serde_json::to_vec(&state).unwrap();
    let from_json: SleepState = serde_json::from_slice(&json).unwrap();
    assert_eq!(from_json, state);
    let config = bincode::config::standard();
    let bytes = bincode::serde::encode_to_vec(state, config).unwrap();
    let (from_binary, consumed) = bincode::serde::decode_from_slice::<SleepState, _>(&bytes, config).unwrap();
    assert_eq!(from_binary, state);
    assert_eq!(consumed, bytes.len());
}

#[test]
fn driver_events_are_ordered_replay_protected_and_commit_exactly_once() {
    let mut controller = automatic_test_controller();
    controller
        .evaluate_homeostasis(&fatigued_homeostasis(Tick::ZERO), HomeostaticParameters::reference(), Tick::ZERO)
        .unwrap();
    controller.advance(Tick::new(1)).unwrap();
    let intent = ConsolidationIntent { cycle_id: 1 };
    let replay_digest = [61, 62, 63, 64];
    let request = valid_request_for(intent.cycle_id, replay_digest);
    let job_id = ConsolidationJobId::try_from_raw(9).unwrap();
    let before = controller.state();
    assert!(controller
        .apply_consolidation_driver_event(ConsolidationDriverEvent::Submitted { request, job_id })
        .is_err());
    assert_eq!(controller.state(), before);
    let replay_persisted = ConsolidationDriverEvent::ReplayAssetPersisted {
        intent,
        replay_digest,
        replay_event_count: 1,
        replay_eligibility_sample_count: 1,
    };
    controller.apply_consolidation_driver_event(replay_persisted).unwrap();
    let pending = controller.state();
    assert!(controller.apply_consolidation_driver_event(replay_persisted).is_err());
    assert_eq!(controller.state(), pending);
    let prepared = ConsolidationDriverEvent::Prepared { request };
    controller.apply_consolidation_driver_event(prepared).unwrap();
    let prepared_state = controller.state();
    assert!(controller.apply_consolidation_driver_event(prepared).is_err());
    assert_eq!(controller.state(), prepared_state);
    controller.apply_consolidation_driver_event(ConsolidationDriverEvent::Submitted { request, job_id }).unwrap();
    let mut staged = valid_staged(&request);
    staged.job_id = job_id;
    staged.staging_digest = staged.recompute_staging_digest(&request, 1, 1).unwrap();
    controller.apply_consolidation_driver_event(ConsolidationDriverEvent::Completed { request, staged }).unwrap();
    let committed = ConsolidationDriverEvent::Committed {
        cycle_id: request.cycle_id,
        output_generation: staged.output_generation,
        output_digest: staged.output_digest,
    };
    controller.apply_consolidation_driver_event(committed).unwrap();
    let committed_state = controller.state();
    assert!(controller.apply_consolidation_driver_event(committed).is_err());
    assert_eq!(controller.state(), committed_state);
    controller.advance(Tick::new(2)).unwrap();
    controller.advance(Tick::new(3)).unwrap();
    let awake = controller.state();
    assert_eq!(awake.phase, SleepPhase::Awake);
    assert_eq!(awake.cycles_completed, 1);
    assert_eq!(awake.last_consolidated_cycle_id, 1);
    assert!(controller.apply_consolidation_driver_event(committed).is_err());
    assert_eq!(controller.state(), awake);
}

fn valid_staged(request: &GpuConsolidationRequest) -> ConsolidationStagedOutput {
    let mut staged = ConsolidationStagedOutput {
        job_id: ConsolidationJobId::try_from_raw(3).unwrap(),
        output_generation: request.expected_output_generation,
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
    staged.staging_digest = staged.recompute_staging_digest(request, 1, 1).unwrap();
    staged
}

