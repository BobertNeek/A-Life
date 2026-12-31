//! Portable GPU brain state and sleep-transaction persistence.

use alife_core::*;
use alife_world::persistence::{
    ExactCognitiveCheckpointState, GpuBackendProvenanceSave, GpuBrainAssetRef, GpuBrainSaveState, GpuSleepAssetState,
    MemorySidecarSaveState, NeuralGpuBackendApi, PortableAssetDigest, ThrottleReplaySaveState,
    TopologySidecarSaveSummary, GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION, GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION,
    V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
};
use alife_world::TrackedObjectRegistry;

fn asset(label: &str) -> GpuBrainAssetRef {
    GpuBrainAssetRef { asset_id: label.into(), digest: PortableAssetDigest::for_bytes(label.as_bytes()) }
}

#[test]
fn r06_exact_cognitive_checkpoint_preserves_acquired_predictor_and_rejects_legacy() {
    let (organism, tick) = (OrganismId(71), Tick::new(9));
    let condition = JointMotorCondition::new(vec![MotorChannelFactor {
        channel: MotorChannel::Vocal,
        primitive: ActionId(7),
        intensity: 0.8,
        duration_ticks: 1,
        direction: Vec3f::ZERO,
        stand_off_distance: 0.0,
        confidence: 0.9,
        target: Some(ActionTarget::new(Some(WorldEntityId(91)), None)),
        payload: vec![3, 17],
        coordination_group: 0,
    }])
    .unwrap();
    let target = PredictionTargetReceipt::for_successor(
        organism,
        ExperienceSequenceId(1),
        ActionId(7),
        tick,
        [1, 2, 3, 4],
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        condition,
        SemanticStateVector::new(vec![0.1, 0.9]).unwrap(),
    )
    .unwrap();
    let mut predictor = GroundedSuccessorPredictor::default();
    for _ in 0..8 {
        predictor.observe(&target).unwrap();
    }
    let prediction = predictor.predict(target.source_state(), target.motor_condition()).unwrap();
    let mut context = CognitiveContextFrame::empty(organism, ExperienceSequenceId(1), tick).unwrap();
    context.prediction.source_digest = target.source_digest;
    context.prediction.semantic_state_abi = target.source_state.abi_version;
    context.prediction.source_state = Some(target.source_state.clone());
    context.prediction.motor_condition_magnitude = NormalizedScalar::new(target.motor_condition_magnitude).unwrap();
    context.prediction.category_coverage = Some(prediction.category_coverage);
    let checkpoint = ExactCognitiveCheckpointState {
        schema_version: V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
        organism_id: organism,
        checkpoint_tick: tick,
        cognitive_context: context,
        predictor,
        selected_motor_bundle: None,
        cognitive_work: CognitiveWorkReceipt::zero(),
        sleep_state: SleepState::awake_at(tick),
        last_sleep_work: None,
        dendritic_branches: DendriticBranchSet::new(Vec::new()).unwrap(),
        structural_plasticity: StructuralPlasticityState::new(512, StructuralPlasticityConfig::default()).unwrap(),
        structural_edit_receipts: Vec::new(),
        last_sleep_report: None,
        runtime_cognition: None,
        private_training_sampling: None,
    };
    let encoded = checkpoint.encode().unwrap();
    assert!(!std::str::from_utf8(&encoded).unwrap().contains("private_training_sampling"));
    let mut sampled = checkpoint.clone();
    sampled.private_training_sampling =
        Some(br#"{"seed":17,"counter":23456,"temperature":0.75,"demonstrator":null}"#.to_vec());
    assert_eq!(ExactCognitiveCheckpointState::decode(&sampled.encode().unwrap()).unwrap(), sampled);
    sampled.private_training_sampling = Some(vec![0; 4097]);
    assert!(sampled.encode().is_err());
    let restored = ExactCognitiveCheckpointState::decode(&encoded).unwrap();
    assert_eq!(restored, checkpoint);
    assert_eq!(restored.predictor.predict(target.source_state(), target.motor_condition()).unwrap(), prediction);
    let mut legacy = serde_json::to_value(&checkpoint).unwrap();
    legacy["predictor"] = serde_json::json!({"semantic_state_abi":1,"semantic_state_count":2,"motor_condition_abi":1,"input_feature_count":285,"learning_rate":0.25,"weights":[0.125],"last_update":null});
    let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
    assert!(ExactCognitiveCheckpointState::decode(&legacy_bytes).is_err());
    assert_eq!(ExactCognitiveCheckpointState::decode(&encoded).unwrap(), checkpoint);
}

fn request_and_staged() -> (GpuConsolidationRequest, ConsolidationStagedOutput) {
    let mut req = GpuConsolidationRequest {
        schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
        request_flags: 0,
        cycle_id: 1,
        phenotype_hash: PhenotypeHash([1, 2, 3, 4]),
        input_generation: 9,
        expected_output_generation: 10,
        input_digest: [5, 6, 7, 8],
        replay_digest: [9, 10, 11, 12],
        max_replay_events: 8,
        max_replay_eligibility_samples: 64,
        request_digest: [0; 4],
    };
    req.request_digest = req.recompute_request_digest().unwrap();
    let mut staged = ConsolidationStagedOutput {
        job_id: ConsolidationJobId::try_from_raw(7).unwrap(),
        output_generation: req.expected_output_generation,
        output_weight_bank: 1,
        output_digest: [13, 14, 15, 16],
        eligibility_reset_generation: 11,
        output_eligibility_bank: 0,
        eligibility_output_digest: [17, 18, 19, 20],
        replay_journal_generation: 12,
        replay_journal_cursor: 0,
        replay_journal_event_count: 0,
        replay_journal_output_digest: [21, 22, 23, 24],
        staging_digest: [0; 4],
        promoted_fast_l1_bits: 0.5_f32.to_bits(),
        replay_induced_fast_l1_bits: 0.25_f32.to_bits(),
    };
    staged.staging_digest = staged.recompute_staging_digest(&req, 1, 1).unwrap();
    (req, staged)
}

fn save_for_sleep(phase: SleepPhase, consolidation: ConsolidationState) -> GpuBrainSaveState {
    let sleep = if phase == SleepPhase::Awake {
        SleepState::awake_at(Tick::new(40))
    } else {
        SleepState {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            phase,
            phase_started_tick: Tick::new(40),
            entered_sleep_tick: Some(Tick::new(32)),
            cycles_completed: 0,
            last_trigger: Some(SleepTrigger::FatigueThreshold),
            active_cycle_id: 1,
            last_consolidated_cycle_id: 0,
            consolidation,
        }
    };
    sleep.validate_contract().unwrap();
    let organism_id = OrganismId(44);
    let sp = SensorProfileIdentity {
        profile_id: SensorProfile::PrivilegedAffordanceV1.into(),
        profile_schema_version: 1,
        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
    };
    let mem = MemorySidecarState::new_profiled(
        organism_id,
        sp,
        MemoryBankConfig::new(64, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap();
    let topo = TopologySidecar::new_profiled(organism_id, sp, TopologicalMapConfig::default()).unwrap();
    let mut prov = GpuBackendProvenanceSave {
        schema_version: GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION,
        backend_api_raw: NeuralGpuBackendApi::Vulkan.raw(),
        vendor_id: 0x1002,
        device_id: 0x744c,
        backend_version_major: 0,
        backend_version_minor: 1,
        backend_version_patch: 0,
        adapter_name_len: 0,
        adapter_name_utf8: [0; 128],
        driver_digest: [1, 2, 3, 4],
        required_features_digest: [5, 6, 7, 8],
        required_limits_digest: [9, 10, 11, 12],
        available_features_digest: [13, 14, 15, 16],
        adapter_limits_digest: [17, 18, 19, 20],
    };
    prov.set_adapter_name("fixture-vulkan-adapter").unwrap();
    let committed = matches!(sleep.consolidation, ConsolidationState::Committed { .. });
    let completed = matches!(sleep.consolidation, ConsolidationState::Completed { .. });
    let replay_req = matches!(
        sleep.consolidation,
        ConsolidationState::Pending { .. }
            | ConsolidationState::Prepared { .. }
            | ConsolidationState::Submitted { .. }
            | ConsolidationState::Completed { .. }
    );
    let policy = BrainActivityPolicyV1::production_current();
    GpuBrainSaveState {
        schema_version: GPU_BRAIN_SAVE_STATE_SCHEMA_VERSION,
        organism_id,
        phenotype_hash: PhenotypeHash([1, 2, 3, 4]),
        capacity_class_id: BrainCapacityClass::n512().id(),
        sensor_profile: sp,
        immutable_phenotype: asset("immutable-phenotype"),
        phenotype_compiler_inputs: asset("compiler-inputs"),
        live_structural_topology: Some(asset("live-structural-topology")),
        legacy_nano512_compatibility_receipt: None,
        active_weight_generation: if committed { 10 } else { 9 },
        active_weight_bank: u8::from(committed),
        active_eligibility_bank: 0,
        learning_transaction_generation: 6,
        lifetime_weights: asset(if committed { "staged-lifetime" } else { "lifetime" }),
        fast_weights: asset(if committed { "staged-fast" } else { "fast" }),
        eligibility: asset(if committed { "staged-eligibility" } else { "eligibility" }),
        replay_journal: asset(if committed { "staged-replay" } else { "replay" }),
        replay_journal_generation: if committed { 12 } else { 5 },
        replay_journal_cursor: 0,
        replay_journal_event_count: u32::from(!committed),
        activation_state: asset("activations"),
        neuron_homeostasis: asset("neuron-homeostasis"),
        checkpoint_tick: Tick::new(40),
        exact_cognitive_state: None,
        last_learning_replay_key: None,
        pending_eligibility: None,
        pending_experience_transaction: None,
        memory: MemorySidecarSaveState::from_sidecar(&mem, asset("memory-active"), None, None).unwrap(),
        topology: TopologySidecarSaveSummary::from_sidecar(&topo, asset("topology")).unwrap(),
        tracked_objects: TrackedObjectRegistry::new(0x000A_11FE, 1_024).unwrap().save_state(organism_id).unwrap(),
        language_grounding: LanguageGroundingLedger::default(),
        life_statistics: Some(PassiveLifeStatistics::new(organism_id, Tick::ZERO).unwrap()),
        sleep,
        sleep_assets: GpuSleepAssetState {
            replay_batch: replay_req.then(|| asset("sleep-replay")),
            lifetime_staging: completed.then(|| asset("staged-lifetime")),
            fast_staging: completed.then(|| asset("staged-fast")),
            eligibility_staging: completed.then(|| asset("staged-eligibility")),
            replay_journal_staging: completed.then(|| asset("staged-replay")),
        },
        backend_provenance: prov,
        runtime_profile_id: 1,
        runtime_profile_digest: [31, 32, 33, 34],
        activity_policy_version: policy.policy_version,
        activity_policy_digest: policy.policy_digest,
        throttle_replay: ThrottleReplaySaveState::bootstrap(asset("throttle-sequence")).unwrap(),
    }
}

#[test]
fn completed_sleep_promotion_moves_exact_staging_refs_into_committed_main_state() {
    let (request, staged) = request_and_staged();
    let completed = save_for_sleep(SleepPhase::Consolidating, ConsolidationState::Completed { request, staged });
    let old = (completed.lifetime_weights.clone(), completed.fast_weights.clone());
    let expected_assets = (
        completed.sleep_assets.lifetime_staging.clone().unwrap(),
        completed.sleep_assets.fast_staging.clone().unwrap(),
        completed.sleep_assets.eligibility_staging.clone().unwrap(),
        completed.sleep_assets.replay_journal_staging.clone().unwrap(),
    );
    let committed = completed.promoted_completed_sleep_state().unwrap();
    assert_eq!((completed.lifetime_weights, completed.fast_weights), old);
    assert_eq!(
        (
            committed.lifetime_weights.clone(),
            committed.fast_weights.clone(),
            committed.eligibility.clone(),
            committed.replay_journal.clone()
        ),
        expected_assets
    );
    assert_eq!(
        (
            committed.active_weight_generation,
            committed.active_weight_bank,
            committed.active_eligibility_bank,
            committed.learning_transaction_generation
        ),
        (
            staged.output_generation,
            staged.output_weight_bank,
            staged.output_eligibility_bank,
            completed.learning_transaction_generation + 1
        )
    );
    assert_eq!(
        (committed.replay_journal_generation, committed.replay_journal_cursor, committed.replay_journal_event_count),
        (staged.replay_journal_generation, staged.replay_journal_cursor, staged.replay_journal_event_count)
    );
    assert_eq!(
        committed.sleep.consolidation,
        ConsolidationState::Committed {
            cycle_id: request.cycle_id,
            output_generation: staged.output_generation,
            output_digest: staged.output_digest
        }
    );
    assert_eq!(committed.sleep_assets, GpuSleepAssetState::default());
    committed.validate().unwrap();
}

#[test]
fn impossible_phase_asset_and_pending_transaction_combinations_are_rejected() {
    let (request, staged) = request_and_staged();
    let pending = ConsolidationState::Pending {
        intent: ConsolidationIntent { cycle_id: 1 },
        replay_digest: request.replay_digest,
        replay_event_count: 1,
        replay_eligibility_sample_count: 1,
    };
    let mut missing_replay = save_for_sleep(SleepPhase::Consolidating, pending);
    missing_replay.sleep_assets.replay_batch = None;
    assert!(missing_replay.validate().is_err());
    assert!(serde_json::from_str::<GpuBrainSaveState>(&serde_json::to_string(&missing_replay).unwrap()).is_err());

    let mut missing_completed =
        save_for_sleep(SleepPhase::Consolidating, ConsolidationState::Completed { request, staged });
    missing_completed.sleep_assets.eligibility_staging = None;
    assert!(missing_completed.validate().is_err());

    let mut orphan = save_for_sleep(SleepPhase::Awake, ConsolidationState::None);
    orphan.pending_experience_transaction = Some(asset("pending-patch"));
    assert!(orphan.validate().is_err());

    let mut bad_bank = save_for_sleep(SleepPhase::Awake, ConsolidationState::None);
    bad_bank.active_weight_bank = 2;
    assert!(bad_bank.validate().is_err());
}
