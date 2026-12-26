//! Portable GPU brain state and sleep-transaction persistence.

use alife_core::{
    ActionId, BrainActivityPolicyV1, BrainCapacityClass, Confidence, ConsolidationIntent, ConsolidationJobId,
    ConsolidationStagedOutput, ConsolidationState, ExperienceSequenceId, GpuConsolidationRequest, MemoryBankConfig,
    MemorySidecarState, OrganismId, PassiveLifeStatistics, PhenotypeHash, SensorProfile, SensorProfileIdentity,
    SensoryAbiVersion, SleepPhase, SleepState, SleepTrigger, Tick, TopologicalMapConfig, TopologySidecar, Validate,
    GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION, SLEEP_CONSOLIDATION_SCHEMA_VERSION,
};
use alife_world::persistence::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetPresence, GpuBackendProvenanceSave, GpuBrainAssetRef,
    GpuBrainSaveState, GpuSleepAssetState, MemorySidecarSaveState, NeuralGpuBackendApi, PortableAssetDigest,
    ThrottleReplaySaveState, TopologySidecarSaveSummary, GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION,
    GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION,
};
use alife_world::TrackedObjectRegistry;

fn asset(label: &str) -> GpuBrainAssetRef {
    GpuBrainAssetRef { asset_id: label.to_string(), digest: PortableAssetDigest::for_bytes(label.as_bytes()) }
}

#[test]
fn r06_exact_cognitive_checkpoint_preserves_acquired_predictor_and_rejects_legacy() {
    use alife_core::{
        CognitiveContextFrame, CognitiveWorkReceipt, DendriticBranchSet, GroundedSuccessorPredictor,
        JointMotorCondition, MotorChannel, MotorChannelFactor, PredictionTargetReceipt, SemanticStateVector,
        StructuralPlasticityConfig, StructuralPlasticityState, Vec3f,
    };
    use alife_world::persistence::{ExactCognitiveCheckpointState, V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION};
    let organism = OrganismId(71);
    let tick = Tick::new(9);
    let condition = JointMotorCondition::new(vec![MotorChannelFactor {
        channel: MotorChannel::Vocal,
        primitive: ActionId(7),
        intensity: 0.8,
        duration_ticks: 1,
        direction: Vec3f::ZERO,
        stand_off_distance: 0.0,
        confidence: 0.9,
        target: Some(alife_core::ActionTarget::new(Some(alife_core::WorldEntityId(91)), None)),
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
    context.prediction.motor_condition_magnitude =
        alife_core::NormalizedScalar::new(target.motor_condition_magnitude).unwrap();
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
        private_semantic_prior: None,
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
    legacy["predictor"] = serde_json::json!({"semantic_state_abi":1,"semantic_state_count":2,
        "motor_condition_abi":1,"input_feature_count":285,"learning_rate":0.25,
        "weights":[0.125],"last_update":null});
    let retained_legacy_bytes = serde_json::to_vec(&legacy).unwrap();
    let untouched = retained_legacy_bytes.clone();
    assert!(ExactCognitiveCheckpointState::decode(&retained_legacy_bytes).is_err());
    assert_eq!(retained_legacy_bytes, untouched);
    assert_eq!(ExactCognitiveCheckpointState::decode(&encoded).unwrap(), checkpoint);
}

fn backend_provenance() -> GpuBackendProvenanceSave {
    let mut provenance = GpuBackendProvenanceSave {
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
    provenance.set_adapter_name("fixture-vulkan-adapter").unwrap();
    provenance
}

#[test]
fn checkpoint_provenance_keeps_vulkan_and_dx12_distinct() {
    for (slug, raw) in [("vulkan", 1), ("dx12", 2)] {
        let api = NeuralGpuBackendApi::try_from_slug(slug).unwrap();
        assert_eq!((api.slug(), api.raw()), (slug, raw));
        assert_eq!(NeuralGpuBackendApi::try_from_raw(raw).unwrap(), api);
        let json = serde_json::to_string(&api).unwrap();
        assert_eq!(json, raw.to_string());
        assert_eq!(serde_json::from_str::<NeuralGpuBackendApi>(&json).unwrap(), api);
    }

    let vulkan = backend_provenance();
    let mut dx12 = vulkan.clone();
    dx12.backend_api_raw = NeuralGpuBackendApi::Dx12.raw();
    assert_ne!(dx12.portable_compatibility_digest().unwrap(), vulkan.portable_compatibility_digest().unwrap());
    assert_ne!(dx12.same_adapter_digest().unwrap(), vulkan.same_adapter_digest().unwrap());
    dx12.backend_api_raw = u16::MAX;
    assert!(dx12.validate().is_err());
    assert!(NeuralGpuBackendApi::try_from_slug("unknown").is_err());
}

fn request() -> GpuConsolidationRequest {
    let mut request = GpuConsolidationRequest {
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
    request.request_digest = request.recompute_request_digest().unwrap();
    request
}

fn staged(request: &GpuConsolidationRequest) -> ConsolidationStagedOutput {
    let mut staged = ConsolidationStagedOutput {
        job_id: ConsolidationJobId::try_from_raw(7).unwrap(),
        output_generation: request.expected_output_generation,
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
    staged.staging_digest = staged.recompute_staging_digest(request, 1, 1).unwrap();
    staged
}

fn sleep_state(phase: SleepPhase, consolidation: ConsolidationState) -> SleepState {
    let state = if phase == SleepPhase::Awake {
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
    state.validate_contract().unwrap();
    state
}

fn save_for_sleep(sleep: SleepState) -> GpuBrainSaveState {
    let organism_id = OrganismId(44);
    let sensor_profile = SensorProfileIdentity {
        profile_id: SensorProfile::PrivilegedAffordanceV1.into(),
        profile_schema_version: 1,
        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
    };
    let memory_sidecar = MemorySidecarState::new_profiled(
        organism_id,
        sensor_profile,
        MemoryBankConfig::new(64, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap();
    let memory = MemorySidecarSaveState::from_sidecar(&memory_sidecar, asset("memory-active"), None, None).unwrap();
    let topology_sidecar =
        TopologySidecar::new_profiled(organism_id, sensor_profile, TopologicalMapConfig::default()).unwrap();
    let topology = TopologySidecarSaveSummary::from_sidecar(&topology_sidecar, asset("topology")).unwrap();
    let tracked_objects = TrackedObjectRegistry::new(0x000A_11FE, 1_024).unwrap().save_state(organism_id).unwrap();
    let committed = matches!(sleep.consolidation, ConsolidationState::Committed { .. });
    let completed = matches!(sleep.consolidation, ConsolidationState::Completed { .. });
    let replay_required = matches!(
        sleep.consolidation,
        ConsolidationState::Pending { .. }
            | ConsolidationState::Prepared { .. }
            | ConsolidationState::Submitted { .. }
            | ConsolidationState::Completed { .. }
    );
    GpuBrainSaveState {
        schema_version: GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION,
        organism_id,
        phenotype_hash: PhenotypeHash([1, 2, 3, 4]),
        capacity_class_id: BrainCapacityClass::n512().id(),
        sensor_profile,
        immutable_phenotype: asset("immutable-phenotype"),
        phenotype_compiler_inputs: asset("compiler-inputs"),
        live_structural_topology: None,
        legacy_nano512_compatibility_receipt: None,
        active_weight_generation: if committed { 10 } else { 9 },
        active_weight_bank: if committed { 1 } else { 0 },
        active_eligibility_bank: 0,
        learning_transaction_generation: 6,
        lifetime_weights: asset(if committed { "staged-lifetime" } else { "lifetime" }),
        fast_weights: asset(if committed { "staged-fast" } else { "fast" }),
        eligibility: asset(if committed { "staged-eligibility" } else { "eligibility" }),
        replay_journal: asset(if committed { "staged-replay" } else { "replay" }),
        replay_journal_generation: if committed { 12 } else { 5 },
        replay_journal_cursor: 0,
        replay_journal_event_count: if committed { 0 } else { 1 },
        activation_state: asset("activations"),
        neuron_homeostasis: asset("neuron-homeostasis"),
        checkpoint_tick: Tick::new(40),
        exact_cognitive_state: None,
        last_learning_replay_key: None,
        pending_eligibility: None,
        pending_experience_transaction: None,
        memory,
        topology,
        tracked_objects,
        language_grounding: alife_core::LanguageGroundingLedger::default(),
        life_statistics: Some(PassiveLifeStatistics::new(organism_id, Tick::ZERO).unwrap()),
        sleep,
        sleep_assets: GpuSleepAssetState {
            replay_batch: replay_required.then(|| asset("sleep-replay")),
            lifetime_staging: completed.then(|| asset("staged-lifetime")),
            fast_staging: completed.then(|| asset("staged-fast")),
            eligibility_staging: completed.then(|| asset("staged-eligibility")),
            replay_journal_staging: completed.then(|| asset("staged-replay")),
        },
        backend_provenance: backend_provenance(),
        runtime_profile_id: 1,
        runtime_profile_digest: [31, 32, 33, 34],
        activity_policy_version: BrainActivityPolicyV1::production_current().policy_version,
        activity_policy_digest: BrainActivityPolicyV1::production_current().policy_digest,
        throttle_replay: ThrottleReplaySaveState::bootstrap(asset("throttle-sequence")).unwrap(),
    }
}

#[test]
fn every_consolidation_state_roundtrips_with_exact_required_assets() {
    let request = request();
    let staged = staged(&request);
    let states = [
        ConsolidationState::None,
        ConsolidationState::Pending {
            intent: ConsolidationIntent { cycle_id: 1 },
            replay_digest: request.replay_digest,
            replay_event_count: 1,
            replay_eligibility_sample_count: 1,
        },
        ConsolidationState::Prepared { request },
        ConsolidationState::Submitted { request, job_id: staged.job_id },
        ConsolidationState::Completed { request, staged },
        ConsolidationState::Committed {
            cycle_id: 1,
            output_generation: staged.output_generation,
            output_digest: staged.output_digest,
        },
    ];
    for consolidation in states {
        let save = save_for_sleep(sleep_state(SleepPhase::Consolidating, consolidation));
        save.validate().unwrap();
        let decoded: GpuBrainSaveState = serde_json::from_str(&serde_json::to_string(&save).unwrap()).unwrap();
        decoded.validate().unwrap();
        assert_eq!(decoded.sleep.consolidation, consolidation);
    }
}

#[test]
fn completed_sleep_promotion_moves_exact_staging_refs_into_committed_main_state() {
    let request = request();
    let staged = staged(&request);
    let completed =
        save_for_sleep(sleep_state(SleepPhase::Consolidating, ConsolidationState::Completed { request, staged }));
    let old_lifetime = completed.lifetime_weights.clone();
    let old_fast = completed.fast_weights.clone();
    let staging_lifetime = completed.sleep_assets.lifetime_staging.clone().unwrap();
    let staging_fast = completed.sleep_assets.fast_staging.clone().unwrap();
    let staging_eligibility = completed.sleep_assets.eligibility_staging.clone().unwrap();
    let staging_replay = completed.sleep_assets.replay_journal_staging.clone().unwrap();
    let committed = completed.promoted_completed_sleep_state().unwrap();
    assert_eq!(completed.lifetime_weights, old_lifetime);
    assert_eq!(completed.fast_weights, old_fast);
    assert_eq!(committed.lifetime_weights, staging_lifetime);
    assert_eq!(committed.fast_weights, staging_fast);
    assert_eq!(committed.eligibility, staging_eligibility);
    assert_eq!(committed.replay_journal, staging_replay);
    assert_eq!(committed.active_weight_generation, staged.output_generation);
    assert_eq!(committed.active_weight_bank, staged.output_weight_bank);
    assert_eq!(committed.active_eligibility_bank, staged.output_eligibility_bank);
    assert_eq!(committed.learning_transaction_generation, completed.learning_transaction_generation + 1);
    assert_eq!(committed.replay_journal_generation, staged.replay_journal_generation);
    assert_eq!(committed.replay_journal_cursor, staged.replay_journal_cursor);
    assert_eq!(committed.replay_journal_event_count, staged.replay_journal_event_count);
    assert_eq!(
        committed.sleep.consolidation,
        ConsolidationState::Committed {
            cycle_id: request.cycle_id,
            output_generation: staged.output_generation,
            output_digest: staged.output_digest,
        }
    );
    assert_eq!(committed.sleep_assets, GpuSleepAssetState::default());
    committed.validate().unwrap();
}

#[test]
fn gpu_checkpoint_requires_exact_enclosing_manifest_references() {
    let save = save_for_sleep(sleep_state(SleepPhase::Awake, ConsolidationState::None));
    let refs = [
        &save.immutable_phenotype,
        &save.phenotype_compiler_inputs,
        &save.lifetime_weights,
        &save.fast_weights,
        &save.eligibility,
        &save.replay_journal,
        &save.activation_state,
        &save.neuron_homeostasis,
        &save.memory.compaction.active_bank_asset,
        &save.topology.summary_asset,
        &save.throttle_replay.sequence_asset,
    ];
    let mut manifest = AssetManifest::empty();
    manifest.entries = refs
        .into_iter()
        .map(|asset| AssetManifestEntry {
            asset_id: asset.asset_id.clone(),
            kind: AssetKind::Other,
            relative_path: format!("gpu-brain/{}.json", asset.asset_id),
            digest: asset.digest.clone(),
            presence: AssetPresence::Required,
            schema_version: 1,
            size_bytes: None,
            provenance: Some("gpu-checkpoint-test".to_string()),
        })
        .collect();
    save.validate_asset_manifest(&manifest).unwrap();
    let removed = manifest.entries.pop().unwrap();
    assert!(save.validate_asset_manifest(&manifest).is_err());
    manifest.entries.push(removed);
    manifest.entries[0].digest = PortableAssetDigest::for_bytes(b"wrong payload");
    assert!(save.validate_asset_manifest(&manifest).is_err());
}

#[test]
fn impossible_phase_asset_and_pending_transaction_combinations_are_rejected() {
    let request = request();
    let pending = ConsolidationState::Pending {
        intent: ConsolidationIntent { cycle_id: 1 },
        replay_digest: request.replay_digest,
        replay_event_count: 1,
        replay_eligibility_sample_count: 1,
    };
    let mut missing_replay = save_for_sleep(sleep_state(SleepPhase::Consolidating, pending));
    missing_replay.sleep_assets.replay_batch = None;
    assert!(missing_replay.validate().is_err());
    let mut missing_completed_asset = save_for_sleep(sleep_state(
        SleepPhase::Consolidating,
        ConsolidationState::Completed { request, staged: staged(&request) },
    ));
    missing_completed_asset.sleep_assets.eligibility_staging = None;
    assert!(missing_completed_asset.validate().is_err());
    let mut orphaned_pending_transaction = save_for_sleep(sleep_state(SleepPhase::Awake, ConsolidationState::None));
    orphaned_pending_transaction.pending_experience_transaction = Some(asset("pending-patch"));
    assert!(orphaned_pending_transaction.validate().is_err());
    let mut invalid_selector = save_for_sleep(sleep_state(SleepPhase::Awake, ConsolidationState::None));
    invalid_selector.active_weight_bank = 2;
    assert!(invalid_selector.validate().is_err());
    let json = serde_json::to_string(&missing_replay).unwrap();
    assert!(serde_json::from_str::<GpuBrainSaveState>(&json).is_err());
}
