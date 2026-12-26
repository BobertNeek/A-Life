#![cfg(feature = "gpu-tests")]

use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use alife_core::predictive::GroundedSuccessorPredictor;
use alife_core::{
    BrainCapacityClass, BrainGenome, BrainScaleTier, CoactivationEvidence, CognitiveContextFrame, CognitiveWorkReceipt,
    Confidence, DevelopmentState, ExperienceSequenceId, MemoryBankConfig, MemorySidecarState, NormalizedScalar,
    OrganismId, PhenotypeCompiler, PhenotypeCompilerInputs, PolicyBackend, ScaffoldContractError, SensorProfile,
    SensorProfileIdentity, SensoryAbiVersion, SleepPhase, SleepState, Tick, TopologicalMapConfig, TopologySidecar,
};
use alife_game_app::{
    merge_gpu_checkpoint_manifest_entries, AppShellLaunchConfig, GameAppShellError, GpuBrainSidecarCapture,
    GpuCheckpointAssetStore, GpuDurableSaveManifest, GpuLiveBrainRuntime,
};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use alife_world::persistence::{
    AssetManifest, ExactCognitiveCheckpointState, PortableSaveFile, GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION,
    V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
};
use alife_world::TrackedObjectRegistry;

fn unique_asset_root(label: &str) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("alife-gpu-sleep-restore-{label}-{}-{nonce}", std::process::id()))
}

#[test]
fn awake_checkpoint_restores_every_mutable_gpu_bank_exactly() {
    let asset_root = unique_asset_root("awake");
    fs::create_dir_all(&asset_root).unwrap();
    let store = GpuCheckpointAssetStore::new(&asset_root).unwrap();
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(50_001, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let inputs =
        PhenotypeCompilerInputs::try_new(genome, &capacity, development, SensorProfile::PrivilegedAffordanceV1)
            .unwrap();
    let phenotype = PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap();
    let organism_id = OrganismId(1);
    let sensor_profile = SensorProfileIdentity {
        profile_id: SensorProfile::PrivilegedAffordanceV1.into(),
        profile_schema_version: 1,
        sensory_abi_version: SensoryAbiVersion::CURRENT.raw(),
    };
    let memory = MemorySidecarState::new_profiled(
        organism_id,
        sensor_profile,
        MemoryBankConfig::new(64, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap();
    let topology = TopologySidecar::new_profiled(organism_id, sensor_profile, TopologicalMapConfig::default()).unwrap();
    let tracked_objects = TrackedObjectRegistry::new(50_001, 1_024).unwrap().save_state(organism_id).unwrap();
    let language_grounding = alife_core::LanguageGroundingLedger::default();
    let life_statistics = alife_core::PassiveLifeStatistics::new(organism_id, Tick::ZERO).unwrap();
    let mut source = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    let handle = source.insert_brain(organism_id, phenotype.clone()).unwrap();
    let canonical_v11 = source.checkpoint_v11(handle).unwrap();
    assert_eq!(canonical_v11.structural.connection_count(), 0);
    assert!(canonical_v11.sparse_spans.is_empty());
    let mut canonical_write = store
        .capture_brain(
            &mut source,
            handle,
            &phenotype,
            &inputs,
            SleepState::awake_at(Tick::ZERO),
            Tick::ZERO,
            None,
            GpuBrainSidecarCapture {
                sensor_profile,
                memory: &memory,
                topology: &topology,
                tracked_objects: tracked_objects.clone(),
                language_grounding: &language_grounding,
                life_statistics: &life_statistics,
                legacy_nano512_compatibility_receipt: None,
                retained_learning: None,
            },
        )
        .unwrap();
    let canonical_exact = ExactCognitiveCheckpointState {
        schema_version: V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
        organism_id,
        checkpoint_tick: Tick::ZERO,
        cognitive_context: CognitiveContextFrame::empty(organism_id, ExperienceSequenceId(1), Tick::ZERO).unwrap(),
        predictor: GroundedSuccessorPredictor::default(),
        selected_motor_bundle: None,
        cognitive_work: CognitiveWorkReceipt::zero(),
        sleep_state: SleepState::awake_at(Tick::ZERO),
        last_sleep_work: None,
        dendritic_branches: canonical_v11.dendritic_branches,
        structural_plasticity: canonical_v11.structural,
        structural_edit_receipts: Vec::new(),
        last_sleep_report: None,
        runtime_cognition: None,
        private_semantic_prior: None,
        private_training_sampling: None,
    };
    canonical_write.attach_exact_cognitive_state(&store, &canonical_exact).unwrap();
    let mut canonical_manifest = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut canonical_manifest, canonical_write.manifest_entries.clone()).unwrap();
    canonical_manifest.validate_with_root(&asset_root).unwrap();

    let mut missing_exact_v5 = canonical_write.save_state.clone();
    missing_exact_v5.schema_version = GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION;
    missing_exact_v5.live_structural_topology = None;
    missing_exact_v5.exact_cognitive_state = None;
    let mut missing_exact_target = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    assert!(
        store.restore_brain(&mut missing_exact_target, &canonical_manifest, &missing_exact_v5,).is_err(),
        "shape-valid v5 without exact cognitive topology authority must fail closed"
    );

    let mut explicit_canonical_v5 = canonical_write.save_state.clone();
    explicit_canonical_v5.schema_version = GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION;
    explicit_canonical_v5.live_structural_topology = None;
    let mut canonical_v5_target = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    store
        .restore_brain(&mut canonical_v5_target, &canonical_manifest, &explicit_canonical_v5)
        .expect("explicitly canonical v5 exact cognitive state remains readable");

    let structural_target = phenotype.candidate_decoder().motor_start();
    let structural_source = (structural_target + 1) % phenotype.neuron_count();
    let structural_work = source
        .apply_v11_structural_phase(
            handle,
            &[CoactivationEvidence {
                region: 0,
                source: structural_source,
                target: structural_target,
                coactivation: 100,
                eligibility: 0,
                concept_gap_support: 0,
            }],
        )
        .unwrap();
    assert_eq!(structural_work.structural.accepted_edges, 1);
    let source_topology = source.checkpoint_v11(handle).unwrap();
    assert_eq!(source_topology.sparse_spans.len(), 1);
    let source_snapshot = source.snapshot_brain(handle, Tick::ZERO).unwrap();
    assert_eq!(
        source_snapshot.clone().into_parts().lifetime_bank_0_bits.len(),
        phenotype.budgets().global.total_synapses as usize + 1
    );
    let write = store
        .capture_brain(
            &mut source,
            handle,
            &phenotype,
            &inputs,
            SleepState::awake_at(Tick::ZERO),
            Tick::ZERO,
            None,
            GpuBrainSidecarCapture {
                sensor_profile,
                memory: &memory,
                topology: &topology,
                tracked_objects,
                language_grounding: &language_grounding,
                life_statistics: &life_statistics,
                legacy_nano512_compatibility_receipt: None,
                retained_learning: None,
            },
        )
        .unwrap();
    let mut manifest = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut manifest, write.manifest_entries).unwrap();
    manifest.validate_with_root(&asset_root).unwrap();

    let mut target = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    let mut forged_legacy = write.save_state.clone();
    forged_legacy.schema_version = GPU_BRAIN_SAVE_STATE_LEGACY_SCHEMA_VERSION;
    forged_legacy.live_structural_topology = None;
    assert!(
        store.restore_brain(&mut target, &manifest, &forged_legacy).is_err(),
        "a structurally divergent v6 checkpoint must not become implicit v5 state"
    );
    let restored = store.restore_brain(&mut target, &manifest, &write.save_state).unwrap();
    assert_eq!(restored.sleep, SleepState::awake_at(Tick::ZERO));
    assert_eq!(restored.phenotype, phenotype);
    assert_eq!(restored.compiler_inputs, inputs);
    assert_eq!(restored.language_grounding, language_grounding);
    let restored_snapshot = target.snapshot_brain(restored.receipt.handle, Tick::ZERO).unwrap();
    assert_eq!(restored_snapshot.canonical_digest(), write.checkpoint_digest);
    assert_eq!(restored_snapshot.canonical_digest(), source_snapshot.canonical_digest());
    assert_eq!(target.checkpoint_v11(restored.receipt.handle).unwrap(), source_topology);

    fs::remove_dir_all(asset_root).unwrap();
}

fn canonical_runtime(root: &std::path::Path, seed: u64, sensor_profile: SensorProfile) -> GpuLiveBrainRuntime {
    let mut world_config = alife_world::CanonicalNewGameConfig::phase3(seed, 4).unwrap();
    world_config.sensor_profile = sensor_profile;
    let asset = alife_core::FoundationWeightAsset::builtin_nano512_v1(sensor_profile).unwrap();
    let game = alife_world::create_canonical_new_game(&world_config, &asset).unwrap();
    let mut config = alife_world::RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    config.brain_policy.policy = PolicyBackend::NeuralClosedLoopGpu;
    fs::write(root.join("tiny_config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    fs::write(root.join("tiny_asset_manifest.json"), serde_json::to_vec(&AssetManifest::empty()).unwrap()).unwrap();
    let save = PortableSaveFile::from_headless_world(
        format!("gpu-restore-{seed}"),
        &game.world,
        config,
        AssetManifest::empty(),
        game.creatures,
    )
    .unwrap();
    let mut runtime = GpuLiveBrainRuntime::new_profiled(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        game.world,
        seed,
        BrainScaleTier::Nano512,
        sensor_profile,
    )
    .unwrap();
    runtime.attach_durable_checkpoint_boundary(root.join("live.json"), root, save).unwrap();
    runtime
}

fn checkpointed_runtime(root: &std::path::Path, seed: u64) -> GpuLiveBrainRuntime {
    let mut runtime = canonical_runtime(root, seed, SensorProfile::GroundedObjectSlotsV1);
    runtime.tick().unwrap();
    // The initial world save has no GPU brains. The first sleep journal edge
    // must refer to a published, exact awake checkpoint for this population.
    runtime.request_exact_checkpoint_for_test().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    while !runtime.persistence_idle_for_shutdown_for_test() {
        assert!(std::time::Instant::now() < deadline, "awake checkpoint publication timed out");
        runtime.poll_persistence_for_shutdown_for_test().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    runtime
}

#[test]
fn grounded_awake_runtime_restores_exact_profile_sidecars_and_next_decision() {
    let sensor_profile = SensorProfile::GroundedObjectSlotsV1;
    let seed = 7_702;
    let root = unique_asset_root("learned-awake-grounded");
    fs::create_dir_all(&root).unwrap();
    let organism_id = OrganismId(1);
    let mut source = canonical_runtime(&root, seed, sensor_profile);
    source.tick().unwrap();
    assert!(source.last_learning_receipts().iter().any(|receipt| receipt.fast_weights_changed > 0));
    let fast_before = source.active_fast_weights_for_test(organism_id).unwrap();
    let checkpoint = source.capture_portable_checkpoint().unwrap();
    let brain = checkpoint
        .creatures
        .iter()
        .find(|creature| creature.organism_id == organism_id)
        .unwrap()
        .gpu_brain
        .as_ref()
        .unwrap();
    assert_eq!(brain.sensor_profile.profile().unwrap(), sensor_profile);
    let path = root.join("learned.json");
    GpuDurableSaveManifest::publish_snapshot(&path, &root, &checkpoint).unwrap();
    let mut launch =
        AppShellLaunchConfig::from_p34_fixture_root(&root).with_brain_policy(PolicyBackend::NeuralClosedLoopGpu);
    launch.save_path = path;
    let mut restored = GpuLiveBrainRuntime::from_p34_launch(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        &launch,
    )
    .unwrap();
    assert_eq!(restored.active_fast_weights_for_test(organism_id).unwrap(), fast_before);
    assert_eq!(
        restored.world_snapshot().canonical_signature_digest().unwrap(),
        source.world_snapshot().canonical_signature_digest().unwrap()
    );
    let recaptured = restored.capture_portable_checkpoint().unwrap();
    assert_eq!(recaptured.creatures, checkpoint.creatures);
    let source_summary = source.tick().unwrap();
    let restored_summary = restored.tick().unwrap();
    assert_eq!(source_summary.len(), restored_summary.len());
    for (original, resumed) in source_summary.iter().zip(&restored_summary) {
        assert!(original.patch_sealed && resumed.patch_sealed);
        assert_eq!(original.organism_id, resumed.organism_id);
        assert_eq!(original.selected_action_id, resumed.selected_action_id);
    }
    drop(restored);
    drop(source);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn durable_mind_clone_keeps_consolidated_learning_and_clears_transient_world_state() {
    let asset_root = unique_asset_root("durable-founder-clone");
    fs::create_dir_all(&asset_root).unwrap();
    let store = GpuCheckpointAssetStore::new(&asset_root).unwrap();
    let organism_id = OrganismId(1);
    let target_organism_id = OrganismId(91);
    let mut source = checkpointed_runtime(&asset_root, 7_701);
    source.request_recovery_sleep(organism_id).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    loop {
        assert!(std::time::Instant::now() < deadline, "native recovery sleep did not complete");
        source.tick_outcome().unwrap();
        let sleep = source.sleep_state_for_test(organism_id).unwrap();
        if sleep.phase == SleepPhase::Awake && sleep.cycles_completed == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(source.active_lifetime_weights_for_test(organism_id).unwrap().iter().any(|weight| *weight != 0.0));
    let source_write = source.checkpoint_brain(organism_id, &store).unwrap();
    let source_memory_count = source_write.save_state.memory.summary.record_count;
    assert!(source_memory_count > 0);
    let source_topology_counts = source_write.save_state.topology.counts;
    let mut manifest = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut manifest, source_write.manifest_entries).unwrap();

    let mut clone_session = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    let cloned = store
        .clone_durable_founder(
            &mut clone_session,
            &manifest,
            &source_write.save_state,
            target_organism_id,
            88_001,
            Tick::ZERO,
        )
        .unwrap();
    assert_eq!(cloned.checkpoint.save_state.organism_id, target_organism_id);
    assert_eq!(cloned.checkpoint.save_state.sleep, SleepState::awake_at(Tick::ZERO));
    assert_eq!(cloned.checkpoint.save_state.memory.summary.record_count, source_memory_count);
    assert_eq!(cloned.checkpoint.save_state.topology.counts, source_topology_counts);
    assert_eq!(cloned.checkpoint.save_state.memory.summary.organism_id_raw, target_organism_id.raw());
    assert_eq!(cloned.checkpoint.save_state.topology.organism_id_raw, target_organism_id.raw());
    assert_eq!(cloned.checkpoint.save_state.tracked_objects.world_seed, 88_001);
    assert!(cloned.checkpoint.save_state.tracked_objects.records.is_empty());
    assert!(cloned.checkpoint.save_state.pending_eligibility.is_none());
    assert!(cloned.checkpoint.save_state.pending_experience_transaction.is_none());

    merge_gpu_checkpoint_manifest_entries(&mut manifest, cloned.checkpoint.manifest_entries.clone()).unwrap();
    let mut restored_session = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    let restored = store.restore_brain(&mut restored_session, &manifest, &cloned.checkpoint.save_state).unwrap();
    let parts = restored_session.snapshot_brain(restored.receipt.handle, Tick::ZERO).unwrap().into_parts();
    let lifetime =
        if parts.active_weight_bank == 0 { &parts.lifetime_bank_0_bits } else { &parts.lifetime_bank_1_bits };
    assert!(lifetime.iter().any(|bits| *bits != 0));
    assert!(parts.fast_bank_0_bits.iter().all(|bits| *bits == 0));
    assert!(parts.fast_bank_1_bits.iter().all(|bits| *bits == 0));
    assert!(parts.activation_a_bits.iter().all(|bits| *bits == 0));
    assert!(parts.activation_b_bits.iter().all(|bits| *bits == 0));
    assert!(parts
        .recurrent_eligibility_bank_0_bits
        .iter()
        .chain(&parts.recurrent_eligibility_bank_1_bits)
        .chain(&parts.decoder_eligibility_bank_0_bits)
        .chain(&parts.decoder_eligibility_bank_1_bits)
        .all(|bits| *bits == 0));

    drop(source);
    fs::remove_dir_all(asset_root).unwrap();
}

#[test]
fn device_loss_fail_stops_live_actions_and_retains_the_last_durable_reference() {
    let root = unique_asset_root("device-loss-fail-stop");
    fs::create_dir_all(&root).unwrap();
    drop(checkpointed_runtime(&root, 7_703));
    let mut launch =
        AppShellLaunchConfig::from_p34_fixture_root(&root).with_brain_policy(PolicyBackend::NeuralClosedLoopGpu);
    launch.save_path = root.join("live.json");
    // The injected loss must never poison the other tests' cached device.
    let mut runtime = GpuLiveBrainRuntime::from_p34_launch(
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .expect("required Vulkan adapter"),
        &launch,
    )
    .unwrap();
    let durable_before = runtime
        .session_authority()
        .latest_durable_checkpoint()
        .cloned()
        .expect("production launch has a durable checkpoint reference");

    runtime.force_device_lost_after_next_submit_for_test();
    let loss = runtime.tick().unwrap_err();
    assert!(
        matches!(&loss, GameAppShellError::Core(ScaffoldContractError::NeuralBackendUnavailable))
            || matches!(&loss, GameAppShellError::InvalidProductionFrontend {message} if message == &format!("neural execution failed: {}", ScaffoldContractError::NeuralBackendUnavailable)),
        "{loss:?}"
    );
    assert_eq!(runtime.session_authority().latest_durable_checkpoint(), Some(&durable_before));
    assert!(matches!(runtime.tick(), Err(GameAppShellError::Core(ScaffoldContractError::NeuralBackendUnavailable))));

    fs::remove_dir_all(root).unwrap();
}
