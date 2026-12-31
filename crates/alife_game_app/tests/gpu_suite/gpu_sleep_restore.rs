#![cfg(feature = "gpu-tests")]

use std::fs;

use alife_core::predictive::GroundedSuccessorPredictor;
use alife_core::{
    BrainCapacityClass, BrainGenome, BrainScaleTier, CoactivationEvidence, CognitiveContextFrame, CognitiveWorkReceipt,
    Confidence, ContractError, DevelopmentState, ExperienceSequenceId, MemoryBankConfig, MemorySidecarState,
    NormalizedScalar, OrganismId, PhenotypeCompiler, PhenotypeCompilerInputs, PolicyBackend, SensorProfile,
    SensorProfileIdentity, SensoryAbiVersion, SleepState, Tick, TopologicalMapConfig, TopologySidecar,
};
use alife_game_app::{
    merge_gpu_checkpoint_manifest_entries, AppShellLaunchConfig, GameAppShellError, GpuBrainSidecarCapture,
    GpuCheckpointAssetStore, GpuLiveBrainRuntime,
};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use alife_world::persistence::{
    AssetManifest, ExactCognitiveCheckpointState, PortableSaveFile, V11_EXACT_COGNITIVE_STATE_SCHEMA_VERSION,
};
use alife_world::TrackedObjectRegistry;

#[test]
fn awake_checkpoint_restores_every_mutable_gpu_bank_exactly() {
    let asset_root = super::support::isolated_root("sleep-restore-awake");
    fs::create_dir_all(&asset_root).unwrap();
    let store = GpuCheckpointAssetStore::new(&asset_root).unwrap();
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(50_001, capacity.id());
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let inputs =
        PhenotypeCompilerInputs::try_new(genome, &capacity, dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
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
    let make_sidecar = |tracked| GpuBrainSidecarCapture {
        sensor_profile,
        memory: &memory,
        topology: &topology,
        tracked_objects: tracked,
        language_grounding: &language_grounding,
        life_statistics: &life_statistics,
        legacy_nano512_compatibility_receipt: None,
        retained_learning: None,
    };
    let mut source = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    let handle = source.insert_brain(organism_id, phenotype.clone()).unwrap();
    let canonical_v11 = source.checkpoint_v11(handle).unwrap();
    assert!(canonical_v11.structural.connection_count() == 0 && canonical_v11.sparse_spans.is_empty());
    let mut canonical_write = store
        .capture_brain(
            &mut source,
            handle,
            &phenotype,
            &inputs,
            SleepState::awake_at(Tick::ZERO),
            Tick::ZERO,
            None,
            make_sidecar(tracked_objects.clone()),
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
        private_training_sampling: None,
    };
    canonical_write.attach_exact_cognitive_state(&store, &canonical_exact).unwrap();
    let mut canonical_manifest = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut canonical_manifest, canonical_write.manifest_entries.clone()).unwrap();
    canonical_manifest.validate_with_root(&asset_root).unwrap();

    let target_idx = phenotype.candidate_decoder().motor_start();
    let work = source
        .apply_v11_structural_phase(
            handle,
            &[CoactivationEvidence {
                region: 0,
                source: (target_idx + 1) % phenotype.neuron_count(),
                target: target_idx,
                coactivation: 100,
                eligibility: 0,
                concept_gap_support: 0,
            }],
        )
        .unwrap();
    assert_eq!(work.structural.accepted_edges, 1);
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
            make_sidecar(tracked_objects),
        )
        .unwrap();
    let mut manifest = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut manifest, write.manifest_entries).unwrap();
    manifest.validate_with_root(&asset_root).unwrap();

    let mut target = GpuAuthoritativeSession::new(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        GpuSessionConsumerKind::Challenge,
    );
    let restored = store.restore_brain(&mut target, &manifest, &write.save_state).unwrap();
    assert_eq!(
        (restored.sleep, restored.phenotype, restored.compiler_inputs, restored.language_grounding),
        (SleepState::awake_at(Tick::ZERO), phenotype, inputs, language_grounding)
    );
    let restored_snapshot = target.snapshot_brain(restored.receipt.handle, Tick::ZERO).unwrap();
    assert_eq!(restored_snapshot.canonical_digest(), write.checkpoint_digest);
    assert_eq!(restored_snapshot.canonical_digest(), source_snapshot.canonical_digest());
    assert_eq!(target.checkpoint_v11(restored.receipt.handle).unwrap(), source_topology);

    fs::remove_dir_all(asset_root).unwrap();
}

#[test]
fn device_loss_fail_stops_live_actions_and_retains_the_last_durable_reference() {
    let root = super::support::isolated_root("device-loss-fail-stop");
    fs::create_dir_all(&root).unwrap();
    let (seed, sensor_profile) = (7_703, SensorProfile::GroundedObjectSlotsV1);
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
    let mut seeded = GpuLiveBrainRuntime::new_profiled(
        GpuClosedLoopBackend::new_test_session().expect("required Vulkan adapter"),
        game.world,
        seed,
        BrainScaleTier::Nano512,
        sensor_profile,
    )
    .unwrap();
    seeded.attach_durable_checkpoint_boundary(root.join("live.json"), &root, save).unwrap();
    seeded.tick().unwrap();
    seeded.request_exact_checkpoint_for_test().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    while !seeded.persistence_idle_for_shutdown_for_test() {
        assert!(std::time::Instant::now() < deadline, "awake checkpoint publication timed out");
        seeded.poll_persistence_for_shutdown_for_test().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    drop(seeded);

    let mut launch =
        AppShellLaunchConfig::from_p34_fixture_root(&root).with_brain_policy(PolicyBackend::NeuralClosedLoopGpu);
    launch.save_path = root.join("live.json");
    // The injected loss must never poison the other tests' cached device.
    let mut runtime = GpuLiveBrainRuntime::from_p34_launch(
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1()).unwrap(),
        &launch,
    )
    .unwrap();
    let durable_before = runtime.session_authority().latest_durable_checkpoint().cloned().unwrap();

    runtime.force_device_lost_after_next_submit_for_test();
    let loss = runtime.tick().unwrap_err();
    assert!(
        matches!(&loss, GameAppShellError::Core(ContractError::NeuralBackendUnavailable))
            || matches!(&loss, GameAppShellError::InvalidProductionFrontend { message }
                if message == &format!("neural execution failed: {}", ContractError::NeuralBackendUnavailable)),
        "{loss:?}"
    );
    assert_eq!(runtime.session_authority().latest_durable_checkpoint(), Some(&durable_before));
    assert!(matches!(runtime.tick(), Err(GameAppShellError::Core(ContractError::NeuralBackendUnavailable))));

    fs::remove_dir_all(root).unwrap();
}
