#[cfg(feature = "gpu-tests")]
use std::collections::BTreeSet;
use std::path::PathBuf;
#[cfg(feature = "production-voxel-frontend")]
use std::time::Duration;

use alife_core::BrainScaleTier;
#[cfg(feature = "gpu-tests")]
use alife_core::{
    BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, OrganismId, PolicyBackend,
    ScaffoldContractError, SensorProfile, Tick, WorldEntityId,
};
#[cfg(feature = "production-voxel-frontend")]
use alife_game_app::{
    bevy_shell::{build_production_voxel_frontend_app_shell, LiveBrainPresentationFrameResource},
    default_environment_manifest_path, run_production_voxel_frontend_preflight,
    LiveBrainCausalStage, ProductionFrontendProfileId, ProductionVoxelLaunchConfig,
    ProductionWorldSource,
};
#[cfg(feature = "gpu-tests")]
use alife_game_app::{
    create_canonical_new_game_runtime,
    create_canonical_new_game_runtime_with_forced_late_failure_for_test,
    legacy_nano512_compatibility_receipt_for_record_for_test, AppShellLaunchConfig,
    GpuLiveBrainRuntime,
};
use alife_game_app::{stage_phase3_new_game, CanonicalNewGameLaunchRequest};
#[cfg(feature = "gpu-tests")]
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
#[cfg(any(feature = "gpu-tests", feature = "production-voxel-frontend"))]
use alife_world::PortableSaveFile;
#[cfg(feature = "gpu-tests")]
use alife_world::WorldOrganismRecord;
use alife_world::{AssetManifest, RuntimeConfig};
#[cfg(feature = "production-voxel-frontend")]
use bevy::time::TimeUpdateStrategy;

fn phase3_request(population: u16) -> CanonicalNewGameLaunchRequest {
    let root = std::env::temp_dir().join(format!(
        "alife-phase3-stage-{}-{population}",
        std::process::id()
    ));
    let mut config = RuntimeConfig::deterministic_default(240_824, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    CanonicalNewGameLaunchRequest {
        world_seed: 240_824,
        population,
        disable_age_death: false,
        save_path: root.join("phase3-save.json"),
        asset_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
        config,
        assets: AssetManifest::empty(),
    }
}

#[test]
fn new_game_base_save_matches_every_canonical_founder() {
    let staged = stage_phase3_new_game(phase3_request(6)).unwrap();
    assert!(!staged.world.age_death_disabled());
    let legacy_json = serde_json::to_value(&staged.save).unwrap();
    assert!(legacy_json["world"].get("disable_age_death").is_none());
    let legacy_decoded: alife_world::PortableSaveFile =
        serde_json::from_value(legacy_json).unwrap();
    let legacy_restored = legacy_decoded.restore_headless_world().unwrap();
    assert!(!legacy_restored.age_death_disabled());
    assert_eq!(
        legacy_restored.canonical_signature_digest().unwrap(),
        staged.world.canonical_signature_digest().unwrap()
    );

    assert_eq!(staged.save.creatures.len(), 6);
    assert_eq!(
        staged.save.world.organism_records.as_ref().unwrap().len(),
        6
    );
    assert!(staged
        .save
        .creatures
        .iter()
        .all(|creature| creature.gpu_brain.is_none()));
    assert_eq!(staged.receipt.requested_population, 6);
    assert_eq!(staged.save_path, phase3_request(6).save_path);
    staged
        .save
        .validate_with_asset_root(&staged.asset_root)
        .unwrap();

    use alife_core::{
        ActionCandidateCreditProfileV1, BiochemicalDriveChannel, BiochemicalSourceLocus,
        BiochemicalTargetLocus, FoundationId, OrganismId,
    };
    use alife_game_app::{stage_phase3_new_game_with_founder, NewGameFounderSelection};
    for record in staged.world.organism_registry().iter() {
        assert!(record.genome().nano512_action_credit_candidate_v2.is_none());
        assert!(record.genome().nano512_readout_candidate.is_none());
        assert_eq!(
            record.genome().foundation.foundation_id,
            FoundationId::N512_V1.raw()
        );
    }
    let mut candidate_request = phase3_request(1);
    candidate_request.disable_age_death = true;
    let candidate = stage_phase3_new_game_with_founder(
        candidate_request,
        NewGameFounderSelection::ScaledChoiceNociceptiveV1,
    )
    .unwrap();
    // Exercise the actual save representation, not a separately rebuilt genome.
    let decoded: alife_world::PortableSaveFile =
        serde_json::from_slice(&serde_json::to_vec(&candidate.save).unwrap()).unwrap();
    let restored = decoded.restore_headless_world().unwrap();
    assert!(decoded.world.disable_age_death);
    assert!(restored.age_death_disabled());
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        candidate.world.canonical_signature_digest().unwrap()
    );
    let original = candidate
        .world
        .organism_registry()
        .get(OrganismId(1))
        .unwrap();
    let record = restored.organism_registry().get(OrganismId(1)).unwrap();
    assert_eq!(record, original);
    let configured = record
        .genome()
        .nano512_action_credit_candidate_v2
        .as_ref()
        .unwrap();
    assert!(record.genome().nano512_readout_candidate.is_none());
    assert_eq!(
        configured.action_profile(),
        ActionCandidateCreditProfileV1::SignedChoiceReadouts
    );
    let candidate_asset = configured.asset().unwrap();
    let manifest = candidate_asset.manifest();
    let historical_bytes = include_bytes!(
        "../../../assets/founders/scaled-choice-nociceptive-v1/historical/2026-09-08-scaled-choice-32416/candidate.alife-foundation"
    );
    assert_eq!(historical_bytes.len(), 7673);
    assert_eq!(
        blake3::hash(historical_bytes).to_hex().as_str(),
        "570e3faa82f1f6fccdf1018b7736e057dce4c700d3b549e49747982dce4d0c77"
    );
    // Strict current admission rejects the archived obsolete ABI. These fixed
    // offsets inspect only the fully pinned source file, not a legacy parser.
    assert!(alife_core::FoundationWeightAsset::decode_canonical(historical_bytes).is_err());
    assert_eq!(
        &historical_bytes[7641..7673],
        &[
            162, 205, 184, 109, 162, 15, 136, 4, 200, 120, 232, 83, 105, 194, 153, 231, 150, 181,
            202, 200, 230, 97, 59, 164, 174, 244, 52, 65, 167, 166, 238, 30,
        ]
    );
    assert_eq!(&historical_bytes[441..445], &1799_u32.to_le_bytes());
    let historical_weights: Vec<_> = historical_bytes[445..7641]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_bits(u32::from_le_bytes(*bytes)))
        .collect();
    assert_eq!(candidate_asset.weights().len(), 1799);
    assert_eq!(historical_weights.len(), 1799);
    for (old, current) in historical_weights.iter().zip(candidate_asset.weights()) {
        assert_eq!(old.to_bits(), current.to_bits());
    }
    assert_eq!(&historical_bytes[36..68], manifest.layout_digest().bytes());
    assert_eq!(
        &historical_bytes[166..198],
        manifest.route_abi_digest().bytes()
    );
    assert_eq!(
        &historical_bytes[198..230],
        manifest.plasticity_abi_digest().bytes()
    );
    assert_eq!(
        &historical_bytes[230..262],
        manifest.address_map_digest().bytes()
    );
    assert_eq!(
        manifest.training_stage(),
        alife_core::TrainingStageManifest::bootstrap()
    );
    assert_eq!(manifest.training_stage().curriculum_version(), 0);
    assert_eq!(manifest.training_stage().evaluation_version(), 0);
    assert_eq!(manifest.training_stage().completed_stage_count(), 0);
    assert!(!manifest.promotion_receipt().is_promoted());
    // Reconstruct with the current strict fixed-graph constructor. Equality
    // checks decoder/provenance bindings, not just a self-consistent old digest.
    let builtin =
        alife_core::FoundationWeightAsset::builtin_nano512_v1(manifest.sensor_profile()).unwrap();
    let baseline = alife_core::PhenotypeCompiler::compile_fixed_legacy_nano512_compatibility_asset(
        manifest.sensor_profile(),
        &builtin,
    )
    .unwrap()
    .into_runtime_parts()
    .0;
    let rebuilt = alife_core::FoundationWeightAsset::from_nano512_readout_candidate(
        &baseline,
        historical_weights,
        alife_core::TrainingStageManifest::bootstrap(),
    )
    .unwrap();
    assert_eq!(candidate_asset, rebuilt);
    assert_ne!(
        candidate_asset.digest().bytes(),
        &historical_bytes[7641..7673]
    );
    let current_bytes = candidate_asset.encode_canonical().unwrap();
    assert_eq!(current_bytes.len(), historical_bytes.len());
    let changed_ranges = [100..132, 262..306, 306..405, 405..437, 7641..7673];
    for (offset, (old, current)) in historical_bytes.iter().zip(&current_bytes).enumerate() {
        if !changed_ranges.iter().any(|range| range.contains(&offset)) {
            assert_eq!(old, current, "unexpected changed wire byte at {offset}");
        }
    }
    assert_eq!(
        alife_core::FoundationWeightAsset::decode_canonical(&current_bytes).unwrap(),
        rebuilt
    );
    assert_eq!(
        record.genome().foundation,
        alife_core::FoundationGeneticIdentity::new(
            manifest.foundation_id().raw(),
            manifest.foundation_version().raw() as u16,
            manifest.compatibility_family_id().raw(),
            manifest.capacity_class_id(),
        )
        .unwrap()
    );
    assert_eq!(
        configured.asset().unwrap().digest().bytes(),
        &[
            104, 116, 104, 6, 37, 197, 185, 216, 126, 151, 243, 186, 126, 206, 183, 220, 47, 7,
            179, 138, 47, 30, 187, 63, 130, 249, 2, 104, 54, 17, 237, 82,
        ]
    );
    let graph = record.genome().chemistry.graph.expressed();
    let pain = graph
        .receptors()
        .iter()
        .find(|receptor| {
            receptor.target == BiochemicalTargetLocus::Drive(BiochemicalDriveChannel::Pain)
        })
        .unwrap()
        .source;
    assert_eq!(
        graph
            .emitters()
            .iter()
            .find(|emitter| emitter.source == BiochemicalSourceLocus::Damage
                && emitter.target == pain)
            .unwrap()
            .developmental_expression_floor,
        1.0
    );
    decoded
        .validate_with_asset_root(&candidate.asset_root)
        .unwrap();
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
fn production_new_game_source_builds_exact_runtime_before_scene_construction() {
    let root = std::env::temp_dir().join(format!(
        "alife-phase3-production-new-game-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    let fixture_save_path = launch.app_launch.save_path.clone();
    launch.world_source = ProductionWorldSource::NewGame { seed: 240_825 };
    launch.population = Some(4);
    launch.disable_age_death = Some(true);
    launch.require_gpu = true;
    launch.dry_run = true;
    launch.ui_settings_path = Some(root.join("player-ui.json"));

    let (mut app, summary) = build_production_voxel_frontend_app_shell(&launch).unwrap();

    assert_ne!(summary.save_path, fixture_save_path);
    assert_eq!(summary.effective_population, 4);
    assert!(summary.save_path.starts_with(&root));
    let exact_before_preflight = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    assert!(exact_before_preflight.world.disable_age_death);
    let bytes_before_preflight = std::fs::read(&summary.save_path).unwrap();
    assert_eq!(exact_before_preflight.creatures.len(), 4);
    assert!(exact_before_preflight.creatures.iter().all(|creature| {
        creature.gpu_brain.as_ref().is_some_and(|brain| {
            brain.exact_cognitive_state.is_some()
                && brain.legacy_nano512_compatibility_receipt.is_none()
        })
    }));
    launch.app_launch.save_path = summary.save_path.clone();
    let repeated_preflight = run_production_voxel_frontend_preflight(&launch).unwrap();
    let exact_after_preflight = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    assert_eq!(repeated_preflight.save_path, summary.save_path);
    assert_eq!(exact_after_preflight, exact_before_preflight);
    assert_eq!(
        std::fs::read(&summary.save_path).unwrap(),
        bytes_before_preflight
    );

    let initial_tick = app
        .world()
        .resource::<LiveBrainPresentationFrameResource>()
        .current
        .authoritative_world_tick;
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        34,
    )));
    // Start from the same title menu as the ordinary player launch.
    use bevy::input::{
        keyboard::{Key, KeyCode, KeyboardInput},
        ButtonInput, ButtonState,
    };
    use bevy::prelude::{Entity, Update};
    app.update();
    app.world_mut().write_message(KeyboardInput {
        key_code: KeyCode::Enter,
        logical_key: Key::Enter,
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window: Entity::PLACEHOLDER,
    });
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Enter);
    app.world_mut().run_schedule(Update);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    let expected_causal_stages = vec![
        LiveBrainCausalStage::EvaluateSleep,
        LiveBrainCausalStage::AdvanceSleep,
        LiveBrainCausalStage::GatherSensory,
        LiveBrainCausalStage::RecallMemory,
        LiveBrainCausalStage::GpuBrainTick,
        LiveBrainCausalStage::ExecuteAction,
        LiveBrainCausalStage::MeasureOutcome,
        LiveBrainCausalStage::SealPatch,
        LiveBrainCausalStage::ApplyLearning,
        LiveBrainCausalStage::ObserveMemory,
        LiveBrainCausalStage::ObserveTopology,
        LiveBrainCausalStage::UpdateLogs,
    ];
    let mut saw_automatic_sleep = false;
    let mut saw_committed_waking = false;
    let mut saw_awake_after_sleep = false;
    let mut resumed_ordinary_frame = None;
    let mut last_frame = None;
    let playback_deadline = std::time::Instant::now() + Duration::from_secs(90);
    while std::time::Instant::now() < playback_deadline {
        app.update();
        std::thread::sleep(Duration::from_millis(10));
        let frame = app
            .world()
            .resource::<LiveBrainPresentationFrameResource>()
            .current
            .clone();
        last_frame = Some(frame.clone());
        saw_automatic_sleep |= frame.tick_summaries.iter().any(|tick| {
            !tick.patch_sealed
                && tick.causal_stages
                    == [
                        LiveBrainCausalStage::EvaluateSleep,
                        LiveBrainCausalStage::AdvanceSleep,
                    ]
        });
        let all_sleep_phase = |phase_raw| {
            frame.organism_snapshots().iter().all(|row| {
                frame
                    .cognitive_for_organism(row.organism_id)
                    .is_some_and(|cognitive| cognitive.sleep_phase_raw == Some(phase_raw))
            })
        };
        saw_committed_waking |= all_sleep_phase(alife_core::SleepPhase::Waking.raw())
            && frame.organism_snapshots().iter().all(|row| {
                frame
                    .cognitive_for_organism(row.organism_id)
                    .is_some_and(|cognitive| cognitive.consolidation_state_raw == Some(5))
            });
        saw_awake_after_sleep |=
            saw_committed_waking && all_sleep_phase(alife_core::SleepPhase::Awake.raw());
        if !frame.tick_summaries.is_empty()
            && frame
                .tick_summaries
                .iter()
                .all(|tick| tick.patch_sealed && tick.causal_stages == expected_causal_stages)
        {
            resumed_ordinary_frame = Some(frame);
            break;
        }
    }
    assert!(
        saw_automatic_sleep,
        "production runtime skipped automatic sleep"
    );
    assert!(
        saw_committed_waking,
        "production sleep never durably committed before waking"
    );
    assert!(
        saw_awake_after_sleep,
        "production residents never woke after durable sleep"
    );
    let frame = resumed_ordinary_frame.unwrap_or_else(|| {
        panic!(
            "production runtime did not resume an ordinary tick; last frame: {:#?}",
            last_frame
                .as_ref()
                .map(|frame| (frame.authoritative_world_tick, &frame.tick_summaries)),
        )
    });
    assert!(frame.authoritative_world_tick > initial_tick);
    assert_eq!(frame.tick_summaries.len(), 4);
    assert_eq!(frame.organism_count(), 4);
    for tick in &frame.tick_summaries {
        assert!(
            tick.world_tick_after > tick.world_tick_before,
            "production tick did not advance world authority: {tick:#?}"
        );
        assert!(
            tick.patch_sealed,
            "production tick did not seal measured experience: {tick:#?}"
        );
        assert_eq!(
            tick.causal_stages, expected_causal_stages,
            "production tick causal order differed: {tick:#?}"
        );
    }
    assert!(frame.organism_snapshots().iter().all(|row| {
        row.biochemistry.tick == frame.authoritative_world_tick
            && !row.biochemistry.body.sleeping
            && row.biochemistry.homeostasis.drives.brain_atp > 0.0
            && frame
                .cognitive_for_organism(row.organism_id)
                .is_some_and(|cognitive| {
                    cognitive.brain_neuron_count == Some(512)
                        && cognitive.learning_active == Some(true)
                        && cognitive.sleep_phase_raw.is_some()
                })
    }));
    drop(app);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn n512_record_with_unknown_foundation_metadata_is_not_compatibility_admitted() {
    let foundation = FoundationGeneticIdentity::new(
        0x554E_4B4E_4F57_4E01,
        99,
        0x554E_4B4E_4F57_FA11,
        BrainCapacityClass::N512_ID,
    )
    .unwrap();
    let genome = CreatureGenome::early_mammal_founder(0xBAD5_EED1, foundation).unwrap();
    let phenotype = genome.express().unwrap();
    let record = WorldOrganismRecord::newborn(
        OrganismId(91),
        WorldEntityId(191),
        genome,
        phenotype,
        Tick::ZERO,
    )
    .unwrap();

    assert_eq!(
        legacy_nano512_compatibility_receipt_for_record_for_test(
            &record,
            Tick::ZERO,
            SensorProfile::GroundedObjectSlotsV1,
        ),
        Err(ScaffoldContractError::PhenotypeCompile)
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn gpu_new_game_publishes_only_exact_resident_state() {
    let root =
        std::env::temp_dir().join(format!("alife-phase3-gpu-new-game-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut request = phase3_request(4);
    request.save_path = root.join("phase3-save.json");
    request.asset_root = root.join("assets");
    std::fs::create_dir_all(&request.asset_root).unwrap();

    let result = create_canonical_new_game_runtime(request).unwrap();
    assert_eq!(result.runtime.world_snapshot().organism_registry().len(), 4);
    let residency = result.runtime.residency_summary();
    assert_eq!(residency.handle_count, 4);
    assert_eq!(residency.resident_count, 4);
    assert_eq!(residency.memory_sidecar_count, 4);
    assert_eq!(residency.topology_sidecar_count, 4);
    assert_eq!(
        result.runtime.lineage_archive_manifest_count().unwrap(),
        Some(4)
    );
    assert!(result.exact_save.creatures.iter().all(|creature| {
        let brain = creature.gpu_brain.as_ref().unwrap();
        brain.exact_cognitive_state.is_some()
            && brain.legacy_nano512_compatibility_receipt.is_none()
    }));
    let organism_genomes = result
        .exact_save
        .creatures
        .iter()
        .map(|creature| creature.genome_id.0)
        .collect::<BTreeSet<_>>();
    let immutable_phenotypes = result
        .exact_save
        .creatures
        .iter()
        .map(|creature| {
            creature
                .gpu_brain
                .as_ref()
                .unwrap()
                .immutable_phenotype
                .asset_id
                .clone()
        })
        .collect::<BTreeSet<_>>();
    let coordinate_inputs = result
        .exact_save
        .creatures
        .iter()
        .map(|creature| {
            creature
                .gpu_brain
                .as_ref()
                .unwrap()
                .phenotype_compiler_inputs
                .asset_id
                .clone()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(organism_genomes.len(), 4);
    assert_eq!(immutable_phenotypes.len(), 4);
    assert_eq!(coordinate_inputs.len(), 4);
    let reopened = PortableSaveFile::from_json_file(&result.save_path).unwrap();
    reopened
        .validate_with_asset_root(&result.asset_root)
        .unwrap();
    assert_eq!(reopened, result.exact_save);

    let config_path = root.join("phase3-config.json");
    let asset_manifest_path = root.join("phase3-assets.json");
    std::fs::write(
        &config_path,
        serde_json::to_vec_pretty(&result.exact_save.config).unwrap(),
    )
    .unwrap();
    std::fs::write(
        &asset_manifest_path,
        serde_json::to_vec_pretty(&result.exact_save.assets).unwrap(),
    )
    .unwrap();
    let launch = AppShellLaunchConfig {
        fixture_root: root.clone(),
        config_path,
        asset_manifest_path,
        save_path: result.save_path.clone(),
        asset_root: result.asset_root.clone(),
        start_paused: false,
        brain_policy: PolicyBackend::NeuralClosedLoopGpu,
    };

    drop(result);
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let mut restored = GpuLiveBrainRuntime::from_p34_launch(backend, &launch).unwrap();
    assert_eq!(restored.residency_summary().resident_count, 4);
    assert!(restored
        .capture_portable_checkpoint()
        .unwrap()
        .creatures
        .iter()
        .all(|creature| creature
            .gpu_brain
            .as_ref()
            .unwrap()
            .legacy_nano512_compatibility_receipt
            .is_none()));
    drop(restored);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn late_new_game_failure_rolls_back_every_artifact_and_allows_identical_retry() {
    let root = std::env::temp_dir().join(format!(
        "alife-phase3-gpu-new-game-retry-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut request = phase3_request(4);
    request.save_path = root.join("phase3-save.json");
    request.asset_root = root.join("assets");
    std::fs::create_dir_all(&request.asset_root).unwrap();
    let preexisting_gpu_root = request.asset_root.join("gpu-brain");
    std::fs::create_dir_all(&preexisting_gpu_root).unwrap();
    let sentinel_path = preexisting_gpu_root.join("pre-existing-foundation.bin");
    let sentinel_bytes = b"immutable-pre-existing-production-asset";
    std::fs::write(&sentinel_path, sentinel_bytes).unwrap();
    let staging_path = root.join(".phase3-save.json.phase3-staging");
    let lineage_root = root.join(".phase3-save.lineage");

    let failure = match create_canonical_new_game_runtime_with_forced_late_failure_for_test(
        request.clone(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("forced late failure unexpectedly committed"),
    };
    assert!(failure
        .to_string()
        .contains("test-forced late canonical New Game failure"));
    assert!(!staging_path.exists());
    assert!(!request.save_path.exists());
    assert!(!lineage_root.exists());
    assert_eq!(std::fs::read(&sentinel_path).unwrap(), sentinel_bytes);
    assert!(preexisting_gpu_root.exists());
    assert_eq!(std::fs::read_dir(&preexisting_gpu_root).unwrap().count(), 1);

    let retry = create_canonical_new_game_runtime(request).unwrap();
    assert_eq!(retry.runtime.residency_summary().resident_count, 4);
    assert!(retry.save_path.exists());
    assert!(lineage_root.exists());
    assert_eq!(std::fs::read(&sentinel_path).unwrap(), sentinel_bytes);

    drop(retry);
    std::fs::remove_dir_all(root).unwrap();
}
