use crate::{
    bevy_shell::{build_production_voxel_frontend_app_shell, BrainRuntime, PresentationFrames},
    default_environment_manifest_path, run_production_voxel_frontend_preflight, FrontendProfileId,
    LiveBrainCausalStage, ProductionWorldSource, VoxelLaunchConfig,
};
use alife_world::PortableSaveFile;
use bevy::time::TimeUpdateStrategy;
use std::{fs, path::Path, time::Duration};

fn isolated_launch(root: &Path) -> VoxelLaunchConfig {
    let mut launch = VoxelLaunchConfig::from_manifest(
        default_environment_manifest_path(),
        None,
        FrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    let asset_root = root.join("inputs");
    fs::create_dir_all(asset_root.join("assets")).unwrap();
    let reference = "assets/tiny_generated_weights_ref.json";
    fs::copy(launch.app_launch.asset_root.join(reference), asset_root.join(reference)).unwrap();
    launch.app_launch.asset_root = asset_root;
    launch
}

#[test]
fn new_game_dry_run_checks_the_requested_founder_without_publishing_a_world() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let mut launch = isolated_launch(root);
    let asset_root = launch.app_launch.asset_root.clone();
    launch.app_launch.save_path = root.join("absent-demo.json");
    launch.ui_settings_path = Some(root.join("profile/ui.json"));
    launch.world_source = ProductionWorldSource::NewGame { seed: 240_826 };
    launch.new_game_founder = crate::NewGameFounderSelection::BuiltinStandard2048;
    launch.population = Some(1);
    launch.require_gpu = true;
    let target = launch.canonical_new_game_save_path().unwrap();
    let preview = crate::run_production_voxel_frontend_dry_run(&launch).unwrap();
    assert!(preview.dry_run && preview.real_save_loaded);
    assert_eq!(preview.save_metadata.deterministic_seed, 240_826);
    assert_eq!(preview.effective_population, 1);
    assert_eq!(
        preview.gpu_runtime_state.class_bucket_allocations[0].brain_class,
        alife_core::BrainScaleTier::Standard2048
    );
    assert_eq!(preview.save_path, target);
    assert_eq!(preview.asset_root, asset_root);
    assert!(!root.join("profile").exists());
    assert!(!asset_root.join("gpu-brain").exists());

    launch.new_game_founder =
        crate::NewGameFounderSelection::N2048Candidate { asset_path: root.join("missing.alife-foundation") };
    assert!(crate::run_production_voxel_frontend_dry_run(&launch).is_err());
    assert!(!root.join("profile").exists());
    launch.new_game_founder = crate::NewGameFounderSelection::BuiltinNano512;
    fs::create_dir(root.join("profile")).unwrap();
    fs::write(&target, b"existing world").unwrap();
    let error = crate::run_production_voxel_frontend_dry_run(&launch).unwrap_err();
    assert!(error.to_string().contains("refuses to replace"));
    assert_eq!(fs::read(&target).unwrap(), b"existing world");
    assert_eq!(fs::read_dir(root.join("profile")).unwrap().count(), 1);
    assert!(!asset_root.join("gpu-brain").exists());
}

#[test]
fn production_new_game_source_builds_exact_runtime_before_scene_construction() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let mut launch = isolated_launch(root);
    let fixture_save_path = launch.app_launch.save_path.clone();
    launch.world_source = ProductionWorldSource::NewGame { seed: 240_825 };
    launch.disable_age_death = Some(true);
    launch.require_gpu = true;
    launch.dry_run = true;
    launch.ui_settings_path = Some(root.join("player-ui.json"));

    let (mut app, summary) = build_production_voxel_frontend_app_shell(&launch).unwrap();

    assert_ne!(summary.save_path, fixture_save_path);
    assert_eq!(summary.effective_population, 4);
    assert!(summary.save_path.starts_with(root));
    let exact_before_preflight = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    assert!(exact_before_preflight.world.disable_age_death);
    let bytes_before_preflight = std::fs::read(&summary.save_path).unwrap();
    assert_eq!(exact_before_preflight.creatures.len(), 4);
    assert!(exact_before_preflight.creatures.iter().all(|creature| {
        creature.gpu_brain.as_ref().is_some_and(|brain| {
            brain.exact_cognitive_state.is_some() && brain.legacy_nano512_compatibility_receipt.is_none()
        })
    }));
    launch.app_launch.save_path = summary.save_path.clone();
    let repeated_preflight = run_production_voxel_frontend_preflight(&launch).unwrap();
    let exact_after_preflight = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    assert_eq!(repeated_preflight.save_path, summary.save_path);
    assert_eq!(exact_after_preflight, exact_before_preflight);
    assert_eq!(std::fs::read(&summary.save_path).unwrap(), bytes_before_preflight);

    // Newborns normally start awake. Trigger automatic sleep through the
    // world-owned physiology only after checking the untouched save.
    {
        let mut host = app.world_mut().non_send_mut::<BrainRuntime>();
        for (id, _) in host.runtime.world().organism_entity_ids() {
            let mut snapshot = host.runtime.world().organism_registry().get(id).unwrap().biochemistry().homeostasis;
            snapshot.drives.fatigue = 0.99;
            snapshot.hormones.sleep_pressure = 0.99;
            host.runtime.evidence_set_homeostasis(id, snapshot).unwrap();
        }
    }
    let initial_tick = app.world().resource::<PresentationFrames>().current.authoritative_world_tick;
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(34)));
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
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Enter);
    app.world_mut().run_schedule(Update);
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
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
    let playback_deadline = std::time::Instant::now() + Duration::from_secs(90);
    loop {
        app.update();
        let frame = &app.world().resource::<PresentationFrames>().current;
        saw_automatic_sleep |= frame.tick_summaries.iter().any(|tick| {
            !tick.patch_sealed
                && tick.causal_stages == [LiveBrainCausalStage::EvaluateSleep, LiveBrainCausalStage::AdvanceSleep]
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
        saw_awake_after_sleep |= saw_committed_waking && all_sleep_phase(alife_core::SleepPhase::Awake.raw());
        if !frame.tick_summaries.is_empty()
            && frame.tick_summaries.iter().all(|tick| tick.patch_sealed && tick.causal_stages == expected_causal_stages)
        {
            break;
        }
        assert!(
            std::time::Instant::now() < playback_deadline,
            "production runtime did not resume an ordinary tick at {:?}: {:#?}",
            frame.authoritative_world_tick,
            frame.tick_summaries,
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(saw_automatic_sleep, "production runtime skipped automatic sleep");
    assert!(saw_committed_waking, "production sleep never durably committed before waking");
    assert!(saw_awake_after_sleep, "production residents never woke after durable sleep");
    let frame = &app.world().resource::<PresentationFrames>().current;
    assert!(frame.authoritative_world_tick > initial_tick);
    assert_eq!(frame.tick_summaries.len(), 4);
    assert_eq!(frame.organism_count(), 4);
    for tick in &frame.tick_summaries {
        assert!(
            tick.world_tick_after > tick.world_tick_before,
            "production tick did not advance world authority: {tick:#?}"
        );
        assert!(tick.patch_sealed, "production tick did not seal measured experience: {tick:#?}");
        assert_eq!(tick.causal_stages, expected_causal_stages, "production tick causal order differed: {tick:#?}");
    }
    assert!(frame.organism_snapshots().iter().all(|row| {
        row.biochemistry.tick == frame.authoritative_world_tick
            && !row.biochemistry.body.sleeping
            && row.biochemistry.homeostasis.drives.brain_atp > 0.0
            && frame.cognitive_for_organism(row.organism_id).is_some_and(|cognitive| {
                cognitive.brain_neuron_count == Some(2048)
                    && cognitive.learning_active == Some(true)
                    && cognitive.sleep_phase_raw.is_some()
            })
    }));
    drop(app);
}
