use super::*;
use alife_core::{BrainScaleTier, Vec3f};
use alife_storage::TemporaryDirectory;
use alife_world::{AssetManifest, HeadlessScenarioBuilder, PortableSaveFile, RuntimeConfig};

fn fixture() -> (TemporaryDirectory, ProductionVoxelLaunchConfig) {
    let root = TemporaryDirectory::new().unwrap();
    let mut launch =
        ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path()).unwrap();
    launch.app_launch.asset_root = root.path().to_path_buf();
    launch.ui_settings_path = Some(root.path().join("profile.json"));
    launch.resume_island(21).unwrap();
    (root, launch)
}

fn snapshot(seed: u64) -> PortableSaveFile {
    let world = HeadlessScenarioBuilder::new(seed).food("pear", Vec3f::ZERO, 0.25).build().unwrap();
    PortableSaveFile::from_headless_world(
        format!("phase3-new-game-{seed}"),
        &world,
        RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap()
}

fn slot(root: &Path, number: usize) -> PathBuf {
    let path = root.join(format!("world-slots/world-{number}/sanctuary.json"));
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    path
}

#[test]
fn corrupt_launcher_requires_selection_and_confirmation_even_with_all_six_worlds() {
    let (root, mut launch) = fixture();
    let broken = launch.app_launch.save_path.clone();
    fs::write(&broken, b"{broken").unwrap();
    let failed = || prepare_production_runtime(&launch).err().expect("malformed launcher must fail preflight");
    assert!(launcher_save_failed(&launch, &failed()));
    for n in 1..=6 {
        let path = slot(root.path(), n);
        let save = snapshot(100 + n as u64);
        if n == 1 {
            save.to_json_file(&path).unwrap(); // Legacy direct save.
        } else {
            GpuDurableSaveManifest::publish_snapshot(&path, root.path(), &save).unwrap();
        }
    }
    for input in ["", "\n", "1\n", "6\n\n", "7\nyes\n", "5\nno\n"] {
        let mut output = Vec::new();
        assert!(choose(&launch, failed(), input.as_bytes(), &mut output).unwrap().is_none());
        let text = String::from_utf8(output).unwrap();
        for n in 1..=6 {
            assert!(text.contains(&format!("World {n}    Seed 10{n}    Tick 0")), "{text}");
        }
        assert_eq!(launch.app_launch.save_path, broken);
        assert_eq!(fs::read(&broken).unwrap(), b"{broken");
        assert!(!launch.interface_settings_path().exists());
    }
    let choice = choose(&launch, failed(), &b"1\nno\n6\nYES\n"[..], io::sink()).unwrap().unwrap();
    assert_eq!(choice.number, 6);
    confirm_destination(&mut launch, &choice).unwrap();
    assert_eq!(launch.app_launch.save_path, slot(root.path(), 6));
    assert_eq!(launch.world_source, ProductionWorldSource::LoadExisting);
    assert_eq!(fs::read(&broken).unwrap(), b"{broken");
    assert!(!choice.path.with_file_name(".sanctuary.lineage").exists());
}

#[test]
fn missing_and_changed_generations_do_not_retarget_a_confirmation() {
    let (root, mut launch) = fixture();
    let broken = launch.app_launch.save_path.clone();
    let path = slot(root.path(), 3);
    let save = snapshot(23);
    let generation = GpuDurableSaveManifest::publish_snapshot(&path, root.path(), &save).unwrap();
    let choice = choose(&launch, unavailable("missing launcher"), &b"3\nyes\n"[..], io::sink()).unwrap().unwrap();
    let next = GpuDurableSaveManifest::publish_snapshot(&path, root.path(), &save).unwrap();
    assert_eq!(generation.digest.as_str(), next.digest.as_str());
    assert_ne!(generation.digest, next.digest);
    assert!(confirm_destination(&mut launch, &choice).is_err());
    assert_eq!(launch.app_launch.save_path, broken);
    fs::remove_file(&path).unwrap();
    assert!(confirm_destination(&mut launch, &choice).is_err());
    assert_eq!(launch.app_launch.save_path, broken);
    assert!(!broken.exists());
}

#[test]
fn failed_shelf_and_legacy_journal_leave_original_diagnostics_and_files_intact() {
    let (root, launch) = fixture();
    fs::write(slot(root.path(), 1), b"bad").unwrap();
    let second = slot(root.path(), 2);
    snapshot(22).to_json_file(&second).unwrap();
    let journal = second.with_file_name(".sanctuary.json.sleep-journal-v2.json");
    fs::write(&journal, b"invalid journal").unwrap();
    snapshot(28).to_json_file(slot(root.path(), 8)).unwrap();
    let error = choose(&launch, unavailable("original failure"), &b"2\nyes\n"[..], io::sink()).err().unwrap();
    assert!(error.to_string().contains("original failure"));
    assert_eq!(fs::read(journal).unwrap(), b"invalid journal");
    assert!(!launch.app_launch.save_path.exists());
}

#[test]
fn healthy_legacy_and_current_islands_do_not_mask_launch_or_device_failures() {
    let (root, mut launch) = fixture();
    let path = &launch.app_launch.save_path;
    let error = unavailable("startup failed");
    let save = snapshot(21);
    save.to_json_file(path).unwrap();
    assert!(!launcher_save_failed(&launch, &error));
    GpuDurableSaveManifest::publish_snapshot(path, root.path(), &save).unwrap();
    assert!(!launcher_save_failed(&launch, &error));
    snapshot(22).to_json_file(path).unwrap();
    assert!(launcher_save_failed(&launch, &error));
    assert!(!launcher_save_failed(
        &launch,
        &GameAppShellError::NeuralBackendUnavailable { message: "device lost".into() }
    ));
    assert!(!launcher_save_failed(
        &launch,
        &crate::GpuRuntimeError::GpuCheckpointManifestConflict { expected: "a".into(), actual: "b".into() }.into()
    ));
    launch.run_mode = Some(ProductionRunMode::HeadlessMaxSpeed);
    assert!(!interactive(&launch));
    launch.run_mode = None;
    launch.record_performance = true;
    assert!(!interactive(&launch));
    launch.record_performance = false;
    launch.smoke_seconds = Some(5);
    assert!(!interactive(&launch));
    launch.smoke_seconds = None;
    launch.dry_run = true;
    assert!(!interactive(&launch));
}

#[cfg(unix)]
#[test]
fn a_link_to_another_save_is_never_a_recovery_destination() {
    let (root, launch) = fixture();
    let target = root.path().join("other.json");
    snapshot(22).to_json_file(&target).unwrap();
    std::os::unix::fs::symlink(target, slot(root.path(), 1)).unwrap();
    assert!(choose(&launch, unavailable("missing"), &b"1\nyes\n"[..], io::sink()).is_err());
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production assets. Isolated silent windowless app."]
fn cold_load_then_confirm_another_world_with_a_malformed_profile() {
    use crate::bevy_shell::{
        build_production_voxel_frontend_app_shell_inner, live_tick_worker::LiveTickWorker,
        ProductionGpuBrainRuntimeResource, ProductionGpuBrainTickScheduleResource,
        PRODUCTION_GPU_STARTUP_RENDER_FRAMES,
    };
    use crate::Fvr05ProductionUxStateResource;
    use bevy::input::keyboard::{Key, KeyboardInput, NativeKey};
    use bevy::input::ButtonState;
    use bevy::prelude::*;
    use std::time::{Duration, Instant};

    fn press(app: &mut App, key: KeyCode) {
        app.world_mut().write_message(KeyboardInput {
            key_code: key,
            logical_key: if key == KeyCode::Enter { Key::Enter } else { Key::Unidentified(NativeKey::Unidentified) },
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: Entity::PLACEHOLDER,
        });
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        app.update();
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.release(key);
        keys.clear();
        app.update();
    }

    let root = TemporaryDirectory::new().unwrap();
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        crate::ProductionFrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    let assets = root.path().join("inputs");
    fs::create_dir_all(assets.join("assets")).unwrap();
    let reference = "assets/tiny_generated_weights_ref.json";
    fs::copy(launch.app_launch.asset_root.join(reference), assets.join(reference)).unwrap();
    launch.app_launch.asset_root = assets.clone();
    launch.app_launch.start_paused = false;
    launch.require_gpu = true;
    launch.ui_settings_path = Some(root.path().join("profile.json"));
    launch.world_source = ProductionWorldSource::NewGame { seed: 261227 };
    let (_, original, runtime) = prepare_production_runtime(&launch).unwrap();
    drop(runtime);
    let launcher = original.save_path;
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&launcher, &assets).unwrap();
    let first = slot(root.path(), 2);
    GpuDurableSaveManifest::publish_snapshot(&first, &assets, &loaded.save).unwrap();
    launch.world_source = ProductionWorldSource::LoadExisting;
    launch.resume_island(261227).unwrap();
    let profile = launch.interface_settings_path();
    let mut saved = original.ui_settings;
    saved.paused = false;
    saved.run_mode = Some(ProductionRunMode::HeadlessMaxSpeed);
    saved.to_json_file(&profile).unwrap();
    assert!(!crate::default_player_settings_path_for_launch(&launch).exists());
    let summary = crate::run_production_voxel_frontend_preflight(&launch).unwrap();
    assert_eq!(summary.ui_settings.playback_mode(), ProductionRunMode::OneX);
    fs::write(&launcher, b"{broken").unwrap();
    fs::write(&profile, b"{bad preferences").unwrap();
    let failure = prepare_production_runtime(&launch).err().unwrap();
    assert!(launcher_save_failed(&launch, &failure));
    let choice = choose(&launch, failure, &b"2\nyes\n"[..], io::sink()).unwrap().unwrap();
    let (summary, runtime, save) = prepare_choice(&mut launch, &choice).unwrap();
    assert!(summary.ui_settings_load_error.is_some());
    assert!(!summary.dry_run && summary.ui_settings.paused);
    assert_eq!(summary.save_path, first);
    assert_eq!(runtime.world().tick(), loaded.save.world.tick);
    // Suppress window/audio plugins only. The admitted summary still installs
    // the desktop tick worker and the real menu close system.
    launch.dry_run = true;
    let (mut app, _) = build_production_voxel_frontend_app_shell_inner(&launch, summary, runtime, Some(save)).unwrap();
    app.add_message::<bevy::window::WindowCloseRequested>()
        .init_resource::<bevy::ecs::message::Messages<bevy::a11y::ActionRequest>>();
    assert!(app.world().get_non_send::<LiveTickWorker>().is_some());
    for _ in 0..PRODUCTION_GPU_STARTUP_RENDER_FRAMES + 2 {
        app.update();
        assert!(app.world().resource::<ProductionGpuBrainTickScheduleResource>().is_paused());
    }
    assert_eq!(
        app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world().tick(),
        loaded.save.world.tick
    );
    assert!(!menu::is_open(app.world().resource::<menu::MenuState>()));
    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().source_save_path, first);

    let second = slot(root.path(), 4);
    GpuDurableSaveManifest::publish_snapshot(&second, &assets, &loaded.save).unwrap();
    fs::File::options()
        .write(true)
        .open(&first)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(100))
        .unwrap();
    let id = app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world().organism_entity_ids()[0].1;
    let original_name = loaded.save.world.objects.iter().find(|obj| obj.id == id).unwrap().label.clone();
    app.world_mut()
        .non_send_mut::<ProductionGpuBrainRuntimeResource>()
        .runtime
        .rename_player_creature(id, "Linden")
        .unwrap();
    press(&mut app, KeyCode::Escape);
    // The first Main scan verifies the newest save on a background task.
    // Wait for the same enabled button a player sees before sending Enter.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut buttons = app.world_mut().query::<&bevy::a11y::AccessibilityNode>();
    while !buttons
        .iter(app.world())
        .any(|node| node.label() == Some("Continue") && !node.is_hidden() && !node.is_disabled())
    {
        assert!(Instant::now() < deadline, "Continue did not become available");
        app.update();
        std::thread::sleep(Duration::from_millis(1));
    }
    press(&mut app, KeyCode::ArrowDown); // Continue
    press(&mut app, KeyCode::Enter);
    let deadline = Instant::now() + Duration::from_secs(60);
    while !app.world_mut().query::<&Text>().iter(app.world()).any(|t| t.0.contains("Load World 4?")) {
        assert!(Instant::now() < deadline, "World 4 was not offered");
        app.update();
        std::thread::sleep(Duration::from_millis(1));
    }
    app.update();
    press(&mut app, KeyCode::ArrowDown); // Cancel is the safe default.
    press(&mut app, KeyCode::Enter);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    assert_eq!(ux.source_save_path, second);
    assert_eq!(Path::new(&ux.settings.runtime_save_path), second);
    assert!(ux.last_error.is_none(), "{:?}", ux.last_error);
    let live = app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
    assert_eq!(live.entity(id).unwrap().label, original_name);
    assert_eq!(fs::read(&profile).unwrap(), b"{bad preferences");
    assert_eq!(fs::read(&launcher).unwrap(), b"{broken");
}
