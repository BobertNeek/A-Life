#![cfg(all(feature = "gpu-tests", feature = "production-voxel-frontend"))]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use alife_core::{Blake3Digest, OrganismId, PolicyBackend, Tick};
use alife_game_app::{
    bevy_shell::{
        build_production_voxel_frontend_app_shell_with_runtime, PresentationFrames, ProductionVoxelFrontendResource,
    },
    default_environment_manifest_path, production_archive_birth_manifest_for_test, FrontendProfileId, PlayState,
    VoxelLaunchConfig, VoxelSelection,
};
use alife_world::{
    PortableSaveFile, StableVoxelObjectRef, StableVoxelRefKind, VoxelChunkCoord, VoxelTileCoord, WorldObjectKind,
};
use bevy::{
    input::{keyboard::KeyCode, ButtonInput},
    prelude::App,
    time::TimeUpdateStrategy,
};

fn press_key(app: &mut App, key: KeyCode) {
    use bevy::input::{
        keyboard::{Key, KeyboardInput, NativeKey},
        ButtonState,
    };
    let window = app
        .world_mut()
        .query_filtered::<bevy::prelude::Entity, bevy::prelude::With<bevy::window::PrimaryWindow>>()
        .iter(app.world())
        .next()
        .unwrap_or(bevy::prelude::Entity::PLACEHOLDER);
    app.world_mut().write_message(KeyboardInput {
        key_code: key,
        logical_key: if key == KeyCode::Enter { Key::Enter } else { Key::Unidentified(NativeKey::Unidentified) },
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window,
    });
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
    app.update();
    let mut keyboard = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
    keyboard.release(key);
    keyboard.clear();
}

fn offer_pear(app: &mut App) {
    press_key(app, KeyCode::KeyE);
    press_key(app, KeyCode::Enter);
}

fn step_paused(app: &mut App) {
    app.world_mut().resource_mut::<ProductionVoxelFrontendResource>().summary.developer_overlay = true;
    if !app.world().resource::<PlayState>().debug_mode {
        press_key(app, KeyCode::F3);
    }
    let tick = |app: &App| app.world().resource::<PresentationFrames>().current.authoritative_world_tick;
    let before = tick(app);
    press_key(app, KeyCode::KeyN);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while tick(app) == before && std::time::Instant::now() < deadline {
        app.update();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(tick(app), Tick::new(before.raw() + 1), "developer step must commit exactly one tick");
}

fn set_runtime_save_path(app: &mut App, path: &Path) {
    app.world_mut().resource_mut::<PlayState>().settings.runtime_save_path = path.display().to_string();
}

fn save_runtime(app: &mut App, path: &Path, asset_root: &Path) -> (PortableSaveFile, Duration) {
    set_runtime_save_path(app, path);
    let tick_before = app.world().resource::<PresentationFrames>().current.authoritative_world_tick;
    let started = std::time::Instant::now();
    press_key(app, KeyCode::KeyS);
    let deadline = started + Duration::from_secs(90);
    loop {
        let ux = app.world().resource::<PlayState>();
        if ux.last_action == format!("Saved exact GPU checkpoint asynchronously: {}", path.display()) {
            break;
        }
        assert!(ux.last_error.is_none(), "manual save failed: {:?}", ux.last_error);
        assert!(
            std::time::Instant::now() < deadline,
            "paused Save did not finish publishing: {}; {}",
            ux.last_action,
            alife_game_app::bevy_shell::authoritative_persistence_diagnostics_for_test(app)
        );
        app.update();
        std::thread::sleep(Duration::from_millis(5));
    }
    let elapsed = started.elapsed();
    assert_eq!(app.world().resource::<PresentationFrames>().current.authoritative_world_tick, tick_before);
    let save = PortableSaveFile::from_json_file(path).unwrap();
    save.validate_with_asset_root(asset_root).unwrap();
    (save, elapsed)
}

fn load_runtime(app: &mut App, path: &Path) {
    set_runtime_save_path(app, path);
    press_key(app, KeyCode::KeyL);
    app.update();
    press_key(app, KeyCode::ArrowDown);
    press_key(app, KeyCode::Enter);
    app.update();
    press_key(app, KeyCode::Escape);
    app.update();
}

fn tamper_required_embodiment(source: &Path, target: &Path) {
    let mut value: serde_json::Value = serde_json::to_value(PortableSaveFile::from_json_file(source).unwrap()).unwrap();
    assert!(value
        .pointer_mut("/world/organism_records/0")
        .and_then(serde_json::Value::as_object_mut)
        .unwrap()
        .remove("embodiment")
        .is_some());
    fs::write(target, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
}

fn paused_sanctuary(label: &str, population: u16) -> (App, PathBuf, PathBuf, bevy::prelude::Entity, PortableSaveFile) {
    let fixture = super::support::canonical_runtime(label, 250_827, population);
    let (root, asset_root, exact_save) = (fixture.root, fixture.asset_root, fixture.exact_save);
    let (config_path, asset_manifest_path) = (root.join("runtime-config.json"), root.join("asset-manifest.json"));
    fs::write(&config_path, serde_json::to_vec_pretty(&exact_save.config).unwrap()).unwrap();
    fs::write(&asset_manifest_path, serde_json::to_vec_pretty(&exact_save.assets).unwrap()).unwrap();

    let mut launch = VoxelLaunchConfig::from_manifest(
        default_environment_manifest_path(),
        Some("production-voxel"),
        FrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    launch.app_launch.fixture_root = root.clone();
    launch.app_launch.config_path = config_path;
    launch.app_launch.asset_manifest_path = asset_manifest_path;
    launch.app_launch.save_path = fixture.save_path;
    launch.app_launch.asset_root = asset_root.clone();
    launch.app_launch.brain_policy = PolicyBackend::NeuralClosedLoopGpu;
    launch.population = Some(population);
    launch.require_gpu = true;
    launch.graphics_backend = "existing".into();
    launch.dry_run = true;
    launch.ui_settings_path = Some(root.join("player-ui.json"));
    let mut settings = alife_game_app::PlayerSettings::with_hardware(None, None, None, launch.profile_id);
    settings.display.resolution = launch.resolution;
    settings.accessibility.reduced_motion = true;
    settings.save_atomic(&alife_game_app::default_player_settings_path_for_launch(&launch)).unwrap();

    let (mut app, _) = build_production_voxel_frontend_app_shell_with_runtime(&launch, fixture.runtime).unwrap();
    alife_game_app::bevy_shell::enable_authoritative_worker_for_test(&mut app);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(34)));
    let window_entity = app
        .world_mut()
        .spawn((bevy::window::Window { focused: true, ..Default::default() }, bevy::window::PrimaryWindow))
        .id();
    app.update();
    assert!(app.world().resource::<PlayState>().settings.preferences.reduced_motion);
    press_key(&mut app, KeyCode::Enter);

    assert!(
        (0..384).any(|_| {
            app.update();
            std::thread::sleep(Duration::from_millis(10));
            let f = &app.world().resource::<PresentationFrames>().current;
            f.authoritative_world_tick > Tick::ZERO && f.tick_summaries.iter().any(|s| s.patch_sealed)
        }),
        "canonical New Game must reach an ordinary sealed production GPU tick"
    );

    press_key(&mut app, KeyCode::KeyP);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !alife_game_app::bevy_shell::authoritative_worker_idle_for_test(&app) {
        assert!(std::time::Instant::now() < deadline, "worker did not finish the last running tick");
        std::thread::sleep(Duration::from_millis(2));
        app.update();
    }
    assert!(app.world().resource::<PlayState>().settings.paused);
    (app, root, asset_root, window_entity, exact_save)
}

#[test]
fn paused_worker_publishes_and_reloads_an_exact_checkpoint() {
    let (mut app, root, assets, _, _) = paused_sanctuary("paused-checkpoint", 1);
    let path = root.join("paused.json");
    let (saved, elapsed) = save_runtime(&mut app, &path, &assets);
    assert!(elapsed < Duration::from_secs(30), "single-creature debug checkpoint took {elapsed:?}");
    println!("Paused single-creature debug checkpoint published in {elapsed:?}");
    load_runtime(&mut app, &path);
    let ux = app.world().resource::<PlayState>();
    assert!(ux.settings.paused && ux.last_error.is_none());
    assert!(ux.last_action.starts_with("Loaded authoritative production runtime:"), "{}", ux.last_action);
    let frame = &app.world().resource::<PresentationFrames>().current;
    assert_eq!((frame.authoritative_world_tick, frame.organism_count()), (saved.world.tick, saved.creatures.len()));
    drop(app);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn production_save_load_restores_every_authority_and_rejects_missing_embodiment_atomically() {
    let (mut app, root, asset_root, window_entity, initial_save) = paused_sanctuary("exact-continuity", 4);
    assert!(
        alife_game_app::CreatureRendererSettings::for_profile(FrontendProfileId::MinSpecComfort1080p, 4,)
            .max_visible_creatures
            > 4
    );
    press_key(&mut app, KeyCode::Home);
    assert!(app.world().resource::<alife_game_app::CreatureFollow>().enabled);
    let camera_entity = app
        .world_mut()
        .query_filtered::<bevy::prelude::Entity, bevy::prelude::With<alife_game_app::VoxelCamera>>()
        .single(app.world())
        .unwrap();
    let snapped = *app.world().get::<bevy::prelude::Transform>(camera_entity).unwrap();
    press_key(&mut app, KeyCode::ArrowRight);
    assert!(!app.world().resource::<alife_game_app::CreatureFollow>().enabled);
    assert_ne!(app.world().get::<bevy::prelude::Transform>(camera_entity).unwrap().translation, snapped.translation);
    press_key(&mut app, KeyCode::Home);
    let recentered = app.world().get::<bevy::prelude::Transform>(camera_entity).unwrap();
    assert!(recentered.translation.distance(snapped.translation) < 0.001);
    assert!(recentered.rotation.dot(snapped.rotation).abs() > 0.99999 && recentered.scale == snapped.scale);
    // Keyboard panning disarms edge scrolling until the cursor returns inside.
    {
        let mut window = app.world_mut().get_mut::<bevy::window::Window>(window_entity).unwrap();
        let center = window.size() * 0.5;
        window.set_cursor_position(Some(center));
    }
    app.update();
    {
        let mut window = app.world_mut().get_mut::<bevy::window::Window>(window_entity).unwrap();
        let edge = bevy::math::Vec2::new(window.width() - 1.0, window.height() / 2.0);
        window.set_cursor_position(Some(edge));
    }
    app.update();
    assert!(!app.world().resource::<alife_game_app::CreatureFollow>().enabled);
    assert_ne!(app.world().get::<bevy::prelude::Transform>(camera_entity).unwrap().translation, snapped.translation);
    app.world_mut().get_mut::<bevy::window::Window>(window_entity).unwrap().set_cursor_position(None);
    let physical_world = initial_save.restore_headless_world().unwrap();
    let surface = physical_world.terrain().unwrap().surface();
    let (mut mesh_counts, mut visited) = (Vec::new(), BTreeSet::new());
    for (x, z) in [(95.0, 185.0), (15.0, 130.0), (-140.0, 90.0), (95.0, 185.0)] {
        let mut moved = snapped;
        let y = surface.height(x, z).unwrap();
        let forward = moved.rotation * bevy::math::Vec3::NEG_Z;
        moved.translation = bevy::math::Vec3::new(x, y, z) - forward * 75.0;
        *app.world_mut().get_mut::<bevy::prelude::Transform>(camera_entity).unwrap() = moved;
        app.update();
        let camera = app.world().get::<bevy::prelude::Transform>(camera_entity).unwrap();
        let fwd = camera.rotation * bevy::math::Vec3::NEG_Z;
        let focus = surface
            .ray_hit(
                alife_core::Vec3f::new(camera.translation.x, camera.translation.y, camera.translation.z),
                alife_core::Vec3f::new(fwd.x, fwd.y, fwd.z),
                1500.0,
            )
            .unwrap();
        visited
            .insert(VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(focus.x.floor() as i32, focus.z.floor() as i32)));
        assert_eq!(app.world().resource::<alife_game_app::VoxelScene>().creature_render_count, 4);
        mesh_counts.push(app.world().resource::<bevy::prelude::Assets<bevy::prelude::Mesh>>().len());
    }
    assert!(visited.len() >= 3, "camera must visit distinct island areas: {visited:?}");
    assert!(mesh_counts.iter().max().unwrap() - mesh_counts.iter().min().unwrap() < 100, "{mesh_counts:?}");
    press_key(&mut app, KeyCode::Home);
    println!("PASS arrows, window-edge input, Home snap, follow release, terrain camera bounds: {mesh_counts:?}");
    app.world_mut().resource_mut::<alife_game_app::CreatureFollow>().enabled = false;
    let (before_action, _) = save_runtime(&mut app, &root.join("player-before-resource-action.json"), &asset_root);
    let existing_food = before_action.world.objects.iter().find(|o| o.kind == WorldObjectKind::Food).unwrap();
    let selected_tile =
        VoxelTileCoord::new(existing_food.position.x.floor() as i32, existing_food.position.z.floor() as i32);
    let (x, z) = (selected_tile.x as f32 + 0.5, selected_tile.z as f32 + 0.5);
    let y = before_action.restore_headless_world().unwrap().terrain().unwrap().surface().height(x, z).unwrap();
    app.world_mut().resource_mut::<VoxelSelection>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Resource,
        stable_id: Some(existing_food.id),
        chunk: VoxelChunkCoord::for_tile(16, selected_tile),
        tile: None,
    });
    offer_pear(&mut app);
    {
        let ux = app.world().resource::<PlayState>();
        assert_eq!(ux.last_action, "Food placement rejected; world authority declined the request");
        assert!(ux.last_error.as_ref().is_some_and(|e| e.contains("select a visible terrain tile first")));
    }
    assert_eq!(
        save_runtime(&mut app, &root.join("player-after-non-tile-selection.json"), &asset_root).0,
        before_action
    );

    app.world_mut().resource_mut::<VoxelSelection>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Tile,
        stable_id: None,
        chunk: VoxelChunkCoord::for_tile(16, selected_tile),
        tile: Some(selected_tile),
    });
    offer_pear(&mut app);
    {
        let ux = app.world().resource::<PlayState>();
        assert!(ux.last_error.is_none() && ux.last_action == "Food placed");
    }

    let baseline_path = root.join("player-baseline.json");
    let (baseline, _) = save_runtime(&mut app, &baseline_path, &asset_root);
    assert_eq!(baseline.world.objects.len(), before_action.world.objects.len() + 1);
    let placed_food =
        baseline.world.objects.iter().find(|o| !before_action.world.objects.iter().any(|b| b.id == o.id)).unwrap();
    assert!(placed_food.label.starts_with(&format!("player-food-t{}-", before_action.world.tick.raw())));
    assert_eq!(
        (placed_food.kind, placed_food.position, placed_food.radius, placed_food.hazard_pain),
        (WorldObjectKind::Food, alife_core::Vec3f::new(x, y, z), 0.5, 0.0)
    );
    assert!(placed_food.nutrition > 0.0);

    offer_pear(&mut app);
    {
        let ux = app.world().resource::<PlayState>();
        assert!(ux.last_action == "Food placed" && ux.last_error.is_none());
    }
    let (repeated, _) = save_runtime(&mut app, &root.join("player-after-repeated-placement.json"), &asset_root);
    assert_eq!(
        (repeated.world.tick, repeated.world.objects.len()),
        (baseline.world.tick, baseline.world.objects.len() + 1)
    );
    for existing in &baseline.world.objects {
        assert_eq!(repeated.world.objects.iter().find(|o| o.id == existing.id), Some(existing));
    }
    let repeated_food =
        repeated.world.objects.iter().find(|o| !baseline.world.objects.iter().any(|e| e.id == o.id)).unwrap();
    assert!(repeated_food.id != placed_food.id && repeated_food.label != placed_food.label);
    assert_eq!((repeated_food.kind, repeated_food.position), (WorldObjectKind::Food, placed_food.position));
    assert_eq!(
        (&repeated.creatures, &repeated.world.organism_records),
        (&baseline.creatures, &baseline.world.organism_records)
    );
    assert!(baseline.world.tick > Tick::ZERO);
    assert!(baseline.creatures.iter().all(|c| {
        c.gpu_brain.as_ref().is_some_and(|b| {
            b.checkpoint_tick == baseline.world.tick
                && b.exact_cognitive_state.is_some()
                && b.learning_transaction_generation > 0
        })
    }));
    let expected_birth_manifests: BTreeMap<_, Blake3Digest> = baseline
        .restore_headless_world()
        .unwrap()
        .organism_registry()
        .iter()
        .map(|r| (r.organism_id().raw(), r.archive().birth_manifest_digest().unwrap()))
        .collect();

    step_paused(&mut app);
    step_paused(&mut app);
    let (mutated, _) = save_runtime(&mut app, &root.join("player-mutated.json"), &asset_root);
    assert!(mutated.world.tick > baseline.world.tick && mutated.world != baseline.world);

    load_runtime(&mut app, &baseline_path);
    let restored_birth_manifests: BTreeMap<_, Blake3Digest> = expected_birth_manifests
        .keys()
        .copied()
        .map(|id| (id, production_archive_birth_manifest_for_test(&mut app, OrganismId(id)).unwrap()))
        .collect();
    assert_eq!(restored_birth_manifests, expected_birth_manifests);
    assert_eq!(save_runtime(&mut app, &root.join("player-restored.json"), &asset_root).0, baseline);

    step_paused(&mut app);
    let (before_rejected, _) = save_runtime(&mut app, &root.join("player-before-rejected-load.json"), &asset_root);
    assert_eq!(before_rejected.world.tick, Tick::new(baseline.world.tick.raw() + 1));

    let tampered_path = root.join("player-tampered-missing-embodiment.json");
    tamper_required_embodiment(&baseline_path, &tampered_path);
    load_runtime(&mut app, &tampered_path);
    {
        let ux = app.world().resource::<PlayState>();
        assert!(ux.last_action == "Load failed; current world left unchanged" && ux.last_error.is_some());
    }
    assert_eq!(save_runtime(&mut app, &root.join("player-after-rejected-load.json"), &asset_root).0, before_rejected);

    drop(app);
    fs::remove_dir_all(root).unwrap();
}
