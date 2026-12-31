#![cfg(feature = "bevy-app")]

use std::{collections::BTreeSet, fs, path::PathBuf};

use alife_core::{OrganismId, Tick, Vec3f, WorldEntityId};
use alife_game_app::bevy_shell::{LiveBrainPresentationFrame, LiveBrainPresentationFrameResource};
use alife_game_app::Fvr07ProductionVfxKind;
use alife_game_app::{
    run_production_voxel_frontend_dry_run, Fvr03ProductionVoxelCamera, Fvr03ProductionVoxelMaterialKind,
    Fvr03ProductionVoxelSceneResource, Fvr03ProductionVoxelSelectionResource, Fvr03ProductionVoxelTerrainBatch,
    Fvr04ProductionCreatureFollowResource, Fvr04ProductionCreatureVisualMarker, Fvr05ProductionUxStateResource,
    Fvr07ProductionDressingKind, Fvr07ProductionGpuVfxMarker, Fvr07ProductionVisualDressing,
    Fvr11ProductionTerrainMaterialContract, ProductionCreatureAssemblyRoot, ProductionFrontendProfileId,
    ProductionVoxelLaunchConfig, FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
};
use alife_world::{persistence::PortableSaveFile, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA};
use bevy::prelude::{Transform, Vec3, Visibility};

use super::current_production_launch::CurrentProductionLaunchFixture;

fn production_ground_position(world_position: Vec3f) -> (f32, f32) {
    (world_position.x, world_position.z)
}

fn publish_position_fixture(
    app: &mut bevy::prelude::App,
    mut save: PortableSaveFile,
    stable_id: WorldEntityId,
    tick: Tick,
    position: Vec3f,
) {
    save.world
        .objects
        .iter_mut()
        .find(|object| object.id == stable_id)
        .expect("fixture creature exists in the saved world")
        .position = position;
    let world = save.restore_headless_world().expect("fixture world is valid");
    // Selection reconciliation requires the actual organism rows as well as the object census.
    let mut frame = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &world)
        .expect("fixture can publish a complete presentation roster");
    frame.authoritative_world_tick = tick;
    app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
}

fn production_launch(
    profile_id: ProductionFrontendProfileId,
) -> (CurrentProductionLaunchFixture, ProductionVoxelLaunchConfig) {
    let fixture = CurrentProductionLaunchFixture::new();
    let mut launch = fixture.launch.clone();
    launch.profile_id = profile_id;
    launch.population = Some(profile_id.budget().default_population);
    launch.smoke_seconds = Some(1);
    launch.dry_run = true;
    (fixture, launch)
}

/// CPU preflight of shipping asset bytes. This does not prove scene loading or rendering.
#[test]
fn runtime_checkpoint_corruption_is_explicit_and_never_overwritten() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let summary = run_production_voxel_frontend_dry_run(&launch).unwrap();
    let runtime_save_path = PathBuf::from(&summary.ui_settings.runtime_save_path);
    let source_before = fs::read(&summary.save_path).unwrap();
    fs::create_dir_all(runtime_save_path.parent().unwrap()).unwrap();
    let corrupt = br#"{"schema":"stale-derived-runtime"}"#;
    fs::write(&runtime_save_path, corrupt).unwrap();
    assert!(matches!(
        PortableSaveFile::from_json_file(&runtime_save_path),
        Err(alife_world::persistence::PersistenceError::Schema { expected, actual })
            if expected == alife_world::persistence::P34_SAVE_FILE_SCHEMA
                && actual == "stale-derived-runtime"
    ));
    #[cfg(feature = "gpu-runtime")]
    {
        let result = alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch);
        assert!(matches!(
            result,
            Err(alife_game_app::GameAppShellError::Persistence(
                alife_world::persistence::PersistenceError::Schema { expected, actual }
            )) if expected == alife_world::persistence::P34_SAVE_FILE_SCHEMA
                && actual == "stale-derived-runtime"
        ));
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let (mut app, _) = alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
        app.update();
    }
    assert_eq!(fs::read(&runtime_save_path).unwrap(), corrupt);
    assert_eq!(fs::read(&summary.save_path).unwrap(), source_before);
    PortableSaveFile::from_json_file(&summary.save_path)
        .unwrap()
        .validate_with_asset_root(&summary.asset_root)
        .unwrap();
}

#[test]
fn hearthling_renderer_preserves_stable_roots_without_generated_part_hierarchies() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinSpecComfort1080p);
    let (mut app, summary) = alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.update();
    let save = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let mut query =
        app.world_mut()
            .query::<(&ProductionCreatureAssemblyRoot, &Fvr04ProductionCreatureVisualMarker, &Visibility, &Transform)>(
            );
    let roots = query.iter(app.world()).collect::<Vec<_>>();
    assert_eq!(roots.len(), 30);
    assert_eq!(roots.iter().map(|(r, _, _, _)| r.stable_id.raw()).collect::<BTreeSet<_>>().len(), 30);
    for (root, visual, visibility, pose) in roots {
        assert!(root.display_only);
        assert_eq!(*visibility, Visibility::Inherited);
        assert_eq!(root.stable_id, visual.stable_id);
        assert_eq!(root.organism_id, visual.organism_id);
        let object = save.world.objects.iter().find(|o| o.id == root.stable_id).unwrap();
        assert_eq!((pose.translation.x, pose.translation.z), (object.position.x, object.position.z));
        assert!(pose.translation.is_finite() && pose.scale.is_finite() && pose.scale.min_element() > 0.0);
    }
    let scene = app.world().resource::<alife_game_app::Fvr04ProductionCreatureSceneResource>();
    assert_eq!(scene.visual_profile, "approved-hearthling-skinned-v2");
    assert_eq!(scene.creature_root_count, 30);
    assert_eq!(scene.creature_part_entity_count, 0);
    assert_eq!(scene.creature_join_cover_count, 0);
    assert!(scene.production_visuals_display_only);
}

#[test]
fn fvr03_voxel_app_spawns_real_persistent_chunks_by_default() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let (mut app, summary) = alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.update();

    let scene = app.world().resource::<Fvr03ProductionVoxelSceneResource>().clone();
    assert_eq!(scene.schema, FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA);
    assert_eq!(scene.snapshot_schema, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA);
    assert_eq!(scene.profile_id, ProductionFrontendProfileId::MinimumSettings30x30);
    assert_eq!(scene.population, 30);
    assert!(scene.uses_internal_voxel_terrain_mesh);
    assert!(scene.visible_chunk_count > 0);
    assert_eq!(scene.visible_chunk_count, scene.resident_chunk_count);
    assert!(scene.resident_chunk_count <= summary.profile_budget.active_chunk_cap as usize);
    assert!(scene.tile_mesh_count >= scene.resident_chunk_count);
    assert!(scene.selection_ref_count >= summary.save_metadata.creature_count);
    assert!(scene.estimated_resident_bytes > 0);
    assert_eq!(scene.production_vfx_budget_state, "conservative");
    assert!(scene.production_visuals_display_only);
    assert!(scene.production_dressing_count >= 8);
    assert!(scene.production_dressing_count <= 64);
    assert!(scene.production_vfx_marker_count > 0);
    assert!(scene.production_vfx_marker_count <= 32);
    assert_eq!(scene.production_gpu_vfx_emitter_count, 0);

    for required in [
        Fvr03ProductionVoxelMaterialKind::SafeGrass,
        Fvr03ProductionVoxelMaterialKind::Water,
        Fvr03ProductionVoxelMaterialKind::Resource,
        Fvr03ProductionVoxelMaterialKind::Hazard,
        Fvr03ProductionVoxelMaterialKind::Decay,
    ] {
        assert!(scene.material_counts.contains_key(&required), "missing material {required:?}");
    }

    let mut dressing_query = app.world_mut().query::<&Fvr07ProductionVisualDressing>();
    let dressing = dressing_query.iter(app.world()).copied().collect::<Vec<_>>();
    assert_eq!(dressing.len(), scene.production_dressing_count);
    assert!(dressing.iter().all(|entry| entry.display_only));
    let dressing_kinds = dressing.iter().map(|entry| entry.kind).collect::<BTreeSet<_>>();
    for required in [
        Fvr07ProductionDressingKind::LeafPatch,
        Fvr07ProductionDressingKind::MushroomCluster,
        Fvr07ProductionDressingKind::PebbleCluster,
        Fvr07ProductionDressingKind::NestMarker,
        Fvr07ProductionDressingKind::FoodResource,
    ] {
        assert!(dressing_kinds.contains(&required), "missing dressing {required:?}");
    }

    let mut vfx_query = app.world_mut().query::<&Fvr07ProductionGpuVfxMarker>();
    let vfx = vfx_query.iter(app.world()).copied().collect::<Vec<_>>();
    assert_eq!(vfx.len(), scene.production_vfx_marker_count);
    assert!(vfx.iter().all(|entry| entry.display_only && entry.budget_state == "conservative"));
    {
        let vfx_kinds = vfx.iter().map(|entry| entry.kind).collect::<BTreeSet<_>>();
        assert_eq!(
            vfx_kinds,
            BTreeSet::from([
                Fvr07ProductionVfxKind::SporeDrift,
                Fvr07ProductionVfxKind::DangerHazardParticles,
                Fvr07ProductionVfxKind::WaterDecayAmbient,
            ])
        );
    }

    let mut batch_query = app.world_mut().query::<&Fvr03ProductionVoxelTerrainBatch>();
    let batches = batch_query.iter(app.world()).copied().collect::<Vec<_>>();
    assert!(!batches.is_empty());
    assert!(batches.len() <= app.world().resource::<Fvr11ProductionTerrainMaterialContract>().material_count);
    assert_eq!(batches.iter().map(|batch| batch.tile_count).sum::<usize>(), scene.tile_mesh_count);
}

#[test]
fn fvr04_live_projection_preserves_identity_and_rejects_unregistered_newborns() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let (mut app, summary) = alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    app.update();
    let initial_roots = {
        let mut roots = app.world_mut().query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        roots.iter(app.world()).map(|(r, t)| (r.stable_id, r.organism_id, t.translation)).collect::<Vec<_>>()
    };
    assert_eq!(initial_roots.len(), 30);
    let (stable_id, organism_id, initial_position) = initial_roots[0];
    let save = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let mut object = save.world.objects.iter().find(|o| o.id == stable_id).unwrap().clone();
    object.position.x += 2.25;
    object.position.z += 1.25; // Current worlds preserve continuous X/Z ground coordinates.
    object.position.y += 3.5; // Height must never be mistaken for the ground Z axis.
    object.body_yaw = 0.7;
    object.head_yaw = -0.2;
    let expected = production_ground_position(object.position);
    let frame = LiveBrainPresentationFrame::try_new(Vec::new(), Tick::new(8), vec![object.clone().into()]).unwrap();
    app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
    app.update();
    let projected = {
        let mut roots =
            app.world_mut()
                .query::<(&ProductionCreatureAssemblyRoot, &Fvr04ProductionCreatureVisualMarker, &Transform)>();
        let (root, visual, pose) = roots.iter(app.world()).find(|(r, _, _)| r.stable_id == stable_id).unwrap();
        assert_eq!(root.organism_id, organism_id);
        assert_eq!(visual.organism_id, organism_id);
        assert_eq!(visual.body_yaw, object.body_yaw);
        assert_eq!(visual.head_yaw, object.head_yaw);
        assert_eq!((pose.translation.x, pose.translation.z), expected);
        assert_ne!((pose.translation.x, pose.translation.z), (initial_position.x, initial_position.z));
        pose.translation
    };
    let mut wrong_identity = object.clone();
    wrong_identity.organism_id = Some(OrganismId(organism_id.raw() + 20_000));
    wrong_identity.position.x += 4.0;
    let mut unregistered = object.clone();
    unregistered.id = WorldEntityId(stable_id.raw() + 10_000);
    unregistered.organism_id = Some(OrganismId(organism_id.raw() + 10_000));
    let frame = LiveBrainPresentationFrame::try_new(
        Vec::new(),
        Tick::new(9),
        vec![wrong_identity.into(), unregistered.clone().into()],
    )
    .unwrap();
    for _ in 0..2 {
        app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame.clone()));
        app.update();
        let mut roots = app.world_mut().query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        assert_eq!(roots.iter(app.world()).count(), initial_roots.len());
        let roots = roots.iter(app.world()).collect::<Vec<_>>();
        assert_eq!(roots.iter().map(|(r, _)| r.stable_id.raw()).collect::<BTreeSet<_>>().len(), initial_roots.len());
        assert!(!roots.iter().any(|(r, _)| r.stable_id == unregistered.id));
        let (root, pose) = roots.iter().find(|(r, _)| r.stable_id == stable_id).unwrap();
        assert_eq!(root.organism_id, organism_id);
        assert_eq!(pose.translation, projected);
    }
}

#[test]
fn fvr04_camera_follow_preserves_framing_after_continuous_live_projection() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    // The settings system refreshes the UX preferences from the player's live settings each frame.
    let mut settings = alife_game_app::PlayerSettings::with_hardware(None, None, None, launch.profile_id);
    settings.display.resolution = launch.resolution;
    settings.accessibility.reduced_motion = true;
    settings.save_atomic(&alife_game_app::default_player_settings_path_for_launch(&launch)).unwrap();
    let (mut app, summary) = alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    app.update();
    assert!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.preferences.reduced_motion);
    let stable_id =
        app.world().resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().stable_id.unwrap();
    {
        let mut follow = app.world_mut().resource_mut::<Fvr04ProductionCreatureFollowResource>();
        follow.enabled = true;
        follow.target_stable_id = Some(stable_id);
    }
    app.update();
    let camera_pose = |app: &mut bevy::prelude::App| {
        let mut cameras = app.world_mut().query::<(&Fvr03ProductionVoxelCamera, &Transform)>();
        *cameras.iter(app.world()).next().unwrap().1
    };
    let root_pose = |app: &mut bevy::prelude::App| {
        let mut roots = app.world_mut().query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        roots.iter(app.world()).find(|(r, _)| r.stable_id == stable_id).unwrap().1.translation
    };
    let before_camera = camera_pose(&mut app);
    let before_root = root_pose(&mut app);
    let save = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let mut object = save.world.objects.iter().find(|o| o.id == stable_id).unwrap().clone();
    object.position.x += 2.25;
    object.position.z += 1.25;
    let expected = production_ground_position(object.position);
    publish_position_fixture(&mut app, save, stable_id, Tick::new(8), object.position);
    app.update();
    let after_root = root_pose(&mut app);
    let after_camera = camera_pose(&mut app);
    assert_eq!((after_root.x, after_root.z), expected);
    assert!(((after_camera.translation - before_camera.translation) - (after_root - before_root)).length() < 0.001);
    let focus = after_root + Vec3::Y * 0.70;
    assert!((after_camera.rotation * Vec3::NEG_Z).dot((focus - after_camera.translation).normalize()) > 0.99999);
    assert!(after_camera.rotation.dot(before_camera.rotation).abs() > 0.99999);
}
