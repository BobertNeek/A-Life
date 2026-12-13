#![cfg(feature = "bevy-app")]

use std::{collections::BTreeSet, fs, path::PathBuf};

use alife_core::{OrganismId, Tick, Vec3f, WorldEntityId};
use alife_game_app::bevy_shell::{LiveBrainPresentationFrame, LiveBrainPresentationFrameResource};
#[cfg(not(feature = "vfx-hanabi"))]
use alife_game_app::Fvr07ProductionVfxKind;
use alife_game_app::{
    run_production_voxel_frontend_dry_run, Fvr03ProductionVoxelCamera,
    Fvr03ProductionVoxelMaterialKind, Fvr03ProductionVoxelSceneResource,
    Fvr03ProductionVoxelSelectionResource, Fvr03ProductionVoxelTerrainBatch,
    Fvr04ProductionCreatureFollowResource, Fvr04ProductionCreatureVisualMarker,
    Fvr05ProductionUxStateResource, Fvr07ProductionDressingKind, Fvr07ProductionGpuVfxMarker,
    Fvr07ProductionVisualDressing, Fvr11ProductionTerrainMaterialContract,
    ProductionCreatureAssemblyRoot, ProductionFrontendProfileId, ProductionVoxelLaunchConfig,
    FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
};
use alife_world::{persistence::PortableSaveFile, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA};
use bevy::prelude::{Transform, Vec3, Visibility};

#[path = "support/current_production_launch.rs"]
mod current_production_launch;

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
    let world = save
        .restore_headless_world()
        .expect("fixture world is valid");
    // Selection reconciliation requires the actual organism rows as well as the object census.
    let mut frame = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &world)
        .expect("fixture can publish a complete presentation roster");
    frame.authoritative_world_tick = tick;
    app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
        frame,
    ));
}

fn production_launch(
    profile_id: ProductionFrontendProfileId,
) -> (
    current_production_launch::CurrentProductionLaunchFixture,
    ProductionVoxelLaunchConfig,
) {
    let fixture = current_production_launch::CurrentProductionLaunchFixture::new();
    let mut launch = fixture.launch.clone();
    launch.profile_id = profile_id;
    launch.population = Some(profile_id.budget().default_population);
    launch.smoke_seconds = Some(1);
    launch.dry_run = true;
    (fixture, launch)
}

/// CPU preflight of shipping asset bytes. This does not prove scene loading or rendering.
fn shipping_glb(relative_path: &str) -> serde_json::Value {
    let bytes = fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join(relative_path),
    )
    .unwrap();
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
        bytes.len()
    );
    assert_eq!(&bytes[16..20], b"JSON");
    let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + length]).unwrap()
}

fn shipping_hearthling() -> serde_json::Value {
    let doc = shipping_glb("creatures/hearthling/hearthling.glb");
    assert_eq!(doc["skins"].as_array().unwrap().len(), 1);
    assert_eq!(doc["meshes"].as_array().unwrap().len(), 2);
    assert_eq!(doc["materials"].as_array().unwrap().len(), 6);
    let clips = doc["animations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["name"].as_str().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(clips.len(), 24);
    for required in [
        "Easy breathing",
        "Walk",
        "Sleep curled",
        "Joy",
        "Fear",
        "Sadness",
        "Fatigue",
        "Eat and chew",
        "Drink",
        "Disgust",
        "Wave right",
        "Celebrate",
        "Swim freestyle",
        "Affection",
    ] {
        assert!(clips.contains(required), "missing authored clip {required}");
    }
    let joints = doc["skins"][0]["joints"].as_array().unwrap();
    assert_eq!(joints.len(), 106);
    let names = joints
        .iter()
        .map(|i| {
            doc["nodes"][i.as_u64().unwrap() as usize]["name"]
                .as_str()
                .unwrap()
        })
        .collect::<BTreeSet<_>>();
    for name in [
        "Head",
        "Eye.L",
        "Eye.R",
        "Ear.L",
        "Ear.R",
        "Foot.L",
        "Foot.R",
        "Tail.01",
        "Jaw",
        "Fur.Ruff.L.01",
        "Locks.L",
        "Locks.R",
        "Mantle",
    ] {
        assert!(names.contains(name), "missing authored joint {name}");
    }
    let bind = doc["skins"][0]["inverseBindMatrices"].as_u64().unwrap() as usize;
    assert_eq!(
        doc["accessors"][bind]["count"].as_u64().unwrap() as usize,
        joints.len()
    );
    assert_eq!(doc["accessors"][bind]["type"], "MAT4");
    let mut primitive_count = 0usize;
    let mut triangles = 0;
    for mesh in doc["meshes"].as_array().unwrap() {
        for primitive in mesh["primitives"].as_array().unwrap() {
            primitive_count += 1;
            let attributes = primitive["attributes"].as_object().unwrap();
            let position = &doc["accessors"][attributes["POSITION"].as_u64().unwrap() as usize];
            let count = position["count"].as_u64().unwrap();
            assert!(count >= 24);
            for attribute in ["NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"] {
                let accessor = attributes[attribute].as_u64().unwrap() as usize;
                assert_eq!(doc["accessors"][accessor]["count"].as_u64().unwrap(), count);
            }
            for axis in 0..3 {
                let min = position["min"][axis].as_f64().unwrap();
                let max = position["max"][axis].as_f64().unwrap();
                assert!(min.is_finite() && max.is_finite() && max > min);
            }
            assert!(primitive["material"].as_u64().unwrap() < 6);
            let indices = primitive["indices"].as_u64().unwrap() as usize;
            triangles += doc["accessors"][indices]["count"].as_u64().unwrap() / 3;
        }
    }
    assert_eq!(primitive_count, 7);
    assert_eq!(triangles, 63_856);
    doc
}

#[test]
fn hearthling_hero_and_distance_models_preserve_the_approved_skin() {
    shipping_hearthling();
    for (file, expected_tris, expected_joints) in [
        ("hearthling_elder.glb", 63_856, 106),
        ("hearthling_lod1.glb", 3_585, 26),
        ("hearthling_lod2.glb", 1_057, 26),
    ] {
        let doc = shipping_glb(&format!("creatures/hearthling/{file}"));
        assert_eq!(
            doc["skins"][0]["joints"].as_array().unwrap().len(),
            expected_joints,
            "{file}"
        );
        assert_eq!(doc["animations"].as_array().unwrap().len(), 24, "{file}");
        let joints = doc["skins"][0]["joints"].as_array().unwrap();
        for name in ["Locks.L", "Locks.R", "Mantle"] {
            assert!(
                joints
                    .iter()
                    .any(|bone| doc["nodes"][bone.as_u64().unwrap() as usize]["name"] == name),
                "{file} missing groom control {name}"
            );
        }
        if file.contains("_lod") {
            let meshes = doc["meshes"].as_array().unwrap();
            assert_eq!(meshes.len(), 1);
            let parts = meshes[0]["primitives"].as_array().unwrap();
            assert_eq!(parts.len(), 1, "{file} must batch the eyes with the coat");
            let attrs = &parts[0]["attributes"];
            let coord = attrs["TEXCOORD_1"].as_u64().unwrap() as usize;
            let pos = attrs["POSITION"].as_u64().unwrap() as usize;
            assert_eq!(doc["accessors"][coord]["type"], "VEC2");
            assert_eq!(
                doc["accessors"][coord]["count"], doc["accessors"][pos]["count"],
                "{file} needs one marking or iris coordinate per vertex"
            );
        }
        let triangles = doc["meshes"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|mesh| mesh["primitives"].as_array().unwrap().iter())
            .map(|primitive| {
                let position_index = primitive["attributes"]["POSITION"].as_u64().unwrap() as usize;
                let position = &doc["accessors"][position_index];
                let radius_squared: f64 = (0..3)
                    .map(|axis| {
                        let lo = position["min"][axis].as_f64().unwrap().abs();
                        let hi = position["max"][axis].as_f64().unwrap().abs();
                        lo.max(hi).powi(2)
                    })
                    .sum();
                assert!(radius_squared <= 3.0_f64.powi(2), "{file}");
                let index = primitive["indices"].as_u64().unwrap() as usize;
                doc["accessors"][index]["count"].as_u64().unwrap() / 3
            })
            .sum::<u64>();
        assert_eq!(triangles, expected_tris, "{file}");
    }
}

#[test]
fn hearthling_shell_groom_has_independent_length_and_clump_channels() {
    let details = image::load_from_memory(include_bytes!(
        "../assets/creatures/hearthling/groom/ear-sss.png"
    ))
    .unwrap()
    .into_rgb8();
    assert_eq!(details.dimensions(), (2048, 2048));
    assert!(details.pixels().any(|p| p[1] > p[0]));
    assert!(details.pixels().any(|p| p[1] > 0 && p[2] != p[1]));
    assert!(details.pixels().any(|p| p[2] != details.get_pixel(0, 0)[2]));
}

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
            Err(alife_game_app::GameAppShellError::GpuRuntime(
                alife_game_app::GpuRuntimeError::Persistence(
                    alife_world::persistence::PersistenceError::Schema { expected, actual }
                )
            )) if expected == alife_world::persistence::P34_SAVE_FILE_SCHEMA
                && actual == "stale-derived-runtime"
        ));
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let (mut app, _) =
            alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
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
    let (mut app, summary) =
        alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.update();
    let save = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let mut query = app.world_mut().query::<(
        &ProductionCreatureAssemblyRoot,
        &Fvr04ProductionCreatureVisualMarker,
        &Visibility,
        &Transform,
    )>();
    let roots = query.iter(app.world()).collect::<Vec<_>>();
    assert_eq!(roots.len(), 30);
    assert_eq!(
        roots
            .iter()
            .map(|(r, _, _, _)| r.stable_id.raw())
            .collect::<BTreeSet<_>>()
            .len(),
        30
    );
    for (root, visual, visibility, pose) in roots {
        assert!(root.display_only);
        assert_eq!(*visibility, Visibility::Inherited);
        assert_eq!(root.stable_id, visual.stable_id);
        assert_eq!(root.organism_id, visual.organism_id);
        let object = save
            .world
            .objects
            .iter()
            .find(|o| o.id == root.stable_id)
            .unwrap();
        assert_eq!(
            (pose.translation.x, pose.translation.z),
            (object.position.x, object.position.z)
        );
        assert!(
            pose.translation.is_finite()
                && pose.scale.is_finite()
                && pose.scale.min_element() > 0.0
        );
    }
    let scene = app
        .world()
        .resource::<alife_game_app::Fvr04ProductionCreatureSceneResource>();
    assert_eq!(scene.visual_profile, "approved-hearthling-skinned-v2");
    assert_eq!(scene.creature_root_count, 30);
    assert_eq!(scene.creature_part_entity_count, 0);
    assert_eq!(scene.creature_join_cover_count, 0);
    assert!(scene.production_visuals_display_only);
}

#[test]
fn fvr03_voxel_app_spawns_real_persistent_chunks_by_default() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let (mut app, summary) =
        alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.update();

    let scene = app
        .world()
        .resource::<Fvr03ProductionVoxelSceneResource>()
        .clone();
    assert_eq!(scene.schema, FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA);
    assert_eq!(scene.snapshot_schema, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA);
    assert_eq!(
        scene.profile_id,
        ProductionFrontendProfileId::MinimumSettings30x30
    );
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
    if cfg!(feature = "vfx-hanabi") {
        assert_eq!(scene.production_vfx_marker_count, 0);
        assert!(scene.production_gpu_vfx_emitter_count > 0);
    } else {
        assert!(scene.production_vfx_marker_count > 0);
        assert!(scene.production_vfx_marker_count <= 32);
        assert_eq!(scene.production_gpu_vfx_emitter_count, 0);
    }

    for required in [
        Fvr03ProductionVoxelMaterialKind::SafeGrass,
        Fvr03ProductionVoxelMaterialKind::Water,
        Fvr03ProductionVoxelMaterialKind::Resource,
        Fvr03ProductionVoxelMaterialKind::Hazard,
        Fvr03ProductionVoxelMaterialKind::Decay,
    ] {
        assert!(
            scene.material_counts.contains_key(&required),
            "missing material {required:?}"
        );
    }

    let mut dressing_query = app.world_mut().query::<&Fvr07ProductionVisualDressing>();
    let dressing = dressing_query
        .iter(app.world())
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(dressing.len(), scene.production_dressing_count);
    assert!(dressing.iter().all(|entry| entry.display_only));
    let dressing_kinds = dressing
        .iter()
        .map(|entry| entry.kind)
        .collect::<BTreeSet<_>>();
    for required in [
        Fvr07ProductionDressingKind::LeafPatch,
        Fvr07ProductionDressingKind::MushroomCluster,
        Fvr07ProductionDressingKind::PebbleCluster,
        Fvr07ProductionDressingKind::NestMarker,
        Fvr07ProductionDressingKind::FoodResource,
    ] {
        assert!(
            dressing_kinds.contains(&required),
            "missing dressing {required:?}"
        );
    }

    let mut vfx_query = app.world_mut().query::<&Fvr07ProductionGpuVfxMarker>();
    let vfx = vfx_query.iter(app.world()).copied().collect::<Vec<_>>();
    assert_eq!(vfx.len(), scene.production_vfx_marker_count);
    assert!(vfx
        .iter()
        .all(|entry| entry.display_only && entry.budget_state == "conservative"));
    #[cfg(not(feature = "vfx-hanabi"))]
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
    assert!(
        batches.len()
            <= app
                .world()
                .resource::<Fvr11ProductionTerrainMaterialContract>()
                .material_count
    );
    assert_eq!(
        batches.iter().map(|batch| batch.tile_count).sum::<usize>(),
        scene.tile_mesh_count
    );
}

#[test]
fn fvr04_live_projection_preserves_identity_and_rejects_unregistered_newborns() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let (mut app, summary) =
        alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .settings
        .paused = true;
    app.update();
    let initial_roots = {
        let mut roots = app
            .world_mut()
            .query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        roots
            .iter(app.world())
            .map(|(r, t)| (r.stable_id, r.organism_id, t.translation))
            .collect::<Vec<_>>()
    };
    assert_eq!(initial_roots.len(), 30);
    let (stable_id, organism_id, initial_position) = initial_roots[0];
    let save = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let mut object = save
        .world
        .objects
        .iter()
        .find(|o| o.id == stable_id)
        .unwrap()
        .clone();
    object.position.x += 2.25;
    object.position.z += 1.25; // Current worlds preserve continuous X/Z ground coordinates.
    object.position.y += 3.5; // Height must never be mistaken for the ground Z axis.
    object.body_yaw = 0.7;
    object.head_yaw = -0.2;
    let expected = production_ground_position(object.position);
    let frame =
        LiveBrainPresentationFrame::try_new(Vec::new(), Tick::new(8), vec![object.clone().into()])
            .unwrap();
    app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
        frame,
    ));
    app.update();
    let projected = {
        let mut roots = app.world_mut().query::<(
            &ProductionCreatureAssemblyRoot,
            &Fvr04ProductionCreatureVisualMarker,
            &Transform,
        )>();
        let (root, visual, pose) = roots
            .iter(app.world())
            .find(|(r, _, _)| r.stable_id == stable_id)
            .unwrap();
        assert_eq!(root.organism_id, organism_id);
        assert_eq!(visual.organism_id, organism_id);
        assert_eq!(visual.body_yaw, object.body_yaw);
        assert_eq!(visual.head_yaw, object.head_yaw);
        assert_eq!((pose.translation.x, pose.translation.z), expected);
        assert_ne!(
            (pose.translation.x, pose.translation.z),
            (initial_position.x, initial_position.z)
        );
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
        app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
            frame.clone(),
        ));
        app.update();
        let mut roots = app
            .world_mut()
            .query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        assert_eq!(roots.iter(app.world()).count(), initial_roots.len());
        let roots = roots.iter(app.world()).collect::<Vec<_>>();
        assert_eq!(
            roots
                .iter()
                .map(|(r, _)| r.stable_id.raw())
                .collect::<BTreeSet<_>>()
                .len(),
            initial_roots.len()
        );
        assert!(!roots.iter().any(|(r, _)| r.stable_id == unregistered.id));
        let (root, pose) = roots
            .iter()
            .find(|(r, _)| r.stable_id == stable_id)
            .unwrap();
        assert_eq!(root.organism_id, organism_id);
        assert_eq!(pose.translation, projected);
    }
}

#[test]
#[cfg(feature = "gpu-runtime")]
fn curated_first_gpu_action_consumes_receipt_updates_registered_world_and_publishes_matching_live_frame(
) {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let (mut app, launch_summary) =
        alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .settings
        .paused = true;
    app.update();

    let evidence = alife_game_app::GpuLiveBrainRuntime::run_curated_first_gpu_action_for_test(
        &launch_summary.save_path,
    )
    .expect("production cutover test seam must return causal evidence");
    assert_eq!(evidence.residency_gate_rejections, 5);
    assert_eq!(evidence.receipt.ordered_residents.len(), 2);
    assert_eq!(evidence.gpu_selection_count, 1);
    assert_eq!(evidence.sealed_patch_count, 1);

    let stable_id = evidence.selected_world_entity_id;
    let initial_translation = {
        let mut roots = app.world_mut().query::<(
            &ProductionCreatureAssemblyRoot,
            &Fvr04ProductionCreatureVisualMarker,
            &Transform,
        )>();
        roots
            .iter(app.world())
            .find(|(root, visual, _)| {
                root.stable_id == stable_id && visual.organism_id == evidence.selected_organism_id
            })
            .map(|(_, _, transform)| transform.translation)
            .expect("receipt-bound creature must have a production root")
    };
    let post_action_object = evidence
        .post_action_world
        .object_snapshots()
        .into_iter()
        .find(|object| object.id == stable_id)
        .expect("registered world must publish the receipt-bound object");
    assert_eq!(
        post_action_object.organism_id,
        Some(evidence.selected_organism_id)
    );
    assert_eq!(
        evidence.summary.world_tick_after,
        evidence.post_action_world.tick()
    );
    assert_eq!(evidence.summary.organism_id, evidence.selected_organism_id);
    assert!(evidence.summary.patch_sealed);
    assert_eq!(evidence.summary.patch_sequence_id, Some(1));
    assert_eq!(
        evidence.receipt.ordered_residents[0].organism_id,
        evidence.selected_organism_id
    );
    assert_eq!(
        evidence.receipt.ordered_residents[0]
            .opaque_target_identity
            .raw(),
        stable_id.raw()
    );
    assert!(
        (post_action_object.position.x - evidence.pre_action_position.x).abs() > f32::EPSILON
            || (post_action_object.position.z - evidence.pre_action_position.z).abs()
                > f32::EPSILON,
        "registered world action must change the bound object"
    );

    let frame = LiveBrainPresentationFrame::from_authoritative_world(
        vec![evidence.summary.clone()],
        &evidence.post_action_world,
    )
    .expect("post-action world must publish as a paired live frame");
    app.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
        frame,
    ));
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .settings
        .paused = false;
    app.update();

    let current_object = app
        .world()
        .resource::<LiveBrainPresentationFrameResource>()
        .current
        .object(stable_id)
        .expect("current live frame must retain the receipt-bound stable ID");
    assert_eq!(current_object.position, post_action_object.position);
    let (expected_x, expected_z) = production_ground_position(current_object.position);
    let actual_translation = {
        let mut roots = app
            .world_mut()
            .query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        roots
            .iter(app.world())
            .find(|(root, _)| root.stable_id == stable_id)
            .map(|(_, transform)| transform.translation)
            .expect("stable-ID projection must keep the matching root")
    };
    assert!(
        (actual_translation.x - expected_x).abs() < f32::EPSILON
            && (actual_translation.y - initial_translation.y).abs() < f32::EPSILON
            && (actual_translation.z - expected_z).abs() < f32::EPSILON,
        "stable-ID projection must move the receipt-bound creature root"
    );

    let _ = launch_summary;
}

#[test]
fn fvr04_camera_follow_preserves_framing_after_continuous_live_projection() {
    let (_fixture, launch) = production_launch(ProductionFrontendProfileId::MinimumSettings30x30);
    let (mut app, summary) =
        alife_game_app::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .settings
        .paused = true;
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .settings
        .preferences
        .reduced_motion = true;
    app.update();
    let stable_id = app
        .world()
        .resource::<Fvr03ProductionVoxelSelectionResource>()
        .selected
        .unwrap()
        .stable_id
        .unwrap();
    {
        let mut follow = app
            .world_mut()
            .resource_mut::<Fvr04ProductionCreatureFollowResource>();
        follow.enabled = true;
        follow.target_stable_id = Some(stable_id);
    }
    app.update();
    let camera_pose = |app: &mut bevy::prelude::App| {
        let mut cameras = app
            .world_mut()
            .query::<(&Fvr03ProductionVoxelCamera, &Transform)>();
        *cameras.iter(app.world()).next().unwrap().1
    };
    let root_pose = |app: &mut bevy::prelude::App| {
        let mut roots = app
            .world_mut()
            .query::<(&ProductionCreatureAssemblyRoot, &Transform)>();
        roots
            .iter(app.world())
            .find(|(r, _)| r.stable_id == stable_id)
            .unwrap()
            .1
            .translation
    };
    let before_camera = camera_pose(&mut app);
    let before_root = root_pose(&mut app);
    let save = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let mut object = save
        .world
        .objects
        .iter()
        .find(|o| o.id == stable_id)
        .unwrap()
        .clone();
    object.position.x += 2.25;
    object.position.z += 1.25;
    let expected = production_ground_position(object.position);
    publish_position_fixture(&mut app, save, stable_id, Tick::new(8), object.position);
    app.update();
    let after_root = root_pose(&mut app);
    let after_camera = camera_pose(&mut app);
    assert_eq!((after_root.x, after_root.z), expected);
    assert!(
        ((after_camera.translation - before_camera.translation) - (after_root - before_root))
            .length()
            < 0.001
    );
    let focus = after_root + Vec3::Y * 0.70;
    assert!(
        (after_camera.rotation * Vec3::NEG_Z).dot((focus - after_camera.translation).normalize())
            > 0.99999
    );
    assert!(after_camera.rotation.dot(before_camera.rotation).abs() > 0.99999);
}

#[test]
fn hearthling_skin_primitives_preserve_authored_material_and_vertex_color_bindings() {
    let doc = shipping_hearthling();
    let primitives = doc["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(
        primitives
            .iter()
            .map(|p| p["material"].as_u64().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1, 2, 3, 4, 5])
    );
    for material in doc["materials"].as_array().unwrap() {
        assert!(material["name"]
            .as_str()
            .unwrap()
            .starts_with("Norn Panda |"));
        assert_eq!(
            material["pbrMetallicRoughness"]["metallicFactor"]
                .as_f64()
                .unwrap_or(1.0),
            0.0
        );
        let roughness = material["pbrMetallicRoughness"]["roughnessFactor"]
            .as_f64()
            .unwrap_or(1.0);
        assert!(roughness > 0.0 && roughness <= 1.0);
    }
    let materials = doc["materials"].as_array().unwrap();
    let by_name = |name: &str| {
        materials
            .iter()
            .find(|material| material["name"] == name)
            .unwrap()
    };
    let coat = by_name("Norn Panda | Furred skin");
    assert!(coat["pbrMetallicRoughness"]["baseColorTexture"]["index"].is_number());
    assert!(coat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"].is_number());
    assert!(coat["normalTexture"]["index"].is_number());
    let hairs = by_name("Norn Panda | Masked fur");
    assert_eq!(hairs["alphaMode"], "MASK");
    assert_eq!(hairs["alphaCutoff"], 0.5);
    assert_eq!(hairs["doubleSided"], true);
    assert!(primitives[4]["attributes"]["COLOR_0"].is_number());
    let iris = by_name("Norn Panda | Iris and sclera");
    assert!(
        iris["pbrMetallicRoughness"]["roughnessFactor"]
            .as_f64()
            .unwrap()
            < 0.12
    );
    let eyelids = &doc["meshes"][1]["primitives"][0];
    assert_eq!(eyelids["targets"].as_array().unwrap().len(), 2);
}
