//! CPU/ECS regressions for shared initial, restored, and newborn Hearthling presentation paths.
use super::*;
use alife_core::BrainScaleTier;
use alife_world::{AssetManifest, RuntimeConfig};

#[test]
fn new_game_restored_save_and_newborn_use_asset_free_hearthling_roots() {
    let mut config = RuntimeConfig::deterministic_default(240_824, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    let asset_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let staged = crate::stage_phase3_new_game(crate::CanonicalNewGameLaunchRequest {
        world_seed: 240_824,
        population: 2,
        disable_age_death: false,
        save_path: std::env::temp_dir().join("alife-hearthling-retirement-save.json"),
        asset_root: asset_root.clone(),
        config,
        assets: AssetManifest::empty(),
    })
    .unwrap();

    // Save/restore round-trip without asset server or retired packs
    let save_path = std::env::temp_dir().join(format!("alife-hearthling-restored-{}.json", std::process::id()));
    std::fs::write(&save_path, serde_json::to_vec(&staged.save).unwrap()).unwrap();
    let restored = PortableSaveFile::from_json_file(&save_path).unwrap();
    std::fs::remove_file(save_path).unwrap();
    let load = |save: &PortableSaveFile| {
        load_fvr04_runtime_state_from_save(save, &asset_root, ProductionFrontendProfileId::MinSpecComfort1080p, 2)
            .unwrap()
            .creatures
    };
    let (expected, loaded) = (load(&staged.save), load(&restored));
    let ctx = |p| Fvr04CreatureSpawnContext { settings: Fvr04ProductionCreatureRendererSettings::for_profile(p, 2) };
    let mut world = World::new();
    world.insert_resource(BevyEntityMap::default());
    let batch =
        prepare_fvr04_creature_batch(&loaded, &BTreeMap::new(), &ctx(ProductionFrontendProfileId::MinSpecComfort1080p))
            .unwrap();
    for (p, e) in batch.creatures.iter().zip(&expected) {
        assert_eq!(p.record.visual.appearance, e.visual.appearance);
        assert_eq!(p.root_visual.local_bounds, hearthling::LOCAL_BOUNDS);
        assert_eq!(p.root_transform.scale, hearthling::scale(e.visual.appearance));
        assert!(p.root_transform.rotation == Quat::IDENTITY && (p.root_transform.translation.y - 0.48).abs() < 1e-5);
    }
    let scene = spawn_fvr04_prepared_creature_batch(&mut world, batch);
    assert!(
        scene.creature_root_count == 2
            && scene.creature_part_entity_count == 0
            && scene.visual_profile == "approved-hearthling-skinned-v2"
    );
    for r in &loaded {
        let root = world.resource::<BevyEntityMap>().bevy_entity(r.visual.stable_id).unwrap();
        assert_eq!(world.get::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id, r.visual.organism_id);
    }

    // Live newborn incremental append path
    let frame = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &staged.world).unwrap();
    let mut newborns: Vec<_> = frame
        .objects()
        .filter(|o| o.kind == WorldObjectKind::Agent)
        .map(|o| {
            let tile = VoxelTileCoord::new(o.position.x.floor() as i32, o.position.z.floor() as i32);
            let appearance =
                staged.save.creatures.iter().find(|c| Some(c.organism_id) == o.organism_id).unwrap().appearance;
            fvr04_live_creature_visual_record(&frame, appearance, o, tile, VoxelChunkCoord::for_tile(16, tile)).unwrap()
        })
        .collect();
    newborns.sort_by_key(|r| r.visual.stable_id.raw());
    assert_eq!(newborns.len(), 2);
    let mut world2 = World::new();
    world2.insert_resource(BevyEntityMap::default());
    let bal = ctx(ProductionFrontendProfileId::Balanced1080p);
    let first = prepare_fvr04_creature_batch(&newborns[..1], &BTreeMap::new(), &bal).unwrap();
    let mut scene2 = spawn_fvr04_prepared_creature_batch(&mut world2, first);
    let first_root = world2.resource::<BevyEntityMap>().bevy_entity(newborns[0].visual.stable_id).unwrap();
    let first_tf = *world2.get::<Transform>(first_root).unwrap();
    let added = prepare_fvr04_creature_batch(&newborns[1..], &BTreeMap::new(), &bal).unwrap();
    let added = spawn_fvr04_prepared_creature_batch(&mut world2, added);
    append_fvr04_creature_scene_resource(&mut scene2, added);
    assert!(
        scene2.rendered_creature_count == 2 && scene2.stable_lookup_by_raw_id[&newborns[1].visual.stable_id.raw()] == 1
    );
    assert_eq!(*world2.get::<Transform>(first_root).unwrap(), first_tf);
    let child_root = world2.resource::<BevyEntityMap>().bevy_entity(newborns[1].visual.stable_id).unwrap();
    let marker = world2.get::<Fvr04ProductionCreatureVisualMarker>(child_root).unwrap();
    assert!(
        marker.base_scale == hearthling::scale(newborns[1].visual.appearance)
            && marker.local_bounds == hearthling::LOCAL_BOUNDS
    );
}
