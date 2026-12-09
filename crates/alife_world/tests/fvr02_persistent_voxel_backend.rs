use alife_core::{Vec3f, WorldEntityId};
use alife_world::{
    CreatureWorldAnchor, PersistentVoxelProfileId, PersistentVoxelWorldBackend, VoxelBiomeId,
    VoxelChunkCoord, VoxelTerrainMaterialId, VoxelTileCoord, VoxelTileEdit,
    FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA,
};

fn anchor(id: u64, x: f32, z: f32) -> CreatureWorldAnchor {
    CreatureWorldAnchor::new(WorldEntityId(id), Vec3f::new(x, 0.0, z)).unwrap()
}

#[test]
fn fvr02_persistent_chunks_roundtrip_saved_edits_and_materialized_metadata() {
    let anchors = [anchor(1, 0.0, 0.0), anchor(6, 34.0, -18.0)];
    let mut backend =
        PersistentVoxelWorldBackend::new(4242, PersistentVoxelProfileId::MinimumSettings30x30)
            .unwrap();

    let initial = backend.snapshot_for_anchors(&anchors).unwrap();
    assert_eq!(initial.schema, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA);
    assert_eq!(
        initial.profile_id,
        PersistentVoxelProfileId::MinimumSettings30x30
    );
    assert!(!initial.visible_chunks.is_empty());
    assert!(initial.visible_chunks.len() <= initial.profile_budget.active_chunk_cap as usize);
    assert_eq!(initial.creatures.len(), anchors.len());
    assert!(initial
        .resources_and_hazards
        .iter()
        .any(|entry| entry.is_resource()));
    assert!(initial
        .resources_and_hazards
        .iter()
        .any(|entry| entry.is_hazard()));

    let edit = VoxelTileEdit {
        tile: VoxelTileCoord::new(2, -3),
        material: VoxelTerrainMaterialId::CultivatedResource,
        biome: VoxelBiomeId::ResourceGrove,
        elevation_delta: 2,
        resource_bias_override: Some(0.95),
        hazard_pressure_override: Some(0.0),
        author_stable_id: Some(WorldEntityId(1)),
        reason: "fvr02-test-cultivated-resource".to_string(),
    };
    let edited_chunk = VoxelChunkCoord::for_tile(initial.profile_budget.chunk_tile_size, edit.tile);
    backend.apply_tile_edit(edit.clone()).unwrap();
    let edited_signature = backend.chunk_signature(edited_chunk).unwrap();

    let save_state = backend.to_save_state().unwrap();
    assert_eq!(save_state.schema, FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA);
    assert_eq!(save_state.world_seed, 4242);
    assert_eq!(save_state.saved_edits, vec![edit.clone()]);
    assert!(save_state.generator.output_digest.0.starts_with("fnv1a64:"));
    assert!(save_state
        .materialized_chunks
        .iter()
        .any(|chunk| chunk.coord == edited_chunk && chunk.saved_edit_count == 1));
    assert!(
        save_state.materialized_chunk_count <= save_state.profile_budget.active_chunk_cap as usize
    );

    let json = serde_json::to_string_pretty(&save_state).unwrap();
    let restored_state = serde_json::from_str(&json).unwrap();
    let restored = PersistentVoxelWorldBackend::from_save_state(restored_state).unwrap();
    let restored_snapshot = restored.snapshot_for_anchors(&anchors).unwrap();
    assert_eq!(
        restored.chunk_signature(edited_chunk).unwrap(),
        edited_signature
    );
    assert!(restored_snapshot
        .dirty_regions
        .iter()
        .any(|region| region.chunk == edited_chunk));
    assert_eq!(
        restored_snapshot.lookup_tile(edit.tile).unwrap().tile,
        Some(edit.tile)
    );
}

#[test]
fn fvr02_rejects_tampered_profile_budget_and_generator_identity() {
    let backend =
        PersistentVoxelWorldBackend::new(4242, PersistentVoxelProfileId::MinimumSettings30x30)
            .unwrap();
    let state = backend.to_save_state().unwrap();

    let mut budget_tamper = state.clone();
    budget_tamper.profile_budget.chunk_tile_size = 0;
    assert!(PersistentVoxelWorldBackend::from_save_state(budget_tamper).is_err());

    let mut generator_tamper = state;
    generator_tamper.generator.output_digest =
        alife_world::PortableAssetDigest("fnv1a64:0000000000000001".to_string());
    assert!(PersistentVoxelWorldBackend::from_save_state(generator_tamper).is_err());
}
