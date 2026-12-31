use alife_core::{ActionKind, ActionTarget, OrganismId, PhysicalContactKind, Vec3f};
use alife_world::{HeadlessScenarioBuilder, LocomotionLimits, TerrainData, WorldTerrain};

use crate::fx;

fn flat(width: usize, depth: usize, spacing: f32) -> TerrainData {
    TerrainData {
        width,
        depth,
        origin_x: 0.0,
        origin_z: 0.0,
        spacing,
        heights: vec![1.0; width * depth],
        obstacles: vec![],
        water_level: None,
    }
}

#[test]
fn water_and_slope_barriers_are_independently_swept_in_both_directions() {
    for water_only in [false, true] {
        let mut data = flat(31, 2, 0.01);
        data.heights[5] = -1.0;
        data.heights[36] = -1.0;
        let mut limits = LocomotionLimits::default();
        if water_only {
            data.water_level = Some(0.0);
            limits.max_slope = f32::MAX;
        }
        let terrain = WorldTerrain::new(data, limits).unwrap();
        let (a, b) = (Vec3f::new(0.0, 1.0, 0.005), Vec3f::new(0.28, 1.0, 0.005));
        assert!(terrain.walkable(a.x, a.z) && terrain.walkable(b.x, b.z));
        assert!(terrain.resolve_move(a, b).is_none() && terrain.resolve_move(b, a).is_none());
    }
}

#[test]
fn sweep_rejects_excessive_traversal_and_malformed_surface_without_scanning_map() {
    let terrain = WorldTerrain::new(flat(100_001, 2, 0.001), Default::default()).unwrap();
    assert!(terrain.resolve_move(Vec3f::new(0.0, 1.0, 0.0), Vec3f::new(0.01, 1.0, 0.0)).is_some());
    assert!(terrain.resolve_move(Vec3f::new(0.0, 1.0, 0.0), Vec3f::new(64.0, 1.0, 0.0)).is_none());
    let original = WorldTerrain::new(flat(2, 2, 1.0), Default::default()).unwrap();
    let (a, b) = (Vec3f::new(0.0, 1.0, 0.0), Vec3f::new(0.5, 1.0, 0.5));
    for field in 0..8 {
        let mut m = original.surface().as_ref().clone();
        match field {
            0 => m.width = 0,
            1 => m.depth = usize::MAX,
            2 => m.spacing = f32::NAN,
            3 => m.spacing = 0.0,
            4 => m.origin_x = f32::NAN,
            5 => m.origin_z = f32::INFINITY,
            6 => m.origin_x = 1e20,
            _ => m.origin_z = 1e20,
        }
        let origin = Vec3f::new(m.origin_x, 1.0, m.origin_z);
        assert!(m.resolve_move(a, b).is_none() && m.resolve_move(origin, origin).is_none());
    }
    for invalid in [f32::NAN, f32::INFINITY, -1.0, 65.0] {
        assert!(original.resolve_move(a, Vec3f::new(invalid, 1.0, 0.0)).is_none());
    }
}

#[test]
fn authoritative_world_blocks_the_strip_without_displacing_the_creature() {
    let mut data = flat(31, 2, 0.01);
    data.heights[5] = -1.0;
    data.heights[36] = -1.0;
    data.water_level = Some(0.0);
    let mut world = HeadlessScenarioBuilder::new(17).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
    world
        .enable_terrain_for_new_game(WorldTerrain::new(data, Default::default()).unwrap(), Vec3f::new(0.0, 1.0, 0.005))
        .unwrap();
    let id = world.entity_id("walker").unwrap();
    let start = world.entity(id).unwrap().position;
    let cmd = fx::cmd(
        OrganismId(1),
        ActionKind::Move.canonical_id(),
        ActionKind::Move,
        ActionTarget::new(None, Some(Vec3f::new(0.28, 1.0, 0.005))),
        1.0,
    );
    let res = world.apply_command(&cmd).unwrap();
    assert!(
        !res.execution.succeeded
            && res.execution.physical.contact == PhysicalContactKind::Blocked
            && res.execution.physical.displacement == Vec3f::ZERO
    );
    assert_eq!(world.entity(id).unwrap().position, start);
}
