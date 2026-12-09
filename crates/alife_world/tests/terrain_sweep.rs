use alife_core::Vec3f;
use alife_world::{LocomotionLimits, TerrainData, WorldTerrain};

fn surface(data: TerrainData, limits: LocomotionLimits) -> WorldTerrain {
    WorldTerrain::new(data, limits).unwrap()
}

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
        let terrain = surface(data, limits);
        let a = Vec3f::new(0.0, 1.0, 0.005);
        let b = Vec3f::new(0.28, 1.0, 0.005);
        assert!(terrain.walkable(a.x, a.z) && terrain.walkable(b.x, b.z));
        assert!(terrain.resolve_move(a, b).is_none());
        assert!(terrain.resolve_move(b, a).is_none());
    }
}

#[test]
fn sweep_rejects_excessive_traversal_and_malformed_surface_without_scanning_map() {
    let terrain = surface(flat(100_001, 2, 0.001), Default::default());
    // A short move on a large map only visits the local triangles.
    assert!(terrain
        .resolve_move(Vec3f::new(0.0, 1.0, 0.0), Vec3f::new(0.01, 1.0, 0.0))
        .is_some());
    // The work budget fails closed instead of skipping the remaining triangles.
    assert!(terrain
        .resolve_move(Vec3f::new(0.0, 1.0, 0.0), Vec3f::new(64.0, 1.0, 0.0))
        .is_none());
    let original = surface(flat(2, 2, 1.0), Default::default());
    let a = Vec3f::new(0.0, 1.0, 0.0);
    let b = Vec3f::new(0.5, 1.0, 0.5);
    for field in 0..8 {
        let mut malformed = original.surface().as_ref().clone();
        match field {
            0 => malformed.width = 0,
            1 => malformed.depth = usize::MAX,
            2 => malformed.spacing = f32::NAN,
            3 => malformed.spacing = 0.0,
            4 => malformed.origin_x = f32::NAN,
            5 => malformed.origin_z = f32::INFINITY,
            6 => malformed.origin_x = 1e20,
            _ => malformed.origin_z = 1e20,
        }
        assert!(malformed.resolve_move(a, b).is_none());
        let origin = Vec3f::new(malformed.origin_x, 1.0, malformed.origin_z);
        assert!(malformed.resolve_move(origin, origin).is_none());
    }
    for invalid in [f32::NAN, f32::INFINITY, -1.0, 65.0] {
        assert!(original
            .resolve_move(a, Vec3f::new(invalid, 1.0, 0.0))
            .is_none());
    }
}

#[test]
fn authoritative_world_blocks_the_strip_without_displacing_the_creature() {
    use alife_core::{
        ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity, OrganismId,
        PhysicalContactKind,
    };
    use alife_world::HeadlessScenarioBuilder;
    let mut data = flat(31, 2, 0.01);
    data.heights[5] = -1.0;
    data.heights[36] = -1.0;
    data.water_level = Some(0.0);
    let mut world = HeadlessScenarioBuilder::new(17)
        .agent("walker", OrganismId(1), Vec3f::ZERO)
        .build()
        .unwrap();
    world
        .enable_terrain_for_new_game(
            surface(data, Default::default()),
            Vec3f::new(0.0, 1.0, 0.005),
        )
        .unwrap();
    let id = world.entity_id("walker").unwrap();
    let start = world.entity(id).unwrap().position;
    let command = ActionCommand::structured(
        OrganismId(1),
        ActionKind::Move.canonical_id(),
        ActionKind::Move,
        ActionTarget::new(None, Some(Vec3f::new(0.28, 1.0, 0.005))),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.9).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let result = world.apply_command(&command).unwrap();
    assert!(!result.execution.succeeded);
    assert_eq!(
        result.execution.physical.contact,
        PhysicalContactKind::Blocked
    );
    assert_eq!(result.execution.physical.displacement, Vec3f::ZERO);
    assert_eq!(world.entity(id).unwrap().position, start);
}
