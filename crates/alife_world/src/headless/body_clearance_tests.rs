use super::*;

const ORGANISM: OrganismId = OrganismId(1);

fn world(radius: f32, body: Option<f32>, center: Vec3f) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(701)
        .agent("body", ORGANISM, Vec3f::ZERO)
        .obstacle("solid", center, radius)
        .build()
        .unwrap();
    if let Some(body_radius) = body {
        world.terrain = Some(
            crate::WorldTerrain::new(
                crate::TerrainData {
                    width: 3,
                    depth: 3,
                    origin_x: -10.0,
                    origin_z: -10.0,
                    spacing: 10.0,
                    heights: vec![0.0; 9],
                    obstacles: vec![],
                    water_level: None,
                },
                crate::LocomotionLimits {
                    body_radius,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
    }
    world
}

fn step() -> ActionCommand {
    HeadlessWorldCommand::structured(
        ORGANISM,
        HeadlessActionIds::STEP_FORWARD,
        ActionKind::Move,
        None,
        None,
    )
    .unwrap()
}

#[test]
fn authored_radius_and_body_limits_define_closed_swept_sphere() {
    for radius in [0.25_f32, 0.75, 1.25] {
        for body in [0.0_f32, 0.2, 0.5, 0.8] {
            let effective = radius + body;
            for clearance in [effective.next_down(), effective, effective.next_up()] {
                let world = world(radius, Some(body), Vec3f::new(1.0, clearance, 0.0));
                assert_eq!(
                    world
                        .first_motion_blocker(Vec3f::ZERO, Vec3f::new(2.0, 0.0, 0.0))
                        .is_some(),
                    clearance <= effective,
                    "radius {radius}, body {body}, clearance {clearance}"
                );
            }
        }
    }
}

#[test]
fn expanded_sphere_preserves_three_dimensional_sloping_trajectories() {
    let start = Vec3f::new(-1.0, -1.0, 0.0);
    let end = Vec3f::new(1.0, 1.0, 0.0);
    for z in [0.75_f32.next_down(), 0.75, 0.75_f32.next_up()] {
        let world = world(0.25, Some(0.5), Vec3f::new(0.0, 0.0, z));
        assert_eq!(world.first_motion_blocker(start, end).is_some(), z <= 0.75);
    }
    let low = world(0.25, Some(0.0), Vec3f::new(0.5, 0.6, 0.0));
    let wide = world(0.25, Some(0.5), Vec3f::new(0.5, 0.6, 0.0));
    assert!(low
        .first_motion_blocker(Vec3f::ZERO, Vec3f::new(1.0, 0.0, 0.0))
        .is_none());
    assert!(wide
        .first_motion_blocker(Vec3f::ZERO, Vec3f::new(1.0, 0.0, 0.0))
        .is_some());
}

#[test]
fn carrying_still_checks_body_and_unchanged_grip_sweep() {
    for (body, center, body_blocked) in [
        (0.8, Vec3f::new(0.5, 0.0, 1.0), true),
        (0.0, Vec3f::new(0.9, 0.0, 0.0), false),
    ] {
        let mut world = world(0.35, Some(body), Vec3f::new(8.0, 0.0, 8.0));
        let food = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "held".into(),
                kind: WorldObjectKind::Food,
                organism_id: None,
                position: Vec3f::new(-0.6, 0.0, 0.0),
                nutrition: 0.6,
                hazard_pain: 0.0,
                radius: 0.1,
                token_id: None,
            })
            .unwrap();
        let grab = HeadlessWorldCommand::structured(
            ORGANISM,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(food),
            None,
        )
        .unwrap();
        assert!(world.apply_command(&grab).unwrap().execution.succeeded);
        let solid = world.entity_id("solid").unwrap();
        world.editor_move_object(solid, center).unwrap();
        let before = world.object_snapshots();
        assert_eq!(
            world
                .first_motion_blocker(Vec3f::ZERO, Vec3f::new(MOVE_STEP, 0.0, 0.0))
                .is_some(),
            body_blocked
        );
        let result = world.apply_command(&step()).unwrap();
        assert!(!result.execution.succeeded);
        assert_eq!(
            result.execution.physical.target_entity,
            body_blocked.then_some(solid)
        );
        for previous in before {
            let current = world.entity(previous.id).unwrap();
            assert_eq!(previous.position, current.position);
            assert_eq!(previous.body_yaw, current.body_yaw);
            assert_eq!(previous.carried_by, current.carried_by);
        }
    }
}

#[test]
fn compatibility_agent_drop_cannot_create_expanded_overlap_but_items_keep_legacy_rule() {
    for terrain in [None, Some(0.2)] {
        let mut actor_world = world(0.75, terrain, Vec3f::new(2.0, 0.0, 0.0));
        let actor = actor_world.agent_entity_id(ORGANISM).unwrap();
        actor_world.begin_player_hold(actor).unwrap();
        let before = actor_world.canonical_signature_digest().unwrap();
        assert!(actor_world
            .move_player_hold(Vec3f::new(1.15, 0.0, 0.0))
            .is_err());
        assert_eq!(before, actor_world.canonical_signature_digest().unwrap());
        let mut item_world = world(0.75, terrain, Vec3f::new(2.0, 0.0, 0.0));
        let item = item_world.spawn_toy("item", Vec3f::ZERO, true).unwrap();
        item_world.begin_player_hold(item).unwrap();
        item_world
            .move_player_hold(Vec3f::new(1.15, 0.0, 0.0))
            .unwrap();
        item_world.release_player_hold().unwrap();
    }
}

#[test]
fn compatibility_escape_is_monotonic_with_explicit_boundary_rules() {
    let r = 0.75_f32;
    for x in [0.0, r.next_down(), r, r.next_up()] {
        let start = Vec3f::new(x, 0.0, 0.0);
        let fixture = world(0.25, Some(0.5), Vec3f::ZERO);
        assert_eq!(fixture.first_motion_blocker(start, start).is_some(), x <= r);
        assert!(fixture
            .first_motion_blocker(start, Vec3f::new(x + 0.1, 0.0, 0.0))
            .is_none());
        assert_eq!(
            fixture
                .first_motion_blocker(start, Vec3f::new(x, 0.1, 0.0))
                .is_some(),
            x == r
        );
        if x > 0.0 {
            assert!(fixture.first_motion_blocker(start, Vec3f::ZERO).is_some());
            // A farther endpoint on the other side is not an escape.
            assert!(fixture
                .first_motion_blocker(start, Vec3f::new(-2.0, 0.0, 0.0))
                .is_some());
        }
    }
    let elevated = world(0.75, None, Vec3f::new(0.0, 2.0, 0.0));
    assert!(elevated
        .first_motion_blocker(Vec3f::new(0.0, 2.85, 0.0), Vec3f::new(0.1, 2.9, 0.0))
        .is_none());
    assert!(elevated
        .first_motion_blocker(Vec3f::new(0.0, 2.85, 0.0), Vec3f::new(2.0, 2.8, 0.0))
        .is_some());
}

#[test]
fn compatibility_escape_still_checks_every_other_obstacle() {
    let mut world = world(0.75, None, Vec3f::new(-0.85, 0.0, 0.0));
    let other = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "other".into(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position: Vec3f::new(0.3, 0.0, 0.0),
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.1,
            token_id: None,
        })
        .unwrap();
    assert_eq!(
        world.first_motion_blocker(Vec3f::ZERO, Vec3f::new(1.0, 0.0, 0.0)),
        Some(other)
    );
    world
        .editor_move_object(other, Vec3f::new(0.2, 0.0, 0.0))
        .unwrap();
    assert_eq!(
        world.first_motion_blocker(Vec3f::ZERO, Vec3f::new(0.1, 0.0, 0.0)),
        Some(other)
    );
    // Orthogonal displacement strictly improves both existing overlaps.
    assert!(world
        .first_motion_blocker(Vec3f::ZERO, Vec3f::new(0.0, 0.1, 0.0))
        .is_none());
}
