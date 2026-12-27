use super::*;
use crate::{FoodVariety, LocomotionLimits, TerrainData, WorldTerrain};

const ACTOR: OrganismId = OrganismId(1);
const VISION: SensorProfile = SensorProfile::GroundedTerrainVisionV1;

fn actor(position: Vec3f) -> HeadlessScenarioBuilder {
    HeadlessScenarioBuilder::new(840_933).agent("observer", ACTOR, position)
}

fn holding_fruit(position: Vec3f) -> (HeadlessWorld, WorldEntityId) {
    let mut world = actor(position).build().unwrap();
    let grip = world.carry_grip(position, 0.0);
    let held = world.spawn_player_food(grip, FoodVariety::Sunberry).unwrap();
    let grab = HeadlessWorldCommand::structured(ACTOR, HeadlessActionIds::GRAB, ActionKind::Interact, Some(held), None)
        .unwrap();
    assert!(world.apply_command(&grab).unwrap().execution.succeeded);
    assert_eq!(world.entity(held).unwrap().carried_by, Some(ACTOR));
    (world, held)
}

#[track_caller]
fn assert_sight(world: &HeadlessWorld, id: WorldEntityId, expected: bool) {
    let observer = world.agent_for(ACTOR).unwrap();
    let target = world.entity(id).unwrap();
    let index = world.build_perception_batch_index().unwrap();
    let mut fallback = index.clone();
    fallback.max_opaque_reach = f32::INFINITY;
    for source in [None, Some(&index), Some(&fallback)] {
        let cache = world.build_observer_sight_cache(observer, source);
        assert_eq!(world.object_in_sight_indexed(observer, target, source), expected, "uncached {id:?}");
        assert_eq!(world.object_in_sight_with_cache(observer, target, source, &cache), expected, "cached {id:?}");
    }
    // Steering rechecks the same visual admission. Do not issue a movement command.
    let mut copy = world.clone();
    let batch = copy.begin_registered_motor_batch().unwrap();
    for cache in [None, Some(&batch.cache)] {
        assert_eq!(world.visible_motion_target_cached(ACTOR, id, cache).unwrap().is_some(), expected, "motor {id:?}");
    }
}

fn draft(world: &HeadlessWorld, profile: SensorProfile) -> PerceptionFrameDraft {
    let tick = world.tick();
    let home = HomeostaticSnapshot::baseline(tick);
    let serial = world.clone().perception_frame_draft(ACTOR, tick, profile, home).unwrap();
    let index = world.build_perception_batch_index().unwrap();
    let staged = world.perception_frame_draft_readonly(ACTOR, tick, profile, home, &index, None).unwrap();
    assert_eq!(world.clone().commit_staged_perception_draft(staged).0, serial);
    serial
}

fn assert_contact_actions(frame: &PerceptionFrameDraft, id: WorldEntityId) {
    const GROUNDED_CONTACT_LANE: usize = 18;
    for action in [HeadlessActionIds::EAT, HeadlessActionIds::GRAB] {
        let candidate = frame.candidates().iter().find(|c| c.action_id == action && c.target.entity == Some(id));
        assert_eq!(candidate.expect("visible contact lost its action").features.0[GROUNDED_CONTACT_LANE], 1.0);
    }
}

#[test]
fn three_overlapping_fruit_keep_their_exposed_surfaces_and_contact_actions() {
    // Reconstruct the opening sight rays in body coordinates from the measured
    // front distances and the two 0.57 m placements at +/-0.64 rad on a slope.
    let (mut world, held) = holding_fruit(Vec3f::ZERO);
    let (s, c) = 0.64_f32.sin_cos();
    let left = world.spawn_player_food(Vec3f::new(0.57 * c, 0.01743, 0.57 * s), FoodVariety::Sunberry).unwrap();
    let right = world.spawn_player_food(Vec3f::new(0.57 * c, -0.02047, -0.57 * s), FoodVariety::Sunberry).unwrap();
    let eye = Vec3f::new(0.0, VISION_EYE_HEIGHT, 0.0);
    let observer = world.agent_for(ACTOR).unwrap();
    for (id, front, competitor) in [(held, 0.4014, 0.4978), (left, 0.4282, 0.4639), (right, 0.4584, 0.4599)] {
        let target = world.entity(id).unwrap();
        let center = add(target.position, Vec3f::new(0.0, 0.25, 0.0));
        let range = distance(eye, center);
        let direction = normalize(subtract(center, eye));
        let hit = world.first_sight_hit(eye, direction, range, observer.id, Some(id)).unwrap();
        assert!((range - target.radius - front).abs() < 1e-4);
        assert!((hit - competitor).abs() < 1e-4);
        assert!(hit > range - target.radius && hit < range - target.radius * 0.25);
        assert_sight(&world, id, true);
    }
    for profile in [VISION, SensorProfile::GroundedTerrainObjectPortsV2, SensorProfile::GroundedTerrainMotionV3] {
        let frame = draft(&world, profile);
        assert_eq!(frame.grounded_object_slots().len(), 3);
        for id in [held, left, right] {
            assert_contact_actions(&frame, id);
        }
    }
}

#[test]
fn ordinary_tile_offer_and_grip_are_visible_before_applying_the_crowd_limit() {
    let (mut world, held) = holding_fruit(Vec3f::new(0.05, 0.0, 0.15));
    let loose = world.spawn_player_food(Vec3f::new(0.5, 0.0, 0.5), FoodVariety::Sunberry).unwrap();
    let before = draft(&world, VISION);
    for id in [held, loose] {
        assert_sight(&world, id, true);
        assert_contact_actions(&before, id);
    }
    // The normal cap and carried-contact reservation still apply after sight.
    for i in 0..MAX_VISIBLE_ENTITIES {
        let toy = world.spawn_toy(&format!("near-{i}"), Vec3f::new(0.05, 0.0, -0.1), false).unwrap();
        world.editor_set_optical_opacity(toy, 0.0).unwrap();
    }
    let crowded = draft(&world, VISION);
    assert_eq!(crowded.grounded_object_slots().len(), MAX_VISIBLE_ENTITIES);
    assert_contact_actions(&crowded, held);
    assert!(!crowded.candidates().iter().any(|c| c.target.entity == Some(loose)));
}

#[test]
fn grip_contact_cannot_reveal_a_hidden_target() {
    let (mut world, held) = holding_fruit(Vec3f::ZERO);
    let front = world.spawn_player_food(Vec3f::new(0.4, 0.0, 0.0), FoodVariety::Sunberry).unwrap();
    assert_sight(&world, held, false);
    assert_sight(&world, front, true);
    let frame = draft(&world, VISION);
    assert_eq!(frame.grounded_object_slots().len(), 1);
    assert_contact_actions(&frame, front);
    assert!(!frame.candidates().iter().any(|c| c.target.entity == Some(held)));
}

#[test]
fn round_occlusion_uses_first_entry_including_ties_and_grazing() {
    // Eye-level horizontal ray, target front at x=1.5. Neither toy is held.
    for (x, z, visible) in [
        (1.0, 0.0, false),   // foreground
        (1.999, 0.0, false), // overlapping but the competitor is still in front
        (1.0, 0.5, false),   // exact tangent in front
        (1.0, 0.501, true),  // just clear
        (2.0, 0.0, true),    // equal entries
        (2.0, 0.35, true),   // hit behind the exposed front
        (3.1, 0.0, true),    // entirely beyond the target
    ] {
        let mut world = actor(Vec3f::ZERO).build().unwrap();
        let target = world.spawn_toy("target", Vec3f::new(2.0, 0.75, 0.0), false).unwrap();
        world.spawn_toy("other", Vec3f::new(x, 0.75, z), false).unwrap();
        assert_sight(&world, target, visible);
    }
    // Nearer center, farther surface. Using center order would reverse both results.
    let mut world = actor(Vec3f::ZERO).build().unwrap();
    let small = world.spawn_toy("ball", Vec3f::new(1.9, 0.85, 0.0), true).unwrap();
    let large = world.spawn_toy("toy", Vec3f::new(2.0, 0.75, 0.0), false).unwrap();
    assert_sight(&world, small, false);
    assert_sight(&world, large, true);
}

#[test]
fn overlap_does_not_mask_a_barrier_between_surface_and_sample() {
    // Ray hits the target at 1.5 and the overlapping toy at 1.643. Every
    // barrier below is farther than both hits but before the 1.875 cutoff.
    let setup = |builder: HeadlessScenarioBuilder| {
        let mut world = builder.build().unwrap();
        let target = world.spawn_toy("target", Vec3f::new(2.0, 0.75, 0.0), false).unwrap();
        world.spawn_toy("other", Vec3f::new(2.0, 0.75, 0.35), false).unwrap();
        (world, target)
    };
    let (world, target) = setup(actor(Vec3f::ZERO).obstacle("post", Vec3f::new(1.85, 0.95, 0.0), 0.1));
    assert_sight(&world, target, false);
    let (world, target) = setup(actor(Vec3f::ZERO).pressure_plate("plate", Vec3f::new(2.0, 1.0, 0.0), 0.25));
    assert_sight(&world, target, false);
    for (peak, obstacles) in [(1.35, vec![]), (0.0, vec![[1.75, -0.1, 1.8, 0.1, 0.0, 2.0]])] {
        let (mut world, target) = setup(actor(Vec3f::ZERO));
        let data = TerrainData {
            width: 5,
            depth: 3,
            origin_x: -1.0,
            origin_z: -1.0,
            spacing: 1.0,
            heights: [0.0, 0.0, 0.0, peak, 0.0].repeat(3),
            obstacles,
            water_level: None,
        };
        world.terrain = Some(WorldTerrain::new(data, LocomotionLimits::default()).unwrap());
        assert_sight(&world, target, false);
        assert!(!draft(&world, VISION).candidates().iter().any(|c| c.target.entity == Some(target)));
    }
}

#[test]
fn overlapping_flat_and_transparent_targets_keep_sample_point_visibility() {
    let mut world = actor(Vec3f::ZERO).pressure_plate("plate", Vec3f::new(2.0, 0.95, 0.0), 0.5).build().unwrap();
    let plate = world.entity_id("plate").unwrap();
    world.spawn_toy("other", Vec3f::new(2.0, 0.75, 0.35), false).unwrap();
    assert_sight(&world, plate, false);
    world.editor_remove_object(plate).unwrap();
    let glass = world.spawn_toy("glass", Vec3f::new(2.0, 0.75, 0.0), false).unwrap();
    world.editor_set_optical_opacity(glass, 0.0).unwrap();
    assert_sight(&world, glass, false);
}

#[test]
fn peers_remain_non_occluding_and_sight_still_requires_gaze_and_range() {
    let mut world = actor(Vec3f::ZERO).agent("peer", OrganismId(2), Vec3f::new(2.0, 0.625, 0.0)).build().unwrap();
    let other = world.spawn_toy("other", Vec3f::new(2.0, 0.75, 0.35), false).unwrap();
    assert_sight(&world, world.entity_id("peer").unwrap(), false);
    assert_sight(&world, other, true);
    let rear = world.spawn_player_food(Vec3f::new(-0.5, 0.0, 0.0), FoodVariety::Sunberry).unwrap();
    assert_sight(&world, rear, false);
    let hidden = world.spawn_toy("far", Vec3f::new(0.0, 0.0, HEADLESS_VISION_RADIUS + 0.01), false).unwrap();
    let terrain = draft(&world, VISION);
    assert_eq!(terrain.grounded_object_slots().len(), 1);
    assert!(!terrain.candidates().iter().any(|c| [Some(rear), Some(hidden)].contains(&c.target.entity)));
    assert_eq!(draft(&world, SensorProfile::GroundedObjectSlotsV1).grounded_object_slots().len(), 3);
}
