use alife_core::{ActionKind, ActionTarget, MotorChannel, OrganismId, PhysicalContactKind, Vec3f};
use alife_world::{HeadlessActionIds, HeadlessScenarioBuilder};

use crate::fx;

#[test]
fn blocked_step_reports_the_first_rock_surface_independently_of_spawn_order() {
    for reverse in [false, true] {
        let mut rocks = [("far", 1.02), ("near", 0.97)];
        if reverse {
            rocks.reverse();
        }
        let mut builder = HeadlessScenarioBuilder::new(4242).agent("creature", OrganismId(1), Vec3f::ZERO);
        for (name, x) in rocks {
            builder = builder.obstacle(name, Vec3f::new(x, 0.0, 0.0), 0.75);
        }
        let mut world = builder.build().unwrap();
        let before = ["creature", "near", "far"].map(|l| world.entity(world.entity_id(l).unwrap()).unwrap().clone());
        let step_cmd =
            fx::cmd(OrganismId(1), HeadlessActionIds::STEP_FORWARD, ActionKind::Move, ActionTarget::NONE, 1.0);
        let result = world.apply_command(&step_cmd).unwrap();
        let near = world.entity_id("near").unwrap();
        assert_eq!(
            (result.execution.physical.contact, result.execution.physical.target_entity),
            (PhysicalContactKind::Blocked, Some(near))
        );
        assert_eq!(result.touched_entities, vec![near]);
        assert_eq!(
            world.sensory_report(OrganismId(1), world.tick()).unwrap().touched_entities,
            result.touched_entities
        );
        assert_eq!(world.entity(world.entity_id("creature").unwrap()).unwrap().position, Vec3f::ZERO);
        for object in before {
            assert_eq!(world.entity(object.id), Some(&object));
        }
    }
}

#[test]
fn local_steering_avoids_obvious_pond_cliff_and_uphill_box_within_fov() {
    let (w, d, origin, spacing) = (41usize, 41usize, -2.0_f32, 0.1_f32);
    let grid = |f: fn(f32, f32) -> f32| -> Vec<f32> {
        (0..d).flat_map(|j| (0..w).map(move |i| f(origin + i as f32 * spacing, origin + j as f32 * spacing))).collect()
    };

    // 1. Pond directly ahead with asymmetric cove on -Z and open shore on +Z.
    let pond_h = grid(|x, z| {
        if ((0.05..=1.2).contains(&x) && (-0.8..=0.25).contains(&z)) || ((-0.3..=0.05).contains(&x) && z <= -0.25) {
            -1.5
        } else {
            0.5
        }
    });
    let mut pond = HeadlessScenarioBuilder::new(4253)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("food", Vec3f::new(1.8, 0.5, 0.0), 0.5)
        .build()
        .unwrap();
    pond.enable_terrain_for_new_game(
        fx::terrain_with([w, d], [origin, origin], spacing, pond_h, vec![], Some(0.0)),
        Vec3f::ZERO,
    )
    .unwrap();
    let (pond_body, pond_food) = (pond.entity_id("creature").unwrap(), pond.entity_id("food").unwrap());
    let pond_cmd = fx::cmd(
        OrganismId(1),
        HeadlessActionIds::APPROACH,
        ActionKind::Move,
        ActionTarget::new(Some(pond_food), None),
        1.0,
    );
    for _ in 0..8 {
        assert!(pond.apply_command(&pond_cmd).unwrap().execution.succeeded);
        pond.advance_tick();
    }
    assert!(pond.entity(pond_body).unwrap().position.z > 0.15);

    // 2. Steep uphill barrier ahead + 3. Walkable uphill slope with elevated obstacle box.
    for (seed, food_pos, heights, obstacles) in [
        (4254, Vec3f::new(1.5, 2.2, 0.0), grid(|x, _| if x > 0.05 { (x - 0.05) * 1.5 } else { 0.0 }), vec![]),
        (4255, Vec3f::new(1.6, 0.8, 0.0), grid(|x, _| x * 0.5), vec![[0.25, -0.15, 0.45, 0.15, 0.12, 0.30]]),
    ] {
        let mut world = HeadlessScenarioBuilder::new(seed)
            .agent("creature", OrganismId(1), Vec3f::ZERO)
            .food("food", food_pos, 0.5)
            .build()
            .unwrap();
        world
            .enable_terrain_for_new_game(
                fx::terrain_with([w, d], [origin, origin], spacing, heights, obstacles, None),
                Vec3f::ZERO,
            )
            .unwrap();
        let food = world.entity_id("food").unwrap();
        let cmd = fx::cmd(
            OrganismId(1),
            HeadlessActionIds::APPROACH,
            ActionKind::Move,
            ActionTarget::new(Some(food), None),
            1.0,
        );
        assert!(world.apply_command(&cmd).unwrap().execution.succeeded);
    }
}

#[test]
fn deliberate_flee_from_hazard_ahead_retreats_physically_before_leaving_fov() {
    for bearing_deg in [0.0_f32, 15.0] {
        let a = bearing_deg.to_radians();
        let mut world = HeadlessScenarioBuilder::new(4256)
            .agent("creature", OrganismId(1), Vec3f::ZERO)
            .hazard("hazard", Vec3f::new(1.5 * a.cos(), 0.0, 1.5 * a.sin()), 0.5)
            .build()
            .unwrap();
        let hazard = world.entity_id("hazard").unwrap();
        let body = fx::register_founder(&mut world, 4243, OrganismId(1), "creature");
        let dist_now = |w: &alife_world::HeadlessWorld| {
            let (p, h) = (w.entity(body).unwrap().position, w.entity(hazard).unwrap().position);
            (p.x - h.x).hypot(p.z - h.z)
        };
        let initial = dist_now(&world);
        let mut retreated = 0;
        for _ in 0..8 {
            let b = fx::bundle(
                OrganismId(1),
                world.tick(),
                MotorChannel::Locomotion,
                HeadlessActionIds::FLEE,
                Some(hazard),
            );
            let receipt = world.apply_registered_motor_bundle_with_shared_contact_priority(&b, body).unwrap();
            if !receipt.voluntary.succeeded {
                break;
            }
            retreated += 1;
            assert!(receipt.voluntary_path > 0.02 && receipt.voluntary_path <= 0.1 + 1e-6);
            world.try_advance_tick().unwrap();
        }
        assert!(retreated >= 5 && dist_now(&world) - initial >= 0.12);
    }
    let mut walled = HeadlessScenarioBuilder::new(4257)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .hazard("hazard", Vec3f::new(1.5, 0.0, 0.0), 0.5)
        .obstacle("back-wall", Vec3f::new(-0.32, 0.0, 0.0), 0.1)
        .build()
        .unwrap();
    let (body, hazard) = (walled.entity_id("creature").unwrap(), walled.entity_id("hazard").unwrap());
    let flee =
        fx::cmd(OrganismId(1), HeadlessActionIds::FLEE, ActionKind::Move, ActionTarget::new(Some(hazard), None), 1.0);
    let res = walled.apply_command(&flee).unwrap();
    assert!(res.execution.succeeded && res.execution.physical.displacement == Vec3f::ZERO);
    assert!((walled.entity(body).unwrap().body_yaw.to_degrees() - 20.0).abs() < 1e-4);
}
