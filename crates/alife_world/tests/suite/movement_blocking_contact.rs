use alife_core::{
    ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity, OrganismId, PhysicalContactKind,
    Vec3f,
};
use alife_world::{HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld};

// Fixtures place surfaces relative to the default 0.2 body envelope.
fn step(world: &mut HeadlessWorld, intensity: f32) -> alife_world::HeadlessActionResult {
    let command = ActionCommand::structured(
        OrganismId(1),
        HeadlessActionIds::STEP_FORWARD,
        ActionKind::Move,
        ActionTarget::new(None, None),
        Intensity::new(intensity).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    world.apply_command(&command).unwrap()
}

#[test]
fn blocked_step_reports_the_first_rock_surface_independently_of_spawn_order() {
    for reverse in [false, true] {
        let mut builder = HeadlessScenarioBuilder::new(4242).agent("creature", OrganismId(1), Vec3f::ZERO);
        let mut rocks = [("far", 1.02), ("near", 0.97)];
        if reverse {
            rocks.reverse();
        }
        for (name, x) in rocks {
            builder = builder.obstacle(name, Vec3f::new(x, 0.0, 0.0), 0.75);
        }
        let mut world = builder.build().unwrap();
        let before =
            ["creature", "near", "far"].map(|label| world.entity(world.entity_id(label).unwrap()).unwrap().clone());
        let result = step(&mut world, 1.0);
        assert_eq!(result.execution.physical.contact, PhysicalContactKind::Blocked);
        assert_eq!(result.execution.physical.target_entity, world.entity_id("near"));
        assert_eq!(result.touched_entities, vec![world.entity_id("near").unwrap()]);
        assert_eq!(
            world.sensory_report(OrganismId(1), world.tick()).unwrap().touched_entities,
            result.touched_entities,
        );
        assert_eq!(world.entity(world.entity_id("creature").unwrap()).unwrap().position, Vec3f::ZERO);
        for object in before {
            assert_eq!(world.entity(object.id), Some(&object));
        }
    }
}

fn register_newborn(world: &mut HeadlessWorld, organism: OrganismId, body: alife_core::WorldEntityId) {
    let genome = alife_core::CreatureGenome::early_mammal_founder(
        4242 + organism.raw(),
        alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    world
        .register_organism_record(
            alife_world::WorldOrganismRecord::newborn(organism, body, genome, phenotype, alife_core::Tick::ZERO)
                .unwrap(),
        )
        .unwrap();
}

fn structured_cmd(
    organism: OrganismId,
    action_id: alife_core::ActionId,
    kind: ActionKind,
    target: ActionTarget,
    intensity: f32,
) -> ActionCommand {
    ActionCommand::structured(
        organism,
        action_id,
        kind,
        target,
        Intensity::new(intensity).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap()
}

fn flat_terrain_with(
    [width, depth]: [usize; 2],
    [origin_x, origin_z]: [f32; 2],
    spacing: f32,
    heights: Vec<f32>,
    obstacles: Vec<[f32; 6]>,
    water_level: Option<f32>,
) -> alife_world::WorldTerrain {
    alife_world::WorldTerrain::new(
        alife_world::TerrainData { width, depth, origin_x, origin_z, spacing, heights, obstacles, water_level },
        alife_world::LocomotionLimits::default(),
    )
    .unwrap()
}

#[test]
fn local_steering_avoids_obvious_pond_cliff_and_uphill_box_within_fov() {
    // 1. Pond directly ahead (deep water < water_level - 0.6), asymmetric bay on -Z, open shore on +Z.
    let width = 41;
    let depth = 41;
    let origin = -2.0_f32;
    let spacing = 0.1_f32;
    let mut heights = vec![0.5_f32; width * depth];
    for j in 0..depth {
        for i in 0..width {
            let x = origin + i as f32 * spacing;
            let z = origin + j as f32 * spacing;
            // Main pond right ahead at x in [0.05, 1.2], z in [-0.8, 0.25]; deeper cove on -Z.
            if ((0.05..=1.2).contains(&x) && (-0.8..=0.25).contains(&z)) || ((-0.3..=0.05).contains(&x) && z <= -0.25) {
                heights[j * width + i] = -1.5;
            }
        }
    }
    let mut pond_world = HeadlessScenarioBuilder::new(4253)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("food", Vec3f::new(1.8, 0.5, 0.0), 0.5)
        .build()
        .unwrap();
    pond_world
        .enable_terrain_for_new_game(
            flat_terrain_with([width, depth], [origin, origin], spacing, heights, vec![], Some(0.0)),
            Vec3f::ZERO,
        )
        .unwrap();
    let pond_body = pond_world.entity_id("creature").unwrap();
    let pond_food = pond_world.entity_id("food").unwrap();
    let pond_cmd = structured_cmd(
        OrganismId(1),
        HeadlessActionIds::APPROACH,
        ActionKind::Move,
        ActionTarget::new(Some(pond_food), None),
        1.0,
    );
    for _ in 0..8 {
        let res = pond_world.apply_command(&pond_cmd).unwrap();
        assert!(res.execution.succeeded, "pond steering should detour instead of blocking");
        pond_world.advance_tick();
    }
    assert!(
        pond_world.entity(pond_body).unwrap().position.z > 0.15,
        "should prefer open +Z shore over -Z cove: {:?}",
        pond_world.entity(pond_body).unwrap().position
    );

    // 2. Steep uphill barrier ahead (slope > 0.85) with walkable contour along +/-90 deg.
    let mut cliff_heights = vec![0.0_f32; width * depth];
    for j in 0..depth {
        for i in 0..width {
            let x = origin + i as f32 * spacing;
            if x > 0.05 {
                cliff_heights[j * width + i] = (x - 0.05) * 1.5;
            }
        }
    }
    let mut cliff_world = HeadlessScenarioBuilder::new(4254)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("food", Vec3f::new(1.5, 2.2, 0.0), 0.5)
        .build()
        .unwrap();
    cliff_world
        .enable_terrain_for_new_game(
            flat_terrain_with([width, depth], [origin, origin], spacing, cliff_heights, vec![], None),
            Vec3f::ZERO,
        )
        .unwrap();
    let cliff_food = cliff_world.entity_id("food").unwrap();
    let cliff_cmd = structured_cmd(
        OrganismId(1),
        HeadlessActionIds::APPROACH,
        ActionKind::Move,
        ActionTarget::new(Some(cliff_food), None),
        1.0,
    );
    let cliff_res = cliff_world.apply_command(&cliff_cmd).unwrap();
    assert!(cliff_res.execution.succeeded, "steep uphill cliff should trigger detour pivot/step, not block");

    // 3. Walkable uphill slope with an uphill terrain obstacle box whose bottom is above observer.y.
    let mut slope_heights = vec![0.0_f32; width * depth];
    for j in 0..depth {
        for i in 0..width {
            let x = origin + i as f32 * spacing;
            slope_heights[j * width + i] = x * 0.5;
        }
    }
    let mut uphill_world = HeadlessScenarioBuilder::new(4255)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("food", Vec3f::new(1.6, 0.8, 0.0), 0.5)
        .build()
        .unwrap();
    uphill_world
        .enable_terrain_for_new_game(
            flat_terrain_with(
                [width, depth],
                [origin, origin],
                spacing,
                slope_heights,
                vec![[0.25, -0.15, 0.45, 0.15, 0.12, 0.30]],
                None,
            ),
            Vec3f::ZERO,
        )
        .unwrap();
    let uphill_food = uphill_world.entity_id("food").unwrap();
    let uphill_cmd = structured_cmd(
        OrganismId(1),
        HeadlessActionIds::APPROACH,
        ActionKind::Move,
        ActionTarget::new(Some(uphill_food), None),
        1.0,
    );
    let uphill_res = uphill_world.apply_command(&uphill_cmd).unwrap();
    assert!(uphill_res.execution.succeeded, "uphill terrain box must be detected by steering, not missed by flat ray");
}

#[test]
fn deliberate_flee_from_hazard_ahead_retreats_physically_before_leaving_fov() {
    for bearing_deg in [0.0_f32, 15.0] {
        let angle = bearing_deg.to_radians();
        let hazard_pos = Vec3f::new(1.5 * angle.cos(), 0.0, 1.5 * angle.sin());
        let mut world = HeadlessScenarioBuilder::new(4256)
            .agent("creature", OrganismId(1), Vec3f::ZERO)
            .hazard("hazard", hazard_pos, 0.5)
            .build()
            .unwrap();
        let body = world.entity_id("creature").unwrap();
        let hazard = world.entity_id("hazard").unwrap();
        register_newborn(&mut world, OrganismId(1), body);

        let initial_dist = {
            let p = world.entity(body).unwrap().position;
            let h = world.entity(hazard).unwrap().position;
            (p.x - h.x).hypot(p.z - h.z)
        };
        let mut retreated_ticks = 0;
        for _ in 0..8 {
            let bundle = alife_core::MotorCommandBundle::new(
                OrganismId(1),
                alife_core::ExperienceSequenceId(world.tick().raw() + 1),
                world.tick(),
                vec![alife_core::ChannelCommand::new(
                    alife_core::MotorChannel::Locomotion,
                    HeadlessActionIds::FLEE,
                    Some(ActionTarget::new(Some(hazard), None)),
                    Vec3f::ZERO,
                    Intensity::new(1.0).unwrap(),
                    DurationTicks::new(1),
                    0.0,
                    Confidence::new(1.0).unwrap(),
                    0,
                )
                .unwrap()],
            )
            .unwrap();
            let receipt = world.apply_registered_motor_bundle_with_shared_contact_priority(&bundle, body).unwrap();
            if !receipt.voluntary.succeeded {
                break;
            }
            retreated_ticks += 1;
            assert!(receipt.voluntary_path > 0.02, "deliberate flee must physically retreat on tick {retreated_ticks}");
            assert!(receipt.voluntary_path <= 0.1 + 1e-6, "retreat must stay within movement budget");
            world.try_advance_tick().unwrap();
        }
        let final_dist = {
            let p = world.entity(body).unwrap().position;
            let h = world.entity(hazard).unwrap().position;
            (p.x - h.x).hypot(p.z - h.z)
        };
        assert!(retreated_ticks >= 5, "expected multi-tick flee before leaving FOV (bearing {bearing_deg})");
        assert!(
            final_dist - initial_dist >= 0.12,
            "expected meaningful retreat from hazard at {bearing_deg} deg, got delta {}",
            final_dist - initial_dist
        );
    }

    // Backed against a wall behind the creature: blocked backpedal falls back to turning in place.
    let mut walled = HeadlessScenarioBuilder::new(4257)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .hazard("hazard", Vec3f::new(1.5, 0.0, 0.0), 0.5)
        .obstacle("back-wall", Vec3f::new(-0.32, 0.0, 0.0), 0.1)
        .build()
        .unwrap();
    let body = walled.entity_id("creature").unwrap();
    let hazard = walled.entity_id("hazard").unwrap();
    let flee = structured_cmd(
        OrganismId(1),
        HeadlessActionIds::FLEE,
        ActionKind::Move,
        ActionTarget::new(Some(hazard), None),
        1.0,
    );
    let res = walled.apply_command(&flee).unwrap();
    assert!(res.execution.succeeded);
    assert_eq!(res.execution.physical.displacement, Vec3f::ZERO);
    assert!((walled.entity(body).unwrap().body_yaw.to_degrees() - 20.0).abs() < 1e-4);
}

