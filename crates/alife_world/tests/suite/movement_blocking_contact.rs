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

#[test]
fn coincident_contacts_keep_id_order_even_without_displacement() {
    // Keep the forward step inward for overlapping contacts, not an escape.
    let inside = Vec3f::new(0.1, 0.0, 0.0);
    let surface = Vec3f::new(0.95, 0.0, 0.0);
    let ahead = Vec3f::new(1.0, 0.0, 0.0);
    for (centers, intensity) in
        [([inside, inside], 0.0), ([ahead, ahead], 1.0), ([inside, surface], 1.0), ([surface, inside], 1.0)]
    {
        let mut world = HeadlessScenarioBuilder::new(4242)
            .agent("creature", OrganismId(1), Vec3f::ZERO)
            .obstacle("first", centers[0], 0.75)
            .obstacle("second", centers[1], 0.75)
            .build()
            .unwrap();
        let result = step(&mut world, intensity);
        assert_eq!(result.execution.physical.contact, PhysicalContactKind::Blocked);
        assert_eq!(result.execution.physical.target_entity, world.entity_id("first"));
        assert_eq!(result.execution.physical.displacement, Vec3f::ZERO);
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
    width: usize,
    depth: usize,
    origin_x: f32,
    origin_z: f32,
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
fn direct_target_sixty_degrees_away_pivots_when_clamped_step_is_blocked() {
    let angle = 60.0_f32.to_radians();
    let mut world = HeadlessScenarioBuilder::new(4251)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .obstacle("rock", Vec3f::new(0.26, 0.0, -0.18), 0.115)
        .food("food", Vec3f::new(1.5 * angle.cos(), 0.0, 1.5 * angle.sin()), 0.5)
        .build()
        .unwrap();
    let body = world.entity_id("creature").unwrap();
    let food = world.entity_id("food").unwrap();
    register_newborn(&mut world, OrganismId(1), body);

    let bundle = |tick: alife_core::Tick| {
        alife_core::MotorCommandBundle::new(
            OrganismId(1),
            alife_core::ExperienceSequenceId(tick.raw() + 1),
            tick,
            vec![alife_core::ChannelCommand::new(
                alife_core::MotorChannel::Locomotion,
                HeadlessActionIds::APPROACH,
                Some(ActionTarget::new(Some(food), None)),
                Vec3f::ZERO,
                Intensity::new(1.0).unwrap(),
                DurationTicks::new(1),
                0.0,
                Confidence::new(1.0).unwrap(),
                0,
            )
            .unwrap()],
        )
        .unwrap()
    };

    // Tick 1: 60 deg direct path is clear (not a detour), 20 deg clamped tangent hits rock.
    // Creature must plant its feet and pivot +20 deg rather than fail as Blocked.
    let first = world.apply_registered_motor_bundle_with_shared_contact_priority(&bundle(world.tick()), body).unwrap();
    assert!(first.voluntary.succeeded);
    assert_eq!(first.voluntary.joint.execution.displacement, Vec3f::ZERO);
    assert!((world.entity(body).unwrap().body_yaw.to_degrees() - 20.0).abs() < 1e-4);
    assert_eq!(first.voluntary_time_provenance, alife_world::VoluntaryTimeProvenance::ZeroSpeed);
    assert_eq!(first.voluntary_translation_energy, 0.0);

    // Subsequent ticks finish turning and move straight toward the food without blocking.
    for _ in 0..5 {
        world.try_advance_tick().unwrap();
        let next = world.apply_registered_motor_bundle(&bundle(world.tick()), body).unwrap();
        assert!(next.succeeded);
    }
    let pos = world.entity(body).unwrap().position;
    assert!(pos.x > 0.02 && pos.z > 0.03, "expected clear advance toward 60 deg food, got {pos:?}");
}

#[test]
fn local_steering_detour_exhausts_when_pivoting_or_tapering_without_progress() {
    // Wide barrier directly ahead forces a -90 deg detour that cannot reduce range to food.
    let mut world = HeadlessScenarioBuilder::new(4252)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("food", Vec3f::new(2.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let terrain = flat_terrain_with(
        21,
        21,
        -10.0,
        -10.0,
        1.0,
        vec![0.0; 21 * 21],
        vec![[0.25, -8.0, 0.35, 8.0, 0.0, 0.2]],
        None,
    );
    world.enable_terrain_for_new_game(terrain, Vec3f::ZERO).unwrap();
    let body = world.entity_id("creature").unwrap();
    let food = world.entity_id("food").unwrap();
    register_newborn(&mut world, OrganismId(1), body);
    let approach = structured_cmd(
        OrganismId(1),
        HeadlessActionIds::APPROACH,
        ActionKind::Move,
        ActionTarget::new(Some(food), None),
        1.0,
    );

    let first = world.apply_command(&approach).unwrap();
    assert!(first.execution.succeeded);
    assert_eq!(first.execution.physical.displacement, Vec3f::ZERO);
    let steering_after_pivot = world.entity(body).unwrap().local_steering.expect("detour pivot tracks state");
    assert_eq!(steering_after_pivot.non_progress_steps, 1);

    let mut blocked_at = None;
    for tick in 2..=20 {
        world.advance_tick();
        let result = world.apply_command(&approach).unwrap();
        if !result.execution.succeeded {
            assert_eq!(result.execution.physical.contact, PhysicalContactKind::Blocked);
            blocked_at = Some(tick);
            break;
        }
    }
    assert_eq!(blocked_at, Some(17), "non-progress detour must exhaust in 16 steps even across pivots/tapers");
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
            if (x >= 0.05 && x <= 1.2 && z >= -0.8 && z <= 0.25)
                || (x >= -0.3 && x <= 0.05 && z <= -0.25)
            {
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
            flat_terrain_with(width, depth, origin, origin, spacing, heights, vec![], Some(0.0)),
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
            flat_terrain_with(width, depth, origin, origin, spacing, cliff_heights, vec![], None),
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
                width,
                depth,
                origin,
                origin,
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
            let receipt =
                world.apply_registered_motor_bundle_with_shared_contact_priority(&bundle, body).unwrap();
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

#[test]
fn slope_speed_blocked_energy_and_noop_turn_costs_are_consistent() {
    // 1. Planar vs slope speed consistency on a 0.6 slope.
    let slope_terrain = flat_terrain_with(2, 2, 0.0, 0.0, 10.0, vec![0.0, 6.0, 0.0, 6.0], vec![], None);
    let mut forward_world = HeadlessScenarioBuilder::new(4258).agent("a", OrganismId(1), Vec3f::ZERO).build().unwrap();
    forward_world.enable_terrain_for_new_game(slope_terrain.clone(), Vec3f::new(1.0, 0.0, 1.0)).unwrap();
    let mut move_world = forward_world.clone();
    let a = forward_world.entity_id("a").unwrap();
    let start = forward_world.entity(a).unwrap().position;

    let fwd = step(&mut forward_world, 1.0);
    let aligned_move = move_world
        .apply_command(&structured_cmd(
            OrganismId(1),
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            ActionTarget::new(None, Some(Vec3f::new(2.0, 1.2, 1.0))),
            1.0,
        ))
        .unwrap();
    assert!(fwd.execution.succeeded && aligned_move.execution.succeeded);
    let fwd_planar = fwd.execution.physical.displacement.x.hypot(fwd.execution.physical.displacement.z);
    let move_planar =
        aligned_move.execution.physical.displacement.x.hypot(aligned_move.execution.physical.displacement.z);
    assert!((fwd_planar - move_planar).abs() < 1e-5, "aligned slope move {move_planar} != forward {fwd_planar}");

    // Short GoalArrival on slope: planar 0.05 < 0.1, must arrive cleanly with planar duration 0.5.
    let mut arrival_world = HeadlessScenarioBuilder::new(4259).agent("a", OrganismId(1), Vec3f::ZERO).build().unwrap();
    arrival_world.enable_terrain_for_new_game(slope_terrain, Vec3f::new(1.0, 0.0, 1.0)).unwrap();
    let arrival_body = arrival_world.entity_id("a").unwrap();
    register_newborn(&mut arrival_world, OrganismId(1), arrival_body);
    let goal = Vec3f::new(start.x + 0.01, start.y + 0.006, start.z);
    let arrival_bundle = alife_core::MotorCommandBundle::new(
        OrganismId(1),
        alife_core::ExperienceSequenceId(1),
        alife_core::Tick::ZERO,
        vec![alife_core::ChannelCommand::new(
            alife_core::MotorChannel::Locomotion,
            ActionKind::Move.canonical_id(),
            Some(ActionTarget::new(None, Some(goal))),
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
    let arrival = arrival_world
        .apply_registered_motor_bundle_with_shared_contact_priority(&arrival_bundle, arrival_body)
        .unwrap();
    assert_eq!(arrival.voluntary_time_provenance, alife_world::VoluntaryTimeProvenance::GoalArrival);
    assert!((arrival_world.entity(arrival_body).unwrap().position.x - goal.x).abs() < 1e-5);

    // 2. Blocked energy scales with attempted effort (hatchling walk vs blocked walk).
    let mut walk_world = HeadlessScenarioBuilder::new(4260).agent("a", OrganismId(1), Vec3f::ZERO).build().unwrap();
    let walk_body = walk_world.entity_id("a").unwrap();
    register_newborn(&mut walk_world, OrganismId(1), walk_body);
    let mut blocked_world = HeadlessScenarioBuilder::new(4260)
        .agent("a", OrganismId(1), Vec3f::ZERO)
        .obstacle("wall", Vec3f::new(0.42, 0.0, 0.0), 0.2)
        .build()
        .unwrap();
    let blocked_body = blocked_world.entity_id("a").unwrap();
    register_newborn(&mut blocked_world, OrganismId(1), blocked_body);
    let step_bundle = alife_core::MotorCommandBundle::new(
        OrganismId(1),
        alife_core::ExperienceSequenceId(1),
        alife_core::Tick::ZERO,
        vec![alife_core::ChannelCommand::new(
            alife_core::MotorChannel::Locomotion,
            HeadlessActionIds::STEP_FORWARD,
            None,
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
    let walk_receipt = walk_world.apply_registered_motor_bundle(&step_bundle, walk_body).unwrap();
    let blocked_receipt = blocked_world.apply_registered_motor_bundle(&step_bundle, blocked_body).unwrap();
    assert!(walk_receipt.succeeded);
    assert!(!blocked_receipt.succeeded);
    assert!(
        blocked_receipt.body_event.energy.abs() <= walk_receipt.body_event.energy.abs() + 1e-6,
        "blocked energy {} should not exceed attempted walk energy {}",
        blocked_receipt.body_event.energy,
        walk_receipt.body_event.energy
    );
    assert!(
        blocked_receipt.channel_receipts[0].physical.energy_cost.raw()
            <= walk_receipt.channel_receipts[0].physical.energy_cost.raw() + 1e-6
    );

    // Zero-intensity blocked move (overlapping obstacle) and player-held blocked move pay zero energy.
    let mut zero_blocked_world = HeadlessScenarioBuilder::new(4262)
        .agent("a", OrganismId(1), Vec3f::ZERO)
        .obstacle("overlap", Vec3f::new(0.1, 0.0, 0.0), 0.75)
        .build()
        .unwrap();
    let zero_blocked = step(&mut zero_blocked_world, 0.0);
    assert!(!zero_blocked.execution.succeeded);
    assert_eq!(zero_blocked.body_event.energy, 0.0);
    assert_eq!(zero_blocked.execution.physical.energy_cost.raw(), 0.0);

    blocked_world.begin_player_hold(blocked_body).unwrap();
    let held_blocked = blocked_world
        .apply_command(&structured_cmd(
            OrganismId(1),
            HeadlessActionIds::STEP_FORWARD,
            ActionKind::Move,
            ActionTarget::NONE,
            1.0,
        ))
        .unwrap();
    assert!(!held_blocked.execution.succeeded);
    assert_eq!(held_blocked.body_event.energy, 0.0);
    assert_eq!(held_blocked.execution.physical.energy_cost.raw(), 0.0);

    // 3. No-op max-turn cost: locomotion consumes full 20 deg turn, Orientation TURN_RIGHT pays 0.
    let mut turn_world = HeadlessScenarioBuilder::new(4261).agent("a", OrganismId(1), Vec3f::ZERO).build().unwrap();
    let turn_body = turn_world.entity_id("a").unwrap();
    register_newborn(&mut turn_world, OrganismId(1), turn_body);
    let mut loco_only_world = turn_world.clone();
    let angle = 60.0_f32.to_radians();
    let loco_channel = alife_core::ChannelCommand::new(
        alife_core::MotorChannel::Locomotion,
        ActionKind::Move.canonical_id(),
        Some(ActionTarget::new(None, Some(Vec3f::new(angle.cos(), 0.0, angle.sin())))),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let loco_only_bundle = alife_core::MotorCommandBundle::new(
        OrganismId(1),
        alife_core::ExperienceSequenceId(1),
        alife_core::Tick::ZERO,
        vec![loco_channel.clone()],
    )
    .unwrap();
    let turn_bundle = alife_core::MotorCommandBundle::new(
        OrganismId(1),
        alife_core::ExperienceSequenceId(1),
        alife_core::Tick::ZERO,
        vec![
            loco_channel,
            alife_core::ChannelCommand::new(
                alife_core::MotorChannel::Orientation,
                HeadlessActionIds::TURN_RIGHT,
                None,
                Vec3f::ZERO,
                Intensity::new(1.0).unwrap(),
                DurationTicks::new(1),
                0.0,
                Confidence::new(1.0).unwrap(),
                0,
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let loco_only_receipt = loco_only_world.apply_registered_motor_bundle(&loco_only_bundle, turn_body).unwrap();
    let turn_receipt = turn_world.apply_registered_motor_bundle(&turn_bundle, turn_body).unwrap();
    let orientation = turn_receipt
        .channel_receipts
        .iter()
        .find(|r| r.command.channel == alife_core::MotorChannel::Orientation)
        .unwrap();
    assert!(turn_receipt.succeeded);
    assert_eq!(orientation.physical.energy_cost.raw(), 0.0);
    assert_eq!(turn_receipt.body_event.energy, loco_only_receipt.body_event.energy);
    assert!((turn_world.entity(turn_body).unwrap().body_yaw.to_degrees() - 20.0).abs() < 1e-4);

    // No-op head look at swivel limit also pays zero energy.
    let look_left = structured_cmd(
        OrganismId(1),
        HeadlessActionIds::LOOK_LEFT,
        ActionKind::Look,
        ActionTarget::NONE,
        1.0,
    );
    for _ in 0..4 {
        assert!(turn_world.apply_command(&look_left).unwrap().execution.succeeded);
    }
    let noop_look = turn_world.apply_command(&look_left).unwrap();
    assert!(noop_look.execution.succeeded);
    assert_eq!(noop_look.body_event.energy, 0.0);
    assert_eq!(noop_look.execution.physical.energy_cost.raw(), 0.0);
}
