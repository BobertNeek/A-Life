use alife_core::{
    ActionCommand, ActionKind, ActionTarget, BrainCapacityClass, BrainScaleTier, ChannelCommand, Confidence,
    CreatureGenome, DurationTicks, ExperienceSequenceId, FoundationGeneticIdentity, HomeostaticSnapshot, Intensity,
    MotorChannel, MotorCommandBundle, NeuralEmissionFrame, OrganismId, SensorProfile, Vec3f, WorldEntityId,
};
use alife_world::{
    AssetManifest, HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand, LocomotionLimits,
    PortableSaveFile, RuntimeConfig, TerrainData, WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismRecord,
    WorldTerrain,
};

const ORGANISM: OrganismId = OrganismId(1);

fn sloped_terrain(slope: f32, obstacles: Vec<[f32; 6]>) -> WorldTerrain {
    let width = 11;
    let depth = 11;
    let origin_x = -5.0_f32;
    let origin_z = -5.0_f32;
    let spacing = 1.0_f32;
    let mut heights = Vec::with_capacity(width * depth);
    for _z in 0..depth {
        for x in 0..width {
            heights.push(slope * x as f32 * spacing);
        }
    }
    WorldTerrain::new(
        TerrainData { width, depth, origin_x, origin_z, spacing, heights, obstacles, water_level: None },
        LocomotionLimits::default(),
    )
    .unwrap()
}

fn cliff_terrain() -> WorldTerrain {
    let width = 21;
    let depth = 21;
    let origin_x = -2.5_f32;
    let origin_z = -2.5_f32;
    let spacing = 0.25_f32;
    let mut heights = Vec::with_capacity(width * depth);
    for _z in 0..depth {
        for xi in 0..width {
            let x = origin_x + xi as f32 * spacing;
            heights.push(if x >= 0.5 { 3.0 } else { 0.0 });
        }
    }
    WorldTerrain::new(
        TerrainData { width, depth, origin_x, origin_z, spacing, heights, obstacles: vec![], water_level: None },
        LocomotionLimits::default(),
    )
    .unwrap()
}

fn world_on_terrain(terrain: WorldTerrain) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(83_002).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
    world.enable_terrain_for_new_game(terrain, Vec3f::ZERO).unwrap();
    world
}

fn register_actor(world: &mut HeadlessWorld) -> WorldEntityId {
    let agent = world.entity_id("actor").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        83_002,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let record = WorldOrganismRecord::newborn(ORGANISM, agent, genome, phenotype, world.tick()).unwrap();
    world.register_organism_record(record).unwrap();
    agent
}

fn spawn_grounded_small(
    world: &mut HeadlessWorld,
    label: &str,
    kind: WorldObjectKind,
    x: f32,
    z: f32,
) -> WorldEntityId {
    let y = world.terrain().unwrap().surface().height(x, z).unwrap();
    world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: label.to_owned(),
            kind,
            organism_id: None,
            position: Vec3f::new(x, y, z),
            nutrition: if kind == WorldObjectKind::Food { 0.6 } else { 0.0 },
            hazard_pain: 0.0,
            radius: 0.2,
            token_id: None,
        })
        .unwrap()
}

fn grab_command(target: WorldEntityId) -> ActionCommand {
    ActionCommand::structured(
        ORGANISM,
        HeadlessActionIds::GRAB,
        ActionKind::Hold,
        ActionTarget::new(Some(target), None),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap()
}

fn turn_command(left: bool, intensity: f32) -> ActionCommand {
    ActionCommand::structured(
        ORGANISM,
        if left { HeadlessActionIds::TURN_LEFT } else { HeadlessActionIds::TURN_RIGHT },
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
    .unwrap()
}

fn assert_held_above_terrain_and_perceived(world: &mut HeadlessWorld, item: WorldEntityId, context: &str) {
    let actor = world.entity_id("actor").unwrap();
    let actor_pos = world.entity(actor).unwrap().position;
    let obj = world.entity(item).unwrap();
    assert_eq!(obj.carried_by, Some(ORGANISM), "{context}: carried_by");
    let ground = world.terrain().unwrap().surface().height(obj.position.x, obj.position.z).unwrap();
    assert!(
        obj.position.y >= ground - 1e-5,
        "{context}: held item buried underground (y={} < ground={ground})",
        obj.position.y
    );
    assert!(
        obj.position.y >= actor_pos.y - 1e-5,
        "{context}: held item dropped below actor foot Y (y={} < actor.y={})",
        obj.position.y,
        actor_pos.y
    );

    let tick = world.tick();
    let homeostasis = HomeostaticSnapshot::baseline(tick);
    let mut canonical = world.clone();
    let mut indexed = world.clone();
    let frame = canonical
        .perception_frame(ORGANISM, tick, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    let index = indexed.build_perception_batch_index().unwrap();
    let indexed_draft = indexed
        .perception_frame_draft_indexed(ORGANISM, tick, SensorProfile::GroundedTerrainVisionV1, homeostasis, &index)
        .unwrap();
    assert_eq!(indexed_draft.grounded_object_slots(), frame.grounded_object_slots(), "{context}: indexed == canonical");

    assert!(
        !frame.grounded_object_slots().is_empty(),
        "{context}: held item vanished from GroundedTerrainVisionV1 slots"
    );
    let slot = &frame.grounded_object_slots()[0];
    assert_eq!(slot.contact, 1.0, "{context}: held slot contact");
    assert!(
        frame.candidates().iter().any(|c| c.target.entity == Some(item)),
        "{context}: held item missing from action candidates"
    );
}

#[test]
fn acquiring_on_uphill_slope_keeps_held_item_above_terrain_visible_and_in_candidates() {
    for (label, kind) in [("berry", WorldObjectKind::Food), ("ball", WorldObjectKind::Ball)] {
        let mut world = world_on_terrain(sloped_terrain(0.6, vec![]));
        let item = spawn_grounded_small(&mut world, label, kind, 0.3, 0.0);
        let grab = world.apply_command(&grab_command(item)).unwrap();
        assert!(grab.execution.succeeded, "{label}: grab failed");
        assert_held_above_terrain_and_perceived(&mut world, item, &format!("acquire {label} uphill"));
    }
}

#[test]
fn moving_and_turning_on_slope_keeps_held_item_at_terrain_for_ordinary_and_cached_motor_paths() {
    let mut ordinary = world_on_terrain(sloped_terrain(0.6, vec![]));
    let actor = register_actor(&mut ordinary);
    let food = spawn_grounded_small(&mut ordinary, "berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(ordinary.apply_command(&grab_command(food)).unwrap().execution.succeeded);
    assert_held_above_terrain_and_perceived(&mut ordinary, food, "initial uphill hold");

    // Turn from uphill (0) through side-slope to downhill (~PI) and back uphill.
    for step in 0..10 {
        let res = ordinary.apply_command(&turn_command(true, 1.0)).unwrap();
        assert!(res.execution.succeeded, "turn {step} failed");
        assert_held_above_terrain_and_perceived(&mut ordinary, food, &format!("ordinary turn {step}"));
    }
    for step in 0..10 {
        let res = ordinary.apply_command(&turn_command(false, 1.0)).unwrap();
        assert!(res.execution.succeeded, "turn back {step} failed");
        assert_held_above_terrain_and_perceived(&mut ordinary, food, &format!("ordinary return turn {step}"));
    }

    // Compare ordinary registered motor bundle vs cached HeadlessMotorBatch walking uphill.
    let mut cached = ordinary.clone();
    let step_cmd = ChannelCommand::new(
        MotorChannel::Locomotion,
        HeadlessActionIds::STEP_FORWARD,
        None,
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let bundle =
        MotorCommandBundle::new(ORGANISM, ExperienceSequenceId::new(1).unwrap(), ordinary.tick(), vec![step_cmd])
            .unwrap();
    let neural = NeuralEmissionFrame::new(ordinary.tick(), 1, vec![]).unwrap();
    let r_ord = ordinary.apply_registered_motor_bundle(&bundle, actor).unwrap();
    let r_cached = {
        let mut batch = cached.begin_registered_motor_batch().unwrap();
        batch.apply_with_perceived_novelty(&bundle, actor, &neural, 0.0, &[]).unwrap()
    };
    assert!(r_ord.succeeded && r_cached.succeeded);
    assert_eq!(ordinary.entity(actor).unwrap().position, cached.entity(actor).unwrap().position);
    assert_eq!(ordinary.entity(food).unwrap().position, cached.entity(food).unwrap().position);
    assert_held_above_terrain_and_perceived(&mut ordinary, food, "ordinary uphill walk");
    assert_held_above_terrain_and_perceived(&mut cached, food, "cached uphill walk");
}

#[test]
fn player_hand_placement_on_slope_keeps_held_item_at_terrain_and_rejects_uphill_obstacle_or_cliff() {
    let mut world = world_on_terrain(sloped_terrain(0.6, vec![[1.4, -0.2, 1.6, 0.2, 3.85, 5.0]]));
    let actor = world.entity_id("actor").unwrap();
    let food = spawn_grounded_small(&mut world, "berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(world.apply_command(&grab_command(food)).unwrap().execution.succeeded);

    world.begin_player_hold(actor).unwrap();
    // Moving onto open sloped ground at x = -1.0 is valid.
    let open_ground = Vec3f::new(-1.0, world.terrain().unwrap().surface().height(-1.0, 0.0).unwrap(), 0.0);
    world.move_player_hold(open_ground).unwrap();
    // Moving to x = 1.0 facing uphill (+X) puts the elevated grip at x = 1.5, y = 3.9 inside the AABB [3.85, 5.0]
    // even though foot Y is 3.6 (< 3.85). Must reject obstacle clipping!
    let blocked_ground = Vec3f::new(1.0, world.terrain().unwrap().surface().height(1.0, 0.0).unwrap(), 0.0);
    assert!(world.move_player_hold(blocked_ground).is_err());

    world.release_player_hold().unwrap();
    assert_held_above_terrain_and_perceived(&mut world, food, "after player-hand release on slope");

    // Player-hand placement must also reject dropping a carrying actor facing into a sheer cliff.
    let mut cliff = world_on_terrain(cliff_terrain());
    let cliff_actor = cliff.entity_id("actor").unwrap();
    let cliff_food = spawn_grounded_small(&mut cliff, "berry", WorldObjectKind::Food, -1.0, 0.3);
    cliff.editor_move_object(cliff_actor, Vec3f::new(-1.0, 0.0, 0.0)).unwrap();
    assert!(cliff.apply_command(&grab_command(cliff_food)).unwrap().execution.succeeded);
    cliff.begin_player_hold(cliff_actor).unwrap();
    assert!(cliff.move_player_hold(Vec3f::new(0.0, 0.0, 0.0)).is_err());
    cliff.release_player_hold().unwrap();
}

#[test]
fn sloped_carry_rejects_cliff_telekinesis_and_uphill_obstacle_clip_and_roundtrips_save() {
    // 1. Sheer cliff right ahead (x >= 0.5 rises to y = 3.0): must reject telekinetic grab and turn.
    let mut cliff_world = world_on_terrain(cliff_terrain());
    let side_food = spawn_grounded_small(&mut cliff_world, "side_berry", WorldObjectKind::Food, 0.0, 0.4);
    let blocked_grab = cliff_world.apply_command(&grab_command(side_food)).unwrap();
    assert!(!blocked_grab.execution.succeeded, "grab facing sheer cliff must reject unreachable grip");
    assert_eq!(cliff_world.entity(side_food).unwrap().carried_by, None);

    // Turn 180 deg away from cliff (9 * 20 deg = 180 deg), grab safely on flat side, then try turning back into cliff.
    for _ in 0..9 {
        assert!(cliff_world.apply_command(&turn_command(true, 1.0)).unwrap().execution.succeeded);
    }
    assert!(cliff_world.apply_command(&grab_command(side_food)).unwrap().execution.succeeded);
    let mut blocked_turning_toward_cliff = false;
    for _ in 0..9 {
        let res = cliff_world.apply_command(&turn_command(false, 1.0)).unwrap();
        if !res.execution.succeeded {
            blocked_turning_toward_cliff = true;
            break;
        }
    }
    assert!(blocked_turning_toward_cliff, "turning held item up an unreachable cliff must be blocked");

    // 2. Uphill AABB sitting above foot Y (3.0) at terrain grip Y (3.3): must block acquisition.
    let mut obs_world = world_on_terrain(sloped_terrain(0.6, vec![[0.4, -0.2, 0.6, 0.2, 3.25, 4.5]]));
    let loose = spawn_grounded_small(&mut obs_world, "loose", WorldObjectKind::Food, 0.0, 0.4);
    let res = obs_world.apply_command(&grab_command(loose)).unwrap();
    assert!(!res.execution.succeeded, "grab must not clip held item into uphill obstacle at terrain height");

    // 3. Flat terrain regression + sloped save/load roundtrip.
    let mut flat = world_on_terrain(sloped_terrain(0.0, vec![]));
    let flat_food = spawn_grounded_small(&mut flat, "flat_berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(flat.apply_command(&grab_command(flat_food)).unwrap().execution.succeeded);
    let flat_pos = flat.entity(flat_food).unwrap().position;
    assert!((flat_pos.x - 0.5).abs() < 1e-6 && flat_pos.y.abs() < 1e-6 && flat_pos.z.abs() < 1e-6);

    let mut sloped = world_on_terrain(sloped_terrain(0.6, vec![]));
    let sloped_food = spawn_grounded_small(&mut sloped, "sloped_berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(sloped.apply_command(&grab_command(sloped_food)).unwrap().execution.succeeded);
    let save = PortableSaveFile::from_headless_world(
        "sloped-carry",
        &sloped,
        RuntimeConfig::deterministic_default(83_002, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        vec![],
    )
    .unwrap();
    let json = serde_json::to_string(&save).unwrap();
    let mut restored = PortableSaveFile::from_json_str(&json).unwrap().restore_headless_world().unwrap();
    assert_eq!(restored.entity(sloped_food).unwrap().position, sloped.entity(sloped_food).unwrap().position);
    assert_held_above_terrain_and_perceived(&mut restored, sloped_food, "restored sloped carry");
    let eat = HeadlessWorldCommand::eat(ORGANISM, sloped_food).unwrap();
    assert!(restored.apply_command(&eat).unwrap().execution.succeeded);
}
