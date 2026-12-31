use alife_core::{
    ActionCommand, ActionKind, ActionTarget, BrainScaleTier, HomeostaticSnapshot, MotorChannel, NeuralEmissionFrame,
    OrganismId, SensorProfile, Vec3f, WorldEntityId,
};
use alife_world::{
    HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand, WorldEditorSpawnSpec,
    WorldObjectKind, WorldTerrain,
};

use crate::fx;

const ORGANISM: OrganismId = OrganismId(1);

fn sloped_terrain(slope: f32, obstacles: Vec<[f32; 6]>) -> WorldTerrain {
    let heights = (0..11).flat_map(|_| (0..11).map(move |x| slope * x as f32)).collect();
    fx::terrain_with([11, 11], [-5.0, -5.0], 1.0, heights, obstacles, None)
}

fn world_on_terrain(terrain: WorldTerrain) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(83_002).agent("actor", ORGANISM, Vec3f::ZERO).build().unwrap();
    world.enable_terrain_for_new_game(terrain, Vec3f::ZERO).unwrap();
    world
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
            nutrition: if kind == WorldObjectKind::Food { 0.6 } else { 0.0 },
            ..WorldEditorSpawnSpec::simple(label, kind, Vec3f::new(x, y, z), 0.2)
        })
        .unwrap()
}

fn grab_cmd(target: WorldEntityId) -> ActionCommand {
    fx::cmd(ORGANISM, HeadlessActionIds::GRAB, ActionKind::Hold, ActionTarget::new(Some(target), None), 1.0)
}

fn turn_cmd(left: bool) -> ActionCommand {
    let id = if left { HeadlessActionIds::TURN_LEFT } else { HeadlessActionIds::TURN_RIGHT };
    fx::cmd(ORGANISM, id, ActionKind::Move, ActionTarget::NONE, 1.0)
}

fn assert_held_above_terrain_and_perceived(world: &mut HeadlessWorld, item: WorldEntityId, context: &str) {
    let actor_pos = world.entity(world.entity_id("actor").unwrap()).unwrap().position;
    let obj = world.entity(item).unwrap();
    assert_eq!(obj.carried_by, Some(ORGANISM), "{context}");
    let ground = world.terrain().unwrap().surface().height(obj.position.x, obj.position.z).unwrap();
    assert!(obj.position.y >= ground - 1e-5 && obj.position.y >= actor_pos.y - 1e-5, "{context}");
    let (tick, homeo) = (world.tick(), HomeostaticSnapshot::baseline(world.tick()));
    let frame = world.clone().perception_frame(ORGANISM, tick, SensorProfile::GroundedTerrainVisionV1, homeo).unwrap();
    let mut indexed = world.clone();
    let index = indexed.build_perception_batch_index().unwrap();
    let draft = indexed
        .perception_frame_draft_indexed(ORGANISM, tick, SensorProfile::GroundedTerrainVisionV1, homeo, &index)
        .unwrap();
    assert_eq!(draft.grounded_object_slots(), frame.grounded_object_slots(), "{context}");
    assert!(!frame.grounded_object_slots().is_empty() && frame.grounded_object_slots()[0].contact == 1.0, "{context}");
    assert!(frame.candidates().iter().any(|c| c.target.entity == Some(item)), "{context}");
}

#[test]
fn moving_and_turning_on_slope_keeps_held_item_at_terrain_for_ordinary_and_cached_motor_paths() {
    let mut ordinary = world_on_terrain(sloped_terrain(0.6, vec![]));
    let actor = fx::register_founder(&mut ordinary, 83_002, ORGANISM, "actor");
    let food = spawn_grounded_small(&mut ordinary, "berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(ordinary.apply_command(&grab_cmd(food)).unwrap().execution.succeeded);
    assert_held_above_terrain_and_perceived(&mut ordinary, food, "initial uphill hold");
    for left in [true, false] {
        for step in 0..10 {
            assert!(ordinary.apply_command(&turn_cmd(left)).unwrap().execution.succeeded);
            assert_held_above_terrain_and_perceived(&mut ordinary, food, &format!("turn {left} {step}"));
        }
    }
    let mut cached = ordinary.clone();
    let bundle = fx::bundle(ORGANISM, ordinary.tick(), MotorChannel::Locomotion, HeadlessActionIds::STEP_FORWARD, None);
    let neural = NeuralEmissionFrame::new(ordinary.tick(), 1, vec![]).unwrap();
    let r_ord = ordinary.apply_registered_motor_bundle(&bundle, actor).unwrap();
    let r_cached = cached
        .begin_registered_motor_batch()
        .unwrap()
        .apply_with_perceived_novelty(&bundle, actor, &neural, 0.0, &[])
        .unwrap();
    assert!(r_ord.succeeded && r_cached.succeeded);
    assert_eq!(ordinary.entity(actor).unwrap().position, cached.entity(actor).unwrap().position);
    assert_eq!(ordinary.entity(food).unwrap().position, cached.entity(food).unwrap().position);
    assert_held_above_terrain_and_perceived(&mut ordinary, food, "ordinary uphill walk");
    assert_held_above_terrain_and_perceived(&mut cached, food, "cached uphill walk");
}

#[test]
fn sloped_carry_rejects_cliff_telekinesis_and_uphill_obstacle_clip_and_roundtrips_save() {
    let cliff_heights =
        (0..21).flat_map(|_| (0..21).map(|xi| if -2.5 + xi as f32 * 0.25 >= 0.5 { 3.0 } else { 0.0 })).collect();
    let mut cliff_world = world_on_terrain(fx::terrain_with([21, 21], [-2.5, -2.5], 0.25, cliff_heights, vec![], None));
    let side_food = spawn_grounded_small(&mut cliff_world, "side_berry", WorldObjectKind::Food, 0.0, 0.4);
    assert!(!cliff_world.apply_command(&grab_cmd(side_food)).unwrap().execution.succeeded);
    assert_eq!(cliff_world.entity(side_food).unwrap().carried_by, None);
    for _ in 0..9 {
        assert!(cliff_world.apply_command(&turn_cmd(true)).unwrap().execution.succeeded);
    }
    assert!(cliff_world.apply_command(&grab_cmd(side_food)).unwrap().execution.succeeded);
    assert!((0..9).any(|_| !cliff_world.apply_command(&turn_cmd(false)).unwrap().execution.succeeded));

    let mut obs_world = world_on_terrain(sloped_terrain(0.6, vec![[0.4, -0.2, 0.6, 0.2, 3.25, 4.5]]));
    let loose = spawn_grounded_small(&mut obs_world, "loose", WorldObjectKind::Food, 0.0, 0.4);
    assert!(!obs_world.apply_command(&grab_cmd(loose)).unwrap().execution.succeeded);

    let mut flat = world_on_terrain(sloped_terrain(0.0, vec![]));
    let flat_food = spawn_grounded_small(&mut flat, "flat_berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(flat.apply_command(&grab_cmd(flat_food)).unwrap().execution.succeeded);
    let p = flat.entity(flat_food).unwrap().position;
    assert!((p.x - 0.5).abs() < 1e-6 && p.y.abs() < 1e-6 && p.z.abs() < 1e-6);

    let mut sloped = world_on_terrain(sloped_terrain(0.6, vec![]));
    let sloped_food = spawn_grounded_small(&mut sloped, "sloped_berry", WorldObjectKind::Food, 0.3, 0.0);
    assert!(sloped.apply_command(&grab_cmd(sloped_food)).unwrap().execution.succeeded);
    let mut restored = fx::roundtrip_world("sloped-carry", &sloped, BrainScaleTier::Nano512, vec![]);
    assert_eq!(restored.entity(sloped_food).unwrap().position, sloped.entity(sloped_food).unwrap().position);
    assert_held_above_terrain_and_perceived(&mut restored, sloped_food, "restored sloped carry");
    assert!(
        restored.apply_command(&HeadlessWorldCommand::eat(ORGANISM, sloped_food).unwrap()).unwrap().execution.succeeded
    );
}
