use alife_core::{
    ActionCommand, ActionId, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity,
    OrganismId, Vec3f, WorldEntityId,
};
use alife_world::{
    HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld, LocomotionLimits, TerrainData,
    WorldTerrain,
};

fn fixture(terrain: bool, radius: f32) -> HeadlessWorld {
    fixture_with_boxes(terrain, radius, vec![])
}
fn fixture_with_boxes(terrain: bool, radius: f32, obstacles: Vec<[f32; 6]>) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(4271)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("food", Vec3f::ZERO, 0.5)
        .toy("ball", Vec3f::ZERO, true)
        .token("token", Vec3f::ZERO, 1)
        .obstacle("rock", Vec3f::new(2.0, 0.0, 0.0), radius)
        .build()
        .unwrap();
    if terrain {
        world
            .enable_terrain_for_new_game(
                WorldTerrain::new(
                    TerrainData {
                        width: 17,
                        depth: 9,
                        origin_x: -2.0,
                        origin_z: -2.0,
                        spacing: 0.5,
                        heights: vec![0.0; 153],
                        obstacles,
                        water_level: None,
                    },
                    LocomotionLimits::default(),
                )
                .unwrap(),
                Vec3f::ZERO,
            )
            .unwrap();
    }
    world
}
fn step() -> ActionCommand {
    command(HeadlessActionIds::STEP_FORWARD, ActionKind::Move, None)
}
fn command(action: ActionId, kind: ActionKind, target: Option<WorldEntityId>) -> ActionCommand {
    ActionCommand::structured(
        OrganismId(1),
        action,
        kind,
        ActionTarget::new(target, None),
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

fn grab_food(world: &mut HeadlessWorld) -> (WorldEntityId, WorldEntityId) {
    let creature = world.entity_id("creature").unwrap();
    let food = world.entity_id("food").unwrap();
    assert!(
        world
            .apply_command(&command(
                HeadlessActionIds::GRAB,
                ActionKind::Hold,
                Some(food)
            ))
            .unwrap()
            .execution
            .succeeded
    );
    (creature, food)
}

#[test]
fn new_ground_must_leave_carried_food_outside_solid_rock() {
    // Preserve the former .75 body surface: authored .55 plus default .2.
    for terrain in [false, true] {
        // The body alone fits here and can turn. Its held-food grip does not.
        let mut control = fixture(terrain, 0.55);
        let creature = control.entity_id("creature").unwrap();
        control.begin_player_hold(creature).unwrap();
        control.move_player_hold(Vec3f::new(1.2, 0.0, 0.0)).unwrap();
        control.release_player_hold().unwrap();
        assert!(
            control
                .apply_command(&command(
                    HeadlessActionIds::TURN_LEFT,
                    ActionKind::Look,
                    None
                ))
                .unwrap()
                .execution
                .succeeded
        );

        let mut world = fixture(terrain, 0.55);
        let (creature, food) = grab_food(&mut world);
        world.begin_player_hold(creature).unwrap();
        let before = world.canonical_signature_digest().unwrap();
        assert!(world.move_player_hold(Vec3f::new(1.2, 0.0, 0.0)).is_err());
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        assert_eq!(world.entity(food).unwrap().carried_by, Some(OrganismId(1)));
        world.release_player_hold().unwrap();
        assert!(
            world
                .apply_command(&command(
                    HeadlessActionIds::TURN_LEFT,
                    ActionKind::Look,
                    None
                ))
                .unwrap()
                .execution
                .succeeded
        );
    }
}

#[test]
fn player_rejects_new_rock_overlaps_without_mutating_the_hold_or_world() {
    for terrain in [false, true] {
        for radius in [0.01, 1.25] {
            for label in ["creature", "food", "ball", "token"] {
                let mut world = fixture(terrain, radius);
                let held = world.entity_id(label).unwrap();
                world.begin_player_hold(held).unwrap();
                let before = world.canonical_signature_digest().unwrap();
                let effective = if label == "creature" {
                    radius + 0.2
                } else {
                    radius.max(0.75)
                };
                // Neighbor inside avoids addition rounding at the translated boundary.
                // Origin-centered exact boundaries are covered by body-clearance tests.
                for destination in [
                    Vec3f::new(2.0, 0.0, 0.0),
                    Vec3f::new((2.0 + effective).next_down(), 0.0, 0.0),
                ] {
                    assert!(world.move_player_hold(destination).is_err());
                    assert_eq!(world.canonical_signature_digest().unwrap(), before);
                    assert_eq!(world.player_held_object(), Some(held));
                }
                // Releasing after a rejected move uses the previous safe ground.
                world.release_player_hold().unwrap();
                assert_eq!(world.entity(held).unwrap().position, Vec3f::ZERO);
            }
        }
    }
}

#[test]
fn carrying_can_cross_rocks_and_can_rescue_an_existing_overlap() {
    for terrain in [false, true] {
        for overlap in [false, true] {
            let mut world = fixture(terrain, 0.75);
            let creature = world.entity_id("creature").unwrap();
            if overlap {
                world
                    .editor_move_object(creature, Vec3f::new(2.0, 0.0, 0.1))
                    .unwrap();
            }
            world.begin_player_hold(creature).unwrap();
            let destination = Vec3f::new(4.0, 0.0, 0.0);
            world.move_player_hold(destination).unwrap();
            world.release_player_hold().unwrap();
            assert_eq!(world.entity(creature).unwrap().position, destination);
            assert!(world.apply_command(&step()).unwrap().execution.succeeded);
        }
    }
}
