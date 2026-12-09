use alife_core::{
    ActionCommand, ActionId, ActionKind, ActionTarget, BrainScaleTier, Confidence, DurationTicks,
    Intensity, OrganismId, PhysicalContactKind, ReferenceActionFailure, Vec3f, WorldEntityId,
};
use alife_world::{
    persistence::{AssetManifest, PortableSaveFile, RuntimeConfig},
    HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand,
    WorldEditorSpawnSpec, WorldObjectKind,
};

fn organism() -> OrganismId {
    OrganismId(17)
}

fn pos(x: f32, y: f32) -> Vec3f {
    Vec3f::new(x, y, 0.0)
}

fn command(
    action_id: ActionId,
    kind: ActionKind,
    target_entity: Option<WorldEntityId>,
    target_position: Option<Vec3f>,
) -> ActionCommand {
    ActionCommand::structured(
        organism(),
        action_id,
        kind,
        ActionTarget::new(target_entity, target_position),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.9).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap()
}

fn world_with_food_and_hazard() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(123)
        .agent("agent", organism(), pos(0.0, 0.0))
        .food("berry", pos(1.0, 0.0), 0.6)
        .hazard("thorn", pos(0.0, 1.0), 0.7)
        .obstacle("stone", pos(2.0, 0.0), 0.5)
        .token("word_food", pos(1.5, 0.0), 41)
        .build()
        .unwrap()
}

#[test]
fn movement_sweeps_obstacles_between_clear_endpoints() {
    let move_to = |world: &mut HeadlessWorld, target: Vec3f| {
        world
            .apply_command(&command(
                ActionKind::Move.canonical_id(),
                ActionKind::Move,
                None,
                Some(target),
            ))
            .unwrap()
    };

    // Both endpoints are outside the sphere, but this one 20 Hz movement
    // interval crosses its surface between them.
    let crossing_start = Vec3f::new(-0.05, 0.0, 0.999);
    let mut crossing = HeadlessScenarioBuilder::new(124)
        .agent("agent", organism(), crossing_start)
        .obstacle("blocker", Vec3f::ZERO, 1.0)
        .build()
        .unwrap();
    let crossing_result = move_to(&mut crossing, Vec3f::new(0.05, 0.0, 0.999));
    assert!(!crossing_result.execution.succeeded);
    assert_eq!(
        crossing_result.execution.failure,
        Some(ReferenceActionFailure::Blocked)
    );
    assert_eq!(
        crossing
            .entity(crossing.entity_id("agent").unwrap())
            .unwrap()
            .position,
        crossing_start
    );

    let mut endpoint_blocked = HeadlessScenarioBuilder::new(125)
        .agent("agent", organism(), Vec3f::ZERO)
        .obstacle("blocker", pos(0.8, 0.0), 0.75)
        .build()
        .unwrap();
    let endpoint_result = move_to(&mut endpoint_blocked, pos(1.0, 0.0));
    assert!(!endpoint_result.execution.succeeded);
    assert_eq!(
        endpoint_result.execution.failure,
        Some(ReferenceActionFailure::Blocked)
    );

    let mut clear = HeadlessScenarioBuilder::new(126)
        .agent("agent", organism(), Vec3f::ZERO)
        .obstacle("blocker", pos(0.0, 2.0), 0.5)
        .build()
        .unwrap();
    let clear_result = move_to(&mut clear, pos(1.0, 0.0));
    assert!(clear_result.execution.succeeded);
    assert_eq!(
        clear_result.execution.physical.contact,
        PhysicalContactKind::Moved
    );
    assert_eq!(
        clear
            .entity(clear.entity_id("agent").unwrap())
            .unwrap()
            .position,
        pos(0.1, 0.0)
    );
}

#[test]
fn missing_affordance_and_invalid_target_failures_are_distinct() {
    let mut world = world_with_food_and_hazard();
    let stone = world.entity_id("stone").unwrap();

    let missing = world
        .apply_command(&HeadlessWorldCommand::eat(organism(), stone).unwrap())
        .unwrap();
    assert!(!missing.execution.succeeded);
    assert_eq!(
        missing.execution.failure,
        Some(ReferenceActionFailure::MissingAffordance)
    );
    assert!(missing.observation.contradiction_observed);

    let invalid = world
        .apply_command(&HeadlessWorldCommand::eat(organism(), WorldEntityId(999)).unwrap())
        .unwrap();
    assert!(!invalid.execution.succeeded);
    assert_eq!(
        invalid.execution.failure,
        Some(ReferenceActionFailure::ActionRejected)
    );
}

#[test]
fn ingesting_one_edible_poison_applies_nutrition_and_pain_together() {
    let mut world = HeadlessScenarioBuilder::new(9191)
        .agent("agent", organism(), pos(0.0, 0.0))
        .build()
        .unwrap();
    let poisoned_food = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "poisoned-fruit".to_string(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: pos(0.25, 0.0),
            nutrition: 0.8,
            hazard_pain: 1.0,
            radius: 0.5,
            token_id: None,
        })
        .unwrap();

    assert!(
        world
            .apply_command(&command(
                HeadlessActionIds::GRAB,
                ActionKind::Hold,
                Some(poisoned_food),
                None
            ))
            .unwrap()
            .execution
            .succeeded
    );
    let outcome = world
        .apply_command(&HeadlessWorldCommand::eat(organism(), poisoned_food).unwrap())
        .unwrap();

    assert!(outcome.execution.succeeded);
    assert!(outcome.observation.homeostatic_delta.drives.hunger < 0.0);
    assert!(outcome.observation.energy_delta.raw() > 0.0);
    assert!(outcome.observation.pain_delta.raw() > 0.0);
    assert!(outcome.observation.homeostatic_delta.drives.fear > 0.0);
}

#[test]
fn carried_object_follows_carrier_across_move_and_save_restore() {
    let mut world = HeadlessScenarioBuilder::new(12_020)
        .agent("agent", organism(), pos(0.0, 0.0))
        .food("berry", pos(0.5, 0.25), 0.6)
        .build()
        .unwrap();
    let agent = world.entity_id("agent").unwrap();
    let berry = world.entity_id("berry").unwrap();

    let grabbed = world
        .apply_command(&command(
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            Some(berry),
            None,
        ))
        .unwrap();
    assert!(grabbed.execution.succeeded);

    // Grab establishes the body-local front grip instead of preserving the
    // food's previous lateral offset.
    assert_eq!(world.entity(berry).unwrap().position, pos(0.5, 0.0));
    let moved = world
        .apply_command(&command(
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            None,
            Some(pos(1.0, 0.0)),
        ))
        .unwrap();
    assert!(moved.execution.succeeded);
    assert_eq!(world.entity(agent).unwrap().position, pos(0.1, 0.0));
    assert_eq!(world.entity(berry).unwrap().position, pos(0.6, 0.0));
    assert_eq!(world.entity(berry).unwrap().carried_by, Some(organism()));
    let held_velocity = world.entity(berry).unwrap().grounded_physical.velocity;
    assert!((held_velocity.x - moved.execution.physical.displacement.x).abs() < 0.000001);
    assert_eq!(held_velocity.y, 0.0);
    assert_eq!(held_velocity.z, 0.0);

    let save = PortableSaveFile::from_headless_world(
        "n020-carried-object",
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let mut restored = PortableSaveFile::from_json_str(&save.to_json_string_pretty().unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(
        restored.entity(agent).unwrap().position,
        world.entity(agent).unwrap().position
    );
    assert_eq!(
        restored.entity(berry).unwrap().position,
        world.entity(berry).unwrap().position
    );
    assert_eq!(restored.entity(berry).unwrap().carried_by, Some(organism()));

    let before_agent = restored.entity(agent).unwrap().position;
    let resumed = restored
        .apply_command(&command(
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            None,
            Some(pos(2.0, 0.0)),
        ))
        .unwrap();
    assert!(resumed.execution.succeeded);
    let displacement = resumed.execution.physical.displacement;
    assert_eq!(displacement, pos(0.1, 0.0));
    assert_eq!(
        restored.entity(agent).unwrap().position,
        Vec3f::new(
            before_agent.x + displacement.x,
            before_agent.y + displacement.y,
            before_agent.z + displacement.z,
        )
    );
    assert_eq!(restored.entity(berry).unwrap().position, pos(0.7, 0.0));
    assert_eq!(restored.entity(berry).unwrap().carried_by, Some(organism()));
    let held_velocity = restored.entity(berry).unwrap().grounded_physical.velocity;
    assert!((held_velocity.x - displacement.x).abs() < 0.000001);
    assert_eq!(held_velocity.y, 0.0);
    assert_eq!(held_velocity.z, 0.0);
}
