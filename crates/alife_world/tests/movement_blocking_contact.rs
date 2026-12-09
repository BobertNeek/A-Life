use alife_core::{
    ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity, OrganismId,
    PhysicalContactKind, Vec3f,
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
        let mut builder =
            HeadlessScenarioBuilder::new(4242).agent("creature", OrganismId(1), Vec3f::ZERO);
        let mut rocks = [("far", 1.02), ("near", 0.97)];
        if reverse {
            rocks.reverse();
        }
        for (name, x) in rocks {
            builder = builder.obstacle(name, Vec3f::new(x, 0.0, 0.0), 0.75);
        }
        let mut world = builder.build().unwrap();
        let before = ["creature", "near", "far"].map(|label| {
            world
                .entity(world.entity_id(label).unwrap())
                .unwrap()
                .clone()
        });
        let result = step(&mut world, 1.0);
        assert_eq!(
            result.execution.physical.contact,
            PhysicalContactKind::Blocked
        );
        assert_eq!(
            result.execution.physical.target_entity,
            world.entity_id("near")
        );
        assert_eq!(
            result.touched_entities,
            vec![world.entity_id("near").unwrap()]
        );
        assert_eq!(
            world
                .sensory_report(OrganismId(1), world.tick())
                .unwrap()
                .touched_entities,
            result.touched_entities,
        );
        assert_eq!(
            world
                .entity(world.entity_id("creature").unwrap())
                .unwrap()
                .position,
            Vec3f::ZERO
        );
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
    for (centers, intensity) in [
        ([inside, inside], 0.0),
        ([ahead, ahead], 1.0),
        ([inside, surface], 1.0),
        ([surface, inside], 1.0),
    ] {
        let mut world = HeadlessScenarioBuilder::new(4242)
            .agent("creature", OrganismId(1), Vec3f::ZERO)
            .obstacle("first", centers[0], 0.75)
            .obstacle("second", centers[1], 0.75)
            .build()
            .unwrap();
        let result = step(&mut world, intensity);
        assert_eq!(
            result.execution.physical.contact,
            PhysicalContactKind::Blocked
        );
        assert_eq!(
            result.execution.physical.target_entity,
            world.entity_id("first")
        );
        assert_eq!(result.execution.physical.displacement, Vec3f::ZERO);
    }
}
