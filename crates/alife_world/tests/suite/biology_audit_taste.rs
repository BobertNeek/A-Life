//! Regression coverage for bounded, organism-owned ingestion observations.
use alife_core::*;
use alife_world::*;

use crate::fx;

fn fixture() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(921)
        .agent("a", OrganismId(1), Vec3f::ZERO)
        .agent("b", OrganismId(2), Vec3f::new(3.0, 0.0, 0.0))
        .food("food", Vec3f::new(0.1, 0.0, 0.0), 0.6)
        .build()
        .unwrap();
    for (id, label) in [(OrganismId(1), "a"), (OrganismId(2), "b")] {
        fx::register_founder(&mut world, 921 + id.raw(), id, label);
    }
    let food = world.entity_id("food").unwrap();
    let mut props = world.entity(food).unwrap().grounded_physical;
    props.chemical[2] = 0.8;
    world.set_grounded_physical_properties(food, props).unwrap();
    let grab =
        fx::cmd(OrganismId(1), HeadlessActionIds::GRAB, ActionKind::Hold, ActionTarget::new(Some(food), None), 1.0);
    let ent = world.organism_registry().get(OrganismId(1)).unwrap().world_entity_id();
    assert!(world.apply_registered_command(&grab, ent, Tick(1)).unwrap().action_result.execution.succeeded);
    assert_eq!(world.entity(food).unwrap().carried_by, Some(OrganismId(1)));
    world.try_advance_tick().unwrap();
    world
}

fn eat_food(world: &mut HeadlessWorld, id: OrganismId) {
    let food = world.entity_id("food").unwrap();
    let b = fx::bundle(id, world.tick(), MotorChannel::Manipulation, HeadlessActionIds::EAT, Some(food));
    let ent = world.organism_registry().get(id).unwrap().world_entity_id();
    assert!(world.apply_registered_motor_bundle(&b, ent).unwrap().succeeded);
}

fn taste(world: &mut HeadlessWorld) -> f32 {
    let bio = *world.organism_registry().get(OrganismId(1)).unwrap().biochemistry();
    let index = world.build_perception_batch_index().unwrap();
    world
        .perception_frame_draft_indexed(
            OrganismId(1),
            bio.tick,
            SensorProfile::GroundedTerrainVisionV1,
            bio.homeostasis,
            &index,
        )
        .unwrap()
        .sensory()
        .channels
        .tactile_contact[5]
}

#[test]
fn taste_expires_after_next_perception_and_failed_ingestion_does_not_refresh_it() {
    let mut world = fixture();
    assert_eq!(taste(&mut world), 0.0);
    eat_food(&mut world, OrganismId(1));
    world.try_advance_tick().unwrap();
    let at_next_tick = taste(&mut world);
    assert!(at_next_tick > 0.0 && taste(&mut world) == at_next_tick);
    let food = world.entity_id("food").unwrap();
    assert!(
        !world.apply_command(&HeadlessWorldCommand::eat(OrganismId(1), food).unwrap()).unwrap().execution.succeeded
    );
    world.try_advance_tick().unwrap();
    assert_eq!(taste(&mut world), 0.0);
    assert!(fx::save_world("taste", &world, BrainScaleTier::Nano512, vec![]).world.ingestion_observations.is_empty());
    for _ in 0..3 {
        world.try_advance_tick().unwrap();
    }
    assert_eq!(taste(&mut world), 0.0);
}

#[test]
fn legacy_saves_without_observations_remain_loadable_and_new_invalid_samples_fail() {
    let mut world = fixture();
    let mut legacy = serde_json::to_value(fx::save_world("taste", &world, BrainScaleTier::Nano512, vec![])).unwrap();
    legacy["world"].as_object_mut().unwrap().remove("ingestion_observations");
    let decoded: PortableSaveFile = serde_json::from_value(legacy).unwrap();
    assert_eq!(taste(&mut decoded.restore_headless_world().unwrap()), 0.0);
    eat_food(&mut world, OrganismId(1));
    world.try_advance_tick().unwrap();
    for sample in [
        IngestionObservation { ingested_at: Tick(world.tick().raw() + 1), taste: 0.4 },
        IngestionObservation { ingested_at: Tick(0), taste: 1.1 },
        IngestionObservation { ingested_at: Tick(0), taste: f32::NAN },
    ] {
        let mut invalid = fx::save_world("taste", &world, BrainScaleTier::Nano512, vec![]);
        invalid.world.ingestion_observations.insert(1, sample);
        assert!(invalid.restore_headless_world().is_err());
    }
    let mut invalid = fx::save_world("taste", &world, BrainScaleTier::Nano512, vec![]);
    let sample = invalid.world.ingestion_observations.remove(&1).unwrap();
    invalid.world.ingestion_observations.insert(999, sample);
    assert!(invalid.restore_headless_world().is_err());
}
