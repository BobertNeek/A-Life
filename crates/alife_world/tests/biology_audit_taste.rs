//! Regression coverage for bounded, organism-owned ingestion observations.
use alife_core::*;
use alife_world::*;

fn fixture() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(921)
        .agent("a", OrganismId(1), Vec3f::ZERO)
        .agent("b", OrganismId(2), Vec3f::new(3.0, 0.0, 0.0))
        .food("food", Vec3f::new(0.1, 0.0, 0.0), 0.6)
        .build()
        .unwrap();
    for (id, label) in [(OrganismId(1), "a"), (OrganismId(2), "b")] {
        let genome = CreatureGenome::early_mammal_founder(
            921 + id.raw(),
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let record = WorldOrganismRecord::newborn(
            id,
            world.entity_id(label).unwrap(),
            genome,
            phenotype,
            Tick::ZERO,
        )
        .unwrap();
        world.register_organism_record(record).unwrap();
    }
    let food = world.entity_id("food").unwrap();
    let mut properties = world.entity(food).unwrap().grounded_physical;
    properties.chemical[2] = 0.8;
    world
        .set_grounded_physical_properties(food, properties)
        .unwrap();
    pickup(&mut world, OrganismId(1), food);
    world.try_advance_tick().unwrap();
    world
}

fn pickup(world: &mut HeadlessWorld, id: OrganismId, target: WorldEntityId) {
    let command = ActionCommand::structured(
        id,
        HeadlessActionIds::GRAB,
        ActionKind::Hold,
        ActionTarget::new(Some(target), None),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.9).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let result = if let Some(record) = world.organism_registry().get(id) {
        let entity = record.world_entity_id();
        world
            .apply_registered_command(&command, entity, Tick(world.tick().raw() + 1))
            .unwrap()
            .action_result
    } else {
        world.apply_command(&command).unwrap()
    };
    assert!(result.execution.succeeded);
    assert_eq!(world.entity(target).unwrap().carried_by, Some(id));
}

fn act(world: &mut HeadlessWorld, id: OrganismId, eat: bool) {
    let (channel, primitive, target) = if eat {
        (
            MotorChannel::Manipulation,
            HeadlessActionIds::EAT,
            Some(ActionTarget::new(
                Some(world.entity_id("food").unwrap()),
                None,
            )),
        )
    } else {
        (MotorChannel::Posture, ActionKind::Rest.canonical_id(), None)
    };
    let command = ChannelCommand::new(
        channel,
        primitive,
        target,
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(0.9).unwrap(),
        0,
    )
    .unwrap();
    let bundle = MotorCommandBundle::new(
        id,
        ExperienceSequenceId::new(1).unwrap(),
        world.tick(),
        vec![command],
    )
    .unwrap();
    let entity = world.organism_registry().get(id).unwrap().world_entity_id();
    let receipt = world
        .apply_registered_motor_bundle(&bundle, entity)
        .unwrap();
    assert!(receipt.succeeded);
}

fn taste(world: &mut HeadlessWorld) -> f32 {
    let bio = *world
        .organism_registry()
        .get(OrganismId(1))
        .unwrap()
        .biochemistry();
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

fn save(world: &HeadlessWorld) -> PortableSaveFile {
    PortableSaveFile::from_headless_world(
        "taste",
        world,
        RuntimeConfig::deterministic_default(921, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        vec![],
    )
    .unwrap()
}

#[test]
fn taste_expires_after_next_perception_and_failed_ingestion_does_not_refresh_it() {
    let mut world = fixture();
    assert_eq!(taste(&mut world), 0.0);
    act(&mut world, OrganismId(1), true);
    world.try_advance_tick().unwrap();
    let at_next_tick = taste(&mut world);
    assert!(at_next_tick > 0.0);
    // Re-reading perception is observational; it must not consume or prolong taste.
    assert_eq!(taste(&mut world), at_next_tick);
    let food = world.entity_id("food").unwrap();
    let failed = world
        .apply_command(&HeadlessWorldCommand::eat(OrganismId(1), food).unwrap())
        .unwrap();
    assert!(!failed.execution.succeeded);
    world.try_advance_tick().unwrap();
    assert_eq!(taste(&mut world), 0.0);
    assert!(save(&world).world.ingestion_observations.is_empty());
    for _ in 0..3 {
        world.try_advance_tick().unwrap();
    }
    assert_eq!(taste(&mut world), 0.0);
}

#[test]
fn legacy_saves_without_observations_remain_loadable_and_new_invalid_samples_fail() {
    let mut world = fixture();
    let mut legacy = serde_json::to_value(save(&world)).unwrap();
    legacy["world"]
        .as_object_mut()
        .unwrap()
        .remove("ingestion_observations");
    let decoded: PortableSaveFile = serde_json::from_value(legacy).unwrap();
    assert_eq!(taste(&mut decoded.restore_headless_world().unwrap()), 0.0);
    act(&mut world, OrganismId(1), true);
    world.try_advance_tick().unwrap();
    for sample in [
        IngestionObservation {
            ingested_at: Tick(world.tick().raw() + 1),
            taste: 0.4,
        },
        IngestionObservation {
            ingested_at: Tick(0),
            taste: 1.1,
        },
        IngestionObservation {
            ingested_at: Tick(0),
            taste: f32::NAN,
        },
    ] {
        let mut invalid = save(&world);
        invalid.world.ingestion_observations.insert(1, sample);
        assert!(invalid.restore_headless_world().is_err());
    }
    let mut invalid = save(&world);
    let sample = invalid.world.ingestion_observations.remove(&1).unwrap();
    invalid.world.ingestion_observations.insert(999, sample);
    assert!(invalid.restore_headless_world().is_err());
}
