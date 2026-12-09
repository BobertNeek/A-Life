use alife_core::*;
use alife_world::*;

fn fixture() -> HeadlessWorld {
    fixture_with_distance_gain(6.0)
}

fn fixture_with_distance_gain(gain: f32) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(921)
        .agent("a", OrganismId(1), Vec3f::ZERO)
        .build()
        .unwrap();
    let mut genome = CreatureGenome::early_mammal_founder(
        922,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    genome.brain.construction.maternal_distance_gain = gain;
    genome.brain.construction.paternal_distance_gain = gain;
    let phenotype = genome.express().unwrap();
    let record = WorldOrganismRecord::newborn(
        OrganismId(1),
        world.entity_id("a").unwrap(),
        genome,
        phenotype,
        Tick::ZERO,
    )
    .unwrap();
    world.register_organism_record(record).unwrap();
    world
}

fn restore(world: &HeadlessWorld) -> HeadlessWorld {
    let save = PortableSaveFile::from_headless_world(
        "pulse",
        world,
        RuntimeConfig::deterministic_default(921, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        vec![],
    )
    .unwrap();
    PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap()
}

#[test]
fn exact_world_state_retains_a_pulse_and_consumes_it_during_idle_or_sleep_biology() {
    let mut world = fixture();
    let mut record = world
        .organism_registry()
        .get(OrganismId(1))
        .unwrap()
        .clone();
    let compiler_identity = record.phenotype().clone();
    record
        .stage_prediction_residual_pulse(ExperienceSequenceId::new(1).unwrap(), 7, 0.9, 1.0)
        .unwrap();
    world.replace_organism_record_exact(record).unwrap();
    let mut restored = restore(&world);
    assert_eq!(
        serde_json::to_vec(world.organism_registry().get(OrganismId(1)).unwrap()).unwrap(),
        serde_json::to_vec(restored.organism_registry().get(OrganismId(1)).unwrap()).unwrap()
    );
    world.try_advance_tick().unwrap();
    restored.try_advance_tick().unwrap();
    assert_eq!(
        world
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .biochemistry(),
        restored
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .biochemistry()
    );
    assert!(serde_json::to_value(
        restored
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .biochemistry()
    )
    .unwrap()
    .get("pending_prediction_residual")
    .is_none());
    let mut after_consumption = restore(&restored);
    restored.try_advance_tick().unwrap();
    after_consumption.try_advance_tick().unwrap();
    assert_eq!(
        restored
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .biochemistry(),
        after_consumption
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .biochemistry()
    );
    assert_eq!(
        after_consumption
            .organism_registry()
            .get(OrganismId(1))
            .unwrap()
            .phenotype(),
        &compiler_identity
    );
}
