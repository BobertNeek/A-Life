use alife_core::{
    BiochemistryState, Blake3Digest, BodyEventDelta, BrainCapacityClass, BrainScaleTier,
    CreatureGenome, FoundationGeneticIdentity, OrganismId, Tick, Vec3f, WorldEntityId,
};
use alife_world::{
    persistence::{AssetManifest, PortableSaveFile, RuntimeConfig},
    HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord,
};

fn record(organism_id: u64, world_entity_id: u64) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xE10_3300_u64.wrapping_add(organism_id),
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let biochemistry = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    WorldOrganismRecord::new(
        OrganismId(organism_id),
        WorldEntityId(world_entity_id),
        genome,
        phenotype,
        biochemistry,
        Tick::ZERO,
    )
    .unwrap()
}

fn save(world: &HeadlessWorld) -> PortableSaveFile {
    PortableSaveFile::from_headless_world(
        "task-4-3a1-allocator",
        world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn canonical_signature_distinguishes_same_seed_wrong_and_later_worlds() {
    let original = HeadlessScenarioBuilder::new(44_001)
        .agent("resident", OrganismId(1), Vec3f::ZERO)
        .food("resource", Vec3f::new(2.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let exact_clone = original.clone();
    let wrong_world = HeadlessScenarioBuilder::new(44_001)
        .agent("resident", OrganismId(1), Vec3f::ZERO)
        .food("resource", Vec3f::new(3.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let mut later_world = original.clone();
    later_world.advance_tick();

    assert_eq!(
        original.canonical_signature_digest().unwrap(),
        exact_clone.canonical_signature_digest().unwrap()
    );
    assert_ne!(
        original.canonical_signature_digest().unwrap(),
        wrong_world.canonical_signature_digest().unwrap()
    );
    assert_ne!(
        original.canonical_signature_digest().unwrap(),
        later_world.canonical_signature_digest().unwrap()
    );
}

#[test]
fn organism_allocator_round_trip_preserves_retired_high_id_and_legacy_derives_max_plus_one() {
    let mut current = HeadlessScenarioBuilder::new(44_006)
        .agent("resident", OrganismId(900), Vec3f::ZERO)
        .build()
        .unwrap();
    let resident = current.entity_id("resident").unwrap();
    let mut dead = record(900, resident.raw());
    dead.advance_biology(Tick::new(1), BodyEventDelta::zero())
        .unwrap();
    dead.mark_dead(Tick::new(1)).unwrap();
    dead.link_birth_manifest(Blake3Digest::from_bytes([1; 32]))
        .unwrap();
    dead.link_life_manifest(Blake3Digest::from_bytes([2; 32]))
        .unwrap();
    current.register_organism_record(dead).unwrap();
    let mut habitats = current.habitat_authority().clone();
    habitats
        .register_creature(
            OrganismId(900),
            alife_world::HabitatId::DEFAULT_WILD,
            Tick::ZERO,
        )
        .unwrap();
    current.replace_habitat_authority(habitats).unwrap();
    current.retire_dead_organism(OrganismId(900)).unwrap();
    assert!(current
        .habitat_authority()
        .membership(OrganismId(900))
        .is_none());

    let current_save = save(&current);
    assert_eq!(current_save.world.next_organism_id, 901);
    let restored = PortableSaveFile::from_json_str(&serde_json::to_string(&current_save).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(save(&restored).world.next_organism_id, 901);

    let legacy_world = HeadlessScenarioBuilder::new(44_007)
        .agent("resident", OrganismId(900), Vec3f::ZERO)
        .build()
        .unwrap();
    let mut legacy = serde_json::to_value(save(&legacy_world)).unwrap();
    legacy["world"]
        .as_object_mut()
        .unwrap()
        .remove("next_organism_id");
    let restored_legacy = PortableSaveFile::from_json_str(&legacy.to_string())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(save(&restored_legacy).world.next_organism_id, 901);
}
