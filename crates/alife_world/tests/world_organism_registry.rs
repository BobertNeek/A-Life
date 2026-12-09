use alife_core::{
    Blake3Digest, BodyEventDelta, BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity,
    GenomeId, LineageId, OrganismId, Tick, WorldEntityId,
};
use alife_world::{
    OrganismLifecycle, OrganismRegistryError, WorldOrganismRecord, WorldOrganismRegistry,
};

fn record(organism_id: u64, world_entity_id: u64) -> WorldOrganismRecord {
    record_at(organism_id, world_entity_id, Tick::ZERO)
}

fn record_at(organism_id: u64, world_entity_id: u64, birth_tick: Tick) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xE10_3100 + organism_id,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    WorldOrganismRecord::newborn(
        OrganismId(organism_id),
        WorldEntityId(world_entity_id),
        genome,
        phenotype,
        birth_tick,
    )
    .unwrap()
}

fn digest(byte: u8) -> Blake3Digest {
    Blake3Digest::from_bytes([byte; 32])
}

fn malformed_record(
    record: WorldOrganismRecord,
    mutate: impl FnOnce(&mut serde_json::Value),
) -> WorldOrganismRecord {
    let mut value = serde_json::to_value(record).unwrap();
    mutate(&mut value);
    serde_json::from_value(value).unwrap()
}

#[test]
fn registry_insert_rejects_identity_and_exact_expression_mismatches() {
    let phenotype_mismatch = malformed_record(record(1, 101), |value| {
        value["phenotype"]["source_genome_id"] = serde_json::json!(GenomeId(2));
    });
    let lineage_mismatch = malformed_record(record(2, 102), |value| {
        value["phenotype"]["lineage_id"] = serde_json::json!(LineageId(3));
    });
    let biochemistry_mismatch = malformed_record(record(3, 103), |value| {
        value["biochemistry"]["source_genome_id"] = serde_json::json!(GenomeId(4));
    });
    let expression_mismatch = malformed_record(record(4, 104), |value| {
        let size_scale = value["phenotype"]["body"]["size_scale"].as_f64().unwrap();
        value["phenotype"]["body"]["size_scale"] = serde_json::json!(size_scale + 0.01);
    });

    for invalid in [
        phenotype_mismatch,
        lineage_mismatch,
        biochemistry_mismatch,
        expression_mismatch,
    ] {
        let mut registry = WorldOrganismRegistry::default();
        assert!(matches!(
            registry.insert(invalid),
            Err(OrganismRegistryError::InvalidRecord(_))
        ));
        assert!(registry.is_empty());
    }
}

#[test]
fn duplicate_ids_are_rejected_without_corrupting_either_index() {
    let mut registry = WorldOrganismRegistry::default();
    registry.insert(record(1, 101)).unwrap();

    assert!(registry.insert(record(1, 102)).is_err());
    assert!(registry
        .get_by_world_entity_id(WorldEntityId(102))
        .is_none());
    assert_eq!(
        registry.get(OrganismId(1)).unwrap().world_entity_id(),
        WorldEntityId(101)
    );

    assert!(registry.insert(record(2, 101)).is_err());
    assert!(registry.get(OrganismId(2)).is_none());
    assert_eq!(
        registry
            .get_by_world_entity_id(WorldEntityId(101))
            .unwrap()
            .organism_id(),
        OrganismId(1)
    );
    registry.validate_contract().unwrap();
}

#[test]
fn lifecycle_and_archive_links_enforce_ordering_without_revival() {
    let mut organism = record_at(1, 101, Tick(5));
    let birth_manifest = digest(1);
    let life_manifest = digest(2);

    assert!(organism.link_life_manifest(life_manifest).is_err());
    assert!(organism.mark_dead(Tick(4)).is_err());
    assert!(matches!(organism.lifecycle(), OrganismLifecycle::Alive));

    organism.mark_dead(Tick(5)).unwrap();
    assert!(organism.mark_dead(Tick(6)).is_err());
    assert!(organism.link_life_manifest(life_manifest).is_err());

    organism.link_birth_manifest(birth_manifest).unwrap();
    organism.link_life_manifest(life_manifest).unwrap();
    assert_eq!(
        organism.archive().birth_manifest_digest(),
        Some(birth_manifest)
    );
    assert_eq!(
        organism.archive().life_manifest_digest(),
        Some(life_manifest)
    );
    assert!(organism.validate_contract().is_ok());

    let live_with_life = malformed_record(record(2, 102), |value| {
        value["archive"]["life_manifest_digest"] = serde_json::to_value(life_manifest).unwrap();
    });
    assert!(live_with_life.validate_contract().is_err());
}

#[test]
fn dead_registry_rejects_both_biology_paths_without_mutating_biology() {
    let organism_id = OrganismId(1);
    let mut registry = WorldOrganismRegistry::default();
    registry.insert(record(1, 101)).unwrap();
    registry
        .advance_biology(organism_id, Tick(3), BodyEventDelta::zero())
        .unwrap();
    registry.mark_dead(organism_id, Tick(3)).unwrap();
    let before = *registry.get(organism_id).unwrap().biochemistry();

    let mut closure_called = false;
    let narrow_result = registry.with_biology_mut(organism_id, |biology| {
        closure_called = true;
        biology.body.energy = 0.0;
        Ok(())
    });

    assert_eq!(
        narrow_result,
        Err(OrganismRegistryError::DeadOrganism(organism_id))
    );
    assert!(!closure_called);
    assert_eq!(*registry.get(organism_id).unwrap().biochemistry(), before);

    let forwarding_result = registry.advance_biology(
        organism_id,
        Tick(4),
        BodyEventDelta {
            energy: -0.25,
            ..BodyEventDelta::zero()
        },
    );
    assert_eq!(
        forwarding_result,
        Err(OrganismRegistryError::DeadOrganism(organism_id))
    );
    assert_eq!(*registry.get(organism_id).unwrap().biochemistry(), before);
    registry.validate_contract().unwrap();
}

#[test]
fn biology_mutation_rolls_back_when_the_resulting_biology_is_invalid() {
    let organism_id = OrganismId(1);
    let mut registry = WorldOrganismRegistry::default();
    registry.insert(record(1, 101)).unwrap();
    let before = *registry.get(organism_id).unwrap().biochemistry();

    let result = registry.with_biology_mut(organism_id, |biology| {
        biology.body.energy = f32::NAN;
        Ok(())
    });

    assert!(matches!(
        result,
        Err(OrganismRegistryError::InvalidRecord(_))
    ));
    assert_eq!(*registry.get(organism_id).unwrap().biochemistry(), before);
    registry.validate_contract().unwrap();
}
