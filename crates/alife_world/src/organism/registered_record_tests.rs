use super::*;
use alife_core::{BrainCapacityClass, FoundationGeneticIdentity};

fn record(id: u64) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        81_000 + id,
        FoundationGeneticIdentity::new(100 + id, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    WorldOrganismRecord::newborn(
        OrganismId(id),
        WorldEntityId(100 + id),
        genome.clone(),
        genome.express().unwrap(),
        Tick::ZERO,
    )
    .unwrap()
}

fn registry() -> WorldOrganismRegistry {
    WorldOrganismRegistry::from_exact_records([record(1), record(2)]).unwrap()
}

fn cached(registry: &WorldOrganismRegistry, id: u64) -> bool {
    registry.records_by_organism[&id].is_validated()
}

#[test]
fn registry_record_proof_invalidates_on_every_mutable_dereference() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<WorldOrganismRegistry>();
    for field in 0..9 {
        let mut registry = registry();
        registry.validate_contract().unwrap();
        assert!(cached(&registry, 1) && cached(&registry, 2));
        let before = serde_json::to_vec(registry.get(OrganismId(1)).unwrap()).unwrap();
        let peer = registry.records_by_organism.get_mut(&2).unwrap();
        // Shared methods on an exclusive wrapper still cannot change state.
        peer.biochemistry();
        peer.embodiment();
        assert!(peer.is_validated());
        match field {
            0 => peer.biochemistry.body.energy = f32::NAN,
            1 => peer.organism_id = OrganismId(3),
            2 => peer.world_entity_id = WorldEntityId(103),
            3 => peer.birth_tick = Tick::new(1),
            4 => peer.state_graph.body_biochemistry.content_digest[0] ^= 1,
            5 => peer.cognitive_energy_debit = -1.0,
            6 => peer.sleep_phase_tick = Tick::new(1),
            7 => {
                peer.lifecycle = OrganismLifecycle::Dead {
                    death_tick: Tick::new(1),
                }
            }
            _ => peer.archive.birth_manifest_digest = Some(Blake3Digest::from_bytes([3; 32])),
        }
        assert!(!peer.is_validated());
        let uncached = registry.get(OrganismId(2)).unwrap().validate_contract();
        assert!(uncached.is_err(), "field {field}");
        assert_eq!(
            registry.validate_contract(),
            uncached.map_err(OrganismRegistryError::from)
        );
        assert!(cached(&registry, 1));
        assert_eq!(
            serde_json::to_vec(registry.get(OrganismId(1)).unwrap()).unwrap(),
            before
        );
    }
}
