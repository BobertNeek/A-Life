use alife_core::{Blake3Digest, BodyEventDelta, BrainScaleTier, OrganismId, Tick, Vec3f};
use alife_world::{persistence::PortableSaveFile, HabitatId, HeadlessScenarioBuilder};

use crate::fx;

#[test]
fn canonical_signature_distinguishes_same_seed_wrong_and_later_worlds() {
    let original = HeadlessScenarioBuilder::new(44_001)
        .agent("resident", OrganismId(1), Vec3f::ZERO)
        .food("resource", Vec3f::new(2.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let wrong = HeadlessScenarioBuilder::new(44_001)
        .agent("resident", OrganismId(1), Vec3f::ZERO)
        .food("resource", Vec3f::new(3.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let mut later = original.clone();
    later.advance_tick();
    assert_eq!(original.canonical_signature_digest().unwrap(), original.clone().canonical_signature_digest().unwrap());
    assert_ne!(original.canonical_signature_digest().unwrap(), wrong.canonical_signature_digest().unwrap());
    assert_ne!(original.canonical_signature_digest().unwrap(), later.canonical_signature_digest().unwrap());
}

#[test]
fn organism_allocator_round_trip_preserves_retired_high_id_and_requires_counter() {
    let mut current =
        HeadlessScenarioBuilder::new(44_006).agent("resident", OrganismId(900), Vec3f::ZERO).build().unwrap();
    fx::register_founder(&mut current, 0xE10_3300_u64.wrapping_add(900), OrganismId(900), "resident");
    let mut dead = current.organism_registry().get(OrganismId(900)).unwrap().clone();
    dead.advance_biology(Tick::new(1), BodyEventDelta::zero()).unwrap();
    dead.mark_dead(Tick::new(1)).unwrap();
    dead.link_birth_manifest(Blake3Digest::from_bytes([1; 32])).unwrap();
    dead.link_life_manifest(Blake3Digest::from_bytes([2; 32])).unwrap();
    current.replace_organism_record_exact(dead).unwrap();
    let mut habitats = current.habitat_authority().clone();
    habitats.register_creature(OrganismId(900), HabitatId::DEFAULT_WILD, Tick::ZERO).unwrap();
    current.replace_habitat_authority(habitats).unwrap();
    current.retire_dead_organism(OrganismId(900)).unwrap();
    assert!(current.habitat_authority().membership(OrganismId(900)).is_none());

    let current_save = fx::save_world("task-4-3a1-allocator", &current, BrainScaleTier::Nano512, vec![]);
    assert_eq!(current_save.world.next_organism_id, 901);
    let restored = fx::roundtrip_world("task-4-3a1-allocator", &current, BrainScaleTier::Nano512, vec![]);
    assert_eq!(
        fx::save_world("task-4-3a1-allocator", &restored, BrainScaleTier::Nano512, vec![]).world.next_organism_id,
        901
    );

    let mut incomplete = serde_json::to_value(current_save).unwrap();
    incomplete["world"].as_object_mut().unwrap().remove("next_organism_id");
    assert!(PortableSaveFile::from_json_str(&incomplete.to_string()).is_err());
}
