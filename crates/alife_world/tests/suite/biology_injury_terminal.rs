//! Injury/repair ordering through canonical production motor biology.
use alife_core::*;
use alife_world::*;

use crate::fx;

fn idle(world: &mut HeadlessWorld, id: OrganismId, entity: WorldEntityId) {
    let b = fx::bundle(id, world.tick(), MotorChannel::Posture, ActionKind::Idle.canonical_id(), None);
    let receipt = world.apply_registered_motor_bundle(&b, entity).unwrap();
    assert!(receipt.succeeded && receipt.body_event.damage > 0.0);
    world.try_advance_tick().unwrap();
}

#[test]
fn sustained_hazard_reaches_health_death_before_energy_exhaustion() {
    let mut world = fx::phase3_game(240_824, 1).world;
    let (id, entity) = world.organism_entity_ids()[0];
    let hazard = world.entity_id("hazard-01").unwrap();
    world.editor_move_object(hazard, world.entity(entity).unwrap().position).unwrap();
    for _ in 0..300 {
        idle(&mut world, id, entity);
        if !world.organism_registry().get(id).unwrap().lifecycle().is_alive() {
            break;
        }
    }
    let rec = world.organism_registry().get(id).unwrap();
    assert!(
        rec.biochemistry().body.energy > 0.0 && rec.biochemistry().body.health == 0.0 && !rec.lifecycle().is_alive()
    );
}

#[test]
fn injury_save_reload_reaches_the_same_terminal_state_and_stays_dead() {
    let game = fx::phase3_game(240_824, 1);
    let mut uninterrupted = game.world;
    let (id, entity) = uninterrupted.organism_entity_ids()[0];
    let hazard = uninterrupted.entity_id("hazard-01").unwrap();
    uninterrupted.editor_move_object(hazard, uninterrupted.entity(entity).unwrap().position).unwrap();
    for _ in 0..80 {
        idle(&mut uninterrupted, id, entity);
    }
    let roundtrip = |w: &HeadlessWorld| {
        fx::roundtrip_world(
            "injury-terminal-ordering",
            w,
            BrainScaleTier::Nano512,
            fx::sync_creatures(w, &game.creatures),
        )
    };
    let mut restored = roundtrip(&uninterrupted);
    for _ in 80..300 {
        assert_eq!(restored.canonical_signature_digest().unwrap(), uninterrupted.canonical_signature_digest().unwrap());
        if !uninterrupted.organism_registry().get(id).unwrap().lifecycle().is_alive() {
            break;
        }
        idle(&mut uninterrupted, id, entity);
        idle(&mut restored, id, entity);
    }
    assert!(!restored.organism_registry().get(id).unwrap().lifecycle().is_alive());
    assert_eq!(restored.canonical_signature_digest().unwrap(), uninterrupted.canonical_signature_digest().unwrap());
    let mut dead_restored = roundtrip(&restored);
    assert_eq!(dead_restored.canonical_signature_digest().unwrap(), restored.canonical_signature_digest().unwrap());
    dead_restored.try_advance_tick().unwrap();
    let rec = dead_restored.organism_registry().get(id).unwrap();
    assert!(!rec.lifecycle().is_alive() && rec.biochemistry().body.health == 0.0);
}
