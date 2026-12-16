use alife_core::{FoundationWeightAsset, SensorProfile, Tick};
use alife_world::{create_canonical_new_game, CanonicalNewGameConfig};

fn phase3_game(population: u16) -> alife_world::CanonicalNewGame {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(&CanonicalNewGameConfig::phase3(240_824, population).unwrap(), &foundation).unwrap()
}

#[test]
fn player_familiarity_builds_on_pet_and_praise_erodes_on_scold_and_slap_and_survives_save() {
    use alife_world::{PlayerFamiliarityBand, PlayerInteractionV1, PresentationEvidence};
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    // No record before any care is unknown, not a confirmed absence:
    // a save from before familiarity existed reads exactly the same way.
    assert_eq!(world.last_player_familiarity(organism), None);
    assert!(matches!(world.presentation_snapshot().organisms.remove(0).familiarity, PresentationEvidence::Unknown));
    // A pet is felt on the tick that consumes it, not on the queue.
    world.queue_player_interaction_v1(organism, position, PlayerInteractionV1::Pet).unwrap();
    assert_eq!(world.last_player_familiarity(organism), None);
    let tick = world.try_advance_tick().unwrap();
    let record = world.last_player_familiarity(organism).expect("pet familiarity");
    // The ticks between interactions decay the stored value by ~1e-5
    // per tick; the 1e-4 tolerance absorbs that without hiding a delta.
    assert!((record.value - 0.06).abs() < 1e-4);
    assert_eq!(record.last_interaction_tick, tick);
    assert_eq!(record.interactions, 1);
    assert_eq!(record.band(), PlayerFamiliarityBand::Stranger);
    // Praise adds on top of the pet.
    world.queue_player_interaction_v1(organism, position, PlayerInteractionV1::Praise).unwrap();
    world.try_advance_tick().unwrap();
    let record = world.last_player_familiarity(organism).expect("praise familiarity");
    assert!((record.value - 0.10).abs() < 1e-4);
    assert_eq!(record.interactions, 2);
    // A scold costs more than a praise built: the asymmetry is the point.
    world.queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold).unwrap();
    world.try_advance_tick().unwrap();
    let record = world.last_player_familiarity(organism).expect("scold familiarity");
    assert!((record.value - 0.0).abs() < 1e-4);
    assert_eq!(record.band(), PlayerFamiliarityBand::Stranger);
    // A slap drives it negative. The snapshot carries the same record
    // decayed to the snapshot tick (here the last interaction tick, so
    // the value is unchanged) and stamps the last interaction, not the
    // observation time.
    world.queue_player_interaction_v1(organism, position, PlayerInteractionV1::Slap).unwrap();
    let tick = world.try_advance_tick().unwrap();
    let record = world.last_player_familiarity(organism).expect("slap familiarity");
    assert!((record.value - -0.15).abs() < 1e-4);
    assert_eq!(record.band(), PlayerFamiliarityBand::Uneasy);
    assert_eq!(record.interactions, 4);
    match world.presentation_snapshot().organisms.remove(0).familiarity {
        PresentationEvidence::Observed { value, tick: observed_tick } => {
            assert_eq!(value, record);
            assert_eq!(observed_tick, record.last_interaction_tick);
            assert_eq!(observed_tick, tick);
        }
        PresentationEvidence::Unknown => panic!("expected an observed familiarity record"),
    }
    // The record survives a save/load round trip with its tick and
    // count intact.
    let mut creatures = game.creatures;
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = alife_world::PortableSaveFile::from_headless_world(
        "familiarity",
        &world,
        alife_world::RuntimeConfig::deterministic_default(world.seed(), alife_core::BrainScaleTier::Nano512),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored = alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(restored.last_player_familiarity(organism), Some(record));
}

#[test]
fn first_meal_relieves_hunger_and_rewards_a_hatchling() {
    use alife_core::{BodyEventDelta, OrganismId};
    let game = phase3_game(2);
    let founder = game.world.organism_registry().get(OrganismId(1)).unwrap();
    let newborn = founder.biochemistry();
    let meal = BodyEventDelta { nutrition: 0.35, ..BodyEventDelta::zero() };
    let fed = newborn.advance(Tick(1), meal, founder.phenotype()).unwrap();
    let before = newborn.homeostasis;
    let after = fed.homeostasis;
    assert!(after.drives.hunger < before.drives.hunger);
    assert!(after.hormones.dopamine > before.hormones.dopamine);
    assert_eq!(after.drives.reproductive_drive, 0.0);
}

#[test]
fn canonical_new_game_binds_exact_populations_deterministically_and_checks_foundation() {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    for population in [1, 4, 6, 8] {
        let game =
            create_canonical_new_game(&CanonicalNewGameConfig::phase3(240_824, population).unwrap(), &foundation)
                .unwrap();
        assert_eq!(game.receipt.requested_population, population);
        assert_eq!(game.world.organism_registry().len(), usize::from(population));
        assert_eq!(game.creatures.len(), usize::from(population));
        assert_eq!(game.receipt.founders.len(), usize::from(population));
        for founder in &game.receipt.founders {
            let record = game.world.organism_registry().get(founder.organism_id).unwrap();
            record.validate_contract().unwrap();
            assert_eq!(record.genome().id, founder.genome_id);
            assert_eq!(record.phenotype().source_genome_id, founder.genome_id);
            assert!(record
                .phenotype()
                .chemistry
                .biochemical
                .emitters()
                .iter()
                .any(|emitter| emitter.source == alife_core::BiochemicalSourceLocus::HealthDeficit));
            assert_eq!(record.state_graph().organism_id, founder.organism_id);
            assert_eq!(record.embodiment().entity_id(), founder.world_entity_id);
            assert!(game.world.habitat_authority().membership(founder.organism_id).is_some());
        }
        if population != 6 {
            continue;
        }
        let second = phase3_game(6);
        assert_eq!(game.receipt, second.receipt);
        assert_eq!(game.creatures, second.creatures);
        assert_eq!(
            game.world.canonical_signature_digest().unwrap(),
            second.world.canonical_signature_digest().unwrap()
        );
    }
    let privileged = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let config = CanonicalNewGameConfig::phase3(240_824, 6).unwrap();
    assert!(create_canonical_new_game(&config, &privileged).is_err());
}
