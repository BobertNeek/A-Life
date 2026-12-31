use alife_core::{BiochemicalSourceLocus, BrainScaleTier, FoundationWeightAsset, SensorProfile};
use alife_world::{
    create_canonical_new_game, create_canonical_new_game_builtin_n2048, create_canonical_render_benchmark,
    create_canonical_rendered_performance_cohort, CanonicalNewGameConfig, PlayerFamiliarityBand, PlayerInteractionV1,
    PresentationEvidence,
};

use crate::fx;

#[test]
fn player_familiarity_builds_on_pet_and_praise_erodes_on_scold_and_slap_and_survives_save() {
    let game = fx::phase3_game(240_824, 1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let pos = world.entity(entity).unwrap().position;
    assert_eq!(world.last_player_familiarity(organism), None);
    assert!(matches!(world.presentation_snapshot().organisms.remove(0).familiarity, PresentationEvidence::Unknown));

    world.queue_player_interaction_v1(organism, pos, PlayerInteractionV1::Pet).unwrap();
    assert_eq!(world.last_player_familiarity(organism), None);
    let mut last_tick = world.try_advance_tick().unwrap();
    let rec = world.last_player_familiarity(organism).unwrap();
    assert!(
        (rec.value - 0.06).abs() < 1e-4
            && rec.last_interaction_tick == last_tick
            && rec.interactions == 1
            && rec.band() == PlayerFamiliarityBand::Stranger
    );

    for (kind, expected_val, interactions, band) in [
        (PlayerInteractionV1::Praise, 0.10_f32, 2, PlayerFamiliarityBand::Stranger),
        (PlayerInteractionV1::Scold, 0.0, 3, PlayerFamiliarityBand::Stranger),
        (PlayerInteractionV1::Slap, -0.15, 4, PlayerFamiliarityBand::Uneasy),
    ] {
        world.queue_player_interaction_v1(organism, pos, kind).unwrap();
        last_tick = world.try_advance_tick().unwrap();
        let rec = world.last_player_familiarity(organism).unwrap();
        assert!((rec.value - expected_val).abs() < 1e-4 && rec.interactions == interactions && rec.band() == band);
    }
    let record = world.last_player_familiarity(organism).unwrap();
    match world.presentation_snapshot().organisms.remove(0).familiarity {
        PresentationEvidence::Observed { value, tick } => assert_eq!((value, tick), (record, last_tick)),
        PresentationEvidence::Unknown => panic!("expected observed familiarity"),
    }
    let restored = fx::roundtrip_world(
        "familiarity",
        &world,
        BrainScaleTier::Nano512,
        fx::sync_creatures(&world, &game.creatures),
    );
    assert_eq!(restored.last_player_familiarity(organism), Some(record));
}

#[test]
fn canonical_new_game_binds_exact_populations_deterministically_and_checks_foundation() {
    for population in [1, 4, 6, 8] {
        let game = fx::phase3_game(240_824, population);
        let n = usize::from(population);
        assert_eq!(
            (
                game.receipt.requested_population,
                game.world.organism_registry().len(),
                game.creatures.len(),
                game.receipt.founders.len()
            ),
            (population, n, n, n)
        );
        for founder in &game.receipt.founders {
            let record = game.world.organism_registry().get(founder.organism_id).unwrap();
            record.validate_contract().unwrap();
            assert_eq!(
                (record.genome().id, record.phenotype().source_genome_id),
                (founder.genome_id, founder.genome_id)
            );
            assert!(record
                .phenotype()
                .chemistry
                .biochemical
                .emitters()
                .iter()
                .any(|e| e.source == BiochemicalSourceLocus::HealthDeficit));
            assert_eq!(
                (record.state_graph().organism_id, record.embodiment().entity_id()),
                (founder.organism_id, founder.world_entity_id)
            );
            assert!(game.world.habitat_authority().membership(founder.organism_id).is_some());
        }
        if population == 6 {
            let second = fx::phase3_game(240_824, 6);
            assert_eq!((game.receipt, game.creatures), (second.receipt, second.creatures));
            assert_eq!(
                game.world.canonical_signature_digest().unwrap(),
                second.world.canonical_signature_digest().unwrap()
            );
        }
    }
    let privileged = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    assert!(create_canonical_new_game(&CanonicalNewGameConfig::phase3(240_824, 6).unwrap(), &privileged).is_err());
}

#[test]
fn builtin_n512_n2048_and_rendered_cohort_support_grounded_terrain_vision_while_keeping_legacy_defaults() {
    assert_eq!(
        CanonicalNewGameConfig::phase3(240_832, 2).unwrap().sensor_profile,
        SensorProfile::GroundedObjectSlotsV1
    );
    assert_eq!(create_canonical_render_benchmark(240_832).unwrap().creatures.len(), 50);

    let mut n512_cfg = CanonicalNewGameConfig::phase3(240_832, 2).unwrap();
    n512_cfg.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let n512_f = FoundationWeightAsset::builtin_nano512_v1(n512_cfg.sensor_profile).unwrap();
    assert_eq!(create_canonical_new_game(&n512_cfg, &n512_f).unwrap().creatures.len(), 2);

    let n2048_f = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedTerrainVisionV1).unwrap();
    let mut n2048_cfg = n512_cfg;
    n2048_cfg.brain_class = BrainScaleTier::Standard2048;
    let n2048_game = create_canonical_new_game_builtin_n2048(&n2048_cfg, &n2048_f).unwrap();
    assert_eq!(n2048_game.creatures.len(), 2);
    assert!(n2048_game.world.organism_registry().iter().all(|r| r.genome().n2048_foundation_candidate.is_none()));

    let mut cohort_cfg = CanonicalNewGameConfig::rendered_performance(240_832, 10).unwrap();
    cohort_cfg.brain_class = BrainScaleTier::Standard2048;
    cohort_cfg.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let cohort = create_canonical_rendered_performance_cohort(&cohort_cfg, &n2048_f).unwrap();
    assert_eq!(cohort.creatures.len(), 10);
    assert!(cohort.world.organism_registry().iter().all(|r| r.genome().n2048_foundation_candidate.is_none()));
}
