use alife_core::{BrainScaleTier, FoundationWeightAsset};
use alife_game_app::{GpuLiveBrainRuntime, LiveBrainCausalStage};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_world::{create_canonical_new_game, CanonicalNewGameConfig, WorldObjectKind};

const MAX_SLEEP_TO_ORDINARY_TICKS: usize = 384;

#[test]
fn ordinary_gpu_tick_reaches_registered_transaction_and_applies_contact_hazard() {
    // The nursery island keeps hazards away from newborns. Place the canonical
    // world's hazard deliberately so this exercises a real contact transaction.
    let seed = 240_825;
    let config = CanonicalNewGameConfig::phase3(seed, 4).unwrap();
    let asset = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let game = create_canonical_new_game(&config, &asset).unwrap();
    let resource_founder = &game.receipt.founders[0];
    let hazard_founder = &game.receipt.founders[1];
    let mut initial = game.world;
    // Damage can injure at birth. The inherited cortisol emitter needs the
    // first developmental update before it can respond to that injury.
    for _ in 0..alife_core::BiochemistryCadence::early_mammal().development_ticks {
        initial.try_advance_tick().unwrap();
    }
    let biology = initial.organism_registry().get(hazard_founder.organism_id).unwrap().biochemistry();
    assert!(biology.development.biochemical_expression > 0.0);
    let food = initial.entity_id("food-01").expect("one canonical resource");
    let hazard = initial.entity_id("hazard-01").expect("one canonical hazard");
    assert_eq!(initial.object_snapshots().iter().filter(|object| object.kind == WorldObjectKind::Hazard).count(), 1);
    for (item, founder) in [(food, resource_founder), (hazard, hazard_founder)] {
        let position = initial.entity(founder.world_entity_id).unwrap().position;
        initial.editor_move_object(item, position).unwrap();
        assert_eq!(initial.entity(item).unwrap().position, position);
    }
    let mut runtime = GpuLiveBrainRuntime::new_profiled(
        GpuClosedLoopBackend::new_test_session().unwrap(),
        initial,
        seed,
        BrainScaleTier::Nano512,
        config.sensor_profile,
    )
    .unwrap();
    for _ in 0..MAX_SLEEP_TO_ORDINARY_TICKS {
        let before = runtime.world_snapshot();
        let summaries = runtime.tick().expect("ordinary production GPU tick");
        let Some(hazard_summary) = summaries.iter().find(|summary| {
            summary.organism_id == hazard_founder.organism_id
                && summary.causal_stages.contains(&LiveBrainCausalStage::ExecuteAction)
        }) else {
            continue;
        };
        let resource_summary = summaries
            .iter()
            .find(|summary| summary.organism_id == resource_founder.organism_id)
            .expect("resource-contacted founder must share the ordinary GPU batch");
        assert!(resource_summary.causal_stages.contains(&LiveBrainCausalStage::ExecuteAction));
        assert!(resource_summary.patch_sealed);
        assert!(hazard_summary.patch_sealed);
        let after = runtime.world_snapshot();
        let biology_before = before
            .organism_registry()
            .get(hazard_founder.organism_id)
            .expect("hazard-contacted founder before tick")
            .biochemistry();
        let biology_after = after
            .organism_registry()
            .get(hazard_founder.organism_id)
            .expect("hazard-contacted founder after tick")
            .biochemistry();
        assert!(biology_after.body.health < biology_before.body.health);
        assert!(biology_after.body.injury > biology_before.body.injury);
        assert!(biology_after.homeostasis.drives.pain > biology_before.homeostasis.drives.pain);
        assert!(biology_after.homeostasis.hormones.cortisol > biology_before.homeostasis.hormones.cortisol);
        assert!(after
            .organism_registry()
            .get(hazard_founder.organism_id)
            .expect("contacted founder remains registered")
            .lifecycle()
            .is_alive());
        return;
    }

    panic!("canonical newborns did not reach one ordinary production GPU action transaction");
}
