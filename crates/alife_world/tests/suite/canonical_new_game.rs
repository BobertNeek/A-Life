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

#[test]
fn island_v2_exposes_grounded_object_slots_vs_terrain_vision_sensory_execution_mismatch() {
    use alife_core::{
        ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity, PhysicalContactKind, Vec3f,
    };
    use alife_world::{HeadlessActionIds, HeadlessWorldCommand, WorldEditorSpawnSpec, WorldObjectKind};

    let mut cfg = CanonicalNewGameConfig::phase3(240_831, 1).unwrap();
    cfg.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let foundation = FoundationWeightAsset::builtin_nano512_v1(cfg.sensor_profile).unwrap();
    let mut game = create_canonical_new_game(&cfg, &foundation).unwrap();
    game.world.enable_island_v2_for_new_game().unwrap();

    let (organism, agent_entity) = game.world.organism_entity_ids()[0];
    let agent_pos = game.world.entity(agent_entity).unwrap().position;
    let body_yaw = game.world.entity(agent_entity).unwrap().body_yaw;
    let forward = Vec3f::new(body_yaw.cos(), 0.0, body_yaw.sin());
    let backward = Vec3f::new(-body_yaw.cos(), 0.0, -body_yaw.sin());

    // Place an opaque wall directly ahead and food right behind it (> EAT_RADIUS, occluded),
    // plus a second food directly behind the creature's facing direction (outside directional FOV).
    // Keep all three closer than ambient nursery props so they enter the bounded candidate/slot windows.
    // Rays start at eye height (1 m). A low prop close to the feet can
    // sit wholly beneath the view to the food. Intersect that ray and keep
    // the wall and both food surfaces physically separate.
    let wall_pos = Vec3f::new(agent_pos.x + forward.x * 0.80, agent_pos.y, agent_pos.z + forward.z * 0.80);
    let occluded_food_pos = Vec3f::new(agent_pos.x + forward.x * 1.75, agent_pos.y, agent_pos.z + forward.z * 1.75);
    let behind_food_pos = Vec3f::new(agent_pos.x + backward.x * 1.35, agent_pos.y, agent_pos.z + backward.z * 1.35);
    // Also place a visible, out-of-reach food slightly off-axis in front of the creature (clear LOS, > EAT_RADIUS).
    let side_yaw = body_yaw + 0.85;
    let visible_far_food_pos =
        Vec3f::new(agent_pos.x + side_yaw.cos() * 1.45, agent_pos.y, agent_pos.z + side_yaw.sin() * 1.45);

    let wall = game
        .world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "test-wall".to_string(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position: wall_pos,
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.45,
            token_id: None,
        })
        .unwrap();
    let occluded_food = game
        .world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "test-occluded-food".to_string(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: occluded_food_pos,
            nutrition: 0.65,
            hazard_pain: 0.0,
            radius: 0.45,
            token_id: None,
        })
        .unwrap();
    let behind_food = game
        .world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "test-behind-food".to_string(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: behind_food_pos,
            nutrition: 0.65,
            hazard_pain: 0.0,
            radius: 0.45,
            token_id: None,
        })
        .unwrap();
    let visible_far_food = game
        .world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "test-visible-far-food".to_string(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: visible_far_food_pos,
            nutrition: 0.65,
            hazard_pain: 0.0,
            radius: 0.45,
            token_id: None,
        })
        .unwrap();
    for food_id in [occluded_food, visible_far_food] {
        let mut props = game.world.entity(food_id).unwrap().grounded_physical;
        props.chemical[2] = 0.6;
        game.world.set_grounded_physical_properties(food_id, props).unwrap();
    }
    // Place a touching-but-reachable warmth cue or inspect hearth warmth near the founder.
    let homeostasis = game.world.organism_registry().get(organism).unwrap().biochemistry().homeostasis;
    let tick = game.world.tick();

    // 1) Under GroundedObjectSlotsV1:
    //    - 360-degree & behind-wall objects leak into grounded_object_slots WITH per-object chemical[2].
    //    - visual_affordance, smell_chemistry, and tactile_contact stay all zero.
    let (slots_draft, slots_binding) = game
        .world
        .perception_frame_draft_with_bindings(organism, tick, SensorProfile::GroundedObjectSlotsV1, homeostasis)
        .unwrap();
    let slots_entities = slots_binding.unwrap().slot_entities();
    let occluded_slot_idx = slots_entities
        .iter()
        .position(|e| *e == occluded_food)
        .expect("GroundedObjectSlotsV1 leaks food behind an opaque wall into object slots");
    assert!(
        slots_entities.contains(&behind_food),
        "GroundedObjectSlotsV1 leaks food behind facing direction in 360 degrees"
    );
    assert!(
        slots_draft.grounded_object_slots()[occluded_slot_idx].chemical[2] > 0.0,
        "GroundedObjectSlotsV1 leaks per-object gustatory chemical[2] behind walls and out of reach"
    );
    assert!(
        slots_draft.sensory().channels.visual_affordance.iter().all(|&v| v == 0.0),
        "GroundedObjectSlotsV1 provides no terrain/obstacle vision fan"
    );
    assert!(
        slots_draft.sensory().channels.smell_chemistry.iter().all(|&v| v == 0.0),
        "GroundedObjectSlotsV1 provides no smell cues"
    );
    assert!(
        slots_draft.sensory().channels.tactile_contact.iter().all(|&v| v == 0.0),
        "GroundedObjectSlotsV1 provides no tactile/thermal cues"
    );
    assert!(
        !slots_draft.candidates().iter().any(|c| c.action_id == HeadlessActionIds::STEP_FORWARD),
        "GroundedObjectSlotsV1 lacks directional step/turn/look candidates"
    );

    // Meanwhile physical execution across the wall fails/has no contact.
    let occluded_eat = HeadlessWorldCommand::eat(organism, occluded_food).unwrap();
    let eat_result = game.world.apply_command(&occluded_eat).unwrap();
    assert!(!eat_result.execution.succeeded, "eating behind wall must fail execution");
    let occluded_inspect = ActionCommand::structured(
        organism,
        ActionKind::Inspect.canonical_id(),
        ActionKind::Inspect,
        ActionTarget::new(Some(occluded_food), None),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let inspect_result = game.world.apply_command(&occluded_inspect).unwrap();
    assert_eq!(inspect_result.execution.physical.contact, PhysicalContactKind::None);

    // 2) Under GroundedTerrainVisionV1:
    //    - Behind-wall and behind-facing objects are excluded by directional terrain LOS.
    //    - Visible out-of-reach food has chemical[2] reach-gated to 0.0.
    //    - Terrain vision fan, bilateral smell, and radiant warmth / tactile channels arrive.
    //    - Directional step/turn/look candidates are enumerated.
    let (terrain_draft, terrain_binding) = game
        .world
        .perception_frame_draft_with_bindings(organism, tick, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    let terrain_entities = terrain_binding.unwrap().slot_entities();
    assert!(!terrain_entities.contains(&occluded_food), "GroundedTerrainVisionV1 hides food occluded by a wall");
    assert!(!terrain_entities.contains(&behind_food), "GroundedTerrainVisionV1 hides food outside directional FOV");
    let visible_idx = terrain_entities
        .iter()
        .position(|e| *e == visible_far_food)
        .expect("visible clear-LOS food in front should be observed");
    assert_eq!(
        terrain_draft.grounded_object_slots()[visible_idx].chemical[2],
        0.0,
        "GroundedTerrainVisionV1 reach-gates per-object chemical[2]"
    );
    assert!(
        terrain_draft.sensory().channels.visual_affordance.iter().any(|&r| r > 0.0 && r < 1.0),
        "GroundedTerrainVisionV1 delivers solid-surface range readings for the wall ahead"
    );
    assert!(
        terrain_draft.sensory().channels.smell_chemistry.iter().any(|&v| v > 0.0),
        "GroundedTerrainVisionV1 delivers bilateral smell cues"
    );
    assert!(
        terrain_draft.sensory().channels.tactile_contact[3] > 0.0
            || terrain_draft.sensory().channels.tactile_contact[4] > 0.0,
        "GroundedTerrainVisionV1 delivers Island thermal cues (hearth warmth or ambient cold/hot)"
    );
    for expected_action in [
        HeadlessActionIds::STEP_FORWARD,
        HeadlessActionIds::TURN_LEFT,
        HeadlessActionIds::TURN_RIGHT,
        HeadlessActionIds::LOOK_LEFT,
        HeadlessActionIds::LOOK_RIGHT,
        HeadlessActionIds::LOOK_CENTER,
        HeadlessActionIds::HOLD_GAZE,
    ] {
        assert!(
            terrain_draft.candidates().iter().any(|c| c.action_id == expected_action),
            "GroundedTerrainVisionV1 should enumerate directional action {expected_action:?}"
        );
    }

    // The same target reappears without the barrier. This distinguishes
    // occlusion from a candidate limit or the target falling outside view.
    game.world.editor_remove_object(wall).unwrap();
    let (_, unobstructed) = game
        .world
        .perception_frame_draft_with_bindings(organism, tick, SensorProfile::GroundedTerrainVisionV1, homeostasis)
        .unwrap();
    assert!(unobstructed.unwrap().slot_entities().contains(&occluded_food));
}

#[test]
fn builtin_n512_n2048_and_rendered_cohort_support_grounded_terrain_vision_while_keeping_legacy_defaults() {
    use alife_core::BrainScaleTier;
    use alife_world::{
        create_canonical_new_game_builtin_n2048, create_canonical_render_benchmark,
        create_canonical_rendered_performance_cohort,
    };

    // Legacy default stays GroundedObjectSlotsV1 for existing callers and render benchmark.
    let default_cfg = CanonicalNewGameConfig::phase3(240_832, 2).unwrap();
    assert_eq!(default_cfg.sensor_profile, SensorProfile::GroundedObjectSlotsV1);
    let benchmark = create_canonical_render_benchmark(240_832).unwrap();
    assert_eq!(benchmark.creatures.len(), 50);

    // Built-in Nano512 accepts GroundedTerrainVisionV1.
    let mut n512_cfg = CanonicalNewGameConfig::phase3(240_832, 2).unwrap();
    n512_cfg.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let n512_foundation = FoundationWeightAsset::builtin_nano512_v1(n512_cfg.sensor_profile).unwrap();
    let n512_game = create_canonical_new_game(&n512_cfg, &n512_foundation).unwrap();
    assert_eq!(n512_game.creatures.len(), 2);

    // Built-in Standard2048 accepts GroundedTerrainVisionV1 without attaching external candidate blobs.
    let mut n2048_cfg = CanonicalNewGameConfig::phase3(240_832, 2).unwrap();
    n2048_cfg.brain_class = BrainScaleTier::Standard2048;
    n2048_cfg.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let n2048_foundation = FoundationWeightAsset::builtin_n2048_v1(n2048_cfg.sensor_profile).unwrap();
    let n2048_game = create_canonical_new_game_builtin_n2048(&n2048_cfg, &n2048_foundation).unwrap();
    assert_eq!(n2048_game.creatures.len(), 2);
    assert!(n2048_game.world.organism_registry().iter().all(|r| r.genome().n2048_foundation_candidate.is_none()));

    // Rendered performance cohort with BuiltinStandard2048 + GroundedTerrainVisionV1 stays native builtin.
    let mut cohort_cfg = CanonicalNewGameConfig::rendered_performance(240_832, 10).unwrap();
    cohort_cfg.brain_class = BrainScaleTier::Standard2048;
    cohort_cfg.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let cohort = create_canonical_rendered_performance_cohort(&cohort_cfg, &n2048_foundation, None).unwrap();
    assert_eq!(cohort.creatures.len(), 10);
    assert!(cohort.world.organism_registry().iter().all(|r| r.genome().n2048_foundation_candidate.is_none()));
}

#[test]
fn chemistry_breeds_share_identical_standard2048_brain_while_kin_scent_and_rival_familiarity_work_and_allow_kin_mating()
{
    use alife_core::{
        BrainCapacityClass, BrainScaleTier, CreatureGenome, KinScentLoci, PhenotypeCompiler, Tick, Vec3f,
    };
    use alife_world::{
        create_canonical_new_game_with_n2048_germline_and_breeds, AssetManifest, FoundingBreedPlan,
        FoundingChemistryBreed, PortableSaveFile, RuntimeConfig, RIVAL_DISLIKE_THRESHOLD,
    };

    // Build a deterministic Standard2048 germline donor & trained-weights compiler inputs.
    let mut base_cfg = CanonicalNewGameConfig::phase3(240_991, 2).unwrap();
    base_cfg.brain_class = BrainScaleTier::Standard2048;
    base_cfg.sensor_profile = SensorProfile::GroundedObjectSlotsV1;
    let base_foundation = FoundationWeightAsset::builtin_n2048_v1(base_cfg.sensor_profile).unwrap();
    let base_game = alife_world::create_canonical_new_game_with_n2048_candidate(&base_cfg, &base_foundation).unwrap();
    let mut donor = base_game.world.organism_registry().iter().next().unwrap().genome().clone();
    let donor_pheno = donor.express().unwrap();
    let dev = donor_pheno
        .development_state_at(Tick::new(u64::from(donor_pheno.development.maturation_duration_ticks)))
        .unwrap();
    let baseline = PhenotypeCompiler::compile(
        &donor_pheno.brain_genome,
        &BrainCapacityClass::n2048(),
        &dev,
        base_cfg.sensor_profile,
    )
    .unwrap();
    let trained_asset = FoundationWeightAsset::from_trained_weights(
        &baseline,
        baseline.synapses().iter().map(|s| s.genetic_weight()).collect(),
        base_foundation.manifest().training_stage(),
    )
    .unwrap();
    donor = donor.with_n2048_foundation_candidate(trained_asset.clone()).unwrap();
    donor.n2048_sensor_layout_seed = Some(donor_pheno.brain_genome.seeds.sensor_layout_seed);
    let donor_pheno = donor.express().unwrap();
    let (_, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(donor_pheno.brain_genome.clone(), dev, trained_asset)
            .unwrap();

    // Create a 6-founder rival-lineage sanctuary sharing the EXACT same trained brain.
    let mut cfg = CanonicalNewGameConfig::phase3(240_992, 6).unwrap();
    cfg.brain_class = BrainScaleTier::Standard2048;
    cfg.sensor_profile = base_cfg.sensor_profile;
    let mut game = create_canonical_new_game_with_n2048_germline_and_breeds(
        &cfg,
        &inputs,
        Some(&donor),
        None,
        FoundingBreedPlan::RivalLineages,
        false,
    )
    .unwrap();
    game.world.enable_island_v2_for_new_game().unwrap();

    let mut records: Vec<_> = game.world.organism_registry().iter().cloned().collect();
    records.sort_by_key(|r| r.organism_id().raw());
    assert_eq!(records.len(), 6);
    let hearth_0 = &records[0];
    let hearth_1 = &records[1];
    let bramble_0 = &records[2];
    let bramble_1 = &records[3];

    // 1. EXACT SAME trained Standard2048 brain weights, architecture, allocation & sensor layout across both breeds.
    assert_eq!(
        hearth_0.genome().n2048_foundation_candidate.as_ref().unwrap().weights(),
        bramble_0.genome().n2048_foundation_candidate.as_ref().unwrap().weights()
    );
    assert_eq!(
        hearth_0.phenotype().brain_genome.cognitive_architecture(),
        bramble_0.phenotype().brain_genome.cognitive_architecture()
    );
    assert_eq!(
        hearth_0.phenotype().brain_genome.neural_allocation,
        bramble_0.phenotype().brain_genome.neural_allocation
    );
    assert_eq!(hearth_0.phenotype().brain_genome.sensor_layout, bramble_0.phenotype().brain_genome.sensor_layout);
    assert_eq!(hearth_0.phenotype().brain_genome.inherited_wiring, bramble_0.phenotype().brain_genome.inherited_wiring);

    // 2. Distinct founding chemistry, temperament, appearance hue, lineage and rival kin scent.
    assert_eq!(hearth_0.genome().lineage_id, hearth_1.genome().lineage_id);
    assert_eq!(bramble_0.genome().lineage_id, bramble_1.genome().lineage_id);
    assert_ne!(hearth_0.genome().lineage_id, bramble_0.genome().lineage_id);
    assert!(hearth_0.phenotype().chemistry.bonding_sensitivity > bramble_0.phenotype().chemistry.bonding_sensitivity);
    assert!(bramble_0.phenotype().chemistry.stress_baseline > hearth_0.phenotype().chemistry.stress_baseline);
    assert!(bramble_0.phenotype().predisposition.novelty_bias > hearth_0.phenotype().predisposition.novelty_bias);
    assert_ne!(hearth_0.phenotype().chemistry.biochemical, bramble_0.phenotype().chemistry.biochemical);
    assert_eq!(hearth_0.phenotype().kin_scent, Some(FoundingChemistryBreed::Hearthkin.kin_scent_signature()));
    assert_eq!(bramble_0.phenotype().kin_scent, Some(FoundingChemistryBreed::Bramblekin.kin_scent_signature()));

    let kin_sim =
        KinScentLoci::similarity(hearth_0.phenotype().kin_scent.unwrap(), hearth_1.phenotype().kin_scent.unwrap());
    let rival_sim =
        KinScentLoci::similarity(hearth_0.phenotype().kin_scent.unwrap(), bramble_0.phenotype().kin_scent.unwrap());
    assert!((kin_sim - 1.0).abs() < 1e-5);
    assert!(rival_sim < RIVAL_DISLIKE_THRESHOLD);

    // 3. Cross-clan offspring inherit blended kin scent; same-clan siblings preserve clan scent.
    let hybrid = CreatureGenome::reproduce_with_mutation(hearth_0.genome(), bramble_0.genome(), 7771, false).unwrap();
    let hybrid_scent = hybrid.express().unwrap().kin_scent.unwrap();
    assert!(KinScentLoci::similarity(hybrid_scent, hearth_0.phenotype().kin_scent.unwrap()) > 0.60);
    assert!(KinScentLoci::similarity(hybrid_scent, bramble_0.phenotype().kin_scent.unwrap()) > 0.60);

    // 4. Close-relative mating remains UNBLOCKED (two opposite-sex Hearthkin siblings reproduce cleanly).
    let sibling_a = CreatureGenome::reproduce_with_mutation(hearth_0.genome(), hearth_1.genome(), 7772, false).unwrap();
    let sibling_b = CreatureGenome::reproduce_with_mutation(hearth_0.genome(), hearth_1.genome(), 7773, false).unwrap();
    let inbred_child = CreatureGenome::reproduce_with_mutation(&sibling_a, &sibling_b, 7774, false).unwrap();
    assert_eq!(inbred_child.lineage_id, hearth_0.genome().lineage_id);

    // 5. Rival scent causes mild initial cortisol rise and negative perceived affinity, then shared peaceful proximity builds learned familiarity that overcomes dislike and persists across save/reload.
    let h_id = hearth_0.organism_id();
    let h_kin = hearth_1.organism_id();
    let b_id = bramble_0.organism_id();
    assert!(game.world.effective_peer_scent_affinity(h_id, b_id, Tick::ZERO).unwrap() < RIVAL_DISLIKE_THRESHOLD);
    assert!(game.world.effective_peer_scent_affinity(h_id, h_kin, Tick::ZERO).unwrap() > 0.99);

    // Move hearth_0 and bramble_0 close together (1.5 m apart) and separate others > 20 m away.
    let h_pos = game.world.entity(hearth_0.world_entity_id()).unwrap().position;
    for (idx, rec) in records.iter().enumerate() {
        let target = match idx {
            0 => h_pos,
            2 => Vec3f::new(h_pos.x + 1.5, h_pos.y, h_pos.z),
            _ => Vec3f::new(h_pos.x + 30.0 + idx as f32 * 4.0, h_pos.y, h_pos.z),
        };
        game.world.editor_move_object(rec.world_entity_id(), target).unwrap();
    }

    let initial_sense = game.world.sensory_report(h_id, Tick::ZERO).unwrap();
    let rival_slot = initial_sense
        .core_snapshot
        .social_context
        .nearest_agents
        .iter()
        .flatten()
        .find(|s| s.agent_id == b_id)
        .expect("nearby rival visible in social context");
    assert!(rival_slot.affinity.raw() < 0.0, "unfamiliar rival should project negative affinity");

    let h_cort_before = game.world.organism_registry().get(h_id).unwrap().biochemistry().homeostasis.hormones.cortisol;
    for _ in 0..8 {
        game.world.try_advance_tick().unwrap();
    }
    let h_cort_after_early =
        game.world.organism_registry().get(h_id).unwrap().biochemistry().homeostasis.hormones.cortisol;
    assert!(
        h_cort_after_early > h_cort_before,
        "unfamiliar rival proximity should trigger mild cortisol rise ({h_cort_before} -> {h_cort_after_early})"
    );

    // Keep sharing peaceful proximity until learned familiarity overcomes genetic dislike.
    for _ in 0..80 {
        game.world.try_advance_tick().unwrap();
    }
    let now = game.world.tick();
    let learned = game.world.peer_scent_familiarity(h_id, b_id).expect("learned familiarity recorded");
    assert!(learned.familiarity > 0.25, "learned familiarity should accumulate ({})", learned.familiarity);
    let eff_after = game.world.effective_peer_scent_affinity(h_id, b_id, now).unwrap();
    assert!(eff_after >= RIVAL_DISLIKE_THRESHOLD, "shared proximity should overcome rival dislike (eff={eff_after})");
    let later_sense = game.world.sensory_report(h_id, now).unwrap();
    let rival_slot_after = later_sense
        .core_snapshot
        .social_context
        .nearest_agents
        .iter()
        .flatten()
        .find(|s| s.agent_id == b_id)
        .expect("nearby familiar rival visible");
    assert!(
        rival_slot_after.affinity.raw() > rival_slot.affinity.raw(),
        "perceived affinity should rise with familiarity ({} -> {})",
        rival_slot.affinity.raw(),
        rival_slot_after.affinity.raw()
    );

    // 6. Save/reload preserves peer_scent_familiarity and kin_scent bit-for-bit.
    for creature in &mut game.creatures {
        let record = game.world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = PortableSaveFile::from_headless_world(
        "kin-scent-roundtrip",
        &game.world,
        RuntimeConfig::deterministic_default(cfg.world_seed, BrainScaleTier::Standard2048),
        AssetManifest::empty(),
        game.creatures,
    )
    .unwrap();
    let restored = PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(restored.peer_scent_familiarity(h_id, b_id), Some(learned));
    assert_eq!(
        restored.organism_registry().get(h_id).unwrap().phenotype().kin_scent,
        Some(FoundingChemistryBreed::Hearthkin.kin_scent_signature())
    );
}
