use alife_core::{FoundationWeightAsset, PhysicalContactKind, SensorProfile, Tick};
use alife_world::{create_canonical_new_game, CanonicalNewGameConfig, HeadlessWorldCommand};

fn phase3_game(population: u16) -> alife_world::CanonicalNewGame {
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(
        &CanonicalNewGameConfig::phase3(240_824, population).unwrap(),
        &foundation,
    )
    .unwrap()
}

#[test]
fn checkpoint_founders_and_their_child_inherit_the_trained_sensory_coordinates() {
    use alife_core::{
        BrainCapacityClass, BrainGenome, BrainScaleTier, CreatureGenome, DevelopmentState,
        NormalizedScalar, PhenotypeCompiler,
    };
    let capacity = BrainCapacityClass::n2048();
    let mut config = CanonicalNewGameConfig::phase3(812, 2).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.sensor_profile = SensorProfile::GroundedTerrainVisionV1;
    let compile = |brain: &BrainGenome| {
        let development =
            DevelopmentState::new(brain.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
        PhenotypeCompiler::compile_testing_procedural_baseline(
            brain,
            &capacity,
            &development,
            config.sensor_profile,
        )
        .unwrap()
    };
    let raw = compile(&BrainGenome::scaffold(491, capacity.id()));
    let provisional = FoundationWeightAsset::from_phenotype_for_genetic_birth(&raw).unwrap();
    let mut training = config.clone();
    training.founder_seed_base = 393;
    let donor =
        alife_world::create_canonical_new_game_with_n2048_candidate(&training, &provisional)
            .unwrap();
    let founder = donor.world.organism_registry().iter().next().unwrap();
    assert_eq!(founder.genome().n2048_sensor_layout_seed, None);
    let source = &founder.phenotype().brain_genome;
    let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&compile(source)).unwrap();
    let (reference, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(
        source.clone(),
        DevelopmentState::new(source.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap()),
        asset,
    )
    .unwrap();
    let game =
        alife_world::create_canonical_new_game_with_n2048_checkpoint(&config, &inputs).unwrap();
    let mut parents = game.world.organism_registry().iter().map(|r| r.genome());
    let a = parents.next().unwrap();
    let b = parents.next().unwrap();
    assert_ne!(a.conception_seed, b.conception_seed);
    let child = CreatureGenome::reproduce(a, b, 4019).unwrap();
    for genome in [a, b, &child] {
        let saved = serde_json::to_vec(genome).unwrap();
        let restored: CreatureGenome = serde_json::from_slice(&saved).unwrap();
        let brain = restored.express().unwrap().brain_genome;
        let (actual, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(
            brain.clone(),
            DevelopmentState::new(brain.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap()),
            restored.n2048_foundation_candidate.unwrap(),
        )
        .unwrap();
        let got = actual.sensor_encoder().assignments();
        let expected = reference.sensor_encoder().assignments();
        assert_eq!(
            brain.seeds.sensor_layout_seed,
            source.seeds.sensor_layout_seed
        );
        // The child's inherited acuity can add receptors to the trained map.
        if genome.parent_genome_ids.is_empty() {
            assert_eq!(got.len(), expected.len());
        }
        assert!(expected.iter().all(|a| got.contains(a)));
    }
}

fn grab_registered_food(
    world: &mut alife_world::HeadlessWorld,
    organism: alife_core::OrganismId,
    entity: alife_core::WorldEntityId,
    food: alife_core::WorldEntityId,
) {
    let tick = Tick(world.tick().raw() + 1);
    let grab = alife_core::ActionCommand::structured(
        organism,
        alife_world::HeadlessActionIds::GRAB,
        alife_core::ActionKind::Hold,
        alife_core::ActionTarget::new(Some(food), None),
        alife_core::Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let receipt = world.apply_registered_command(&grab, entity, tick).unwrap();
    assert!(receipt.action_result.execution.succeeded);
    assert_eq!(world.entity(food).unwrap().carried_by, Some(organism));
    while world.tick() < tick {
        world.try_advance_tick().unwrap();
    }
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
    assert!(matches!(
        world
            .presentation_snapshot()
            .organisms
            .remove(0)
            .familiarity,
        PresentationEvidence::Unknown
    ));
    // A pet is felt on the tick that consumes it, not on the queue.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Pet)
        .unwrap();
    assert_eq!(world.last_player_familiarity(organism), None);
    let tick = world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("pet familiarity");
    // The ticks between interactions decay the stored value by ~1e-5
    // per tick; the 1e-4 tolerance absorbs that without hiding a delta.
    assert!((record.value - 0.06).abs() < 1e-4);
    assert_eq!(record.last_interaction_tick, tick);
    assert_eq!(record.interactions, 1);
    assert_eq!(record.band(), PlayerFamiliarityBand::Stranger);
    // Praise adds on top of the pet.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Praise)
        .unwrap();
    world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("praise familiarity");
    assert!((record.value - 0.10).abs() < 1e-4);
    assert_eq!(record.interactions, 2);
    // A scold costs more than a praise built: the asymmetry is the point.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
        .unwrap();
    world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("scold familiarity");
    assert!((record.value - 0.0).abs() < 1e-4);
    assert_eq!(record.band(), PlayerFamiliarityBand::Stranger);
    // A slap drives it negative. The snapshot carries the same record
    // decayed to the snapshot tick (here the last interaction tick, so
    // the value is unchanged) and stamps the last interaction, not the
    // observation time.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Slap)
        .unwrap();
    let tick = world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("slap familiarity");
    assert!((record.value - -0.15).abs() < 1e-4);
    assert_eq!(record.band(), PlayerFamiliarityBand::Uneasy);
    assert_eq!(record.interactions, 4);
    match world
        .presentation_snapshot()
        .organisms
        .remove(0)
        .familiarity
    {
        PresentationEvidence::Observed {
            value,
            tick: observed_tick,
        } => {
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
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(restored.last_player_familiarity(organism), Some(record));
}

#[test]
fn food_and_toy_variants_have_physical_gene_controlled_and_persistent_effects() {
    use alife_core::{
        ActionCommand, ActionKind, ActionTarget, AlleleSide, BiochemicalSourceLocus,
        BodyEventDelta, Confidence, DurationTicks, Intensity, Vec3f,
    };
    use alife_world::{FoodVariety, HeadlessActionIds};
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    let food = world.entity_id("food-01").unwrap();
    assert_eq!(
        FoodVariety::from_seed(world.seed() / 12),
        FoodVariety::Fruit,
        "the scenario recipe changes this world's initial Seed food to Fruit"
    );
    assert_eq!(
        world.entity(food).unwrap().nutrition,
        FoodVariety::Seed.nutrition()
    );
    let mut foods = Vec::new();
    for variety in [FoodVariety::Fruit, FoodVariety::Root, FoodVariety::Seed] {
        let mut trial = world.clone();
        trial.set_food_variety(food, variety).unwrap();
        trial.editor_move_object(food, position).unwrap();
        grab_registered_food(&mut trial, organism, entity, food);
        let object = trial.entity(food).unwrap().clone();
        let command = ActionCommand::structured(
            organism,
            HeadlessActionIds::EAT,
            ActionKind::Interact,
            ActionTarget::new(Some(food), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        let receipt = trial
            .apply_registered_command(&command, entity, Tick(2))
            .unwrap();
        assert!(receipt.action_result.execution.succeeded);
        assert_eq!(
            receipt.action_result.body_event.nutrition,
            variety.nutrition()
        );
        assert!(trial.entity(food).unwrap().consumed);
        let first_body_event = receipt.action_result.body_event;
        trial.try_advance_tick().unwrap();
        // Reload while consumed: regrowth must retain the changed recipe too.
        let mut creatures = game.creatures.clone();
        for creature in &mut creatures {
            let record = trial.organism_registry().get(creature.organism_id).unwrap();
            creature.mind.tick = record.biochemistry().tick;
            creature.mind.homeostasis = record.biochemistry().homeostasis;
            creature.development_tick = record.biochemistry().development.last_update_tick;
        }
        let save = alife_world::PortableSaveFile::from_headless_world(
            "regrowing-variety",
            &trial,
            alife_world::RuntimeConfig::deterministic_default(
                trial.seed(),
                alife_core::BrainScaleTier::Nano512,
            ),
            alife_world::AssetManifest::empty(),
            creatures,
        )
        .unwrap();
        let mut restored =
            alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
                .unwrap()
                .restore_headless_world()
                .unwrap();
        let resource = trial
            .ecology()
            .resources
            .iter()
            .find(|r| r.object_id == food)
            .unwrap();
        let regrow_tick =
            resource.consumed_at_tick.unwrap().raw() + u64::from(resource.regrow_after_ticks);
        while trial.tick().raw() < regrow_tick {
            trial.try_advance_tick().unwrap();
            restored.try_advance_tick().unwrap();
        }
        assert!(!trial.entity(food).unwrap().consumed);
        assert_eq!(trial.entity(food).unwrap().nutrition, variety.nutrition());
        assert_eq!(
            trial.entity(food).unwrap().grounded_physical,
            object.grounded_physical
        );
        assert_eq!(
            trial.canonical_signature_digest().unwrap(),
            restored.canonical_signature_digest().unwrap()
        );
        grab_registered_food(&mut trial, organism, entity, food);
        grab_registered_food(&mut restored, organism, entity, food);
        let next_tick = Tick(trial.tick().raw() + 1);
        let second = trial
            .apply_registered_command(&command, entity, next_tick)
            .unwrap();
        let loaded_second = restored
            .apply_registered_command(&command, entity, next_tick)
            .unwrap();
        assert!(second.action_result.execution.succeeded);
        assert!(loaded_second.action_result.execution.succeeded);
        assert_eq!(
            second.action_result.execution.physical,
            loaded_second.action_result.execution.physical
        );
        assert_eq!(
            second.action_result.body_event,
            loaded_second.action_result.body_event
        );
        assert_eq!(
            second.action_result.body_event.nutrition,
            variety.nutrition()
        );
        assert_eq!(
            second.action_result.body_event.energy,
            first_body_event.energy
        );
        assert_eq!(second.biology_after, loaded_second.biology_after);
        foods.push((object.nutrition, object.grounded_physical));
    }
    assert!(foods.windows(2).all(|pair| pair[0].0 != pair[1].0
        && pair[0].1.color != pair[1].1.color
        && pair[0].1.chemical != pair[1].1.chemical));
    let ball = world.spawn_toy("test-ball", position, true).unwrap();
    let station = world
        .spawn_toy(
            "test-station",
            Vec3f::new(position.x + 0.1, position.y, position.z),
            false,
        )
        .unwrap();
    let command = |action, target| {
        ActionCommand::structured(
            organism,
            action,
            ActionKind::Interact,
            ActionTarget::new(Some(target), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    };
    let baseline = world.clone();
    let get = world
        .apply_registered_command(&command(HeadlessActionIds::GRAB, ball), entity, Tick(1))
        .unwrap();
    assert!(get.action_result.execution.succeeded);
    assert_eq!(world.entity(ball).unwrap().carried_by, Some(organism));
    world.try_advance_tick().unwrap();
    let release = world
        .apply_registered_command(&command(HeadlessActionIds::GRAB, ball), entity, Tick(2))
        .unwrap();
    assert!(release.action_result.execution.succeeded);
    assert_eq!(world.entity(ball).unwrap().carried_by, None);
    world.try_advance_tick().unwrap();
    for toy in [ball, station] {
        let mut trial = baseline.clone();
        let play = trial
            .apply_registered_command(&command(HeadlessActionIds::PLAY, toy), entity, Tick(1))
            .unwrap();
        assert!(play.action_result.execution.succeeded);
        if toy == ball {
            assert_eq!(
                play.action_result.phase,
                alife_world::ActionPhase::Preparation
            );
            assert_eq!(play.action_result.body_event.play_stimulation, 0.0);
            assert_eq!(trial.entity(toy).unwrap().carried_by, Some(organism));
            trial.try_advance_tick().unwrap();
            let activation = trial
                .apply_registered_command(&command(HeadlessActionIds::PLAY, toy), entity, Tick(2))
                .unwrap();
            assert_eq!(
                activation.action_result.phase,
                alife_world::ActionPhase::Completed
            );
            assert_eq!(activation.action_result.body_event.play_stimulation, 1.0);
        } else {
            assert_eq!(play.action_result.body_event.play_stimulation, 1.0);
            assert_eq!(
                trial.entity(toy).unwrap().position,
                baseline.entity(toy).unwrap().position
            );
            assert_eq!(trial.entity(toy).unwrap().carried_by, None);
        }
        assert!(!trial.entity(toy).unwrap().consumed);
        let mut trial = baseline.clone();
        assert!(
            !trial
                .apply_registered_command(&command(HeadlessActionIds::EAT, toy), entity, Tick(1))
                .unwrap()
                .action_result
                .execution
                .succeeded
        );
    }
    let mut trial = baseline.clone();
    assert!(
        !trial
            .apply_registered_command(&command(HeadlessActionIds::GRAB, station), entity, Tick(1))
            .unwrap()
            .action_result
            .execution
            .succeeded
    );
    trial.try_advance_tick().unwrap();
    trial
        .editor_move_object(
            station,
            Vec3f::new(position.x + 10.0, position.y, position.z),
        )
        .unwrap();
    assert!(
        !trial
            .apply_registered_command(&command(HeadlessActionIds::PLAY, station), entity, Tick(2))
            .unwrap()
            .action_result
            .execution
            .succeeded
    );
    // Same physical play: new toys satisfy curiosity, familiar toys relieve boredom.
    let channel = alife_core::ChannelCommand::new(
        alife_core::MotorChannel::Manipulation,
        HeadlessActionIds::PLAY,
        Some(ActionTarget::new(Some(ball), None)),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let mut bundle = alife_core::MotorCommandBundle::new(
        organism,
        alife_core::ExperienceSequenceId(1),
        baseline.tick(),
        vec![channel],
    )
    .unwrap();
    let neural_at = |tick| {
        alife_core::NeuralEmissionFrame::new(
            tick,
            1,
            vec![alife_core::NeuralEmission::new(
                alife_core::NeuralEmissionClass::ExecutiveSustain,
                0.0,
                1.0,
            )
            .unwrap()],
        )
        .unwrap()
    };
    let neural = neural_at(baseline.tick());
    let mut new_toy = baseline.clone();
    let mut familiar_toy = baseline.clone();
    for (world, novelty) in [(&mut new_toy, 1.0), (&mut familiar_toy, 0.0)] {
        let preparation = world
            .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
                &bundle,
                entity,
                &neural,
                novelty,
                &[(ball, novelty)],
            )
            .unwrap();
        assert_eq!(
            preparation.channel_receipts[0].phase,
            alife_world::ActionPhase::Preparation
        );
        assert_eq!(preparation.body_event.play_stimulation, 0.0);
        assert_eq!(preparation.body_event.investigation, 0.0);
        world.try_advance_tick().unwrap();
    }
    bundle.tick = new_toy.tick();
    bundle.sequence_id = alife_core::ExperienceSequenceId(2);
    let active_neural = neural_at(new_toy.tick());
    let new_play = new_toy
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &bundle,
            entity,
            &active_neural,
            1.0,
            &[(ball, 1.0)],
        )
        .unwrap();
    let familiar_play = familiar_toy
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &bundle,
            entity,
            &active_neural,
            0.0,
            &[(ball, 0.0)],
        )
        .unwrap();
    assert_eq!(new_play.body_event.play_stimulation, 0.0);
    assert_eq!(new_play.body_event.investigation, 1.0);
    assert_eq!(familiar_play.body_event.play_stimulation, 1.0);
    assert_eq!(
        new_toy.entity(ball).unwrap().position,
        familiar_toy.entity(ball).unwrap().position
    );
    // Looking at a familiar ball must not make a different, new station
    // relieve boredom. Each channel uses its own physical interaction target.
    let inspect = alife_core::ChannelCommand::new(
        alife_core::MotorChannel::Posture,
        ActionKind::Inspect.canonical_id(),
        Some(ActionTarget::new(Some(ball), None)),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let mut play = bundle.channels[0].clone();
    play.target = Some(ActionTarget::new(Some(station), None));
    let mixed = alife_core::MotorCommandBundle::new(
        organism,
        alife_core::ExperienceSequenceId(1),
        baseline.tick(),
        vec![inspect, play],
    )
    .unwrap();
    let mut mixed_world = baseline.clone();
    let mixed_play = mixed_world
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &mixed,
            entity,
            &neural,
            0.0,
            &[(ball, 0.0), (station, 1.0)],
        )
        .unwrap();
    assert!(mixed_play.succeeded);
    assert_eq!(mixed_play.body_event.play_stimulation, 0.0);
    assert_eq!(mixed_play.body_event.investigation, 1.0);
    // The chemical response is inherited and can be silenced by its gene.
    let record = baseline.organism_registry().get(organism).unwrap();
    let mut genome = record.genome().clone();
    let index = genome
        .chemistry
        .graph
        .expressed()
        .emitters()
        .iter()
        .position(|row| row.source == BiochemicalSourceLocus::PlayStimulation)
        .unwrap();
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            .with_emitter_gain(side, index, 0.0)
            .unwrap();
    }
    let no_play = genome.express().unwrap();
    let mut chemistry = *record.biochemistry();
    for tick in 1..=600 {
        chemistry = chemistry
            .advance(Tick(tick), BodyEventDelta::zero(), record.phenotype())
            .unwrap();
    }
    let stimulus = BodyEventDelta {
        play_stimulation: 1.0,
        ..BodyEventDelta::zero()
    };
    let pleased = chemistry
        .advance(Tick(601), stimulus, record.phenotype())
        .unwrap();
    let unchanged = chemistry.advance(Tick(601), stimulus, &no_play).unwrap();
    assert!(pleased.homeostasis.drives.extension[0] < unchanged.homeostasis.drives.extension[0]);
    let relief = alife_core::MeasuredPhysiologyTransition::new(chemistry, pleased)
        .unwrap()
        .homeostatic_improvement();
    assert!(relief > 0.0);
    // Novel stimuli raise curiosity; investigation relieves it through genes.
    let novelty = BodyEventDelta {
        perceived_novelty: 1.0,
        ..BodyEventDelta::zero()
    };
    let curious = chemistry
        .advance(Tick(601), novelty, record.phenotype())
        .unwrap();
    let neutral = chemistry
        .advance(Tick(601), BodyEventDelta::zero(), record.phenotype())
        .unwrap();
    assert!(curious.homeostasis.drives.curiosity > neutral.homeostasis.drives.curiosity);
    let investigated = curious
        .advance(
            Tick(602),
            BodyEventDelta {
                investigation: 1.0,
                ..BodyEventDelta::zero()
            },
            record.phenotype(),
        )
        .unwrap();
    let uninvolved = curious
        .advance(Tick(602), BodyEventDelta::zero(), record.phenotype())
        .unwrap();
    assert!(investigated.homeostasis.drives.curiosity < uninvolved.homeostasis.drives.curiosity);
    let mut genome = record.genome().clone();
    let index = genome
        .chemistry
        .graph
        .expressed()
        .emitters()
        .iter()
        .position(|row| row.source == BiochemicalSourceLocus::PerceivedNovelty)
        .unwrap();
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            .with_emitter_gain(side, index, 0.0)
            .unwrap();
    }
    let silenced = chemistry
        .advance(Tick(601), novelty, &genome.express().unwrap())
        .unwrap();
    assert_eq!(
        silenced.homeostasis.drives.curiosity,
        neutral.homeostasis.drives.curiosity
    );
    // Save summaries describe the current authoritative biology after play.
    let mut creatures = game.creatures;
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = alife_world::PortableSaveFile::from_headless_world(
        "variety",
        &world,
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(world.object_snapshots(), restored.object_snapshots());
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        restored.canonical_signature_digest().unwrap()
    );
}

#[test]
fn first_meal_relieves_hunger_and_rewards_a_hatchling() {
    use alife_core::{BodyEventDelta, OrganismId};
    let game = phase3_game(2);
    let founder = game.world.organism_registry().get(OrganismId(1)).unwrap();
    let newborn = founder.biochemistry();
    let meal = BodyEventDelta {
        nutrition: 0.35,
        ..BodyEventDelta::zero()
    };
    let fed = newborn.advance(Tick(1), meal, founder.phenotype()).unwrap();
    let before = newborn.homeostasis;
    let after = fed.homeostasis;
    assert!(after.drives.hunger < before.drives.hunger);
    assert!(after.hormones.dopamine > before.hormones.dopamine);
    assert_eq!(after.drives.reproductive_drive, 0.0);
}

#[test]
fn successful_mating_relief_outlasts_contact_and_wears_off() {
    use alife_core::{BiochemistryState, BodyEventDelta, OrganismId};
    let game = phase3_game(2);
    let founder = game.world.organism_registry().get(OrganismId(1)).unwrap();
    let p = founder.phenotype();
    let mut child = *founder.biochemistry();
    assert!(child.pay_egg_cost(p).is_err());
    assert_eq!(child, *founder.biochemistry());

    let age = u64::from(p.development.maturation_duration_ticks);
    let mut adult = BiochemistryState::new(p, Tick(age)).unwrap();
    let contact = BodyEventDelta {
        mating_opportunity: 0.75,
        ..BodyEventDelta::zero()
    };
    for t in 1..=120 {
        adult = adult.advance(Tick(age + t), contact, p).unwrap();
        if t == 5 {
            assert!(
                adult.homeostasis.drives.reproductive_drive > p.chemistry.reproductive_threshold
            );
        }
    }
    let before = adult;
    assert!(before.reproduction.ready);
    let cost = adult.pay_egg_cost(p).unwrap();
    assert!((cost - (0.02 + 0.03 * p.reproduction.parental_investment)).abs() < 1e-5);
    assert!((before.body.energy - adult.body.energy - cost).abs() < 1e-5);
    assert!(!adult.reproduction.ready);
    assert!(adult.homeostasis.drives.fatigue > before.homeostasis.drives.fatigue);
    assert!(adult.homeostasis.drives.loneliness < before.homeostasis.drives.loneliness);
    for t in 121..=2720 {
        adult = adult.advance(Tick(age + t), contact, p).unwrap();
        if t == 145 || t == 1320 {
            assert!(adult.homeostasis.drives.reproductive_drive < 0.1);
        }
    }
    assert!(adult.homeostasis.drives.reproductive_drive > p.chemistry.reproductive_threshold);
}

#[test]
fn founder_chemistry_retains_needs_and_separates_reward_pain_and_stress() {
    use alife_core::{BiochemistryState, BodyEventDelta, OrganismId};
    let game = phase3_game(2);
    let founder = game.world.organism_registry().get(OrganismId(1)).unwrap();
    let p = founder.phenotype();
    let age = u64::from(p.development.maturation_duration_ticks);
    let mut control = BiochemistryState::new(p, Tick(age)).unwrap();
    let mut exposed = control;
    let mut first = None;
    for t in 1..=687 {
        let event = if t == 1 {
            BodyEventDelta {
                damage: 0.1,
                player_reward: 0.5,
                nutrition: 0.2,
                ..BodyEventDelta::zero()
            }
        } else {
            BodyEventDelta::zero()
        };
        control = control
            .advance(Tick(age + t), BodyEventDelta::zero(), p)
            .unwrap();
        exposed = exposed.advance(Tick(age + t), event, p).unwrap();
        let a = exposed.homeostasis;
        let b = control.homeostasis;
        let response = [
            a.hormones.dopamine - b.hormones.dopamine,
            a.drives.pain - b.drives.pain,
            a.hormones.cortisol - b.hormones.cortisol,
        ];
        let peak = first.get_or_insert(response);
        if t == 7 {
            assert!(peak.iter().all(|x| *x > 0.0));
            assert!((0.48..0.52).contains(&(response[0] / peak[0])));
        }
        if t == 121 {
            assert!(b.drives.hunger - a.drives.hunger > 0.05);
        }
        if t == 687 {
            assert!((0.48..0.52).contains(&(response[1] / peak[1])));
            assert!(response[2] / peak[2] > 0.90);
            assert!(b.drives.loneliness < 0.4);
        }
    }
    for t in 688..=4_000 {
        control = control
            .advance(Tick(age + t), BodyEventDelta::zero(), p)
            .unwrap();
    }
    let drives = control.homeostasis.drives;
    assert!((0.5..0.85).contains(&drives.hunger));
    assert!((0.25..0.5).contains(&drives.loneliness));
}

#[test]
fn sustained_activity_leaves_room_for_stronger_signals_and_recovery() {
    use alife_core::{
        BiochemistryState, BodyEventDelta, NeuralEmission, NeuralEmissionClass,
        NeuralEmissionFrame, OrganismId,
    };
    let game = phase3_game(2);
    let founder = game.world.organism_registry().get(OrganismId(1)).unwrap();
    let phenotype = founder.phenotype();
    let age = u64::from(phenotype.development.maturation_duration_ticks);
    let start = BiochemistryState::new(phenotype, Tick(age)).unwrap();
    let mut active = start;
    for tick in 1..=128 {
        let frame = NeuralEmissionFrame::new(
            Tick(age + tick - 1),
            tick,
            vec![
                NeuralEmission::new(NeuralEmissionClass::MotorCommitment, 1.0, 1.0).unwrap(),
                NeuralEmission::new(NeuralEmissionClass::ExecutiveSustain, 1.0, 1.0).unwrap(),
                NeuralEmission::new(NeuralEmissionClass::SocialState, 0.4, 1.0).unwrap(),
            ],
        )
        .unwrap();
        let event = BodyEventDelta {
            perceived_novelty: 1.0,
            temperature_stress: 0.006,
            ..BodyEventDelta::zero()
        };
        active = active
            .advance_with_neural_emission(
                Tick(age + tick),
                Tick(age + tick),
                event,
                Some(&frame),
                phenotype,
            )
            .unwrap();
    }
    let high = active.homeostasis;
    assert!(high.drives.curiosity > start.homeostasis.drives.curiosity);
    assert!(high.hormones.acetylcholine > start.homeostasis.hormones.acetylcholine);
    assert!(high.hormones.cortisol > start.homeostasis.hormones.cortisol);
    assert!(high.hormones.oxytocin > start.homeostasis.hormones.oxytocin);
    assert!(high.drives.temperature_stress > 0.0);
    for level in [
        high.drives.curiosity,
        high.drives.temperature_stress,
        high.hormones.acetylcholine,
        high.hormones.oxytocin,
        high.hormones.cortisol,
    ] {
        assert!(
            level < 0.95,
            "sustained input saturated a signal at {level}"
        );
    }
    let contact = BodyEventDelta {
        social_contact: 0.5,
        ..BodyEventDelta::zero()
    };
    let peer = active.advance(Tick(age + 129), contact, phenotype).unwrap();
    assert!(peer.homeostasis.hormones.oxytocin > high.hormones.oxytocin);
    let injury = BodyEventDelta {
        damage: 0.25,
        ..BodyEventDelta::zero()
    };
    let hurt = active
        .advance(Tick(age + 129), injury, phenotype)
        .unwrap()
        .homeostasis;
    assert!(hurt.drives.pain > high.drives.pain);
    assert!(hurt.hormones.cortisol > high.hormones.cortisol);
    assert!(hurt.hormones.adrenaline > high.hormones.adrenaline);
    let quiet = active
        .advance(Tick(age + 145), BodyEventDelta::zero(), phenotype)
        .unwrap();
    assert!(quiet.homeostasis.drives.curiosity < high.drives.curiosity);
    assert!(quiet.homeostasis.hormones.acetylcholine < high.hormones.acetylcholine);
}

#[test]
fn canonical_new_game_creates_exact_requested_population() {
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();

    for population in [1, 4, 6, 8] {
        let game = create_canonical_new_game(
            &CanonicalNewGameConfig::phase3(240_824, population).unwrap(),
            &foundation,
        )
        .unwrap();

        assert_eq!(game.receipt.requested_population, population);
        assert_eq!(
            game.world.organism_registry().len(),
            usize::from(population)
        );
        assert_eq!(game.creatures.len(), usize::from(population));
        assert_eq!(game.receipt.founders.len(), usize::from(population));
    }
}

#[test]
fn canonical_new_game_binds_every_subsystem_before_admission() {
    let game = phase3_game(6);

    for founder in &game.receipt.founders {
        let record = game
            .world
            .organism_registry()
            .get(founder.organism_id)
            .unwrap();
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
        assert!(game
            .world
            .habitat_authority()
            .membership(founder.organism_id)
            .is_some());
    }
}

#[test]
fn canonical_new_game_meadow_is_safe_until_actual_hazard_contact() {
    // Every supported founder slot starts clear of danger, on both the flat
    // fixture and the terrain used by ordinary New Game. Food has a clear route.
    for elevated in [false, true] {
        let mut nursery = phase3_game(8);
        if elevated {
            nursery.world.enable_island_for_new_game().unwrap();
        }
        let hazard_id = nursery.world.entity_id("hazard-01").unwrap();
        let hazard = nursery.world.entity(hazard_id).unwrap().position;
        let food_id = nursery.world.entity_id("food-01").unwrap();
        let food = nursery.world.entity(food_id).unwrap().position;
        for founder in &nursery.receipt.founders {
            let position = nursery
                .world
                .entity(founder.world_entity_id)
                .unwrap()
                .position;
            let separation = ((position.x - hazard.x).powi(2)
                + (position.y - hazard.y).powi(2)
                + (position.z - hazard.z).powi(2))
            .sqrt();
            assert!(separation > 6.0, "hazard encroaches on a founder spawn");
            if let Some(terrain) = nursery.world.terrain() {
                assert!(terrain.walkable(position.x, position.z));
                assert!(
                    terrain.resolve_move(position, food).is_some(),
                    "food route blocked"
                );
            }
            let idle = HeadlessWorldCommand::idle(founder.organism_id).unwrap();
            let receipt = nursery
                .world
                .apply_registered_command(&idle, founder.world_entity_id, Tick(1))
                .unwrap();
            assert_eq!(receipt.action_result.body_event.damage, 0.0);
            assert_eq!(receipt.biology_after.body.health, 1.0);
        }
    }

    let mut game = phase3_game(1);
    let founder = &game.receipt.founders[0];
    let hazard = game.world.entity_id("hazard-01").unwrap();
    // This safety fixture supplies its chosen endpoint; it does not infer a
    // hidden destination from an entity ID or exercise navigation competence.
    let command = alife_core::ActionCommand::structured(
        founder.organism_id,
        alife_world::HeadlessActionIds::APPROACH,
        alife_core::ActionKind::Move,
        alife_core::ActionTarget::new(
            Some(hazard),
            Some(game.world.entity(hazard).unwrap().position),
        ),
        alife_core::Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();

    let meadow_step = game
        .world
        .apply_registered_command(&command, founder.world_entity_id, Tick(1))
        .unwrap();
    assert!(meadow_step.action_result.execution.succeeded);
    assert_eq!(
        meadow_step.action_result.execution.physical.contact,
        PhysicalContactKind::Moved
    );
    assert_eq!(meadow_step.action_result.body_event.damage, 0.0);
    assert_eq!(meadow_step.biology_after.body.health, 1.0);
    // Bound the journey by its measured physical interval, rather than assuming
    // a command moves one world unit regardless of the simulation tick rate.
    let displacement = meadow_step.action_result.execution.physical.displacement;
    let interval_distance =
        (displacement.x.powi(2) + displacement.y.powi(2) + displacement.z.powi(2)).sqrt();
    assert!(interval_distance > 0.0);
    let position = game.world.entity(founder.world_entity_id).unwrap().position;
    let hazard_position = game.world.entity(hazard).unwrap().position;
    let remaining_distance = ((position.x - hazard_position.x).powi(2)
        + (position.y - hazard_position.y).powi(2)
        + (position.z - hazard_position.z).powi(2))
    .sqrt();
    let final_tick = 2 + (remaining_distance / interval_distance).ceil() as u64;
    game.world.try_advance_tick().unwrap();

    let mut hazard_step = None;
    for tick in 2..=final_tick {
        let step = game
            .world
            .apply_registered_command(&command, founder.world_entity_id, Tick(tick))
            .unwrap();
        assert!(step.action_result.execution.succeeded);
        if step.action_result.body_event.damage > 0.0 {
            hazard_step = Some(step);
            break;
        }
        assert_eq!(step.biology_after.body.health, 1.0);
        game.world.try_advance_tick().unwrap();
    }
    let hazard_step = hazard_step.expect("the remote hazard remains reachable");
    assert!(hazard_step.action_result.execution.succeeded);
    assert_eq!(
        hazard_step.action_result.execution.physical.contact,
        PhysicalContactKind::Collision
    );
    assert_eq!(hazard_step.action_result.body_event.damage, 0.12);
    assert!(hazard_step.biology_after.body.health < hazard_step.biology_before.body.health);
    game.world.try_advance_tick().unwrap();

    // Contact has a real consequence, but it does not trap the creature there.
    let food = game.world.entity_id("food-01").unwrap();
    let retreat = alife_core::ActionCommand::structured(
        founder.organism_id,
        alife_world::HeadlessActionIds::APPROACH,
        alife_core::ActionKind::Move,
        alife_core::ActionTarget::new(Some(food), Some(game.world.entity(food).unwrap().position)),
        alife_core::Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    for _ in 0..3 {
        let next_tick = Tick(game.world.tick().raw() + 1);
        let step = game
            .world
            .apply_registered_command(&retreat, founder.world_entity_id, next_tick)
            .unwrap();
        assert!(step.action_result.execution.succeeded);
        game.world.try_advance_tick().unwrap();
    }
    let idle = HeadlessWorldCommand::idle(founder.organism_id).unwrap();
    let next_tick = Tick(game.world.tick().raw() + 1);
    let recovered = game
        .world
        .apply_registered_command(&idle, founder.world_entity_id, next_tick)
        .unwrap();
    assert_eq!(recovered.action_result.body_event.damage, 0.0);
}

#[test]
fn canonical_new_game_is_deterministic_and_rejects_the_wrong_foundation() {
    let first = phase3_game(6);
    let second = phase3_game(6);
    assert_eq!(first.receipt, second.receipt);
    assert_eq!(first.creatures, second.creatures);
    assert_eq!(
        first.world.canonical_signature_digest().unwrap(),
        second.world.canonical_signature_digest().unwrap()
    );

    let privileged =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let config = CanonicalNewGameConfig::phase3(240_824, 6).unwrap();
    assert!(create_canonical_new_game(&config, &privileged).is_err());
}
