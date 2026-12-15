//! Source-to-behavior CPU reproductions. These evaluate the compiled founder
//! arithmetic with fresh zero mutable banks, neutral receptor gains and all
//! recurrent routes enabled; they are not physical-GPU acceptance evidence.
use alife_core::*;
use alife_world::*;

const SUBJECT: OrganismId = OrganismId(1);
const PROFILE: SensorProfile = SensorProfile::GroundedTerrainVisionV1;

fn brain(seed: u64, capacity: &BrainCapacityClass) -> BrainPhenotype {
    let creature = CreatureGenome::early_mammal_founder(
        seed,
        FoundationGeneticIdentity::new(10, 1, 7, capacity.id()).unwrap(),
    )
    .unwrap()
    .express()
    .unwrap();
    let genome = creature.brain_genome;
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    PhenotypeCompiler::compile(&genome, capacity, &development, PROFILE).unwrap()
}

fn draft(world: &mut HeadlessWorld, drives: DriveSnapshot) -> PerceptionFrameDraft {
    draft_profile(world, drives, PROFILE)
}

fn draft_profile(
    world: &mut HeadlessWorld,
    drives: DriveSnapshot,
    profile: SensorProfile,
) -> PerceptionFrameDraft {
    let mut homeostasis = HomeostaticSnapshot::baseline(Tick::ZERO);
    homeostasis.drives = drives;
    world
        .perception_frame_draft(SUBJECT, Tick::ZERO, profile, homeostasis)
        .unwrap()
}

fn candidate(
    frame: &PerceptionFrameDraft,
    action: ActionId,
    target: WorldEntityId,
) -> ActionCandidate {
    *frame
        .candidates()
        .iter()
        .find(|c| c.action_id == action && c.target.entity == Some(target))
        .unwrap()
}

#[test]
fn play_other_stays_manipulation_in_joint_commands_memory_and_decision_history() {
    let mut world = HeadlessScenarioBuilder::new(96003)
        .agent("subject", SUBJECT, Vec3f::ZERO)
        .build()
        .unwrap();
    let entity = world.entity_id("subject").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        96003,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::newborn(SUBJECT, entity, genome, phenotype, Tick::ZERO).unwrap(),
        )
        .unwrap();
    let toy = world
        .spawn_toy("fixed", Vec3f::new(0.1, 0.0, 0.0), false)
        .unwrap();
    let draft = draft(&mut world, DriveSnapshot::baseline());
    let play = candidate(&draft, HeadlessActionIds::PLAY, toy);
    let grab = candidate(&draft, HeadlessActionIds::GRAB, toy);
    let vocal = *draft
        .candidates()
        .iter()
        .find(|c| c.kind == ActionKind::Vocalize)
        .unwrap();
    let posture = *draft
        .candidates()
        .iter()
        .find(|c| c.action_id == HeadlessActionIds::NO_POSTURE)
        .unwrap();
    assert_eq!(play.family, CandidateActionFamily::Other);
    assert_eq!(play.kind, ActionKind::Interact);
    for other in [vocal, posture] {
        assert_eq!(other.family, CandidateActionFamily::Other);
        assert_ne!(other.features, play.features);
    }
    let query = MemoryQueryEncoderV2::encode_candidate(&draft, &play).unwrap();
    let grip_query = MemoryQueryEncoderV2::encode_candidate(&draft, &grab).unwrap();
    assert_eq!(query.action_family(), CandidateActionFamily::Other);
    assert_eq!(grip_query.action_family(), CandidateActionFamily::Contact);
    assert_ne!(query.features(), grip_query.features());
    let frame = draft.finalize(PerceptionContextBlock::empty()).unwrap();
    let command = play
        .to_command(SUBJECT, Confidence::new(1.0).unwrap())
        .unwrap();
    let mut slots = [0; 6];
    slots[2] = play.candidate_index + 1;
    slots[3] = vocal.candidate_index + 1;
    slots[4] = posture.candidate_index + 1;
    let bundle = factorized_motor_bundle_for_candidates(
        SUBJECT,
        ExperienceSequenceId(1),
        Tick::ZERO,
        &frame,
        slots,
        &[
            MotorChannel::Manipulation,
            MotorChannel::Vocal,
            MotorChannel::Posture,
        ],
        &command,
        play.candidate_index,
        None,
        false,
    )
    .unwrap();
    assert!(
        bundle
            .channels
            .iter()
            .any(|c| c.channel == MotorChannel::Manipulation
                && c.primitive == HeadlessActionIds::PLAY)
    );
    assert!(bundle
        .channels
        .iter()
        .any(|c| c.channel == MotorChannel::Vocal && c.primitive == vocal.action_id));
    assert!(bundle
        .channels
        .iter()
        .any(|c| c.channel == MotorChannel::Posture && c.primitive == posture.action_id));
    JointActionSelectionV1::new(slots, &bundle)
        .unwrap()
        .validate_bundle(&bundle)
        .unwrap();
    let brain = brain(96003, &BrainCapacityClass::n512());
    let decision = DecisionSnapshot::from_neural_selection(
        ExperienceSequenceId(1),
        brain.phenotype_hash(),
        1,
        0,
        &frame,
        NeuralActionSelection {
            candidate_index: play.candidate_index,
            logit: 1.0,
            confidence: Confidence::new(1.0).unwrap(),
            active_tiles: 1,
            active_synapses: 1,
        },
        command,
    )
    .unwrap();
    let restored: DecisionSnapshot =
        serde_json::from_slice(&serde_json::to_vec(&decision).unwrap()).unwrap();
    assert_eq!(restored, decision);
    assert_eq!(
        restored.neural_evidence().unwrap().action_family,
        CandidateActionFamily::Other
    );
    assert_eq!(restored.selected_action.action_id, HeadlessActionIds::PLAY);
    let receipt = world
        .apply_registered_motor_bundle(&bundle, entity)
        .unwrap();
    let activation = receipt
        .channel_receipts
        .iter()
        .find(|r| r.command.channel == MotorChannel::Manipulation)
        .unwrap();
    assert_eq!(activation.command.primitive, HeadlessActionIds::PLAY);
    assert_eq!(activation.phase, ActionPhase::Completed);
    assert!(activation.play_stimulation > 0.0);
    assert_eq!(activation.physical.target_entity, Some(toy));
}

#[test]
fn ordinary_default_nano_newborn_damage_reaches_pain_without_maturing_other_chemistry() {
    let config = CanonicalNewGameConfig::phase3(240824, 1).unwrap();
    assert_eq!(config.brain_class, BrainScaleTier::Nano512);
    let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let game = create_canonical_new_game(&config, &foundation).unwrap();
    let record = game.world.organism_registry().get(SUBJECT).unwrap();
    let newborn = record.biochemistry();
    let hurt = newborn
        .advance_with_age(
            Tick(1),
            Tick(1),
            BodyEventDelta {
                damage: 0.15,
                ..BodyEventDelta::zero()
            },
            record.phenotype(),
        )
        .unwrap();
    let quiet = newborn
        .advance_with_age(Tick(1), Tick(1), BodyEventDelta::zero(), record.phenotype())
        .unwrap();
    println!(
        "ordinary Nano damage=.15 injury={} pain={} expression={}",
        hurt.body.injury, hurt.homeostasis.drives.pain, hurt.development.biochemical_expression
    );
    assert!(hurt.body.injury > newborn.body.injury);
    assert!((hurt.homeostasis.drives.pain - 0.12).abs() < 1e-6);
    assert_eq!(quiet.homeostasis.drives.pain, 0.0);
    assert_eq!(hurt.development.biochemical_expression, 0.0);
    let meal = |damage| {
        newborn
            .advance_with_age(
                Tick(1),
                Tick(1),
                BodyEventDelta {
                    nutrition: 1.0,
                    damage,
                    ..BodyEventDelta::zero()
                },
                record.phenotype(),
            )
            .unwrap()
    };
    let fed = meal(0.0);
    let fed_and_hurt = meal(0.15);
    assert!(fed_and_hurt.homeostasis.drives.hunger < hurt.homeostasis.drives.hunger);
    assert!(fed_and_hurt.homeostasis.hormones.dopamine > hurt.homeostasis.hormones.dopamine);
    assert_eq!(fed_and_hurt.homeostasis.drives.reproductive_drive, 0.0);
    assert_eq!(fed_and_hurt.development.biochemical_expression, 0.0);
    // Injury must not unlock any additional response to a newborn meal.
    let graph = &record.phenotype().chemistry.biochemical;
    for species in graph.species() {
        let level = |state: &BiochemistryState| {
            state
                .graph_state()
                .concentration(graph, species.id)
                .unwrap()
        };
        assert_eq!(
            level(&fed_and_hurt) - level(&hurt),
            level(&fed) - level(&quiet),
            "meal response changed for {:?}",
            species.id
        );
    }
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let hazard = world.entity_id("hazard-01").unwrap();
    let position = world.entity(entity).unwrap().position;
    world.editor_move_object(hazard, position).unwrap();
    let command = HeadlessWorldCommand::approach(organism, hazard).unwrap();
    let collision = world
        .apply_registered_command(&command, entity, Tick(1))
        .unwrap();
    assert!(collision.action_result.body_event.damage > 0.0);
    assert!(collision.biology_after.homeostasis.drives.pain > 0.0);
    println!(
        "ordinary Nano real collision damage={} pain={}",
        collision.action_result.body_event.damage, collision.biology_after.homeostasis.drives.pain
    );
}
