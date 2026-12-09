use alife_core::{
    ActionKind, BiochemistryState, BrainCapacityClass, ChannelCommand, Confidence, CreatureGenome,
    DurationTicks, ExperienceSequenceId, FoundationGeneticIdentity, Intensity, MotorChannel,
    MotorCommandBundle, OrganismId, TeacherPerceptionChannel, Tick, Vec3f, WorldEntityId,
};
use alife_world::{HeadlessScenarioBuilder, WorldOrganismRecord};

fn record() -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xA0A2_0001,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let biochemistry = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    WorldOrganismRecord::new(
        OrganismId(44),
        WorldEntityId(144),
        genome,
        phenotype,
        biochemistry,
        Tick::ZERO,
    )
    .unwrap()
}

fn registered_world() -> (alife_world::HeadlessWorld, WorldEntityId) {
    let organism_id = OrganismId(44);
    let mut world = HeadlessScenarioBuilder::new(0xA0A2_00E1)
        .agent("organism", organism_id, Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 1.0)
        .build()
        .unwrap();
    let entity_id = world.entity_id("organism").unwrap();
    let mut organism = record();
    organism = WorldOrganismRecord::new(
        organism_id,
        entity_id,
        organism.genome().clone(),
        organism.phenotype().clone(),
        *organism.biochemistry(),
        Tick::ZERO,
    )
    .unwrap();
    world.replace_organism_registry_exact([organism]).unwrap();
    (world, entity_id)
}

#[test]
fn production_sensing_and_motor_execution_consume_embodiment_state() {
    let (baseline_world, entity_id) = registered_world();
    let mut calibrated_world = baseline_world.clone();
    let mut calibrated_record = calibrated_world
        .organism_registry()
        .get(OrganismId(44))
        .unwrap()
        .clone();
    let mut embodiment = calibrated_record.embodiment().clone();
    embodiment
        .replace_calibration(
            Tick::ZERO,
            vec![-1.0; embodiment.sensor_calibration().len()],
            vec![-1.0; embodiment.effector_controllability().len()],
            vec![-1.0; embodiment.body_schema().len()],
        )
        .unwrap();
    calibrated_record
        .replace_embodiment_state(embodiment)
        .unwrap();
    calibrated_world
        .replace_organism_registry_exact([calibrated_record])
        .unwrap();

    let baseline_sensory = baseline_world
        .sensory_report(OrganismId(44), Tick::ZERO)
        .unwrap();
    let calibrated_sensory = calibrated_world
        .sensory_report(OrganismId(44), Tick::ZERO)
        .unwrap();
    assert!(
        calibrated_sensory.core_snapshot.channels.visual_affordance[0]
            < baseline_sensory.core_snapshot.channels.visual_affordance[0]
    );

    let channel = ChannelCommand::new(
        MotorChannel::Locomotion,
        ActionKind::Move.canonical_id(),
        None,
        Vec3f::new(1.0, 0.0, 0.0),
        Intensity::new(0.8).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let bundle = MotorCommandBundle::new(
        OrganismId(44),
        ExperienceSequenceId(1),
        Tick::ZERO,
        vec![channel],
    )
    .unwrap();
    let mut baseline_motor_world = baseline_world;
    let baseline_receipt = baseline_motor_world
        .apply_registered_motor_bundle(&bundle, entity_id)
        .unwrap();
    let calibrated_receipt = calibrated_world
        .apply_registered_motor_bundle(&bundle, entity_id)
        .unwrap();
    assert!(
        calibrated_receipt.joint.execution.displacement.x
            < baseline_receipt.joint.execution.displacement.x
    );
}

#[test]
fn teacher_signals_require_a_grounded_actor_and_enter_normal_sensing() {
    let learner = OrganismId(501);
    let teacher = OrganismId(502);
    let mut world = HeadlessScenarioBuilder::new(0xA0A2_00E2)
        .agent("learner", learner, Vec3f::ZERO)
        .social_agent("teacher", teacher, Vec3f::new(0.5, 0.0, 0.0), 0.75)
        .token("not-an-actor", Vec3f::new(0.25, 0.0, 0.0), 9)
        .build()
        .unwrap();
    assert!(world
        .grounded_teacher_actor(world.entity_id("not-an-actor").unwrap())
        .is_err());
    let actor = world
        .grounded_teacher_actor(world.entity_id("teacher").unwrap())
        .unwrap();
    actor
        .speak(
            &mut world,
            Some(learner),
            vec![alife_core::LanguageTokenId::new(77).unwrap()],
            TeacherPerceptionChannel::Hearing,
        )
        .unwrap();
    let sensory = world.sensory_report(learner, Tick::ZERO).unwrap();
    assert!(sensory
        .core_snapshot
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|token| token.token_id == 77
            && token.teacher_channel == Some(TeacherPerceptionChannel::Hearing)));
}
