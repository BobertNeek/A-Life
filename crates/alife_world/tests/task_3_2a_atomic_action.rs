use alife_core::{
    ActionCommand, ActionId, ActionKind, ActionTarget, BiochemistryState, BodyEventDelta,
    BrainCapacityClass, ChannelCommand, Confidence, CreatureGenome, DurationTicks,
    ExperienceSequenceId, FoundationGeneticIdentity, Intensity, MotorChannel, MotorCommandBundle,
    OrganismId, PhysicalContactKind, Tick, Vec3f, WorldEntityId,
};
use alife_world::{
    HeadlessActionIds, HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand,
    WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismRecord,
};

const ORGANISM_ID: OrganismId = OrganismId(7);
fn record(world_entity_id: WorldEntityId) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xE10_32A0,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let biochemistry = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    WorldOrganismRecord::new(
        ORGANISM_ID,
        world_entity_id,
        genome,
        phenotype,
        biochemistry,
        Tick::ZERO,
    )
    .unwrap()
}

fn move_command(target: Vec3f) -> ActionCommand {
    structured_command(
        ActionKind::Move.canonical_id(),
        ActionKind::Move,
        None,
        Some(target),
    )
}

fn inspect_command(target: WorldEntityId) -> ActionCommand {
    structured_command(
        ActionKind::Inspect.canonical_id(),
        ActionKind::Inspect,
        Some(target),
        None,
    )
}

fn grab_command(target: WorldEntityId) -> ActionCommand {
    structured_command(
        ActionKind::Hold.canonical_id(),
        ActionKind::Hold,
        Some(target),
        None,
    )
}

fn structured_command(
    action_id: ActionId,
    kind: ActionKind,
    target_entity: Option<WorldEntityId>,
    target_position: Option<Vec3f>,
) -> ActionCommand {
    ActionCommand::structured(
        ORGANISM_ID,
        action_id,
        kind,
        ActionTarget::new(target_entity, target_position),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(0.9).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap()
}

fn world_with_agent() -> (HeadlessWorld, WorldEntityId) {
    let world = HeadlessScenarioBuilder::new(32_001)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .build()
        .unwrap();
    let agent = world.entity_id("agent").unwrap();
    (world, agent)
}

fn register(world: &mut HeadlessWorld, agent: WorldEntityId) {
    world.register_organism_record(record(agent)).unwrap();
}

fn zero_only_event(event: BodyEventDelta, energy: f32) {
    assert_eq!(event.energy, energy);
    assert_eq!(event.damage, 0.0);
    assert_eq!(event.temperature_stress, 0.0);
    assert_eq!(event.nutrition, 0.0);
    assert_eq!(event.social_contact, 0.0);
    assert_eq!(event.sleep_recovery, 0.0);
    assert_eq!(event.mating_opportunity, 0.0);
}

#[test]
fn registered_move_transaction_advances_authoritative_biology_once() {
    let (mut world, agent) = world_with_agent();
    register(&mut world, agent);
    let before = *world
        .organism_registry()
        .get(ORGANISM_ID)
        .unwrap()
        .biochemistry();

    let receipt = world
        .apply_registered_command(&move_command(Vec3f::new(0.5, 0.0, 0.0)), agent, Tick(1))
        .unwrap();

    assert!(receipt.action_result.execution.succeeded);
    assert_eq!(receipt.outcome_tick, Tick(1));
    assert_eq!(receipt.biology_before, before);
    assert_eq!(receipt.biology_after.tick, Tick(1));
    assert_eq!(
        receipt.biology_after,
        before
            .advance(
                Tick(1),
                receipt.action_result.body_event,
                world
                    .organism_registry()
                    .get(ORGANISM_ID)
                    .unwrap()
                    .phenotype(),
            )
            .unwrap()
    );
    assert_eq!(
        world
            .organism_registry()
            .get(ORGANISM_ID)
            .unwrap()
            .biochemistry(),
        &receipt.biology_after
    );
    assert_eq!(
        world.entity(agent).unwrap().position,
        Vec3f::new(0.1, 0.0, 0.0)
    );
    assert_eq!(receipt.action_result.body_event.nutrition, 0.0);
    assert_eq!(receipt.action_result.body_event.damage, 0.0);
    assert_eq!(receipt.action_result.body_event.energy, -0.04);
    zero_only_event(receipt.action_result.body_event, -0.04);
}

#[test]
fn registered_food_transaction_reports_actual_nutrition() {
    let mut world = HeadlessScenarioBuilder::new(32_002)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.6)
        .build()
        .unwrap();
    let agent = world.entity_id("agent").unwrap();
    let food = world.entity_id("food").unwrap();
    register(&mut world, agent);
    assert!(
        world
            .apply_registered_command(&grab_command(food), agent, Tick(1))
            .unwrap()
            .action_result
            .execution
            .succeeded
    );
    world.advance_tick();

    let receipt = world
        .apply_registered_command(
            &HeadlessWorldCommand::eat(ORGANISM_ID, food).unwrap(),
            agent,
            Tick(world.tick().raw() + 1),
        )
        .unwrap();

    assert!(receipt.action_result.execution.succeeded);
    assert_eq!(receipt.action_result.body_event.nutrition, 0.6);
    assert_eq!(receipt.action_result.body_event.damage, 0.0);
    assert_eq!(receipt.action_result.body_event.energy, 0.6_f32 * 0.5);
    assert_eq!(receipt.action_result.observation.reward_valence.raw(), 0.0);
    assert_eq!(receipt.action_result.body_event.temperature_stress, 0.0);
    assert_eq!(receipt.action_result.body_event.social_contact, 0.0);
    assert_eq!(receipt.action_result.body_event.sleep_recovery, 0.0);
    assert_eq!(receipt.action_result.body_event.mating_opportunity, 0.0);
    assert_eq!(receipt.biology_after.tick, Tick(2));
    assert!(world.entity(food).unwrap().is_consumed());
}

#[test]
fn movement_sweeps_hazards_only_along_the_executed_segment() {
    for blocked in [false, true] {
        let mut scenario =
            HeadlessScenarioBuilder::new(32_032).agent("agent", ORGANISM_ID, Vec3f::ZERO);
        if blocked {
            // The solid surface crosses the path before the hazard surface;
            // both movement endpoints remain outside the solid sphere.
            scenario = scenario.obstacle("wall", Vec3f::new(0.05, 0.0, 0.749), 0.75);
        }
        let mut world = scenario.build().unwrap();
        let agent = world.entity_id("agent").unwrap();
        let hazard = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "grazed-hazard".to_string(),
                kind: WorldObjectKind::Hazard,
                organism_id: None,
                position: Vec3f::new(0.05, 0.0, 0.095),
                nutrition: 0.0,
                hazard_pain: 0.2,
                radius: 0.1,
                token_id: None,
            })
            .unwrap();
        let hazard_object = world.entity(hazard).unwrap();
        let target = Vec3f::new(0.1, 0.0, 0.0);
        for endpoint in [Vec3f::ZERO, target] {
            let delta = Vec3f::new(
                endpoint.x - hazard_object.position.x,
                endpoint.y - hazard_object.position.y,
                endpoint.z - hazard_object.position.z,
            );
            assert!(
                (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z).sqrt()
                    > hazard_object.radius
            );
        }
        register(&mut world, agent);

        let receipt = world
            .apply_registered_command(&move_command(target), agent, Tick(1))
            .unwrap();

        assert_eq!(receipt.biology_after.tick, Tick(1));
        if blocked {
            assert!(!receipt.action_result.execution.succeeded);
            assert_eq!(
                receipt.action_result.execution.physical.contact,
                PhysicalContactKind::Blocked
            );
            assert_eq!(world.entity(agent).unwrap().position, Vec3f::ZERO);
            assert_eq!(receipt.action_result.body_event.damage, 0.0);
            assert!(!receipt.action_result.touched_entities.contains(&hazard));
        } else {
            assert!(receipt.action_result.execution.succeeded);
            assert_eq!(
                receipt.action_result.execution.physical.contact,
                PhysicalContactKind::Collision
            );
            assert_eq!(world.entity(agent).unwrap().position, target);
            assert_eq!(
                receipt.action_result.execution.physical.target_entity,
                Some(hazard)
            );
            assert_eq!(receipt.action_result.touched_entities, vec![hazard]);
            assert_eq!(receipt.action_result.body_event.damage, 0.2);
            assert_eq!(receipt.action_result.body_event.energy, -0.08);
        }
    }
}

#[test]
fn incidental_hazard_contact_preserves_factorized_action_outcome() {
    let mut world = HeadlessScenarioBuilder::new(32_031)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .food("food", Vec3f::ZERO, 0.6)
        .hazard("hazard", Vec3f::ZERO, 0.2)
        .build()
        .unwrap();
    let agent = world.entity_id("agent").unwrap();
    let food = world.entity_id("food").unwrap();
    let hazard = world.entity_id("hazard").unwrap();
    register(&mut world, agent);
    assert!(
        world
            .apply_registered_command(&grab_command(food), agent, Tick(1))
            .unwrap()
            .action_result
            .execution
            .succeeded
    );
    world.advance_tick();
    let channel = ChannelCommand::new(
        MotorChannel::Manipulation,
        HeadlessActionIds::EAT,
        Some(ActionTarget::new(Some(food), None)),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let locomotion = ChannelCommand::new(
        MotorChannel::Locomotion,
        ActionKind::Move.canonical_id(),
        Some(ActionTarget::new(None, Some(Vec3f::new(0.1, 0.0, 0.0)))),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let bundle = MotorCommandBundle::new(
        ORGANISM_ID,
        ExperienceSequenceId::new(1).unwrap(),
        world.tick(),
        vec![locomotion, channel],
    )
    .unwrap();

    let receipt = world.apply_registered_motor_bundle(&bundle, agent).unwrap();

    assert!(receipt.succeeded);
    assert_eq!(
        receipt.joint.execution.contact,
        PhysicalContactKind::Collision
    );
    assert_eq!(receipt.joint.execution.target_entity, Some(hazard));
    let manipulation = receipt
        .channel_receipts
        .iter()
        .find(|channel| channel.command.channel == MotorChannel::Manipulation)
        .unwrap();
    assert_eq!(manipulation.physical.contact, PhysicalContactKind::Consumed);
    assert_eq!(manipulation.physical.target_entity, Some(food));
    assert_eq!(
        receipt
            .channel_receipts
            .iter()
            .find(|channel| channel.command.channel == MotorChannel::Locomotion)
            .unwrap()
            .physical
            .contact,
        PhysicalContactKind::Collision
    );
    // Movement and persistent contact observe the same hazard, so the joint
    // biological interval records its injury once.
    assert_eq!(receipt.body_event.damage, 0.2);
    assert_eq!(receipt.body_event.nutrition, 0.6);
}

#[test]
fn registered_zero_only_event_profiles_keep_unmodeled_fields_zero() {
    let mut failed_world = HeadlessScenarioBuilder::new(32_010)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .hazard("hazard", Vec3f::new(1.0, 0.0, 0.0), 0.7)
        .build()
        .unwrap();
    let failed_agent = failed_world.entity_id("agent").unwrap();
    let hazard = failed_world.entity_id("hazard").unwrap();
    register(&mut failed_world, failed_agent);
    let failed = failed_world
        .apply_registered_command(
            &HeadlessWorldCommand::eat(ORGANISM_ID, hazard).unwrap(),
            failed_agent,
            Tick(1),
        )
        .unwrap();
    assert!(!failed.action_result.execution.succeeded);
    assert_eq!(
        failed.action_result.execution.physical.contact,
        PhysicalContactKind::Touch
    );
    assert_eq!(
        failed.action_result.execution.physical.target_entity,
        Some(hazard)
    );
    assert_eq!(failed.action_result.touched_entities, vec![hazard]);
    assert_eq!(failed.action_result.observation.pain_delta.raw(), 0.7);
    assert_eq!(failed.action_result.body_event.energy, -0.08);
    assert_eq!(failed.action_result.body_event.damage, 0.7);
    assert_eq!(failed.action_result.body_event.nutrition, 0.0);
    assert_eq!(failed.action_result.observation.reward_valence.raw(), 0.0);

    let mut blocked_world = HeadlessScenarioBuilder::new(32_011)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .obstacle("obstacle", Vec3f::new(0.8, 0.0, 0.0), 0.75)
        .build()
        .unwrap();
    let blocked_agent = blocked_world.entity_id("agent").unwrap();
    register(&mut blocked_world, blocked_agent);
    let blocked = blocked_world
        .apply_registered_command(
            &move_command(Vec3f::new(1.0, 0.0, 0.0)),
            blocked_agent,
            Tick(1),
        )
        .unwrap();
    assert!(!blocked.action_result.execution.succeeded);
    zero_only_event(blocked.action_result.body_event, -0.03);
    assert_eq!(blocked.action_result.observation.reward_valence.raw(), 0.0);

    let (mut invalid_world, invalid_agent) = world_with_agent();
    register(&mut invalid_world, invalid_agent);
    let invalid = invalid_world
        .apply_registered_command(
            &HeadlessWorldCommand::eat(ORGANISM_ID, WorldEntityId(999)).unwrap(),
            invalid_agent,
            Tick(1),
        )
        .unwrap();
    assert!(!invalid.action_result.execution.succeeded);
    zero_only_event(invalid.action_result.body_event, -0.01);
    assert_eq!(invalid.action_result.observation.reward_valence.raw(), 0.0);

    let (mut idle_world, idle_agent) = world_with_agent();
    register(&mut idle_world, idle_agent);
    let idle = idle_world
        .apply_registered_command(
            &HeadlessWorldCommand::idle(ORGANISM_ID).unwrap(),
            idle_agent,
            Tick(1),
        )
        .unwrap();
    zero_only_event(idle.action_result.body_event, -0.01);

    let mut inspect_world = HeadlessScenarioBuilder::new(32_012)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let inspect_agent = inspect_world.entity_id("agent").unwrap();
    let inspect_target = inspect_world.entity_id("food").unwrap();
    register(&mut inspect_world, inspect_agent);
    let inspect = inspect_world
        .apply_registered_command(&inspect_command(inspect_target), inspect_agent, Tick(1))
        .unwrap();
    zero_only_event(inspect.action_result.body_event, -0.01);

    let mut grab_world = HeadlessScenarioBuilder::new(32_013)
        .agent("agent", ORGANISM_ID, Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let grab_agent = grab_world.entity_id("agent").unwrap();
    let grab_target = grab_world.entity_id("food").unwrap();
    register(&mut grab_world, grab_agent);
    let grab = grab_world
        .apply_registered_command(&grab_command(grab_target), grab_agent, Tick(1))
        .unwrap();
    zero_only_event(grab.action_result.body_event, -0.03);
}

fn assert_registered_idle_rejected_without_mutation(
    world: &mut HeadlessWorld,
    target: WorldEntityId,
    tick: Tick,
) {
    let before_signature = world.canonical_signature_digest().unwrap();
    let before_record = world.organism_registry().get(ORGANISM_ID).cloned();
    assert!(world
        .apply_registered_command(
            &HeadlessWorldCommand::idle(ORGANISM_ID).unwrap(),
            target,
            tick,
        )
        .is_err());
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        before_signature
    );
    assert_eq!(
        world.organism_registry().get(ORGANISM_ID),
        before_record.as_ref()
    );
}

#[test]
fn registered_transaction_rejects_dead_record_without_mutation() {
    let (mut world, agent) = world_with_agent();
    let mut dead = record(agent);
    dead.mark_dead(Tick::ZERO).unwrap();
    world.register_organism_record(dead).unwrap();
    assert_registered_idle_rejected_without_mutation(&mut world, agent, Tick(1));
}
