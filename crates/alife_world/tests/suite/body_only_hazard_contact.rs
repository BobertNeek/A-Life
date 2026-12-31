//! Ordinary stationary contact accounting, independent of reflex candidates.
use alife_core::*;
use alife_world::persistence::{AssetManifest, PortableSaveFile, RuntimeConfig};
use alife_world::*;
use std::collections::BTreeMap;

fn snapshot(world: &HeadlessWorld) -> String {
    PortableSaveFile::from_headless_world(
        "body-contact",
        world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        vec![],
    )
    .unwrap()
    .to_json_string_pretty()
    .unwrap()
}

const ORGANISM: OrganismId = OrganismId(1);
fn fixture() -> (HeadlessWorld, WorldEntityId) {
    let mut world = HeadlessScenarioBuilder::new(4249).agent("creature", ORGANISM, Vec3f::ZERO).build().unwrap();
    let body = world.entity_id("creature").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        4249,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    world
        .register_organism_record(WorldOrganismRecord::newborn(ORGANISM, body, genome, phenotype, Tick::ZERO).unwrap())
        .unwrap();
    (world, body)
}
fn event(recovery: f32, damage: f32) -> BTreeMap<u64, BodyEventDelta> {
    BTreeMap::from([(ORGANISM.raw(), BodyEventDelta { sleep_recovery: recovery, damage, ..BodyEventDelta::zero() })])
}
fn hazard(world: &mut HeadlessWorld, pain: f32) {
    world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "stationary-contact".into(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position: Vec3f::new(0.2, 0.0, 0.0),
            nutrition: 0.0,
            hazard_pain: pain,
            radius: 0.6,
            token_id: None,
        })
        .unwrap();
}
#[test]
fn body_only_contact_interrupts_sleep_even_when_withdrawal_is_blocked() {
    for blocked in [false, true] {
        let (mut world, body) = fixture();
        world.try_advance_tick_with_body_events(&event(1.0, 0.0)).unwrap();
        let before = world.organism_registry().get(ORGANISM).unwrap().clone();
        assert!(before.biochemistry().body.sleeping);
        hazard(&mut world, 0.4);
        if blocked {
            world
                .editor_spawn_object(WorldEditorSpawnSpec {
                    label: "withdrawal-blocker".into(),
                    kind: WorldObjectKind::Obstacle,
                    organism_id: None,
                    position: Vec3f::new(-0.05, 0.0, 0.0),
                    nutrition: 0.0,
                    hazard_pain: 0.0,
                    radius: 0.1,
                    token_id: None,
                })
                .unwrap();
        }
        let yaw = world.entity(body).unwrap().body_yaw;
        let receipt = world.try_advance_tick_with_body_contact_candidate(&event(1.0, 0.0)).unwrap();
        assert_eq!(receipt.responses.len(), 1);
        let response = &receipt.responses[0];
        assert_eq!(response.schema_version, 1);
        assert!(response.sleep_recovery_interrupted);
        assert_eq!(response.requested_sleep_recovery, 1.0);
        let withdrawal = response.withdrawal.as_ref().unwrap();
        assert_eq!(withdrawal.direction_basis, WithdrawalDirectionBasis::LocalizedContact);
        assert_eq!(withdrawal.blocked, blocked);
        assert_eq!(response.applied_body_event.sleep_recovery, 0.0);
        if blocked {
            assert_eq!(withdrawal.displacement, Vec3f::ZERO);
            assert_eq!(world.entity(body).unwrap().position, Vec3f::ZERO);
        } else {
            assert!(withdrawal.displacement.x < 0.0);
        }
        assert_eq!(world.entity(body).unwrap().body_yaw, yaw);
        let after = world.organism_registry().get(ORGANISM).unwrap().biochemistry();
        assert!(!after.body.sleeping);
        assert_eq!(
            *after,
            before
                .biochemistry()
                .advance(receipt.outcome_tick, response.applied_body_event, before.phenotype())
                .unwrap()
        );
        assert!(after.body.injury > before.biochemistry().body.injury);
        if !blocked {
            world.editor_remove_object(world.entity_id("stationary-contact").unwrap()).unwrap();
            let position = world.entity(body).unwrap().position;
            let next = world.try_advance_tick_with_body_contact_candidate(&event(1.0, 0.0)).unwrap();
            assert!(next.responses.is_empty());
            assert_eq!(world.entity(body).unwrap().position, position);
            assert!(world.organism_registry().get(ORGANISM).unwrap().biochemistry().body.sleeping);
        }
    }
}

fn locomotion_bundle(world: &HeadlessWorld, direction: Vec3f, orientation: Option<ActionId>) -> MotorCommandBundle {
    let make = |channel, id, target| {
        ChannelCommand::new(
            channel,
            id,
            target,
            Vec3f::ZERO,
            Intensity::new(1.).unwrap(),
            DurationTicks::new(1),
            0.,
            Confidence::new(1.).unwrap(),
            0,
        )
        .unwrap()
    };
    let mut channels = vec![make(
        MotorChannel::Locomotion,
        ActionKind::Move.canonical_id(),
        Some(ActionTarget::new(None, Some(direction))),
    )];
    if let Some(turn) = orientation {
        channels.push(make(MotorChannel::Orientation, turn, None));
    }
    MotorCommandBundle::new(ORGANISM, ExperienceSequenceId(world.tick().raw() + 1), world.tick(), channels).unwrap()
}

#[test]
fn carrying_mid_turn_continues_identically_after_restore() {
    let (mut world, body) = fixture();
    let toy = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "toy".into(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: Vec3f::new(0.3, 0., 0.),
            nutrition: 0.5,
            hazard_pain: 0.,
            radius: 0.1,
            token_id: None,
        })
        .unwrap();
    let mut reaching = world.clone();
    let mut reach = locomotion_bundle(&world, Vec3f::new(1., 0., 0.), None);
    reach.channels.push(
        ChannelCommand::new(
            MotorChannel::Manipulation,
            HeadlessActionIds::GRAB,
            Some(ActionTarget::new(Some(toy), None)),
            Vec3f::ZERO,
            Intensity::new(1.).unwrap(),
            DurationTicks::new(1),
            0.,
            Confidence::new(1.).unwrap(),
            0,
        )
        .unwrap(),
    );
    let first = reaching.apply_registered_motor_bundle(&reach, body).unwrap();
    assert!((first.joint.execution.displacement.x - 0.0224).abs() < 1e-6);
    assert_eq!(reaching.entity(toy).unwrap().carried_by, Some(ORGANISM));
    reaching.try_advance_tick().unwrap();
    let carry = locomotion_bundle(&reaching, Vec3f::new(1., 0., 0.), None);
    let second = reaching.apply_registered_motor_bundle(&carry, body).unwrap();
    assert!((second.joint.execution.displacement.x - 0.0168).abs() < 1e-6);
    let grab = ActionCommand::structured(
        ORGANISM,
        HeadlessActionIds::GRAB,
        ActionKind::Hold,
        ActionTarget::new(Some(toy), None),
        Intensity::new(1.).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(world.apply_command(&grab).unwrap().execution.succeeded);
    let target = Vec3f::new(-1., 0., 0.);
    let advance = |world: &mut HeadlessWorld| {
        let bundle = locomotion_bundle(world, target, None);
        let r = world.apply_registered_motor_bundle(&bundle, body).unwrap();
        world.try_advance_tick().unwrap();
        r
    };
    for _ in 0..6 {
        advance(&mut world);
    }
    let mut restored = PortableSaveFile::from_json_str(&snapshot(&world)).unwrap().restore_headless_world().unwrap();
    for _ in 0..6 {
        assert_eq!(advance(&mut world), advance(&mut restored));
        assert_eq!(snapshot(&world), snapshot(&restored));
        assert_eq!(world.entity(toy).unwrap().carried_by, Some(ORGANISM));
    }
}
