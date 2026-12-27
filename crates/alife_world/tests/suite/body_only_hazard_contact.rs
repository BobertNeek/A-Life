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
fn body_only_stationary_sleep_delivers_fresh_contact_once_without_movement() {
    let (mut world, body) = fixture();
    world.try_advance_tick_with_body_events(&event(1.0, 0.0)).unwrap();
    let record = world.organism_registry().get(ORGANISM).unwrap().clone();
    assert!(record.biochemistry().body.sleeping);
    let position = world.entity(body).unwrap().position;
    hazard(&mut world, 0.4);
    world.try_advance_tick_with_body_events(&event(1.0, 0.0)).unwrap();
    let expected =
        record.biochemistry().advance(Tick(2), event(1.0, 0.4)[&ORGANISM.raw()], record.phenotype()).unwrap();
    assert_eq!(*world.organism_registry().get(ORGANISM).unwrap().biochemistry(), expected);
    assert!(expected.body.injury > record.biochemistry().body.injury);
    assert_eq!(world.entity(body).unwrap().position, position);
}
#[test]
fn body_only_contact_merges_interval_damage_without_counting_it_twice() {
    for supplied in [0.0_f32, 0.2, 0.4, 0.7] {
        let (mut world, _) = fixture();
        hazard(&mut world, 0.4);
        let record = world.organism_registry().get(ORGANISM).unwrap().clone();
        let expected = record
            .biochemistry()
            .advance(Tick(1), event(0.0, supplied.max(0.4))[&ORGANISM.raw()], record.phenotype())
            .unwrap();
        world.try_advance_tick_with_body_events(&event(0.0, supplied)).unwrap();
        assert_eq!(*world.organism_registry().get(ORGANISM).unwrap().biochemistry(), expected);
    }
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

#[test]
fn body_only_candidate_restore_is_exact_and_never_repeats_an_action_interval() {
    let (mut world, body) = fixture();
    hazard(&mut world, 0.4);
    let mut restored = PortableSaveFile::from_json_str(&snapshot(&world)).unwrap().restore_headless_world().unwrap();
    let a = world.try_advance_tick_with_body_contact_candidate(&event(1.0, 0.0)).unwrap();
    let b = restored.try_advance_tick_with_body_contact_candidate(&event(1.0, 0.0)).unwrap();
    assert_eq!(a, b);
    assert_eq!(snapshot(&world), snapshot(&restored));
    let (mut world, _) = fixture();
    hazard(&mut world, 0.4);
    let command = ChannelCommand::new(
        MotorChannel::Posture,
        ActionId(1),
        None,
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let bundle =
        MotorCommandBundle::new(ORGANISM, ExperienceSequenceId::new(1).unwrap(), Tick::ZERO, vec![command]).unwrap();
    let action = world.apply_registered_motor_bundle(&bundle, body).unwrap();
    let position = world.entity(body).unwrap().position;
    let interval = world.try_advance_tick_with_body_contact_candidate(&BTreeMap::new()).unwrap();
    assert!(interval.responses.is_empty());
    assert_eq!(world.entity(body).unwrap().position, position);
    assert_eq!(*world.organism_registry().get(ORGANISM).unwrap().biochemistry(), action.biology_after);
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
fn motion_of_another_creature_tracks_its_resolved_step_and_sleep() {
    let (mut world, body) = fixture();
    let watcher = OrganismId(2);
    world.spawn_social_agent("watcher", watcher, Vec3f::new(-1.5, 0., 0.), 0.).unwrap();
    let observe = |world: &mut HeadlessWorld| {
        let tick = world.tick();
        let profile = SensorProfile::GroundedTerrainMotionV3;
        let frame = world.perception_frame(watcher, tick, profile, HomeostaticSnapshot::baseline(tick)).unwrap();
        assert_eq!(frame.grounded_object_slots().len(), 1);
        frame.grounded_object_slots()[0]
    };
    assert_eq!(observe(&mut world).relative_velocity, [0.; 3]);
    let start = world.entity(body).unwrap().position;
    let movement = locomotion_bundle(&world, Vec3f::new(1., 0., 0.), None);
    world.apply_registered_motor_bundle(&movement, body).unwrap();
    world.try_advance_tick().unwrap();
    let dx = world.entity(body).unwrap().position.x - start.x;
    // Actual newborn steps are shorter than the commanded adult speed.
    assert!(dx > 0. && dx < 0.1);
    let slot = observe(&mut world);
    assert_eq!(slot.proprioception, [0.; 2]);
    assert_eq!(slot.relative_velocity, [dx / 0.2, 0., 0.]);
    world.try_advance_tick_with_body_contact_candidate(&event(1., 0.)).unwrap();
    assert!(world.organism_registry().get(ORGANISM).unwrap().biochemistry().body.sleeping);
    assert_eq!(observe(&mut world).relative_velocity, [0.; 3]);
}

#[test]
fn motion_uses_actual_gaze_and_displacement_then_settles_while_idle_or_asleep() {
    let profile = SensorProfile::GroundedTerrainMotionV3;
    for recovery in [0., 1.] {
        let (mut world, body) = fixture();
        let toy = world.spawn_toy("ball", Vec3f::new(0.3, 0., 0.), true).unwrap();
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
        let start = world.entity(body).unwrap().position;
        let command = locomotion_bundle(&world, Vec3f::new(1., 0., 0.), Some(HeadlessActionIds::LOOK_LEFT));
        world.apply_registered_motor_bundle(&command, body).unwrap();
        world.try_advance_tick().unwrap();
        let observer = world.entity(body).unwrap();
        let dx = observer.position.x - start.x;
        assert!(dx > 0.);
        assert_eq!(observer.grounded_physical.velocity.x.to_bits(), dx.to_bits());
        assert!(observer.head_yaw > 0.3);
        let (s, c) = (observer.body_yaw + observer.head_yaw).sin_cos();
        let perceive = |world: &mut HeadlessWorld| {
            let bio = *world.organism_registry().get(ORGANISM).unwrap().biochemistry();
            world.perception_frame(ORGANISM, bio.tick, profile, bio.homeostasis).unwrap()
        };
        let moved = perceive(&mut world);
        let velocity = moved.body().neural_projection(profile).velocity.linear;
        assert!((velocity.x - c * dx / 0.2).abs() < 1e-6);
        assert!((velocity.z + s * dx / 0.2).abs() < 1e-6);
        assert!(moved.grounded_object_slots()[0].relative_velocity.iter().all(|v| v.abs() < 1e-6));
        let mut restored =
            PortableSaveFile::from_json_str(&snapshot(&world)).unwrap().restore_headless_world().unwrap();
        for state in [&mut world, &mut restored] {
            state.try_advance_tick_with_body_contact_candidate(&event(recovery, 0.)).unwrap();
            assert_eq!(state.organism_registry().get(ORGANISM).unwrap().biochemistry().body.sleeping, recovery > 0.);
            for id in [body, toy] {
                assert_eq!(state.entity(id).unwrap().grounded_physical.velocity, Vec3f::ZERO);
            }
            let frame = perceive(state);
            assert_eq!(frame.body().neural_projection(profile).velocity, Velocity::ZERO);
            assert_eq!(frame.grounded_object_slots()[0].relative_velocity.map(f32::to_bits), [0; 3]);
            assert_eq!(frame.grounded_object_slots()[0].proprioception, [0.; 2]);
        }
        assert_eq!(snapshot(&world), snapshot(&restored));
    }
}

#[test]
fn locomotion_and_body_turn_share_one_allowance_but_gaze_is_independent() {
    for (angle, primitive, expected) in [
        (15., HeadlessActionIds::TURN_LEFT, 20.),
        (15., HeadlessActionIds::TURN_RIGHT, 10.),
        (60., HeadlessActionIds::TURN_RIGHT, 20.),
        (60., HeadlessActionIds::LOOK_RIGHT, 20.),
    ] {
        let (mut world, body) = fixture();
        let yaw = f32::to_radians(angle);
        let bundle = locomotion_bundle(&world, Vec3f::new(yaw.cos(), 0., yaw.sin()), Some(primitive));
        let receipt = world.apply_registered_motor_bundle_with_shared_contact_priority(&bundle, body).unwrap();
        assert_eq!(receipt.voluntary_time_allocated, 1.);
        assert!((world.entity(body).unwrap().body_yaw.to_degrees() - expected).abs() < 1e-4);
        if primitive == HeadlessActionIds::LOOK_RIGHT {
            assert!(world.entity(body).unwrap().head_yaw < -0.3);
        }
        let expected_step = 0.1 * 0.56 * 0.4 * if angle > 30. { 0.5 } else { 1. };
        assert!((receipt.voluntary_path - expected_step).abs() < 1e-5, "{receipt:?}");
    }
}

#[test]
fn tapered_sweep_leaves_only_unused_time_for_immediate_withdrawal() {
    let (mut world, body) = fixture();
    let yaw = 20_f32.to_radians();
    let center = 0.1 + 0.0056;
    world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "swept".into(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position: Vec3f::new(center * yaw.cos(), 0., center * yaw.sin()),
            nutrition: 0.,
            hazard_pain: 0.4,
            radius: 0.1,
            token_id: None,
        })
        .unwrap();
    let bundle = locomotion_bundle(&world, Vec3f::new(0.5, 0., 60_f32.to_radians().sin()), None);
    let receipt = world.apply_registered_motor_bundle_with_shared_contact_priority(&bundle, body).unwrap();
    assert!((receipt.voluntary_time_allocated - 0.5).abs() < 1e-4);
    assert!((receipt.reflex_time_allocated - 0.5).abs() < 1e-4);
    assert!(receipt.withdrawal.unwrap().displacement.x < -0.04);
    assert!((world.entity(body).unwrap().body_yaw - yaw).abs() < 1e-5);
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
