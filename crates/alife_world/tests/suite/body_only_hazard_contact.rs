//! Ordinary stationary contact accounting, independent of reflex candidates.
use std::collections::BTreeMap;

use alife_core::*;
use alife_world::*;

use crate::fx;

const ORGANISM: OrganismId = OrganismId(1);

fn snapshot(world: &HeadlessWorld) -> String {
    fx::save_world("body-contact", world, BrainScaleTier::Nano512, vec![]).to_json_string_pretty().unwrap()
}

fn fixture() -> (HeadlessWorld, WorldEntityId) {
    let mut world = HeadlessScenarioBuilder::new(4249).agent("creature", ORGANISM, Vec3f::ZERO).build().unwrap();
    let body = fx::register_founder(&mut world, 4249, ORGANISM, "creature");
    (world, body)
}

fn sleep_event() -> BTreeMap<u64, BodyEventDelta> {
    BTreeMap::from([(ORGANISM.raw(), BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() })])
}

#[test]
fn body_only_contact_interrupts_sleep_even_when_withdrawal_is_blocked() {
    for blocked in [false, true] {
        let (mut world, body) = fixture();
        world.try_advance_tick_with_body_events(&sleep_event()).unwrap();
        let before = world.organism_registry().get(ORGANISM).unwrap().clone();
        assert!(before.biochemistry().body.sleeping);
        world
            .editor_spawn_object(WorldEditorSpawnSpec {
                hazard_pain: 0.4,
                ..WorldEditorSpawnSpec::simple(
                    "stationary-contact",
                    WorldObjectKind::Hazard,
                    Vec3f::new(0.2, 0.0, 0.0),
                    0.6,
                )
            })
            .unwrap();
        if blocked {
            world
                .editor_spawn_object(WorldEditorSpawnSpec::simple(
                    "withdrawal-blocker",
                    WorldObjectKind::Obstacle,
                    Vec3f::new(-0.05, 0.0, 0.0),
                    0.1,
                ))
                .unwrap();
        }
        let yaw = world.entity(body).unwrap().body_yaw;
        let receipt = world.try_advance_tick_with_body_contact_candidate(&sleep_event()).unwrap();
        assert_eq!(receipt.responses.len(), 1);
        let r = &receipt.responses[0];
        assert_eq!(
            (
                r.schema_version,
                r.sleep_recovery_interrupted,
                r.requested_sleep_recovery,
                r.applied_body_event.sleep_recovery
            ),
            (1, true, 1.0, 0.0)
        );
        let w = r.withdrawal.as_ref().unwrap();
        assert_eq!((w.direction_basis, w.blocked), (WithdrawalDirectionBasis::LocalizedContact, blocked));
        if blocked {
            assert_eq!((w.displacement, world.entity(body).unwrap().position), (Vec3f::ZERO, Vec3f::ZERO));
        } else {
            assert!(w.displacement.x < 0.0);
        }
        assert_eq!(world.entity(body).unwrap().body_yaw, yaw);
        let after = world.organism_registry().get(ORGANISM).unwrap().biochemistry();
        assert!(!after.body.sleeping && after.body.injury > before.biochemistry().body.injury);
        assert_eq!(
            *after,
            before.biochemistry().advance(receipt.outcome_tick, r.applied_body_event, before.phenotype()).unwrap()
        );
        if !blocked {
            world.editor_remove_object(world.entity_id("stationary-contact").unwrap()).unwrap();
            let pos = world.entity(body).unwrap().position;
            let next = world.try_advance_tick_with_body_contact_candidate(&sleep_event()).unwrap();
            assert!(next.responses.is_empty() && world.entity(body).unwrap().position == pos);
            assert!(world.organism_registry().get(ORGANISM).unwrap().biochemistry().body.sleeping);
        }
    }
}

fn locomotion_bundle(world: &HeadlessWorld, direction: Vec3f) -> MotorCommandBundle {
    MotorCommandBundle::new(
        ORGANISM,
        ExperienceSequenceId(world.tick().raw() + 1),
        world.tick(),
        vec![fx::ch_cmd(
            MotorChannel::Locomotion,
            ActionKind::Move.canonical_id(),
            Some(ActionTarget::new(None, Some(direction))),
        )],
    )
    .unwrap()
}

#[test]
fn carrying_mid_turn_continues_identically_after_restore() {
    let (mut world, body) = fixture();
    let toy = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            nutrition: 0.5,
            ..WorldEditorSpawnSpec::simple("toy", WorldObjectKind::Food, Vec3f::new(0.3, 0., 0.), 0.1)
        })
        .unwrap();
    let mut reaching = world.clone();
    let mut reach = locomotion_bundle(&world, Vec3f::new(1., 0., 0.));
    reach.channels.push(fx::ch_cmd(
        MotorChannel::Manipulation,
        HeadlessActionIds::GRAB,
        Some(ActionTarget::new(Some(toy), None)),
    ));
    let first = reaching.apply_registered_motor_bundle(&reach, body).unwrap();
    assert!((first.joint.execution.displacement.x - 0.0224).abs() < 1e-6);
    assert_eq!(reaching.entity(toy).unwrap().carried_by, Some(ORGANISM));
    reaching.try_advance_tick().unwrap();
    let second =
        reaching.apply_registered_motor_bundle(&locomotion_bundle(&reaching, Vec3f::new(1., 0., 0.)), body).unwrap();
    assert!((second.joint.execution.displacement.x - 0.0168).abs() < 1e-6);
    let grab = fx::cmd(ORGANISM, HeadlessActionIds::GRAB, ActionKind::Hold, ActionTarget::new(Some(toy), None), 1.0);
    assert!(world.apply_command(&grab).unwrap().execution.succeeded);
    let target = Vec3f::new(-1., 0., 0.);
    let advance = |w: &mut HeadlessWorld| {
        let r = w.apply_registered_motor_bundle(&locomotion_bundle(w, target), body).unwrap();
        w.try_advance_tick().unwrap();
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
