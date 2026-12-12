use super::*;
use crate::{create_canonical_new_game, CanonicalNewGameConfig};
use alife_core::{
    channel_command_for_action, ExperienceSequenceId, FoundationWeightAsset,
    MeasuredPhysiologyTransition,
};

const OWN: OrganismId = OrganismId(1);
const PEER: OrganismId = OrganismId(2);

fn founders() -> HeadlessWorld {
    let asset =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let game =
        create_canonical_new_game(&CanonicalNewGameConfig::phase3(92_108, 2).unwrap(), &asset)
            .unwrap();
    let mut world = game.world;
    place(&mut world, OWN, Vec3f::new(-100.0, 0.0, 0.0));
    place(&mut world, PEER, Vec3f::new(-98.0, 0.0, 0.0));
    assert!(world
        .objects
        .values()
        .filter(|o| o.kind == WorldObjectKind::Agent)
        .all(|o| o.social_affinity == 0.0));
    world
}

fn entity(world: &HeadlessWorld, organism: OrganismId) -> WorldEntityId {
    world
        .organism_registry
        .get(organism)
        .unwrap()
        .world_entity_id()
}

fn place(world: &mut HeadlessWorld, organism: OrganismId, position: Vec3f) {
    let id = entity(world, organism);
    world.editor_move_object(id, position).unwrap();
}

fn touch(world: &mut HeadlessWorld) {
    let position = world.objects[&entity(world, OWN).raw()].position;
    place(world, PEER, position);
}

fn biology(world: &HeadlessWorld) -> BiochemistryState {
    *world.organism_registry.get(OWN).unwrap().biochemistry()
}

fn bundle(world: &HeadlessWorld, duplicate_channels: bool, duration: u32) -> MotorCommandBundle {
    let peer = entity(world, PEER);
    let command = HeadlessWorldCommand::approach(OWN, peer).unwrap();
    let mut channel = channel_command_for_action(MotorChannel::Locomotion, &command).unwrap();
    channel.duration_ticks = alife_core::DurationTicks::new(duration);
    let mut channels = vec![channel];
    if duplicate_channels {
        let inspect = HeadlessWorldCommand::structured(
            OWN,
            ActionKind::Inspect.canonical_id(),
            ActionKind::Inspect,
            Some(peer),
            None,
        )
        .unwrap();
        channels.push(channel_command_for_action(MotorChannel::Posture, &inspect).unwrap());
    }
    MotorCommandBundle::new(OWN, ExperienceSequenceId(1), world.tick(), channels).unwrap()
}

#[test]
fn sensed_pain_tracks_chemistry_with_unchanged_tissue_and_surroundings() {
    let mut world = founders();
    let before = biology(&world);
    for pain in [0.75, 0.0] {
        world
            .apply_organism_chemical_overrides(
                OWN,
                &alife_core::ChemicalOverrides {
                    pain: Some(pain),
                    ..Default::default()
                },
            )
            .unwrap();
        let current = biology(&world);
        assert_eq!(current.body.injury, before.body.injury);
        let report = world.sensory_report(OWN, world.tick()).unwrap();
        let grounded = world
            .perception_frame(
                OWN,
                world.tick(),
                SensorProfile::GroundedTerrainVisionV1,
                current.homeostasis,
            )
            .unwrap();
        let sensed = grounded.sensory().channels.pain_signal;
        assert_eq!(sensed, report.core_snapshot.channels.pain_signal);
        assert_eq!(sensed.raw() > 0.0, pain > 0.0);
    }
}

#[test]
fn zero_affinity_founders_receive_stationary_touch_and_natural_loneliness_relief() {
    let mut separated = founders();
    let newborn = biology(&separated);
    for _ in 0..600 {
        separated.try_advance_tick().unwrap();
    }
    let before = biology(&separated);
    assert!(before.homeostasis.drives.loneliness > newborn.homeostasis.drives.loneliness);
    let mut touching = separated.clone();
    touch(&mut touching);
    touching.try_advance_tick().unwrap();
    separated.try_advance_tick().unwrap();
    let after = biology(&touching);
    let control = biology(&separated);
    let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
    assert!(measured.homeostatic_delta.drives.loneliness < 0.0);
    assert!(measured.homeostatic_improvement() > 0.0, "{measured:?}");
    assert!(after.homeostasis.drives.loneliness < control.homeostasis.drives.loneliness);
    assert!(after.homeostasis.hormones.oxytocin > control.homeostasis.hormones.oxytocin);
    assert_eq!(
        after.biochemical_work(),
        control.biochemical_work(),
        "contact adds no biochemical graph work"
    );
    assert_eq!(before.value_profile().hormones[..9], [0.0; 9]);

    // The ordinary New Game graph can receive care at birth, but a drive at its
    // floor cannot supply relief credit. Chemistry by itself is not affection.
    let mut fresh = founders();
    touch(&mut fresh);
    fresh.try_advance_tick().unwrap();
    assert_eq!(biology(&fresh).homeostasis.drives.loneliness, 0.0);
    assert!(biology(&fresh).homeostasis.hormones.oxytocin > newborn.homeostasis.hormones.oxytocin);
}

#[test]
fn separation_solids_and_dead_bodies_stop_contact_and_unpleasant_events_remain_negative() {
    let mut world = founders();
    for _ in 0..600 {
        world.try_advance_tick().unwrap();
    }
    touch(&mut world);
    let own = entity(&world, OWN);
    let position = world.objects[&own.raw()].position;
    let peer = entity(&world, PEER);
    world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "contact-injury".into(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.4,
            radius: 0.75,
            token_id: None,
        })
        .unwrap();
    let receipt = world
        .apply_registered_motor_bundle(&bundle(&world, false, 1), own)
        .unwrap();
    assert_eq!(receipt.body_event.social_contact, PEER_TOUCH_PER_INTERVAL);
    assert!(
        MeasuredPhysiologyTransition::new(receipt.biology_before, receipt.biology_after)
            .unwrap()
            .aversive_value()
            > 0.0
    );
    assert!(
        MeasuredPhysiologyTransition::new(receipt.biology_before, receipt.biology_after)
            .unwrap()
            .homeostatic_improvement()
            < 0.0
    );
    world.try_advance_tick().unwrap();
    place(&mut world, PEER, Vec3f::new(-98.0, 0.0, 0.0));
    let receipt = world
        .apply_registered_motor_bundle(&bundle(&world, false, 1), own)
        .unwrap();
    assert_eq!(receipt.body_event.social_contact, 0.0);
    world.try_advance_tick().unwrap();
    touch(&mut world);
    world
        .organism_registry
        .mark_dead(PEER, world.tick())
        .unwrap();
    assert!(!world.body_contacts_at(own, position).1);
    world
        .organism_registry
        .get(PEER)
        .unwrap()
        .validate_contract()
        .unwrap();
    // Physical obstruction prevents contact even when positions are close.
    let mut blocked = founders();
    place(&mut blocked, PEER, Vec3f::new(-99.5, 0.0, 0.0));
    blocked
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "solid".into(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position: Vec3f::new(-99.75, 0.0, 0.0),
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.1,
            token_id: None,
        })
        .unwrap();
    assert!(!blocked.body_contacts_at(entity(&blocked, OWN), position).1);
    assert_eq!(peer, entity(&world, PEER));
}
