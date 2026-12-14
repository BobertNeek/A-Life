use super::*;

fn fixture() -> (HeadlessWorld, WorldEntityId, WorldEntityId) {
    let mut w = HeadlessScenarioBuilder::new(1643).build().unwrap();
    let ball = w.spawn_toy("rattle", Vec3f::ZERO, true).unwrap();
    let table = w.spawn_toy("table", Vec3f::new(3., 0., 0.), false).unwrap();
    (w, ball, table)
}
fn ticks(w: &mut HeadlessWorld, n: usize) {
    for _ in 0..n {
        w.try_advance_tick().unwrap();
    }
}

#[test]
fn mid_roll_save_resumes_exactly_and_invalid_motion_is_rejected() {
    let (mut w, ball, table) = fixture();
    let untouched = w.canonical_signature_digest().unwrap();
    w.roll_player_toy(ball, [0., 99.]).unwrap();
    assert_ne!(w.canonical_signature_digest().unwrap(), untouched);
    ticks(&mut w, 3);
    let json = serde_json::to_string(&w.save_state()).unwrap();
    let mut saved: crate::WorldSaveState = serde_json::from_str(&json).unwrap();
    let portable = crate::PortableSaveFile::from_headless_world(
        "rattle",
        &w,
        crate::RuntimeConfig::deterministic_default(w.seed(), alife_core::BrainScaleTier::Nano512),
        crate::AssetManifest::empty(),
        vec![],
    )
    .unwrap();
    let mut resumed =
        crate::PortableSaveFile::from_json_str(&portable.to_json_string_pretty().unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(
        w.canonical_signature_digest().unwrap(),
        resumed.canonical_signature_digest().unwrap()
    );
    for _ in 0..85 {
        ticks(&mut w, 1);
        ticks(&mut resumed, 1);
        assert_eq!(w.entity(ball), resumed.entity(ball));
    }
    assert!((w.entity(ball).unwrap().position.z - 6.).abs() < 0.0001);
    assert!(w.toy_rolls.is_empty());
    assert!(serde_json::to_value(w.save_state())
        .unwrap()
        .get("toy_rolls")
        .is_none());
    for bad in [[0., 0.], [f32::NAN, 1.], [7., 0.]] {
        saved.toy_rolls.insert(ball.raw(), bad);
        assert!(HeadlessWorld::from_save_state(&saved).is_err());
    }
    saved.toy_rolls.clear();
    saved.toy_rolls.insert(table.raw(), [1., 0.]);
    assert!(HeadlessWorld::from_save_state(&saved).is_err());
}

#[test]
fn resident_acquisition_catches_a_still_rolling_ball_without_releasing_or_duplicating_it() {
    let organism = OrganismId(1);
    let mut w = HeadlessScenarioBuilder::new(1643)
        .agent("resident", organism, Vec3f::ZERO)
        .build()
        .unwrap();
    let ball = w
        .spawn_toy("rattle", Vec3f::new(0.7, 0., 0.), true)
        .unwrap();
    w.roll_player_toy(ball, [4., 0.]).unwrap();
    let grab = ActionCommand::structured(
        organism,
        HeadlessActionIds::GRAB,
        ActionKind::Interact,
        alife_core::ActionTarget::new(Some(ball), None),
        Intensity::new(1.).unwrap(),
        alife_core::DurationTicks::new(1),
        Confidence::new(1.).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let result = w.apply_command(&grab).unwrap();
    assert!(result.execution.succeeded && w.toy_rolls.is_empty());
    assert_eq!(w.entity(ball).unwrap().carried_by, Some(organism));
    assert!(w.roll_player_toy(ball, [4., 0.]).is_err());
    assert!(w.last_chime_strike().is_none());
    assert_eq!(w.object_count(), 2);
}

#[test]
fn flicked_loose_fruit_rolls_safely_stops_at_obstacles_and_round_trips_save() {
    let mut world = HeadlessScenarioBuilder::new(88)
        .food("pear", Vec3f::ZERO, 0.6)
        .obstacle("rock", Vec3f::new(2.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let pear = world.entity_id("pear").unwrap();
    assert!(world.can_roll_toy(pear));
    world.roll_player_toy(pear, [4.0, 0.0]).unwrap();
    let save = world.save_state();
    let mut restored = HeadlessWorld::from_save_state(&save).unwrap();
    assert_eq!(restored.toy_rolls.len(), 1);
    for _ in 0..50 {
        restored.advance_toy_rolls();
    }
    let landed = restored.entity(pear).unwrap().position;
    assert!(landed.x > 0.1 && landed.x < 1.9);
    assert!(restored.toy_rolls.is_empty());
}

mod original_chime_relocation {}
