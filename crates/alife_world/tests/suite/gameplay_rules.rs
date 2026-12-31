//! Regression tests for Play/Inspect, wildlife hazards, chimes, pressure gates, smell, and terrain vision.
use alife_core::{
    channel_command_for_action, ActionKind, ActionTarget, ExperienceSequenceId, HomeostaticSnapshot, MotorChannel,
    MotorCommandBundle, NeuralEmissionFrame, OrganismId, SensorProfile, Vec3f, WorldEntityId,
};
use alife_world::{
    island_dressing::IslandCareKind, ActionPhase, HeadlessActionIds, HeadlessScenarioBuilder, WildlifeKind,
    WorldEditorSpawnSpec, WorldObjectKind,
};

use crate::fx;

const ACTOR: OrganismId = OrganismId(1);
const PEER: OrganismId = OrganismId(2);

#[test]
fn play_on_first_pickup_novel_toy_fixed_toy_peer_and_hazard_behaves_consistently() {
    let mut world = HeadlessScenarioBuilder::new(88_001)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .agent("peer", PEER, Vec3f::new(0.0, 0.0, 0.7))
        .hazard("thorn", Vec3f::new(-0.7, 0.0, 0.0), 0.25)
        .build()
        .unwrap();
    let actor = fx::register_founder(&mut world, 0xA101, ACTOR, "actor");
    let peer = fx::register_founder(&mut world, 0xA102, PEER, "peer");
    let thorn = world.entity_id("thorn").unwrap();
    let ball = world.spawn_toy("ball", Vec3f::new(0.7, 0.0, 0.0), true).unwrap();
    let chime = world.spawn_toy("chime", Vec3f::new(0.0, 0.0, -0.7), false).unwrap();

    let play = |target| {
        fx::cmd(ACTOR, HeadlessActionIds::PLAY, ActionKind::Interact, ActionTarget::new(Some(target), None), 1.0)
    };
    let bundle = MotorCommandBundle::new(
        ACTOR,
        ExperienceSequenceId(1),
        world.tick(),
        vec![channel_command_for_action(MotorChannel::Manipulation, &play(ball)).unwrap()],
    )
    .unwrap();
    let silent = NeuralEmissionFrame::new(world.tick(), 1, Vec::new()).unwrap();
    let receipt = world
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &bundle,
            actor,
            &silent,
            1.0,
            &[(ball, 1.0)],
        )
        .unwrap();
    assert!(receipt.succeeded && receipt.channel_receipts[0].phase == ActionPhase::Completed);
    assert!(receipt.body_event.play_stimulation > 0.0 && receipt.body_event.investigation > 0.0);
    assert_eq!(world.entity(ball).unwrap().carried_by, Some(ACTOR));

    world.try_advance_tick().unwrap();
    let chime_res = world.apply_command(&play(chime)).unwrap();
    assert!(
        chime_res.execution.succeeded
            && chime_res.phase == ActionPhase::Completed
            && chime_res.body_event.play_stimulation > 0.0
    );
    assert_eq!(world.entity(ball).unwrap().carried_by, Some(ACTOR));

    let peer_res = world.apply_command(&play(peer)).unwrap();
    assert!(
        peer_res.execution.succeeded
            && peer_res.phase == ActionPhase::Completed
            && peer_res.body_event.social_contact > 0.0
    );
    world.begin_player_hold(peer).unwrap();
    assert!(!world.apply_command(&play(peer)).unwrap().execution.succeeded);
    world.release_player_hold().unwrap();

    let hazard_res = world.apply_command(&play(thorn)).unwrap();
    assert!(!hazard_res.execution.succeeded && hazard_res.body_event.damage > 0.0);
}

#[test]
fn bilateral_smell_preserves_gradient_and_terrain_vision_detects_deep_water() {
    let mut world = HeadlessScenarioBuilder::new(88_005)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .food("left1", Vec3f::new(0.2, 0.0, -0.6), 1.0)
        .food("left2", Vec3f::new(0.2, 0.0, -0.7), 1.0)
        .food("left3", Vec3f::new(0.2, 0.0, -0.8), 1.0)
        .food("right1", Vec3f::new(0.2, 0.0, 0.9), 1.0)
        .build()
        .unwrap();
    fx::register_founder(&mut world, 0xA501, ACTOR, "actor");
    let tick = world.tick();
    let draft = world
        .perception_frame_draft(
            ACTOR,
            tick,
            SensorProfile::GroundedTerrainVisionV1,
            HomeostaticSnapshot::baseline(tick),
        )
        .unwrap();
    let (left, right) = (draft.sensory().channels.smell_chemistry[0], draft.sensory().channels.smell_chemistry[1]);
    assert!(right > left && right < 1.0 && right > 0.8);

    let mut w = HeadlessScenarioBuilder::new(88_006).agent("actor", ACTOR, Vec3f::ZERO).build().unwrap();
    let heights =
        (0..9).flat_map(|_| (0..9).map(|ix| if -2.0 + ix as f32 * 0.5 >= 1.0 { -1.5 } else { 0.0 })).collect();
    w.enable_terrain_for_new_game(
        fx::terrain_with([9, 9], [-2.0, -2.0], 0.5, heights, vec![], Some(-0.1)),
        Vec3f::ZERO,
    )
    .unwrap();
    fx::register_founder(&mut w, 0xA502, ACTOR, "actor");
    let tv = w
        .perception_frame_draft(
            ACTOR,
            w.tick(),
            SensorProfile::GroundedTerrainVisionV1,
            HomeostaticSnapshot::baseline(w.tick()),
        )
        .unwrap();
    assert!(tv.sensory().channels.visual_affordance[7].min(tv.sensory().channels.visual_affordance[8]) < 0.5);
}

#[test]
fn pressure_gate_disarms_if_emptied_early_and_island_chime_boat_wildlife_rules_hold() {
    let mut world = HeadlessScenarioBuilder::new(88_007)
        .agent("actor", ACTOR, Vec3f::new(-2.0, 0.0, 0.0))
        .obstacle("gate", Vec3f::new(3.0, 0.0, 0.0), 0.4)
        .build()
        .unwrap();
    let plate = world
        .editor_spawn_object(WorldEditorSpawnSpec::simple("plate", WorldObjectKind::PressurePlate, Vec3f::ZERO, 0.5))
        .unwrap();
    let gate = world.entity_id("gate").unwrap();
    world.editor_link_pressure_gate_after(plate, gate, Vec3f::new(3.0, 0.0, 2.0), 0.1, 3).unwrap();
    let ball = world.spawn_toy("ball", Vec3f::ZERO, true).unwrap();
    world.advance_tick();
    assert!(world.pressure_gates().find(|g| g.plate == plate).unwrap().activation.is_none());
    world.begin_player_hold(ball).unwrap();
    for _ in 0..5 {
        world.advance_tick();
    }
    assert!(world.pressure_gates().find(|g| g.plate == plate).unwrap().activation.is_none());

    let mut game = fx::phase3_game(99_001, 1);
    let world = &mut game.world;
    if let Some(dressing) = world.island_dressing_state() {
        for animal in dressing
            .wildlife
            .iter()
            .filter(|a| matches!(a.kind, WildlifeKind::BristleBoar | WildlifeKind::WildWaspHive))
        {
            let obj = world.entity(animal.blocker.expect("wildlife blocker")).expect("hazard entity");
            assert_eq!((obj.kind, obj.consumed), (WorldObjectKind::Hazard, false));
        }
        if let Some((&boat_raw, _)) = dressing.care.iter().find(|(_, c)| c.kind == IslandCareKind::LeafBoat) {
            world.begin_player_hold(WorldEntityId(boat_raw)).unwrap();
            world.release_player_hold().unwrap();
        }
    }
}
