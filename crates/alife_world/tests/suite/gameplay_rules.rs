//! Silent regression tests covering gameplay rule fixes across Play/Inspect,
//! wildlife hazards, player hand & chimes, pressure gates, grounded sensing,
//! terrain vision, and spatial speech.

use alife_core::{
    channel_command_for_action, ActionCommand, ActionId, ActionKind, ActionTarget, BiochemistryState, Confidence,
    CreatureGenome, DurationTicks, ExperienceSequenceId, FoundationGeneticIdentity, HomeostaticSnapshot, Intensity,
    LanguageTokenId, MotorChannel, MotorCommandBundle, NeuralEmissionFrame, OrganismId, PlayerUtterance, SensorProfile,
    SpeechActKind, SpeechMotorPayload, Tick, UtteranceId, Vec3f, WorldEntityId, VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1,
    VOCAL_CHANNEL_PAYLOAD_MAGIC_V1,
};
use alife_world::{
    island_dressing::IslandCareKind, ActionPhase, AudibleUtterance, CanonicalNewGameConfig, HeadlessActionIds,
    HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand, LocomotionLimits, SpatialSpeechBus, TerrainData,
    WildlifeKind, WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismRecord, WorldTerrain,
};

const ACTOR: OrganismId = OrganismId(1);
const PEER: OrganismId = OrganismId(2);

fn register_organism(world: &mut HeadlessWorld, label: &str, id: OrganismId, seed: u64) -> WorldEntityId {
    let entity = world.entity_id(label).unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        seed,
        FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let biology = BiochemistryState::new(&phenotype, world.tick()).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(id, entity, genome, phenotype, biology, world.tick()).unwrap(),
        )
        .unwrap();
    entity
}

fn structured(
    organism: OrganismId,
    action: ActionId,
    kind: ActionKind,
    target: Option<WorldEntityId>,
) -> ActionCommand {
    ActionCommand::structured(
        organism,
        action,
        kind,
        ActionTarget::new(target, None),
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap()
}

#[test]
fn play_on_first_pickup_novel_toy_fixed_toy_peer_and_hazard_behaves_consistently() {
    let mut world = HeadlessScenarioBuilder::new(88_001)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .agent("peer", PEER, Vec3f::new(0.0, 0.0, 0.7))
        .hazard("thorn", Vec3f::new(-0.7, 0.0, 0.0), 0.25)
        .build()
        .unwrap();
    let actor = register_organism(&mut world, "actor", ACTOR, 0xA101);
    let peer = register_organism(&mut world, "peer", PEER, 0xA102);
    let thorn = world.entity_id("thorn").unwrap();
    let ball = world.spawn_toy("ball", Vec3f::new(0.7, 0.0, 0.0), true).unwrap();
    let chime = world.spawn_toy("chime", Vec3f::new(0.0, 0.0, -0.7), false).unwrap();

    // First-pickup Play on reachable mobile ball plays immediately and keeps play_stimulation under novelty=1.0.
    let play_ball = structured(ACTOR, HeadlessActionIds::PLAY, ActionKind::Interact, Some(ball));
    let bundle = MotorCommandBundle::new(
        ACTOR,
        ExperienceSequenceId(1),
        world.tick(),
        vec![channel_command_for_action(MotorChannel::Manipulation, &play_ball).unwrap()],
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
    assert!(receipt.succeeded);
    assert_eq!(receipt.channel_receipts[0].phase, ActionPhase::Completed);
    assert!(receipt.body_event.play_stimulation > 0.0);
    assert!(receipt.body_event.investigation > 0.0);
    assert_eq!(world.entity(ball).unwrap().carried_by, Some(ACTOR));

    // Fixed ActivityToy Play while carrying ball succeeds directly without dropping the ball.
    world.try_advance_tick().unwrap();
    let play_chime = structured(ACTOR, HeadlessActionIds::PLAY, ActionKind::Interact, Some(chime));
    let chime_res = world.apply_command(&play_chime).unwrap();
    assert!(chime_res.execution.succeeded);
    assert_eq!(chime_res.phase, ActionPhase::Completed);
    assert!(chime_res.body_event.play_stimulation > 0.0);
    assert_eq!(world.entity(ball).unwrap().carried_by, Some(ACTOR));

    // Peer Play succeeds directly without dropping the ball, unless peer is player-held.
    let play_peer = structured(ACTOR, HeadlessActionIds::PLAY, ActionKind::Interact, Some(peer));
    let peer_res = world.apply_command(&play_peer).unwrap();
    assert!(peer_res.execution.succeeded);
    assert_eq!(peer_res.phase, ActionPhase::Completed);
    assert!(peer_res.body_event.social_contact > 0.0);

    world.begin_player_hold(peer).unwrap();
    let held_peer_res = world.apply_command(&play_peer).unwrap();
    assert!(!held_peer_res.execution.succeeded);
    world.release_player_hold().unwrap();

    // Play on reachable Hazard inflicts contact pain.
    let play_hazard = structured(ACTOR, HeadlessActionIds::PLAY, ActionKind::Interact, Some(thorn));
    let hazard_res = world.apply_command(&play_hazard).unwrap();
    assert!(!hazard_res.execution.succeeded);
    assert!(hazard_res.body_event.damage > 0.0);
}

#[test]
fn same_tick_eat_consumption_does_not_invalidate_sibling_inspect() {
    let mut world = HeadlessScenarioBuilder::new(88_002)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .food("berry", Vec3f::new(0.7, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let actor = register_organism(&mut world, "actor", ACTOR, 0xA201);
    let berry = world.entity_id("berry").unwrap();

    let eat = HeadlessWorldCommand::eat(ACTOR, berry).unwrap();
    let inspect = structured(ACTOR, ActionKind::Inspect.canonical_id(), ActionKind::Inspect, Some(berry));
    let bundle = MotorCommandBundle::new(
        ACTOR,
        ExperienceSequenceId(1),
        world.tick(),
        vec![
            channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap(),
            channel_command_for_action(MotorChannel::Posture, &inspect).unwrap(),
        ],
    )
    .unwrap();
    let receipt = world.apply_registered_motor_bundle(&bundle, actor).unwrap();
    assert!(receipt.succeeded);
    assert!(world.entity(berry).unwrap().consumed);
    assert!(receipt.body_event.nutrition > 0.0);
    let inspect_ch = receipt.joint.channel_outcomes.iter().find(|ch| ch.channel == MotorChannel::Posture).unwrap();
    assert!(inspect_ch.execution_evidence.unwrap().succeeded);
}

#[test]
fn turning_blocked_while_player_held_and_sleep_clears_stale_velocity() {
    let mut world = HeadlessScenarioBuilder::new(88_003).agent("actor", ACTOR, Vec3f::ZERO).build().unwrap();
    let actor = register_organism(&mut world, "actor", ACTOR, 0xA301);

    // Move to build non-zero velocity.
    let step = structured(ACTOR, HeadlessActionIds::STEP_FORWARD, ActionKind::Move, None);
    let bundle = MotorCommandBundle::new(
        ACTOR,
        ExperienceSequenceId(1),
        world.tick(),
        vec![channel_command_for_action(MotorChannel::Locomotion, &step).unwrap()],
    )
    .unwrap();
    let moved = world.apply_registered_motor_bundle(&bundle, actor).unwrap();
    assert!(moved.succeeded);
    let vel_after_move = world.entity(actor).unwrap().grounded_physical.velocity;
    assert!(vel_after_move.x.abs() > 1e-4);

    // Tick 0 -> 1 completes the move interval; tick 1 -> 2 is a stationary body-only tick (like sleep)
    // which must clear stale velocity.
    world.try_advance_tick().unwrap();
    world.try_advance_tick().unwrap();
    assert_eq!(world.entity(actor).unwrap().grounded_physical.velocity, Vec3f::ZERO);

    // Turning is blocked while player-held.
    let yaw_before = world.entity(actor).unwrap().body_yaw;
    world.begin_player_hold(actor).unwrap();
    let turn = structured(ACTOR, HeadlessActionIds::TURN_LEFT, ActionKind::Look, None);
    let turned = world.apply_command(&turn).unwrap();
    assert!(!turned.execution.succeeded);
    assert_eq!(world.entity(actor).unwrap().body_yaw, yaw_before);
}

#[test]
fn spatial_speech_prefers_newest_deduplicates_across_ticks_and_gates_peer_replies() {
    // 1. SpatialSpeechBus keeps newest utterances when capped at MAX_HEARD_TOKENS.
    let mut bus = SpatialSpeechBus::default();
    for i in 1..=6_u64 {
        let utt = PlayerUtterance::try_new(
            UtteranceId::new(i).unwrap(),
            None,
            Vec3f::new(1.0, 0.0, 0.0),
            vec![LanguageTokenId::new((i as u16) + 10).unwrap()],
        )
        .unwrap();
        bus.emit(AudibleUtterance::from_player(utt, Tick::new(i)).unwrap()).unwrap();
    }
    let heard = bus.heard_tokens(ACTOR, Vec3f::ZERO, Tick::new(6)).unwrap();
    let ids: Vec<u64> = heard.iter().map(|t| t.utterance_id.raw()).collect();
    assert!(ids.contains(&6), "newest utterance must be retained: {ids:?}");

    // 2. Cross-tick deduplication + peer reply cooldown.
    let mut world = HeadlessScenarioBuilder::new(88_004)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .agent("peer", PEER, Vec3f::new(1.0, 0.0, 0.0))
        .build()
        .unwrap();
    let actor = register_organism(&mut world, "actor", ACTOR, 0xA401);
    let _peer = register_organism(&mut world, "peer", PEER, 0xA402);

    let player_utt = PlayerUtterance::try_new(
        UtteranceId::new(100).unwrap(),
        None,
        Vec3f::new(0.5, 0.0, 0.0),
        vec![LanguageTokenId::new(7).unwrap()],
    )
    .unwrap();
    world.emit_player_utterance(player_utt).unwrap();

    let t0 = world.tick();
    let draft_t0_a = world
        .perception_frame_draft(ACTOR, t0, SensorProfile::GroundedObjectSlotsV1, HomeostaticSnapshot::baseline(t0))
        .unwrap();
    let draft_t0_b = world
        .perception_frame_draft(ACTOR, t0, SensorProfile::GroundedObjectSlotsV1, HomeostaticSnapshot::baseline(t0))
        .unwrap();
    assert!(draft_t0_a.sensory().language_context.heard_tokens.iter().flatten().any(|t| t.utterance_id.raw() == 100));
    assert!(draft_t0_b.sensory().language_context.heard_tokens.iter().flatten().any(|t| t.utterance_id.raw() == 100));

    // On tick 1 (still within utterance lifetime), actor does not re-hear already-delivered utterance 100,
    // while peer (who did not read on tick 0) still receives it.
    world.try_advance_tick().unwrap();
    let t1 = world.tick();
    let draft_t1_actor = world
        .perception_frame_draft(ACTOR, t1, SensorProfile::GroundedObjectSlotsV1, HomeostaticSnapshot::baseline(t1))
        .unwrap();
    let draft_t1_peer = world
        .perception_frame_draft(PEER, t1, SensorProfile::GroundedObjectSlotsV1, HomeostaticSnapshot::baseline(t1))
        .unwrap();
    assert!(!draft_t1_actor
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|t| t.utterance_id.raw() == 100));
    assert!(draft_t1_peer
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|t| t.utterance_id.raw() == 100));

    // Peer-prompted reply allowed after 16 ticks, but rapid back-to-back peer chatter is rate-limited.
    let speak_bundle = |tick: Tick, seq: u64, flags: u32| {
        let mut ch = channel_command_for_action(
            MotorChannel::Vocal,
            &structured(ACTOR, ActionKind::Vocalize.canonical_id(), ActionKind::Vocalize, None),
        )
        .unwrap();
        let payload = SpeechMotorPayload::try_new(
            SpeechActKind::Declare,
            vec![LanguageTokenId::new(12).unwrap()],
            Confidence::new(0.9).unwrap(),
        )
        .unwrap();
        ch.payload.values = vec![
            VOCAL_CHANNEL_PAYLOAD_MAGIC_V1,
            u32::from(payload.speech_act as u8),
            flags,
            (payload.confidence.raw() * 65_535.0).round() as u32,
            u32::from(payload.tokens[0].raw()),
        ];
        MotorCommandBundle::new(ACTOR, ExperienceSequenceId(seq), tick, vec![ch]).unwrap()
    };
    assert!(world.apply_registered_motor_bundle(&speak_bundle(world.tick(), 1, 0), actor).unwrap().succeeded);
    for _ in 0..16 {
        world.try_advance_tick().unwrap();
    }
    assert!(!world.apply_registered_motor_bundle(&speak_bundle(world.tick(), 2, 0), actor).unwrap().succeeded);
    world.try_advance_tick().unwrap();
    assert!(
        world
            .apply_registered_motor_bundle(&speak_bundle(world.tick(), 3, VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1), actor)
            .unwrap()
            .succeeded
    );
    for _ in 0..16 {
        world.try_advance_tick().unwrap();
    }
    assert!(
        !world
            .apply_registered_motor_bundle(&speak_bundle(world.tick(), 4, VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1), actor)
            .unwrap()
            .succeeded
    );
}

#[test]
fn bilateral_smell_preserves_gradient_and_terrain_vision_detects_deep_water() {
    // 1. Multi-source smell saturates smoothly while preserving stronger-side gradient.
    let mut world = HeadlessScenarioBuilder::new(88_005)
        .agent("actor", ACTOR, Vec3f::ZERO)
        .food("left1", Vec3f::new(0.2, 0.0, -0.6), 1.0)
        .food("left2", Vec3f::new(0.2, 0.0, -0.7), 1.0)
        .food("left3", Vec3f::new(0.2, 0.0, -0.8), 1.0)
        .food("right1", Vec3f::new(0.2, 0.0, 0.9), 1.0)
        .build()
        .unwrap();
    let _ = register_organism(&mut world, "actor", ACTOR, 0xA501);
    let tick = world.tick();
    let draft = world
        .perception_frame_draft(
            ACTOR,
            tick,
            SensorProfile::GroundedTerrainVisionV1,
            HomeostaticSnapshot::baseline(tick),
        )
        .unwrap();
    let left_nostril = draft.sensory().channels.smell_chemistry[0];
    let right_nostril = draft.sensory().channels.smell_chemistry[1];
    assert!(
        right_nostril > left_nostril,
        "crowded -Z nostril ({right_nostril}) must stay strictly above +Z nostril ({left_nostril})"
    );
    assert!(right_nostril < 1.0, "smooth saturation above knee must not clip flat at 1.0");
    assert!(right_nostril > 0.8, "crowded multi-source sum should cross into smooth knee");

    // 2. Terrain vision depth fan reports deep water directly ahead.
    let mut w = HeadlessScenarioBuilder::new(88_006).agent("actor", ACTOR, Vec3f::ZERO).build().unwrap();
    let width = 9;
    let depth = 9;
    let mut heights = vec![0.0_f32; width * depth];
    for iz in 0..depth {
        for ix in 0..width {
            let x = -2.0 + ix as f32 * 0.5;
            if x >= 1.0 {
                heights[iz * width + ix] = -1.5;
            }
        }
    }
    let terrain = WorldTerrain::new(
        TerrainData {
            width,
            depth,
            origin_x: -2.0,
            origin_z: -2.0,
            spacing: 0.5,
            heights,
            obstacles: Vec::new(),
            water_level: Some(-0.1),
        },
        LocomotionLimits::default(),
    )
    .unwrap();
    w.enable_terrain_for_new_game(terrain, Vec3f::ZERO).unwrap();
    let _ = register_organism(&mut w, "actor", ACTOR, 0xA502);
    let tv = w
        .perception_frame_draft(
            ACTOR,
            w.tick(),
            SensorProfile::GroundedTerrainVisionV1,
            HomeostaticSnapshot::baseline(w.tick()),
        )
        .unwrap();
    let min_center_depth = tv.sensory().channels.visual_affordance[7].min(tv.sensory().channels.visual_affordance[8]);
    assert!(min_center_depth < 0.5, "center vision ray must report nearby deep water, got {min_center_depth}");
}

#[test]
fn pressure_gate_disarms_if_emptied_early_and_island_chime_boat_wildlife_rules_hold() {
    // 1. Pressure gate with delay disarms if load is removed before delay elapses.
    let mut world = HeadlessScenarioBuilder::new(88_007)
        .agent("actor", ACTOR, Vec3f::new(-2.0, 0.0, 0.0))
        .obstacle("gate", Vec3f::new(3.0, 0.0, 0.0), 0.4)
        .build()
        .unwrap();
    let plate = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "plate".to_string(),
            kind: WorldObjectKind::PressurePlate,
            organism_id: None,
            position: Vec3f::ZERO,
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 0.5,
            token_id: None,
        })
        .unwrap();
    let gate = world.entity_id("gate").unwrap();
    world.editor_link_pressure_gate_after(plate, gate, Vec3f::new(3.0, 0.0, 2.0), 0.1, 3).unwrap();
    let ball = world.spawn_toy("ball", Vec3f::ZERO, true).unwrap();

    world.advance_tick(); // arms at tick 1
    assert!(world.pressure_gates().find(|g| g.plate == plate).unwrap().activation.is_none());
    world.begin_player_hold(ball).unwrap();
    for _ in 0..5 {
        world.advance_tick();
    }
    assert!(
        world.pressure_gates().find(|g| g.plate == plate).unwrap().activation.is_none(),
        "removed load must disarm delayed gate"
    );

    // 2. Island world: BristleBoar/WildWaspHive spawn visible Hazard blockers, and LeafBoat holds/releases cleanly.
    let cfg = CanonicalNewGameConfig::phase3(99_001, 1).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(cfg.sensor_profile).unwrap();
    let mut game = alife_world::create_canonical_new_game(&cfg, &foundation).unwrap();
    let world = &mut game.world;
    if let Some(dressing) = world.island_dressing_state() {
        let blockers: Vec<_> = dressing
            .wildlife
            .iter()
            .filter(|a| matches!(a.kind, WildlifeKind::BristleBoar | WildlifeKind::WildWaspHive))
            .collect();
        for animal in blockers {
            let blocker = animal.blocker.expect("boar/hive must own a real Hazard blocker");
            let obj = world.entity(blocker).expect("wildlife hazard entity must exist");
            assert_eq!(obj.kind, WorldObjectKind::Hazard);
            assert!(!obj.consumed);
        }
        if let Some((&boat_raw, _)) = dressing.care.iter().find(|(_, care)| care.kind == IslandCareKind::LeafBoat) {
            let boat_id = WorldEntityId(boat_raw);
            world.begin_player_hold(boat_id).unwrap();
            world.release_player_hold().unwrap();
        }
    }
}
