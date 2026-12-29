use super::*;
use crate::{
    bevy_shell::LiveBrainPresentationFrame,
    production_voxel_renderer::toy_play,
    speech_presentation::{CreatureSpeechPresentationBuffer, NarrationDisplayFrequency},
};
use alife_core::{
    speech_prompt_flags_for_frame, BrainScaleTier, Confidence, LanguageTokenId, OrganismId, PerceptionContextBlock,
    SensorProfile, SpeechActKind, SpeechMotorPayload, VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1 as PEER,
    VOCAL_CHANNEL_FLAG_PROMPTED_V1 as PLAYER,
};
use alife_world::{AssetManifest, HeadlessWorld, HeadlessWorldCommand};

const SEED: u64 = 250_827;

fn stage() -> crate::StagedCanonicalNewGame {
    let dir = alife_storage::TemporaryDirectory::new().unwrap();
    let game = crate::stage_phase3_new_game(crate::CanonicalNewGameLaunchRequest {
        world_seed: SEED,
        population: 4,
        disable_age_death: false,
        save_path: dir.path().join("r86.json"),
        asset_root: dir.path().to_owned(),
        config: crate::new_game_lifecycle::gpu_new_game_config(SEED),
        assets: AssetManifest::empty(),
    })
    .unwrap();
    assert_eq!(game.save.config.brain_class, BrainScaleTier::Standard2048);
    assert_eq!(game.receipt.founders.len(), 4);
    game
}

fn aim(app: &mut App, position: Vec3) {
    let world = app.world_mut();
    world.query_filtered::<&mut Transform, With<Fvr03ProductionVoxelCamera>>().single_mut(world).unwrap().translation =
        position;
}

fn tell(world: &mut HeadlessWorld, listener: OrganismId) {
    let at = world.entity(world.organism_registry().get(listener).unwrap().world_entity_id()).unwrap().position;
    world.emit_player_tokens(Some(listener), at, vec![LanguageTokenId::new(1).unwrap()]).unwrap();
}

// Script only the choice of vocal motor and token. Perception, prompt flags,
// cooldown, audibility, speaker location and utterance identity come from the world.
fn vocalize(world: &mut HeadlessWorld, speaker: OrganismId, token: u16, expected: bool) -> u32 {
    let tick = world.tick();
    let body = world.organism_registry().get(speaker).unwrap().biochemistry().homeostasis;
    let frame = world
        .perception_frame_draft(speaker, tick, SensorProfile::GroundedTerrainVisionV1, body)
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let flags = speech_prompt_flags_for_frame(speaker, &frame);
    let payload = SpeechMotorPayload::try_new(
        SpeechActKind::Declare,
        vec![LanguageTokenId::new(token).unwrap()],
        Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    let result = world
        .apply_neural_command_with_peer_prompt(
            &HeadlessWorldCommand::vocalize(speaker).unwrap(),
            Some(payload),
            flags & PLAYER != 0,
            flags & PEER != 0,
        )
        .unwrap();
    assert_eq!(result.execution.succeeded, expected, "speaker {speaker:?} at {tick:?}, flags {flags}");
    assert_eq!(result.emitted_utterance.is_some(), expected);
    flags
}

fn present(app: &mut App, tape: &mut Recorder, sounds: &mut CommittedSounds, ms: usize) {
    for cue in sounds.pending.drain(..) {
        app.world_mut().write_message(cue);
    }
    advance(app, tape, ms);
}

#[test]
fn r86_peer_replies_stay_unique_through_pause_worker_batches_and_restart() {
    let mut game = stage();
    let mut world = game.world;
    let ids: Vec<_> = game.receipt.founders.iter().map(|f| f.organism_id).collect();
    let positions: Vec<_> =
        game.receipt.founders.iter().map(|f| point(world.entity(f.world_entity_id).unwrap().position)).collect();
    let (a, b) = (ids[0], ids[1]);
    assert!(positions[0].distance(positions[1]) < alife_world::DEFAULT_SPEECH_HEARING_RADIUS);
    let mut sounds = CommittedSounds::seeded(&world);
    let mut bubbles = CreatureSpeechPresentationBuffer::default();
    let (mut app, mut tape) = fixture();
    aim(&mut app, positions[0].lerp(positions[1], 0.5));
    let mut shown = 0;
    for tick in 0..=56 {
        assert_eq!(world.tick().raw(), tick);
        match tick {
            0 => {
                for (&id, token) in ids.iter().zip([1, 8, 89, 105]) {
                    vocalize(&mut world, id, token, true);
                }
            }
            15 => {
                // A call is audible for one tick. Probe the early denial in a copy so
                // both sides of the boundary hear the same prompt at the tested tick.
                let mut early = world.clone();
                tell(&mut early, b);
                assert_eq!(vocalize(&mut early, b, 15, true), PLAYER);
                assert_eq!(vocalize(&mut early, a, 90, false), PEER);
            }
            16 | 32 => {
                tell(&mut world, b);
                assert_eq!(vocalize(&mut world, b, tick as u16, true), PLAYER);
                // A second peer reply at 32 is still inside the reply cooldown.
                assert_eq!(vocalize(&mut world, a, 91, tick == 16), PEER);
            }
            47 | 48 => assert_eq!(vocalize(&mut world, a, 92, tick == 48), 0),
            55 | 56 => {
                tell(&mut world, a);
                assert_eq!(vocalize(&mut world, a, 93, tick == 56), PLAYER);
            }
            _ => {}
        }
        let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &world).unwrap();
        let bus = world.audible_utterances();
        sounds.observe(&world, Some(&frame));
        sounds.observe(&world, Some(&frame));
        // Delay one frontend update until both calls have expired from the one-tick hearing bus.
        if !(15..19).contains(&tick) {
            if tick == 19 {
                assert!(bus.is_empty());
                assert_eq!(sounds.pending.iter().filter(|c| c.sound == Sound::Voice).count(), 2);
                assert_eq!(sounds.speech.len(), 2);
            }
            let utterances = std::mem::take(&mut sounds.speech);
            let mut display = || {
                bubbles.ingest_world_utterances(
                    &utterances,
                    tick as f32 * 0.05,
                    NarrationDisplayFrequency::Normal,
                    None,
                    |id| ids.contains(&id),
                )
            };
            shown += display().len();
            assert!(display().is_empty());
            present(&mut app, &mut tape, &mut sounds, if tick == 19 { 250 } else { 50 });
        }
        if tick == 0 {
            for _ in 0..10 {
                sounds.observe(&world, Some(&frame));
                present(&mut app, &mut tape, &mut sounds, 50);
            }
            assert_eq!(tape.starts.len(), 4);
            for pos in &positions {
                assert_eq!(tape.starts.iter().filter(|s| s.position == Some(*pos)).count(), 1);
            }
            game.save.replace_headless_world_snapshot(&world).unwrap();
            let saved = serde_json::to_vec(&game.save).unwrap();
            world = serde_json::from_slice::<alife_world::PortableSaveFile>(&saved)
                .unwrap()
                .restore_headless_world()
                .unwrap();
            assert_eq!(world.audible_utterances(), bus);
            sounds = CommittedSounds::seeded(&world);
            bubbles.reset_for_reload(&bus);
            reset_after_load(app.world_mut());
            sounds.observe(&world, Some(&frame));
            assert!(sounds.pending.is_empty() && sounds.speech.is_empty());
        }
        world.advance_tick();
    }
    advance(&mut app, &mut tape, 400);
    assert_eq!(shown, 9);
    let calls: Vec<_> = tape.starts.iter().filter(|s| s.sound == Some(Sound::Voice)).collect();
    assert_eq!(calls.len(), shown);
    assert!(calls.iter().all(|s| s.spatial && s.gain > 0. && s.speed > 1.));
    eprintln!("4 R86 founders, 9 approved calls, 4 cooldown denials, {shown} displayed, {} played", calls.len());
    tape.finish("r86-dialogue");
}

#[test]
fn r86_rolling_rattle_strikes_the_original_table_once() {
    let game = stage();
    // Check all four first offers on the untouched island, then repeat
    // the fourth with the third founder stepping into the lane.
    for (index, intercepted) in [(0, false), (1, false), (2, false), (3, false), (3, true)] {
        let founder = &game.receipt.founders[index];
        let mut world = game.world.clone();
        let ball = world.offer_player_play(founder.organism_id).unwrap();
        let table = world.entity_id("player-activity-toy").unwrap();
        let at = point(world.entity(table).unwrap().position);
        assert!(world.island_care(table).is_none());
        let start = point(world.entity(ball).unwrap().position);
        let aim_offset = toy_play::default_aim(&world, world.entity(ball).unwrap());
        if intercepted {
            let middle = start.lerp(at, 0.5);
            // Offset from the center line so neither endpoint overlaps the blocker.
            let side = aim_offset.normalize().perp() * 0.8;
            let pos = alife_core::Vec3f::new(middle.x + side.x, middle.y, middle.z + side.y);
            let id = game.receipt.founders[2].world_entity_id;
            world.editor_move_object(id, pos).unwrap();
            let blocker = world.entity(id).unwrap();
            assert!(start.distance(point(blocker.position)) > blocker.radius + world.entity(ball).unwrap().radius);
            assert!(at.distance(point(blocker.position)) > blocker.radius + world.entity(table).unwrap().radius);
        }
        let (mut app, mut tape) = fixture();
        aim(&mut app, at);
        let mut sounds = CommittedSounds::seeded(&world);
        world.roll_player_toy(ball, aim_offset.to_array()).unwrap();
        for _ in 0..48 {
            world.advance_tick();
            let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &world).unwrap();
            sounds.observe(&world, Some(&frame));
            present(&mut app, &mut tape, &mut sounds, 50);
        }
        let notes: Vec<_> = tape.starts.iter().filter(|s| s.sound == Some(Sound::Chime)).collect();
        let rattle = world.entity(ball).unwrap();
        let end = point(rattle.position);
        assert_ne!(start, end);
        if intercepted {
            let blocker = world.entity(game.receipt.founders[2].world_entity_id).unwrap();
            let separation = end.distance(point(blocker.position)) - rattle.radius - blocker.radius;
            assert!(separation.abs() < 0.0001);
            assert!(end.distance(at) > rattle.radius + world.entity(table).unwrap().radius);
            assert!(world.last_chime_strike().is_none());
            assert!(notes.is_empty());
            continue;
        }
        let (tick, struck) = world.last_chime_strike().expect("physical collision");
        assert_eq!(struck, table);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].position, Some(at));
        assert_eq!(notes[0].frame, (tick.raw() as usize - 1) * recorder::RATE / 20);
        assert!(notes[0].spatial);
        if index == 0 {
            tape.finish("r86-rattle");
        }
    }
}

#[test]
fn r86_wind_chimes_coalesce_the_collision_and_instrument_receipts() {
    let mut world = stage().world;
    let (&raw, _) = world
        .island_dressing_state()
        .unwrap()
        .care
        .iter()
        .find(|(_, care)| care.kind == alife_world::island_dressing::IslandCareKind::WindChimes)
        .unwrap();
    let arch = WorldEntityId(raw);
    let at = world.entity(arch).unwrap().position;
    let ball = world.spawn_toy("walkthrough-rattle", alife_core::Vec3f::new(at.x + 1.3, at.y, at.z), true).unwrap();
    let mut sounds = CommittedSounds::seeded(&world);
    world.roll_player_toy(ball, [-1.3, 0.]).unwrap();
    for _ in 0..16 {
        world.advance_tick();
        let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &world).unwrap();
        sounds.observe(&world, Some(&frame));
    }
    let (tick, struck) = world.last_chime_strike().expect("physical collision with arch");
    assert_eq!(struck, arch);
    assert_eq!(world.island_care(arch).unwrap().struck_at, Some(tick));
    assert!(world.tick().raw() > tick.raw() + 4, "deliberately miss the recent-strike window");
    let (mut app, mut tape) = fixture();
    aim(&mut app, point(at));
    present(&mut app, &mut tape, &mut sounds, 400);
    let notes: Vec<_> = tape.starts.iter().filter(|s| s.sound == Some(Sound::Chime)).collect();
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].position, Some(point(at)));
    assert!(notes[0].spatial);
    tape.finish("r86-arch");
}
