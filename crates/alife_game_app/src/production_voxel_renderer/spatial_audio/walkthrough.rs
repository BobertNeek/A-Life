//! Device-free coverage of the actual players and decoders used by the island.
use super::*;
use crate::production_voxel_renderer::{
    care_dock,
    sanctuary_audio::{self, AudioBus, AudioCue, AudioDryRun, AudioEventQueue, ProceduralSound},
    settings_runtime::{self, PlayerSettingsState},
};
use bevy::{audio::GlobalVolume, prelude::TransformPlugin, time::Real};

#[cfg(feature = "production-voxel-frontend")]
mod live;
mod r86;
mod recorder;
use recorder::{rms, Recorder};

fn silent_frontend() -> App {
    let mut app = App::new();
    app.insert_resource(care_dock::tests::ux())
        .insert_resource(settings_runtime::tests::test_state(&std::env::temp_dir()))
        .init_resource::<Time<Real>>();
    app.world_mut().spawn((Window { focused: true, ..default() }, PrimaryWindow));
    app.world_mut()
        .spawn((Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit }, Transform::default()));
    sanctuary_audio::install(&mut app, false);
    install(&mut app);
    app
}

fn attach_recorder(app: &mut App) -> Recorder {
    assert!(!app.is_plugin_added::<AudioPlugin>() && app.world().resource::<AudioDryRun>().0);
    // Supply only the resources used to prepare players. No DefaultPlugins,
    // WinitPlugin or AudioPlugin. Playback is pulled by Recorder::capture.
    if !app.is_plugin_added::<TransformPlugin>() {
        app.add_plugins(TransformPlugin);
    }
    app.init_resource::<GlobalVolume>()
        .init_resource::<Assets<Samples>>()
        .init_resource::<Assets<ProceduralSound>>()
        .insert_resource(AudioDryRun(false))
        .add_systems(Startup, prime);
    Recorder::new()
}

fn fixture() -> (App, Recorder) {
    let mut app = silent_frontend();
    app.world_mut().resource_mut::<PlayerSettingsState>().draft.audio.ambient_muted = true;
    let recorder = attach_recorder(&mut app);
    (app, recorder)
}

fn advance(app: &mut App, recorder: &mut Recorder, ms: usize) {
    app.world_mut().resource_mut::<Time<Real>>().advance_by(Duration::from_millis(ms as u64));
    app.update();
    recorder.capture(app, ms);
}

fn play(app: &mut App, cue: AudioCue) {
    app.world_mut().resource_mut::<AudioEventQueue>().push(cue);
}

fn call(app: &mut App, x: f32) {
    app.world_mut().write_message(Cue { sound: Sound::Voice, place: Some(Vec3::new(x, 1.5, 0.)), pitch: 1. });
}

#[test]
fn device_free_frontend_discards_both_queues() {
    let mut app = silent_frontend();
    assert!(!app.is_plugin_added::<AudioPlugin>() && app.world().resource::<AudioDryRun>().0);
    play(&mut app, AudioCue::CarePet);
    call(&mut app, -2.);
    app.update();
    app.update();
    let world = app.world_mut();
    assert!(world.resource::<AudioEventQueue>().pending.is_empty());
    assert!(!world.contains_resource::<Bank>() && !world.contains_resource::<Assets<ProceduralSound>>());
    assert_eq!(world.query::<&AudioPlayer<Samples>>().iter(world).count(), 0);
    assert_eq!(world.query::<&AudioPlayer<ProceduralSound>>().iter(world).count(), 0);
}

#[test]
fn spatial_placement_and_live_mono_reach_the_correct_channels() {
    let (mut app, mut tape) = fixture();
    let mut levels = vec![];
    for x in [-4., 4., 0., 40.] {
        let from = tape.pcm.len();
        call(&mut app, x);
        advance(&mut app, &mut tape, 400);
        levels.push(rms(&tape.pcm[from..]));
    }
    eprintln!("left/right/centre/far RMS {levels:.6?}");
    assert!(levels[0][0] > levels[0][1] * 1.5 && levels[1][1] > levels[1][0] * 1.5);
    assert!((levels[2][0] - levels[2][1]).abs() < 1e-6);
    assert!(levels[3][1] < levels[1][1] / 10.);
    // World -Z is camera-right after a quarter turn.
    let rotate = |app: &mut App, yaw: f32| {
        let world = app.world_mut();
        let mut cameras = world.query_filtered::<&mut Transform, With<Fvr03ProductionVoxelCamera>>();
        cameras.single_mut(world).unwrap().rotation = bevy::prelude::Quat::from_rotation_y(yaw);
    };
    rotate(&mut app, std::f32::consts::FRAC_PI_2);
    let from = tape.pcm.len();
    app.world_mut().write_message(Cue { sound: Sound::Voice, place: Some(Vec3::new(0., 1.5, -4.)), pitch: 1. });
    advance(&mut app, &mut tape, 400);
    let [left, right] = rms(&tape.pcm[from..]);
    assert!(right > left * 1.5);
    rotate(&mut app, 0.);
    call(&mut app, -4.);
    advance(&mut app, &mut tape, 50);
    app.world_mut().resource_mut::<PlayerSettingsState>().draft.audio.mono_audio = true;
    advance(&mut app, &mut tape, 50);
    let tail = tape.pcm.len();
    advance(&mut app, &mut tape, 300);
    assert!(tape.pcm[tail..].as_chunks::<2>().0.iter().all(|lr| (lr[0] - lr[1]).abs() < 1e-6));
    let from = tape.pcm.len();
    call(&mut app, 4.);
    play(&mut app, AudioCue::CareToy);
    advance(&mut app, &mut tape, 400);
    assert!(tape.pcm[from..].as_chunks::<2>().0.iter().all(|lr| lr[0] == lr[1]));
    assert_eq!(tape.starts.len(), 8);
    assert!(tape.starts[..6].iter().all(|s| s.spatial));
    assert!(tape.starts[6..].iter().all(|s| !s.spatial));
    tape.finish("placement");
}

#[test]
fn simultaneous_calls_have_headroom_and_overflow_is_not_replayed() {
    let (mut app, mut tape) = fixture();
    // A delayed frame can deliver many calls of the same pitch on one audio frame.
    call(&mut app, 4.);
    advance(&mut app, &mut tape, 400);
    assert_eq!(tape.starts[0].gain, 0.26);
    let reference = tape.pcm.iter().map(|s| s.abs() * MAX_CUES as f32);
    let peak = reference.clone().fold(0., f32::max);
    let clipped = reference.filter(|&s| s >= 1.).count();
    eprintln!("Coherent reference (one measured call x {MAX_CUES}): peak={peak:.6}, clipped={clipped}");
    assert!(peak > 1. && clipped > 0);
    tape.starts.clear();
    tape.pcm.clear();
    for _ in 0..MAX_CUES + 3 {
        call(&mut app, 4.);
    }
    advance(&mut app, &mut tape, 50);
    assert_eq!(tape.starts.len(), MAX_CUES);
    advance(&mut app, &mut tape, 400);
    assert_eq!(tape.starts.len(), MAX_CUES);
    tape.finish("voice-burst");
}

#[test]
fn mute_focus_and_reenable_do_not_replay_old_cues() {
    let (mut app, mut tape) = fixture();
    for mode in 0..3 {
        let settings = &mut app.world_mut().resource_mut::<PlayerSettingsState>().draft.audio;
        settings.master_muted = mode == 0;
        settings.voice_muted = mode == 1;
        settings.sfx_muted = mode == 1;
        let world = app.world_mut();
        world.query::<&mut Window>().single_mut(world).unwrap().focused = mode != 2;
        call(&mut app, 2.);
        play(&mut app, AudioCue::SaveChime);
        advance(&mut app, &mut tape, 50);
    }
    let world = app.world_mut();
    world.query::<&mut Window>().single_mut(world).unwrap().focused = true;
    advance(&mut app, &mut tape, 50);
    assert!(tape.starts.is_empty() && tape.pcm.iter().all(|&s| s == 0.));
    call(&mut app, 2.);
    play(&mut app, AudioCue::SaveChime);
    advance(&mut app, &mut tape, 50);
    assert_eq!(tape.starts.len(), 2);
    app.world_mut().resource_mut::<PlayerSettingsState>().draft.audio.master_muted = true;
    advance(&mut app, &mut tape, 50);
    let from = tape.pcm.len();
    advance(&mut app, &mut tape, 400);
    assert!(tape.pcm[from..].iter().all(|&s| s == 0.));
    tape.finish("mute");
}

#[test]
fn reload_stops_old_world_sounds_and_preserves_interface_feedback() {
    let (mut app, mut tape) = fixture();
    play(&mut app, AudioCue::CarePet);
    call(&mut app, -2.);
    advance(&mut app, &mut tape, 50);
    assert_eq!(tape.starts.len(), 2);
    play(&mut app, AudioCue::CarePraise);
    play(&mut app, AudioCue::UiConfirm);
    reset_after_load(app.world_mut());
    let world = app.world_mut();
    assert!(world.query::<&Track>().iter(world).all(|t| t.expires.is_none()));
    assert_eq!(world.query::<&AudioCue>().iter(world).count(), 0);
    assert_eq!(world.resource::<AudioEventQueue>().pending, [AudioCue::UiConfirm]);
    advance(&mut app, &mut tape, 400);
    assert_eq!(tape.starts.len(), 3);
    assert_eq!(tape.starts[2].cue, Some(AudioCue::UiConfirm));
    tape.finish("restart");
}

#[test]
fn ambient_and_music_are_not_buffered_twice_and_survive_a_loop_boundary() {
    let mut app = silent_frontend();
    let mut tape = attach_recorder(&mut app);
    sanctuary_audio::install_loops(&mut app);
    advance(&mut app, &mut tape, 50);
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    while app.world_mut().query::<&sanctuary_audio::SoundtrackTrack>().iter(app.world()).count() < 3 {
        assert!(std::time::Instant::now() < deadline, "music synthesis timed out");
        std::thread::sleep(Duration::from_millis(5));
        app.update();
    }
    for _ in 0..100 {
        advance(&mut app, &mut tape, 50);
    }
    let world = app.world_mut();
    let playing = world
        .query::<(&AudioBus, &AudioSink, &sanctuary_audio::ProceduralGain)>()
        .iter(world)
        .filter(|(_, sink, level)| !sink.empty() && level.get() > 0.)
        .count();
    assert_eq!(playing, 2, "ambient bed and the current climate movement should both be playing");
    app.world_mut().resource_mut::<PlayerSettingsState>().draft.audio.mono_audio = true;
    advance(&mut app, &mut tape, 100);
    let from = tape.pcm.len();
    advance(&mut app, &mut tape, 200);
    assert!(tape.pcm[from..].as_chunks::<2>().0.iter().all(|lr| (lr[0] - lr[1]).abs() < 1e-6));
    assert!(rms(&tape.pcm[from..])[0] > 0.001);
    tape.finish("ambience");
}
