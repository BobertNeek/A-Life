//! Bounded, presentation-only audio from committed events and island geometry.
mod acoustics;
mod committed;
pub(crate) use committed::CommittedSounds;

use super::*;
use alife_world::{DayPhase, IslandWeather};
use bevy::audio::{
    AddAudioSource, AudioPlayer, AudioPlugin, AudioSink, AudioSinkPlayback, Decodable, PlaybackSettings, Source,
    SpatialAudioSink, SpatialListener, SpatialScale, Volume,
};
use bevy::prelude::{
    Asset, BackgroundColor, BorderRadius, GlobalZIndex, MessageReader, Node, PositionType, PostUpdate, Query, Startup,
    Time, TypePath, UiRect, Val, Vec2, Vec3Swizzles,
};
use std::{sync::Arc, time::Duration};

const SAMPLE_RATE: u32 = 22_050;
const LOOP_SECONDS: f32 = 5.0;
const MAX_CUES: usize = 24;
const LISTENER_EAR_GAP: f32 = 0.24;
const SPATIAL_SCALE: f32 = 0.10;

#[derive(Asset, TypePath)]
struct Samples(Arc<[f32]>);
struct Decoder {
    samples: Arc<[f32]>,
    offset: usize,
}
impl Iterator for Decoder {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        let s = self.samples.get(self.offset).copied()?;
        self.offset += 1;
        Some(s)
    }
}
impl Source for Decoder {
    fn current_span_len(&self) -> Option<usize> {
        // Fixed format. Rodio's spatial mixer forwards the mono span length
        // after expanding it to stereo, which can split a frame at a span reset.
        // Let next() signal the end and total_duration() report its duration.
        None
    }
    fn channels(&self) -> std::num::NonZeroU16 {
        std::num::NonZeroU16::MIN
    }
    fn sample_rate(&self) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(SAMPLE_RATE).unwrap()
    }
    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f64(self.samples.len() as f64 / f64::from(SAMPLE_RATE)))
    }
}
impl Decodable for Samples {
    type Decoder = Decoder;
    fn decoder(&self) -> Decoder {
        Decoder { samples: self.0.clone(), offset: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sound {
    Breeze,
    River,
    Surf,
    Falls,
    Rain,
    Hearth,
    Night,
    Birds,
    Voice,
    Purr,
    Shake,
    Step,
    StepSand,
    StepMud,
    StepGravel,
    StepWood,
    Crunch,
    Lap,
    Ball,
    Bell,
    Drum,
    Chime,
    Stone,
    Paper,
    Shutter,
}

const AMBIENCE: [Sound; 8] =
    [Sound::Breeze, Sound::River, Sound::Surf, Sound::Falls, Sound::Rain, Sound::Hearth, Sound::Night, Sound::Birds];
const FOLEY: [Sound; 17] = [
    Sound::Voice,
    Sound::Purr,
    Sound::Shake,
    Sound::Step,
    Sound::StepSand,
    Sound::StepMud,
    Sound::StepGravel,
    Sound::StepWood,
    Sound::Crunch,
    Sound::Lap,
    Sound::Ball,
    Sound::Bell,
    Sound::Drum,
    Sound::Chime,
    Sound::Stone,
    Sound::Paper,
    Sound::Shutter,
];

#[derive(bevy::prelude::Message, Clone, Copy, Debug)]
pub(crate) struct Cue {
    pub(super) sound: Sound,
    pub(super) place: Option<Vec3>,
    pub(super) pitch: f32,
}
impl Cue {
    pub(crate) fn interface(sound: Sound) -> Self {
        Self { sound, place: None, pitch: 1.0 }
    }
}

#[derive(Resource)]
struct Bank {
    dry: [Handle<Samples>; AMBIENCE.len() + FOLEY.len()],
    rooms: [[Handle<Samples>; FOLEY.len()]; 3],
}
#[derive(Component)]
struct Listener;
#[derive(Component)]
struct Track {
    sound: Sound,
    gain: f32,
    expires: Option<f32>,
}

fn channel(s: Sound) -> usize {
    if AMBIENCE.contains(&s) {
        1
    } else if matches!(s, Sound::Voice | Sound::Purr) {
        2
    } else {
        3
    }
}

fn sound_bus(s: Sound) -> super::sanctuary_audio::AudioBus {
    use super::sanctuary_audio::AudioBus;
    if AMBIENCE.contains(&s) {
        AudioBus::Ambient
    } else if matches!(s, Sound::Voice | Sound::Purr) {
        AudioBus::Voice
    } else if s == Sound::Paper {
        AudioBus::Ui
    } else {
        AudioBus::Sfx
    }
}

fn spatial_track_gain(
    player_audio: Option<&crate::player_settings::AudioSettings>,
    legacy: [f32; 4],
    sound: Sound,
    authored: f32,
    focused: bool,
) -> f32 {
    if let Some(audio) = player_audio {
        let mult = super::sanctuary_audio::bus_linear_multiplier(audio, sound_bus(sound), focused);
        super::sanctuary_audio::dynamic_range_gain(audio.dynamic_range, mult * authored)
    } else {
        gain(legacy, sound, authored)
    }
}

fn gain(v: [f32; 4], s: Sound, authored: f32) -> f32 {
    let b = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
    b(v[0]) * b(v[channel(s)]) * authored
}

fn synthesize(sound: Sound, looping: bool) -> Samples {
    use std::f32::consts::TAU;
    let count = (SAMPLE_RATE as f32 * if looping { LOOP_SECONDS } else { 0.36 }) as usize;
    let (mut seed, mut low, mut high, mut out) =
        (219_817 + sound as u32 * 973, 0.0_f32, 0.0_f32, Vec::with_capacity(count));
    for i in 0..count {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = ((seed >> 8) as f32 / 8_388_608.0) - 1.0;
        low += 0.027 * (noise - low);
        high += 0.36 * (noise - high);
        let t = i as f32 / SAMPLE_RATE as f32;
        let sine = |hz: f32| (TAU * hz * t).sin();
        let env = (1.0 - (-430.0 * t).exp()) * (-11.0 * t).exp();
        let sample = match sound {
            Sound::Breeze => low * (0.65 + 0.23 * sine(0.4)) + 0.035 * high,
            Sound::River => 0.34 * high + 0.14 * sine(420.0 + 100.0 * low) * low.abs(),
            Sound::Surf => (0.45 * high + 0.45 * low) * (0.54 + 0.42 * sine(0.4)),
            Sound::Falls => 0.46 * high + 0.42 * low,
            Sound::Rain => 0.27 * high + noise * 0.12 * high.abs(),
            Sound::Hearth => 0.18 * low + 0.36 * (noise - high) * low.abs().powi(2),
            Sound::Night => {
                0.075 * sine(1900.0) * (TAU * 3.6 * t).sin().max(0.0).powi(4)
                    + 0.065 * sine(188.0) * sine(0.8).max(0.0).powi(6)
            }
            Sound::Birds => {
                let m = |c: f32, w: f32, d: f32, f: f32| {
                    ((t - c).abs() < w) as u8 as f32 * (-d * (t - c).abs()).exp() * (TAU * f * t).sin()
                };
                0.14 * (m(0.65, 0.22, 18.0, 2450.0 + 480.0 * (TAU * 9.5 * t).sin())
                    + m(2.35, 0.26, 15.0, 3120.0 - 520.0 * ((t - 2.1) * 3.8).sin())
                    + m(3.90, 0.18, 22.0, 2760.0 + 340.0 * (TAU * 13.0 * t).sin()))
                    + 0.015 * low
            }
            Sound::Voice => {
                let phase = TAU * (346. * t + 2.8 * (1. - (-16. * t).exp()) - 37. * t * t) + 0.31 * sine(7.);
                let vowel = 0.5 + 0.5 * sine(4.);
                (0.44 * phase.sin()
                    + (0.12 + 0.08 * vowel) * (2. * phase).sin()
                    + 0.085 * (1. - vowel) * (3. * phase).sin()
                    + 0.036 * high)
                    * env
            }
            Sound::Purr => {
                (0.36 * sine(148.0) + 0.18 * sine(296.0) + 0.06 * low)
                    * (0.55 + 0.45 * sine(27.0))
                    * (1.0 - (-22.0 * t).exp())
                    * (-4.5 * t).exp()
            }
            Sound::Shake => {
                (0.38 * high + 0.24 * noise)
                    * (0.5 + 0.5 * sine(22.0)).powi(2)
                    * (1.0 - (-65.0 * t).exp())
                    * (-5.2 * t).exp()
            }
            Sound::Step => (0.28 * high + 0.18 * sine(104.0)) * env.powf(1.7),
            Sound::StepSand => (0.34 * high + 0.14 * noise) * env.powf(1.3),
            Sound::StepMud => (0.24 * high + 0.28 * sine(210.0 + 180.0 * t) + 0.12 * low) * env.powf(1.2),
            Sound::StepGravel => (0.32 * noise + 0.22 * high + 0.10 * sine(580.0)) * env.powf(1.9),
            Sound::StepWood => (0.42 * sine(164.0) + 0.18 * sine(328.0) + 0.08 * high) * env.powf(2.0),
            Sound::Crunch => (noise * 0.32 + high * 0.15) * env * (0.5 + 0.5 * sine(24.0).abs()),
            Sound::Lap => (0.37 * high + 0.13 * sine(330.0 + t * 130.0)) * env,
            Sound::Ball => (sine(91.0) * 0.42 + high * 0.13) * env.powf(1.5),
            Sound::Drum => (sine(147.0) * 0.46 + sine(103.0) * 0.18 + 0.1 * high) * env,
            Sound::Bell | Sound::Chime | Sound::Stone => {
                (0.50 * sine(261.63) + 0.22 * sine(523.26) + 0.08 * sine(798.0)) * env
            }
            Sound::Paper => (0.35 * high + 0.16 * noise) * env * sine(8.0).abs(),
            Sound::Shutter => {
                (0.38 * noise + 0.27 * sine(700.0)) * (env.powi(3) + 0.48 * (-165.0 * (t - 0.085).abs()).exp())
            }
        };
        out.push(sample.clamp(-0.95, 0.95));
    }
    if looping {
        let cf = SAMPLE_RATE as usize / 6;
        for i in 0..cf {
            let w = i as f32 / cf as f32;
            out[i] = out[count - cf + i] * (1.0 - w) + out[i] * w;
        }
        out.truncate(count - cf);
    }
    Samples(out.into())
}

#[test]
fn complete_environment_and_foley_bank_decodes_without_an_audio_device() {
    for (i, sound) in AMBIENCE.into_iter().chain(FOLEY).enumerate() {
        let track = synthesize(sound, i < AMBIENCE.len());
        let samples: Vec<_> = track.decoder().collect();
        assert_eq!(samples.len(), track.0.len());
        let check = |s: &[f32]| {
            assert!(s.iter().all(|v| v.is_finite() && v.abs() <= 1.));
            assert!(s.iter().any(|v| v.abs() > 0.001));
        };
        check(&samples);
        if i >= AMBIENCE.len() {
            for room in 0..3 {
                check(&acoustics::filter(&samples, room));
            }
        }
    }
}

fn path_volume(point: Vec2, path: &[Vec2], reach: f32) -> f32 {
    let d2 = path
        .windows(2)
        .map(|l| {
            let e = l[1] - l[0];
            point.distance_squared(l[0] + ((point - l[0]).dot(e) / e.length_squared()).clamp(0.0, 1.0) * e)
        })
        .fold(f32::INFINITY, f32::min);
    (1.0 - d2.sqrt() / reach).clamp(0.0, 1.0).powi(2)
}

pub(super) fn install(app: &mut App) {
    app.add_message::<Cue>()
        .init_resource::<Motion>()
        .add_systems(Update, collect.after(super::god_hand::input).after(PresentationSet::LiveGpuTick))
        .add_systems(
            PostUpdate,
            mix.after(island::constrain_camera).before(bevy::transform::TransformSystems::Propagate),
        );
    if app.is_plugin_added::<AudioPlugin>() {
        app.add_audio_source::<Samples>().add_systems(Startup, prime);
    }
    #[cfg(debug_assertions)]
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
        app.add_systems(PostUpdate, verify_output);
    }
}

#[cfg(debug_assertions)]
fn verify_output(
    tracks: Query<(&Track, Option<&AudioSink>, Option<&SpatialAudioSink>)>,
    mut reported: Local<[bool; 2]>,
) {
    let playing = tracks
        .iter()
        .filter(|(t, s, _)| t.expires.is_none() && s.is_some_and(|s| s.volume().to_linear() > 0.0))
        .count();
    if playing > 0 && !reported[0] {
        bevy::log::info!("Island audio output: {playing} ambience tracks reached the playback sink");
        reported[0] = true;
    }
    if !reported[1] && tracks.iter().any(|(t, s, sp)| t.expires.is_some() && (s.is_some() || sp.is_some())) {
        bevy::log::info!("Island audio output: one-shot cue reached the playback sink");
        reported[1] = true;
    }
}

fn prime(mut commands: Commands, mut assets: ResMut<Assets<Samples>>) {
    let bank = std::array::from_fn(|i| {
        let (s, lp) = AMBIENCE.get(i).map_or_else(|| (FOLEY[i - AMBIENCE.len()], false), |&s| (s, true));
        assets.add(synthesize(s, lp))
    });
    for (i, sound) in AMBIENCE.into_iter().enumerate() {
        commands.spawn((
            AudioPlayer(bank[i].clone()),
            PlaybackSettings::LOOP.with_volume(Volume::Linear(0.0)),
            Track { sound, gain: 0.0, expires: None },
        ));
    }
    // Rodio 0.22.2's pan term boosts the *farther* ear at gameplay distances.
    // Swap its offsets to align the stereo image with camera-right. The sink
    // regression exercises the actual backend so a future fix is detectable.
    commands.spawn((SpatialListener::new(-LISTENER_EAR_GAP), Listener));
    let rooms = std::array::from_fn(|room| {
        std::array::from_fn(|i| {
            let input = &assets.get(&bank[AMBIENCE.len() + i]).unwrap().0;
            let wet = acoustics::filter(input, room);
            assets.add(Samples(wet))
        })
    });
    commands.insert_resource(Bank { dry: bank, rooms });
}

#[derive(Resource, Default)]
struct Motion {
    tick: Option<Tick>,
    steps: BTreeMap<u64, (Vec3, f32)>,
    caption: Option<(Entity, f32)>,
    cues: Vec<Cue>,
}

pub(super) fn reset_after_load(world: &mut World) {
    use super::sanctuary_audio::{AudioCue, AudioEventQueue};
    super::sanctuary_audio::reset_score(world);
    if let Some(mut owner) = world.get_non_send_mut::<BrainRuntime>() {
        owner.audio = CommittedSounds::seeded(owner.runtime.world());
    }
    if let Some(mut hand) = world.get_resource_mut::<super::god_hand::HandInteraction>() {
        let _ = hand.take_purr_cue();
    }
    if let Some(mut queue) = world.get_resource_mut::<AudioEventQueue>() {
        queue.pending.retain(|cue| !cue.is_care());
    }
    if let Some(mut motion) = world.get_resource_mut::<Motion>() {
        let old = std::mem::take(&mut *motion);
        if let Some((caption, _)) = old.caption {
            world.despawn(caption);
        }
    }
    let mut stopped: Vec<_> = world
        .query::<(Entity, &Track)>()
        .iter(world)
        .filter_map(|(entity, track)| track.expires.is_some().then_some(entity))
        .collect();
    stopped.extend(
        world.query::<(Entity, &AudioCue)>().iter(world).filter_map(|(entity, cue)| cue.is_care().then_some(entity)),
    );
    for entity in stopped {
        world.despawn(entity);
    }
}

fn point(v: alife_core::Vec3f) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn footstep_sound(world: &alife_world::HeadlessWorld, pos: Vec3) -> (Sound, f32) {
    let xz = pos.xz();
    if let Some(t) = world.terrain() {
        let s = t.surface();
        let ground = s.relief();
        if ground.bridges.iter().any(|span| span.deck(s, pos.x, pos.z).is_some()) {
            return (Sound::StepWood, 1.0);
        }
        if s.water_height_at(pos.x, pos.z).is_none() {
            let cell = alife_world::shaping::at(pos.x, pos.z);
            match ground.finish.get(&cell) {
                Some(1) => return (Sound::StepMud, 1.12),
                Some(2) => return (Sound::StepGravel, 1.21),
                Some(3) => return (Sound::StepSand, 0.99),
                Some(4) => return (Sound::Step, 1.03),
                _ => {}
            }
        }
    }
    let on_bridge = (xz.x - alife_world::sanctuary::BRIDGE_XZ[0]).abs() <= 11.0
        && (xz.y - alife_world::sanctuary::BRIDGE_XZ[1]).abs() <= 1.2;
    let on_pavilion = (xz.x - world.pavilion_xz()[0]).abs() < 3.4 && (xz.y - world.pavilion_xz()[1]).abs() < 2.8;
    if on_bridge || on_pavilion {
        return (Sound::StepWood, if on_bridge { 0.96 } else { 1.06 });
    }
    if world.island_water_at(pos.x, pos.z).is_some() {
        return (Sound::Lap, 1.0);
    }
    if let Some(z) = world.ecology().zone_at(alife_core::Vec3f::new(pos.x, pos.y, pos.z)) {
        if z.label.contains("Marsh") {
            return (Sound::StepMud, 0.96);
        }
        if z.label.contains("South Bay") || z.label.contains("Tidepool") {
            return (Sound::StepSand, 1.05);
        }
        if z.label.contains("Eagle Crest")
            || z.label.contains("Hot Springs")
            || z.label.contains("Mist Falls")
            || z.kind == alife_world::TerrainZoneKind::Rocky
        {
            return (Sound::StepGravel, if pos.y > 75.0 { 1.24 } else { 1.05 });
        }
    }
    if pos.y > 75.0 {
        (Sound::StepGravel, 1.26)
    } else if pos.y < 3.4 {
        (Sound::StepSand, 1.08)
    } else {
        (Sound::Step, 1.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn collect(
    mut commands: Commands,
    time: Res<Time<bevy::time::Real>>,
    bank: Option<Res<Bank>>,
    frame: Option<Res<PresentationFrames>>,
    mut runtime: Option<NonSendMut<BrainRuntime>>,
    mut hand: Option<ResMut<super::god_hand::HandInteraction>>,
    shakers: Query<(&super::hearthling::HearthlingVisual, &Transform)>,
    ears: Query<&Transform, With<Listener>>,
    mut events: MessageReader<Cue>,
    mut motion: ResMut<Motion>,
    ux: Res<PlayState>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    motion.cues.clear();
    if let Some(owner) = runtime.as_deref_mut() {
        motion.cues.append(&mut owner.audio.pending);
    }
    if let Some(p) = hand.as_deref_mut().and_then(super::god_hand::HandInteraction::take_purr_cue) {
        motion.cues.push(Cue { sound: Sound::Purr, place: Some(p), pitch: 1.0 });
    }
    motion.cues.extend(events.read().take(MAX_CUES).copied());
    events.clear();
    for (v, pose) in &shakers {
        if v.wet_shake_started() {
            motion.cues.push(Cue { sound: Sound::Shake, place: Some(pose.translation), pitch: 1.0 });
        }
    }
    let captions_enabled = settings.as_deref().map_or(ux.settings.preferences.captions, |s| {
        let l = s.live_preview();
        l.interface.subtitles_mode != crate::player_settings::SubtitlesMode::Off || l.accessibility.urgent_need_captions
    });
    if bank.is_none() && !captions_enabled {
        return;
    }

    if let (Some(frame), Some(runtime)) = (frame, runtime.as_deref()) {
        let tick = frame.current.authoritative_world_tick;
        if motion.tick.is_some_and(|old| old > tick) {
            motion.steps.clear();
        }
        if motion.tick != Some(tick) {
            motion.tick = Some(tick);
            let world = runtime.runtime.world();
            let Motion { steps, cues, .. } = &mut *motion;
            for o in frame.current.objects().filter(|o| o.kind == WorldObjectKind::Agent) {
                let pos = point(o.position);
                let step = steps.entry(o.id.raw()).or_insert((pos, 0.0));
                let distance = pos.xz().distance(step.0.xz());
                if distance > 1.5 || hand.as_ref().is_some_and(|h| h.held == Some(o.id)) {
                    *step = (pos, 0.);
                    continue;
                }
                step.1 += distance.min(0.45);
                step.0 = pos;
                if step.1 >= 0.34 {
                    step.1 %= 0.34;
                    let (sound, pitch) = footstep_sound(world, pos);
                    let variation = 0.96 + ((tick.raw() ^ o.id.raw()) % 9) as f32 * 0.01;
                    cues.push(Cue { sound, place: Some(pos), pitch: pitch * variation });
                }
            }
            steps.retain(|id, _| frame.current.object(WorldEntityId(*id)).is_some());
            for sum in &frame.current.tick_summaries {
                let ate = sum.motor_execution.as_ref().is_some_and(|tr| {
                    tr.channel_receipts.iter().any(|r| {
                        r.command.primitive == alife_world::HeadlessActionIds::EAT
                            && r.physical.contact == alife_core::PhysicalContactKind::Consumed
                    })
                });
                if ate {
                    if let Some(o) = frame.current.objects().find(|o| o.organism_id == Some(sum.organism_id)) {
                        cues.push(Cue { sound: Sound::Crunch, place: Some(point(o.position)), pitch: 1.0 });
                    }
                }
            }
        }
    }

    let now = time.elapsed_secs();
    if motion.caption.is_some_and(|(_, until)| now >= until || !captions_enabled) {
        if let Some((e, _)) = motion.caption.take() {
            commands.entity(e).despawn();
        }
    }
    if captions_enabled && motion.caption.is_none() {
        if let Some(title) = motion.cues.iter().find_map(|c| match c.sound {
            Sound::Voice => Some("Call"),
            Sound::Purr => Some("Purr"),
            Sound::Shake => Some("Shake"),
            Sound::Crunch => Some("Crunch"),
            Sound::Lap => Some("Splash"),
            Sound::Paper => Some("Rustle"),
            Sound::Shutter => Some("Shutter"),
            _ => None,
        }) {
            let id = commands
                .spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Percent(50.),
                        bottom: Val::Px(65.),
                        padding: UiRect::axes(Val::Px(8.), Val::Px(4.)),
                        border_radius: BorderRadius::all(Val::Px(7.)),
                        ..default()
                    },
                    BackgroundColor(parchment::PAPER),
                    GlobalZIndex(21),
                    bevy::picking::Pickable::IGNORE,
                ))
                .with_child(parchment::text(title, 15.))
                .id();
            motion.caption = Some((id, now + 1.25));
        }
    }
    let Some(bank) = bank else { return };
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let player_audio = settings.as_deref().map(|s| &s.live_preview().audio);
    let allow_spatial = player_audio.is_none_or(|a| a.spatial_audio && !a.mono_audio);
    // Calls queued by one render frame start in phase. Keep the original
    // four-founder level even when a delayed frame delivers a larger chorus.
    let voices = motion.cues.iter().take(MAX_CUES).filter(|c| c.sound == Sound::Voice).count();
    let voice_gain = 0.26 * 4.0 / voices.max(4) as f32;
    let listener = ears.iter().next().map(|t| t.translation);
    let scene = runtime.as_deref().map(|rt| rt.runtime.world());
    for cue in motion.cues.drain(..).take(MAX_CUES) {
        let Some(index) = FOLEY.iter().position(|&s| s == cue.sound) else { continue };
        let room = cue.place.zip(listener).zip(scene).and_then(|((from, to), world)| acoustics::path(world, from, to));
        let authored = if cue.sound == Sound::Voice { voice_gain } else { 0.20 };
        let authored = authored
            * match room {
                Some(0) => 0.67,
                Some(2) => 1.16,
                _ => 1.,
            };
        let cue_gain = spatial_track_gain(player_audio, ux.settings.preferences.volumes, cue.sound, authored, focused);
        if cue_gain <= 0.0 {
            continue;
        }
        commands.spawn((
            AudioPlayer(
                room.map_or_else(|| bank.dry[AMBIENCE.len() + index].clone(), |i| bank.rooms[i][index].clone()),
            ),
            PlaybackSettings::DESPAWN
                .with_speed(cue.pitch.clamp(0.65, 1.85))
                .with_volume(Volume::Linear(cue_gain))
                .with_spatial(allow_spatial && cue.place.is_some())
                .with_spatial_scale(SpatialScale::new(SPATIAL_SCALE)),
            Transform::from_translation(cue.place.unwrap_or(Vec3::ZERO)),
            Track { sound: cue.sound, gain: authored, expires: Some(now + 1.0) },
        ));
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn mix(
    mut commands: Commands,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    ux: Res<PlayState>,
    time: Res<Time<bevy::time::Real>>,
    runtime: Option<NonSend<BrainRuntime>>,
    cached_climate: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    cameras: Query<&Transform, (With<VoxelCamera>, Without<Listener>, Without<Track>)>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut listeners: Query<&mut Transform, (With<Listener>, Without<Track>)>,
    mut tracks: Query<
        (Entity, &mut Track, Option<&mut AudioSink>, Option<&mut SpatialAudioSink>, Option<&Transform>),
        Without<Listener>,
    >,
) {
    let player_audio = settings.as_deref().map(|s| &s.live_preview().audio);
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let legacy = &ux.settings.preferences;
    let mut legacy_volumes = legacy.volumes;
    if legacy.mute_on_unfocus && !focused {
        legacy_volumes[0] = 0.0;
    }
    let centered = player_audio.is_some_and(|a| !a.spatial_audio || a.mono_audio);
    let (dt, now) = (time.delta_secs(), time.elapsed_secs());
    let climate = match runtime.as_deref() {
        Some(rt) => rt.runtime.world().island_climate(),
        None => cached_climate.as_deref().and_then(|c| c.0),
    };
    let Some(camera) = cameras.iter().next().copied() else {
        return;
    };
    let focus = terrain.as_deref().map_or(camera.translation, |t| island::focus_on_surface(&camera, t.0.surface()));
    let pos = focus.xz();
    let night = climate.is_some_and(|v| matches!(v.phase(), DayPhase::Night | DayPhase::Dusk));
    const RIVER: [Vec2; 5] =
        [Vec2::new(0., -38.), Vec2::new(4., 43.), Vec2::new(15., 130.), Vec2::new(25., 220.), Vec2::new(63., 303.)];
    const WOODS: [Vec2; 4] =
        [Vec2::new(-210., 180.), Vec2::new(-140., 90.), Vec2::new(95., 185.), Vec2::new(110., 80.)];
    let mut hearth = path_volume(pos, &[Vec2::new(94., 184.), Vec2::new(99., 189.)], 42.);
    if let Some(runtime) = runtime.as_deref() {
        let w = runtime.runtime.world();
        if let Some(state) = w.island_dressing_state() {
            for (&id, care) in &state.care {
                if care.kind == alife_world::island_dressing::IslandCareKind::Lantern && night {
                    if let Some(obj) = w.entity(WorldEntityId(id)) {
                        hearth =
                            hearth.max((1.0 - pos.distance(point(obj.position).xz()) / 32.).clamp(0.0, 1.0) * 0.55);
                    }
                }
            }
        }
    }
    let (rain, wind, daytime) = (
        climate.is_some_and(|v| v.weather == IslandWeather::Rain),
        climate.is_some_and(|v| v.weather == IslandWeather::Breeze),
        climate.is_some_and(|v| matches!(v.phase(), DayPhase::Dawn | DayPhase::Day)),
    );
    let birds = if daytime && !rain {
        (0.14 + 0.24 * path_volume(pos, &WOODS, 130.)) * if wind { 0.7 } else { 1.0 }
    } else {
        0.0
    };
    let targets = [
        if wind { 0.35 } else { 0.18 },
        path_volume(pos, &RIVER, 84.) * 0.40,
        ((pos.abs().max_element() - 230.) / 118.).clamp(0.0, 1.0) * 0.37,
        path_volume(pos, &[Vec2::new(-8., -150.), Vec2::new(0., -99.)], 115.) * 0.45,
        if rain { 0.44 } else { 0.0 },
        hearth * if night { 0.55 } else { 0.22 },
        if night { 0.59 } else { 0.0 },
        birds,
    ];
    let listener = focus + Vec3::Y * 1.5;
    for mut ear in &mut listeners {
        ear.translation = listener;
        ear.rotation = camera.rotation;
    }
    for (entity, mut track, sink, spatial, pose) in &mut tracks {
        if track.expires.is_some_and(|t| now >= t) {
            commands.entity(entity).despawn();
            continue;
        }
        if let Some(index) = AMBIENCE.iter().position(|&s| s == track.sound) {
            track.gain += (targets[index] - track.gain) * (1.0 - (-3.0 * dt).exp());
        }
        let v = Volume::Linear(spatial_track_gain(player_audio, legacy_volumes, track.sound, track.gain, focused));
        if let Some(mut s) = sink {
            s.set_volume(v);
        }
        if let Some(mut s) = spatial {
            s.set_volume(v);
            // Live mono toggles must also center tails already in flight.
            // Coincident ears are invalid in Rodio (zero pan denominator).
            if let Some(pose) = pose {
                let p = if centered {
                    listener + camera.forward() * pose.translation.distance(listener)
                } else {
                    pose.translation
                };
                s.set_emitter_position(p * SPATIAL_SCALE);
            }
        }
    }
}
