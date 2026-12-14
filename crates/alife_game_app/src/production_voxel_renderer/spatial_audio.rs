//! Bounded, presentation-only audio from committed events and island geometry.
use super::*;
use alife_world::{DayPhase, IslandWeather};
use bevy::audio::{
    AddAudioSource, AudioPlayer, AudioPlugin, AudioSink, AudioSinkPlayback, Decodable,
    PlaybackSettings, Source, SpatialAudioSink, SpatialListener, SpatialScale, Volume,
};
use bevy::prelude::{
    Asset, BackgroundColor, BorderRadius, GlobalZIndex, MessageReader, Node, PositionType,
    PostUpdate, Query, Startup, Time, TypePath, UiRect, Val, Vec2, Vec3Swizzles,
};
use std::{sync::Arc, time::Duration};

const SAMPLE_RATE: u32 = 22_050;
const LOOP_SECONDS: f32 = 5.0;
const MAX_CUES: usize = 24;

#[derive(Asset, TypePath)]
struct Samples(Arc<[f32]>);

struct Decoder {
    samples: Arc<[f32]>,
    offset: usize,
}

impl Iterator for Decoder {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        let sample = self.samples.get(self.offset).copied()?;
        self.offset += 1;
        Some(sample)
    }
}

impl Source for Decoder {
    fn current_frame_len(&self) -> Option<usize> {
        Some(self.samples.len() - self.offset)
    }

    fn channels(&self) -> u16 {
        1
    }

    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f64(
            self.samples.len() as f64 / f64::from(SAMPLE_RATE),
        ))
    }
}

impl Decodable for Samples {
    type DecoderItem = f32;
    type Decoder = Decoder;

    fn decoder(&self) -> Decoder {
        Decoder {
            samples: self.0.clone(),
            offset: 0,
        }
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

const AMBIENCE: [Sound; 8] = [
    Sound::Breeze,
    Sound::River,
    Sound::Surf,
    Sound::Falls,
    Sound::Rain,
    Sound::Hearth,
    Sound::Night,
    Sound::Birds,
];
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

#[derive(bevy::prelude::Message)]
pub(crate) struct Cue {
    pub(super) sound: Sound,
    pub(super) place: Option<Vec3>,
    pub(super) pitch: f32,
}

impl Cue {
    pub(crate) fn interface(sound: Sound) -> Self {
        Self {
            sound,
            place: None,
            pitch: 1.0,
        }
    }
}

#[derive(Resource)]
struct Bank([Handle<Samples>; AMBIENCE.len() + FOLEY.len()]);

#[derive(Component)]
struct Listener;

#[derive(Component)]
struct Track {
    sound: Sound,
    gain: f32,
    expires: Option<f32>,
}

fn channel(sound: Sound) -> usize {
    if AMBIENCE.contains(&sound) {
        1
    } else if matches!(sound, Sound::Voice | Sound::Purr) {
        2
    } else {
        3
    }
}

const LISTENER_EAR_GAP: f32 = 0.24;

fn sound_bus(sound: Sound) -> super::sanctuary_audio::AudioBus {
    use super::sanctuary_audio::AudioBus;
    if AMBIENCE.contains(&sound) {
        AudioBus::Ambient
    } else if matches!(sound, Sound::Voice | Sound::Purr) {
        AudioBus::Voice
    } else if matches!(sound, Sound::Paper | Sound::Shutter) {
        AudioBus::Ui
    } else {
        AudioBus::Sfx
    }
}

fn spatial_track_gain(
    player_audio: Option<&crate::player_settings::AudioSettings>,
    legacy_volumes: [f32; 4],
    sound: Sound,
    authored: f32,
    focused: bool,
) -> f32 {
    if let Some(audio) = player_audio {
        let mult = super::sanctuary_audio::bus_linear_multiplier(audio, sound_bus(sound), focused);
        super::sanctuary_audio::dynamic_range_gain(audio.dynamic_range, mult * authored)
    } else {
        gain(legacy_volumes, sound, authored)
    }
}

fn gain(volumes: [f32; 4], sound: Sound, authored: f32) -> f32 {
    let bounded = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    bounded(volumes[0]) * bounded(volumes[channel(sound)]) * authored
}

fn synthesize(sound: Sound, looping: bool) -> Samples {
    use std::f32::consts::TAU;
    let length = if looping { LOOP_SECONDS } else { 0.36 };
    let count = (SAMPLE_RATE as f32 * length) as usize;
    let mut seed = 219_817 + sound as u32 * 973;
    let mut low = 0.0;
    let mut high = 0.0;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = ((seed >> 8) as f32 / 8_388_608.0) - 1.0;
        low += 0.027 * (noise - low);
        high += 0.36 * (noise - high);
        let t = i as f32 / SAMPLE_RATE as f32;
        let sine = |hz: f32| (TAU * hz * t).sin();
        let envelope = (1.0 - (-430.0 * t).exp()) * (-11.0 * t).exp();
        let sample = match sound {
            Sound::Breeze => low * (0.65 + 0.23 * sine(0.4)) + 0.035 * high,
            Sound::River => 0.34 * high + 0.14 * sine(420.0 + 100.0 * low) * low.abs(),
            Sound::Surf => (0.45 * high + 0.45 * low) * (0.54 + 0.42 * sine(0.4)),
            Sound::Falls => 0.46 * high + 0.42 * low,
            Sound::Rain => 0.27 * high + noise * 0.12 * high.abs(),
            Sound::Hearth => 0.18 * low + 0.36 * (noise - high) * low.abs().powi(2),
            Sound::Night => {
                let trill = (TAU * 3.6 * t).sin().max(0.0).powi(4);
                0.075 * sine(1900.0) * trill + 0.065 * sine(188.0) * sine(0.8).max(0.0).powi(6)
            }
            Sound::Birds => {
                // Soft woodland birdsong phrases with natural silent rests across the 5s loop.
                let motif_a = ((t - 0.65).abs() < 0.22) as u8 as f32
                    * (-18.0 * (t - 0.65).abs()).exp()
                    * (TAU * (2450.0 + 480.0 * (TAU * 9.5 * t).sin()) * t).sin();
                let motif_b = ((t - 2.35).abs() < 0.26) as u8 as f32
                    * (-15.0 * (t - 2.35).abs()).exp()
                    * (TAU * (3120.0 - 520.0 * ((t - 2.1) * 3.8).sin()) * t).sin();
                let motif_c = ((t - 3.90).abs() < 0.18) as u8 as f32
                    * (-22.0 * (t - 3.90).abs()).exp()
                    * (TAU * (2760.0 + 340.0 * (TAU * 13.0 * t).sin()) * t).sin();
                0.14 * (motif_a + motif_b + motif_c) + 0.015 * low
            }
            Sound::Voice => (0.58 * sine(360.0 + 25.0 * sine(7.0)) + 0.12 * sine(720.0)) * envelope,
            Sound::Purr => {
                let flutter = 0.55 + 0.45 * sine(27.0);
                let soft_env = (1.0 - (-22.0 * t).exp()) * (-4.5 * t).exp();
                (0.36 * sine(148.0) + 0.18 * sine(296.0) + 0.06 * low) * flutter * soft_env
            }
            Sound::Shake => {
                let burst = (0.5 + 0.5 * sine(22.0)).powi(2);
                (0.38 * high + 0.24 * noise) * burst * (1.0 - (-65.0 * t).exp()) * (-5.2 * t).exp()
            }
            Sound::Step => (0.28 * high + 0.18 * sine(104.0)) * envelope.powf(1.7),
            Sound::StepSand => (0.34 * high + 0.14 * noise) * envelope.powf(1.3),
            Sound::StepMud => {
                (0.24 * high + 0.28 * sine(210.0 + 180.0 * t) + 0.12 * low) * envelope.powf(1.2)
            }
            Sound::StepGravel => {
                (0.32 * noise + 0.22 * high + 0.10 * sine(580.0)) * envelope.powf(1.9)
            }
            Sound::StepWood => {
                (0.42 * sine(164.0) + 0.18 * sine(328.0) + 0.08 * high) * envelope.powf(2.0)
            }
            Sound::Crunch => {
                (noise * 0.32 + high * 0.15) * envelope * (0.5 + 0.5 * sine(24.0).abs())
            }
            Sound::Lap => (0.37 * high + 0.13 * sine(330.0 + t * 130.0)) * envelope,
            Sound::Ball => (sine(91.0) * 0.42 + high * 0.13) * envelope.powf(1.5),
            Sound::Drum => (sine(147.0) * 0.46 + sine(103.0) * 0.18 + 0.1 * high) * envelope,
            Sound::Bell | Sound::Chime | Sound::Stone => {
                (0.50 * sine(261.63) + 0.22 * sine(523.26) + 0.08 * sine(798.0)) * envelope
            }
            Sound::Paper => (0.35 * high + 0.16 * noise) * envelope * sine(8.0).abs(),
            Sound::Shutter => {
                (0.38 * noise + 0.27 * sine(700.0))
                    * (envelope.powi(3) + 0.48 * (-165.0 * (t - 0.085).abs()).exp())
            }
        };
        out.push(sample.clamp(-0.95, 0.95));
    }
    if looping {
        let crossfade = SAMPLE_RATE as usize / 6;
        // Overlap the same recording at both ends to remove the loop click.
        for i in 0..crossfade {
            let weight = i as f32 / crossfade as f32;
            out[i] = out[count - crossfade + i] * (1.0 - weight) + out[i] * weight;
        }
        out.truncate(count - crossfade);
    }
    Samples(out.into())
}

fn path_volume(point: Vec2, path: &[Vec2], reach: f32) -> f32 {
    let distance_squared = path
        .windows(2)
        .map(|line| {
            let edge = line[1] - line[0];
            let t = ((point - line[0]).dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
            point.distance_squared(line[0] + t * edge)
        })
        .fold(f32::INFINITY, f32::min);
    (1.0 - distance_squared.sqrt() / reach)
        .clamp(0.0, 1.0)
        .powi(2)
}

pub(super) fn install(app: &mut App) {
    app.add_message::<Cue>()
        .add_systems(Update, collect.after(super::island_feedback::sync))
        .add_systems(
            PostUpdate,
            mix.before(bevy::transform::TransformSystems::Propagate),
        );
    if app.is_plugin_added::<AudioPlugin>() {
        app.add_audio_source::<Samples>()
            .add_systems(Startup, prime);
    }
    #[cfg(debug_assertions)]
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
        app.add_systems(PostUpdate, verify_output);
    }
}

#[cfg(debug_assertions)]
fn verify_output(
    tracks: bevy::prelude::Query<(&Track, Option<&AudioSink>, Option<&SpatialAudioSink>)>,
    mut reported: bevy::prelude::Local<[bool; 2]>,
) {
    let playing = tracks
        .iter()
        .filter(|(track, sink, _)| {
            track.expires.is_none() && sink.is_some_and(|sink| sink.volume().to_linear() > 0.0)
        })
        .count();
    if playing > 0 && !reported[0] {
        bevy::log::info!(
            "Island audio output: {playing} ambience tracks reached the playback sink"
        );
        reported[0] = true;
    }
    if !reported[1]
        && tracks.iter().any(|(track, sink, spatial)| {
            track.expires.is_some() && (sink.is_some() || spatial.is_some())
        })
    {
        bevy::log::info!("Island audio output: one-shot cue reached the playback sink");
        reported[1] = true;
    }
}

fn prime(mut commands: Commands, mut assets: ResMut<Assets<Samples>>) {
    let bank = std::array::from_fn(|i| {
        let (sound, looping) = AMBIENCE.get(i).map_or_else(
            || (FOLEY[i - AMBIENCE.len()], false),
            |&sound| (sound, true),
        );
        assets.add(synthesize(sound, looping))
    });
    for (index, sound) in AMBIENCE.into_iter().enumerate() {
        commands.spawn((
            AudioPlayer(bank[index].clone()),
            PlaybackSettings::LOOP.with_volume(Volume::Linear(0.0)),
            Track {
                sound,
                gain: 0.0,
                expires: None,
            },
        ));
    }
    commands.spawn((SpatialListener::new(LISTENER_EAR_GAP), Listener));
    commands.insert_resource(Bank(bank));
}

#[derive(Default)]
struct Motion {
    tick: Option<Tick>,
    steps: BTreeMap<u64, (Vec3, f32)>,
    voices: BTreeSet<(u64, u64)>,
    caption: Option<(Entity, f32)>,
}

fn point(value: alife_core::Vec3f) -> Vec3 {
    Vec3::new(value.x, value.y, value.z)
}

fn footstep_sound(world: &alife_world::HeadlessWorld, pos: Vec3) -> (Sound, f32) {
    let xz = pos.xz();
    let on_bridge = (xz.x - alife_world::sanctuary::BRIDGE_XZ[0]).abs() <= 11.0
        && (xz.y - alife_world::sanctuary::BRIDGE_XZ[1]).abs() <= 1.2;
    let on_pavilion = (xz.x - alife_world::sanctuary::PAVILION_XZ[0]).abs() < 3.4
        && (xz.y - alife_world::sanctuary::PAVILION_XZ[1]).abs() < 2.8;
    if on_bridge || on_pavilion {
        return (Sound::StepWood, if on_bridge { 0.96 } else { 1.06 });
    }
    if world.island_water_at(pos.x, pos.z).is_some() {
        return (Sound::Lap, 1.0);
    }
    if let Some(zone) = world
        .ecology()
        .zone_at(alife_core::Vec3f::new(pos.x, pos.y, pos.z))
    {
        if zone.label.contains("Marsh") {
            return (Sound::StepMud, 0.96);
        }
        if zone.label.contains("South Bay") || zone.label.contains("Tidepool") {
            return (Sound::StepSand, 1.05);
        }
        if zone.label.contains("Eagle Crest")
            || zone.label.contains("Hot Springs")
            || zone.label.contains("Mist Falls")
            || zone.kind == alife_world::TerrainZoneKind::Rocky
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

fn collect(
    mut commands: Commands,
    time: Res<Time<bevy::time::Real>>,
    bank: Option<Res<Bank>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut hand: Option<ResMut<super::god_hand::HandInteraction>>,
    shakers: Query<(&super::hearthling::HearthlingVisual, &Transform)>,
    mut events: MessageReader<Cue>,
    mut motion: Local<Motion>,
    ux: Res<Fvr05ProductionUxStateResource>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let mut cues: Vec<_> = events
        .read()
        .take(MAX_CUES)
        .map(|cue| Cue {
            sound: cue.sound,
            place: cue.place,
            pitch: cue.pitch,
        })
        .collect();
    if let Some(place) = hand
        .as_deref_mut()
        .and_then(super::god_hand::HandInteraction::take_purr_cue)
    {
        cues.push(Cue {
            sound: Sound::Purr,
            place: Some(place),
            pitch: 1.0,
        });
    }
    for (visual, pose) in &shakers {
        if visual.wet_shake_started() {
            cues.push(Cue {
                sound: Sound::Shake,
                place: Some(pose.translation),
                pitch: 1.0,
            });
        }
    }
    let captions_enabled = settings
        .as_deref()
        .map_or(ux.settings.preferences.captions, |s| {
            let live = s.live_preview();
            live.interface.subtitles_mode != crate::player_settings::SubtitlesMode::Off
                || live.accessibility.urgent_need_captions
        });
    if bank.is_none() && !captions_enabled {
        return;
    }
    if let (Some(frame), Some(runtime)) = (frame, runtime) {
        let tick = frame.current.authoritative_world_tick;
        if motion.tick.is_some_and(|old| old > tick) {
            motion.steps.clear();
            motion.voices.clear();
        }
        if motion.tick != Some(tick) {
            motion.tick = Some(tick);
            let world = runtime.runtime.world();
            motion
                .voices
                .retain(|(t, _)| tick.raw().saturating_sub(*t) < 8);
            for voice in runtime.runtime.active_utterances() {
                let Some(id) = voice.speaker_id else {
                    continue;
                };
                if motion
                    .voices
                    .insert((voice.emitted_tick.raw(), voice.utterance_id.raw()))
                {
                    let child_pitch = frame
                        .current
                        .objects()
                        .find(|object| object.organism_id == Some(id))
                        .and_then(|object| frame.current.organism(object.id))
                        .and_then(|organism| organism.visible_life_stage(tick))
                        .map_or(1.0, |stage| match stage {
                            alife_core::DevelopmentStage::Hatchling => 1.42,
                            alife_core::DevelopmentStage::Juvenile => 1.23,
                            alife_core::DevelopmentStage::Adolescent => 1.11,
                            alife_core::DevelopmentStage::Elder => 0.94,
                            _ => 1.0,
                        });
                    let token_pitch = voice
                        .tokens
                        .first()
                        .map_or(1.0, |word| 1.0 + (word.raw() % 5) as f32 * 0.04);
                    cues.push(Cue {
                        sound: Sound::Voice,
                        place: Some(point(voice.source_position)),
                        pitch: child_pitch * token_pitch,
                    });
                }
            }
            for object in frame
                .current
                .objects()
                .filter(|o| o.kind == WorldObjectKind::Agent)
            {
                let pos = point(object.position);
                let step = motion.steps.entry(object.id.raw()).or_insert((pos, 0.0));
                step.1 += pos.xz().distance(step.0.xz()).min(0.45);
                step.0 = pos;
                if step.1 >= 0.34 {
                    step.1 %= 0.34;
                    let (sound, pitch) = footstep_sound(world, pos);
                    cues.push(Cue {
                        sound,
                        place: Some(pos),
                        pitch,
                    });
                }
            }
            motion
                .steps
                .retain(|id, _| frame.current.object(WorldEntityId(*id)).is_some());
            for summary in &frame.current.tick_summaries {
                let ate = summary.motor_execution.as_ref().is_some_and(|trace| {
                    trace.channel_receipts.iter().any(|receipt| {
                        receipt.command.primitive == alife_world::HeadlessActionIds::EAT
                            && receipt.physical.contact == alife_core::PhysicalContactKind::Consumed
                    })
                });
                if ate {
                    if let Some(object) = frame
                        .current
                        .objects()
                        .find(|o| o.organism_id == Some(summary.organism_id))
                    {
                        cues.push(Cue {
                            sound: Sound::Crunch,
                            place: Some(point(object.position)),
                            pitch: 1.0,
                        });
                    }
                }
            }
        }
    }
    let now = time.elapsed_secs();
    if motion
        .caption
        .is_some_and(|(_, until)| now >= until || !captions_enabled)
    {
        if let Some((entity, _)) = motion.caption.take() {
            commands.entity(entity).despawn();
        }
    }
    if captions_enabled && motion.caption.is_none() {
        if let Some(title) = cues.iter().find_map(|cue| match cue.sound {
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
    let Some(bank) = bank else {
        return;
    };
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let player_audio = settings.as_deref().map(|s| &s.live_preview().audio);
    let allow_spatial = player_audio.is_none_or(|a| a.spatial_audio && !a.mono_audio);
    for cue in cues.into_iter().take(MAX_CUES) {
        let Some(index) = FOLEY.iter().position(|&sound| sound == cue.sound) else {
            continue;
        };
        let authored = if cue.sound == Sound::Voice {
            0.26
        } else {
            0.20
        };
        let cue_gain = spatial_track_gain(
            player_audio,
            ux.settings.preferences.volumes,
            cue.sound,
            authored,
            focused,
        );
        commands.spawn((
            AudioPlayer(bank.0[AMBIENCE.len() + index].clone()),
            PlaybackSettings::DESPAWN
                .with_speed(cue.pitch.clamp(0.65, 1.85))
                .with_volume(Volume::Linear(cue_gain))
                .with_spatial(allow_spatial && cue.place.is_some())
                .with_spatial_scale(SpatialScale::new(0.10)),
            Transform::from_translation(cue.place.unwrap_or(Vec3::ZERO)),
            Track {
                sound: cue.sound,
                gain: authored,
                expires: Some(time.elapsed_secs() + 1.0),
            },
        ));
    }
}

fn mix(world: &mut World) {
    let player_audio = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map(|s| s.live_preview().audio.clone());
    let focused = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .is_none_or(|w| w.focused);
    let legacy = &world
        .resource::<Fvr05ProductionUxStateResource>()
        .settings
        .preferences;
    let mut legacy_volumes = legacy.volumes;
    if legacy.mute_on_unfocus && !focused {
        legacy_volumes[0] = 0.0;
    }
    let ear_gap = if player_audio
        .as_ref()
        .is_some_and(|a| !a.spatial_audio || a.mono_audio)
    {
        0.0
    } else {
        LISTENER_EAR_GAP
    };
    let dt = world.resource::<Time<bevy::time::Real>>().delta_secs();
    let now = world.resource::<Time<bevy::time::Real>>().elapsed_secs();
    let climate = island::atmosphere::world_climate(world);
    let camera = world
        .query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>()
        .iter(world)
        .next()
        .copied();
    let Some(camera) = camera else {
        return;
    };
    let focus = world
        .get_resource::<creature_grounding::SelectedTerrain>()
        .map_or(camera.translation, |terrain| {
            island::focus_on_surface(&camera, terrain.0.surface())
        });
    let pos = focus.xz();
    let night = climate.is_some_and(|v| matches!(v.phase(), DayPhase::Night | DayPhase::Dusk));
    let river = [
        Vec2::new(0., -38.),
        Vec2::new(4., 43.),
        Vec2::new(15., 130.),
        Vec2::new(25., 220.),
        Vec2::new(63., 303.),
    ];
    let mut hearth = path_volume(pos, &[Vec2::new(94., 184.), Vec2::new(99., 189.)], 42.);
    if let Some(runtime) = world.get_non_send_resource::<ProductionGpuBrainRuntimeResource>() {
        let world = runtime.runtime.world();
        if let Some(state) = world.island_dressing_state() {
            for (&id, care) in &state.care {
                if care.kind == alife_world::island_dressing::IslandCareKind::Lantern && night {
                    if let Some(object) = world.entity(WorldEntityId(id)) {
                        hearth = hearth.max(
                            (1.0 - pos.distance(point(object.position).xz()) / 32.).clamp(0.0, 1.0)
                                * 0.55,
                        );
                    }
                }
            }
        }
    }
    let rain = climate.is_some_and(|v| v.weather == IslandWeather::Rain);
    let wind = climate.is_some_and(|v| v.weather == IslandWeather::Breeze);
    let daytime = climate.is_some_and(|v| matches!(v.phase(), DayPhase::Dawn | DayPhase::Day));
    let woods_and_nursery = path_volume(
        pos,
        &[
            Vec2::new(-210., 180.),
            Vec2::new(-140., 90.),
            Vec2::new(95., 185.),
            Vec2::new(110., 80.),
        ],
        130.,
    );
    let birds = if daytime && !rain {
        (0.14 + 0.24 * woods_and_nursery) * if wind { 0.7 } else { 1.0 }
    } else {
        0.0
    };
    let targets = [
        if wind { 0.35 } else { 0.18 },
        path_volume(pos, &river, 84.) * 0.40,
        ((pos.abs().max_element() - 230.) / 118.).clamp(0.0, 1.0) * 0.37,
        path_volume(pos, &[Vec2::new(-8., -150.), Vec2::new(0., -99.)], 115.) * 0.45,
        if rain { 0.44 } else { 0.0 },
        hearth * if night { 0.55 } else { 0.22 },
        if night { 0.59 } else { 0.0 },
        birds,
    ];
    for (mut listener, mut ear_transform) in world
        .query_filtered::<(&mut SpatialListener, &mut Transform), With<Listener>>()
        .iter_mut(world)
    {
        *listener = SpatialListener::new(ear_gap);
        ear_transform.translation = focus + Vec3::Y * 1.5;
        ear_transform.rotation = camera.rotation;
    }
    let mut expired = Vec::new();
    for (entity, mut track, sink, spatial) in world
        .query::<(
            Entity,
            &mut Track,
            Option<&mut AudioSink>,
            Option<&mut SpatialAudioSink>,
        )>()
        .iter_mut(world)
    {
        if track.expires.is_some_and(|t| now >= t) {
            expired.push(entity);
            continue;
        }
        if let Some(index) = AMBIENCE.iter().position(|&sound| sound == track.sound) {
            track.gain += (targets[index] - track.gain) * (1.0 - (-3.0 * dt).exp());
        }
        let v = Volume::Linear(spatial_track_gain(
            player_audio.as_ref(),
            legacy_volumes,
            track.sound,
            track.gain,
            focused,
        ));
        if let Some(mut sink) = sink {
            sink.set_volume(v);
        }
        if let Some(mut sink) = spatial {
            sink.set_volume(v);
        }
    }
    for entity in expired {
        world.despawn(entity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesized_tracks_are_bounded_audible_and_mono() {
        for sound in AMBIENCE.into_iter().chain(FOLEY) {
            let audio = synthesize(sound, AMBIENCE.contains(&sound));
            assert_eq!(audio.decoder().channels(), 1);
            assert!(audio.0.iter().all(|x| x.is_finite() && x.abs() <= 0.95));
            assert!(audio.0.iter().any(|x| x.abs() > 0.01));
        }
    }

    #[test]
    fn mixer_mutes_its_own_bus_and_falls_off_at_the_riverbank() {
        assert_eq!(gain([1.0, 1.0, 0.0, 1.0], Sound::Voice, 0.8), 0.0);
        assert_eq!(gain([1.0, 1.0, 0.0, 1.0], Sound::River, 0.8), 0.8);
        let bank = [Vec2::ZERO, Vec2::X * 10.0];
        assert_eq!(path_volume(Vec2::new(5.0, 0.0), &bank, 10.0), 1.0);
        assert_eq!(path_volume(Vec2::new(5.0, 10.0), &bank, 10.0), 0.0);
    }

    #[test]
    fn spatial_track_gain_honors_player_audio_mute_dynamic_range_and_focus() {
        let mut audio = crate::player_settings::AudioSettings::default();
        audio.master_volume = 80;
        audio.ambient_volume = 50;
        let full = spatial_track_gain(Some(&audio), [1.0; 4], Sound::River, 0.5, true);
        assert!(full > 0.0);

        audio.ambient_muted = true;
        assert_eq!(
            spatial_track_gain(Some(&audio), [1.0; 4], Sound::River, 0.5, true),
            0.0
        );
        audio.ambient_muted = false;
        assert!(spatial_track_gain(Some(&audio), [1.0; 4], Sound::River, 0.5, false) == 0.0);

        audio.mute_when_unfocused = false;
        let unfocused = spatial_track_gain(Some(&audio), [1.0; 4], Sound::River, 0.5, false);
        assert!((unfocused - full).abs() < 1e-6);
    }

    #[test]
    fn footsteps_match_bridge_marsh_beach_highlands_water_and_nursery_surfaces() {
        let mut world = alife_world::HeadlessWorld::new(42);
        world.enable_island_v2_for_new_game().unwrap();
        let bridge = Vec3::new(
            alife_world::sanctuary::BRIDGE_XZ[0],
            14.0,
            alife_world::sanctuary::BRIDGE_XZ[1],
        );
        assert_eq!(footstep_sound(&world, bridge).0, Sound::StepWood);
        assert_eq!(
            footstep_sound(&world, Vec3::new(260.0, 4.0, 75.0)).0,
            Sound::StepMud
        );
        assert_eq!(
            footstep_sound(&world, Vec3::new(90.0, 2.0, 310.0)).0,
            Sound::StepSand
        );
        assert_eq!(
            footstep_sound(&world, Vec3::new(20.0, 145.0, -290.0)).0,
            Sound::StepGravel
        );
        assert_eq!(
            footstep_sound(&world, Vec3::new(105.0, 10.0, 188.0)).0,
            Sound::Step
        );
        assert_eq!(
            footstep_sound(
                &world,
                Vec3::new(
                    alife_world::sanctuary::BRIDGE_XZ[0],
                    6.0,
                    alife_world::sanctuary::BRIDGE_XZ[1] + 5.0,
                )
            )
            .0,
            Sound::Lap
        );
    }
}
