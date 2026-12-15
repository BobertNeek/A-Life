//! Procedural in-memory stereo audio mixer and bus controller for A-Life.
//! Uses `bevy::audio` (`rodio`) with live per-bus gains, focus muting, live stereo-to-mono
//! downmix, and live dynamic-range shaping so every Audio tab setting has immediate effect.

use std::f32::consts::TAU;
use std::sync::{
    atomic::{AtomicBool, AtomicU8, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::Duration;

use bevy::{
    asset::{Asset, Assets},
    audio::{
        AddAudioSource, AudioPlayer, AudioSink, AudioSinkPlayback, Decodable, GlobalVolume,
        PlaybackSettings, Source, Volume,
    },
    ecs::prelude::{Commands, Component, Query, Res, ResMut, Resource, With},
    prelude::{App, Startup, Time, TypePath, Update},
    window::{PrimaryWindow, Window},
};

use super::classical_soundtrack::{self, SoundtrackMood, SOUNDTRACK_SAMPLE_RATE_HZ};
use crate::player_settings::{AudioSettings, DynamicRangeMode};

const SAMPLE_RATE_HZ: u32 = 44_100;
const CHANNELS: u16 = 2;
const MAX_QUEUED_AUDIO_CUES: usize = 32;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AudioBus {
    Ambient,
    Music,
    Sfx,
    Voice,
    Ui,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AudioCue {
    UiClick,
    UiNavigate,
    UiConfirm,
    UiBack,
    UiToggle,
    CareFood,
    CarePet,
    CareToy,
    CarePraise,
    CareScold,
    CareSlap,
    CreatureVoice { pitch_hz: u16, pan_tenths: i8 },
    PhotoShutter,
    SaveChime,
    TestTone,
}

impl AudioCue {
    pub(crate) const fn bus(self) -> AudioBus {
        match self {
            Self::UiClick | Self::UiNavigate | Self::UiConfirm | Self::UiBack | Self::UiToggle => {
                AudioBus::Ui
            }
            Self::CareFood
            | Self::CarePet
            | Self::CareToy
            | Self::CarePraise
            | Self::CareScold
            | Self::CareSlap
            | Self::PhotoShutter
            | Self::SaveChime
            | Self::TestTone => AudioBus::Sfx,
            Self::CreatureVoice { .. } => AudioBus::Voice,
        }
    }
}

#[derive(Resource, Default)]
pub(crate) struct AudioEventQueue {
    pub pending: Vec<AudioCue>,
}

impl AudioEventQueue {
    pub(crate) fn push(&mut self, cue: AudioCue) {
        if self.pending.len() >= MAX_QUEUED_AUDIO_CUES {
            self.pending.remove(0);
        }
        self.pending.push(cue);
    }
}

#[derive(Resource, Clone)]
pub(crate) struct AudioDryRun(pub bool);

#[derive(Resource, Clone)]
pub(crate) struct AudioMixAtomics {
    pub mono: Arc<AtomicBool>,
    pub dynamic_range_mode: Arc<AtomicU8>,
}

impl Default for AudioMixAtomics {
    fn default() -> Self {
        Self {
            mono: Arc::new(AtomicBool::new(false)),
            dynamic_range_mode: Arc::new(AtomicU8::new(encode_dynamic_range(
                DynamicRangeMode::Standard,
            ))),
        }
    }
}

impl AudioMixAtomics {
    pub(crate) fn apply_settings(&self, audio: &AudioSettings) {
        self.mono.store(audio.mono_audio, Ordering::Relaxed);
        self.dynamic_range_mode
            .store(encode_dynamic_range(audio.dynamic_range), Ordering::Relaxed);
    }
}

pub(crate) const fn encode_dynamic_range(mode: DynamicRangeMode) -> u8 {
    match mode {
        DynamicRangeMode::Wide => 0,
        DynamicRangeMode::Standard => 1,
        DynamicRangeMode::NightMode => 2,
    }
}

/// Applies live mono downmix and dynamic range curve to a single stereo sample pair.
#[inline]
pub(crate) fn process_sample_pair(left: f32, right: f32, mono: bool, mode: u8) -> (f32, f32) {
    let (l, r) = if mono {
        let mid = (left + right) * 0.5;
        (mid, mid)
    } else {
        (left, right)
    };
    (shape_dynamic_range(l, mode), shape_dynamic_range(r, mode))
}

#[inline]
fn shape_dynamic_range(sample: f32, mode: u8) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    match mode {
        // Wide / Cinema: transparent headroom with safety clip
        0 => sample.clamp(-0.98, 0.98),
        // Night Mode (Compressed): lift quiet details, compress loud peaks gently
        2 => {
            let abs = sample.abs();
            let sign = sample.signum();
            let compressed = (abs * 1.55) / (1.0 + abs * 1.25);
            (sign * compressed).clamp(-0.72, 0.72)
        }
        // Standard: gentle soft-knee saturation near full scale
        _ => {
            let abs = sample.abs();
            if abs <= 0.65 {
                sample
            } else {
                sample.signum() * (0.65 + (abs - 0.65) / (1.0 + (abs - 0.65) * 1.5))
            }
            .clamp(-0.92, 0.92)
        }
    }
}

#[derive(Asset, TypePath, Clone)]
pub(crate) struct ProceduralSound {
    pub samples: Arc<[f32]>,
    pub sample_rate: u32,
    pub channels: u16,
    pub looping: bool,
    pub atomics: AudioMixAtomics,
}

impl Decodable for ProceduralSound {
    type DecoderItem = f32;
    type Decoder = ProceduralSource;

    fn decoder(&self) -> Self::Decoder {
        ProceduralSource {
            samples: self.samples.clone(),
            index: 0,
            sample_rate: self.sample_rate,
            channels: self.channels,
            looping: self.looping,
            atomics: self.atomics.clone(),
            pending_right: None,
        }
    }
}

pub(crate) struct ProceduralSource {
    samples: Arc<[f32]>,
    index: usize,
    sample_rate: u32,
    channels: u16,
    looping: bool,
    atomics: AudioMixAtomics,
    pending_right: Option<f32>,
}

impl Iterator for ProceduralSource {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(right) = self.pending_right.take() {
            return Some(right);
        }
        if self.samples.is_empty() {
            return None;
        }
        if self.index + 1 >= self.samples.len() {
            if self.looping {
                self.index = 0;
            } else {
                return None;
            }
        }
        let raw_l = self.samples[self.index];
        let raw_r = self.samples[self.index + 1];
        self.index += 2;
        let mono = self.atomics.mono.load(Ordering::Relaxed);
        let mode = self.atomics.dynamic_range_mode.load(Ordering::Relaxed);
        let (out_l, out_r) = process_sample_pair(raw_l, raw_r, mono, mode);
        self.pending_right = Some(out_r);
        Some(out_l)
    }
}

impl Source for ProceduralSource {
    fn current_frame_len(&self) -> Option<usize> {
        if self.looping {
            None
        } else {
            let remaining = self.samples.len().saturating_sub(self.index)
                + usize::from(self.pending_right.is_some());
            Some(remaining)
        }
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        if self.looping || self.sample_rate == 0 || self.channels == 0 {
            None
        } else {
            let frames = self.samples.len() / usize::from(self.channels);
            Some(Duration::from_secs_f64(
                frames as f64 / f64::from(self.sample_rate),
            ))
        }
    }
}

pub(crate) fn dynamic_range_gain(mode: DynamicRangeMode, raw_gain: f32) -> f32 {
    if !raw_gain.is_finite() || raw_gain <= 0.0 {
        return 0.0;
    }
    shape_dynamic_range(raw_gain.clamp(0.0, 1.0), encode_dynamic_range(mode)).clamp(0.0, 1.0)
}

pub(crate) fn bus_linear_multiplier(
    audio: &AudioSettings,
    bus: AudioBus,
    window_focused: bool,
) -> f32 {
    if audio.master_muted || (!window_focused && audio.mute_when_unfocused) {
        return 0.0;
    }
    let master = f32::from(audio.master_volume.min(100)) / 100.0;
    let (bus_vol, bus_muted) = match bus {
        AudioBus::Ambient => (audio.ambient_volume, audio.ambient_muted),
        AudioBus::Music => (audio.music_volume, audio.music_muted),
        AudioBus::Sfx => (audio.sfx_volume, audio.sfx_muted),
        AudioBus::Voice => (audio.voice_volume, audio.voice_muted),
        AudioBus::Ui => (audio.ui_volume, audio.ui_muted),
    };
    if bus_muted {
        return 0.0;
    }
    let bus_gain = f32::from(bus_vol.min(100)) / 100.0;
    (master * bus_gain).clamp(0.0, 1.0)
}

pub(crate) fn effective_bus_gain(
    audio: &AudioSettings,
    bus: AudioBus,
    window_focused: bool,
) -> f32 {
    // Scale continuous ambient/music beds smoothly to avoid overpowering crisp UI/SFX cues.
    let headroom = match bus {
        AudioBus::Ambient => 0.32,
        AudioBus::Music => 0.35,
        AudioBus::Sfx | AudioBus::Voice | AudioBus::Ui => 0.72,
    };
    (bus_linear_multiplier(audio, bus, window_focused) * headroom).clamp(0.0, 1.0)
}

#[derive(Default)]
struct ToneSegment {
    start_sec: f32,
    dur_sec: f32,
    freq_start: f32,
    freq_end: f32,
    amp: f32,
    harmonic: f32,
    pan: f32,
}

fn render_segments(total_sec: f32, segments: &[ToneSegment]) -> Arc<[f32]> {
    let frames = ((total_sec * SAMPLE_RATE_HZ as f32).round() as usize).max(1);
    let mut out = vec![0.0_f32; frames * 2];
    let sr = SAMPLE_RATE_HZ as f32;
    for seg in segments {
        let start = ((seg.start_sec * sr).round() as usize).min(frames);
        let len = ((seg.dur_sec * sr).round() as usize).max(1);
        let end = (start + len).min(frames);
        let actual_len = end.saturating_sub(start).max(1);
        let pan = seg.pan.clamp(-1.0, 1.0);
        let gain_l = ((1.0 - pan) * 0.5).sqrt();
        let gain_r = ((1.0 + pan) * 0.5).sqrt();
        let mut phase = 0.0_f32;
        for i in start..end {
            let local = (i - start) as f32 / actual_len as f32;
            let freq = seg.freq_start + (seg.freq_end - seg.freq_start) * local;
            phase = (phase + TAU * freq / sr) % TAU;
            let attack = (local / 0.12).min(1.0);
            let decay = ((1.0 - local) / 0.45).clamp(0.0, 1.0);
            let env = (attack * decay * std::f32::consts::FRAC_PI_2).sin();
            let raw = (phase.sin() + seg.harmonic * (phase * 2.0).sin()) * seg.amp * env;
            out[i * 2] = (out[i * 2] + raw * gain_l).clamp(-1.0, 1.0);
            out[i * 2 + 1] = (out[i * 2 + 1] + raw * gain_r).clamp(-1.0, 1.0);
        }
    }
    Arc::from(out)
}

fn synthesize_ambient_loop() -> Arc<[f32]> {
    // Seamless 4.0s gentle sanctuary breeze & warm drone (integer periods across 4.0s).
    let duration_sec = 4.0_f32;
    let frames = (duration_sec * SAMPLE_RATE_HZ as f32) as usize;
    let mut out = Vec::with_capacity(frames * 2);
    let sr = SAMPLE_RATE_HZ as f32;
    let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut lp_l = 0.0_f32;
    let mut lp_r = 0.0_f32;
    for i in 0..frames {
        let t = i as f32 / sr;
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let noise_a = ((rng_state >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let noise_b = ((rng_state >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
        let swell = 0.55 + 0.45 * (TAU * 0.25 * t).sin();
        lp_l = lp_l * 0.992 + noise_a * 0.008;
        lp_r = lp_r * 0.992 + noise_b * 0.008;
        let base_hum = (TAU * 110.0 * t).sin() * 0.025;
        let sample_l = (lp_l * 0.35 * swell + base_hum).clamp(-1.0, 1.0);
        let sample_r = (lp_r * 0.35 * swell + base_hum).clamp(-1.0, 1.0);
        out.push(sample_l);
        out.push(sample_r);
    }
    Arc::from(out)
}

#[cfg(test)]
fn synthesize_music_loop() -> Arc<[f32]> {
    classical_soundtrack::synthesize_movement(SoundtrackMood::Day)
}

pub(crate) fn synthesize_cue(cue: AudioCue, spatial_enabled: bool) -> Arc<[f32]> {
    let spatial = |pan: f32| if spatial_enabled { pan } else { 0.0 };
    match cue {
        AudioCue::UiClick => render_segments(
            0.06,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.055,
                freq_start: 680.0,
                freq_end: 820.0,
                amp: 0.28,
                harmonic: 0.1,
                pan: 0.0,
            }],
        ),
        AudioCue::UiNavigate => render_segments(
            0.045,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.04,
                freq_start: 480.0,
                freq_end: 540.0,
                amp: 0.20,
                harmonic: 0.05,
                pan: 0.0,
            }],
        ),
        AudioCue::UiConfirm => render_segments(
            0.16,
            &[
                ToneSegment {
                    start_sec: 0.0,
                    dur_sec: 0.08,
                    freq_start: 523.25,
                    freq_end: 523.25,
                    amp: 0.26,
                    harmonic: 0.15,
                    pan: -0.1,
                },
                ToneSegment {
                    start_sec: 0.06,
                    dur_sec: 0.09,
                    freq_start: 659.25,
                    freq_end: 659.25,
                    amp: 0.28,
                    harmonic: 0.15,
                    pan: 0.1,
                },
            ],
        ),
        AudioCue::UiBack => render_segments(
            0.12,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.11,
                freq_start: 493.88,
                freq_end: 392.0,
                amp: 0.24,
                harmonic: 0.08,
                pan: 0.0,
            }],
        ),
        AudioCue::UiToggle => render_segments(
            0.08,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.075,
                freq_start: 587.33,
                freq_end: 783.99,
                amp: 0.24,
                harmonic: 0.12,
                pan: 0.0,
            }],
        ),
        AudioCue::CareFood => render_segments(
            0.18,
            &[
                ToneSegment {
                    start_sec: 0.0,
                    dur_sec: 0.08,
                    freq_start: 392.0,
                    freq_end: 440.0,
                    amp: 0.28,
                    harmonic: 0.2,
                    pan: spatial(-0.15),
                },
                ToneSegment {
                    start_sec: 0.07,
                    dur_sec: 0.10,
                    freq_start: 523.25,
                    freq_end: 587.33,
                    amp: 0.26,
                    harmonic: 0.15,
                    pan: spatial(0.15),
                },
            ],
        ),
        AudioCue::CarePet => render_segments(
            0.22,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.21,
                freq_start: 329.63,
                freq_end: 440.0,
                amp: 0.25,
                harmonic: 0.18,
                pan: spatial(0.0),
            }],
        ),
        AudioCue::CareToy => render_segments(
            0.22,
            &[
                ToneSegment {
                    start_sec: 0.0,
                    dur_sec: 0.09,
                    freq_start: 587.33,
                    freq_end: 880.0,
                    amp: 0.28,
                    harmonic: 0.22,
                    pan: spatial(-0.2),
                },
                ToneSegment {
                    start_sec: 0.09,
                    dur_sec: 0.11,
                    freq_start: 783.99,
                    freq_end: 1046.5,
                    amp: 0.25,
                    harmonic: 0.2,
                    pan: spatial(0.2),
                },
            ],
        ),
        AudioCue::CarePraise => render_segments(
            0.26,
            &[
                ToneSegment {
                    start_sec: 0.0,
                    dur_sec: 0.10,
                    freq_start: 523.25,
                    freq_end: 523.25,
                    amp: 0.28,
                    harmonic: 0.15,
                    pan: 0.0,
                },
                ToneSegment {
                    start_sec: 0.08,
                    dur_sec: 0.10,
                    freq_start: 659.25,
                    freq_end: 659.25,
                    amp: 0.28,
                    harmonic: 0.15,
                    pan: 0.0,
                },
                ToneSegment {
                    start_sec: 0.16,
                    dur_sec: 0.10,
                    freq_start: 783.99,
                    freq_end: 783.99,
                    amp: 0.28,
                    harmonic: 0.15,
                    pan: 0.0,
                },
            ],
        ),
        AudioCue::CareScold => render_segments(
            0.18,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.17,
                freq_start: 246.94,
                freq_end: 174.61,
                amp: 0.30,
                harmonic: 0.30,
                pan: 0.0,
            }],
        ),
        AudioCue::CareSlap => render_segments(
            0.12,
            &[ToneSegment {
                start_sec: 0.0,
                dur_sec: 0.11,
                freq_start: 310.0,
                freq_end: 130.0,
                amp: 0.34,
                harmonic: 0.35,
                pan: 0.0,
            }],
        ),
        AudioCue::CreatureVoice {
            pitch_hz,
            pan_tenths,
        } => {
            let f0 = f32::from(pitch_hz.clamp(220, 1100));
            let pan = spatial((f32::from(pan_tenths.clamp(-10, 10))) / 10.0);
            render_segments(
                0.20,
                &[
                    ToneSegment {
                        start_sec: 0.0,
                        dur_sec: 0.09,
                        freq_start: f0,
                        freq_end: f0 * 1.12,
                        amp: 0.28,
                        harmonic: 0.26,
                        pan,
                    },
                    ToneSegment {
                        start_sec: 0.09,
                        dur_sec: 0.10,
                        freq_start: f0 * 1.06,
                        freq_end: f0 * 0.94,
                        amp: 0.24,
                        harmonic: 0.22,
                        pan,
                    },
                ],
            )
        }
        AudioCue::PhotoShutter => render_segments(
            0.10,
            &[
                ToneSegment {
                    start_sec: 0.0,
                    dur_sec: 0.035,
                    freq_start: 1120.0,
                    freq_end: 620.0,
                    amp: 0.30,
                    harmonic: 0.25,
                    pan: 0.0,
                },
                ToneSegment {
                    start_sec: 0.04,
                    dur_sec: 0.045,
                    freq_start: 840.0,
                    freq_end: 420.0,
                    amp: 0.24,
                    harmonic: 0.2,
                    pan: 0.0,
                },
            ],
        ),
        AudioCue::SaveChime | AudioCue::TestTone => render_segments(
            0.42,
            &[
                ToneSegment {
                    start_sec: 0.0,
                    dur_sec: 0.14,
                    freq_start: 523.25,
                    freq_end: 523.25,
                    amp: 0.32,
                    harmonic: 0.18,
                    pan: spatial(-0.35),
                },
                ToneSegment {
                    start_sec: 0.13,
                    dur_sec: 0.14,
                    freq_start: 659.25,
                    freq_end: 659.25,
                    amp: 0.32,
                    harmonic: 0.18,
                    pan: 0.0,
                },
                ToneSegment {
                    start_sec: 0.26,
                    dur_sec: 0.16,
                    freq_start: 783.99,
                    freq_end: 783.99,
                    amp: 0.34,
                    harmonic: 0.18,
                    pan: spatial(0.35),
                },
            ],
        ),
    }
}

#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct SoundtrackTrack {
    mood: SoundtrackMood,
    blend: f32,
}

type SoundtrackChunk = (SoundtrackMood, Arc<[f32]>);

#[derive(Resource, Default)]
struct SoundtrackLoader {
    rx: Mutex<Option<mpsc::Receiver<SoundtrackChunk>>>,
}

pub(crate) fn install(app: &mut App, dry_run: bool) {
    // Silent captures disable AudioPlugin before it creates the mixer.
    // Registering playback systems without it requires a missing AudioOutput.
    let dry_run = dry_run || !app.is_plugin_added::<bevy::audio::AudioPlugin>();
    app.init_resource::<AudioEventQueue>()
        .init_resource::<AudioMixAtomics>()
        .init_resource::<SoundtrackLoader>()
        .insert_resource(AudioDryRun(dry_run));
    if !dry_run {
        app.add_audio_source::<ProceduralSound>()
            .add_systems(Startup, spawn_ambient_and_music_loops)
            .add_systems(Update, poll_soundtrack_tracks);
    }
    app.add_systems(Update, (sync_audio_buses, dispatch_audio_events));
}

fn spawn_ambient_and_music_loops(
    mut commands: Commands,
    mut sounds: ResMut<Assets<ProceduralSound>>,
    atomics: Res<AudioMixAtomics>,
    loader: Res<SoundtrackLoader>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
) {
    let audio = settings
        .as_deref()
        .map(|s| s.live_preview().audio.clone())
        .unwrap_or_default();
    atomics.apply_settings(&audio);
    let ambient = sounds.add(ProceduralSound {
        samples: synthesize_ambient_loop(),
        sample_rate: SAMPLE_RATE_HZ,
        channels: CHANNELS,
        looping: true,
        atomics: atomics.clone(),
    });
    commands.spawn((
        AudioBus::Ambient,
        AudioPlayer(ambient),
        PlaybackSettings::LOOP.with_volume(Volume::Linear(effective_bus_gain(
            &audio,
            AudioBus::Ambient,
            true,
        ))),
    ));

    // Synthesize the three classical chamber movements off the main thread so
    // startup stays instantaneous and each movement fades in cleanly once ready.
    let (tx, rx) = mpsc::channel();
    if let Ok(mut guard) = loader.rx.lock() {
        *guard = Some(rx);
    }
    let _ = std::thread::Builder::new()
        .name("alife-soundtrack-synth".to_string())
        .spawn(move || {
            for mood in SoundtrackMood::ALL {
                let pcm = classical_soundtrack::synthesize_movement(mood);
                if tx.send((mood, pcm)).is_err() {
                    break;
                }
            }
        });
}

fn poll_soundtrack_tracks(
    mut commands: Commands,
    loader: Res<SoundtrackLoader>,
    mut sounds: ResMut<Assets<ProceduralSound>>,
    atomics: Res<AudioMixAtomics>,
) {
    let mut ready = Vec::new();
    let mut disconnected = false;
    if let Ok(mut guard) = loader.rx.lock() {
        if let Some(rx) = guard.as_ref() {
            loop {
                match rx.try_recv() {
                    Ok(item) => ready.push(item),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected {
            *guard = None;
        }
    }
    for (mood, samples) in ready {
        let handle = sounds.add(ProceduralSound {
            samples,
            sample_rate: SOUNDTRACK_SAMPLE_RATE_HZ,
            channels: CHANNELS,
            looping: true,
            atomics: atomics.clone(),
        });
        commands.spawn((
            AudioBus::Music,
            SoundtrackTrack { mood, blend: 0.0 },
            AudioPlayer(handle),
            PlaybackSettings::LOOP.with_volume(Volume::Linear(0.0)),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_audio_buses(
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    atomics: Res<AudioMixAtomics>,
    windows: Query<&Window, With<PrimaryWindow>>,
    time: Option<Res<Time<bevy::time::Real>>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<
        bevy::ecs::system::NonSend<super::ProductionGpuBrainRuntimeResource>,
    >,
    #[cfg(feature = "gpu-runtime")] committed_climate: Option<
        Res<crate::bevy_shell::LastCommittedIslandClimate>,
    >,
    mut global_volume: Option<ResMut<GlobalVolume>>,
    mut sinks: Query<(&AudioBus, Option<&mut SoundtrackTrack>, &mut AudioSink)>,
) {
    let audio = settings
        .as_deref()
        .map(|s| s.live_preview().audio.clone())
        .unwrap_or_default();
    atomics.apply_settings(&audio);

    let focused = windows.iter().next().is_none_or(|w| w.focused);
    if let Some(ref mut global) = global_volume {
        // Master gain and focus-loss muting are applied per bus in `effective_bus_gain`
        // and in the island spatial mixer so neither attenuator doubles master attenuation.
        global.volume = Volume::Linear(1.0);
    }

    #[cfg(feature = "gpu-runtime")]
    let climate = runtime
        .as_deref()
        .and_then(|r| r.runtime.world().island_climate())
        .or_else(|| committed_climate.as_deref().and_then(|c| c.0));
    #[cfg(not(feature = "gpu-runtime"))]
    let climate = None;
    let active_mood = SoundtrackMood::from_climate(climate);
    let dt = time.as_deref().map_or(0.016, |t| t.delta_secs()).min(0.25);
    let fade_alpha = 1.0 - (-0.45 * dt).exp();

    for (bus, soundtrack, mut sink) in &mut sinks {
        let base_gain = effective_bus_gain(&audio, *bus, focused);
        let gain = if let Some(mut track) = soundtrack {
            let target = if track.mood == active_mood { 1.0 } else { 0.0 };
            track.blend += (target - track.blend) * fade_alpha;
            if track.blend < 0.0005 && target == 0.0 {
                track.blend = 0.0;
            }
            base_gain * track.blend
        } else {
            base_gain
        };
        sink.set_volume(Volume::Linear(gain));
    }
}

pub(crate) fn dispatch_audio_events(
    mut commands: Commands,
    dry_run: Res<AudioDryRun>,
    mut queue: ResMut<AudioEventQueue>,
    mut sounds: Option<ResMut<Assets<ProceduralSound>>>,
    atomics: Res<AudioMixAtomics>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    if queue.pending.is_empty() {
        return;
    }
    let cues: Vec<AudioCue> = queue.pending.drain(..).collect();
    if dry_run.0 {
        return;
    }
    let Some(sounds) = sounds.as_mut() else {
        return;
    };
    let audio = settings
        .as_deref()
        .map(|s| s.live_preview().audio.clone())
        .unwrap_or_default();
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    for cue in cues {
        let bus = cue.bus();
        let gain = effective_bus_gain(&audio, bus, focused);
        if gain <= 0.0005 {
            continue;
        }
        let handle = sounds.add(ProceduralSound {
            samples: synthesize_cue(cue, audio.spatial_audio),
            sample_rate: SAMPLE_RATE_HZ,
            channels: CHANNELS,
            looping: false,
            atomics: atomics.clone(),
        });
        commands.spawn((
            bus,
            AudioPlayer(handle),
            PlaybackSettings::DESPAWN.with_volume(Volume::Linear(gain)),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_bus_gain_respects_bus_volume_mutes_and_focus_loss() {
        let mut audio = AudioSettings {
            master_volume: 50,
            sfx_volume: 80,
            ..AudioSettings::default()
        };
        let active = effective_bus_gain(&audio, AudioBus::Sfx, true);
        assert!((active - 0.5 * 0.8 * 0.72).abs() < 1e-5);

        audio.mute_when_unfocused = true;
        assert_eq!(effective_bus_gain(&audio, AudioBus::Sfx, false), 0.0);

        audio.mute_when_unfocused = false;
        assert!((effective_bus_gain(&audio, AudioBus::Sfx, false) - active).abs() < 1e-5);

        audio.sfx_muted = true;
        assert_eq!(effective_bus_gain(&audio, AudioBus::Sfx, true), 0.0);

        audio.sfx_muted = false;
        audio.master_muted = true;
        assert_eq!(effective_bus_gain(&audio, AudioBus::Music, true), 0.0);
    }

    #[test]
    fn live_mono_and_dynamic_range_compression_work_per_frame() {
        let (l, r) = process_sample_pair(0.8, -0.2, true, 0);
        assert!((l - 0.3).abs() < 1e-5);
        assert!((r - 0.3).abs() < 1e-5);

        let (wide_quiet, _) = process_sample_pair(0.15, 0.15, false, 0);
        let (night_quiet, _) = process_sample_pair(0.15, 0.15, false, 2);
        assert!(night_quiet > wide_quiet);

        let (wide_loud, _) = process_sample_pair(0.95, 0.95, false, 0);
        let (night_loud, _) = process_sample_pair(0.95, 0.95, false, 2);
        assert!(night_loud < wide_loud);
    }

    #[test]
    fn all_synthesized_buffers_are_finite_stereo_and_bounded() {
        let cues = [
            AudioCue::UiClick,
            AudioCue::UiNavigate,
            AudioCue::UiConfirm,
            AudioCue::UiBack,
            AudioCue::UiToggle,
            AudioCue::CareFood,
            AudioCue::CarePet,
            AudioCue::CareToy,
            AudioCue::CarePraise,
            AudioCue::CareScold,
            AudioCue::CareSlap,
            AudioCue::CreatureVoice {
                pitch_hz: 440,
                pan_tenths: -6,
            },
            AudioCue::PhotoShutter,
            AudioCue::SaveChime,
            AudioCue::TestTone,
        ];
        for buf in [synthesize_ambient_loop(), synthesize_music_loop()]
            .into_iter()
            .chain(cues.into_iter().map(|c| synthesize_cue(c, true)))
        {
            assert!(!buf.is_empty());
            assert_eq!(buf.len() % 2, 0);
            for &s in buf.iter() {
                assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
            }
        }
    }
}
