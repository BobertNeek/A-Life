//! Procedural in-memory stereo audio mixer and bus controller for A-Life.
use super::classical_soundtrack::{self, SoundtrackMood, SOUNDTRACK_SAMPLE_RATE_HZ};
use crate::player_settings::{AudioSettings, DynamicRangeMode};
use bevy::{
    asset::{Asset, Assets},
    audio::{AddAudioSource, AudioPlayer, AudioSink, Decodable, GlobalVolume, PlaybackSettings, Source, Volume},
    ecs::prelude::{Commands, Component, Query, Res, ResMut, Resource, With},
    prelude::{App, IntoScheduleConfigs, Startup, Time, TypePath, Update},
    window::{PrimaryWindow, Window},
};
use std::f32::consts::TAU;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::Duration;

const SAMPLE_RATE_HZ: u32 = 44_100;
const CHANNELS: u16 = 2;
const MAX_QUEUED_AUDIO_CUES: usize = 32;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AudioBus {
    Ambient,
    Music,
    Sfx,
    #[cfg(feature = "gpu-runtime")]
    Voice,
    Ui,
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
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
    PhotoShutter,
    SaveChime,
    TestTone,
}

impl AudioCue {
    #[cfg(feature = "gpu-runtime")]
    pub(super) const fn is_care(self) -> bool {
        matches!(
            self,
            Self::CareFood | Self::CarePet | Self::CareToy | Self::CarePraise | Self::CareScold | Self::CareSlap
        )
    }

    pub(crate) const fn bus(self) -> AudioBus {
        match self {
            Self::UiClick | Self::UiNavigate | Self::UiConfirm | Self::UiBack | Self::UiToggle => AudioBus::Ui,
            _ => AudioBus::Sfx,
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
            dynamic_range_mode: Arc::new(AtomicU8::new(encode_dynamic_range(DynamicRangeMode::Standard))),
        }
    }
}
impl AudioMixAtomics {
    pub(crate) fn apply_settings(&self, audio: &AudioSettings) {
        self.mono.store(audio.mono_audio, Ordering::Relaxed);
        self.dynamic_range_mode.store(encode_dynamic_range(audio.dynamic_range), Ordering::Relaxed);
    }
}

pub(crate) const fn encode_dynamic_range(mode: DynamicRangeMode) -> u8 {
    match mode {
        DynamicRangeMode::Wide => 0,
        DynamicRangeMode::Standard => 1,
        DynamicRangeMode::NightMode => 2,
    }
}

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
    let abs = sample.abs();
    match mode {
        0 => sample.clamp(-0.98, 0.98),
        2 => (sample.signum() * (abs * 1.55) / (1.0 + abs * 1.25)).clamp(-0.72, 0.72),
        _ => if abs <= 0.65 { sample } else { sample.signum() * (0.65 + (abs - 0.65) / (1.0 + (abs - 0.65) * 1.5)) }
            .clamp(-0.92, 0.92),
    }
}

// Rodio samples sink volume every 5 ms. At 44.1 kHz that is an odd number
// of interleaved samples, so a fade can change gain halfway through a frame.
// Share the bus gain with the decoder and apply it once to both channels.
#[derive(Component, Clone)]
pub(crate) struct ProceduralGain(Arc<AtomicU32>);

impl ProceduralGain {
    fn new(gain: f32) -> Self {
        Self(Arc::new(AtomicU32::new(gain.to_bits())))
    }

    fn set(&self, gain: f32) {
        self.0.store(gain.to_bits(), Ordering::Relaxed);
    }

    pub(super) fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

#[derive(Asset, TypePath, Clone)]
pub(crate) struct ProceduralSound {
    pub samples: Arc<[f32]>,
    pub sample_rate: u32,
    pub channels: u16,
    pub looping: bool,
    pub atomics: AudioMixAtomics,
    gain: ProceduralGain,
}

impl Decodable for ProceduralSound {
    type Decoder = ProceduralSource;
    fn decoder(&self) -> Self::Decoder {
        ProceduralSource {
            samples: self.samples.clone(),
            index: 0,
            sample_rate: self.sample_rate,
            channels: self.channels,
            looping: self.looping,
            atomics: self.atomics.clone(),
            gain: self.gain.clone(),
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
    gain: ProceduralGain,
    pending_right: Option<f32>,
}

impl Iterator for ProceduralSource {
    type Item = f32;
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(r) = self.pending_right.take() {
            return Some(r);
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
        let (rl, rr) = (self.samples[self.index], self.samples[self.index + 1]);
        self.index += 2;
        let (ol, or) = process_sample_pair(
            rl,
            rr,
            self.atomics.mono.load(Ordering::Relaxed),
            self.atomics.dynamic_range_mode.load(Ordering::Relaxed),
        );
        let gain = self.gain.get();
        self.pending_right = Some(or * gain);
        Some(ol * gain)
    }
}

impl Source for ProceduralSource {
    fn current_span_len(&self) -> Option<usize> {
        (!self.looping)
            .then(|| self.samples.len().saturating_sub(self.index) + usize::from(self.pending_right.is_some()))
    }
    fn channels(&self) -> std::num::NonZeroU16 {
        std::num::NonZeroU16::new(self.channels).expect("nonzero channel count")
    }
    fn sample_rate(&self) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(self.sample_rate).expect("nonzero sample rate")
    }
    fn total_duration(&self) -> Option<Duration> {
        (!self.looping && self.sample_rate > 0 && self.channels > 0).then(|| {
            Duration::from_secs_f64(
                (self.samples.len() / usize::from(self.channels)) as f64 / f64::from(self.sample_rate),
            )
        })
    }
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn dynamic_range_gain(mode: DynamicRangeMode, raw_gain: f32) -> f32 {
    if !raw_gain.is_finite() || raw_gain <= 0.0 {
        return 0.0;
    }
    shape_dynamic_range(raw_gain.clamp(0.0, 1.0), encode_dynamic_range(mode)).clamp(0.0, 1.0)
}

pub(crate) fn bus_linear_multiplier(audio: &AudioSettings, bus: AudioBus, window_focused: bool) -> f32 {
    if audio.master_muted || (!window_focused && audio.mute_when_unfocused) {
        return 0.0;
    }
    let (bus_vol, bus_muted) = match bus {
        AudioBus::Ambient => (audio.ambient_volume, audio.ambient_muted),
        AudioBus::Music => (audio.music_volume, audio.music_muted),
        AudioBus::Sfx => (audio.sfx_volume, audio.sfx_muted),
        #[cfg(feature = "gpu-runtime")]
        AudioBus::Voice => (audio.voice_volume, audio.voice_muted),
        AudioBus::Ui => (audio.ui_volume, audio.ui_muted),
    };
    if bus_muted {
        return 0.0;
    }
    ((f32::from(audio.master_volume.min(100)) / 100.0) * (f32::from(bus_vol.min(100)) / 100.0)).clamp(0.0, 1.0)
}

pub(crate) fn effective_bus_gain(audio: &AudioSettings, bus: AudioBus, window_focused: bool) -> f32 {
    let headroom = match bus {
        AudioBus::Ambient => 0.32,
        AudioBus::Music => 0.35,
        _ => 0.72,
    };
    (bus_linear_multiplier(audio, bus, window_focused) * headroom).clamp(0.0, 1.0)
}

type ToneSeg = (f32, f32, f32, f32, f32, f32, f32);

fn render_segments(total_sec: f32, segments: &[ToneSeg]) -> Arc<[f32]> {
    let sr = SAMPLE_RATE_HZ as f32;
    let frames = ((total_sec * sr).round() as usize).max(1);
    let mut out = vec![0.0_f32; frames * 2];
    for &(start_sec, dur_sec, f0, f1, amp, harmonic, pan) in segments {
        let start = ((start_sec * sr).round() as usize).min(frames);
        let end = (start + ((dur_sec * sr).round() as usize).max(1)).min(frames);
        let actual_len = end.saturating_sub(start).max(1) as f32;
        let pan = pan.clamp(-1.0, 1.0);
        let (gl, gr, mut phase) = (((1.0 - pan) * 0.5).sqrt(), ((1.0 + pan) * 0.5).sqrt(), 0.0_f32);
        for i in start..end {
            let local = (i - start) as f32 / actual_len;
            phase = (phase + TAU * (f0 + (f1 - f0) * local) / sr) % TAU;
            let env =
                ((local / 0.12).min(1.0) * ((1.0 - local) / 0.45).clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2).sin();
            let raw = (phase.sin() + harmonic * (phase * 2.0).sin()) * amp * env;
            out[i * 2] = (out[i * 2] + raw * gl).clamp(-1.0, 1.0);
            out[i * 2 + 1] = (out[i * 2 + 1] + raw * gr).clamp(-1.0, 1.0);
        }
    }
    Arc::from(out)
}

fn synthesize_ambient_loop() -> Arc<[f32]> {
    let (sr, frames) = (SAMPLE_RATE_HZ as f32, 4 * SAMPLE_RATE_HZ as usize);
    let mut out = Vec::with_capacity(frames * 2);
    let (mut rng, mut lp_l, mut lp_r) = (0x9E37_79B9_7F4A_7C15_u64, 0.0_f32, 0.0_f32);
    let mut next_n = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((rng >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    for i in 0..frames {
        let t = i as f32 / sr;
        let swell = 0.55 + 0.45 * (TAU * 0.25 * t).sin();
        lp_l = lp_l * 0.992 + next_n() * 0.008;
        lp_r = lp_r * 0.992 + next_n() * 0.008;
        let hum = (TAU * 110.0 * t).sin() * 0.025;
        out.extend_from_slice(&[
            (lp_l * 0.35 * swell + hum).clamp(-1.0, 1.0),
            (lp_r * 0.35 * swell + hum).clamp(-1.0, 1.0),
        ]);
    }
    Arc::from(out)
}

#[rustfmt::skip]
pub(crate) fn synthesize_cue(cue: AudioCue, spatial_enabled: bool) -> Arc<[f32]> {
    let sp = |pan: f32| if spatial_enabled { pan } else { 0.0 };
    match cue {
        AudioCue::UiClick => render_segments(0.06, &[(0.0, 0.055, 680.0, 820.0, 0.28, 0.1, 0.0)]),
        AudioCue::UiNavigate => render_segments(0.045, &[(0.0, 0.04, 480.0, 540.0, 0.20, 0.05, 0.0)]),
        AudioCue::UiConfirm => render_segments(0.16, &[(0.0, 0.08, 523.25, 523.25, 0.26, 0.15, -0.1), (0.06, 0.09, 659.25, 659.25, 0.28, 0.15, 0.1)]),
        AudioCue::UiBack => render_segments(0.12, &[(0.0, 0.11, 493.88, 392.0, 0.24, 0.08, 0.0)]),
        AudioCue::UiToggle => render_segments(0.08, &[(0.0, 0.075, 587.33, 783.99, 0.24, 0.12, 0.0)]),
        AudioCue::CareFood => render_segments(0.18, &[(0.0, 0.08, 392.0, 440.0, 0.28, 0.2, sp(-0.15)), (0.07, 0.10, 523.25, 587.33, 0.26, 0.15, sp(0.15))]),
        AudioCue::CarePet => render_segments(0.22, &[(0.0, 0.21, 329.63, 440.0, 0.25, 0.18, sp(0.0))]),
        AudioCue::CareToy => render_segments(0.22, &[(0.0, 0.09, 587.33, 880.0, 0.28, 0.22, sp(-0.2)), (0.09, 0.11, 783.99, 1046.5, 0.25, 0.2, sp(0.2))]),
        AudioCue::CarePraise => render_segments(0.26, &[(0.0, 0.10, 523.25, 523.25, 0.28, 0.15, 0.0), (0.08, 0.10, 659.25, 659.25, 0.28, 0.15, 0.0), (0.16, 0.10, 783.99, 783.99, 0.28, 0.15, 0.0)]),
        AudioCue::CareScold => render_segments(0.18, &[(0.0, 0.17, 246.94, 174.61, 0.30, 0.30, 0.0)]),
        AudioCue::CareSlap => render_segments(0.12, &[(0.0, 0.11, 310.0, 130.0, 0.34, 0.35, 0.0)]),
        AudioCue::PhotoShutter => render_segments(0.10, &[(0.0, 0.035, 1120.0, 620.0, 0.30, 0.25, 0.0), (0.04, 0.045, 840.0, 420.0, 0.24, 0.2, 0.0)]),
        AudioCue::SaveChime | AudioCue::TestTone => render_segments(0.42, &[
            (0.0, 0.14, 523.25, 523.25, 0.32, 0.18, sp(-0.35)), (0.13, 0.14, 659.25, 659.25, 0.32, 0.18, 0.0), (0.26, 0.16, 783.99, 783.99, 0.34, 0.18, sp(0.35)),
        ]),
    }
}

#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct SoundtrackTrack {
    mood: SoundtrackMood,
    blend: f32,
}

type SoundtrackSamples = (SoundtrackMood, Arc<[f32]>);

#[derive(Resource, Default)]
struct SoundtrackLoader {
    rx: Mutex<Option<mpsc::Receiver<SoundtrackSamples>>>,
}

pub(crate) fn install(app: &mut App, dry_run: bool) {
    let dry_run = dry_run || !app.is_plugin_added::<bevy::audio::AudioPlugin>();
    app.init_resource::<AudioEventQueue>()
        .init_resource::<AudioMixAtomics>()
        .init_resource::<SoundtrackLoader>()
        .insert_resource(AudioDryRun(dry_run));
    if !dry_run {
        app.add_audio_source::<ProceduralSound>();
        install_loops(app);
    }
    app.add_systems(
        Update,
        (sync_audio_buses, dispatch_audio_events.after(super::ux_input::handle_fvr05_production_ux_input)),
    );
}

pub(super) fn install_loops(app: &mut App) {
    app.add_systems(Startup, spawn_ambient_and_music_loops).add_systems(Update, poll_soundtrack_tracks);
}

fn spawn_ambient_and_music_loops(
    mut commands: Commands,
    mut sounds: ResMut<Assets<ProceduralSound>>,
    atomics: Res<AudioMixAtomics>,
    loader: Res<SoundtrackLoader>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let default_audio = AudioSettings::default();
    let audio = settings.as_deref().map_or(&default_audio, |s| &s.live_preview().audio);
    atomics.apply_settings(audio);
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let gain = ProceduralGain::new(effective_bus_gain(audio, AudioBus::Ambient, focused));
    let ambient = sounds.add(ProceduralSound {
        gain: gain.clone(),
        samples: synthesize_ambient_loop(),
        sample_rate: SAMPLE_RATE_HZ,
        channels: CHANNELS,
        looping: true,
        atomics: atomics.clone(),
    });
    commands.spawn((
        AudioBus::Ambient,
        AudioPlayer(ambient),
        // The decoder rewinds the existing Arc and reads the live mix on every
        // pass. Rodio's repeat_infinite would buffer an already infinite stream.
        gain,
        PlaybackSettings::ONCE,
    ));
    let (tx, rx) = mpsc::channel();
    if let Ok(mut g) = loader.rx.lock() {
        *g = Some(rx);
    }
    let _ = std::thread::Builder::new().name("alife-soundtrack-synth".into()).spawn(move || {
        for mood in SoundtrackMood::ALL {
            if tx.send((mood, classical_soundtrack::synthesize_movement(mood))).is_err() {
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
    let Ok(mut guard) = loader.rx.lock() else { return };
    let Some(rx) = guard.as_ref() else { return };
    let mut disconnected = false;
    loop {
        match rx.try_recv() {
            Ok((mood, samples)) => {
                let gain = ProceduralGain::new(0.0);
                let handle = sounds.add(ProceduralSound {
                    gain: gain.clone(),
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
                    gain,
                    PlaybackSettings::ONCE,
                ));
            }
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                disconnected = true;
                break;
            }
        }
    }
    if disconnected {
        *guard = None;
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
    #[cfg(feature = "gpu-runtime")] committed_climate: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    mut global_volume: Option<ResMut<GlobalVolume>>,
    mut sinks: Query<(&AudioBus, Option<&mut SoundtrackTrack>, &ProceduralGain), With<AudioSink>>,
) {
    let default_audio = AudioSettings::default();
    let audio = settings.as_deref().map_or(&default_audio, |s| &s.live_preview().audio);
    atomics.apply_settings(audio);
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    if let Some(ref mut g) = global_volume {
        g.volume = Volume::Linear(1.0);
    }
    #[cfg(feature = "gpu-runtime")]
    let climate = runtime
        .as_deref()
        .and_then(|r| r.runtime.world().island_climate())
        .or_else(|| committed_climate.as_deref().and_then(|c| c.0));
    #[cfg(not(feature = "gpu-runtime"))]
    let climate = None;
    let active_mood = SoundtrackMood::from_climate(climate);
    let fade = 1.0 - (-0.45 * time.as_deref().map_or(0.016, |t| t.delta_secs()).min(0.25)).exp();
    for (bus, soundtrack, level) in &mut sinks {
        let base = effective_bus_gain(audio, *bus, focused);
        let gain = if let Some(mut track) = soundtrack {
            let target = if track.mood == active_mood { 1.0 } else { 0.0 };
            track.blend += (target - track.blend) * fade;
            if track.blend < 0.0005 && target == 0.0 {
                track.blend = 0.0;
            }
            base * track.blend
        } else {
            base
        };
        level.set(gain);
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
    if dry_run.0 {
        queue.pending.clear();
        return;
    }
    let Some(sounds) = sounds.as_mut() else {
        queue.pending.clear();
        return;
    };
    let default_audio = AudioSettings::default();
    let audio = settings.as_deref().map_or(&default_audio, |s| &s.live_preview().audio);
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    for cue in queue.pending.drain(..) {
        let bus = cue.bus();
        let gain = effective_bus_gain(audio, bus, focused);
        if gain <= 0.0005 {
            continue;
        }
        let gain = ProceduralGain::new(gain);
        let handle = sounds.add(ProceduralSound {
            gain: gain.clone(),
            samples: synthesize_cue(cue, audio.spatial_audio),
            sample_rate: SAMPLE_RATE_HZ,
            channels: CHANNELS,
            looping: false,
            atomics: atomics.clone(),
        });
        commands.spawn((cue, bus, AudioPlayer(handle), gain, PlaybackSettings::DESPAWN));
    }
}

#[test]
fn gain_changes_only_between_stereo_frames() {
    let gain = ProceduralGain::new(0.5);
    let sound = ProceduralSound {
        samples: Arc::from([0.5, 0.25, 0.5, 0.25]),
        sample_rate: SAMPLE_RATE_HZ,
        channels: CHANNELS,
        looping: false,
        atomics: AudioMixAtomics::default(),
        gain: gain.clone(),
    };
    let mut source = sound.decoder();
    assert_eq!(source.next(), Some(0.25));
    gain.set(0.25);
    assert_eq!(source.next(), Some(0.125));
    assert_eq!(source.next(), Some(0.125));
    assert_eq!(source.next(), Some(0.0625));
    assert_eq!(source.next(), None);
}

#[cfg(test)]
#[test]
fn bus_gains_dynamic_range_and_synthesized_cues_work() {
    let mut audio = AudioSettings { master_volume: 50, sfx_volume: 80, ..AudioSettings::default() };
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
    let (l, r) = process_sample_pair(0.8, -0.2, true, 0);
    assert!((l - 0.3).abs() < 1e-5 && (r - 0.3).abs() < 1e-5);
    assert!(process_sample_pair(0.15, 0.15, false, 2).0 > process_sample_pair(0.15, 0.15, false, 0).0);
    assert!(process_sample_pair(0.95, 0.95, false, 2).0 < process_sample_pair(0.95, 0.95, false, 0).0);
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
        AudioCue::PhotoShutter,
        AudioCue::SaveChime,
        AudioCue::TestTone,
    ];
    for buf in [synthesize_ambient_loop(), classical_soundtrack::synthesize_movement(SoundtrackMood::Day)]
        .into_iter()
        .chain(cues.into_iter().map(|c| synthesize_cue(c, true)))
    {
        assert!(!buf.is_empty() && buf.len() % 2 == 0 && buf.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }
}
