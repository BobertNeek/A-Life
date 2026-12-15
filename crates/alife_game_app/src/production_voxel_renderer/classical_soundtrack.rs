//! Procedural cute classical chamber soundtrack for A-Life.
//!
//! Synthesizes three seamlessly looping stereo 44.1 kHz chamber movements:
//! - `Day`: "Meadow Minuet" — bright G-major 3/4 pastoral waltz (flute, harp,
//!   pizzicato strings & cello, celesta ornaments, warm chamber strings).
//! - `Night`: "Hearthlight Lullaby" — tender F-major 3/4 lullaby (concert harp,
//!   celesta music-box, hushed flute, velvet string bed).
//! - `Rain`: "Sunshower Gavotte" — cozy D-major 4/4 impressionist miniature
//!   (staccato raindrop celesta & harp over warm maj7/m7 chamber strings).
//!
//! All synthesis is deterministic, zero-dependency, and circularly reverb-wrapped
//! so every movement loops without clicks or truncated tails.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

pub(crate) const SOUNDTRACK_SAMPLE_RATE_HZ: u32 = 44_100;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SoundtrackMood {
    Day,
    Night,
    Rain,
}

impl SoundtrackMood {
    pub(crate) const ALL: [Self; 3] = [Self::Day, Self::Night, Self::Rain];

    pub(crate) fn from_climate(climate: Option<alife_world::IslandClimate>) -> Self {
        let Some(climate) = climate else {
            return Self::Day;
        };
        if climate.weather == alife_world::IslandWeather::Rain {
            return Self::Rain;
        }
        match climate.phase() {
            alife_world::DayPhase::Dusk | alife_world::DayPhase::Night => Self::Night,
            alife_world::DayPhase::Dawn | alife_world::DayPhase::Day => Self::Day,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Instrument {
    Harp,
    CelloPizz,
    StringsPizz,
    Flute,
    Celesta,
    StringsLegato,
}

#[derive(Clone, Copy, Debug)]
struct NoteEvent {
    instrument: Instrument,
    start_beat: f32,
    dur_beats: f32,
    midi: u8,
    velocity: f32,
}

// MIDI pitch constants for readable, verified diatonic scoring.
#[allow(dead_code)]
mod pitch {
    pub const D2: u8 = 38;
    pub const E2: u8 = 40;
    pub const F2: u8 = 41;
    pub const FS2: u8 = 42;
    pub const G2: u8 = 43;
    pub const A2: u8 = 45;
    pub const BB2: u8 = 46;
    pub const B2: u8 = 47;

    pub const C3: u8 = 48;
    pub const CS3: u8 = 49;
    pub const D3: u8 = 50;
    pub const E3: u8 = 52;
    pub const F3: u8 = 53;
    pub const FS3: u8 = 54;
    pub const G3: u8 = 55;
    pub const A3: u8 = 57;
    pub const BB3: u8 = 58;
    pub const B3: u8 = 59;

    pub const C4: u8 = 60;
    pub const CS4: u8 = 61;
    pub const D4: u8 = 62;
    pub const E4: u8 = 64;
    pub const F4: u8 = 65;
    pub const FS4: u8 = 66;
    pub const G4: u8 = 67;
    pub const A4: u8 = 69;
    pub const BB4: u8 = 70;
    pub const B4: u8 = 71;

    pub const C5: u8 = 72;
    pub const CS5: u8 = 73;
    pub const D5: u8 = 74;
    pub const E5: u8 = 76;
    pub const F5: u8 = 77;
    pub const FS5: u8 = 78;
    pub const G5: u8 = 79;
    pub const A5: u8 = 81;
    pub const BB5: u8 = 82;
    pub const B5: u8 = 83;

    pub const C6: u8 = 84;
    pub const CS6: u8 = 85;
    pub const D6: u8 = 86;
    pub const E6: u8 = 88;
    pub const F6: u8 = 89;
    pub const FS6: u8 = 90;
    pub const G6: u8 = 91;
    pub const A6: u8 = 93;
    pub const B6: u8 = 95;
}

#[inline]
fn midi_to_hz(midi: u8) -> f32 {
    440.0 * 2.0_f32.powf((f32::from(midi) - 69.0) / 12.0)
}

#[inline]
fn next_noise(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 40) as u32;
    (bits as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0
}

#[inline]
fn equal_power_pan(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * 0.25 * PI;
    (angle.cos(), angle.sin())
}

/// Synthesize one seamlessly looping stereo 44.1 kHz classical chamber movement.
pub(crate) fn synthesize_movement(mood: SoundtrackMood) -> Arc<[f32]> {
    let (bpm, total_beats, notes, seed, wet_mix) = match mood {
        SoundtrackMood::Day => (
            120.0_f32,
            96.0_f32,
            score_meadow_minuet(),
            0xA11F_0001_u64,
            0.24,
        ),
        SoundtrackMood::Night => (
            90.0_f32,
            72.0_f32,
            score_hearthlight_lullaby(),
            0xA11F_0002_u64,
            0.30,
        ),
        SoundtrackMood::Rain => (
            90.0_f32,
            64.0_f32,
            score_sunshower_gavotte(),
            0xA11F_0003_u64,
            0.28,
        ),
    };
    render_score(bpm, total_beats, &notes, seed, wet_mix)
}

fn render_score(
    bpm: f32,
    total_beats: f32,
    notes: &[NoteEvent],
    seed: u64,
    wet_mix: f32,
) -> Arc<[f32]> {
    let sr = SOUNDTRACK_SAMPLE_RATE_HZ as f32;
    let sec_per_beat = 60.0 / bpm;
    let total_frames = ((total_beats * sec_per_beat * sr).round() as usize).max(1);
    let mut left = vec![0.0_f32; total_frames];
    let mut right = vec![0.0_f32; total_frames];

    for (idx, &note) in notes.iter().enumerate() {
        let note_seed = seed
            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(u64::from(note.midi) * 131);
        let start_sec = note.start_beat * sec_per_beat;
        let dur_sec = (note.dur_beats * sec_per_beat).max(0.04);
        let start_frame = ((start_sec * sr).round() as usize) % total_frames;
        let freq = midi_to_hz(note.midi);

        match note.instrument {
            Instrument::Harp => {
                let pan = ((f32::from(note.midi) - 62.0) / 26.0).clamp(-0.42, 0.42);
                render_plucked(
                    &mut left,
                    &mut right,
                    start_frame,
                    freq,
                    dur_sec.max(1.35),
                    note.velocity * 0.21,
                    pan,
                    0.9966,
                    0.50,
                    0.22,
                    note_seed,
                );
            }
            Instrument::CelloPizz => {
                render_plucked(
                    &mut left,
                    &mut right,
                    start_frame,
                    freq,
                    dur_sec.max(0.55),
                    note.velocity * 0.28,
                    0.22,
                    0.9915,
                    0.36,
                    0.46,
                    note_seed,
                );
            }
            Instrument::StringsPizz => {
                render_plucked(
                    &mut left,
                    &mut right,
                    start_frame,
                    freq,
                    dur_sec.max(0.32),
                    note.velocity * 0.16,
                    -0.25,
                    0.9865,
                    0.44,
                    0.30,
                    note_seed,
                );
            }
            Instrument::Flute => {
                render_flute(
                    &mut left,
                    &mut right,
                    start_frame,
                    freq,
                    dur_sec,
                    note.velocity * 0.24,
                    -0.10,
                    note_seed,
                );
            }
            Instrument::Celesta => {
                let pan = (0.24 + (f32::from(note.midi) - 76.0) * 0.014).clamp(-0.10, 0.48);
                render_celesta(
                    &mut left,
                    &mut right,
                    start_frame,
                    freq,
                    dur_sec.max(1.15),
                    note.velocity * 0.17,
                    pan,
                );
            }
            Instrument::StringsLegato => {
                render_strings_legato(
                    &mut left,
                    &mut right,
                    start_frame,
                    freq,
                    dur_sec,
                    note.velocity * 0.14,
                    note_seed,
                );
            }
        }
    }

    apply_circular_chamber_reverb(&mut left, &mut right, wet_mix);
    master_and_interleave(&left, &right)
}

/// Fractional-delay Karplus-Strong plucked string blended with warm wooden body resonance.
#[allow(clippy::too_many_arguments)]
fn render_plucked(
    left: &mut [f32],
    right: &mut [f32],
    start_frame: usize,
    freq: f32,
    dur_sec: f32,
    amp: f32,
    pan: f32,
    base_decay: f32,
    brightness: f32,
    body_blend: f32,
    mut rng: u64,
) {
    let sr = SOUNDTRACK_SAMPLE_RATE_HZ as f32;
    let total_frames = left.len();
    let sample_count = ((dur_sec * sr).round() as usize).min(total_frames);
    if sample_count == 0 || freq < 30.0 {
        return;
    }

    // Exact fractional period keeps upper harp and pizzicato notes squarely in tune.
    let exact_period = (sr / freq).max(4.0);
    let int_period = exact_period.floor() as usize;
    let frac = exact_period - int_period as f32;
    let buf_len = int_period + 2;
    let mut ring = vec![0.0_f32; buf_len];

    // Warm finger-pluck burst: soft low-passed noise shaped with a smooth cosine arch.
    let mut smooth = 0.0_f32;
    let lp = (0.14 + 0.24 * brightness).clamp(0.10, 0.42);
    for (i, slot) in ring.iter_mut().enumerate().take(int_period) {
        let u = i as f32 / int_period as f32;
        let noise = next_noise(&mut rng);
        smooth += lp * (noise - smooth);
        let arch = (PI * u).sin();
        let pluck_tone = (TAU * u).sin() * 0.35 + (TAU * 2.0 * u).sin() * 0.12;
        *slot = (smooth * 0.78 + pluck_tone) * (0.45 + 0.55 * arch);
    }
    // Remove DC offset from the initial pluck excitation.
    let mean = ring[..int_period].iter().sum::<f32>() / int_period as f32;
    for slot in &mut ring[..int_period] {
        *slot -= mean;
    }

    // Higher strings decay naturally faster than low strings.
    let freq_ratio = (freq / 261.63).clamp(0.35, 4.0);
    let decay = (base_decay - 0.0014 * (freq_ratio - 1.0).max(0.0)).clamp(0.975, 0.9985);
    let (gain_l, gain_r) = equal_power_pan(pan);

    let attack_samples = (0.003 * sr).max(1.0);
    let release_samples = (0.090 * sr).min(sample_count as f32 * 0.35).max(1.0);
    let body_decay_rate = if body_blend > 0.35 { 6.2 } else { 3.2 };

    let mut write_idx = 0_usize;
    let mut prev_filt = 0.0_f32;
    let mut phase = 0.0_f32;
    let dphase = TAU * freq / sr;

    for i in 0..sample_count {
        let read_a = (write_idx + buf_len - int_period) % buf_len;
        let read_b = (read_a + buf_len - 1) % buf_len;
        let delayed = ring[read_a] * (1.0 - frac) + ring[read_b] * frac;
        let filtered = (brightness * delayed + (1.0 - brightness) * prev_filt) * decay;
        prev_filt = filtered;
        ring[write_idx] = filtered;
        write_idx = (write_idx + 1) % buf_len;

        let t = i as f32 / sr;
        phase = (phase + dphase) % TAU;
        let body = (phase.sin() + 0.28 * (2.0 * phase).sin()) * (-body_decay_rate * t).exp();

        let att = (i as f32 / attack_samples).min(1.0);
        let rem = (sample_count - 1 - i) as f32;
        let rel = (rem / release_samples).min(1.0);
        let env = att * (rel * PI * 0.5).sin();

        let sample = (filtered * (1.0 - body_blend) + body * body_blend) * amp * env;
        let idx = (start_frame + i) % total_frames;
        left[idx] += sample * gain_l;
        right[idx] += sample * gain_r;
    }
}

/// Expressive wooden chamber flute with breathy onset chiff and delayed vibrato.
#[allow(clippy::too_many_arguments)]
fn render_flute(
    left: &mut [f32],
    right: &mut [f32],
    start_frame: usize,
    freq: f32,
    dur_sec: f32,
    amp: f32,
    pan: f32,
    mut rng: u64,
) {
    let sr = SOUNDTRACK_SAMPLE_RATE_HZ as f32;
    let total_frames = left.len();
    let tail_sec = 0.065;
    let sample_count = (((dur_sec + tail_sec) * sr).round() as usize).min(total_frames);
    if sample_count == 0 {
        return;
    }
    let (gain_l, gain_r) = equal_power_pan(pan);
    let attack_sec = (dur_sec * 0.16).clamp(0.022, 0.055);
    let release_sec = 0.085_f32.min(dur_sec * 0.45 + tail_sec);

    let mut phase = 0.0_f32;
    let mut breath_lp = 0.0_f32;
    let mut breath_hp = 0.0_f32;
    let vib_phase_offset = (next_noise(&mut rng) + 1.0) * PI;

    for i in 0..sample_count {
        let t = i as f32 / sr;
        let att = (t / attack_sec).min(1.0);
        let att_curve = att * att * (3.0 - 2.0 * att);
        let rem_sec = (sample_count - 1 - i) as f32 / sr;
        let rel = (rem_sec / release_sec).min(1.0);
        let rel_curve = (rel * PI * 0.5).sin();
        // Gentle musical breath contour across sustained notes.
        let phrase_swell = 0.88 + 0.12 * (PI * (t / (dur_sec + tail_sec)).min(1.0)).sin();
        let env = att_curve * rel_curve * phrase_swell;

        // Delayed vibrato keeps crisp eighth notes steady while long notes sing warmly.
        let vib_ramp = ((t - 0.16) / 0.24).clamp(0.0, 1.0);
        let vib = 1.0 + 0.0044 * vib_ramp * (TAU * 5.1 * t + vib_phase_offset).sin();
        // Tiny warm pitch settle on note onset.
        let onset_glide = 1.0 - 0.004 * (-55.0 * t).exp();

        phase = (phase + TAU * freq * vib * onset_glide / sr) % TAU;
        let bright = 0.65 + 0.35 * env;
        let tone = phase.sin()
            + (0.21 * bright) * (2.0 * phase).sin()
            + (0.048 * bright) * (3.0 * phase).sin()
            + (0.012 * bright) * (4.0 * phase).sin();

        // Band-limited airy chiff primarily at note attack.
        let raw_noise = next_noise(&mut rng);
        breath_lp += 0.24 * (raw_noise - breath_lp);
        breath_hp += 0.04 * (breath_lp - breath_hp);
        let breath_band = breath_lp - breath_hp;
        let chiff_env = 0.012 + 0.045 * (-28.0 * t).exp();

        let sample = (tone * 0.82 + breath_band * chiff_env) * amp * env;
        let idx = (start_frame + i) % total_frames;
        left[idx] += sample * gain_l;
        right[idx] += sample * gain_r;
    }
}

/// Fairy-tale chamber celesta / music-box bell voice.
fn render_celesta(
    left: &mut [f32],
    right: &mut [f32],
    start_frame: usize,
    freq: f32,
    dur_sec: f32,
    amp: f32,
    pan: f32,
) {
    let sr = SOUNDTRACK_SAMPLE_RATE_HZ as f32;
    let total_frames = left.len();
    let sample_count = ((dur_sec * sr).round() as usize).min(total_frames);
    if sample_count == 0 {
        return;
    }
    let (gain_l, gain_r) = equal_power_pan(pan);
    let release_samples = (0.08 * sr).min(sample_count as f32 * 0.3).max(1.0);
    let decay_scale = (freq / 523.25).clamp(0.65, 2.2);

    for i in 0..sample_count {
        let t = i as f32 / sr;
        let att = (t / 0.0035).min(1.0);
        let rem = (sample_count - 1 - i) as f32;
        let rel = (rem / release_samples).min(1.0);
        let gate = att * (rel * PI * 0.5).sin();

        let p1 = (TAU * freq * t).sin() * (-2.3 * decay_scale * t).exp();
        let p2 = 0.24 * (TAU * 2.0 * freq * t).sin() * (-5.2 * decay_scale * t).exp();
        let p3 = 0.075 * (TAU * 3.002 * freq * t).sin() * (-9.5 * decay_scale * t).exp();
        let p4 = 0.038 * (TAU * 4.005 * freq * t).sin() * (-14.0 * decay_scale * t).exp();
        // Soft felt-mallet warmth thump.
        let mallet = 0.08 * (TAU * 0.5 * freq * t).sin() * (-70.0 * t).exp();

        let sample = (p1 + p2 + p3 + p4 + mallet) * amp * gate;
        let idx = (start_frame + i) % total_frames;
        left[idx] += sample * gain_l;
        right[idx] += sample * gain_r;
    }
}

/// Warm 3-voice chamber string ensemble pad with gentle bow-in and natural stereo width.
fn render_strings_legato(
    left: &mut [f32],
    right: &mut [f32],
    start_frame: usize,
    freq: f32,
    dur_sec: f32,
    amp: f32,
    mut rng: u64,
) {
    let sr = SOUNDTRACK_SAMPLE_RATE_HZ as f32;
    let total_frames = left.len();
    let tail_sec = 0.24;
    let sample_count = (((dur_sec + tail_sec) * sr).round() as usize).min(total_frames);
    if sample_count == 0 {
        return;
    }
    let attack_sec = (dur_sec * 0.28).clamp(0.14, 0.30);
    let release_sec = 0.30_f32.min(dur_sec * 0.40 + tail_sec);

    // Three softly detuned chamber string voices spread lightly across the stereo field.
    let detunes = [0.9976_f32, 1.0_f32, 1.0024_f32];
    let pans = [-0.34_f32, 0.0_f32, 0.34_f32];
    let gains: [(f32, f32); 3] = [
        equal_power_pan(pans[0]),
        equal_power_pan(pans[1]),
        equal_power_pan(pans[2]),
    ];
    let mut phases = [
        (next_noise(&mut rng) + 1.0) * PI,
        (next_noise(&mut rng) + 1.0) * PI,
        (next_noise(&mut rng) + 1.0) * PI,
    ];
    let vib_offsets = [0.0_f32, 2.1_f32, 4.2_f32];
    let voice_scale = amp / 3.0;

    for i in 0..sample_count {
        let t = i as f32 / sr;
        let att = (t / attack_sec).min(1.0);
        let att_curve = att * att * (3.0 - 2.0 * att);
        let rem_sec = (sample_count - 1 - i) as f32 / sr;
        let rel = (rem_sec / release_sec).min(1.0);
        let rel_curve = rel * rel * (3.0 - 2.0 * rel);
        let env = att_curve * rel_curve;

        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        for v in 0..3 {
            let vib = 1.0 + 0.0022 * (TAU * (4.4 + 0.25 * v as f32) * t + vib_offsets[v]).sin();
            phases[v] = (phases[v] + TAU * freq * detunes[v] * vib / sr) % TAU;
            let p = phases[v];
            // Warm wooden bowed harmonics — rich without harsh sawtooth buzz.
            let raw = p.sin()
                + 0.36 * (2.0 * p).sin()
                + 0.14 * (3.0 * p).sin()
                + 0.05 * (4.0 * p).sin()
                + 0.018 * (5.0 * p).sin();
            let s = raw * 0.72 * voice_scale * env;
            sum_l += s * gains[v].0;
            sum_r += s * gains[v].1;
        }
        let idx = (start_frame + i) % total_frames;
        left[idx] += sum_l;
        right[idx] += sum_r;
    }
}

struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    store: f32,
    feedback: f32,
    damp: f32,
}

impl CombFilter {
    fn new(len: usize, feedback: f32, damp: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
            store: 0.0,
            feedback,
            damp,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let output = self.buf[self.idx];
        self.store = output * (1.0 - self.damp) + self.store * self.damp;
        self.buf[self.idx] = input + self.store * self.feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
    gain: f32,
}

impl AllpassFilter {
    fn new(len: usize, gain: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
            gain,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let output = -input + buf_out;
        self.buf[self.idx] = input + buf_out * self.gain;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

/// Warm Schroeder/Freeverb chamber hall reverb with pre-roll wrapping so loops are seamless.
fn apply_circular_chamber_reverb(left: &mut [f32], right: &mut [f32], wet_mix: f32) {
    let frames = left.len();
    if frames == 0 || wet_mix <= 0.0 {
        return;
    }
    let feedback = 0.77_f32;
    let damp = 0.42_f32;
    let mut combs_l = [
        CombFilter::new(1116, feedback, damp),
        CombFilter::new(1188, feedback, damp),
        CombFilter::new(1277, feedback, damp),
        CombFilter::new(1356, feedback, damp),
    ];
    let mut combs_r = [
        CombFilter::new(1139, feedback, damp),
        CombFilter::new(1211, feedback, damp),
        CombFilter::new(1300, feedback, damp),
        CombFilter::new(1379, feedback, damp),
    ];
    let mut ap_l = [AllpassFilter::new(556, 0.5), AllpassFilter::new(225, 0.5)];
    let mut ap_r = [AllpassFilter::new(579, 0.5), AllpassFilter::new(248, 0.5)];

    let mut step = |in_l: f32, in_r: f32| -> (f32, f32) {
        // Light stereo cross-feed gives a natural chamber hall image.
        let mono_l = (in_l * 0.78 + in_r * 0.22) * 0.24;
        let mono_r = (in_r * 0.78 + in_l * 0.22) * 0.24;
        let mut wl = 0.0_f32;
        let mut wr = 0.0_f32;
        for c in &mut combs_l {
            wl += c.process(mono_l);
        }
        for c in &mut combs_r {
            wr += c.process(mono_r);
        }
        for a in &mut ap_l {
            wl = a.process(wl);
        }
        for a in &mut ap_r {
            wr = a.process(wr);
        }
        (wl, wr)
    };

    // Warm the reverb with the final 1.6s of the loop so frame 0 carries the seamless tail.
    let preroll = ((1.6 * SOUNDTRACK_SAMPLE_RATE_HZ as f32) as usize).min(frames);
    let preroll_start = frames - preroll;
    for i in preroll_start..frames {
        let _ = step(left[i], right[i]);
    }

    let dry_mix = 1.0 - wet_mix * 0.45;
    for i in 0..frames {
        let (wl, wr) = step(left[i], right[i]);
        left[i] = left[i] * dry_mix + wl * wet_mix;
        right[i] = right[i] * dry_mix + wr * wet_mix;
    }
}

fn master_and_interleave(left: &[f32], right: &[f32]) -> Arc<[f32]> {
    let frames = left.len();
    let mut out = Vec::with_capacity(frames * 2);

    // Circularly warmed 1-pole DC blocker (~28 Hz high-pass).
    let r = 0.996_f32;
    let mut x_prev_l = left[frames - 1];
    let mut x_prev_r = right[frames - 1];
    let mut y_prev_l = 0.0_f32;
    let mut y_prev_r = 0.0_f32;
    let dc_preroll = 2048_usize.min(frames);
    for i in (frames - dc_preroll)..frames {
        let yl = left[i] - x_prev_l + r * y_prev_l;
        let yr = right[i] - x_prev_r + r * y_prev_r;
        x_prev_l = left[i];
        x_prev_r = right[i];
        y_prev_l = yl;
        y_prev_r = yr;
    }

    // Measure peak after DC block so every movement has consistent, cozy headroom.
    let mut clean = Vec::with_capacity(frames * 2);
    let mut peak = 0.001_f32;
    for i in 0..frames {
        let yl = left[i] - x_prev_l + r * y_prev_l;
        let yr = right[i] - x_prev_r + r * y_prev_r;
        x_prev_l = left[i];
        x_prev_r = right[i];
        y_prev_l = yl;
        y_prev_r = yr;
        peak = peak.max(yl.abs()).max(yr.abs());
        clean.push(yl);
        clean.push(yr);
    }

    // Target a warm, unclipped ~0.72 peak ceiling with gentle soft saturation.
    let norm = (0.74 / peak).min(1.35);
    for sample in clean {
        let scaled = sample * norm;
        let limited = 0.85 * (scaled / 0.85).tanh();
        out.push(limited.clamp(-0.92, 0.92));
    }
    Arc::from(out)
}

fn push_phrase(notes: &mut Vec<NoteEvent>, instrument: Instrument, seq: &[(f32, f32, u8, f32)]) {
    for &(start_beat, dur_beats, midi, velocity) in seq {
        notes.push(NoteEvent {
            instrument,
            start_beat,
            dur_beats,
            midi,
            velocity,
        });
    }
}

// ============================================================================
// Movement I — "Meadow Minuet" (Day / Dawn, G major, 3/4, 120 BPM, 32 bars)
// ============================================================================
fn score_meadow_minuet() -> Vec<NoteEvent> {
    use pitch::*;
    let mut notes = Vec::with_capacity(640);

    // Helper: add one bar of waltz accompaniment (3 beats per bar).
    let mut add_waltz_bar = |bar: usize,
                             bass: u8,
                             chord: [u8; 3],
                             arp: [u8; 6],
                             with_pizz: bool,
                             with_strings: bool,
                             vel_scale: f32| {
        let b = bar as f32 * 3.0;
        // Cello pizzicato downbeat bounce
        notes.push(NoteEvent {
            instrument: Instrument::CelloPizz,
            start_beat: b,
            dur_beats: 1.4,
            midi: bass,
            velocity: 0.92 * vel_scale,
        });
        if with_pizz {
            // Cute Mozart/Vivaldi "oom-pah-pah" pizzicato upper voices on beats 2 & 3
            for &beat_off in &[1.0_f32, 2.0_f32] {
                let v = if beat_off < 1.5 { 0.62 } else { 0.50 } * vel_scale;
                for (ci, &m) in chord.iter().enumerate() {
                    notes.push(NoteEvent {
                        instrument: Instrument::StringsPizz,
                        start_beat: b + beat_off + ci as f32 * 0.012,
                        dur_beats: 0.75,
                        midi: m,
                        velocity: v,
                    });
                }
            }
        }
        // Flowing harp 8th-note broken chord
        for (i, &m) in arp.iter().enumerate() {
            let accent = match i {
                0 => 0.78,
                2 | 4 => 0.60,
                _ => 0.50,
            };
            notes.push(NoteEvent {
                instrument: Instrument::Harp,
                start_beat: b + i as f32 * 0.5,
                dur_beats: 2.6,
                midi: m,
                velocity: accent * vel_scale,
            });
        }
        if with_strings {
            notes.push(NoteEvent {
                instrument: Instrument::StringsLegato,
                start_beat: b,
                dur_beats: 3.0,
                midi: chord[0],
                velocity: 0.55 * vel_scale,
            });
            notes.push(NoteEvent {
                instrument: Instrument::StringsLegato,
                start_beat: b,
                dur_beats: 3.0,
                midi: chord[2],
                velocity: 0.45 * vel_scale,
            });
        }
    };

    // Section A (bars 0..8): G | D7/F# | Em | Bm | C | G/B | Am7 | D7
    let sec_a: [(u8, [u8; 3], [u8; 6]); 8] = [
        (G2, [G3, B3, D4], [G3, D4, G4, B4, D5, B4]),
        (FS2, [A3, C4, D4], [D3, A3, D4, FS4, A4, FS4]),
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, G4]),
        (B2, [FS3, B3, D4], [B3, D4, FS4, B4, D5, B4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, E4]),
        (B2, [G3, B3, D4], [B2, G3, B3, D4, G4, D4]),
        (A2, [G3, C4, E4], [A2, E3, A3, C4, E4, C4]),
        (D2, [FS3, A3, C4], [D3, A3, D4, FS4, A4, C5]),
    ];
    for (i, &(bass, ch, arp)) in sec_a.iter().enumerate() {
        add_waltz_bar(i, bass, ch, arp, true, false, 0.90);
    }

    // Section A' (bars 8..16): G | D/F# | Em | G/D | C | G/B | Am7-D7 | G
    let sec_a2: [(u8, [u8; 3], [u8; 6]); 8] = [
        (G2, [G3, B3, D4], [G3, D4, G4, B4, D5, B4]),
        (FS2, [A3, D4, FS4], [D3, A3, D4, FS4, A4, FS4]),
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, G4]),
        (D3, [G3, B3, D4], [D3, G3, B3, D4, G4, D4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, E4]),
        (B2, [G3, B3, D4], [B2, G3, B3, D4, G4, D4]),
        (A2, [A3, C4, FS4], [A2, E3, C4, D4, FS4, A4]),
        (G2, [G3, B3, D4], [G3, B3, D4, G4, B4, D5]),
    ];
    for (i, &(bass, ch, arp)) in sec_a2.iter().enumerate() {
        add_waltz_bar(8 + i, bass, ch, arp, true, i >= 4, 0.95);
    }

    // Section B (bars 16..24): Em | Bm | C | G | Am | Em | C | D7
    let sec_b: [(u8, [u8; 3], [u8; 6]); 8] = [
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, E5]),
        (B2, [FS3, B3, D4], [B2, FS3, B3, D4, FS4, B4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, C5]),
        (G2, [G3, B3, D4], [G2, D3, G3, B3, D4, G4]),
        (A2, [A3, C4, E4], [A2, E3, A3, C4, E4, A4]),
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, G4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, C5]),
        (D2, [FS3, A3, C4], [D3, A3, D4, FS4, A4, C5]),
    ];
    for (i, &(bass, ch, arp)) in sec_b.iter().enumerate() {
        // Softer, lyrical B section: harp & warm strings shine, pizz enters halfway.
        add_waltz_bar(16 + i, bass, ch, arp, i >= 4, true, 0.86);
    }

    // Section A'' (bars 24..32): Warm full-ensemble return resolving sweetly to G!
    for (i, &(bass, ch, arp)) in sec_a2.iter().enumerate() {
        let is_final = i == 7;
        add_waltz_bar(24 + i, bass, ch, arp, !is_final, true, 1.0);
    }

    // Flute — Section A (beats 0..24)
    push_phrase(
        &mut notes,
        Instrument::Flute,
        &[
            // Bar 0 (G): joyful skipping minuet theme
            (0.0, 0.92, D5, 0.84),
            (1.0, 0.46, B4, 0.72),
            (1.5, 0.46, D5, 0.78),
            (2.0, 0.92, G5, 0.90),
            // Bar 1 (D7/F#)
            (3.0, 1.40, FS5, 0.86),
            (4.5, 0.46, E5, 0.74),
            (5.0, 0.92, D5, 0.80),
            // Bar 2 (Em)
            (6.0, 0.92, E5, 0.84),
            (7.0, 0.46, B4, 0.70),
            (7.5, 0.46, G4, 0.68),
            (8.0, 0.92, B4, 0.78),
            // Bar 3 (Bm)
            (9.0, 1.85, D5, 0.82),
            (11.0, 0.90, B4, 0.72),
            // Bar 4 (C)
            (12.0, 0.92, C5, 0.84),
            (13.0, 0.46, E5, 0.78),
            (13.5, 0.46, G5, 0.86),
            (14.0, 0.92, E5, 0.80),
            // Bar 5 (G/B)
            (15.0, 0.92, D5, 0.82),
            (16.0, 0.46, B4, 0.72),
            (16.5, 0.46, G4, 0.70),
            (17.0, 0.92, B4, 0.78),
            // Bar 6 (Am7)
            (18.0, 0.92, C5, 0.82),
            (19.0, 0.46, B4, 0.74),
            (19.5, 0.46, A4, 0.72),
            (20.0, 0.92, G4, 0.74),
            // Bar 7 (D7 half cadence)
            (21.0, 2.30, A4, 0.80),
        ],
    );
    // Cute celesta twinkle answering the half-cadence at bar 7
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            (22.0, 1.5, D6, 0.62),
            (22.5, 1.5, FS6, 0.68),
            (23.0, 1.8, A6, 0.74),
            (23.5, 1.5, FS6, 0.56),
        ],
    );

    // Flute — Section A' (beats 24..48, soaring happily to B5 and resolving to G5!)
    push_phrase(
        &mut notes,
        Instrument::Flute,
        &[
            // Bar 8 (G)
            (24.0, 0.92, D5, 0.88),
            (25.0, 0.46, B4, 0.75),
            (25.5, 0.46, D5, 0.80),
            (26.0, 0.92, G5, 0.92),
            // Bar 9 (D/F#)
            (27.0, 0.92, A5, 0.92),
            (28.0, 0.46, G5, 0.80),
            (28.5, 0.46, FS5, 0.78),
            (29.0, 0.92, D5, 0.82),
            // Bar 10 (Em)
            (30.0, 0.92, E5, 0.86),
            (31.0, 0.46, G5, 0.82),
            (31.5, 0.46, B5, 0.94),
            (32.0, 0.92, A5, 0.88),
            // Bar 11 (G/D)
            (33.0, 1.85, G5, 0.90),
            (35.0, 0.90, D5, 0.78),
            // Bar 12 (C)
            (36.0, 0.92, E5, 0.88),
            (37.0, 0.46, G5, 0.84),
            (37.5, 0.46, C6, 0.92),
            (38.0, 0.92, B5, 0.86),
            // Bar 13 (G/B)
            (39.0, 0.92, A5, 0.84),
            (40.0, 0.46, G5, 0.80),
            (40.5, 0.46, E5, 0.76),
            (41.0, 0.92, D5, 0.80),
            // Bar 14 (Am7 - D7)
            (42.0, 0.92, E5, 0.82),
            (43.0, 0.46, G5, 0.80),
            (43.5, 0.46, FS5, 0.82),
            (44.0, 0.92, A5, 0.86),
            // Bar 15 (G home cadence!)
            (45.0, 2.40, G5, 0.88),
        ],
    );
    // Celesta upper-register sparkles during A'
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            (26.0, 1.6, B5, 0.52),
            (27.0, 1.6, D6, 0.56),
            (31.5, 1.5, G6, 0.58),
            (33.0, 1.8, B5, 0.54),
            (37.5, 1.6, E6, 0.60),
            (45.0, 2.2, G6, 0.62),
            (46.0, 1.8, B6, 0.56),
            (47.0, 1.6, D6, 0.48),
        ],
    );

    // Section B (beats 48..72): Adorable celesta music-box motif, then warm flute climb!
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            // Bar 16 (Em)
            (48.0, 1.3, B5, 0.78),
            (49.0, 1.1, G5, 0.68),
            (49.5, 1.1, B5, 0.72),
            (50.0, 1.4, E6, 0.84),
            // Bar 17 (Bm)
            (51.0, 1.5, D6, 0.80),
            (52.5, 1.1, B5, 0.68),
            (53.0, 1.3, FS5, 0.70),
            // Bar 18 (C)
            (54.0, 1.3, G5, 0.76),
            (55.0, 1.1, C6, 0.80),
            (55.5, 1.1, E6, 0.84),
            (56.0, 1.4, G6, 0.86),
            // Bar 19 (G)
            (57.0, 1.8, D6, 0.80),
            (58.5, 1.2, B5, 0.66),
            (59.0, 1.2, G5, 0.64),
            // Echo sparkles during flute return in bars 20..23
            (62.0, 1.5, C6, 0.56),
            (65.0, 1.5, B5, 0.56),
            (68.0, 1.6, E6, 0.64),
            (70.5, 1.4, FS6, 0.62),
            (71.0, 1.5, A6, 0.68),
            (71.5, 1.4, D6, 0.54),
        ],
    );
    // Flute lyrical climb in second half of B (bars 20..23)
    push_phrase(
        &mut notes,
        Instrument::Flute,
        &[
            // Bar 20 (Am)
            (60.0, 0.92, E5, 0.82),
            (61.0, 0.46, FS5, 0.78),
            (61.5, 0.46, G5, 0.82),
            (62.0, 0.92, A5, 0.88),
            // Bar 21 (Em)
            (63.0, 0.92, B5, 0.90),
            (64.0, 0.46, A5, 0.82),
            (64.5, 0.46, G5, 0.78),
            (65.0, 0.92, FS5, 0.80),
            // Bar 22 (C)
            (66.0, 0.92, E5, 0.84),
            (67.0, 0.46, G5, 0.84),
            (67.5, 0.46, C6, 0.92),
            (68.0, 0.92, B5, 0.88),
            // Bar 23 (D7)
            (69.0, 1.38, A5, 0.88),
            (70.5, 0.46, G5, 0.78),
            (71.0, 0.90, FS5, 0.82),
        ],
    );

    // Section A'' (beats 72..96): Triumphant cozy return with playful celesta duet!
    push_phrase(
        &mut notes,
        Instrument::Flute,
        &[
            // Bar 24 (G)
            (72.0, 0.92, D5, 0.90),
            (73.0, 0.46, B4, 0.78),
            (73.5, 0.46, D5, 0.84),
            (74.0, 0.92, G5, 0.95),
            // Bar 25 (D/F#)
            (75.0, 0.92, A5, 0.94),
            (76.0, 0.46, G5, 0.84),
            (76.5, 0.46, FS5, 0.82),
            (77.0, 0.92, D5, 0.84),
            // Bar 26 (Em)
            (78.0, 0.92, E5, 0.88),
            (79.0, 0.46, G5, 0.86),
            (79.5, 0.46, B5, 0.96),
            (80.0, 0.92, A5, 0.90),
            // Bar 27 (G/D)
            (81.0, 1.85, G5, 0.92),
            (83.0, 0.90, D5, 0.80),
            // Bar 28 (C)
            (84.0, 0.92, E5, 0.90),
            (85.0, 0.46, G5, 0.86),
            (85.5, 0.46, C6, 0.94),
            (86.0, 0.92, B5, 0.88),
            // Bar 29 (G/B)
            (87.0, 0.92, A5, 0.86),
            (88.0, 0.46, G5, 0.82),
            (88.5, 0.46, B5, 0.88),
            (89.0, 0.92, D5, 0.80),
            // Bar 30 (Am7 - D7)
            (90.0, 0.92, E5, 0.84),
            (91.0, 0.46, G5, 0.82),
            (91.5, 0.46, FS5, 0.84),
            (92.0, 0.92, A5, 0.86),
            // Bar 31 (G warm closing chord)
            (93.0, 2.55, G5, 0.86),
        ],
    );
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            (72.0, 1.4, G6, 0.56),
            (74.0, 1.5, B6, 0.62),
            (75.0, 1.5, FS6, 0.56),
            (78.0, 1.5, G6, 0.58),
            (81.0, 1.8, D6, 0.58),
            (84.0, 1.5, G6, 0.60),
            (87.0, 1.5, D6, 0.56),
            (90.0, 1.4, C6, 0.56),
            (91.5, 1.4, D6, 0.58),
            (93.0, 2.6, B6, 0.66),
            (94.0, 2.4, G6, 0.62),
            (95.0, 1.8, D6, 0.48),
        ],
    );

    notes
}

// ============================================================================
// Movement II — "Hearthlight Lullaby" (Dusk / Night, F major, 3/4, 90 BPM, 24 bars)
// ============================================================================
fn score_hearthlight_lullaby() -> Vec<NoteEvent> {
    use pitch::*;
    let mut notes = Vec::with_capacity(420);

    let mut add_lullaby_bar = |bar: usize, bass: u8, arp: [u8; 6], pad: [u8; 2], with_pad: bool| {
        let b = bar as f32 * 3.0;
        // Soft warm harp bass + gentle lullaby wave
        notes.push(NoteEvent {
            instrument: Instrument::Harp,
            start_beat: b,
            dur_beats: 3.4,
            midi: bass,
            velocity: 0.72,
        });
        for (i, &m) in arp.iter().enumerate() {
            let v = if i == 0 {
                0.62
            } else {
                0.44 + (i % 2) as f32 * 0.06
            };
            notes.push(NoteEvent {
                instrument: Instrument::Harp,
                start_beat: b + i as f32 * 0.5,
                dur_beats: 3.0,
                midi: m,
                velocity: v,
            });
        }
        if with_pad {
            for &m in &pad {
                notes.push(NoteEvent {
                    instrument: Instrument::StringsLegato,
                    start_beat: b,
                    dur_beats: 3.0,
                    midi: m,
                    velocity: 0.42,
                });
            }
        }
    };

    // Section A (bars 0..8): F | C/E | Dm7 | Am7 | Bbmaj7 | F/A | Gm7 | C7
    let sec_a: [(u8, [u8; 6], [u8; 2]); 8] = [
        (F2, [F3, C4, F4, A4, C5, A4], [F3, A3]),
        (E2, [C3, G3, C4, E4, G4, E4], [E3, G3]),
        (D2, [D3, A3, D4, F4, A4, F4], [D3, A3]),
        (A2, [A3, E4, G4, A4, C5, A4], [A3, E4]),
        (BB2, [BB3, F4, A4, BB4, D5, A4], [BB3, D4]),
        (A2, [F3, C4, F4, A4, C5, A4], [A3, C4]),
        (G2, [G3, D4, F4, G4, BB4, G4], [G3, BB3]),
        (C3, [C3, G3, BB3, E4, G4, E4], [C3, G3]),
    ];
    for (i, &(bass, arp, pad)) in sec_a.iter().enumerate() {
        add_lullaby_bar(i, bass, arp, pad, i % 2 == 0 || i >= 4);
    }

    // Section B (bars 8..16): Dm | Am | Bb | F | Gm7 | Dm7 | Bb | C7
    let sec_b: [(u8, [u8; 6], [u8; 2]); 8] = [
        (D2, [D3, A3, D4, F4, A4, F4], [D3, F3]),
        (A2, [A3, E4, A4, C5, E5, C5], [A3, C4]),
        (BB2, [BB3, F4, BB4, D5, F5, D5], [BB3, D4]),
        (F2, [F3, C4, F4, A4, C5, A4], [F3, A3]),
        (G2, [G3, D4, G4, BB4, D5, BB4], [G3, BB3]),
        (D2, [D3, A3, C4, F4, A4, F4], [D3, A3]),
        (BB2, [BB3, F4, BB4, D5, F5, D5], [BB3, F4]),
        (C3, [C3, G3, C4, E4, G4, BB4], [C3, G3]),
    ];
    for (i, &(bass, arp, pad)) in sec_b.iter().enumerate() {
        add_lullaby_bar(8 + i, bass, arp, pad, true);
    }

    // Section A' (bars 16..24): Warm, hushed music-box reprise resolving to F!
    let mut sec_a2 = sec_a;
    sec_a2[7] = (F2, [F3, C4, F4, A4, C5, F5], [F3, C4]);
    sec_a2[6] = (C3, [G3, C4, E4, G4, BB4, E4], [C3, G3]);
    for (i, &(bass, arp, pad)) in sec_a2.iter().enumerate() {
        add_lullaby_bar(16 + i, bass, arp, pad, true);
    }

    // Delicate Celesta music-box lullaby melody in Section A (beats 0..24)
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            (0.0, 2.2, A5, 0.74),
            (1.5, 1.4, C6, 0.70),
            (2.0, 1.8, F6, 0.80),
            (3.0, 2.2, E6, 0.76),
            (5.0, 1.8, C6, 0.66),
            (6.0, 2.0, D6, 0.74),
            (7.5, 1.4, C6, 0.66),
            (8.0, 1.8, A5, 0.68),
            (9.0, 2.4, C6, 0.70),
            (12.0, 2.0, D6, 0.76),
            (13.5, 1.4, F6, 0.78),
            (14.0, 1.8, D6, 0.72),
            (15.0, 2.2, C6, 0.74),
            (17.0, 1.8, A5, 0.64),
            (18.0, 2.0, BB5, 0.72),
            (19.5, 1.4, A5, 0.66),
            (20.0, 1.8, G5, 0.66),
            (21.0, 2.6, G5, 0.64),
            (22.5, 2.0, C6, 0.56),
        ],
    );

    // Hushed Flute lullaby melody in Section B (beats 24..48)
    push_phrase(
        &mut notes,
        Instrument::Flute,
        &[
            (24.0, 1.9, A5, 0.62),
            (26.0, 0.95, F5, 0.54),
            (27.0, 1.9, E5, 0.58),
            (29.0, 0.95, A5, 0.60),
            (30.0, 1.9, BB5, 0.66),
            (32.0, 0.95, A5, 0.60),
            (33.0, 2.4, A5, 0.62),
            (36.0, 1.4, G5, 0.60),
            (37.5, 0.48, A5, 0.56),
            (38.0, 0.95, BB5, 0.64),
            (39.0, 1.9, A5, 0.62),
            (41.0, 0.95, F5, 0.54),
            (42.0, 1.9, G5, 0.60),
            (44.0, 0.95, A5, 0.58),
            (45.0, 2.5, G5, 0.58),
        ],
    );
    // Starlight celesta echoes in Section B
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            (28.0, 2.0, E6, 0.48),
            (34.0, 2.2, F6, 0.52),
            (35.0, 2.0, C6, 0.44),
            (40.0, 2.0, D6, 0.48),
            (46.0, 2.2, E6, 0.50),
            (47.0, 2.0, C6, 0.46),
        ],
    );

    // Section A' (beats 48..72): Celesta lullaby returning gently to rest on F6
    push_phrase(
        &mut notes,
        Instrument::Celesta,
        &[
            (48.0, 2.2, A5, 0.74),
            (49.5, 1.4, C6, 0.70),
            (50.0, 1.8, F6, 0.80),
            (51.0, 2.2, E6, 0.74),
            (53.0, 1.8, C6, 0.66),
            (54.0, 2.0, D6, 0.74),
            (55.5, 1.4, C6, 0.66),
            (56.0, 1.8, A5, 0.68),
            (57.0, 2.4, C6, 0.68),
            (60.0, 2.0, D6, 0.74),
            (61.5, 1.4, F6, 0.76),
            (62.0, 1.8, D6, 0.70),
            (63.0, 2.2, C6, 0.72),
            (65.0, 1.8, A5, 0.64),
            (66.0, 1.9, G5, 0.68),
            (67.5, 1.5, A5, 0.64),
            (68.0, 1.8, G5, 0.66),
            (69.0, 3.2, F5, 0.72),
            (70.0, 3.0, C6, 0.58),
            (71.0, 2.6, F6, 0.56),
        ],
    );

    notes
}

// ============================================================================
// Movement III — "Sunshower Gavotte" (Rain, D major, 4/4, 90 BPM, 16 bars)
// ============================================================================
fn score_sunshower_gavotte() -> Vec<NoteEvent> {
    use pitch::*;
    let mut notes = Vec::with_capacity(420);

    // Dmaj7 | Bm7 | Gmaj7 | A6 | F#m7 | Bm7 | Em9 | A7sus4 (repeated with richer flute in bars 8..16)
    let prog: [(u8, [u8; 4], [u8; 8]); 8] = [
        (D2, [D3, FS3, A3, CS4], [D4, A4, CS5, FS5, A5, FS5, CS5, A4]),
        (B2, [B2, D3, FS3, A3], [B3, FS4, A4, D5, FS5, D5, A4, FS4]),
        (G2, [G3, B3, D4, FS4], [G3, D4, FS4, B4, D5, B4, FS4, D4]),
        (A2, [A3, CS4, E4, FS4], [A3, E4, FS4, CS5, E5, CS5, A4, E4]),
        (
            FS2,
            [FS3, A3, CS4, E4],
            [FS3, CS4, E4, A4, CS5, A4, E4, CS4],
        ),
        (B2, [B2, D3, FS3, A3], [B3, FS4, A4, D5, FS5, D5, A4, FS4]),
        (E2, [E3, G3, B3, FS4], [E3, B3, FS4, G4, B4, G4, FS4, B3]),
        (A2, [A3, D4, E4, G4], [A3, E4, G4, D5, CS5, A4, G4, E4]),
    ];

    for pass in 0..2 {
        for (i, &(bass, pad, drops)) in prog.iter().enumerate() {
            let bar = pass * 8 + i;
            let b = bar as f32 * 4.0;

            // Soft pizzicato cello root on beats 1 and 3
            notes.push(NoteEvent {
                instrument: Instrument::CelloPizz,
                start_beat: b,
                dur_beats: 1.8,
                midi: bass,
                velocity: 0.78,
            });
            notes.push(NoteEvent {
                instrument: Instrument::CelloPizz,
                start_beat: b + 2.0,
                dur_beats: 1.5,
                midi: bass + 7,
                velocity: 0.52,
            });

            // Warm cozy impressionist string pad
            for (pi, &m) in pad.iter().enumerate() {
                notes.push(NoteEvent {
                    instrument: Instrument::StringsLegato,
                    start_beat: b,
                    dur_beats: 4.0,
                    midi: m,
                    velocity: if pi == 0 || pi == 3 { 0.44 } else { 0.34 },
                });
            }

            // Delicate raindrop harp + twinkling celesta highlights
            for (di, &m) in drops.iter().enumerate() {
                let beat = b + di as f32 * 0.5;
                let accent = if di % 2 == 0 { 0.62 } else { 0.48 };
                notes.push(NoteEvent {
                    instrument: Instrument::Harp,
                    start_beat: beat,
                    dur_beats: 2.2,
                    midi: m,
                    velocity: accent,
                });
                if di == 2 || di == 4 || (pass == 0 && di == 6) {
                    notes.push(NoteEvent {
                        instrument: Instrument::Celesta,
                        start_beat: beat,
                        dur_beats: 1.4,
                        midi: (m + 12).min(B6),
                        velocity: 0.54,
                    });
                }
            }
        }
    }

    // Sweet raindrop celesta melody in bars 0..8
    let rain_celesta: &[(f32, f32, u8, f32)] = &[
        (0.5, 1.6, FS5, 0.72),
        (1.5, 1.4, A5, 0.76),
        (2.5, 1.8, CS6, 0.80),
        (4.5, 1.6, D6, 0.76),
        (6.0, 1.6, B5, 0.70),
        (7.0, 1.4, A5, 0.68),
        (8.5, 1.6, B5, 0.74),
        (9.5, 1.4, D6, 0.78),
        (10.5, 1.8, FS6, 0.82),
        (12.5, 2.0, E6, 0.78),
        (14.5, 1.6, CS6, 0.70),
        (16.5, 1.6, A5, 0.72),
        (17.5, 1.4, CS6, 0.76),
        (18.5, 1.8, E6, 0.78),
        (20.5, 1.8, D6, 0.76),
        (22.5, 1.6, B5, 0.70),
        (24.5, 1.6, G5, 0.72),
        (25.5, 1.4, B5, 0.76),
        (26.5, 1.8, FS6, 0.80),
        (28.5, 2.2, E6, 0.76),
        (30.5, 1.8, D6, 0.70),
    ];
    for &(start_beat, dur_beats, midi, velocity) in rain_celesta {
        notes.push(NoteEvent {
            instrument: Instrument::Celesta,
            start_beat,
            dur_beats,
            midi,
            velocity,
        });
    }

    // Warm, singing chamber flute melody in bars 8..16 (beats 32..64)
    let rain_flute: &[(f32, f32, u8, f32)] = &[
        (32.0, 1.4, FS5, 0.78),
        (33.5, 0.48, A5, 0.74),
        (34.0, 1.8, CS6, 0.84),
        (36.0, 1.4, D6, 0.82),
        (37.5, 0.48, CS6, 0.76),
        (38.0, 1.8, B5, 0.78),
        (40.0, 1.4, B5, 0.80),
        (41.5, 0.48, D6, 0.82),
        (42.0, 1.8, FS5, 0.76),
        (44.0, 2.4, E5, 0.78),
        (47.0, 0.9, FS5, 0.72),
        (48.0, 1.4, A5, 0.80),
        (49.5, 0.48, B5, 0.78),
        (50.0, 1.8, CS6, 0.84),
        (52.0, 1.4, D6, 0.84),
        (53.5, 0.48, B5, 0.78),
        (54.0, 1.8, A5, 0.78),
        (56.0, 1.4, G5, 0.78),
        (57.5, 0.48, A5, 0.76),
        (58.0, 1.8, B5, 0.82),
        (60.0, 1.9, A5, 0.80),
        (62.0, 1.8, E5, 0.74),
    ];
    for &(start_beat, dur_beats, midi, velocity) in rain_flute {
        notes.push(NoteEvent {
            instrument: Instrument::Flute,
            start_beat,
            dur_beats,
            midi,
            velocity,
        });
    }

    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_classical_movements_are_bounded_audible_and_seamless() {
        for mood in SoundtrackMood::ALL {
            let buf = synthesize_movement(mood);
            assert!(!buf.is_empty());
            assert_eq!(buf.len() % 2, 0);
            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f64;
            for &s in buf.iter() {
                assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
                peak = peak.max(s.abs());
                sum_sq += f64::from(s) * f64::from(s);
            }
            let rms = (sum_sq / buf.len() as f64).sqrt();
            assert!(peak > 0.25 && peak <= 0.92, "{mood:?} peak={peak}");
            assert!(rms > 0.04 && rms < 0.35, "{mood:?} rms={rms}");
            // Verify smooth circular wrap with no loud loop-seam click.
            let jump_l = (buf[0] - buf[buf.len() - 2]).abs();
            let jump_r = (buf[1] - buf[buf.len() - 1]).abs();
            assert!(
                jump_l < 0.15 && jump_r < 0.15,
                "{mood:?} loop seam jump ({jump_l}, {jump_r})"
            );
        }
    }

    #[test]
    fn mood_selection_tracks_day_night_and_rain_climate() {
        let mut world = alife_world::HeadlessWorld::new(42);
        world.enable_island_v2_for_new_game().unwrap();
        let mut climate = world.island_climate().expect("island climate enabled");
        climate.tick_of_day = 9_600; // Day
        climate.weather = alife_world::IslandWeather::Clear;
        assert_eq!(
            SoundtrackMood::from_climate(Some(climate)),
            SoundtrackMood::Day
        );

        climate.weather = alife_world::IslandWeather::Rain;
        assert_eq!(
            SoundtrackMood::from_climate(Some(climate)),
            SoundtrackMood::Rain
        );

        climate.weather = alife_world::IslandWeather::Clear;
        climate.tick_of_day = 18_500; // Night
        assert_eq!(
            SoundtrackMood::from_climate(Some(climate)),
            SoundtrackMood::Night
        );

        climate.tick_of_day = 14_000; // Dusk
        assert_eq!(
            SoundtrackMood::from_climate(Some(climate)),
            SoundtrackMood::Night
        );

        assert_eq!(SoundtrackMood::from_climate(None), SoundtrackMood::Day);
    }

    #[test]
    #[ignore = "Opt-in WAV export for manual listening and preview embedding"]
    fn export_classical_soundtrack_previews() {
        let out_dir = std::path::PathBuf::from(
            std::env::var("ALIFE_SOUNDTRACK_EXPORT_DIR")
                .unwrap_or_else(|_| "target/visual-review/soundtrack".to_string()),
        );
        std::fs::create_dir_all(&out_dir).unwrap();
        for (mood, name) in [
            (SoundtrackMood::Day, "meadow_minuet_day.wav"),
            (SoundtrackMood::Night, "hearthlight_lullaby_night.wav"),
            (SoundtrackMood::Rain, "sunshower_gavotte_rain.wav"),
        ] {
            let pcm = synthesize_movement(mood);
            write_wav_16bit_stereo(&out_dir.join(name), SOUNDTRACK_SAMPLE_RATE_HZ, &pcm).unwrap();
        }
    }

    fn write_wav_16bit_stereo(
        path: &std::path::Path,
        sample_rate: u32,
        interleaved: &[f32],
    ) -> std::io::Result<()> {
        use std::io::Write;
        let data_bytes = (interleaved.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let mut file = std::fs::File::create(path)?;
        file.write_all(b"RIFF")?;
        file.write_all(&riff_size.to_le_bytes())?;
        file.write_all(b"WAVE")?;
        file.write_all(b"fmt ")?;
        file.write_all(&16_u32.to_le_bytes())?;
        file.write_all(&1_u16.to_le_bytes())?; // PCM
        file.write_all(&2_u16.to_le_bytes())?; // Stereo
        file.write_all(&sample_rate.to_le_bytes())?;
        file.write_all(&(sample_rate * 4).to_le_bytes())?; // Byte rate
        file.write_all(&4_u16.to_le_bytes())?; // Block align
        file.write_all(&16_u16.to_le_bytes())?; // Bits per sample
        file.write_all(b"data")?;
        file.write_all(&data_bytes.to_le_bytes())?;
        let mut bytes = Vec::with_capacity(interleaved.len() * 2);
        for &s in interleaved {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            bytes.extend_from_slice(&q.to_le_bytes());
        }
        file.write_all(&bytes)
    }
}
