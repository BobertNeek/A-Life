//! Procedural cute classical chamber soundtrack for A-Life (Day / Night / Rain, 44.1 kHz stereo).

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
        let Some(c) = climate else { return Self::Day };
        if c.weather == alife_world::IslandWeather::Rain {
            return Self::Rain;
        }
        match c.phase() {
            alife_world::DayPhase::Dusk | alife_world::DayPhase::Night => Self::Night,
            alife_world::DayPhase::Dawn | alife_world::DayPhase::Day => Self::Day,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Inst {
    Harp,
    CelloPizz,
    StringsPizz,
    Flute,
    Celesta,
    StringsLegato,
}

type Note = (Inst, f32, f32, u8, f32);
type Phrase = (f32, f32, u8, f32);

#[allow(dead_code)]
#[rustfmt::skip]
mod pitch {
    pub const D2: u8 = 38; pub const E2: u8 = 40; pub const F2: u8 = 41; pub const FS2: u8 = 42; pub const G2: u8 = 43; pub const A2: u8 = 45; pub const BB2: u8 = 46; pub const B2: u8 = 47;
    pub const C3: u8 = 48; pub const CS3: u8 = 49; pub const D3: u8 = 50; pub const E3: u8 = 52; pub const F3: u8 = 53; pub const FS3: u8 = 54; pub const G3: u8 = 55; pub const A3: u8 = 57;
    pub const BB3: u8 = 58; pub const B3: u8 = 59; pub const C4: u8 = 60; pub const CS4: u8 = 61; pub const D4: u8 = 62; pub const E4: u8 = 64; pub const F4: u8 = 65; pub const FS4: u8 = 66;
    pub const G4: u8 = 67; pub const A4: u8 = 69; pub const BB4: u8 = 70; pub const B4: u8 = 71; pub const C5: u8 = 72; pub const CS5: u8 = 73; pub const D5: u8 = 74; pub const E5: u8 = 76;
    pub const F5: u8 = 77; pub const FS5: u8 = 78; pub const G5: u8 = 79; pub const A5: u8 = 81; pub const BB5: u8 = 82; pub const B5: u8 = 83; pub const C6: u8 = 84; pub const CS6: u8 = 85;
    pub const D6: u8 = 86; pub const E6: u8 = 88; pub const F6: u8 = 89; pub const FS6: u8 = 90; pub const G6: u8 = 91; pub const A6: u8 = 93; pub const B6: u8 = 95;
}

#[inline]
fn next_noise(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 40) as u32 as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0
}

#[inline]
fn pan_lr(pan: f32) -> (f32, f32) {
    let a = (pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * PI;
    (a.cos(), a.sin())
}

pub(crate) fn synthesize_movement(mood: SoundtrackMood) -> Arc<[f32]> {
    let (bpm, beats, notes, seed, wet) = match mood {
        SoundtrackMood::Day => (120.0, 96.0, score_meadow_minuet(), 0xA11F_0001_u64, 0.24),
        SoundtrackMood::Night => (90.0, 72.0, score_hearthlight_lullaby(), 0xA11F_0002_u64, 0.30),
        SoundtrackMood::Rain => (90.0, 64.0, score_sunshower_gavotte(), 0xA11F_0003_u64, 0.28),
    };
    render_score(bpm, beats, &notes, seed, wet)
}

/// Short orchestral replies share a five-note scale with the island score.
/// The two contours resolve differently so a family is recognizable even
/// when the same theme is played by another section of the ensemble.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Occasion {
    Reunion,
    Alarm,
    Birth,
    Loss,
}

pub(super) fn phrase(event: Occasion, alternate: bool) -> Arc<[f32]> {
    use Inst::*;
    use Occasion::*;
    let melody = if alternate { [69, 64, 67, 62] } else { [62, 69, 71, 74] };
    let (lead, bass, bpm, contour) = match event {
        Birth => (Celesta, 50, 108., melody),
        Reunion => (Flute, 55, 100., [melody[0], melody[2], melody[1], melody[3]]),
        Alarm => (StringsPizz, 47, 132., [59, 66, 62, 59]),
        Loss => (StringsLegato, 43, 78., [melody[3] - 12, melody[2] - 12, melody[1] - 12, 50]),
    };
    let mut score = vec![(StringsLegato, 0.12, 3.3, bass, 0.40), (CelloPizz, 0., 1., bass, 0.56)];
    for (i, note) in contour.into_iter().enumerate() {
        let start = [0.23, 0.78, 1.27, 2.12][i];
        score.push((lead, start, if i == 3 { 1.54 } else { 0.55 }, note, 0.71));
        score.push((Harp, start + 0.09, 0.9, note - 12, 0.42));
    }
    let mut pcm = render_score(bpm, 6., &score, 0x4152, 0.24);
    // The main movements loop. These cues instead need a quiet head and tail.
    let n = pcm.len() / 2;
    for (i, frame) in Arc::make_mut(&mut pcm).chunks_exact_mut(2).enumerate() {
        let gain = (i as f32 / 400.).min(1.) * ((n - 1 - i) as f32 / 18000.).min(1.) * 0.68;
        frame[0] *= gain;
        frame[1] *= gain;
    }
    pcm
}

fn render_score(bpm: f32, total_beats: f32, notes: &[Note], seed: u64, wet_mix: f32) -> Arc<[f32]> {
    let (sr, spb) = (SOUNDTRACK_SAMPLE_RATE_HZ as f32, 60.0 / bpm);
    let total = ((total_beats * spb * sr).round() as usize).max(1);
    let (mut l, mut r) = (vec![0.0_f32; total], vec![0.0_f32; total]);
    for (idx, &(inst, start, dur, midi, vel)) in notes.iter().enumerate() {
        let ns =
            seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(u64::from(midi) * 131);
        let (dur_s, sf) = ((dur * spb).max(0.04), ((start * spb * sr).round() as usize) % total);
        let freq = 440.0 * 2.0_f32.powf((f32::from(midi) - 69.0) / 12.0);
        match inst {
            Inst::Harp => render_plucked(
                &mut l,
                &mut r,
                sf,
                freq,
                dur_s.max(1.35),
                vel * 0.21,
                ((f32::from(midi) - 62.0) / 26.0).clamp(-0.42, 0.42),
                0.9966,
                0.50,
                0.22,
                ns,
            ),
            Inst::CelloPizz => {
                render_plucked(&mut l, &mut r, sf, freq, dur_s.max(0.55), vel * 0.28, 0.22, 0.9915, 0.36, 0.46, ns)
            }
            Inst::StringsPizz => {
                render_plucked(&mut l, &mut r, sf, freq, dur_s.max(0.32), vel * 0.16, -0.25, 0.9865, 0.44, 0.30, ns)
            }
            Inst::Flute => render_flute(&mut l, &mut r, sf, freq, dur_s, vel * 0.24, -0.10, ns),
            Inst::Celesta => render_celesta(
                &mut l,
                &mut r,
                sf,
                freq,
                dur_s.max(1.15),
                vel * 0.17,
                (0.24 + (f32::from(midi) - 76.0) * 0.014).clamp(-0.10, 0.48),
            ),
            Inst::StringsLegato => render_strings_legato(&mut l, &mut r, sf, freq, dur_s, vel * 0.14, ns),
        }
    }
    apply_reverb(&mut l, &mut r, wet_mix);
    master_and_interleave(&l, &r)
}

#[allow(clippy::too_many_arguments)]
fn render_plucked(
    l: &mut [f32],
    r: &mut [f32],
    sf: usize,
    freq: f32,
    dur_s: f32,
    amp: f32,
    pan: f32,
    base_decay: f32,
    bright: f32,
    body_blend: f32,
    mut rng: u64,
) {
    let (sr, total) = (SOUNDTRACK_SAMPLE_RATE_HZ as f32, l.len());
    let n = ((dur_s * sr).round() as usize).min(total);
    if n == 0 || freq < 30.0 {
        return;
    }
    let exact = (sr / freq).max(4.0);
    let (ip, frac) = (exact.floor() as usize, exact - exact.floor());
    let (buf_len, lp, mut sm) = (ip + 2, (0.14 + 0.24 * bright).clamp(0.10, 0.42), 0.0_f32);
    let mut ring = vec![0.0_f32; buf_len];
    for (i, slot) in ring.iter_mut().enumerate().take(ip) {
        let u = i as f32 / ip as f32;
        sm += lp * (next_noise(&mut rng) - sm);
        *slot = (sm * 0.78 + (TAU * u).sin() * 0.35 + (TAU * 2.0 * u).sin() * 0.12) * (0.45 + 0.55 * (PI * u).sin());
    }
    let mean = ring[..ip].iter().sum::<f32>() / ip as f32;
    for slot in &mut ring[..ip] {
        *slot -= mean;
    }
    let decay = (base_decay - 0.0014 * ((freq / 261.63).clamp(0.35, 4.0) - 1.0).max(0.0)).clamp(0.975, 0.9985);
    let ((gl, gr), att_s, rel_s) = (pan_lr(pan), (0.003 * sr).max(1.0), (0.090 * sr).min(n as f32 * 0.35).max(1.0));
    let (bdr, mut wi, mut pf, mut ph, dp) =
        (if body_blend > 0.35 { 6.2 } else { 3.2 }, 0_usize, 0.0_f32, 0.0_f32, TAU * freq / sr);
    for i in 0..n {
        let ra = (wi + buf_len - ip) % buf_len;
        let del = ring[ra] * (1.0 - frac) + ring[(ra + buf_len - 1) % buf_len] * frac;
        pf = (bright * del + (1.0 - bright) * pf) * decay;
        ring[wi] = pf;
        wi = (wi + 1) % buf_len;
        ph = (ph + dp) % TAU;
        let body = (ph.sin() + 0.28 * (2.0 * ph).sin()) * (-bdr * (i as f32 / sr)).exp();
        let env = (i as f32 / att_s).min(1.0) * (((n - 1 - i) as f32 / rel_s).min(1.0) * PI * 0.5).sin();
        let s = (pf * (1.0 - body_blend) + body * body_blend) * amp * env;
        let idx = (sf + i) % total;
        l[idx] += s * gl;
        r[idx] += s * gr;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_flute(l: &mut [f32], r: &mut [f32], sf: usize, freq: f32, dur_s: f32, amp: f32, pan: f32, mut rng: u64) {
    let (sr, total, tail) = (SOUNDTRACK_SAMPLE_RATE_HZ as f32, l.len(), 0.065);
    let n = (((dur_s + tail) * sr).round() as usize).min(total);
    if n == 0 {
        return;
    }
    let ((gl, gr), att_s, rel_s) =
        (pan_lr(pan), (dur_s * 0.16).clamp(0.022, 0.055), 0.085_f32.min(dur_s * 0.45 + tail));
    let (mut ph, mut lp, mut hp, vib_off) = (0.0_f32, 0.0_f32, 0.0_f32, (next_noise(&mut rng) + 1.0) * PI);
    for i in 0..n {
        let t = i as f32 / sr;
        let (att, rel) = ((t / att_s).min(1.0), ((n - 1 - i) as f32 / sr / rel_s).min(1.0));
        let env = (att * att * (3.0 - 2.0 * att))
            * (rel * PI * 0.5).sin()
            * (0.88 + 0.12 * (PI * (t / (dur_s + tail)).min(1.0)).sin());
        let vib = 1.0 + 0.0044 * ((t - 0.16) / 0.24).clamp(0.0, 1.0) * (TAU * 5.1 * t + vib_off).sin();
        ph = (ph + TAU * freq * vib * (1.0 - 0.004 * (-55.0 * t).exp()) / sr) % TAU;
        let b = 0.65 + 0.35 * env;
        let tone =
            ph.sin() + (0.21 * b) * (2.0 * ph).sin() + (0.048 * b) * (3.0 * ph).sin() + (0.012 * b) * (4.0 * ph).sin();
        lp += 0.24 * (next_noise(&mut rng) - lp);
        hp += 0.04 * (lp - hp);
        let s = (tone * 0.82 + (lp - hp) * (0.012 + 0.045 * (-28.0 * t).exp())) * amp * env;
        let idx = (sf + i) % total;
        l[idx] += s * gl;
        r[idx] += s * gr;
    }
}

fn render_celesta(l: &mut [f32], r: &mut [f32], sf: usize, freq: f32, dur_s: f32, amp: f32, pan: f32) {
    let (sr, total) = (SOUNDTRACK_SAMPLE_RATE_HZ as f32, l.len());
    let n = ((dur_s * sr).round() as usize).min(total);
    if n == 0 {
        return;
    }
    let ((gl, gr), rel_s, ds) =
        (pan_lr(pan), (0.08 * sr).min(n as f32 * 0.3).max(1.0), (freq / 523.25).clamp(0.65, 2.2));
    for i in 0..n {
        let t = i as f32 / sr;
        let gate = (t / 0.0035).min(1.0) * (((n - 1 - i) as f32 / rel_s).min(1.0) * PI * 0.5).sin();
        let s = ((TAU * freq * t).sin() * (-2.3 * ds * t).exp()
            + 0.24 * (TAU * 2.0 * freq * t).sin() * (-5.2 * ds * t).exp()
            + 0.075 * (TAU * 3.002 * freq * t).sin() * (-9.5 * ds * t).exp()
            + 0.038 * (TAU * 4.005 * freq * t).sin() * (-14.0 * ds * t).exp()
            + 0.08 * (TAU * 0.5 * freq * t).sin() * (-70.0 * t).exp())
            * amp
            * gate;
        let idx = (sf + i) % total;
        l[idx] += s * gl;
        r[idx] += s * gr;
    }
}

fn render_strings_legato(l: &mut [f32], r: &mut [f32], sf: usize, freq: f32, dur_s: f32, amp: f32, mut rng: u64) {
    let (sr, total, tail) = (SOUNDTRACK_SAMPLE_RATE_HZ as f32, l.len(), 0.24);
    let n = (((dur_s + tail) * sr).round() as usize).min(total);
    if n == 0 {
        return;
    }
    let (att_s, rel_s, vs) = ((dur_s * 0.28).clamp(0.14, 0.30), 0.30_f32.min(dur_s * 0.40 + tail), amp / 3.0);
    let (detunes, gains, vibs) = ([0.9976_f32, 1.0, 1.0024], [-0.34, 0.0, 0.34].map(pan_lr), [0.0_f32, 2.1, 4.2]);
    let mut ph =
        [(next_noise(&mut rng) + 1.0) * PI, (next_noise(&mut rng) + 1.0) * PI, (next_noise(&mut rng) + 1.0) * PI];
    for i in 0..n {
        let t = i as f32 / sr;
        let (att, rel) = ((t / att_s).min(1.0), ((n - 1 - i) as f32 / sr / rel_s).min(1.0));
        let env = (att * att * (3.0 - 2.0 * att)) * (rel * rel * (3.0 - 2.0 * rel));
        let (mut sl, mut sr_s) = (0.0_f32, 0.0_f32);
        for v in 0..3 {
            let vib = 1.0 + 0.0022 * (TAU * (4.4 + 0.25 * v as f32) * t + vibs[v]).sin();
            ph[v] = (ph[v] + TAU * freq * detunes[v] * vib / sr) % TAU;
            let p = ph[v];
            let s = (p.sin()
                + 0.36 * (2.0 * p).sin()
                + 0.14 * (3.0 * p).sin()
                + 0.05 * (4.0 * p).sin()
                + 0.018 * (5.0 * p).sin())
                * 0.72
                * vs
                * env;
            sl += s * gains[v].0;
            sr_s += s * gains[v].1;
        }
        let idx = (sf + i) % total;
        l[idx] += sl;
        r[idx] += sr_s;
    }
}

struct Comb {
    buf: Vec<f32>,
    idx: usize,
    store: f32,
}
impl Comb {
    fn new(len: usize) -> Self {
        Self { buf: vec![0.0; len.max(1)], idx: 0, store: 0.0 }
    }
    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.buf[self.idx];
        self.store = y * 0.58 + self.store * 0.42;
        self.buf[self.idx] = x + self.store * 0.77;
        self.idx = (self.idx + 1) % self.buf.len();
        y
    }
}

struct Allpass {
    buf: Vec<f32>,
    idx: usize,
}
impl Allpass {
    fn new(len: usize) -> Self {
        Self { buf: vec![0.0; len.max(1)], idx: 0 }
    }
    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let b = self.buf[self.idx];
        self.buf[self.idx] = x + b * 0.5;
        self.idx = (self.idx + 1) % self.buf.len();
        -x + b
    }
}

fn apply_reverb(l: &mut [f32], r: &mut [f32], wet: f32) {
    let frames = l.len();
    if frames == 0 || wet <= 0.0 {
        return;
    }
    let (mut cl, mut cr) = ([1116, 1188, 1277, 1356].map(Comb::new), [1139, 1211, 1300, 1379].map(Comb::new));
    let (mut al, mut ar) = ([556, 225].map(Allpass::new), [579, 248].map(Allpass::new));
    let mut step = |il: f32, ir: f32| {
        let (ml, mr) = ((il * 0.78 + ir * 0.22) * 0.24, (ir * 0.78 + il * 0.22) * 0.24);
        let mut wl: f32 = cl.iter_mut().map(|c| c.step(ml)).sum();
        let mut wr: f32 = cr.iter_mut().map(|c| c.step(mr)).sum();
        for a in &mut al {
            wl = a.step(wl);
        }
        for a in &mut ar {
            wr = a.step(wr);
        }
        (wl, wr)
    };
    let preroll = ((1.6 * SOUNDTRACK_SAMPLE_RATE_HZ as f32) as usize).min(frames);
    for i in (frames - preroll)..frames {
        let _ = step(l[i], r[i]);
    }
    let dry = 1.0 - wet * 0.45;
    for i in 0..frames {
        let (wl, wr) = step(l[i], r[i]);
        l[i] = l[i] * dry + wl * wet;
        r[i] = r[i] * dry + wr * wet;
    }
}

fn master_and_interleave(l: &[f32], r: &[f32]) -> Arc<[f32]> {
    let (frames, coeff) = (l.len(), 0.996_f32);
    let (mut xl, mut xr, mut yl, mut yr) = (l[frames - 1], r[frames - 1], 0.0_f32, 0.0_f32);
    for i in (frames - 2048_usize.min(frames))..frames {
        yl = l[i] - xl + coeff * yl;
        yr = r[i] - xr + coeff * yr;
        xl = l[i];
        xr = r[i];
    }
    let (mut out, mut peak) = (Vec::with_capacity(frames * 2), 0.001_f32);
    for i in 0..frames {
        yl = l[i] - xl + coeff * yl;
        yr = r[i] - xr + coeff * yr;
        xl = l[i];
        xr = r[i];
        peak = peak.max(yl.abs()).max(yr.abs());
        out.extend_from_slice(&[yl, yr]);
    }
    let norm = (0.74 / peak).min(1.35);
    for s in &mut out {
        *s = (0.85 * (*s * norm / 0.85).tanh()).clamp(-0.92, 0.92);
    }
    Arc::from(out)
}

fn push_phrase(notes: &mut Vec<Note>, inst: Inst, seq: &[Phrase]) {
    for &(s, d, m, v) in seq {
        notes.push((inst, s, d, m, v));
    }
}

#[rustfmt::skip]
fn score_meadow_minuet() -> Vec<Note> {
    use pitch::*;
    use Inst::*;
    const SEC_A: [(u8, [u8; 3], [u8; 6]); 8] = [
        (G2, [G3, B3, D4], [G3, D4, G4, B4, D5, B4]), (FS2, [A3, C4, D4], [D3, A3, D4, FS4, A4, FS4]),
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, G4]), (B2, [FS3, B3, D4], [B3, D4, FS4, B4, D5, B4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, E4]), (B2, [G3, B3, D4], [B2, G3, B3, D4, G4, D4]),
        (A2, [G3, C4, E4], [A2, E3, A3, C4, E4, C4]), (D2, [FS3, A3, C4], [D3, A3, D4, FS4, A4, C5]),
    ];
    const SEC_A2: [(u8, [u8; 3], [u8; 6]); 8] = [
        (G2, [G3, B3, D4], [G3, D4, G4, B4, D5, B4]), (FS2, [A3, D4, FS4], [D3, A3, D4, FS4, A4, FS4]),
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, G4]), (D3, [G3, B3, D4], [D3, G3, B3, D4, G4, D4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, E4]), (B2, [G3, B3, D4], [B2, G3, B3, D4, G4, D4]),
        (A2, [A3, C4, FS4], [A2, E3, C4, D4, FS4, A4]), (G2, [G3, B3, D4], [G3, B3, D4, G4, B4, D5]),
    ];
    const SEC_B: [(u8, [u8; 3], [u8; 6]); 8] = [
        (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, E5]), (B2, [FS3, B3, D4], [B2, FS3, B3, D4, FS4, B4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, C5]), (G2, [G3, B3, D4], [G2, D3, G3, B3, D4, G4]),
        (A2, [A3, C4, E4], [A2, E3, A3, C4, E4, A4]), (E2, [G3, B3, E4], [E3, B3, E4, G4, B4, G4]),
        (C3, [G3, C4, E4], [C3, G3, C4, E4, G4, C5]), (D2, [FS3, A3, C4], [D3, A3, D4, FS4, A4, C5]),
    ];
    const PHRASES: [(Inst, &[Phrase]); 8] = [
        (Flute, &[
            (0.0, 0.92, D5, 0.84), (1.0, 0.46, B4, 0.72), (1.5, 0.46, D5, 0.78), (2.0, 0.92, G5, 0.90), (3.0, 1.40, FS5, 0.86), (4.5, 0.46, E5, 0.74),
            (5.0, 0.92, D5, 0.80), (6.0, 0.92, E5, 0.84), (7.0, 0.46, B4, 0.70), (7.5, 0.46, G4, 0.68), (8.0, 0.92, B4, 0.78), (9.0, 1.85, D5, 0.82),
            (11.0, 0.90, B4, 0.72), (12.0, 0.92, C5, 0.84), (13.0, 0.46, E5, 0.78), (13.5, 0.46, G5, 0.86), (14.0, 0.92, E5, 0.80), (15.0, 0.92, D5, 0.82),
            (16.0, 0.46, B4, 0.72), (16.5, 0.46, G4, 0.70), (17.0, 0.92, B4, 0.78), (18.0, 0.92, C5, 0.82), (19.0, 0.46, B4, 0.74), (19.5, 0.46, A4, 0.72),
            (20.0, 0.92, G4, 0.74), (21.0, 2.30, A4, 0.80),
        ]),
        (Celesta, &[(22.0, 1.5, D6, 0.62), (22.5, 1.5, FS6, 0.68), (23.0, 1.8, A6, 0.74), (23.5, 1.5, FS6, 0.56)]),
        (Flute, &[
            (24.0, 0.92, D5, 0.88), (25.0, 0.46, B4, 0.75), (25.5, 0.46, D5, 0.80), (26.0, 0.92, G5, 0.92), (27.0, 0.92, A5, 0.92), (28.0, 0.46, G5, 0.80),
            (28.5, 0.46, FS5, 0.78), (29.0, 0.92, D5, 0.82), (30.0, 0.92, E5, 0.86), (31.0, 0.46, G5, 0.82), (31.5, 0.46, B5, 0.94), (32.0, 0.92, A5, 0.88),
            (33.0, 1.85, G5, 0.90), (35.0, 0.90, D5, 0.78), (36.0, 0.92, E5, 0.88), (37.0, 0.46, G5, 0.84), (37.5, 0.46, C6, 0.92), (38.0, 0.92, B5, 0.86),
            (39.0, 0.92, A5, 0.84), (40.0, 0.46, G5, 0.80), (40.5, 0.46, E5, 0.76), (41.0, 0.92, D5, 0.80), (42.0, 0.92, E5, 0.82), (43.0, 0.46, G5, 0.80),
            (43.5, 0.46, FS5, 0.82), (44.0, 0.92, A5, 0.86), (45.0, 2.40, G5, 0.88),
        ]),
        (Celesta, &[
            (26.0, 1.6, B5, 0.52), (27.0, 1.6, D6, 0.56), (31.5, 1.5, G6, 0.58), (33.0, 1.8, B5, 0.54),
            (37.5, 1.6, E6, 0.60), (45.0, 2.2, G6, 0.62), (46.0, 1.8, B6, 0.56), (47.0, 1.6, D6, 0.48),
        ]),
        (Celesta, &[
            (48.0, 1.3, B5, 0.78), (49.0, 1.1, G5, 0.68), (49.5, 1.1, B5, 0.72), (50.0, 1.4, E6, 0.84), (51.0, 1.5, D6, 0.80), (52.5, 1.1, B5, 0.68),
            (53.0, 1.3, FS5, 0.70), (54.0, 1.3, G5, 0.76), (55.0, 1.1, C6, 0.80), (55.5, 1.1, E6, 0.84), (56.0, 1.4, G6, 0.86), (57.0, 1.8, D6, 0.80),
            (58.5, 1.2, B5, 0.66), (59.0, 1.2, G5, 0.64), (62.0, 1.5, C6, 0.56), (65.0, 1.5, B5, 0.56), (68.0, 1.6, E6, 0.64), (70.5, 1.4, FS6, 0.62),
            (71.0, 1.5, A6, 0.68), (71.5, 1.4, D6, 0.54),
        ]),
        (Flute, &[
            (60.0, 0.92, E5, 0.82), (61.0, 0.46, FS5, 0.78), (61.5, 0.46, G5, 0.82), (62.0, 0.92, A5, 0.88), (63.0, 0.92, B5, 0.90), (64.0, 0.46, A5, 0.82),
            (64.5, 0.46, G5, 0.78), (65.0, 0.92, FS5, 0.80), (66.0, 0.92, E5, 0.84), (67.0, 0.46, G5, 0.84), (67.5, 0.46, C6, 0.92), (68.0, 0.92, B5, 0.88),
            (69.0, 1.38, A5, 0.88), (70.5, 0.46, G5, 0.78), (71.0, 0.90, FS5, 0.82),
        ]),
        (Flute, &[
            (72.0, 0.92, D5, 0.90), (73.0, 0.46, B4, 0.78), (73.5, 0.46, D5, 0.84), (74.0, 0.92, G5, 0.95), (75.0, 0.92, A5, 0.94), (76.0, 0.46, G5, 0.84),
            (76.5, 0.46, FS5, 0.82), (77.0, 0.92, D5, 0.84), (78.0, 0.92, E5, 0.88), (79.0, 0.46, G5, 0.86), (79.5, 0.46, B5, 0.96), (80.0, 0.92, A5, 0.90),
            (81.0, 1.85, G5, 0.92), (83.0, 0.90, D5, 0.80), (84.0, 0.92, E5, 0.90), (85.0, 0.46, G5, 0.86), (85.5, 0.46, C6, 0.94), (86.0, 0.92, B5, 0.88),
            (87.0, 0.92, A5, 0.86), (88.0, 0.46, G5, 0.82), (88.5, 0.46, B5, 0.88), (89.0, 0.92, D5, 0.80), (90.0, 0.92, E5, 0.84), (91.0, 0.46, G5, 0.82),
            (91.5, 0.46, FS5, 0.84), (92.0, 0.92, A5, 0.86), (93.0, 2.55, G5, 0.86),
        ]),
        (Celesta, &[
            (72.0, 1.4, G6, 0.56), (74.0, 1.5, B6, 0.62), (75.0, 1.5, FS6, 0.56), (78.0, 1.5, G6, 0.58), (81.0, 1.8, D6, 0.58), (84.0, 1.5, G6, 0.60),
            (87.0, 1.5, D6, 0.56), (90.0, 1.4, C6, 0.56), (91.5, 1.4, D6, 0.58), (93.0, 2.6, B6, 0.66), (94.0, 2.4, G6, 0.62), (95.0, 1.8, D6, 0.48),
        ]),
    ];
    let mut notes = Vec::with_capacity(640);
    let mut add = |bar: usize, bass: u8, ch: [u8; 3], arp: [u8; 6], pizz: bool, str_: bool, vs: f32| {
        let b = bar as f32 * 3.0;
        notes.push((CelloPizz, b, 1.4, bass, 0.92 * vs));
        if pizz {
            for (off, v) in [(1.0_f32, 0.62 * vs), (2.0, 0.50 * vs)] {
                for (ci, &m) in ch.iter().enumerate() { notes.push((StringsPizz, b + off + ci as f32 * 0.012, 0.75, m, v)); }
            }
        }
        for (i, &m) in arp.iter().enumerate() {
            notes.push((Harp, b + i as f32 * 0.5, 2.6, m, match i { 0 => 0.78, 2 | 4 => 0.60, _ => 0.50 } * vs));
        }
        if str_ {
            notes.push((StringsLegato, b, 3.0, ch[0], 0.55 * vs));
            notes.push((StringsLegato, b, 3.0, ch[2], 0.45 * vs));
        }
    };
    for (i, &(b, c, a)) in SEC_A.iter().enumerate() { add(i, b, c, a, true, false, 0.90); }
    for (i, &(b, c, a)) in SEC_A2.iter().enumerate() { add(8 + i, b, c, a, true, i >= 4, 0.95); }
    for (i, &(b, c, a)) in SEC_B.iter().enumerate() { add(16 + i, b, c, a, i >= 4, true, 0.86); }
    for (i, &(b, c, a)) in SEC_A2.iter().enumerate() { add(24 + i, b, c, a, i != 7, true, 1.0); }
    for (inst, seq) in PHRASES { push_phrase(&mut notes, inst, seq); }
    notes
}

#[rustfmt::skip]
fn score_hearthlight_lullaby() -> Vec<Note> {
    use pitch::*;
    use Inst::*;
    const SEC_A: [(u8, [u8; 6], [u8; 2]); 8] = [
        (F2, [F3, C4, F4, A4, C5, A4], [F3, A3]), (E2, [C3, G3, C4, E4, G4, E4], [E3, G3]),
        (D2, [D3, A3, D4, F4, A4, F4], [D3, A3]), (A2, [A3, E4, G4, A4, C5, A4], [A3, E4]),
        (BB2, [BB3, F4, A4, BB4, D5, A4], [BB3, D4]), (A2, [F3, C4, F4, A4, C5, A4], [A3, C4]),
        (G2, [G3, D4, F4, G4, BB4, G4], [G3, BB3]), (C3, [C3, G3, BB3, E4, G4, E4], [C3, G3]),
    ];
    const SEC_B: [(u8, [u8; 6], [u8; 2]); 8] = [
        (D2, [D3, A3, D4, F4, A4, F4], [D3, F3]), (A2, [A3, E4, A4, C5, E5, C5], [A3, C4]),
        (BB2, [BB3, F4, BB4, D5, F5, D5], [BB3, D4]), (F2, [F3, C4, F4, A4, C5, A4], [F3, A3]),
        (G2, [G3, D4, G4, BB4, D5, BB4], [G3, BB3]), (D2, [D3, A3, C4, F4, A4, F4], [D3, A3]),
        (BB2, [BB3, F4, BB4, D5, F5, D5], [BB3, F4]), (C3, [C3, G3, C4, E4, G4, BB4], [C3, G3]),
    ];
    const PHRASES: [(Inst, &[Phrase]); 4] = [
        (Celesta, &[
            (0.0, 2.2, A5, 0.74), (1.5, 1.4, C6, 0.70), (2.0, 1.8, F6, 0.80), (3.0, 2.2, E6, 0.76), (5.0, 1.8, C6, 0.66), (6.0, 2.0, D6, 0.74),
            (7.5, 1.4, C6, 0.66), (8.0, 1.8, A5, 0.68), (9.0, 2.4, C6, 0.70), (12.0, 2.0, D6, 0.76), (13.5, 1.4, F6, 0.78), (14.0, 1.8, D6, 0.72),
            (15.0, 2.2, C6, 0.74), (17.0, 1.8, A5, 0.64), (18.0, 2.0, BB5, 0.72), (19.5, 1.4, A5, 0.66), (20.0, 1.8, G5, 0.66), (21.0, 2.6, G5, 0.64),
            (22.5, 2.0, C6, 0.56),
        ]),
        (Flute, &[
            (24.0, 1.9, A5, 0.62), (26.0, 0.95, F5, 0.54), (27.0, 1.9, E5, 0.58), (29.0, 0.95, A5, 0.60), (30.0, 1.9, BB5, 0.66), (32.0, 0.95, A5, 0.60),
            (33.0, 2.4, A5, 0.62), (36.0, 1.4, G5, 0.60), (37.5, 0.48, A5, 0.56), (38.0, 0.95, BB5, 0.64), (39.0, 1.9, A5, 0.62), (41.0, 0.95, F5, 0.54),
            (42.0, 1.9, G5, 0.60), (44.0, 0.95, A5, 0.58), (45.0, 2.5, G5, 0.58),
        ]),
        (Celesta, &[(28.0, 2.0, E6, 0.48), (34.0, 2.2, F6, 0.52), (35.0, 2.0, C6, 0.44), (40.0, 2.0, D6, 0.48), (46.0, 2.2, E6, 0.50), (47.0, 2.0, C6, 0.46)]),
        (Celesta, &[
            (48.0, 2.2, A5, 0.74), (49.5, 1.4, C6, 0.70), (50.0, 1.8, F6, 0.80), (51.0, 2.2, E6, 0.74), (53.0, 1.8, C6, 0.66), (54.0, 2.0, D6, 0.74),
            (55.5, 1.4, C6, 0.66), (56.0, 1.8, A5, 0.68), (57.0, 2.4, C6, 0.68), (60.0, 2.0, D6, 0.74), (61.5, 1.4, F6, 0.76), (62.0, 1.8, D6, 0.70),
            (63.0, 2.2, C6, 0.72), (65.0, 1.8, A5, 0.64), (66.0, 1.9, G5, 0.68), (67.5, 1.5, A5, 0.64), (68.0, 1.8, G5, 0.66), (69.0, 3.2, F5, 0.72),
            (70.0, 3.0, C6, 0.58), (71.0, 2.6, F6, 0.56),
        ]),
    ];
    let mut notes = Vec::with_capacity(420);
    let mut add = |bar: usize, bass: u8, arp: [u8; 6], pad: [u8; 2], with_pad: bool| {
        let b = bar as f32 * 3.0;
        notes.push((Harp, b, 3.4, bass, 0.72));
        for (i, &m) in arp.iter().enumerate() {
            notes.push((Harp, b + i as f32 * 0.5, 3.0, m, if i == 0 { 0.62 } else { 0.44 + (i % 2) as f32 * 0.06 }));
        }
        if with_pad { for m in pad { notes.push((StringsLegato, b, 3.0, m, 0.42)); } }
    };
    for (i, &(b, a, p)) in SEC_A.iter().enumerate() { add(i, b, a, p, i % 2 == 0 || i >= 4); }
    for (i, &(b, a, p)) in SEC_B.iter().enumerate() { add(8 + i, b, a, p, true); }
    let mut sec_a2 = SEC_A;
    sec_a2[7] = (F2, [F3, C4, F4, A4, C5, F5], [F3, C4]);
    sec_a2[6] = (C3, [G3, C4, E4, G4, BB4, E4], [C3, G3]);
    for (i, &(b, a, p)) in sec_a2.iter().enumerate() { add(16 + i, b, a, p, true); }
    for (inst, seq) in PHRASES { push_phrase(&mut notes, inst, seq); }
    notes
}

#[rustfmt::skip]
fn score_sunshower_gavotte() -> Vec<Note> {
    use pitch::*;
    use Inst::*;
    const PROG: [(u8, [u8; 4], [u8; 8]); 8] = [
        (D2, [D3, FS3, A3, CS4], [D4, A4, CS5, FS5, A5, FS5, CS5, A4]), (B2, [B2, D3, FS3, A3], [B3, FS4, A4, D5, FS5, D5, A4, FS4]),
        (G2, [G3, B3, D4, FS4], [G3, D4, FS4, B4, D5, B4, FS4, D4]), (A2, [A3, CS4, E4, FS4], [A3, E4, FS4, CS5, E5, CS5, A4, E4]),
        (FS2, [FS3, A3, CS4, E4], [FS3, CS4, E4, A4, CS5, A4, E4, CS4]), (B2, [B2, D3, FS3, A3], [B3, FS4, A4, D5, FS5, D5, A4, FS4]),
        (E2, [E3, G3, B3, FS4], [E3, B3, FS4, G4, B4, G4, FS4, B3]), (A2, [A3, D4, E4, G4], [A3, E4, G4, D5, CS5, A4, G4, E4]),
    ];
    const PHRASES: [(Inst, &[Phrase]); 2] = [
        (Celesta, &[
            (0.5, 1.6, FS5, 0.72), (1.5, 1.4, A5, 0.76), (2.5, 1.8, CS6, 0.80), (4.5, 1.6, D6, 0.76), (6.0, 1.6, B5, 0.70), (7.0, 1.4, A5, 0.68),
            (8.5, 1.6, B5, 0.74), (9.5, 1.4, D6, 0.78), (10.5, 1.8, FS6, 0.82), (12.5, 2.0, E6, 0.78), (14.5, 1.6, CS6, 0.70), (16.5, 1.6, A5, 0.72),
            (17.5, 1.4, CS6, 0.76), (18.5, 1.8, E6, 0.78), (20.5, 1.8, D6, 0.76), (22.5, 1.6, B5, 0.70), (24.5, 1.6, G5, 0.72), (25.5, 1.4, B5, 0.76),
            (26.5, 1.8, FS6, 0.80), (28.5, 2.2, E6, 0.76), (30.5, 1.8, D6, 0.70),
        ]),
        (Flute, &[
            (32.0, 1.4, FS5, 0.78), (33.5, 0.48, A5, 0.74), (34.0, 1.8, CS6, 0.84), (36.0, 1.4, D6, 0.82), (37.5, 0.48, CS6, 0.76), (38.0, 1.8, B5, 0.78),
            (40.0, 1.4, B5, 0.80), (41.5, 0.48, D6, 0.82), (42.0, 1.8, FS5, 0.76), (44.0, 2.4, E5, 0.78), (47.0, 0.9, FS5, 0.72), (48.0, 1.4, A5, 0.80),
            (49.5, 0.48, B5, 0.78), (50.0, 1.8, CS6, 0.84), (52.0, 1.4, D6, 0.84), (53.5, 0.48, B5, 0.78), (54.0, 1.8, A5, 0.78), (56.0, 1.4, G5, 0.78),
            (57.5, 0.48, A5, 0.76), (58.0, 1.8, B5, 0.82), (60.0, 1.9, A5, 0.80), (62.0, 1.8, E5, 0.74),
        ]),
    ];
    let mut notes = Vec::with_capacity(420);
    for pass in 0..2 {
        for (i, &(bass, pad, drops)) in PROG.iter().enumerate() {
            let b = (pass * 8 + i) as f32 * 4.0;
            notes.extend([(CelloPizz, b, 1.8, bass, 0.78), (CelloPizz, b + 2.0, 1.5, bass + 7, 0.52)]);
            for (pi, &m) in pad.iter().enumerate() {
                notes.push((StringsLegato, b, 4.0, m, if pi == 0 || pi == 3 { 0.44 } else { 0.34 }));
            }
            for (di, &m) in drops.iter().enumerate() {
                let beat = b + di as f32 * 0.5;
                notes.push((Harp, beat, 2.2, m, if di % 2 == 0 { 0.62 } else { 0.48 }));
                if di == 2 || di == 4 || (pass == 0 && di == 6) { notes.push((Celesta, beat, 1.4, (m + 12).min(B6), 0.54)); }
            }
        }
    }
    for (inst, seq) in PHRASES { push_phrase(&mut notes, inst, seq); }
    notes
}
