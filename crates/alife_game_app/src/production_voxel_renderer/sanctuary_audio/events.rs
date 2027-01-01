//! Compare consecutive committed snapshots, never infer a death from a missing row.
use super::super::PresentationFrames;
use super::*;
use bevy::prelude::{Entity, Vec2, World};
use classical_soundtrack::Occasion;
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Theme = (Occasion, bool);
#[derive(Component)]
struct Interlude;

#[derive(Default, Resource)]
pub(super) struct Conductor {
    pub(super) samples: BTreeMap<Theme, Arc<[f32]>>,
    previous: BTreeSet<u64>,
    separated: BTreeMap<(u64, u64), u64>,
    tick: Option<u64>,
    alarm: bool,
    cooldown: f32,
    remaining: f32,
    dip: f32,
}
impl Conductor {
    pub(super) fn bed_gain(&self) -> f32 {
        1. - 0.68 * self.dip
    }

    fn observe(&mut self, frame: &crate::bevy_shell::LiveBrainPresentationFrame) -> Option<Theme> {
        use Occasion::*;
        let now = frame.authoritative_world_tick.raw();
        if self.tick == Some(now) {
            return None;
        }
        let last = self.tick.replace(now);
        let seed = last.is_none_or(|t| now < t);
        if seed {
            self.separated.clear();
        }
        let mut current = BTreeSet::new();
        let mut family = Vec::new();
        let mut event = None;
        let mut threat = false;
        for row in frame.organisms() {
            let id = row.organism_id.raw();
            let line = row.genome.lineage_id.raw();
            // Lineage IDs are hashed per world. Inherited scent gives both
            // founder pairs distinct contours and keeps the theme in descendants.
            let alt = row.genome.kin_scent.as_ref().map_or(line & 1 != 0, |loci| {
                let scent = loci.expressed();
                scent[0] + scent[1] < scent[2] + scent[3]
            });
            if !row.lifecycle.is_alive() {
                if self.previous.contains(&id) {
                    event = Some((Loss, alt));
                }
                continue;
            }
            current.insert(id);
            if !self.previous.contains(&id) && last.is_some_and(|t| row.birth_tick.raw() >= t) {
                event = event.max(Some((Birth, alt)));
            }
            let fear = row.biochemistry.homeostasis.drives.fear;
            if fear > if self.alarm { 0.48 } else { 0.78 } {
                threat = true;
                if !self.alarm {
                    event = event.max(Some((Alarm, alt)));
                }
            }
            let pos = Vec2::new(row.object.position.x, row.object.position.z);
            for &(peer, clan, at) in &family {
                if clan != line {
                    continue;
                }
                let pair = (id.min(peer), id.max(peer));
                let d = pos.distance_squared(at);
                if d > 144. {
                    self.separated.entry(pair).or_insert(now);
                } else if d < 4. && self.separated.remove(&pair).is_some_and(|t| now.saturating_sub(t) >= 200) {
                    event = event.max(Some((Reunion, alt)));
                }
            }
            family.push((id, line, pos));
        }
        self.separated.retain(|(a, b), _| current.contains(a) && current.contains(b));
        self.previous = current;
        self.alarm = threat;
        if seed {
            None
        } else {
            event
        }
    }
}

pub(super) fn reset(world: &mut World) {
    if let Some(mut score) = world.get_resource_mut::<Conductor>() {
        let samples = std::mem::take(&mut score.samples);
        *score = Conductor { samples, ..Default::default() };
    }
    let old: Vec<_> = world.query_filtered::<Entity, With<Interlude>>().iter(world).collect();
    for e in old {
        world.despawn(e);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn play(
    mut commands: Commands,
    mut score: ResMut<Conductor>,
    frame: Option<Res<PresentationFrames>>,
    time: Res<Time<bevy::time::Real>>,
    atomics: Res<AudioMixAtomics>,
    mut sounds: ResMut<Assets<ProceduralSound>>,
    settings: Option<Res<super::super::settings_runtime::PlayerSettingsState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let dt = time.delta_secs().min(0.25);
    score.cooldown = (score.cooldown - dt).max(0.);
    score.remaining = (score.remaining - dt).max(0.);
    let (target, rate) = if score.remaining > 0. { (1., 9.) } else { (0., 1.6) };
    score.dip += (target - score.dip) * (1. - (-rate * dt).exp());
    let Some(key) = frame.and_then(|f| score.observe(&f.current)) else { return };
    if score.remaining > 0. || (score.cooldown > 0. && key.0 < Occasion::Birth) {
        return;
    }
    let Some(samples) = score.samples.get(&key).cloned() else { return };
    let default_audio = AudioSettings::default();
    let audio = settings.as_deref().map_or(&default_audio, |s| &s.live_preview().audio);
    let level = effective_bus_gain(audio, AudioBus::Music, windows.iter().next().is_none_or(|w| w.focused));
    if level <= 0.0005 {
        return;
    }
    score.remaining = samples.len() as f32 / (2. * SOUNDTRACK_SAMPLE_RATE_HZ as f32) - 0.28;
    score.cooldown = 18.;
    let gain = ProceduralGain::new(level);
    let handle = sounds.add(ProceduralSound {
        gain: gain.clone(),
        samples,
        sample_rate: SOUNDTRACK_SAMPLE_RATE_HZ,
        channels: CHANNELS,
        looping: false,
        atomics: atomics.clone(),
    });
    commands.spawn((Interlude, AudioBus::Music, gain, AudioPlayer(handle), PlaybackSettings::DESPAWN));
}

#[cfg(test)]
#[test]
fn family_phrases_are_distinct_finite_stereo_with_silent_edges() {
    for event in [Occasion::Birth, Occasion::Reunion, Occasion::Loss, Occasion::Alarm] {
        let a = classical_soundtrack::phrase(event, false);
        assert!(a.len() % 2 == 0 && a.iter().all(|s| s.is_finite() && s.abs() <= 1.));
        assert!(a.iter().any(|s| s.abs() > 0.04));
        assert_eq!((a[0], a[a.len() - 1]), (0., 0.));
        if event != Occasion::Alarm {
            assert_ne!(&a[..], &classical_soundtrack::phrase(event, true)[..]);
        }
    }
}
