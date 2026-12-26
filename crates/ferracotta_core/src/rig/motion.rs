//! The GLB writer and Bevy use the same local poses. A track stores offsets
//! from the bind pose so moving a pivot never snaps it back to its old rest.
use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Track {
    pub(crate) bone: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) offsets: Vec<V>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) rotations: Vec<Q>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Clip {
    pub(crate) walk: bool,
    pub(crate) duration: f32,
    pub(crate) tracks: Vec<Track>,
}

impl Clip {
    pub(super) fn valid(&self, count: usize) -> bool {
        let mut seen = BTreeSet::new();
        (0.01..=60.).contains(&self.duration)
            && self.tracks.len() <= count
            && self.tracks.iter().all(|t| {
                (t.bone as usize) < count
                    && seen.insert(t.bone)
                    && t.offsets.len() <= 120
                    && t.rotations.len() <= 120
                    && t.offsets.iter().flatten().all(|v| (-32.0..=32.).contains(v))
                    && t.rotations.iter().all(|q| (0.999..=1.001).contains(&q.iter().map(|c| c * c).sum::<f32>()))
            })
    }
    pub(super) fn hash(&self, h: &mut blake3::Hasher) {
        h.update(&[self.walk as u8]);
        h.update(&self.duration.to_le_bytes());
        for t in &self.tracks {
            h.update(&t.bone.to_le_bytes());
            h.update(&[t.offsets.len() as u8, t.rotations.len() as u8]);
            for k in t.offsets.iter().flatten().chain(t.rotations.iter().flatten()) {
                h.update(&k.to_le_bytes());
            }
        }
    }
}

/// Rotate a bind vertex first, then translate. All units are creature-local.
#[derive(Debug, Clone, Copy)]
pub struct Transform {
    pub translation: V,
    pub rotation: Q,
}
impl Transform {
    pub fn point(&self, p: V) -> V {
        add(quat_rotate(self.rotation, p), self.translation)
    }
}
fn sample<const N: usize>(keys: &[[f32; N]], t: f32, default: [f32; N]) -> [f32; N] {
    if keys.is_empty() {
        return default;
    }
    let x = t * (keys.len() - 1) as f32;
    let a = keys[x as usize];
    let b = keys[(x as usize + 1).min(keys.len() - 1)];
    let flip = N == 4 && a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() < 0.;
    std::array::from_fn(|i| lerp(a[i], if flip { -b[i] } else { b[i] }, x.fract()))
}

impl Rig {
    /// Length of the captured walk cycle. Hosts that drive steps by distance
    /// can advance both the feet and support sampling by the same phase.
    pub fn walk_duration(&self) -> Option<f32> {
        self.clips.iter().find(|c| c.walk).map(|c| c.duration)
    }

    pub(crate) fn locals(&self, rest: &[V], activity: AnimationActivity, time: f32, flex: f32) -> Vec<Transform> {
        let mut result: Vec<_> = self
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| Transform {
                translation: b.parent.map_or(rest[i], |p| sub(rest[i], rest[p as usize])),
                rotation: IDENTITY,
            })
            .collect();
        if let Some(clip) = self.clips.iter().find(|c| {
            matches!((c.walk, activity), (true, AnimationActivity::Moving) | (false, AnimationActivity::Signaling))
        }) {
            let t = time.rem_euclid(clip.duration) / clip.duration;
            for tr in &clip.tracks {
                let i = tr.bone as usize;
                // The actor (or exported root) owns locomotion and ground
                // alignment. Applying a captured root here would double them.
                if i == 0 {
                    continue;
                }
                let b = &self.bones[i];
                let dist = b.parent.map_or(0., |p| distance(b.position, self.bones[p as usize].position));
                let ratio = if dist > 0.0001 { (len(result[i].translation) / dist).clamp(0.1, 4.) } else { 1. };
                result[i].translation = add(result[i].translation, scale(sample(&tr.offsets, t, [0.; 3]), ratio));
                result[i].rotation = quat_normalize(sample(&tr.rotations, t, IDENTITY));
            }
        }
        if flex > 0. {
            for (r, b) in result.iter_mut().zip(&self.bones) {
                let bend = b.bend(b.flex.map(|v| v * flex.min(1.)));
                r.rotation = quat_normalize(quat_mul(r.rotation, bend));
            }
        }
        result
    }

    /// Measure support on the same weighted surface as the visible rig. The
    /// generic cage can move independently of the captured legs and feet.
    pub(crate) fn support(
        &self,
        source: &SourceMesh,
        nodes: &[SpineNode],
        up: V,
        activity: AnimationActivity,
        time: f32,
    ) -> f32 {
        let active = matches!(
            activity,
            AnimationActivity::Moving | AnimationActivity::Signaling | AnimationActivity::Interacting
        );
        let palette = if active {
            let grip = if activity == AnimationActivity::Interacting { 0.8 } else { 0. };
            self.palette(&self.rest(source, nodes), activity, time, grip)
        } else {
            vec![]
        };
        source
            .contacts
            .iter()
            .filter_map(|&index| {
                let i = index as usize;
                let p = source.fitted_position(*source.vertices.get(i)?, nodes);
                if palette.is_empty() {
                    return Some(dot(p, up));
                }
                let skin = self.skin.get(i)?;
                Some(skin.iter().map(|(joint, w)| w * dot(palette[joint as usize].point(p), up)).sum())
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// Evaluate one skin palette. Bevy uses this directly, and the Studio
    /// overlay uses it to draw handles in the animated position.
    pub fn palette(&self, rest: &[V], activity: AnimationActivity, time: f32, flex: f32) -> Vec<Transform> {
        if rest.len() != self.bones.len() || !time.is_finite() || !flex.is_finite() {
            return Vec::new();
        }
        let Ok(order) = self.order() else { return Vec::new() };
        let out = self.locals(rest, activity, time, flex);
        Self::globalize(rest, &self.bones, &order, out)
    }
    pub fn clip_palette(&self, rest: &[V], name: &str, time: f32) -> Option<Vec<Transform>> {
        if rest.len() != self.bones.len() || !time.is_finite() {
            return None;
        }
        let clip = self.animations.iter().find(|c| c.name == name)?;
        let order = self.order().ok()?;
        let mut out = self.locals(rest, AnimationActivity::Idle, 0., 0.);
        for ((p, v), b) in out.iter_mut().zip(clip.sample(time)).zip(&self.bones) {
            p.rotation = b.bend(v);
        }
        Some(Self::globalize(rest, &self.bones, &order, out))
    }
    fn globalize(rest: &[V], bones: &[Bone], order: &[usize], mut out: Vec<Transform>) -> Vec<Transform> {
        for &i in order {
            if let Some(parent) = bones[i].parent {
                let p = out[parent as usize];
                out[i].translation = p.point(out[i].translation);
                out[i].rotation = quat_normalize(quat_mul(p.rotation, out[i].rotation));
            }
        }
        for (m, &p) in out.iter_mut().zip(rest) {
            m.translation = sub(m.translation, quat_rotate(m.rotation, p));
        }
        out
    }
}
