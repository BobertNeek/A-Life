//! Editable bind-space skeleton on a fitted Studio mesh. Source vertices and
//! bone pivots share a cage, so edits survive growth without vertex remapping.
//! Bones are addressed by name in scripts. Dense indices are local to a card.
use crate::{math::*, AnimationActivity, BakedMesh, SourceMesh, SpineNode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;
mod edit;
mod inherit;
mod motion;
mod poses;
mod support;
pub(crate) use edit::apply_to_validated;
pub use edit::{apply, apply_stroke, brush_selection, guide, piece_mask, Change, Mask, Primitive};
pub(crate) use inherit::inherit;
pub use inherit::{inheritance, Inheritance};
pub use motion::Transform;
pub(crate) use motion::{Clip, Track};
pub use poses::{PoseClip, PoseKey};
pub use support::{GroundSurface, WalkFit};

type V = [f32; 3];
type Q = [f32; 4];
pub const MAX_BONES: usize = 256;
const IDENTITY: Q = [0., 0., 0., 1.];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bone {
    pub name: String,
    pub parent: Option<u16>,
    /// Absolute pivot in the same space as SourceMesh::vertices.
    pub position: V,
    /// Rest axes in the mesh frame, as XYZ angles in degrees. Zero means
    /// the original mesh axes. Changing them never moves the rest surface.
    #[serde(default, skip_serializing_if = "aligned")]
    pub axes: V,
    /// Local XYZ bend in degrees when the host requests full grip.
    #[serde(default)]
    pub flex: V,
}

fn aligned(axes: &V) -> bool {
    *axes == [0.; 3]
}

impl Bone {
    pub fn basis(&self) -> Q {
        quat_from_euler_xyz(self.axes.map(f32::to_radians))
    }

    // The native skin palette acts on absolute rest points. Express the
    // local bend in that frame before combining it with parent motion.
    fn bend(&self, degrees: V) -> Q {
        let local = quat_from_euler_xyz(degrees.map(f32::to_radians));
        if aligned(&self.axes) || degrees == [0.; 3] {
            return local;
        }
        let frame = self.basis();
        let [x, y, z, w] = frame;
        quat_normalize(quat_mul(quat_mul(frame, local), [-x, -y, -z, w]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

impl Weights {
    pub fn rigid(bone: u16) -> Self {
        Self { joints: [bone, 0, 0, 0], weights: [1., 0., 0., 0.] }
    }
    pub fn influence(&self, bone: u16) -> f32 {
        self.iter().filter(|&(b, _)| b == bone).fold(0., |sum, (_, w)| sum + w)
    }
    pub fn iter(&self) -> impl Iterator<Item = (u16, f32)> {
        self.joints.into_iter().zip(self.weights).filter(|&(_, w)| w > 0.)
    }
    /// The joint and share used by both Studio's surface picker and the finish mask.
    pub fn dominant(&self) -> Option<(u16, f32)> {
        self.iter().max_by(|a, b| a.1.total_cmp(&b.1))
    }
    // Retain the four strongest distinct influences. The index breaks ties
    // so a child's document does not depend on platform or traversal order.
    fn combine(values: impl IntoIterator<Item = (u16, f32)>) -> Self {
        let mut merged = Vec::<(u16, f32)>::new();
        for (j, w) in values {
            if w <= 0. {
                continue;
            }
            if let Some(v) = merged.iter_mut().find(|(b, _)| *b == j) {
                v.1 += w;
            } else {
                merged.push((j, w));
            }
        }
        merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        merged.truncate(4);
        let sum: f32 = merged.iter().map(|v| v.1).sum();
        if sum <= 0. {
            return Self::rigid(0);
        }
        let mut dst = Self { joints: [0; 4], weights: [0.; 4] };
        for (i, (j, w)) in merged.into_iter().enumerate() {
            dst.joints[i] = j;
            dst.weights[i] = w / sum;
        }
        dst
    }
    fn blend(&self, other: &Self, t: f32) -> Self {
        Self::combine(self.iter().map(|(i, w)| (i, w * (1. - t))).chain(other.iter().map(|(i, w)| (i, w * t))))
    }
    /// Pin the painted joint even if the other four weights used to be larger.
    fn paint(&mut self, bone: u16, fallback: u16, value: f32) {
        let mut others = Self::combine(self.iter().filter(|(i, _)| *i != bone));
        if self.iter().all(|(i, _)| i == bone) {
            others = Self::rigid(fallback);
        }
        if value == 0. {
            *self = others;
            return;
        }
        let sum = others.weights[..3].iter().sum::<f32>();
        *self = Self::combine(
            std::iter::once((bone, value)).chain(others.iter().take(3).map(|(i, w)| (i, (1. - value) * w / sum))),
        );
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rig {
    pub bones: Vec<Bone>,
    /// Bend gestures and undo entries share vertex data until a brush or
    /// topology edit actually changes an influence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skin: Arc<Vec<Weights>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emission: Arc<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) clips: Vec<Clip>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub animations: Vec<PoseClip>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surfaces: Arc<Vec<Option<crate::SurfaceTexture>>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub procedural: bool,
    /// Ends of captured locomotion chains. Renaming an ankle must not
    /// change the stance of a growing quadruped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) feet: Vec<u16>,
}

impl Rig {
    pub fn index(&self, name: &str) -> Result<usize, String> {
        self.bones.iter().position(|b| b.name == name).ok_or_else(|| format!("Unknown bone {name}"))
    }
    pub fn validate(&self, source: &SourceMesh) -> Result<(), String> {
        let n = self.bones.len();
        if !(1..=MAX_BONES).contains(&n)
            || self.skin.len() != source.vertices.len()
            || source.colors.len() != self.skin.len()
            || self.clips.len() > 2
            || (!self.emission.is_empty() && self.emission.len() != self.skin.len())
            || self.emission.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(format!("A rig needs 1–{MAX_BONES} bones and exactly one skin entry and pigment per vertex"));
        }
        if !self.surfaces.is_empty() && self.surfaces.len() != self.skin.len() {
            return Err("Expected one finish per vertex".into());
        }
        let mut seen = BTreeSet::new();
        if self.feet.iter().any(|&j| j == 0 || j as usize >= n || !seen.insert(j)) {
            return Err("Each captured foot must identify a different limb joint.".into());
        }
        let mut names = BTreeSet::new();
        if self.animations.iter().filter(|a| a.eyelids).count() > 1
            || self.animations.iter().filter(|a| a.walk).count() > 1
            || self.animations.iter().filter(|a| a.greet).count() > 1
            || self.animations.iter().any(|a| u8::from(a.walk) + u8::from(a.eyelids) + u8::from(a.greet) > 1)
        {
            return Err("Choose separate clips for walking, blinking and greeting, one per activity.".into());
        }
        if self.animations.len() > 32 || self.animations.iter().any(|a| !a.valid(n) || !names.insert(&a.name)) {
            return Err("Use up to 32 uniquely named clips, 1–64 bytes each, with up to 128 ordered keys per clip. Walk, Greet and Flex are reserved.".into());
        }
        let mut names = BTreeSet::new();
        for (i, b) in self.bones.iter().enumerate() {
            if b.name.trim().is_empty()
                || b.name.len() > 160
                || b.name.chars().any(char::is_control)
                || !names.insert(&b.name)
            {
                return Err("Give every bone a unique, nonempty name of up to 160 bytes".into());
            }
            if !all_finite(b.position)
                || b.position.iter().any(|x| x.abs() > 8.)
                || b.flex.iter().chain(&b.axes).any(|x| !(-180.0..=180.).contains(x))
            {
                return Err(format!("{} is outside the eight metre workspace or the ±180° bend range", b.name));
            }
            if b.parent.is_none() != (i == 0) || b.parent.is_some_and(|p| p as usize >= n) {
                return Err(format!("{} has an invalid parent", b.name));
            }
        }
        self.order()?;
        for (i, weights) in self.skin.iter().enumerate() {
            if weights.joints.iter().any(|&j| j as usize >= n)
                || weights.weights.iter().any(|w| !(0.0..=1.).contains(w))
                || (weights.weights.iter().sum::<f32>() - 1.).abs() > 1e-5
                || (0..4).any(|k| {
                    weights.weights[k] > 0.
                        && (0..k).any(|j| weights.weights[j] > 0. && weights.joints[k] == weights.joints[j])
                })
            {
                return Err(format!("Invalid joint or skin weights on vertex {i}"));
            }
        }
        if self.clips.iter().any(|clip| !clip.valid(n))
            || (self.clips.len() == 2 && self.clips[0].walk == self.clips[1].walk)
        {
            return Err("Invalid captured motion".into());
        }
        Ok(())
    }

    /// Parent-first traversal. Reparenting leaves vertex and bone IDs intact.
    pub fn order(&self) -> Result<Vec<usize>, String> {
        let mut children = vec![Vec::new(); self.bones.len()];
        for (i, b) in self.bones.iter().enumerate().skip(1) {
            let p = b.parent.ok_or("Missing parent")? as usize;
            children.get_mut(p).ok_or("Unknown parent")?.push(i);
        }
        let mut order = vec![0];
        let mut cursor = 0;
        while cursor < order.len() {
            order.extend_from_slice(children.get(order[cursor]).ok_or("Missing root")?);
            cursor += 1;
        }
        if order.len() != self.bones.len() {
            return Err("A joint cannot be parented to its own branch".into());
        }
        Ok(order)
    }

    /// The selected joint and all its descendants, in stored bone order.
    pub fn branch_mask(&self, joint: usize) -> Result<Vec<bool>, String> {
        if joint >= self.bones.len() {
            return Err("Unknown joint".into());
        }
        let mut mask = vec![false; self.bones.len()];
        for k in self.order()? {
            mask[k] = k == joint || self.bones[k].parent.is_some_and(|p| mask[p as usize]);
        }
        Ok(mask)
    }

    pub fn rest(&self, source: &SourceMesh, nodes: &[SpineNode]) -> Vec<V> {
        self.bones.iter().map(|b| source.bind_point(b.position, nodes).0).collect()
    }
    pub fn bind_mesh(&self, mesh: &mut BakedMesh) {
        if mesh.positions.len() != self.skin.len() {
            return;
        }
        mesh.joint_indices.clear();
        mesh.joint_weights.clear();
        mesh.joint_indices.extend(self.skin.iter().map(|v| v.joints));
        mesh.joint_weights.extend(self.skin.iter().map(|v| v.weights));
        mesh.emission.clone_from(&self.emission);
    }
    pub(crate) fn hash_design(&self, h: &mut blake3::Hasher) {
        h.update(b"fitted_rig_v1");
        h.update(&(self.bones.len() as u32).to_le_bytes());
        for b in &self.bones {
            h.update(&(b.name.len() as u32).to_le_bytes());
            h.update(b.name.as_bytes());
            h.update(&b.parent.unwrap_or(u16::MAX).to_le_bytes());
            for x in b.position.into_iter().chain(b.flex) {
                h.update(&x.to_le_bytes());
            }
            if !aligned(&b.axes) {
                h.update(b"rest_axes");
                for x in b.axes {
                    h.update(&x.to_le_bytes());
                }
            }
        }
        if self.procedural {
            h.update(b"procedural_growth");
        }
        if !self.feet.is_empty() {
            h.update(b"foot_joints");
            h.update(&(self.feet.len() as u32).to_le_bytes());
            for j in &self.feet {
                h.update(&j.to_le_bytes());
            }
        }
        if !self.animations.is_empty() {
            h.update(b"pose_keys");
            for c in &self.animations {
                c.hash(h);
            }
        }
        self.hash_skin(h);
        h.update(&(self.clips.len() as u32).to_le_bytes());
        for clip in &self.clips {
            clip.hash(h);
        }
    }

    /// Only the vertex attributes require a different mesh. Rest pivots,
    /// hierarchy and bend angles are applied by the animation system.
    pub fn hash_skin(&self, h: &mut blake3::Hasher) {
        if !self.surfaces.is_empty() {
            h.update(b"rig_finishes");
            for s in self.surfaces.iter() {
                h.update(&[s.map_or(255, |v| v as u8)]);
            }
        }
        h.update(&(self.skin.len() as u32).to_le_bytes());
        for v in self.skin.iter() {
            for j in v.joints {
                h.update(&j.to_le_bytes());
            }
            for w in v.weights {
                h.update(&w.to_le_bytes());
            }
        }
        h.update(&(self.emission.len() as u32).to_le_bytes());
        for v in self.emission.iter() {
            h.update(&v.to_le_bytes());
        }
    }
}
