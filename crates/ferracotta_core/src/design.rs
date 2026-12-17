//! Portable visual edits. No external asset paths, native handles, or game stats
//! are needed to load a card. Cloning the edit history shares imported geometry.
use crate::{math::*, BakedMesh, BlueprintError, CoatAppearance, SpineNode, SurfaceTexture};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const MAX_STAMPS: usize = 1024;
pub const MAX_SOURCE_VERTICES: usize = 120_000;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrushKind {
    #[default]
    Color,
    Wet,
    Dry,
    Trim,
    Grow,
    Comb,
}

#[derive(Debug, Clone, Copy)]
pub struct FinishMask {
    pub wetness: f32,
    pub angle: f32,
    pub fur: f32,
}
impl Default for FinishMask {
    fn default() -> Self {
        Self { wetness: 0., angle: 0., fur: 1. }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stamp {
    #[serde(default)]
    pub kind: BrushKind,
    /// Radians around the surface normal, for combing.
    #[serde(default)]
    pub angle: f32,
    pub center: [f32; 3],
    pub radius: f32,
    pub rgb: [u8; 3],
    pub strength: f32,
    pub bilateral: bool,
}

/// An evaluated mesh in bind space. The body has a fitted rest spine.
/// Accessories are centered at the local origin and use their part transform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceMesh {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<[u8; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rest: Vec<SpineNode>,
    /// Surface landmarks used to seat a posed model on the floor. Derived
    /// once on import so playback never has to traverse the triangle mesh.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contacts: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyDesign {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<crate::PartTag>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Arc<SourceMesh>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub paint: Vec<Stamp>,
    /// Selections of welded triangles in the fitted model, in draw order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<crate::SurfaceRegion>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PartDesign {
    /// Display label and library classification supplied on import.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<crate::PartTag>,
    /// Reflect local geometry without turning a part upside down.
    pub flipped: bool,
    /// A bend, a flare and a twist in the attachment's local frame.
    pub morph: [f32; 3],
    pub pigment: Option<[u8; 3]>,
    pub surface: Option<SurfaceTexture>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Arc<SourceMesh>>,
}

impl BodyDesign {
    pub fn is_empty(&self) -> bool {
        self.tag.is_none() && self.source.is_none() && self.paint.is_empty() && self.regions.is_empty()
    }
    pub(super) fn validate(&self) -> Result<usize, BlueprintError> {
        if self.tag.as_ref().is_some_and(|t| t.validate().is_err()) {
            return Err(BlueprintError::InvalidSource);
        }
        self.validate_regions()?;
        if self.paint.len() > MAX_STAMPS
            || self.paint.iter().any(|s| {
                !all_finite(s.center)
                    || !(-std::f32::consts::TAU..=std::f32::consts::TAU).contains(&s.angle)
                    || s.center.iter().any(|v| v.abs() > 16.)
                    || !(0.001..=4.).contains(&s.radius)
                    || !(0.0..=1.).contains(&s.strength)
            })
        {
            return Err(BlueprintError::InvalidCoat { field: "paint" });
        }
        self.source.as_ref().map_or(Ok(0), |s| s.validate(true))
    }
    pub fn apply_paint(&self, mesh: &mut BakedMesh) -> Vec<FinishMask> {
        let mut masks = vec![FinishMask::default(); mesh.positions.len()];
        for brush in &self.paint {
            let tint = rgb_u8_to_srgb_f32(brush.rgb);
            for ((&p, color), mask) in mesh.positions.iter().zip(mesh.colors.iter_mut()).zip(&mut masks) {
                let mut d = sub(p, brush.center);
                if brush.bilateral {
                    d[0] = p[0].abs() - brush.center[0].abs();
                }
                let edge = dot(d, d) / (brush.radius * brush.radius);
                if edge >= 1. {
                    continue;
                }
                let coverage = (1. - edge).powi(2) * brush.strength;
                match brush.kind {
                    BrushKind::Color => {
                        for j in 0..3 {
                            color[j] = lerp(color[j], tint[j], coverage);
                        }
                    }
                    BrushKind::Wet | BrushKind::Dry => {
                        mask.wetness = lerp(mask.wetness, if brush.kind == BrushKind::Wet { 1. } else { 0. }, coverage)
                    }
                    BrushKind::Trim | BrushKind::Grow => {
                        mask.fur = lerp(mask.fur, if brush.kind == BrushKind::Grow { 1. } else { 0. }, coverage)
                    }
                    BrushKind::Comb => {
                        let sign = if brush.bilateral && brush.center[0] * p[0] < 0. { -1. } else { 1. };
                        mask.angle = lerp(mask.angle, brush.angle * sign, coverage);
                    }
                }
            }
        }
        masks
    }
}

impl PartDesign {
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }
    pub(super) fn validate(&self, id: u32) -> Result<usize, BlueprintError> {
        if self.tag.as_ref().is_some_and(|t| t.validate().is_err()) {
            return Err(BlueprintError::InvalidAttachment { id, field: "part tag" });
        }
        if self.morph.iter().any(|v| !(-1.0..=1.0).contains(v)) {
            return Err(BlueprintError::InvalidAttachment { id, field: "design.morph" });
        }
        self.source.as_ref().map_or(Ok(0), |s| s.validate(false))
    }

    pub fn coat(&self, base: &CoatAppearance) -> CoatAppearance {
        let mut coat = *base;
        if let Some(rgb) = self.pigment {
            coat.primary_rgb = rgb;
            coat.secondary_rgb = rgb.map(|c| (c as f32 * 0.56) as u8);
            coat.iris_rgb = rgb;
        }
        if let Some(surface) = self.surface {
            coat.surface = surface;
        }
        coat
    }

    pub(crate) fn contact(&self, [x, y, z]: [f32; 3], lo: f32, hi: f32) -> [f32; 3] {
        let [bend, flare, twist] = self.morph;
        let x = if self.flipped { -x } else { x };
        let len = (hi - lo).max(0.005);
        let t = (z - lo) / len;
        let (s, c) = (twist * t * 1.6).sin_cos();
        let k = 1. + flare * t * 0.7;
        [k * (c * x - s * y), k * (s * x + c * y) + bend * len * t * t * 0.7, z]
    }

    pub fn deform(&self, mesh: &mut BakedMesh) {
        if self.flipped {
            *mesh = crate::mirror_baked_mesh_x(mesh);
        }
        if self.morph == [0.; 3] || mesh.is_empty() {
            return;
        }
        let [bend, flare, twist] = self.morph;
        let len = (mesh.bounds_max[2] - mesh.bounds_min[2]).max(0.005);
        for (pos, normal) in mesh.positions.iter_mut().zip(mesh.normals.iter_mut()) {
            let [x, y, z] = *pos;
            let t = (z - mesh.bounds_min[2]) / len;
            let (s, c) = (twist * t * 1.6).sin_cos();
            let k = 1. + flare * t * 0.7;
            let dx = c * x - s * y;
            let dy = s * x + c * y;
            *pos = [k * dx, k * dy + bend * len * t * t * 0.7, z];
            // Inverse transpose of the analytic bend/flare/twist Jacobian.
            let [a, b, h] = *normal;
            let u = (c * a - s * b) / k;
            let v = (s * a + c * b) / k;
            let du = (0.7 * flare * dx - 1.6 * twist * k * dy) / len;
            let dv = (0.7 * flare * dy + 1.6 * twist * k * dx) / len + 1.4 * bend * t;
            *normal = normalize_or([u, v, h - u * du - v * dv], *normal);
        }
        mesh.recompute_bounds();
    }
}

impl SourceMesh {
    /// Refresh after changing bind vertices. Also useful for hand-built models.
    pub fn fit_contacts(&mut self) {
        self.contacts.clear();
        if self.vertices.len() <= 48 {
            self.contacts.extend(0..self.vertices.len() as u32);
            return;
        }
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    if (i, j, k) == (0, 0, 0) {
                        continue;
                    }
                    let direction = [i as f32, j as f32, k as f32];
                    if let Some((index, _)) = self
                        .vertices
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| dot(**a, direction).total_cmp(&dot(**b, direction)))
                    {
                        self.contacts.push(index as u32);
                    }
                }
            }
        }
        self.contacts.sort_unstable();
        self.contacts.dedup();
    }

    pub(crate) fn contact_points(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        self.contacts.iter().filter_map(|&index| self.vertices.get(index as usize).copied())
    }

    pub(crate) fn bind_point(&self, p: [f32; 3], nodes: &[SpineNode]) -> ([f32; 3], f32, usize, f32) {
        let (mut q, mut u, mut joint, mut blend) = (p, 0.5, 0, 0.);
        if nodes.len() >= 2 && self.rest.len() >= 2 {
            let mut best = f32::INFINITY;
            let mut bind = self.rest[0];
            for (i, pair) in self.rest.windows(2).enumerate() {
                let axis = sub(pair[1].position, pair[0].position);
                let t = (dot(sub(p, pair[0].position), axis) / dot(axis, axis).max(1e-9)).clamp(0., 1.);
                let r = interpolate(pair[0], pair[1], t);
                let d = distance(p, r.position);
                if d < best {
                    best = d;
                    bind = r;
                    u = (i as f32 + t) / (self.rest.len() - 1) as f32;
                }
            }
            let floated = u * (nodes.len() - 1) as f32;
            joint = (floated as usize).min(nodes.len() - 2);
            blend = floated - joint as f32;
            let target = interpolate(nodes[joint], nodes[joint + 1], blend);
            let mut delta = sub(p, bind.position);
            for (i, item) in delta.iter_mut().enumerate() {
                *item *= target.stretch[i] * target.radius / (bind.stretch[i] * bind.radius).max(0.001);
            }
            let (sin, cos) = (target.roll_rad - bind.roll_rad).sin_cos();
            q = add(target.position, [delta[0] * cos + delta[2] * sin, delta[1], delta[2] * cos - delta[0] * sin]);
        }

        (q, u, joint, blend)
    }

    /// Preserve the original surface between edits. Evaluate each vertex in
    /// its rest segment, then bind it to the corresponding edited segment.
    /// Normalized segment coordinates also work after inserting a vertebra.
    pub fn bake(&self, nodes: &[SpineNode], coat: &CoatAppearance) -> BakedMesh {
        let mut m = BakedMesh::empty();
        if self.validate(!self.rest.is_empty()).is_err() {
            return m;
        }
        for &p in &self.vertices {
            let (q, u, joint, blend) = self.bind_point(p, nodes);
            m.positions.push(q);
            m.uvs.push([0., u]);
            m.joint_indices.push([joint as u16, if nodes.len() >= 2 { (joint + 1) as u16 } else { 0 }, 0, 0]);
            m.joint_weights.push([1. - blend, blend, 0., 0.]);
        }
        m.normals.resize(m.positions.len(), [0.; 3]);
        for &tri in &self.triangles {
            let [a, b, c] = tri.map(|index| m.positions[index as usize]);
            let n = cross(sub(b, a), sub(c, a));
            if dot(n, n) < 1e-22 {
                continue;
            }
            for i in tri {
                m.normals[i as usize] = add(m.normals[i as usize], n);
            }
            m.indices.extend(tri);
        }
        for n in &mut m.normals {
            *n = normalize_or(*n, [0., 1., 0.]);
        }
        self.colorize(&mut m, coat);
        m.recompute_bounds();
        m
    }

    pub fn colorize(&self, m: &mut BakedMesh, coat: &CoatAppearance) {
        m.colors.clear();
        for (i, &p) in m.positions.iter().enumerate() {
            let mut c = crate::evaluate_coat_color(coat, p, m.normals[i], m.uvs[i][1]);
            if let Some(rgb) = self.colors.get(i) {
                for j in 0..3 {
                    c[j] *= rgb[j] as f32 / 255.;
                }
            }
            m.colors.push(c);
        }
    }

    fn validate(&self, body: bool) -> Result<usize, BlueprintError> {
        let n = self.vertices.len();
        if !(3..=MAX_SOURCE_VERTICES).contains(&n)
            || self.triangles.is_empty()
            || self.triangles.len() > n * 5
            || (!self.colors.is_empty() && self.colors.len() != n)
            || self.vertices.iter().any(|p| !all_finite(*p) || p.iter().any(|c| c.abs() > 8.))
            || self.contacts.len() > 48
            || self.contacts.iter().any(|i| (*i as usize) >= n)
            || self.triangles.iter().flatten().any(|i| (*i as usize) >= n)
            || if body {
                !(2..=crate::blueprint::MAX_SPINE_NODES).contains(&self.rest.len())
            } else {
                !self.rest.is_empty()
            }
            || self.rest.iter().any(|p| {
                !all_finite(p.position)
                    || p.position.iter().any(|v| v.abs() > 4.)
                    || !(0.04..=0.85).contains(&p.radius)
                    || p.stretch.iter().any(|v| !(0.35..=2.75).contains(v))
                    || !p.roll_rad.is_finite()
            })
        {
            return Err(BlueprintError::InvalidSource);
        }
        Ok(n)
    }
    pub fn hash_geometry(&self, h: &mut blake3::Hasher) {
        h.update(&(self.vertices.len() as u32).to_le_bytes());
        for v in self.vertices.iter().flatten() {
            h.update(&v.to_le_bytes());
        }
        h.update(&(self.triangles.len() as u32).to_le_bytes());
        for v in self.triangles.iter().flatten() {
            h.update(&v.to_le_bytes());
        }
        h.update(&(self.contacts.len() as u32).to_le_bytes());
        for index in &self.contacts {
            h.update(&index.to_le_bytes());
        }
        for color in &self.colors {
            h.update(color);
        }
        for p in &self.rest {
            for v in p.position.into_iter().chain(p.stretch).chain([p.radius, p.roll_rad]) {
                h.update(&v.to_le_bytes());
            }
        }
    }
}

fn interpolate(a: SpineNode, b: SpineNode, t: f32) -> SpineNode {
    SpineNode {
        position: lerp3(a.position, b.position, t),
        radius: lerp(a.radius, b.radius, t),
        stretch: lerp3(a.stretch, b.stretch, t),
        roll_rad: lerp(a.roll_rad, b.roll_rad, t),
    }
}
