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
    Airbrush(u8),
    Material(SurfaceTexture, u8),
    Erase(u8),
}

/// Signed steps around a material's authored defaults. Gloss adjusts highlight
/// intensity independently of roughness (highlight width).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FinishSettings {
    pub size: i8,
    pub depth: i8,
    pub gloss: i8,
    pub roughness: i8,
    pub weathering: i8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PaintStyle {
    pub finishes: [FinishSettings; 12],
    pub spacing: i8,
    pub width: i8,
    pub direction: i8,
    pub locks: [bool; 4],
    /// Layer zero lives in BodyDesign::paint for existing cards.
    pub overlays: [Vec<Stamp>; 3],
    pub hidden: [bool; 4],
    pub order: [u8; 4],
}
impl Default for PaintStyle {
    fn default() -> Self {
        Self {
            finishes: Default::default(),
            spacing: 0,
            width: 0,
            direction: 0,
            locks: [false; 4],
            overlays: Default::default(),
            hidden: [false; 4],
            order: [0, 1, 2, 3],
        }
    }
}
impl PaintStyle {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
    fn valid(&self) -> bool {
        let mut order = self.order;
        order.sort_unstable();
        order == [0, 1, 2, 3]
            && (-12..=12).contains(&self.direction)
            && [self.width, self.spacing].into_iter().all(|v| (-8..=8).contains(&v))
            && self.finishes.iter().all(|f| {
                [f.size, f.depth, f.gloss, f.roughness, f.weathering].into_iter().all(|v| (-8..=8).contains(&v))
            })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FinishMask {
    pub material: Option<SurfaceTexture>,
    pub coverage: f32,
    pub wetness: f32,
    pub angle: f32,
    pub fur: f32,
}
impl Default for FinishMask {
    fn default() -> Self {
        Self { material: None, coverage: 0., wetness: 0., angle: 0., fur: 1. }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stamp {
    /// For rigid accessories the center is local to this attachment and side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<(u32, bool)>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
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
    #[serde(skip_serializing_if = "PaintStyle::is_default")]
    pub style: PaintStyle,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<crate::PartTag>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Arc<SourceMesh>>,
    /// Optional artist-authored bones and influences for the fitted body.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rig: Option<Arc<crate::rig::Rig>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub paint: Vec<Stamp>,
    /// Selections of welded triangles in the fitted model, in draw order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<crate::SurfaceRegion>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentFrame {
    #[default]
    Standard,
    Dorsal,
}

impl AttachmentFrame {
    pub fn is_standard(&self) -> bool {
        matches!(self, Self::Standard)
    }
}

/// Relative to the wrist or ankle, independent of the limb's pose and length.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TipTransform {
    pub scale: f32,
    pub pitch: f32,
    pub yaw: f32,
}

impl Default for TipTransform {
    fn default() -> Self {
        Self { scale: 1., pitch: 0., yaw: 0. }
    }
}

impl TipTransform {
    pub fn rotation(self, mirrored: bool) -> [f32; 4] {
        crate::math::quat_from_euler_xyz([self.pitch, if mirrored { -self.yaw } else { self.yaw }, 0.])
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PartDesign {
    /// Display label and library classification supplied on import.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<crate::PartTag>,
    /// Unit directions from shoulder to wrist (or hip to ankle), before
    /// attachment rotation and reflection. Empty uses the procedural pose.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub joint_directions: Vec<[f32; 3]>,
    /// Source profile of a swapped hand or foot. The shaft retains its own
    /// style even when both tips use the same kind of grip.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tip_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tip_transform: Option<TipTransform>,
    /// Surface tangent-frame convention for this attachment.
    #[serde(default, skip_serializing_if = "AttachmentFrame::is_standard")]
    pub frame: AttachmentFrame,
    /// Reflect local geometry without turning a part upside down.
    pub flipped: bool,
    /// A bend, a flare and a twist in the attachment's local frame.
    pub morph: [f32; 3],
    /// Reference primary and accent colors for a palette-mapped sculpt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub palette: Option<[[u8; 3]; 2]>,
    pub pigment: Option<[u8; 3]>,
    pub surface: Option<SurfaceTexture>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Arc<SourceMesh>>,
}

impl BodyDesign {
    pub fn stamp_count(&self) -> usize {
        self.paint.len() + self.style.overlays.iter().map(Vec::len).sum::<usize>()
    }
    pub fn layer(&self, id: usize) -> &[Stamp] {
        if id == 0 {
            &self.paint
        } else {
            &self.style.overlays[id - 1]
        }
    }
    pub fn layer_mut(&mut self, id: usize) -> &mut Vec<Stamp> {
        if id == 0 {
            &mut self.paint
        } else {
            &mut self.style.overlays[id - 1]
        }
    }
    pub fn clear_paint(&mut self) {
        self.paint.clear();
        for l in &mut self.style.overlays {
            l.clear();
        }
    }
    pub fn hash_paint(&self, h: &mut blake3::Hasher) {
        if !self.style.is_default() {
            h.update(b"paint_style");
            let style = &self.style;
            h.update(&style.order);
            h.update(&style.hidden.map(u8::from));
            h.update(&style.locks.map(u8::from));
            h.update(&[style.spacing as u8, style.width as u8, style.direction as u8]);
            for f in style.finishes {
                h.update(&[f.size as u8, f.depth as u8, f.gloss as u8, f.roughness as u8, f.weathering as u8]);
            }
            for layer in &style.overlays {
                h.update(&(layer.len() as u32).to_le_bytes());
                Self::hash_layer(h, layer);
            }
        }
        Self::hash_layer(h, &self.paint);
    }
    fn hash_layer(h: &mut blake3::Hasher, stamps: &[Stamp]) {
        for stamp in stamps {
            use BrushKind::*;
            if let Some((id, mirrored)) = stamp.target {
                h.update(b"part_stamp");
                h.update(&id.to_le_bytes());
                h.update(&[mirrored as u8]);
            }
            h.update(&stamp.rgb);
            h.update(&[stamp.bilateral as u8]);
            match stamp.kind {
                Color => h.update(&[0]),
                Wet => h.update(&[1]),
                Dry => h.update(&[2]),
                Trim => h.update(&[3]),
                Grow => h.update(&[4]),
                Comb => h.update(&[5]),
                Airbrush(k) => h.update(&[6, k]),
                Material(m, k) => h.update(&[7, m as u8, k]),
                Erase(k) => h.update(&[8, k]),
            };
            for f in [stamp.angle].into_iter().chain(stamp.center).chain([stamp.radius, stamp.strength]) {
                h.update(&if f == 0. { 0f32 } else { f }.to_le_bytes());
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.style.is_default()
            && self.tag.is_none()
            && self.source.is_none()
            && self.rig.is_none()
            && self.paint.is_empty()
            && self.regions.is_empty()
    }
    pub(super) fn validate(&self) -> Result<usize, BlueprintError> {
        if self.tag.as_ref().is_some_and(|t| t.validate().is_err()) {
            return Err(BlueprintError::InvalidSource);
        }
        self.validate_regions()?;
        if let Some(rig) = &self.rig {
            let src = self.source.as_deref().ok_or(BlueprintError::InvalidSource)?;
            if !self.regions.is_empty() || rig.validate(src).is_err() {
                return Err(BlueprintError::InvalidSource);
            }
        }
        if !self.style.valid()
            || self.stamp_count() > MAX_STAMPS
            || self.paint.iter().chain(self.style.overlays.iter().flatten()).any(|s| {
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
    // Strokes are stored in model space. Use the same cage as the imported
    // vertices when growing a new form so markings stay on the right limb
    // or cheek. Edited forms keep their own independent strokes afterwards.
    pub(crate) fn refit_paint(&mut self, rest: &[SpineNode], nodes: &[SpineNode]) {
        if rest.len() < 2 || rest.len() != nodes.len() {
            return;
        }
        for stamp in self.paint.iter_mut().chain(self.style.overlays.iter_mut().flatten()) {
            if stamp.target.is_some() {
                continue;
            }
            let (p, _, j, t) = SourceMesh::map_point(stamp.center, rest, nodes);
            let from = lerp(rest[j].radius, rest[j + 1].radius, t);
            let to = lerp(nodes[j].radius, nodes[j + 1].radius, t);
            stamp.center = p.map(|v| v.clamp(-16., 16.));
            stamp.radius = (stamp.radius * to / from.max(0.001)).clamp(0.001, 4.);
        }
    }

    pub fn apply_paint(&self, mesh: &mut BakedMesh) -> Vec<FinishMask> {
        self.paint_target(mesh, None)
    }

    pub fn paint_target(&self, mesh: &mut BakedMesh, target: Option<(u32, bool)>) -> Vec<FinishMask> {
        let mut masks = vec![FinishMask::default(); mesh.positions.len()];
        if let Some(rig) = self.rig.as_ref().filter(|_| target.is_none()) {
            for (mask, &material) in masks.iter_mut().zip(rig.surfaces.iter()) {
                if material.is_some() {
                    mask.material = material;
                    mask.coverage = 1.;
                }
            }
        }
        for id in self.style.order.map(usize::from) {
            if id >= 4 || self.style.hidden[id] {
                continue;
            }
            let layer = self.layer(id);
            let under = layer
                .iter()
                .any(|s| matches!(s.kind, BrushKind::Erase(_)))
                .then(|| (mesh.colors.clone(), masks.clone()));
            for brush in layer {
                let mut center = brush.center;
                match (target, brush.target) {
                    (None, None) => {}
                    (Some((id, side)), Some((owner, from))) if id == owner && (side == from || brush.bilateral) => {
                        if side != from {
                            center[0] = -center[0];
                        }
                    }
                    _ => continue,
                }
                let tint = rgb_u8_to_srgb_f32(brush.rgb);
                for (i, ((&p, color), mask)) in
                    mesh.positions.iter().zip(mesh.colors.iter_mut()).zip(&mut masks).enumerate()
                {
                    let mut d = sub(p, center);
                    if brush.bilateral && target.is_none() {
                        d[0] = p[0].abs() - brush.center[0].abs();
                    }
                    let edge = dot(d, d) / (brush.radius * brush.radius);
                    if edge >= 1. {
                        continue;
                    }
                    let coverage = match brush.kind {
                        BrushKind::Airbrush(k) | BrushKind::Erase(k) | BrushKind::Material(_, k) => {
                            let t = ((1. - edge.sqrt()) / (1. - k.min(99) as f32 * 0.01)).min(1.);
                            t * t * (3. - 2. * t)
                        }
                        _ => (1. - edge).powi(2),
                    } * brush.strength;
                    match brush.kind {
                        BrushKind::Erase(_) => {
                            if let Some((colors, masks)) = &under {
                                for (out, back) in color.iter_mut().zip(colors[i]) {
                                    *out = lerp(*out, back, coverage);
                                }
                                let back = masks[i];
                                mask.wetness = lerp(mask.wetness, back.wetness, coverage);
                                mask.fur = lerp(mask.fur, back.fur, coverage);
                                mask.angle = lerp(mask.angle, back.angle, coverage);
                                mask.coverage = lerp(mask.coverage, back.coverage, coverage);
                                if coverage >= 0.5 {
                                    mask.material = back.material;
                                }
                            }
                        }
                        BrushKind::Material(m, _) => {
                            if mask.material == Some(m) {
                                mask.coverage = lerp(mask.coverage, 1., coverage);
                            } else if coverage > mask.coverage * (1. - coverage) {
                                mask.material = Some(m);
                                mask.coverage = coverage;
                            }
                        }
                        BrushKind::Color | BrushKind::Airbrush(_) => {
                            for j in 0..3 {
                                color[j] = lerp(color[j], tint[j], coverage);
                            }
                        }
                        BrushKind::Wet | BrushKind::Dry => {
                            mask.wetness =
                                lerp(mask.wetness, if brush.kind == BrushKind::Wet { 1. } else { 0. }, coverage)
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
        }
        masks
    }
}

impl PartDesign {
    /// Recover the original release's baked-in defaults without overwriting
    /// later Part Finish edits or touching unrelated imported sculpts.
    pub fn upgrade_legacy_palette(&mut self) {
        let (Some(tag), Some(src)) = (&self.tag, &self.source) else { return };
        if self.palette.is_some()
            || !matches!(
                (tag.label.as_str(), src.vertices.len()),
                ("Basalt dragon head", 4022) | ("Rift horn", 728) | ("Furnace wing", 4757)
            )
        {
            return;
        }
        self.palette = Some([[52, 53, 74], [255, 153, 60]]);
        if self.pigment == Some([255; 3]) {
            self.pigment = None;
        }
        if self.surface == Some(SurfaceTexture::SmoothSkin) {
            self.surface = None;
        }
    }

    /// Map cool stone and warm inlays independently. Keep the sculpt's
    /// highlights, shadows and gradient when changing either swatch.
    pub fn bake_sculpt(&self, src: &SourceMesh, coat: &CoatAppearance, style: &PaintStyle) -> BakedMesh {
        let mut mesh = src.bake(&[], coat);
        let Some([base, accent]) = self.palette else { return mesh };
        let span = sub(mesh.bounds_max, mesh.bounds_min);
        let axis = if span[2] > span[1] { 2 } else { 1 };
        for (i, (color, &rgb)) in mesh.colors.iter_mut().zip(&src.colors).enumerate() {
            let p = mesh.positions[i];
            let u = (p[axis] - mesh.bounds_min[axis]) / span[axis].max(0.001);
            let mut palette = *coat;
            let reference = if src.is_accent(i) {
                palette.primary_rgb = self.pigment.unwrap_or(coat.accent_rgb);
                accent
            } else {
                base
            };
            let tint = style.color(&palette, p, mesh.normals[i], u);
            let original = rgb_u8_to_srgb_f32(rgb);
            let neutral = rgb_u8_to_srgb_f32(reference);
            let gain = original.into_iter().fold(0f32, f32::max) / neutral.into_iter().fold(0.01f32, f32::max);
            for j in 0..3 {
                color[j] = (original[j] + (tint[j] - neutral[j]) * gain).clamp(0., 1.);
            }
        }
        mesh
    }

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
    /// Palette-mapped sculpts use the original warm region for membrane,
    /// teeth and inlays. Repainting either swatch must preserve this split.
    pub fn is_accent(&self, vertex: usize) -> bool {
        self.colors.get(vertex).is_some_and(|rgb| rgb[0] as f32 > rgb[2] as f32 * 1.25)
    }

    /// Mark positions used by a face without renumbering the editable points.
    /// Tessellated poles and a few importers leave unreferenced points behind.
    pub fn surface_vertices(&self) -> Vec<bool> {
        let mut used = vec![false; self.vertices.len()];
        for &id in self.triangles.iter().flatten() {
            if let Some(entry) = used.get_mut(id as usize) {
                *entry = true;
            }
        }
        used
    }

    /// Refresh after changing bind vertices. Also useful for hand-built models.
    pub fn fit_contacts(&mut self) {
        self.contacts.clear();
        let used = self.surface_vertices();
        if self.vertices.len() <= 48 {
            self.contacts.extend((0..self.vertices.len() as u32).filter(|&i| used[i as usize]));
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
                        .filter(|(index, _)| used[*index])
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

    /// Map a rest-space position through the same deformation as this surface.
    pub fn fitted_position(&self, p: [f32; 3], nodes: &[SpineNode]) -> [f32; 3] {
        self.bind_point(p, nodes).0
    }

    pub(crate) fn bind_point(&self, p: [f32; 3], nodes: &[SpineNode]) -> ([f32; 3], f32, usize, f32) {
        Self::map_point(p, &self.rest, nodes)
    }

    fn map_point(p: [f32; 3], rest: &[SpineNode], nodes: &[SpineNode]) -> ([f32; 3], f32, usize, f32) {
        let (mut q, mut u, mut joint, mut blend) = (p, 0.5, 0, 0.);
        if nodes.len() >= 2 && rest.len() >= 2 {
            let mut best = f32::INFINITY;
            let mut bind = rest[0];
            for (i, pair) in rest.windows(2).enumerate() {
                let axis = sub(pair[1].position, pair[0].position);
                let t = (dot(sub(p, pair[0].position), axis) / dot(axis, axis).max(1e-9)).clamp(0., 1.);
                let r = interpolate(pair[0], pair[1], t);
                let d = distance(p, r.position);
                if d < best {
                    best = d;
                    bind = r;
                    u = (i as f32 + t) / (rest.len() - 1) as f32;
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
        self.colorize_styled(m, coat, &PaintStyle::default());
    }
    pub fn colorize_styled(&self, m: &mut BakedMesh, coat: &CoatAppearance, style: &PaintStyle) {
        m.colors.clear();
        for (i, &p) in m.positions.iter().enumerate() {
            let mut c = style.color(coat, p, m.normals[i], m.uvs[i][1]);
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
                    || p.roll_rad.abs() > std::f32::consts::TAU
            })
        {
            return Err(BlueprintError::InvalidSource);
        }
        Ok(n)
    }
    pub fn hash_geometry(&self, h: &mut blake3::Hasher) {
        self.hash_vertices(h);
        self.hash_pigment(h);
        self.hash_rest(h);
    }
    /// The renderer can reuse fitted positions and normals as the selected
    /// weight overlay changes. Native card digests still include all pigment.
    pub fn hash_shape(&self, h: &mut blake3::Hasher) {
        self.hash_vertices(h);
        self.hash_rest(h);
    }
    fn hash_vertices(&self, h: &mut blake3::Hasher) {
        let mut buf = [0u8; 4096];
        let mut used = 0usize;
        let mut push = |h: &mut blake3::Hasher, bytes: [u8; 4]| {
            buf[used..used + 4].copy_from_slice(&bytes);
            used += 4;
            if used == buf.len() {
                h.update(&buf);
                used = 0;
            }
        };
        push(h, (self.vertices.len() as u32).to_le_bytes());
        for v in self.vertices.iter().flatten() {
            push(h, v.to_le_bytes());
        }
        push(h, (self.triangles.len() as u32).to_le_bytes());
        for v in self.triangles.iter().flatten() {
            push(h, v.to_le_bytes());
        }
        push(h, (self.contacts.len() as u32).to_le_bytes());
        for index in &self.contacts {
            push(h, index.to_le_bytes());
        }
        if used > 0 {
            h.update(&buf[..used]);
        }
    }
    pub fn hash_pigment(&self, h: &mut blake3::Hasher) {
        h.update(self.colors.as_flattened());
    }
    fn hash_rest(&self, h: &mut blake3::Hasher) {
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

#[cfg(test)]
mod layer_tests {
    use super::*;
    fn stamp(kind: BrushKind, rgb: [u8; 3]) -> Stamp {
        Stamp { target: None, kind, center: [0.; 3], radius: 0.2, rgb, angle: 0., strength: 1., bilateral: true }
    }
    fn sample(body: &BodyDesign) -> ([f32; 4], FinishMask) {
        let mut mesh = BakedMesh::empty();
        mesh.positions.push([0.; 3]);
        mesh.colors.push([0., 0., 0., 1.]);
        let masks = body.apply_paint(&mut mesh);
        (mesh.colors[0], masks[0])
    }
    #[test]
    fn sculpt_stamps_are_local_mirrorable_and_layered() {
        let mut design = BodyDesign::default();
        for kind in [BrushKind::Color, BrushKind::Material(SurfaceTexture::Metal, 60)] {
            let mut s = stamp(kind, [0, 255, 0]);
            s.target = Some((18, false));
            s.center[0] = 0.3;
            design.paint.push(s);
        }
        let dab = |d: &BodyDesign, target| {
            let mut mesh = BakedMesh::empty();
            mesh.positions = vec![[0.3, 0., 0.], [-0.3, 0., 0.]];
            mesh.colors = vec![[0., 0., 0., 1.]; 2];
            let masks = d.paint_target(&mut mesh, target);
            (mesh.colors, masks)
        };
        for target in [None, Some((17, false))] {
            let (c, m) = dab(&design, target);
            assert_eq!(c[0][1], 0.);
            assert_eq!(m[0].material, None);
        }
        for side in [true, false] {
            let (c, m) = dab(&design, Some((18, side)));
            assert_eq!(c[side as usize][1], 1.);
            assert_eq!(m[side as usize].material, Some(SurfaceTexture::Metal));
            assert_eq!(c[!side as usize][1], 0.);
        }
        design.paint[0].bilateral = false;
        assert_eq!(dab(&design, Some((18, true))).0[1][1], 0.);
        design.style.hidden[0] = true;
        assert_eq!(dab(&design, Some((18, false))).1[0].material, None);
    }
    #[test]
    fn layers_composite_in_order_and_erase_reveals_lower_finish() {
        let mut d = BodyDesign::default();
        d.paint.push(stamp(BrushKind::Color, [255, 0, 0]));
        d.paint.push(stamp(BrushKind::Material(SurfaceTexture::Metal, 60), [0; 3]));
        d.layer_mut(1).push(stamp(BrushKind::Airbrush(40), [0, 255, 0]));
        d.layer_mut(1).push(stamp(BrushKind::Material(SurfaceTexture::Scales, 60), [0; 3]));
        assert_eq!(sample(&d).0, [0., 1., 0., 1.]);
        assert_eq!(sample(&d).1.material, Some(SurfaceTexture::Scales));
        d.style.order.swap(0, 1);
        assert_eq!(sample(&d).0, [1., 0., 0., 1.]);
        d.style.order.swap(0, 1);
        d.style.hidden[1] = true;
        assert_eq!(sample(&d).1.material, Some(SurfaceTexture::Metal));
        d.style.hidden[1] = false;
        d.layer_mut(1).push(stamp(BrushKind::Erase(60), [0; 3]));
        assert_eq!(sample(&d).0, [1., 0., 0., 1.]);
        assert_eq!(sample(&d).1.material, Some(SurfaceTexture::Metal));
    }
    #[test]
    fn layer_metadata_is_bounded_and_strokes_share_a_budget() {
        let mut doc = crate::CreatureBlueprint::default();
        let initial = doc.digest();
        doc.design.style.order = [3, 1, 2, 0];
        assert_ne!(doc.digest(), initial);
        doc.design.style.order = [1, 1, 2, 3];
        assert!(doc.validate().is_err());
        doc.design.style.order = [0, 1, 2, 3];
        doc.design.style.finishes[0].size = 9;
        assert!(doc.validate().is_err());
        doc.design.style = Default::default();
        assert_eq!(doc.digest(), initial);
        doc.design.paint.push(stamp(BrushKind::Color, [0; 3]));
        doc.design.style.overlays[2] = vec![stamp(BrushKind::Wet, [0; 3]); MAX_STAMPS];
        assert!(doc.validate().is_err());
    }
    #[test]
    fn source_mesh_chunked_hash_matches_scalar_reference() {
        let vertices: Vec<[f32; 3]> = (0..600)
            .map(|i| [i as f32 * 0.01 - 3.0, (i % 17) as f32 * 0.05, if i % 2 == 0 { -0.0 } else { 0.0 }])
            .collect();
        let triangles: Vec<[u32; 3]> = (0u32..900).map(|i| [i % 600, (i + 1) % 600, (i + 2) % 600]).collect();
        let colors: Vec<[u8; 3]> = (0..600).map(|i| [(i % 251) as u8, ((i * 7) % 251) as u8, 128]).collect();
        let contacts: Vec<u32> = (0u32..12).map(|i| i * 17).collect();
        let rest = vec![SpineNode::new([0.0, 0.2, 0.0], 0.2), SpineNode::new([0.0, 0.8, 0.0], 0.22)];
        let mesh = SourceMesh { vertices, triangles, colors, rest, contacts };

        let mut expected_shape = blake3::Hasher::new();
        expected_shape.update(&(mesh.vertices.len() as u32).to_le_bytes());
        for v in mesh.vertices.iter().flatten() {
            expected_shape.update(&v.to_le_bytes());
        }
        expected_shape.update(&(mesh.triangles.len() as u32).to_le_bytes());
        for v in mesh.triangles.iter().flatten() {
            expected_shape.update(&v.to_le_bytes());
        }
        expected_shape.update(&(mesh.contacts.len() as u32).to_le_bytes());
        for index in &mesh.contacts {
            expected_shape.update(&index.to_le_bytes());
        }
        mesh.hash_rest(&mut expected_shape);

        let mut actual_shape = blake3::Hasher::new();
        mesh.hash_shape(&mut actual_shape);
        assert_eq!(actual_shape.finalize(), expected_shape.finalize());

        let mut expected_geo = blake3::Hasher::new();
        expected_geo.update(&(mesh.vertices.len() as u32).to_le_bytes());
        for v in mesh.vertices.iter().flatten() {
            expected_geo.update(&v.to_le_bytes());
        }
        expected_geo.update(&(mesh.triangles.len() as u32).to_le_bytes());
        for v in mesh.triangles.iter().flatten() {
            expected_geo.update(&v.to_le_bytes());
        }
        expected_geo.update(&(mesh.contacts.len() as u32).to_le_bytes());
        for index in &mesh.contacts {
            expected_geo.update(&index.to_le_bytes());
        }
        mesh.hash_pigment(&mut expected_geo);
        mesh.hash_rest(&mut expected_geo);

        let mut actual_geo = blake3::Hasher::new();
        mesh.hash_geometry(&mut actual_geo);
        assert_eq!(actual_geo.finalize(), expected_geo.finalize());
    }
}
