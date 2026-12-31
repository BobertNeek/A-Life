//! Pure-Rust Surface Nets isosurface mesher + procedural modular part & limb mesh bakers.
//!
//! Emits renderer-agnostic `BakedMesh` buffers with smooth analytic SDF normals,
//! coat/anatomy vertex colors, cylindrical spine UVs, and 4-bone skinning weights.

use std::f32::consts::{PI, TAU};

use crate::blueprint::{CoatAppearance, CoatPattern, CreatureBlueprint, EndEffectorKind, LimbChain, PartRole};
use crate::math::{
    add, basis_from_forward, cross, dot, len, lerp, lerp3, max3, min3, normalize_or, rgb_u8_to_srgb_f32, scale, sub,
};
use crate::sdf::SpineSdf;

mod anatomy;
mod companions;
mod generic;
mod heads;
mod imp;
mod kiln;
mod limb;
/// Keep the same sculpt shading when a blink or jaw replaces the rest mesh.
pub fn bake_lidded_eye(id: &str, coat: &CoatAppearance, closure: f32) -> Option<BakedMesh> {
    anatomy::bake_lidded_eye(id, coat, closure).map(shade_relief)
}

pub fn bake_jaw(id: &str, coat: &CoatAppearance) -> Option<BakedMesh> {
    anatomy::bake_jaw(id, coat).map(shade_relief)
}

// Estimate local concavity from the one-ring neighbourhood so folds keep depth under pose.
fn shade_relief(mut mesh: BakedMesh) -> BakedMesh {
    let mut bends = vec![[0_f32; 2]; mesh.positions.len()];
    for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let (i, j) = (i as usize, j as usize);
            let edge = sub(mesh.positions[j], mesh.positions[i]);
            let span = len(edge);
            if span < 1e-6 {
                continue;
            }
            let bend = dot(sub(mesh.normals[i], mesh.normals[j]), edge) / span;
            for k in [i, j] {
                bends[k][0] = bends[k][0].max(bend);
                bends[k][1] = bends[k][1].max(-bend);
            }
        }
    }
    for (color, [valley, ridge]) in mesh.colors.iter_mut().zip(bends) {
        let shade = 1. + 0.065 * ridge.min(1.) - 0.17 * valley.min(1.);
        for c in &mut color[..3] {
            *c = (*c * shade).min(1.);
        }
    }
    mesh
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshConfig {
    /// Number of grid cells per axis (e.g. `32` interactive sculpt, `44` production bake).
    pub resolution: u32,
    /// Padding around the SDF bounds (meters).
    pub padding: f32,
    /// Extra Newton projection iterations per Surface Nets vertex onto `d == 0`.
    pub project_steps: u8,
}

impl Default for MeshConfig {
    fn default() -> Self {
        Self { resolution: 36, padding: 0.14, project_steps: 2 }
    }
}

impl MeshConfig {
    pub const INTERACTIVE: Self = Self { resolution: 32, padding: 0.14, project_steps: 2 };

    pub const HIGH_QUALITY: Self = Self { resolution: 48, padding: 0.14, project_steps: 3 };
}

/// Engine-agnostic indexed triangle mesh with smooth normals, UVs, coat colors, and skinning.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Linear-ready RGBA vertex colors (sRGB normalized `[0..1]`, alpha `1.0`).
    pub colors: Vec<[f32; 4]>,
    /// Optional emission in multiples of linear vertex pigment. Empty for unlit surfaces.
    pub emission: Vec<f32>,
    pub joint_indices: Vec<[u16; 4]>,
    pub joint_weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

impl BakedMesh {
    pub fn empty() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            emission: Vec::new(),
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: Vec::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty() || self.indices.is_empty()
    }

    /// Append another baked mesh into this one, shifting indices cleanly.
    pub fn append(&mut self, other: &BakedMesh) {
        if other.is_empty() {
            return;
        }
        let base = self.positions.len() as u32;
        if self.positions.is_empty() {
            self.bounds_min = other.bounds_min;
            self.bounds_max = other.bounds_max;
        } else {
            self.bounds_min = min3(self.bounds_min, other.bounds_min);
            self.bounds_max = max3(self.bounds_max, other.bounds_max);
        }
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.uvs.extend_from_slice(&other.uvs);
        self.colors.extend_from_slice(&other.colors);
        if !self.emission.is_empty() || !other.emission.is_empty() {
            self.emission.resize(base as usize, 0.);
            self.emission.extend_from_slice(&other.emission);
            self.emission.resize(self.positions.len(), 0.);
        }
        self.joint_indices.extend_from_slice(&other.joint_indices);
        self.joint_weights.extend_from_slice(&other.joint_weights);
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    pub(crate) fn recompute_bounds(&mut self) {
        if self.positions.is_empty() {
            self.bounds_min = [0.0; 3];
            self.bounds_max = [0.0; 3];
            return;
        }
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for &p in &self.positions {
            bmin = min3(bmin, p);
            bmax = max3(bmax, p);
        }
        self.bounds_min = bmin;
        self.bounds_max = bmax;
    }

    fn push_vertex(&mut self, pos: [f32; 3], normal: [f32; 3], uv: [f32; 2], color: [f32; 4]) {
        self.positions.push(pos);
        self.normals.push(normal);
        self.uvs.push(uv);
        self.colors.push(color);
        self.joint_indices.push([0, 0, 0, 0]);
        self.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
    }

    pub(super) fn ell(&mut self, c: [f32; 3], r: [f32; 3], rgb: [f32; 3], sl: usize, st: usize) {
        self.append(&bake_ellipsoid(c, r, rgb, sl, st));
    }

    pub(super) fn tube(&mut self, ends: [[f32; 3]; 2], radii: [[f32; 2]; 2], rgb: [[f32; 3]; 2], slices: usize) {
        self.append(&bake_tapered_tube(ends[0], ends[1], radii[0], radii[1], rgb[0], rgb[1], slices));
    }

    pub(super) fn curve(&mut self, slices: usize, rings: &[([f32; 3], [f32; 2], [f32; 3])]) {
        self.append(&bake_curved_tube(rings, slices));
    }

    fn sweep(&mut self, slices: usize) -> Sweep<'_> {
        Sweep(self, slices)
    }
}

struct Sweep<'a>(&'a mut BakedMesh, usize);
impl Sweep<'_> {
    fn add(self, rings: &[([f32; 3], [f32; 2], [f32; 3])]) {
        self.0.append(&bake_curved_tube(rings, self.1));
    }
}

/// Extract a smooth, outward-wound, skinned triangle mesh from a `CreatureBlueprint`'s spine SDF.
pub fn bake_body_mesh(blueprint: &CreatureBlueprint, config: MeshConfig) -> BakedMesh {
    if let Some(mesh) = crate::regions::combined(blueprint) {
        return mesh;
    }
    let sdf = SpineSdf::from_blueprint(blueprint);
    let mut baked = if let Some(source) = &blueprint.design.source {
        source.bake(sdf.nodes(), &blueprint.coat)
    } else {
        bake_sdf_surface_nets(&sdf, &blueprint.coat, config)
    };
    if let Some(source) = &blueprint.design.source {
        if blueprint.design.style.has_pattern_edits() {
            source.colorize_styled(&mut baked, &blueprint.coat, &blueprint.design.style);
        }
    } else if blueprint.design.style.has_pattern_edits() {
        for (i, color) in baked.colors.iter_mut().enumerate() {
            *color =
                blueprint.design.style.color(&blueprint.coat, baked.positions[i], baked.normals[i], baked.uvs[i][1]);
        }
    }
    let patches = mask_patches(blueprint, &sdf);
    apply_mask(&patches, &blueprint.coat, &mut baked);
    blueprint.design.apply_paint(&mut baked);
    if let Some(rig) = &blueprint.design.rig {
        rig.bind_mesh(&mut baked);
    }
    baked
}

/// Surface markings are local to the eyes and limb roots. Their resolved
/// positions affect pigmentation only, leaving the underlying field reusable.
pub fn mask_patches(bp: &CreatureBlueprint, sdf: &SpineSdf) -> Vec<([f32; 3], [f32; 3])> {
    let mut out = Vec::new();
    if bp.coat.pattern != CoatPattern::Mask {
        return out;
    }
    let bare = SpineSdf::from_blueprint_spine_only(bp);
    for a in &bp.attachments {
        let eye = a.role == PartRole::VisionOrgan;
        if !eye && !matches!(a.role, PartRole::ManipulatorLimb | PartRole::LocomotionLimb) {
            continue;
        }
        let field = if eye { sdf } else { &bare };
        for p in field.resolve_anchor_scaled(&a.anchor, a.symmetry, a.scale) {
            let mut origin = p.position;
            let r = if eye {
                origin = add(origin, scale(p.normal, 0.025 * a.scale[2]));
                origin[0] += p.normal[0] * 0.032;
                origin[1] -= 0.012;
                [0.087 * a.scale[0], 0.099 * a.scale[1], 0.097 * a.scale[2]]
            } else {
                let r = a.limb_chain.as_ref().and_then(|l| l.segments.first()).map_or(0.06, |s| s.start_radius);
                let r = r * a.scale.iter().sum::<f32>() / 3.;
                [r * 1.98, r * 1.89, r * 2.14]
            };
            out.push((origin, r));
        }
    }
    out
}

pub fn apply_mask(patches: &[([f32; 3], [f32; 3])], coat: &CoatAppearance, mesh: &mut BakedMesh) {
    if patches.is_empty() {
        return;
    }
    let ink = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let falloff = 0.78 + 0.36 * coat.marking_density;
    for (&p, color) in mesh.positions.iter().zip(&mut mesh.colors) {
        let mut amount = 0_f32;
        for &(center, radii) in patches {
            let d = sub(p, center);
            let radius = len(std::array::from_fn(|i| d[i] / radii[i].max(0.01)));
            let t = ((falloff + 0.23 - radius) / 0.47).clamp(0., 1.);
            amount = amount.max(t * t * (3. - 2. * t));
        }
        for i in 0..3 {
            color[i] += amount * (ink[i] - color[i]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn surface_nets(
    bmin: [f32; 3],
    bmax: [f32; 3],
    n: usize,
    project_steps: u8,
    project_scale: f32,
    eval: impl Fn([f32; 3]) -> f32,
    normal_at: impl Fn([f32; 3]) -> [f32; 3],
    mut emit_vertex: impl FnMut([f32; 3], [f32; 3], &mut BakedMesh),
) -> BakedMesh {
    const CORNERS: [[usize; 3]; 8] =
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    const EDGES: [[usize; 2]; 12] =
        [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

    let stride = n + 1;
    let extent = sub(bmax, bmin);
    let step = [extent[0] / n as f32, extent[1] / n as f32, extent[2] / n as f32];
    let grid_idx = |x: usize, y: usize, z: usize| (z * stride + y) * stride + x;
    let cell_idx = |x: usize, y: usize, z: usize| (z * n + y) * n + x;

    let mut field = vec![0.0f32; stride * stride * stride];
    for z in 0..=n {
        let pz = bmin[2] + z as f32 * step[2];
        for y in 0..=n {
            let py = bmin[1] + y as f32 * step[1];
            let row = (z * stride + y) * stride;
            for x in 0..=n {
                field[row + x] = eval([bmin[0] + x as f32 * step[0], py, pz]);
            }
        }
    }

    let mut cell_to_vert = vec![u32::MAX; n * n * n];
    let mut mesh = BakedMesh::empty();
    for cz in 0..n {
        for cy in 0..n {
            for cx in 0..n {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for (ci, off) in CORNERS.iter().enumerate() {
                    let v = field[grid_idx(cx + off[0], cy + off[1], cz + off[2])];
                    vals[ci] = v;
                    if v < 0.0 {
                        mask |= 1 << ci;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut crossings = 0u32;
                for [a, b] in EDGES {
                    let (va, vb) = (vals[a], vals[b]);
                    if (va < 0.0) != (vb < 0.0) {
                        let denom = va - vb;
                        let t = if denom.abs() > 1.0e-8 { (va / denom).clamp(0.0, 1.0) } else { 0.5 };
                        for k in 0..3 {
                            sum[k] += lerp(CORNERS[a][k] as f32, CORNERS[b][k] as f32, t);
                        }
                        crossings += 1;
                    }
                }
                let inv = 1.0 / crossings.max(1) as f32;
                let mut pos = [
                    bmin[0] + (cx as f32 + sum[0] * inv) * step[0],
                    bmin[1] + (cy as f32 + sum[1] * inv) * step[1],
                    bmin[2] + (cz as f32 + sum[2] * inv) * step[2],
                ];
                for _ in 0..project_steps {
                    let d = eval(pos);
                    if d.abs() < 1.0e-4 {
                        break;
                    }
                    pos = sub(pos, scale(normal_at(pos), d * project_scale));
                }
                cell_to_vert[cell_idx(cx, cy, cz)] = mesh.positions.len() as u32;
                emit_vertex(pos, normal_at(pos), &mut mesh);
            }
        }
    }

    for axis in 0..3 {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let at = |pa: usize, pb: usize, pc: usize| {
            let mut p = [0; 3];
            (p[axis], p[b], p[c]) = (pa, pb, pc);
            p
        };
        for ic in 1..n {
            for ib in 1..n {
                for ia in 0..n {
                    let p0 = at(ia, ib, ic);
                    let p1 = at(ia + 1, ib, ic);
                    let (d0, d1) = (field[grid_idx(p0[0], p0[1], p0[2])], field[grid_idx(p1[0], p1[1], p1[2])]);
                    if (d0 < 0.0) == (d1 < 0.0) {
                        continue;
                    }
                    let q = [(ib - 1, ic - 1), (ib, ic - 1), (ib, ic), (ib - 1, ic)].map(|(qb, qc)| {
                        let p = at(ia, qb, qc);
                        cell_to_vert[cell_idx(p[0], p[1], p[2])]
                    });
                    if q.contains(&u32::MAX) {
                        continue;
                    }
                    let tris = if d0 < 0.0 {
                        [q[0], q[1], q[2], q[0], q[2], q[3]]
                    } else {
                        [q[0], q[3], q[2], q[0], q[2], q[1]]
                    };
                    mesh.indices.extend_from_slice(&tris);
                }
            }
        }
    }

    mesh.recompute_bounds();
    mesh
}

/// Core pure-Rust Surface Nets algorithm over a `SpineSdf`.
pub fn bake_sdf_surface_nets(sdf: &SpineSdf, coat: &CoatAppearance, config: MeshConfig) -> BakedMesh {
    let n = config.resolution.clamp(12, 80) as usize;
    let (raw_min, raw_max) = sdf.bounds();
    let pad = [config.padding.max(0.04); 3];
    surface_nets(
        sub(raw_min, pad),
        add(raw_max, pad),
        n,
        config.project_steps,
        0.75,
        |p| sdf.eval(p),
        |p| sdf.normal(p),
        |pos, normal, mesh| {
            let sample = sdf.sample(pos);
            let angle = normal[0].atan2(normal[1]) / TAU + 0.5;
            mesh.positions.push(pos);
            mesh.normals.push(normal);
            mesh.uvs.push([angle.clamp(0.0, 1.0), sample.spine_u]);
            mesh.colors.push(evaluate_coat_color(coat, pos, normal, sample.spine_u));
            mesh.joint_indices.push(sample.joint_indices);
            mesh.joint_weights.push(sample.joint_weights);
        },
    )
}

/// Evaluate organic coat vertex color from `CoatAppearance`, local surface position, normal, and spine `u`.
pub fn evaluate_coat_color(coat: &CoatAppearance, pos: [f32; 3], normal: [f32; 3], spine_u: f32) -> [f32; 4] {
    pattern_color(coat, pos, normal, spine_u, [1., 0., 0.])
}

impl crate::PaintStyle {
    pub fn has_pattern_edits(&self) -> bool {
        self.spacing != 0 || self.width != 0 || self.direction != 0
    }
    pub fn color(&self, coat: &CoatAppearance, pos: [f32; 3], normal: [f32; 3], spine_u: f32) -> [f32; 4] {
        pattern_color(
            coat,
            pos,
            normal,
            spine_u,
            [
                2f32.powf(-self.spacing as f32 / 5.),
                self.width as f32 * 0.04,
                self.direction as f32 * std::f32::consts::PI / 12.,
            ],
        )
    }
}

pub(super) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let d = edge1 - edge0;
    let t = if d.abs() < 1.0e-6 { 0.0 } else { ((x - edge0) / d).clamp(0.0, 1.0) };
    t * t * (3.0 - 2.0 * t)
}

/// Ventral patch shared by countershading and the broad scales on the chest.
pub fn belly_mask(coat: &CoatAppearance, pos: [f32; 3], normal: [f32; 3], spine_u: f32) -> f32 {
    let belly_strength = coat.belly_patch.clamp(0.0, 1.0);
    // Ventral countershading covers both upright chests (-Z) and quadruped underbellies (-Y).
    let facing = ((-normal[2]).clamp(0.0, 1.0) * 0.94 + (-normal[1]).clamp(0.0, 1.0) * 0.96).clamp(0.0, 1.0);
    let midline = (1.0 - (pos[0].abs() / 0.21).powf(1.85)).clamp(0.0, 1.0);
    let torso_span = smoothstep(0.02, 0.14, spine_u) * (1.0 - smoothstep(0.76, 0.89, spine_u));
    let organic_edge = ((pos[1] * 18.0 + pos[2] * 11.0).sin() * (pos[0] * 14.0).cos()) * 0.055;
    let raw_belly = facing * (0.28 + 0.72 * midline) * torso_span + organic_edge;
    if belly_strength > 0.01 {
        let lo = 0.44 - belly_strength * 0.24;
        smoothstep(lo, lo + 0.24, raw_belly) * (0.35 + 0.65 * belly_strength)
    } else {
        0.0
    }
}

fn pattern_color(
    coat: &CoatAppearance,
    pos: [f32; 3],
    normal: [f32; 3],
    spine_u: f32,
    [freq, width, angle]: [f32; 3],
) -> [f32; 4] {
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let density = coat.marking_density.clamp(0.0, 1.0);
    let belly_mask = belly_mask(coat, pos, normal, spine_u);
    let (sin, cos) = angle.sin_cos();
    let axis = spine_u * cos + pos[0] * sin;
    let [x, y, z] = [pos[0] * cos - pos[1] * sin, pos[1] * cos + pos[0] * sin, pos[2]].map(|v| v * freq);
    let mark_mask = match coat.pattern {
        CoatPattern::Solid => 0.0,
        CoatPattern::BellyFade => {
            // Subtle warm dorsal saddle shading along back/crown to complement the light belly.
            let dorsal = (normal[1].max(0.0) * 0.65 + normal[2].max(0.0) * 0.55).clamp(0.0, 1.0);
            dorsal * density * 0.48
        }
        CoatPattern::Striped => {
            let wave = ((axis * freq * 18.0 + x.abs() * 5.0).sin() * 0.5 + 0.5).powf(2.0);
            let dorsal_bias = (0.35 + 0.65 * normal[1].max(0.0)).clamp(0.0, 1.0);
            let threshold = (1.0 - density * 0.72 - width).clamp(0.02, 1.);
            ((wave - threshold) / (1.0 - threshold).max(0.08)).clamp(0.0, 1.0) * dorsal_bias
        }
        CoatPattern::Spotted => {
            let fx = (x * 14.0).sin();
            let fy = (y * 14.0).cos();
            let fz = (z * 14.0).sin();
            let spot = (fx * fy * fz * 0.5 + 0.5).clamp(0.0, 1.0);
            let threshold = (0.85 - density * 0.45 - width).clamp(0.05, 0.98);
            ((spot - threshold) / (1.0 - threshold).max(0.08)).clamp(0.0, 1.0)
        }
        CoatPattern::Saddle => {
            let mid = (1.0 - ((axis - 0.48).abs() * freq * (3.0 - width * 5.))).clamp(0.0, 1.0);
            let top = (normal[1] * 0.9 + 0.25).clamp(0.0, 1.0);
            mid * top * (0.35 + 0.65 * density)
        }
        CoatPattern::Banded => {
            let ring = (axis * freq * (7.0 + density * 9.0) * std::f32::consts::TAU).sin();
            let sharp = ((ring + 0.15 + width * 2.) * 4.0).clamp(0.0, 1.0);
            sharp * (0.45 + 0.55 * density)
        }
        CoatPattern::Dappled => {
            let a = ((x * 22.0 + z * 9.0).sin() * (y * 22.0 - z * 13.0).cos()).abs();
            let dorsal = (normal[1] * 0.8 + 0.35).clamp(0.0, 1.0);
            let thresh = (0.72 - density * 0.40 - width).clamp(0., 0.98);
            ((a - thresh) / (1.0 - thresh).max(0.08)).clamp(0.0, 1.0) * dorsal
        }
        CoatPattern::Mask => {
            // Dorsal cape. Face and limb markings follow the actual anchors.
            let shoulder = 1. - smoothstep(0.065, 0.175, (spine_u - 0.51).abs());
            let dorsal = (normal[1].max(0.) * 0.7 + normal[2].max(0.) * 0.55).min(1.);
            (shoulder * smoothstep(-0.62, 0.22, normal[2] + normal[0].abs() * 0.36) * (0.7 + 0.3 * density))
                .max(dorsal * density * 0.6)
        }
    };

    // Blend markings over base coat, then apply crisp white/cream belly countershading cleanly on top.
    let marked = lerp3(primary, secondary, (mark_mask * (1.0 - belly_mask * 0.85)).clamp(0.0, 0.92));
    let bib = if coat.pattern == CoatPattern::BellyFade {
        // Continue the light throat into the underside of the cheeks.
        let front_chest = (-normal[2]).clamp(0.0, 1.0);
        let belly_strength = coat.belly_patch.clamp(0.0, 1.0);
        smoothstep(0.72, 0.975, spine_u) * smoothstep(0.05, 0.53, -normal[1] + 0.19 * front_chest) * belly_strength
    } else {
        0.
    };
    let final_rgb = lerp3(marked, accent, belly_mask.max(bib).clamp(0.0, 0.95));
    [final_rgb[0], final_rgb[1], final_rgb[2], 1.0]
}

/// Bake a standalone procedural mesh for a starter part ID (zero external `.glb` required).
///
/// Parts are authored in local attachment space where `+Z` points outward along the
/// surface normal (or along the part's primary protrusion axis) and origin `[0, 0, 0]` is
/// the attachment base.
pub fn bake_procedural_part_mesh(part_id: &str, role: PartRole, coat: &CoatAppearance) -> BakedMesh {
    let mut m = bake_fixed_part(part_id, role, coat);
    if let Some(jaw) = bake_jaw(part_id, coat) {
        m.append(&jaw);
    }
    m
}

/// Build the fixed portion separately when a renderer animates the jaw.
pub fn bake_fixed_part(part_id: &str, role: PartRole, coat: &CoatAppearance) -> BakedMesh {
    shade_relief(sculpt_part(part_id, role, coat))
}

fn sculpt_part(part_id: &str, role: PartRole, coat: &CoatAppearance) -> BakedMesh {
    let pri = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let sec = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let acc = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let iris = rgb_u8_to_srgb_f32(coat.iris_rgb);

    if let Some(profile) = companions::Smile::for_part(part_id) {
        return companions::smile(profile, pri, sec, acc);
    }
    if let Some(head) = heads::bake_head(part_id, coat) {
        return head;
    }
    if let Some(detail) = generic::sculpt(part_id, pri, sec, acc, iris) {
        return detail;
    }
    let mut m = BakedMesh::empty();
    match part_id {
        "arm-fivefinger" => return anatomy::hand([0.; 3], [0., 1., 0.], 0.04, pri, sec, true),
        "mark-pearls" => return companions::pearls(pri, acc),
        "ear-brush" => return companions::ear(pri, sec, acc),
        "ear-fan" => return companions::fan(pri, sec, iris),
        "tuft-forelock" => return companions::forelock(pri, sec),
        "tuft-bib" => return companions::bib(pri, acc),
        "fin-sunset" => return companions::sail(pri, iris),
        "shell-kiln" => return kiln::furnace(pri, sec, acc),
        "horn-cinder" => return imp::horn(sec),
        "ear-imp" => return imp::ear(pri, sec, acc),
        "mouth-underbite" => return imp::smile(pri, sec, acc),
        "eye-dewdrop" | "eye-ember" | "eye-round" | "eye-wide" | "eye-cyclops" | "eye-slit" => {
            return anatomy::bake_lidded_eye(part_id, coat, 0.0).unwrap();
        }
        "ear-pointed" | "ear-fennec" | "ear-round" | "ear-tuft" | "ear-floppy" => {
            return anatomy::ear(part_id, pri, sec);
        }
        "mouth-snout" => return anatomy::muzzle(pri, acc),
        "eye-stalk" => {
            m.tube([[0., 0., 0.], [0., 0.024, 0.14]], [[0.024; 2], [0.018; 2]], [pri, sec], 10);
            m.ell([0., 0.026, 0.155], [0.036, 0.036, 0.034], [0.97, 0.96, 0.94], 20, 12);
            m.ell([0., 0.026, 0.180], [0.022, 0.022, 0.014], iris, 20, 10);
            m.ell([0., 0.026, 0.190], [0.011, 0.011, 0.008], [0.05, 0.05, 0.07], 8, 6);
            m.ell([-0.007, 0.033, 0.196], [0.004; 3], [1.; 3], 10, 6);
        }
        "eye-compound" => {
            m.ell([0., 0., 0.012], [0.060, 0.050, 0.026], lerp3(sec, [0.08, 0.08, 0.10], 0.45), 14, 8);
            m.ell([0., 0., 0.020], [0.055, 0.046, 0.036], iris, 14, 8);
            let (hex_a, hex_b) = (lerp3(iris, acc, 0.28), lerp3(iris, sec, 0.32));
            let mut lens = |nx: f32, ny: f32, r: f32, col: [f32; 3]| {
                let nz = (1.0 - (nx * nx + ny * ny).min(0.88)).sqrt();
                m.ell([nx * 0.052, ny * 0.043, 0.020 + nz * 0.035], [r, r * 0.92, r * 0.62], col, 8, 5);
            };
            lens(0.0, 0.0, 0.0115, hex_a);
            for i in 0..6 {
                let (s, c) = (i as f32 * (TAU / 6.0)).sin_cos();
                lens(c * 0.36, s * 0.36, 0.0108, hex_b);
            }
            for i in 0..12 {
                let (s, c) = (i as f32 * (TAU / 12.0) + TAU / 24.0).sin_cos();
                lens(c * 0.70, s * 0.70, 0.0095, if i % 2 == 0 { hex_a } else { hex_b });
            }
        }
        "ear-frill" => {
            m.ell([-0.004, 0., 0.012], [0.022, 0.032, 0.022], pri, 10, 6);
            let tip_col = lerp3(acc, sec, 0.45);
            let (mut tips, mut mids) = ([[0.0f32; 3]; 3], [[0.0f32; 3]; 3]);
            for i in 0_i32..3 {
                let f = i as f32 - 1.0;
                let (reach, spread) = (0.185 + (1.0 - f.abs()) * 0.042, f * 0.068);
                let (p0, p1) = ([0., f * 0.010, 0.], [-0.014, spread * 0.36, reach * 0.38]);
                let (p2, p3) = ([-0.036, spread * 0.76, reach * 0.74], [-0.052, spread, reach]);
                (mids[i as usize], tips[i as usize]) = (p2, p3);
                m.sweep(10).add(&[
                    (p0, [0.014, 0.020], pri),
                    (p1, [0.012, 0.017], acc),
                    (p2, [0.009, 0.013], acc),
                    (p3, [0.004, 0.006], tip_col),
                ]);
            }
            let (n0, n1) = (scale(add(mids[0], mids[1]), 0.48), scale(add(mids[1], mids[2]), 0.48));
            m.append(&bake_double_sided_fan_membrane(
                [-0.004, 0., 0.015],
                &[tips[0], n0, tips[1], n1, tips[2]],
                lerp3(acc, pri, 0.35),
                lerp3(acc, sec, 0.55),
            ));
        }
        "mouth-beak" => {
            let (cere, gold, amber, tip_col) =
                (lerp3(pri, [0.84, 0.68, 0.28], 0.55), [0.92, 0.72, 0.22], [0.68, 0.46, 0.15], [0.34, 0.20, 0.07]);
            m.ell([0., 0.026, 0.016], [0.064, 0.038, 0.030], cere, 12, 6);
            m.sweep(12).add(&[
                ([0., 0.014, -0.006], [0.068, 0.052], gold),
                ([0., 0.016, 0.048], [0.054, 0.042], gold),
                ([0., 0.012, 0.102], [0.038, 0.032], lerp3(gold, amber, 0.5)),
                ([0., 0., 0.146], [0.022; 2], amber),
                ([0., -0.020, 0.174], [0.011, 0.012], lerp3(amber, tip_col, 0.6)),
                ([0., -0.042, 0.184], [0.004, 0.005], tip_col),
            ]);
            for side in [-1.0f32, 1.0] {
                m.ell([side * 0.026, 0.030, 0.036], [0.008, 0.006, 0.010], tip_col, 8, 4);
            }
        }
        "mouth-fangs" => {
            m.sweep(14).add(&[
                ([0., 0.004, -0.014], [0.106, 0.076], pri),
                ([0., 0.006, 0.045], [0.094, 0.068], lerp3(pri, sec, 0.45)),
                ([0., 0.002, 0.106], [0.076, 0.054], sec),
                ([0., -0.006, 0.144], [0.054, 0.040], sec),
            ]);
            for side in [-1.0f32, 1.0] {
                m.ell([side * 0.034, -0.014, 0.130], [0.040, 0.028, 0.032], sec, 10, 6);
                m.sweep(10).add(&[
                    ([side * 0.036, -0.018, 0.122], [0.014; 2], [0.95, 0.92, 0.85]),
                    ([side * 0.038, -0.046, 0.132], [0.010, 0.011], [0.97, 0.95, 0.90]),
                    ([side * 0.036, -0.074, 0.134], [0.006; 2], [0.98, 0.97, 0.94]),
                    ([side * 0.034, -0.092, 0.128], [0.0025; 2], [0.99, 0.98, 0.96]),
                ]);
            }
            m.ell([0., 0.022, 0.148], [0.034, 0.022, 0.024], [0.11, 0.09, 0.10], 10, 6);
        }
        "mouth-grazer" => {
            m.sweep(14).add(&[
                ([0., 0.004, -0.014], [0.100, 0.082], pri),
                ([0., 0., 0.046], [0.094, 0.074], lerp3(pri, acc, 0.65)),
                ([0., -0.008, 0.106], [0.086, 0.062], acc),
                ([0., -0.014, 0.140], [0.072, 0.048], acc),
            ]);
            m.ell([0., -0.022, 0.146], [0.078, 0.036, 0.034], acc, 12, 8);
            let nostril = lerp3(sec, [0.10, 0.08, 0.09], 0.65);
            for x in [-0.034, 0.034] {
                m.ell([x, 0.014, 0.148], [0.014, 0.010, 0.012], nostril, 8, 5);
            }
        }
        "mouth-mandibles" => {
            let tip = lerp3(sec, [0.10, 0.09, 0.10], 0.35);
            m.ell([0., 0.004, 0.026], [0.074, 0.046, 0.040], sec, 12, 6);
            m.ell([0., 0.016, 0.052], [0.046, 0.024, 0.028], acc, 10, 6);
            for side in [-1.0f32, 1.0] {
                m.sweep(10).add(&[
                    ([side * 0.044, -0.002, 0.026], [0.024, 0.020], sec),
                    ([side * 0.076, -0.006, 0.078], [0.020, 0.017], lerp3(sec, acc, 0.45)),
                    ([side * 0.082, -0.010, 0.132], [0.016, 0.013], acc),
                    ([side * 0.056, -0.014, 0.174], [0.010, 0.009], lerp3(acc, tip, 0.55)),
                    ([side * 0.020, -0.016, 0.196], [0.004; 2], tip),
                ]);
                let ends = [[side * 0.068, -0.010, 0.128], [side * 0.044, -0.012, 0.142]];
                m.tube(ends, [[0.009, 0.008], [0.003; 2]], [acc, tip], 6);
            }
        }
        "mouth-proboscis" => {
            m.ell([0., 0., 0.010], [0.050, 0.046, 0.024], pri, 10, 6);
            m.sweep(12).add(&[
                ([0., 0., 0.], [0.042; 2], pri),
                ([0., -0.006, 0.062], [0.030; 2], lerp3(pri, acc, 0.45)),
                ([0., -0.024, 0.128], [0.021; 2], acc),
                ([0., -0.054, 0.190], [0.014; 2], lerp3(acc, sec, 0.5)),
                ([0., -0.084, 0.236], [0.009; 2], sec),
                ([0., -0.098, 0.250], [0.006; 2], sec),
            ]);
        }
        "nose-button" => {
            m.ell([0., 0., 0.032], [0.040, 0.028, 0.034], [0.19, 0.135, 0.14], 24, 14);
            for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
                let width = 1. + 7.5 * p[1];
                n[0] /= width;
                n[1] -= 7.5 * p[0] * n[0];
                *n = normalize_or(*n, [0., 0., 1.]);
                p[0] *= width;
            }
            m.recompute_bounds();
            for x in [-0.017, 0.017] {
                m.ell([x, -0.003, 0.061], [0.008, 0.0048, 0.003], [0.055, 0.032, 0.04], 12, 6);
            }
        }
        "nose-pig" => {
            let (base, disc) = ([0.90, 0.62, 0.63], [0.95, 0.71, 0.72]);
            m.sweep(14).add(&[
                ([0., 0., -0.006], [0.056, 0.046], base),
                ([0., 0., 0.034], [0.054, 0.044], base),
                ([0., 0.002, 0.074], [0.062, 0.050], disc),
                ([0., 0.002, 0.088], [0.054, 0.044], disc),
            ]);
            for x in [-0.020, 0.020] {
                m.ell([x, 0.002, 0.089], [0.011, 0.016, 0.007], [0.22, 0.11, 0.14], 8, 5);
            }
        }
        "nose-trunk" => {
            let mid = lerp3(pri, acc, 0.55);
            m.sweep(12).add(&[
                ([0., 0.006, -0.008], [0.060, 0.056], pri),
                ([0., -0.004, 0.054], [0.049, 0.046], lerp3(pri, mid, 0.45)),
                ([0., -0.032, 0.116], [0.039, 0.036], mid),
                ([0., -0.072, 0.172], [0.031, 0.029], lerp3(mid, sec, 0.5)),
                ([0., -0.104, 0.214], [0.024, 0.023], sec),
                ([0., -0.106, 0.242], [0.019, 0.018], lerp3(sec, acc, 0.55)),
                ([0., -0.090, 0.252], [0.014, 0.013], acc),
            ]);
            m.ell([0., -0.080, 0.256], [0.010, 0.008, 0.011], acc, 8, 5);
            m.ell([0., -0.096, 0.255], [0.009, 0.007, 0.009], sec, 8, 5);
        }
        "nose-ridge" => {
            m.sweep(12).add(&[
                ([0., 0.004, -0.008], [0.048, 0.054], sec),
                ([0., 0.002, 0.044], [0.040, 0.046], lerp3(sec, pri, 0.45)),
                ([0., -0.006, 0.092], [0.030, 0.034], pri),
                ([0., -0.014, 0.116], [0.020, 0.022], pri),
            ]);
            m.sweep(8).add(&[
                ([0., 0.036, 0.012], [0.013, 0.022], acc),
                ([0., 0.042, 0.056], [0.011, 0.024], acc),
                ([0., 0.024, 0.098], [0.007, 0.014], sec),
            ]);
            for side in [-1.0f32, 1.0] {
                m.ell([side * 0.022, 0.002, 0.092], [0.008, 0.007, 0.011], sec, 8, 4);
            }
        }
        "antennae-feeler" => {
            let mid = lerp3(sec, acc, 0.55);
            m.sweep(10).add(&[
                ([0., 0., -0.004], [0.018; 2], sec),
                ([0., 0.016, 0.056], [0.013; 2], lerp3(sec, mid, 0.5)),
                ([0., 0.046, 0.118], [0.009; 2], mid),
                ([0., 0.082, 0.168], [0.008; 2], acc),
                ([0., 0.096, 0.188], [0.017; 2], acc),
                ([0., 0.102, 0.204], [0.008; 2], lerp3(acc, pri, 0.3)),
            ]);
        }
        "whisker-tuft" => {
            for i in 0..3 {
                let dy = (i as f32 - 1.0) * 0.026;
                m.tube([[0., dy * 0.3, 0.], [-0.12, dy, 0.11]], [[0.007; 2], [0.002; 2]], [acc, [0.95; 3]], 6);
            }
        }
        "foot-paw" => {
            m.ell([0., 0.036, 0.024], [0.068, 0.064, 0.036], sec, 10, 6);
            let claw_rgb = [[0.18, 0.15, 0.14], [0.10, 0.08, 0.08]];
            for (dx, y) in [(-0.046f32, 0.105f32), (-0.016, 0.120), (0.016, 0.120), (0.046, 0.105)] {
                m.tube([[dx * 0.65, 0.042, 0.030], [dx, y, 0.038]], [[0.019, 0.017], [0.015, 0.014]], [sec, acc], 8);
                m.ell([dx, y, 0.040], [0.016, 0.018, 0.014], acc, 6, 4);
                m.tube([[dx, y + 0.008, 0.036], [dx, y + 0.028, 0.044]], [[0.007; 2], [0.002; 2]], claw_rgb, 6);
            }
        }
        "foot-hoof" => {
            m.ell([0., 0.006, 0.008], [0.052, 0.052, 0.028], sec, 8, 6);
            for side in [-1.0f32, 1.0] {
                let mut toe = bake_tapered_tube(
                    [side * 0.024, 0.010, 0.],
                    [side * 0.024, 0.010, 0.068],
                    [0.022, 0.034],
                    [0.025, 0.042],
                    sec,
                    [0.16, 0.14, 0.13],
                    8,
                );
                for p in &mut toe.positions {
                    p[1] += (p[2] / 0.068).clamp(0., 1.) * 0.016;
                }
                toe.recompute_bounds();
                m.append(&toe);
            }
        }
        "foot-talon" => {
            m.ell([0., 0.028, 0.022], [0.044, 0.042, 0.032], sec, 8, 6);
            for dx in [-0.036f32, 0.0, 0.036] {
                let reach = 0.154 - dx.abs() * 0.52;
                m.sweep(12).add(&[
                    ([dx * 0.58, 0.042, 0.024], [0.017, 0.015], sec),
                    ([dx, 0.078, 0.014], [0.015, 0.014], lerp3(sec, acc, 0.62)),
                    ([dx * 1.22, reach - 0.034, 0.012], [0.011, 0.010], acc),
                    ([dx * 1.32, reach - 0.009, 0.027], [0.006; 2], acc),
                    ([dx * 1.33, reach, 0.051], [0.0015; 2], lerp3(acc, sec, 0.45)),
                ]);
            }
        }
        "foot-webbed" => {
            m.ell([0., 0.012, 0.012], [0.044, 0.036, 0.022], pri, 8, 6);
            m.tube([[0., 0., 0.024], [0., 0.120, 0.028]], [[0.045, 0.016], [0.095, 0.010]], [pri, acc], 10);
            for dx in [-0.062f32, 0.0, 0.062] {
                m.tube([[dx * 0.3, 0.010, 0.036], [dx, 0.135, 0.037]], [[0.012; 2], [0.007; 2]], [sec; 2], 6);
            }
        }
        "foot-pad" => {
            m.ell([0., 0.030, 0.020], [0.048, 0.044, 0.026], pri, 8, 6);
            for (dx, dy) in [(-0.045, 0.095), (-0.016, 0.115), (0.016, 0.115), (0.045, 0.095)] {
                m.tube([[dx * 0.4, 0.030, 0.026], [dx, dy, 0.034]], [[0.010; 2], [0.016, 0.010]], [pri, acc], 6);
                m.ell([dx, dy + 0.008, 0.036], [0.018, 0.018, 0.010], acc, 6, 4);
            }
        }
        "foot-flipper" => {
            m.ell([0., 0.018, 0.014], [0.056, 0.046, 0.024], sec, 10, 6);
            m.ell([0., 0.088, 0.026], [0.092, 0.132, 0.020], lerp3(sec, pri, 0.46), 24, 10);
            for x in [-0.060_f32, 0., 0.060] {
                m.sweep(10).add(&[
                    ([x * 0.25, 0.015, 0.032], [0.010, 0.008], sec),
                    ([x * 0.75, 0.093, 0.045], [0.008, 0.006], pri),
                    ([x, 0.192 - x.abs() * 0.5, 0.038], [0.002; 2], lerp3(pri, acc, 0.6)),
                ]);
            }
        }
        "horn-curved" => {
            let (p0, p1, p2, p3) =
                ([0., 0., 0.], [-0.012, -0.012, 0.085], [-0.038, -0.042, 0.160], [-0.072, -0.088, 0.210]);
            let mid = lerp3(acc, sec, 0.5);
            m.tube([p0, p1], [[0.044; 2], [0.034; 2]], [acc, mid], 10);
            m.ell(p1, [0.034; 3], mid, 10, 6);
            m.tube([p1, p2], [[0.034; 2], [0.021; 2]], [mid, sec], 10);
            m.ell(p2, [0.021; 3], sec, 10, 6);
            m.tube([p2, p3], [[0.021; 2], [0.006; 2]], [sec; 2], 10);
        }
        "horn-straight" => {
            let rings: Vec<_> = (0..=24)
                .map(|i| {
                    let t = i as f32 / 24.;
                    let ridge = if i % 3 == 1 { (1. - t).powi(2) } else { 0. };
                    let r = 0.002 + 0.034 * (1. - t).powf(0.84) + 0.003 * ridge;
                    ([0., 0., t * 0.28], [r; 2], lerp3(acc, sec, 0.14 + t * 0.81 - ridge * 0.14))
                })
                .collect();
            m.curve(16, &rings);
        }
        "horn-antler" => {
            let mid = lerp3(acc, sec, 0.5);
            m.ell([0., 0., 0.008], [0.034, 0.034, 0.016], sec, 10, 6);
            m.sweep(10).add(&[
                ([0., 0., 0.], [0.026; 2], acc),
                ([0.004, 0.012, 0.068], [0.021; 2], lerp3(acc, mid, 0.5)),
                ([0.006, 0.032, 0.138], [0.017; 2], mid),
                ([0.014, 0.044, 0.214], [0.012; 2], lerp3(mid, sec, 0.6)),
                ([0.028, 0.028, 0.296], [0.004; 2], sec),
            ]);
            m.sweep(8).add(&[
                ([0.004, 0.018, 0.092], [0.017; 2], acc),
                ([0.036, 0.044, 0.152], [0.012; 2], mid),
                ([0.068, 0.082, 0.222], [0.004; 2], sec),
            ]);
            m.sweep(8).add(&[
                ([0.006, 0.034, 0.160], [0.015; 2], mid),
                ([-0.020, 0.072, 0.226], [0.010; 2], lerp3(mid, sec, 0.5)),
                ([-0.046, 0.112, 0.294], [0.004; 2], sec),
            ]);
        }
        "horn-rhino" => {
            m.tube([[0., 0., 0.], [0., 0.04, 0.19]], [[0.052, 0.064], [0.008, 0.010]], [sec, acc], 10);
            m.tube([[0., 0.055, 0.], [0., 0.072, 0.095]], [[0.028, 0.032], [0.006; 2]], [sec, acc], 8);
        }
        "horn-tusk" => {
            let (a, b, c) = ([0.95, 0.92, 0.84], [0.98, 0.96, 0.90], [0.99, 0.98, 0.94]);
            m.tube([[0., 0., 0.], [-0.02, 0.045, 0.10]], [[0.026; 2], [0.016; 2]], [a, b], 8);
            m.ell([-0.02, 0.045, 0.10], [0.016; 3], b, 10, 6);
            m.tube([[-0.02, 0.045, 0.10], [-0.035, 0.125, 0.15]], [[0.016; 2], [0.004; 2]], [b, c], 8);
        }
        "horn-crown" => {
            let band: Vec<_> = (0..9)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    let (s, c) = ((t - 0.5) * 1.92).sin_cos();
                    ([s * 0.082, c * 0.034, 0.010], [0.015, 0.018], lerp3(sec, acc, 1.0 - (t - 0.5).abs() * 1.4))
                })
                .collect();
            m.curve(10, &band);
            for i in 0..5 {
                let (a, h) = ((i as f32 - 2.0) * 0.42, 0.135 - (i as f32 - 2.0).abs() * 0.018);
                let (s, c) = a.sin_cos();
                m.sweep(8).add(&[
                    ([s * 0.078, c * 0.032, 0.008], [0.018; 2], acc),
                    ([s * 0.094, c * 0.037, h * 0.52], [0.012; 2], lerp3(acc, sec, 0.45)),
                    ([s * 0.112, c * 0.042, h], [0.004; 2], sec),
                ]);
            }
        }
        "shell-plate" => {
            m.ell([0., 0., 0.035], [0.16, 0.21, 0.085], sec, 20, 12);
            m.ell([0., 0., 0.015], [0.175, 0.225, 0.032], acc, 20, 8);
            for x in [-0.078_f32, 0., 0.078] {
                let arc: Vec<_> = (0..=14)
                    .map(|i| {
                        let t = i as f32 / 14.;
                        let (y, bulge) = ((t - 0.5) * 0.38, (t * PI).sin().max(0.));
                        let dx = x * bulge;
                        let z = 0.035 + 0.085 * (1. - (dx / 0.16).powi(2) - (y / 0.21).powi(2)).sqrt();
                        let r = 0.003 + 0.009 * bulge;
                        ([dx, y, z], [r, r * 0.68], lerp3(sec, pri, 0.25 + bulge * 0.45))
                    })
                    .collect();
                m.curve(10, &arc);
            }
        }
        "shell-spiral" => {
            let pts: Vec<_> = (0..=40)
                .map(|i| {
                    let u = i as f32 / 40.0;
                    let (s, c) = (-0.78 + u * TAU * 2.35).sin_cos();
                    let (orbit, r) = (0.092 * (1.0 - 0.80 * u), 0.070 * (1.0 - 0.84 * u).max(0.08));
                    let band = ((u * 14.0 * PI).sin() * 0.5 + 0.5) * 0.55;
                    ([-0.025 + u * 0.125, -orbit * c, 0.092 + orbit * s], [r * 0.94, r], lerp3(acc, sec, band))
                })
                .collect();
            m.curve(14, &pts);
            m.ell([-0.020, -0.028, 0.022], [0.098, 0.118, 0.036], sec, 12, 6);
        }
        "shell-spiked" => {
            m.ell([0., 0., 0.030], [0.14, 0.18, 0.062], sec, 18, 10);
            for (sx, sy) in [(-0.07, -0.07), (0.07, -0.07), (0., 0.), (-0.07, 0.07), (0.07, 0.07)] {
                let tz = if sx == 0. { 0.194 } else { 0.155 };
                m.tube([[sx, sy, 0.055], [sx * 1.38, sy * 1.38, tz]], [[0.024; 2], [0.005; 2]], [acc, sec], 10);
            }
        }
        "crest-dorsal" => {
            for i in 0..4 {
                let (z, h) = ((i as f32 - 1.5) * 0.075, 0.12 - (i as f32 - 1.5).abs() * 0.022);
                m.tube([[0., z, 0.], [0., z - 0.02, h]], [[0.022, 0.038], [0.006, 0.010]], [sec, acc], 8);
            }
        }
        "armor-shoulder" => {
            m.ell([0., 0., 0.030], [0.114, 0.090, 0.052], sec, 16, 10);
            m.sweep(10).add(&[
                ([0., -0.066, 0.044], [0.014, 0.016], sec),
                ([0., -0.024, 0.076], [0.020, 0.022], acc),
                ([0., 0.024, 0.088], [0.018, 0.022], acc),
                ([0., 0.064, 0.064], [0.012, 0.014], lerp3(acc, sec, 0.25)),
                ([0., 0.084, 0.036], [0.006, 0.007], sec),
            ]);
            m.sweep(10).add(&[
                ([-0.098, -0.036, 0.022], [0.011, 0.014], acc),
                ([-0.054, -0.068, 0.038], [0.013, 0.016], acc),
                ([0., -0.080, 0.044], [0.014, 0.017], acc),
                ([0.054, -0.068, 0.038], [0.013, 0.016], acc),
                ([0.098, -0.036, 0.022], [0.011, 0.014], acc),
            ]);
        }
        "armor-scute" => {
            m.ell([0., 0., 0.016], [0.135, 0.165, 0.026], sec, 12, 6);
            for i in 0..4 {
                let (y, w) = ((i as f32 - 1.5) * 0.072, 0.155 - (i as f32 - 1.5).abs() * 0.012);
                let col_mid = if i % 2 == 0 { sec } else { acc };
                let col_edge = lerp3(col_mid, pri, 0.25);
                let arc: Vec<_> = (0..7)
                    .map(|k| {
                        let u = k as f32 / 6.0 * 2.0 - 1.0;
                        let u2 = u * u;
                        (
                            [u * w, y - u2 * 0.018, 0.048 - u2 * 0.046],
                            [0.024 + (1.0 - u2) * 0.012, 0.038 + (1.0 - u2) * 0.010],
                            lerp3(col_mid, col_edge, u.abs() * 0.7),
                        )
                    })
                    .collect();
                m.curve(10, &arc);
            }
        }
        "wing-feathered" => {
            m.sweep(10).add(&[
                ([0.006, 0., -0.012], [0.034, 0.024], pri),
                ([0.002, 0.036, 0.12], [0.030, 0.021], lerp3(pri, sec, 0.30)),
                ([-0.012, 0.058, 0.24], [0.024, 0.017], lerp3(pri, sec, 0.65)),
                ([-0.034, 0.062, 0.36], [0.016, 0.011], sec),
            ]);
            for i in 0..7 {
                let t = 0.14 + i as f32 * 0.14;
                let (rx, ry, rz, length) =
                    (-0.032 * t * t - 0.006, 0.062 * (1.0 - (1.0 - t).powi(2)), t * 0.36, 0.145 + 0.124 * t);
                let vane: Vec<_> = (0..=12)
                    .map(|j| {
                        let u = j as f32 / 12.;
                        let arch = (u * PI).sin().max(0.);
                        (
                            [
                                rx - length * u,
                                ry - (0.045 + t * 0.046) * u + 0.026 * arch,
                                rz + (0.066 + 0.096 * t) * u * u,
                            ],
                            [0.002 + 0.028 * (1. - u) + 0.024 * arch, 0.003 + 0.009 * (1. - u)],
                            lerp3(acc, sec, 0.14 * (1. - t) + 0.70 * u.powi(3)),
                        )
                    })
                    .collect();
                m.curve(12, &vane);
            }
        }
        "wing-bat" => {
            let (root, wrist) = ([0., 0., 0.], [-0.02, 0.07, 0.22]);
            let tips = [[-0.04, 0.09, 0.38], [-0.15, 0.03, 0.33], [-0.23, -0.02, 0.23], [-0.24, -0.04, 0.09]];
            m.tube([root, wrist], [[0.024, 0.022], [0.018, 0.016]], [sec; 2], 8);
            for tip in tips {
                m.tube([wrist, tip], [[0.013, 0.012], [0.004; 2]], [sec; 2], 6);
            }
            let mut edge = vec![tips[0]];
            for pair in [tips[0], tips[1], tips[2], tips[3], [-0.16, -0.04, 0.0], root].windows(2) {
                for j in 1..=8 {
                    let t = j as f32 / 8.;
                    edge.push(lerp3(lerp3(pair[0], pair[1], t), wrist, 0.68 * t * (1. - t)));
                }
            }
            m.append(&bake_double_sided_fan_membrane(wrist, &edge, lerp3(pri, acc, 0.24), sec));
        }
        "slime-drip" => {
            m.ell([0., 0.008, 0.014], [0.048, 0.042, 0.020], acc, 10, 6);
            m.sweep(12).add(&[
                ([0., 0.004, 0.006], [0.038, 0.036], acc),
                ([0., -0.028, 0.042], [0.022; 2], lerp3(acc, pri, 0.35)),
                ([0., -0.068, 0.074], [0.013; 2], pri),
                ([0., -0.102, 0.096], [0.027; 2], lerp3(pri, acc, 0.55)),
                ([0., -0.128, 0.104], [0.024; 2], acc),
                ([0., -0.144, 0.105], [0.008; 2], acc),
            ]);
            m.ell([0.034, -0.046, 0.048], [0.016, 0.022, 0.016], pri, 8, 6);
        }
        "slime-blob" => {
            m.ell([0., 0., 0.045], [0.085, 0.078, 0.068], acc, 16, 10);
            m.ell([-0.055, 0.038, 0.055], [0.046, 0.044, 0.042], pri, 14, 8);
            m.ell([0.058, -0.028, 0.058], [0.040, 0.038, 0.038], acc, 14, 8);
            m.ell([0.012, 0.058, 0.072], [0.028; 3], pri, 12, 8);
        }
        "slime-mantle" => {
            m.ell([0., 0.010, 0.024], [0.138, 0.148, 0.058], pri, 16, 10);
            let highlight = lerp3(pri, acc, 0.40);
            for (p, col) in m.positions.iter().zip(&mut m.colors) {
                let z = ((p[2] - 0.036) / 0.046).clamp(0., 1.);
                let c = lerp3(pri, highlight, z * z * (3.0 - 2.0 * z));
                *col = [c[0], c[1], c[2], 1.0];
            }
            let drops = [
                (-0.092f32, 0.118f32, 0.044f32),
                (-0.046, 0.148, 0.054),
                (0., 0.162, 0.058),
                (0.046, 0.144, 0.052),
                (0.092, 0.114, 0.042),
            ];
            for (i, (x, drop_len, z_out)) in drops.into_iter().enumerate() {
                let sway = if i % 2 == 0 { 0.008 } else { -0.008 };
                let mid = lerp3(pri, acc, 0.45);
                m.sweep(10).add(&[
                    ([x, -0.022, 0.034], [0.024, 0.022], pri),
                    ([x * 1.03 + sway * 0.5, -0.022 - drop_len * 0.42, z_out], [0.014; 2], mid),
                    ([x * 1.06 + sway, -0.022 - drop_len * 0.78, z_out * 0.88], [0.010; 2], acc),
                    ([x * 1.06 + sway, -0.022 - drop_len, z_out * 0.78], [0.019; 2], acc),
                    ([x * 1.06 + sway, -0.022 - drop_len - 0.014, z_out * 0.74], [0.007; 2], acc),
                ]);
            }
        }
        "fin-dorsal" => {
            let mid = lerp3(sec, acc, 0.5);
            m.sweep(12).add(&[
                ([0., 0.008, -0.008], [0.022, 0.098], sec),
                ([0., 0.002, 0.056], [0.019, 0.082], lerp3(sec, mid, 0.5)),
                ([0., -0.014, 0.122], [0.015, 0.058], mid),
                ([0., -0.042, 0.180], [0.010, 0.034], lerp3(mid, acc, 0.65)),
                ([0., -0.078, 0.222], [0.004, 0.010], acc),
            ]);
        }
        "glow-bulb" => {
            m.sweep(10).add(&[
                ([0., 0., 0.], [0.016; 2], sec),
                ([0., 0.018, 0.064], [0.012; 2], sec),
                ([0., 0.010, 0.132], [0.009; 2], lerp3(sec, acc, 0.35)),
                ([0., -0.028, 0.184], [0.008; 2], acc),
                ([0., -0.062, 0.204], [0.016; 2], acc),
            ]);
            for (c, r, col, sl, st, emit) in [
                ([0., -0.076, 0.212], [0.034, 0.038, 0.036], [0.88, 0.99, 0.74], 12, 8, 2.4),
                ([0., -0.104, 0.216], [0.018, 0.022, 0.018], [0.70, 0.96, 0.56], 10, 6, 1.8),
            ] {
                let mut orb = bake_ellipsoid(c, r, col, sl, st);
                orb.emission = vec![emit; orb.positions.len()];
                m.append(&orb);
            }
        }
        _ => {
            let color = match role {
                PartRole::VisionOrgan => iris,
                PartRole::ArmorOrOrnament | PartRole::WingOrFin => sec,
                PartRole::Mouth | PartRole::ChemicalSensor => acc,
                _ => pri,
            };
            m.ell([0., 0., 0.06], [0.065, 0.065, 0.08], color, 10, 8);
        }
    }
    m
}

/// Mirror a baked procedural part mesh across local `X = 0` while reversing triangle winding.
pub fn mirror_baked_mesh_x(src: &BakedMesh) -> BakedMesh {
    let mut out = src.clone();
    for (p, n) in out.positions.iter_mut().zip(&mut out.normals) {
        (p[0], n[0]) = (-p[0], -n[0]);
    }
    for tri in out.indices.as_chunks_mut::<3>().0 {
        tri.swap(1, 2);
    }
    out.recompute_bounds();
    out
}

/// Bake an articulated limb chain mesh given its solved world/local joint positions and radius scale.
pub fn bake_limb_chain_mesh(
    joints: &[[f32; 3]],
    chain: &LimbChain,
    radius_scale: f32,
    coat: &CoatAppearance,
) -> BakedMesh {
    bake_profiled_limb("", joints, chain, radius_scale, coat)
}

/// One continuous articulated shaft. Bone n controls the terminal hand or foot.
pub fn bake_profiled_limb(
    id: &str,
    joints: &[[f32; 3]],
    chain: &LimbChain,
    radius_scale: f32,
    coat: &CoatAppearance,
) -> BakedMesh {
    bake_limb_with_tip(id, id, joints, chain, radius_scale, coat)
}

/// Bind the fingers before adjusting the tip, so its own scale and tilt
/// move the knuckles with the hand and leave the shaft untouched.
pub fn bake_attached_limb(
    part: &crate::ModularAttachment,
    chain: &LimbChain,
    joints: &[[f32; 3]],
    mirrored: bool,
    size: f32,
    coat: &CoatAppearance,
) -> (BakedMesh, Option<[[f32; 3]; 2]>) {
    let profile = part.design.tip_profile.as_deref().unwrap_or(&part.part_id);
    let mut mesh = bake_limb_with_tip(&part.part_id, profile, joints, chain, size, coat);
    if coat.pattern == CoatPattern::Mask && part.design.pigment.is_none() && joints.len() > 1 {
        let distal = (joints.len() - 1) as f32;
        for ((color, indices), weights) in mesh.colors.iter_mut().zip(&mesh.joint_indices).zip(&mesh.joint_weights) {
            let t = indices.iter().zip(weights).map(|(&i, &w)| i as f32 * w).sum::<f32>() / distal;
            let shade = 1. - 0.4 * ((t - 0.42) / 0.58).clamp(0., 1.);
            for channel in &mut color[..3] {
                *channel *= shade;
            }
        }
    }
    // Soft bands at the actual elbow and knee bends, fixed in bind space.
    if coat.surface == crate::SurfaceTexture::SmoothSkin && joints.len() > 2 {
        for (i, &joint) in joints[1..joints.len() - 1].iter().enumerate() {
            let r = chain.segments.get(i).map_or(0.06, |segment| segment.end_radius * size).max(0.005);
            let a = normalize_or(sub(joints[i], joint), [0., 1., 0.]);
            let b = normalize_or(sub(joints[i + 2], joint), [0., -1., 0.]);
            let bend = normalize_or(add(a, b), [0., 0., 1.]);
            let axis = normalize_or(sub(a, b), a);
            for (p, color) in mesh.positions.iter().zip(&mut mesh.colors) {
                let delta = scale(sub(*p, joint), 1. / r);
                let front = dot(delta, bend).clamp(0., 1.);
                let crease = (dot(delta, axis) * 10.).cos().max(0.).powi(3);
                let gain = 1. - 0.18 * front * crease * (1. - dot(delta, delta) / 4.).max(0.);
                for c in &mut color[..3] {
                    *c *= gain;
                }
            }
        }
    }
    let mut pivots = bind_grip(&mut mesh, joints, chain, size);
    if let (Some(tip), Some(&origin)) = (part.design.tip_transform, joints.last()) {
        let q = tip.rotation(mirrored);
        let adjust = |p| add(origin, scale(crate::math::quat_rotate(q, sub(p, origin)), tip.scale));
        for ((p, n), indices) in mesh.positions.iter_mut().zip(&mut mesh.normals).zip(&mesh.joint_indices) {
            if indices[0] as usize == joints.len() - 1 && *p != origin {
                *p = adjust(*p);
                *n = crate::math::quat_rotate(q, *n);
            }
        }
        mesh.recompute_bounds();
        pivots = pivots.map(|pair| pair.map(adjust));
    }
    (mesh, pivots)
}

/// Bake an assembled limb with an independently selected hand, foot or tail tip.
pub fn bake_limb_with_tip(
    id: &str,
    tip_profile: &str,
    joints: &[[f32; 3]],
    chain: &LimbChain,
    radius_scale: f32,
    coat: &CoatAppearance,
) -> BakedMesh {
    let r_scale = if radius_scale.is_finite() { radius_scale.clamp(0.15, 4.0) } else { 1.0 };
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    if joints.len() != chain.segments.len() + 1 {
        return BakedMesh::empty();
    }
    let mut mesh = limb::shaft(id, tip_profile, joints, chain, r_scale, [primary, secondary, accent]);
    let limb_id = id;
    let id = tip_profile;
    if let (Some(&tip), Some(last_seg)) = (joints.last(), chain.segments.last()) {
        let r = last_seg.end_radius * r_scale;
        let tip_dir = if joints.len() >= 2 {
            normalize_or(sub(tip, joints[joints.len() - 2]), [0.0, 0.0, 1.0])
        } else {
            [0.0, 0.0, 1.0]
        };
        let (t_right, t_up, t_fwd) = basis_from_forward(tip_dir);
        let shaft_end = lerp3(primary, secondary, 0.71);
        let mut end_mesh = match chain.end_effector {
            EndEffectorKind::Talon | EndEffectorKind::Webbed | EndEffectorKind::Pad => {
                let (foot_id, z_tuck) = match chain.end_effector {
                    EndEffectorKind::Talon => ("foot-talon", 0.16),
                    EndEffectorKind::Webbed => ("foot-webbed", 0.28),
                    EndEffectorKind::Pad if id == "foot-boot" => ("foot-boot", 0.),
                    _ => ("foot-pad", 0.18),
                };
                let mut m = sculpt_part(foot_id, PartRole::LocomotionLimb, coat);
                let sole = m.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
                let s = r / 0.052;
                for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
                    *p = add(tip, [-p[0] * s, (sole - p[2] - 0.052) * s, -p[1] * s + r * z_tuck]);
                    *n = [-n[0], -n[2], -n[1]];
                }
                m.ell(add(tip, [0., -r * 0.28, -r * 0.12]), [r * 1.06, r * 0.72, r * 1.10], shaft_end, 12, 8);
                m.recompute_bounds();
                m
            }
            EndEffectorKind::Paw if matches!(id, "leg-tide" | "leg-sock") => {
                companions::paw(id, tip, r, primary, secondary)
            }
            EndEffectorKind::Hand if matches!(id, "arm-mitten" | "arm-relaxed") => {
                companions::mitten(tip, tip_dir, r, secondary)
            }
            EndEffectorKind::Tip if id == "tail-tide" => {
                companions::fluke(tip, tip_dir, r, primary, rgb_u8_to_srgb_f32(coat.iris_rgb))
            }
            EndEffectorKind::Tip if id == "tail-brush" => bake_ellipsoid(tip, [r; 3], accent, 12, 6),
            EndEffectorKind::Paw if id == "leg-stubclaw" => imp::foot(tip, r, primary, secondary),
            EndEffectorKind::Hand if id == "arm-stubclaw" => imp::claws(tip, t_fwd, r, primary, secondary),
            EndEffectorKind::Tip if id == "tail-scroll" => bake_ellipsoid(tip, [r; 3], primary, 14, 8),
            EndEffectorKind::Paw => {
                let foot = lerp3(primary, secondary, 0.74);
                let toes = lerp3(foot, accent, 0.16);
                let mut m =
                    bake_ellipsoid(add(tip, [0., -r * 0.24, -r * 0.52]), [r * 1.29, r * 0.76, r * 1.36], foot, 14, 8);
                let claw_rgb = [[0.21, 0.16, 0.13], [0.08, 0.07, 0.07]];
                for (spread, reach) in [(-0.94, 1.49), (-0.32, 1.74), (0.32, 1.74), (0.94, 1.49)] {
                    let toe = add(tip, [r * spread, -r * 0.54, -r * reach]);
                    m.ell(toe, [r * 0.39, r * 0.46, r * 0.64], toes, 10, 6);
                    let claw = add(toe, [0., -r * 0.08, -r * 0.51]);
                    let end = add(claw, [0., -r * 0.09, -r * 0.27]);
                    m.tube([claw, end], [[r * 0.105; 2], [r * 0.026; 2]], claw_rgb, 6);
                }
                m
            }
            EndEffectorKind::Hand => anatomy::hand(tip, t_fwd, r, primary, secondary, id == "arm-fivefinger"),
            EndEffectorKind::Hoof => {
                let mut m = BakedMesh::empty();
                m.ell(add(tip, [0., r * 0.16, -r * 0.04]), [r * 1.08, r * 0.68, r * 1.08], shaft_end, 12, 8);
                let (top_y, sole_y) = (tip[1] + r * 0.06, tip[1] - r);
                let height = (top_y - sole_y).max(1e-4);
                let shear = 0.24 * r / height;
                for side in [-1.0f32, 1.0] {
                    let (x, z) = (tip[0] + side * r * 0.46, tip[2] - r * 0.08);
                    let mut toe = bake_tapered_tube(
                        [x, top_y, z],
                        [x, sole_y, z],
                        [r * 0.44, r * 0.66],
                        [r * 0.50, r * 0.78],
                        shaft_end,
                        [0.16, 0.14, 0.13],
                        10,
                    );
                    for (p, n) in toe.positions.iter_mut().zip(&mut toe.normals) {
                        p[2] -= ((top_y - p[1]) / height).clamp(0.0, 1.0) * r * 0.24;
                        n[1] -= n[2] * shear;
                        *n = normalize_or(*n, [0.0, -1.0, 0.0]);
                    }
                    toe.recompute_bounds();
                    m.append(&toe);
                }
                m
            }
            EndEffectorKind::Claw => {
                let mut m = bake_ellipsoid(tip, [r * 1.05, r * 0.85, r * 1.05], secondary, 8, 6);
                for spread in [-0.65f32, 0.0, 0.65] {
                    let base = add(tip, scale(t_right, r * spread));
                    let end = add(add(base, scale(t_fwd, r * 2.1)), scale(t_up, -r * 0.45));
                    m.tube([base, end], [[r * 0.36, r * 0.34], [r * 0.09; 2]], [accent, secondary], 6);
                }
                m
            }
            EndEffectorKind::Pincer => {
                let mut m =
                    bake_ellipsoid(add(tip, scale(t_fwd, r * 0.5)), [r * 1.15, r * 0.88, r * 1.15], secondary, 10, 6);
                for side in [-1.0f32, 1.0] {
                    let jaw_base = add(add(tip, scale(t_fwd, r * 0.7)), scale(t_right, side * r * 0.55));
                    let jaw_mid = add(add(tip, scale(t_fwd, r * 1.95)), scale(t_right, side * r * 1.05));
                    let jaw_tip = add(add(tip, scale(t_fwd, r * 2.85)), scale(t_right, side * r * 0.22));
                    m.tube([jaw_base, jaw_mid], [[r * 0.55, r * 0.42], [r * 0.38, r * 0.30]], [secondary, accent], 8);
                    m.ell(jaw_mid, [r * 0.39; 3], accent, 8, 6);
                    m.tube([jaw_mid, jaw_tip], [[r * 0.38, r * 0.30], [r * 0.10; 2]], [accent, secondary], 8);
                }
                m
            }
            EndEffectorKind::Club => {
                let center = add(tip, scale(t_fwd, r * 0.75));
                let mut m = bake_ellipsoid(center, [r * 1.38, r * 1.12, r * 1.38], secondary, 18, 12);
                for dir in [t_right, scale(t_right, -1.0), t_up, scale(t_up, -1.0)] {
                    let ends = [add(center, scale(dir, r * 0.95)), add(center, scale(dir, r * 1.85))];
                    m.tube(ends, [[r * 0.34; 2], [r * 0.08; 2]], [accent, secondary], 8);
                }
                m
            }
            EndEffectorKind::Flipper => {
                if id == "tail-fin" || limb_id.starts_with("tail-") {
                    let mut m = BakedMesh::empty();
                    let lobe_l = add(add(tip, scale(t_fwd, r * 3.0)), scale(t_right, r * 2.2));
                    let lobe_r = add(add(tip, scale(t_fwd, r * 3.0)), scale(t_right, -r * 2.2));
                    let notch = add(tip, scale(t_fwd, r * 1.85));
                    for lobe in [lobe_l, lobe_r] {
                        m.tube([tip, lobe], [[r * 0.65, r * 0.34], [r * 0.30, r * 0.14]], [secondary, accent], 8);
                    }
                    m.tube([tip, notch], [[r * 0.85, r * 0.34], [r * 0.50, r * 0.14]], [primary, secondary], 8);
                    m.append(&bake_double_sided_fan_membrane(tip, &[lobe_l, notch, lobe_r], primary, accent));
                    m
                } else if id == "foot-flipper" || limb_id.starts_with("leg-") {
                    let mut m = BakedMesh::empty();
                    let col = lerp3(secondary, accent, 0.35);
                    m.ell(add(tip, [0., -r * 0.28, -r * 0.12]), [r * 1.06, r * 0.72, r * 1.10], shaft_end, 12, 8);
                    m.ell(add(tip, [0., -r * 0.62, -r * 1.55]), [r * 1.65, r * 0.38, r * 2.20], shaft_end, 14, 8);
                    m.ell(add(tip, [0., -r * 0.66, -r * 2.25]), [r * 1.42, r * 0.28, r * 1.35], col, 12, 6);
                    m
                } else {
                    let (blade_w, blade_n) = hand_axes(tip_dir, if tip[0] < 0.0 { -1.0 } else { 1.0 });
                    let mut m = bake_ellipsoid(tip, [r * 1.02, r * 0.88, r * 1.02], shaft_end, 10, 6);
                    let mut paddle = bake_ellipsoid([0.; 3], [1.; 3], shaft_end, 14, 10);
                    let tip_col = lerp3(secondary, accent, 0.45);
                    let lin = |a, b, c| add(scale(t_fwd, a), add(scale(blade_w, b), scale(blade_n, c)));
                    for (p, (n, col)) in
                        paddle.positions.iter_mut().zip(paddle.normals.iter_mut().zip(&mut paddle.colors))
                    {
                        let t = (p[2] + 1.0) * 0.5;
                        let wp = (0.68 + 0.82 * (t * PI).sin()).max(0.28);
                        let tp = lerp(0.62, 0.24, t);
                        *p = add(tip, lin(t * r * 3.45, p[0] * r * 1.15 * wp, p[1] * r * 0.48 * tp));
                        *n = normalize_or(lin(n[2] / 1.7, n[0] / (1.15 * wp), n[1] / (0.48 * tp)), blade_n);
                        let c = lerp3(shaft_end, tip_col, (t * t).clamp(0.0, 1.0));
                        *col = [c[0], c[1], c[2], 1.0];
                    }
                    if dot(cross(blade_w, blade_n), t_fwd) < 0.0 {
                        for tri in paddle.indices.as_chunks_mut::<3>().0 {
                            tri.swap(1, 2);
                        }
                    }
                    paddle.recompute_bounds();
                    m.append(&paddle);
                    m
                }
            }
            EndEffectorKind::Tip => {
                bake_tapered_tube(tip, add(tip, scale(t_fwd, r * 2.2)), [r; 2], [r * 0.25; 2], accent, accent, 10)
            }
        };
        // Keep hands, paws, toes, claws, hooves, pincers, clubs, and flippers crisp & fur-free
        // while keeping fluffy tail tips furry!
        if matches!(id, "arm-mitten" | "arm-relaxed" | "leg-sock") {
            for uv in &mut end_mesh.uvs {
                uv[1] = -0.80;
            }
        } else if chain.end_effector != EndEffectorKind::Tip {
            mark_fur_free(&mut end_mesh);
        }
        end_mesh.joint_indices.fill([chain.segments.len() as u16, 0, 0, 0]);
        mesh.append(&end_mesh);
    }

    shade_relief(mesh)
}

/// Angle from flat palms down towards the thighs. Mirror the roll,
/// never the anatomy. A presented hand unrolls before turning palm up.
pub const HAND_REST_ROLL: f32 = 0.82;

/// Rest-space thumb and palm directions. With the fingers pointing
/// forward (-Z), the thumbs are medial. Flexion is about thumb * side.
pub fn hand_axes(fingers: [f32; 3], side: f32) -> ([f32; 3], [f32; 3]) {
    let side = if side < 0. { -1. } else { 1. };
    let forward = normalize_or(fingers, [0., -1., 0.]);
    let hint = [-side, 0., 0.12];
    let lateral = sub(hint, scale(forward, crate::math::dot(hint, forward)));
    let thumb = normalize_or(lateral, normalize_or(cross([0., 1., 0.], forward), [1., 0., 0.]));
    let palm = scale(cross(thumb, forward), side);
    let (s, c) = HAND_REST_ROLL.sin_cos();
    (sub(scale(thumb, c), scale(palm, s)), add(scale(palm, c), scale(thumb, s)))
}

/// Two shared knuckle pivots close the digits during a grip. Returns the
/// bind positions of the extra joints appended after the wrist.
pub fn bind_grip(mesh: &mut BakedMesh, joints: &[[f32; 3]], chain: &LimbChain, size: f32) -> Option<[[f32; 3]; 2]> {
    let n = joints.len();
    if n < 2 || chain.end_effector != EndEffectorKind::Hand {
        return None;
    }
    let wrist = joints[n - 1];
    let dir = normalize_or(sub(wrist, joints[n - 2]), [0., -1., 0.]);
    let r = (chain.segments.last()?.end_radius * size).max(1e-5);
    for ((p, i), w) in mesh.positions.iter().zip(&mut mesh.joint_indices).zip(&mut mesh.joint_weights) {
        if i[0] as usize != n - 1 {
            continue;
        }
        let t = crate::math::dot(sub(*p, wrist), dir) / r;
        let a = ((t - 0.83) / 0.48).clamp(0., 1.);
        let b = ((t - 1.56) / 0.48).clamp(0., 1.);
        *i = [(n - 1) as u16, n as u16, (n + 1) as u16, 0];
        *w = [1. - a, a - b, b, 0.];
    }
    Some([add(wrist, scale(dir, r * 1.04)), add(wrist, scale(dir, r * 1.82))])
}

/// Tag vertices with `uv.y = -1.0` so volumetric fur shells suppress cleanly on bare anatomy
/// (fingers, paw pads, claws, hooves, inner ear cups) without affecting triplanar PBR shading.
fn mark_fur_free(mesh: &mut BakedMesh) {
    for uv in &mut mesh.uvs {
        uv[1] = -1.0;
    }
}

fn bake_double_sided_fan_membrane(
    hub: [f32; 3],
    rim: &[[f32; 3]],
    inner_rgb: [f32; 3],
    outer_rgb: [f32; 3],
) -> BakedMesh {
    let mut mesh = BakedMesh::empty();
    if rim.len() < 2 {
        return mesh;
    }
    let (c_in, c_out) =
        ([inner_rgb[0], inner_rgb[1], inner_rgb[2], 1.0], [outer_rgb[0], outer_rgb[1], outer_rgb[2], 1.0]);
    for w in rim.windows(2) {
        let (a, b, c) = (hub, w[0], w[1]);
        let n = normalize_or(cross(sub(b, a), sub(c, a)), [0.0, 1.0, 0.0]);
        let half = (len(sub(b, a)).max(len(sub(c, a))) * 0.004).clamp(0.0006, 0.0022);
        for (sign, tri) in [
            (1.0f32, [(a, c_in, [0.5, 0.0]), (b, c_out, [0.0, 1.0]), (c, c_out, [1.0, 1.0])]),
            (-1.0, [(a, c_in, [0.5, 0.0]), (c, c_out, [1.0, 1.0]), (b, c_out, [0.0, 1.0])]),
        ] {
            let fn_ = scale(n, sign);
            let off = scale(fn_, half);
            let base = mesh.positions.len() as u32;
            for (p, col, uv) in tri {
                mesh.push_vertex(add(p, off), fn_, uv, col);
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    mesh.recompute_bounds();
    mesh
}

fn bake_ellipsoid(center: [f32; 3], radii: [f32; 3], rgb: [f32; 3], slices: usize, stacks: usize) -> BakedMesh {
    let mut mesh = BakedMesh::empty();
    let color = [rgb[0], rgb[1], rgb[2], 1.0];
    let extent = radii.into_iter().fold(0_f32, f32::max);
    let (slices, stacks) = if extent >= 0.06 {
        (slices.max(20), stacks.max(12))
    } else if extent >= 0.023 {
        (slices.max(14), stacks.max(8))
    } else {
        (slices, stacks)
    };

    for j in 0..=stacks {
        let v = j as f32 / stacks as f32;
        let (sin_p, cos_p) = (v * PI).sin_cos();
        for i in 0..=slices {
            let u = i as f32 / slices as f32;
            let (sin_t, cos_t) = (u * TAU).sin_cos();
            let dir = [sin_p * cos_t, cos_p, sin_p * sin_t];
            let pos = std::array::from_fn(|a| center[a] + dir[a] * radii[a]);
            let normal = normalize_or(std::array::from_fn(|a| dir[a] / radii[a].max(1e-4)), [0., 1., 0.]);
            mesh.push_vertex(pos, normal, [u, v], color);
        }
    }

    let ring = slices + 1;
    for j in 0..stacks {
        for i in 0..slices {
            let (a, b, c, d) = (
                (j * ring + i) as u32,
                ((j + 1) * ring + i) as u32,
                ((j + 1) * ring + i + 1) as u32,
                (j * ring + i + 1) as u32,
            );
            if j > 0 {
                mesh.indices.extend_from_slice(&[a, d, c]);
            }
            if j + 1 < stacks {
                mesh.indices.extend_from_slice(&[a, c, b]);
            }
        }
    }
    mesh.recompute_bounds();
    mesh
}

fn bake_tapered_tube(
    start: [f32; 3],
    end: [f32; 3],
    start_radii: [f32; 2],
    end_radii: [f32; 2],
    start_rgb: [f32; 3],
    end_rgb: [f32; 3],
    slices: usize,
) -> BakedMesh {
    if len(sub(end, start)) < 1.0e-5 {
        return BakedMesh::empty();
    }
    let rings: [_; 5] = std::array::from_fn(|r| {
        let t = r as f32 / 4.0;
        (
            lerp3(start, end, t),
            [lerp(start_radii[0], end_radii[0], t), lerp(start_radii[1], end_radii[1], t)],
            lerp3(start_rgb, end_rgb, t),
        )
    });
    bake_curved_tube(&rings, slices)
}

/// Sweep a closed, smooth, strictly outward-CCW elliptical tube along a sequence of
/// `(center, [rx, ry], rgb)` rings using parallel-transport (Bishop) frames.
pub fn bake_curved_tube(rings: &[([f32; 3], [f32; 2], [f32; 3])], slices: usize) -> BakedMesh {
    let slices = slices.max(4);
    if rings.len() < 2 {
        return BakedMesh::empty();
    }
    let n = rings.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let raw = if i == 0 {
            sub(rings[1].0, rings[0].0)
        } else if i == n - 1 {
            sub(rings[n - 1].0, rings[n - 2].0)
        } else {
            sub(rings[i + 1].0, rings[i - 1].0)
        };
        tangents.push(normalize_or(raw, if i > 0 { tangents[i - 1] } else { [0.0, 0.0, 1.0] }));
    }

    let (mut right, mut up, f0) = basis_from_forward(tangents[0]);
    if dot(cross(right, up), f0) < 0.0 {
        right = scale(right, -1.0);
    }
    let mut frames = Vec::with_capacity(n);
    frames.push((right, up, tangents[0]));
    for i in 1..n {
        let (f_prev, f_curr) = (tangents[i - 1], tangents[i]);
        let axis = cross(f_prev, f_curr);
        let axis_len = len(axis);
        if axis_len > 1.0e-5 {
            let k = scale(axis, 1.0 / axis_len);
            let (s, c) = (dot(f_prev, f_curr).clamp(-1.0, 1.0).acos() * 0.5).sin_cos();
            right = normalize_or(crate::math::quat_rotate([k[0] * s, k[1] * s, k[2] * s, c], right), right);
        }
        right = normalize_or(sub(right, scale(f_curr, dot(right, f_curr))), basis_from_forward(f_curr).0);
        up = normalize_or(cross(f_curr, right), up);
        frames.push((right, up, f_curr));
    }

    let mut mesh = BakedMesh::empty();
    let stride = slices + 1;
    for (r, &(center, radii, rgb)) in rings.iter().enumerate() {
        let (rx, ry) = (radii[0].max(1.0e-4), radii[1].max(1.0e-4));
        let (fr, fu, ff) = frames[r];
        let v = r as f32 / (n - 1) as f32;
        let color = [rgb[0], rgb[1], rgb[2], 1.0];
        let (lo, hi) = (r.saturating_sub(1), (r + 1).min(n - 1));
        let d = len(sub(rings[hi].0, rings[lo].0)).max(1.0e-4);
        let (slope_rx, slope_ry) = ((rings[lo].1[0] - rings[hi].1[0]) / d, (rings[lo].1[1] - rings[hi].1[1]) / d);
        for s in 0..=slices {
            let u = s as f32 / slices as f32;
            let (sin_t, cos_t) = (u * TAU).sin_cos();
            let pos = add(center, add(scale(fr, cos_t * rx), scale(fu, sin_t * ry)));
            let slope_fwd = slope_rx * cos_t * cos_t / rx + slope_ry * sin_t * sin_t / ry;
            let normal = normalize_or(add(add(scale(fr, cos_t / rx), scale(fu, sin_t / ry)), scale(ff, slope_fwd)), ff);
            mesh.push_vertex(pos, normal, [u, v], color);
        }
    }

    for r in 0..(n - 1) {
        for s in 0..slices {
            let (a, b, c, d) = (
                (r * stride + s) as u32,
                (r * stride + s + 1) as u32,
                ((r + 1) * stride + s + 1) as u32,
                ((r + 1) * stride + s) as u32,
            );
            mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let (p0, _, rgb0) = rings[0];
    let start_idx = mesh.positions.len() as u32;
    mesh.push_vertex(p0, scale(frames[0].2, -1.0), [0.5, 0.0], [rgb0[0], rgb0[1], rgb0[2], 1.0]);
    for s in 0..slices as u32 {
        mesh.indices.extend_from_slice(&[start_idx, s + 1, s]);
    }

    let (pn, _, rgbn) = rings[n - 1];
    let end_idx = mesh.positions.len() as u32;
    mesh.push_vertex(pn, frames[n - 1].2, [0.5, 1.0], [rgbn[0], rgbn[1], rgbn[2], 1.0]);
    let last_ring = ((n - 1) * stride) as u32;
    for s in 0..slices as u32 {
        mesh.indices.extend_from_slice(&[end_idx, last_ring + s, last_ring + s + 1]);
    }

    mesh.recompute_bounds();
    mesh
}
