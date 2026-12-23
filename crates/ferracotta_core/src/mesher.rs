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

// Estimate local concavity from the one-ring neighbourhood. The tint travels
// with the sculpt and skin weights, so folds retain depth as a limb turns.
// Use the strongest bend in each direction to avoid bias from triangulation.
fn shade_relief(mut mesh: BakedMesh) -> BakedMesh {
    use crate::math::dot;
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

/// Core pure-Rust Surface Nets algorithm over a `SpineSdf`.
pub fn bake_sdf_surface_nets(sdf: &SpineSdf, coat: &CoatAppearance, config: MeshConfig) -> BakedMesh {
    let n = config.resolution.clamp(12, 80) as usize;
    let stride = n + 1;
    let (raw_min, raw_max) = sdf.bounds();
    let pad = [config.padding.max(0.04); 3];
    let bmin = sub(raw_min, pad);
    let bmax = add(raw_max, pad);
    let extent = sub(bmax, bmin);
    let step = [extent[0] / n as f32, extent[1] / n as f32, extent[2] / n as f32];

    // 1. Sample scalar SDF on all (N + 1)^3 grid vertices.
    let grid_len = stride * stride * stride;
    let mut field = vec![0.0f32; grid_len];
    let grid_idx = |x: usize, y: usize, z: usize| -> usize { (z * stride + y) * stride + x };

    for z in 0..=n {
        let pz = bmin[2] + z as f32 * step[2];
        for y in 0..=n {
            let py = bmin[1] + y as f32 * step[1];
            let row = (z * stride + y) * stride;
            for x in 0..=n {
                let px = bmin[0] + x as f32 * step[0];
                field[row + x] = sdf.eval([px, py, pz]);
            }
        }
    }

    // 2. For every grid cell with a sign change, compute the Surface Nets dual vertex.
    const CORNERS: [[usize; 3]; 8] =
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    const EDGES: [[usize; 2]; 12] =
        [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

    let cell_count = n * n * n;
    let mut cell_to_vert = vec![u32::MAX; cell_count];
    let cell_idx = |x: usize, y: usize, z: usize| -> usize { (z * n + y) * n + x };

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

                // Average all zero-crossing intersections along the 12 cell edges.
                let mut sum = [0.0f32; 3];
                let mut crossings = 0u32;
                for [a, b] in EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let denom = va - vb;
                        let t = if denom.abs() > 1.0e-8 { (va / denom).clamp(0.0, 1.0) } else { 0.5 };
                        let ca = CORNERS[a];
                        let cb = CORNERS[b];
                        let lx = lerp(ca[0] as f32, cb[0] as f32, t);
                        let ly = lerp(ca[1] as f32, cb[1] as f32, t);
                        let lz = lerp(ca[2] as f32, cb[2] as f32, t);
                        sum[0] += lx;
                        sum[1] += ly;
                        sum[2] += lz;
                        crossings += 1;
                    }
                }

                let inv = 1.0 / crossings.max(1) as f32;
                let mut pos = [
                    bmin[0] + (cx as f32 + sum[0] * inv) * step[0],
                    bmin[1] + (cy as f32 + sum[1] * inv) * step[1],
                    bmin[2] + (cz as f32 + sum[2] * inv) * step[2],
                ];

                // Refine onto exact zero isosurface while staying close to the cell.
                for _ in 0..config.project_steps {
                    let d = sdf.eval(pos);
                    if d.abs() < 1.0e-4 {
                        break;
                    }
                    let normal = sdf.normal(pos);
                    pos = sub(pos, scale(normal, d * 0.75));
                }

                let sample = sdf.sample(pos);
                let normal = sdf.normal(pos);
                let angle = normal[0].atan2(normal[1]) / TAU + 0.5;
                let uv = [angle.clamp(0.0, 1.0), sample.spine_u];
                let color = evaluate_coat_color(coat, pos, normal, sample.spine_u);

                let vert_id = mesh.positions.len() as u32;
                cell_to_vert[cell_idx(cx, cy, cz)] = vert_id;
                mesh.positions.push(pos);
                mesh.normals.push(normal);
                mesh.uvs.push(uv);
                mesh.colors.push(color);
                mesh.joint_indices.push(sample.joint_indices);
                mesh.joint_weights.push(sample.joint_weights);
            }
        }
    }

    // 3. Emit outward-wound quads for every interior sign-changing grid edge.
    let emit_quad = |indices: &mut Vec<u32>, q: [u32; 4], flip: bool| {
        if q.contains(&u32::MAX) {
            return;
        }
        if !flip {
            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        } else {
            indices.extend_from_slice(&[q[0], q[3], q[2], q[0], q[2], q[1]]);
        }
    };

    // X-axis edges: (x, y, z) -> (x + 1, y, z)
    for z in 1..n {
        for y in 1..n {
            for x in 0..n {
                let d0 = field[grid_idx(x, y, z)];
                let d1 = field[grid_idx(x + 1, y, z)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let q = [
                        cell_to_vert[cell_idx(x, y - 1, z - 1)],
                        cell_to_vert[cell_idx(x, y, z - 1)],
                        cell_to_vert[cell_idx(x, y, z)],
                        cell_to_vert[cell_idx(x, y - 1, z)],
                    ];
                    // If d0 < 0 and d1 >= 0, outward normal points +X -> CCW is (c0, c1, c2, c3).
                    emit_quad(&mut mesh.indices, q, d0 >= 0.0);
                }
            }
        }
    }

    // Y-axis edges: (x, y, z) -> (x, y + 1, z)
    for z in 1..n {
        for y in 0..n {
            for x in 1..n {
                let d0 = field[grid_idx(x, y, z)];
                let d1 = field[grid_idx(x, y + 1, z)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let q = [
                        cell_to_vert[cell_idx(x - 1, y, z - 1)],
                        cell_to_vert[cell_idx(x - 1, y, z)],
                        cell_to_vert[cell_idx(x, y, z)],
                        cell_to_vert[cell_idx(x, y, z - 1)],
                    ];
                    emit_quad(&mut mesh.indices, q, d0 >= 0.0);
                }
            }
        }
    }

    // Z-axis edges: (x, y, z) -> (x, y, z + 1)
    for z in 0..n {
        for y in 1..n {
            for x in 1..n {
                let d0 = field[grid_idx(x, y, z)];
                let d1 = field[grid_idx(x, y, z + 1)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let q = [
                        cell_to_vert[cell_idx(x - 1, y - 1, z)],
                        cell_to_vert[cell_idx(x, y - 1, z)],
                        cell_to_vert[cell_idx(x, y, z)],
                        cell_to_vert[cell_idx(x - 1, y, z)],
                    ];
                    emit_quad(&mut mesh.indices, q, d0 >= 0.0);
                }
            }
        }
    }

    mesh.recompute_bounds();
    mesh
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

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1.0e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Ventral patch shared by countershading and the broad scales on the chest.
pub fn belly_mask(coat: &CoatAppearance, pos: [f32; 3], normal: [f32; 3], spine_u: f32) -> f32 {
    let belly_strength = coat.belly_patch.clamp(0.0, 1.0);

    // Universal ventral chest + belly + throat countershading (works on BOTH upright bipeds
    // whose chest faces -Z AND quadrupeds/serpents whose underbelly faces -Y, on every texture.).
    let front_chest = (-normal[2]).clamp(0.0, 1.0);
    let under_belly = (-normal[1]).clamp(0.0, 1.0);
    let facing = (front_chest * 0.94 + under_belly * 0.96).clamp(0.0, 1.0);
    let midline = (1.0 - (pos[0].abs() / 0.21).powf(1.85)).clamp(0.0, 1.0);
    let torso_span = smoothstep(0.02, 0.14, spine_u) * (1.0 - smoothstep(0.76, 0.89, spine_u));
    let organic_edge = ((pos[1] * 18.0 + pos[2] * 11.0).sin() * (pos[0] * 14.0).cos()) * 0.055;
    let raw_belly = facing * (0.28 + 0.72 * midline) * torso_span + organic_edge;
    if belly_strength > 0.01 {
        let lo = 0.44 - belly_strength * 0.24;
        let hi = lo + 0.24;
        smoothstep(lo, hi, raw_belly) * (0.35 + 0.65 * belly_strength)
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
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let iris = rgb_u8_to_srgb_f32(coat.iris_rgb);

    if let Some(profile) = companions::Smile::for_part(part_id) {
        return companions::smile(profile, primary, secondary, accent);
    }
    if let Some(head) = heads::bake_head(part_id, coat) {
        return head;
    }
    if let Some(detail) = generic::sculpt(part_id, primary, secondary, accent, iris) {
        return detail;
    }
    match part_id {
        "arm-fivefinger" => anatomy::hand([0.; 3], [0., 1., 0.], 0.04, primary, secondary, true),
        "mark-pearls" => companions::pearls(primary, accent),
        "ear-brush" => companions::ear(primary, secondary, accent),
        "ear-fan" => companions::fan(primary, secondary, iris),
        "tuft-forelock" => companions::forelock(primary, secondary),
        "tuft-bib" => companions::bib(primary, accent),
        "fin-sunset" => companions::sail(primary, iris),
        "shell-kiln" => kiln::furnace(primary, secondary, accent),
        "horn-cinder" => imp::horn(secondary),
        "ear-imp" => imp::ear(primary, secondary, accent),
        "mouth-underbite" => imp::smile(primary, secondary, accent),
        "eye-dewdrop" | "eye-ember" | "eye-round" | "eye-wide" | "eye-cyclops" | "eye-slit" => {
            anatomy::bake_lidded_eye(part_id, coat, 0.0).unwrap()
        }
        "eye-stalk" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.024, 0.14],
                [0.024, 0.024],
                [0.018, 0.018],
                primary,
                secondary,
                10,
            );
            let ball = bake_ellipsoid([0.0, 0.026, 0.155], [0.036, 0.036, 0.034], [0.97, 0.96, 0.94], 20, 12);
            let iris_disc = bake_ellipsoid([0.0, 0.026, 0.180], [0.022, 0.022, 0.014], iris, 20, 10);
            let pupil = bake_ellipsoid([0.0, 0.026, 0.190], [0.011, 0.011, 0.008], [0.05, 0.05, 0.07], 8, 6);
            m.append(&ball);
            m.append(&iris_disc);
            m.append(&pupil);
            m.append(&bake_ellipsoid([-0.007, 0.033, 0.196], [0.004; 3], [1.; 3], 10, 6));
            m
        }
        "eye-compound" => {
            let rim = lerp3(secondary, [0.08, 0.08, 0.10], 0.45);
            let mut m = bake_ellipsoid([0.0, 0.0, 0.012], [0.060, 0.050, 0.026], rim, 14, 8);
            m.append(&bake_ellipsoid([0.0, 0.0, 0.020], [0.055, 0.046, 0.036], iris, 14, 8));
            // 19 hexagonal-grid ommatidia lenses seated over the curved corneal dome.
            let hex_col_a = lerp3(iris, accent, 0.28);
            let hex_col_b = lerp3(iris, secondary, 0.32);
            let push_lens = |dst: &mut BakedMesh, nx: f32, ny: f32, r_lens: f32, col: [f32; 3]| {
                let nz = (1.0 - (nx * nx + ny * ny).min(0.88)).sqrt();
                let pos = [nx * 0.052, ny * 0.043, 0.020 + nz * 0.035];
                dst.append(&bake_ellipsoid(pos, [r_lens, r_lens * 0.92, r_lens * 0.62], col, 8, 5));
            };
            push_lens(&mut m, 0.0, 0.0, 0.0115, hex_col_a);
            for i in 0..6 {
                let a = i as f32 * (TAU / 6.0);
                push_lens(&mut m, a.cos() * 0.36, a.sin() * 0.36, 0.0108, hex_col_b);
            }
            for i in 0..12 {
                let a = i as f32 * (TAU / 12.0) + TAU / 24.0;
                let col = if i % 2 == 0 { hex_col_a } else { hex_col_b };
                push_lens(&mut m, a.cos() * 0.70, a.sin() * 0.70, 0.0095, col);
            }
            m
        }

        // --- EARS (6) ---
        "ear-pointed" | "ear-fennec" | "ear-round" | "ear-tuft" | "ear-floppy" => {
            anatomy::ear(part_id, primary, secondary)
        }
        "ear-frill" => {
            // Swept axolotl/aquatic gill frill: fleshy root cushion + 3 gracefully arched fronds +
            // scalloped translucent gill membrane spanning between fronds.
            let mut m = bake_ellipsoid([-0.004, 0.0, 0.012], [0.022, 0.032, 0.022], primary, 10, 6);
            let tip_col = lerp3(accent, secondary, 0.45);
            let mut tips = [[0.0f32; 3]; 3];
            let mut mids = [[0.0f32; 3]; 3];
            for i in 0_i32..3 {
                let f = i as f32 - 1.0;
                let reach = 0.185 + (1.0 - f.abs()) * 0.042;
                let spread = f * 0.068;
                let p0 = [0.0, f * 0.010, 0.0];
                let p1 = [-0.014, spread * 0.36, reach * 0.38];
                let p2 = [-0.036, spread * 0.76, reach * 0.74];
                let p3 = [-0.052, spread, reach];
                mids[i as usize] = p2;
                tips[i as usize] = p3;
                m.append(&bake_curved_tube(
                    &[
                        (p0, [0.014, 0.020], primary),
                        (p1, [0.012, 0.017], accent),
                        (p2, [0.009, 0.013], accent),
                        (p3, [0.004, 0.006], tip_col),
                    ],
                    10,
                ));
            }
            let web_a = lerp3(accent, primary, 0.35);
            let web_b = lerp3(accent, secondary, 0.55);
            let notch0 = scale(add(mids[0], mids[1]), 0.48);
            let notch1 = scale(add(mids[1], mids[2]), 0.48);
            m.append(&bake_double_sided_fan_membrane(
                [-0.004, 0.0, 0.015],
                &[tips[0], notch0, tips[1], notch1, tips[2]],
                web_a,
                web_b,
            ));
            m
        }

        "mouth-snout" => anatomy::muzzle(primary, accent),
        "mouth-beak" => {
            // Smooth continuous hooked raptor beak + fleshy cere cushion at base.
            let cere = lerp3(primary, [0.84, 0.68, 0.28], 0.55);
            let gold = [0.92, 0.72, 0.22];
            let amber = [0.68, 0.46, 0.15];
            let tip_col = [0.34, 0.20, 0.07];
            let mut m = bake_ellipsoid([0.0, 0.026, 0.016], [0.064, 0.038, 0.030], cere, 12, 6);
            m.append(&bake_curved_tube(
                &[
                    ([0.0, 0.014, -0.006], [0.068, 0.052], gold),
                    ([0.0, 0.016, 0.048], [0.054, 0.042], gold),
                    ([0.0, 0.012, 0.102], [0.038, 0.032], lerp3(gold, amber, 0.5)),
                    ([0.0, 0.000, 0.146], [0.022, 0.022], amber),
                    ([0.0, -0.020, 0.174], [0.011, 0.012], lerp3(amber, tip_col, 0.6)),
                    ([0.0, -0.042, 0.184], [0.004, 0.005], tip_col),
                ],
                12,
            ));
            for side in [-1.0f32, 1.0] {
                m.append(&bake_ellipsoid([side * 0.026, 0.030, 0.036], [0.008, 0.006, 0.010], tip_col, 8, 4));
            }
            m
        }
        "mouth-fangs" => {
            // Rounded predator muzzle with sculpted whiskerpads, nose leather, and curved ivory fangs.
            let mut m = bake_curved_tube(
                &[
                    ([0.0, 0.004, -0.014], [0.106, 0.076], primary),
                    ([0.0, 0.006, 0.045], [0.094, 0.068], lerp3(primary, secondary, 0.45)),
                    ([0.0, 0.002, 0.106], [0.076, 0.054], secondary),
                    ([0.0, -0.006, 0.144], [0.054, 0.040], secondary),
                ],
                14,
            );
            for side in [-1.0f32, 1.0] {
                m.append(&bake_ellipsoid([side * 0.034, -0.014, 0.130], [0.040, 0.028, 0.032], secondary, 10, 6));
                m.append(&bake_curved_tube(
                    &[
                        ([side * 0.036, -0.018, 0.122], [0.014, 0.014], [0.95, 0.92, 0.85]),
                        ([side * 0.038, -0.046, 0.132], [0.010, 0.011], [0.97, 0.95, 0.90]),
                        ([side * 0.036, -0.074, 0.134], [0.006, 0.006], [0.98, 0.97, 0.94]),
                        ([side * 0.034, -0.092, 0.128], [0.0025, 0.0025], [0.99, 0.98, 0.96]),
                    ],
                    10,
                ));
            }
            m.append(&bake_ellipsoid([0.0, 0.022, 0.148], [0.034, 0.022, 0.024], [0.11, 0.09, 0.10], 10, 6));
            m
        }
        "mouth-grazer" => {
            // Soft rounded herbivore snout with contoured upper lip and recessed dark nostrils.
            let soft = lerp3(primary, accent, 0.65);
            let mut m = bake_curved_tube(
                &[
                    ([0.0, 0.004, -0.014], [0.100, 0.082], primary),
                    ([0.0, 0.000, 0.046], [0.094, 0.074], soft),
                    ([0.0, -0.008, 0.106], [0.086, 0.062], accent),
                    ([0.0, -0.014, 0.140], [0.072, 0.048], accent),
                ],
                14,
            );
            let lip = bake_ellipsoid([0.0, -0.022, 0.146], [0.078, 0.036, 0.034], accent, 12, 8);
            let nostril_col = lerp3(secondary, [0.10, 0.08, 0.09], 0.65);
            let nostril_l = bake_ellipsoid([-0.034, 0.014, 0.148], [0.014, 0.010, 0.012], nostril_col, 8, 5);
            let nostril_r = bake_ellipsoid([0.034, 0.014, 0.148], [0.014, 0.010, 0.012], nostril_col, 8, 5);
            m.append(&lip);
            m.append(&nostril_l);
            m.append(&nostril_r);
            m
        }
        "mouth-mandibles" => {
            // Armored labrum plate + smooth curved opposing arthropod pincers with inner teeth.
            let tip_col = lerp3(secondary, [0.10, 0.09, 0.10], 0.35);
            let mut m = bake_ellipsoid([0.0, 0.004, 0.026], [0.074, 0.046, 0.040], secondary, 12, 6);
            m.append(&bake_ellipsoid([0.0, 0.016, 0.052], [0.046, 0.024, 0.028], accent, 10, 6));
            for side in [-1.0f32, 1.0] {
                m.append(&bake_curved_tube(
                    &[
                        ([side * 0.044, -0.002, 0.026], [0.024, 0.020], secondary),
                        ([side * 0.076, -0.006, 0.078], [0.020, 0.017], lerp3(secondary, accent, 0.45)),
                        ([side * 0.082, -0.010, 0.132], [0.016, 0.013], accent),
                        ([side * 0.056, -0.014, 0.174], [0.010, 0.009], lerp3(accent, tip_col, 0.55)),
                        ([side * 0.020, -0.016, 0.196], [0.004, 0.004], tip_col),
                    ],
                    10,
                ));
                // Inner serrated cutting tooth.
                m.append(&bake_tapered_tube(
                    [side * 0.068, -0.010, 0.128],
                    [side * 0.044, -0.012, 0.142],
                    [0.009, 0.008],
                    [0.003, 0.003],
                    accent,
                    tip_col,
                    6,
                ));
            }
            m
        }
        "mouth-proboscis" => {
            // Smooth tapering curved nectar proboscis with soft basal collar.
            let mut m = bake_ellipsoid([0.0, 0.0, 0.010], [0.050, 0.046, 0.024], primary, 10, 6);
            m.append(&bake_curved_tube(
                &[
                    ([0.0, 0.0, 0.0], [0.042, 0.042], primary),
                    ([0.0, -0.006, 0.062], [0.030, 0.030], lerp3(primary, accent, 0.45)),
                    ([0.0, -0.024, 0.128], [0.021, 0.021], accent),
                    ([0.0, -0.054, 0.190], [0.014, 0.014], lerp3(accent, secondary, 0.5)),
                    ([0.0, -0.084, 0.236], [0.009, 0.009], secondary),
                    ([0.0, -0.098, 0.250], [0.006, 0.006], secondary),
                ],
                12,
            ));
            m
        }

        // --- NOSES & SENSES (6) ---
        "nose-button" => {
            let mut m = bake_ellipsoid([0., 0., 0.032], [0.040, 0.028, 0.034], [0.19, 0.135, 0.14], 24, 14);
            for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
                let width = 1. + 7.5 * p[1];
                n[0] /= width;
                n[1] -= 7.5 * p[0] * n[0];
                *n = normalize_or(*n, [0., 0., 1.]);
                p[0] *= width;
            }
            m.recompute_bounds();
            for x in [-0.017, 0.017] {
                m.append(&bake_ellipsoid([x, -0.003, 0.061], [0.008, 0.0048, 0.003], [0.055, 0.032, 0.04], 12, 6));
            }
            m
        }
        "nose-pig" => {
            // Contoured porcine snout flaring into a softly beveled disc with recessed dark nostrils.
            let pink_base = [0.90, 0.62, 0.63];
            let pink_disc = [0.95, 0.71, 0.72];
            let mut m = bake_curved_tube(
                &[
                    ([0.0, 0.0, -0.006], [0.056, 0.046], pink_base),
                    ([0.0, 0.0, 0.034], [0.054, 0.044], pink_base),
                    ([0.0, 0.002, 0.074], [0.062, 0.050], pink_disc),
                    ([0.0, 0.002, 0.088], [0.054, 0.044], pink_disc),
                ],
                14,
            );
            let nl = bake_ellipsoid([-0.020, 0.002, 0.089], [0.011, 0.016, 0.007], [0.22, 0.11, 0.14], 8, 5);
            let nr = bake_ellipsoid([0.020, 0.002, 0.089], [0.011, 0.016, 0.007], [0.22, 0.11, 0.14], 8, 5);
            m.append(&nl);
            m.append(&nr);
            m
        }
        "nose-trunk" => {
            // Continuous sweeping elephant trunk curving downward and curling at the prehensile tip.
            let mid_col = lerp3(primary, accent, 0.55);
            let mut m = bake_curved_tube(
                &[
                    ([0.0, 0.006, -0.008], [0.060, 0.056], primary),
                    ([0.0, -0.004, 0.054], [0.049, 0.046], lerp3(primary, mid_col, 0.45)),
                    ([0.0, -0.032, 0.116], [0.039, 0.036], mid_col),
                    ([0.0, -0.072, 0.172], [0.031, 0.029], lerp3(mid_col, secondary, 0.5)),
                    ([0.0, -0.104, 0.214], [0.024, 0.023], secondary),
                    ([0.0, -0.106, 0.242], [0.019, 0.018], lerp3(secondary, accent, 0.55)),
                    ([0.0, -0.090, 0.252], [0.014, 0.013], accent),
                ],
                12,
            );
            // Prehensile upper & lower trunk lip nibs.
            m.append(&bake_ellipsoid([0.0, -0.080, 0.256], [0.010, 0.008, 0.011], accent, 8, 5));
            m.append(&bake_ellipsoid([0.0, -0.096, 0.255], [0.009, 0.007, 0.009], secondary, 8, 5));
            m
        }
        "nose-ridge" => {
            // Contoured dragon/reptile nasal bridge with sculpted keratin crest and subtle nostril flares.
            let mut m = bake_curved_tube(
                &[
                    ([0.0, 0.004, -0.008], [0.048, 0.054], secondary),
                    ([0.0, 0.002, 0.044], [0.040, 0.046], lerp3(secondary, primary, 0.45)),
                    ([0.0, -0.006, 0.092], [0.030, 0.034], primary),
                    ([0.0, -0.014, 0.116], [0.020, 0.022], primary),
                ],
                12,
            );
            m.append(&bake_curved_tube(
                &[
                    ([0.0, 0.036, 0.012], [0.013, 0.022], accent),
                    ([0.0, 0.042, 0.056], [0.011, 0.024], accent),
                    ([0.0, 0.024, 0.098], [0.007, 0.014], secondary),
                ],
                8,
            ));
            for side in [-1.0f32, 1.0] {
                m.append(&bake_ellipsoid([side * 0.022, 0.002, 0.092], [0.008, 0.007, 0.011], secondary, 8, 4));
            }
            m
        }
        "antennae-feeler" => {
            // Gracefully arching sensory antenna tapering into a soft teardrop sensory club.
            let mid_col = lerp3(secondary, accent, 0.55);
            bake_curved_tube(
                &[
                    ([0.0, 0.0, -0.004], [0.018, 0.018], secondary),
                    ([0.0, 0.016, 0.056], [0.013, 0.013], lerp3(secondary, mid_col, 0.5)),
                    ([0.0, 0.046, 0.118], [0.009, 0.009], mid_col),
                    ([0.0, 0.082, 0.168], [0.008, 0.008], accent),
                    ([0.0, 0.096, 0.188], [0.017, 0.017], accent),
                    ([0.0, 0.102, 0.204], [0.008, 0.008], lerp3(accent, primary, 0.3)),
                ],
                10,
            )
        }
        "whisker-tuft" => {
            let mut m = BakedMesh::empty();
            for i in 0..3 {
                let dy = (i as f32 - 1.0) * 0.026;
                // Sweep clearly rearward (-X on right cheek, mirrored cleanly on left cheek).
                let w = bake_tapered_tube(
                    [0.0, dy * 0.3, 0.0],
                    [-0.12, dy, 0.11],
                    [0.007, 0.007],
                    [0.002, 0.002],
                    accent,
                    [0.95, 0.95, 0.95],
                    6,
                );
                m.append(&w);
            }
            m
        }

        // --- FEET & HOOVES (6 standalone attachable parts in dorsal_frame_quat space:
        //     ankle root at [0,0,0], depth downward along +Z, toes forward along +Y) ---
        "foot-paw" => {
            let mut m = bake_ellipsoid([0.0, 0.036, 0.024], [0.068, 0.064, 0.036], secondary, 10, 6);
            for (dx, len_y) in [(-0.046f32, 0.105f32), (-0.016, 0.120), (0.016, 0.120), (0.046, 0.105)] {
                let toe = bake_tapered_tube(
                    [dx * 0.65, 0.042, 0.030],
                    [dx, len_y, 0.038],
                    [0.019, 0.017],
                    [0.015, 0.014],
                    secondary,
                    accent,
                    8,
                );
                let pad = bake_ellipsoid([dx, len_y, 0.040], [0.016, 0.018, 0.014], accent, 6, 4);
                let claw = bake_tapered_tube(
                    [dx, len_y + 0.008, 0.036],
                    [dx, len_y + 0.028, 0.044],
                    [0.007, 0.007],
                    [0.002, 0.002],
                    [0.18, 0.15, 0.14],
                    [0.10, 0.08, 0.08],
                    6,
                );
                m.append(&toe);
                m.append(&pad);
                m.append(&claw);
            }
            m
        }
        "foot-hoof" => {
            let mut m = bake_ellipsoid([0.0, 0.006, 0.008], [0.052, 0.052, 0.028], secondary, 8, 6);
            let hoof_col = [0.16, 0.14, 0.13];
            for side in [-1.0f32, 1.0] {
                let mut toe = bake_tapered_tube(
                    [side * 0.024, 0.010, 0.0],
                    [side * 0.024, 0.010, 0.068],
                    [0.022, 0.034],
                    [0.025, 0.042],
                    secondary,
                    hoof_col,
                    8,
                );
                for p in &mut toe.positions {
                    let t = (p[2] / 0.068).clamp(0.0, 1.0);
                    p[1] += t * 0.016;
                }
                toe.recompute_bounds();
                m.append(&toe);
            }
            m
        }
        "foot-talon" => {
            let mut m = bake_ellipsoid([0.0, 0.028, 0.022], [0.044, 0.042, 0.032], secondary, 8, 6);
            for dx in [-0.036f32, 0.0, 0.036] {
                let reach = 0.154 - dx.abs() * 0.52;
                let claw = bake_curved_tube(
                    &[
                        ([dx * 0.58, 0.042, 0.024], [0.017, 0.015], secondary),
                        ([dx, 0.078, 0.014], [0.015, 0.014], lerp3(secondary, accent, 0.62)),
                        ([dx * 1.22, reach - 0.034, 0.012], [0.011, 0.010], accent),
                        ([dx * 1.32, reach - 0.009, 0.027], [0.006, 0.006], accent),
                        ([dx * 1.33, reach, 0.051], [0.0015; 2], lerp3(accent, secondary, 0.45)),
                    ],
                    12,
                );
                m.append(&claw);
            }
            m
        }
        "foot-webbed" => {
            let mut m = bake_ellipsoid([0.0, 0.012, 0.012], [0.044, 0.036, 0.022], primary, 8, 6);
            let web = bake_tapered_tube(
                [0.0, 0.0, 0.024],
                [0.0, 0.120, 0.028],
                [0.045, 0.016],
                [0.095, 0.010],
                primary,
                accent,
                10,
            );
            m.append(&web);
            for dx in [-0.062f32, 0.0, 0.062] {
                let ray = bake_tapered_tube(
                    [dx * 0.3, 0.010, 0.036],
                    [dx, 0.135, 0.037],
                    [0.012, 0.012],
                    [0.007, 0.007],
                    secondary,
                    secondary,
                    6,
                );
                m.append(&ray);
            }
            m
        }
        "foot-pad" => {
            let mut m = bake_ellipsoid([0.0, 0.030, 0.020], [0.048, 0.044, 0.026], primary, 8, 6);
            for (dx, dy) in [(-0.045, 0.095), (-0.016, 0.115), (0.016, 0.115), (0.045, 0.095)] {
                let toe = bake_tapered_tube(
                    [dx * 0.4, 0.030, 0.026],
                    [dx, dy, 0.034],
                    [0.010, 0.010],
                    [0.016, 0.010],
                    primary,
                    accent,
                    6,
                );
                let pad = bake_ellipsoid([dx, dy + 0.008, 0.036], [0.018, 0.018, 0.010], accent, 6, 4);
                m.append(&toe);
                m.append(&pad);
            }
            m
        }
        "foot-flipper" => {
            let mut m = bake_ellipsoid([0.0, 0.018, 0.014], [0.056, 0.046, 0.024], secondary, 10, 6);
            let blade =
                bake_ellipsoid([0.0, 0.088, 0.026], [0.092, 0.132, 0.020], lerp3(secondary, primary, 0.46), 24, 10);
            m.append(&blade);
            for x in [-0.060_f32, 0., 0.060] {
                m.append(&bake_curved_tube(
                    &[
                        ([x * 0.25, 0.015, 0.032], [0.010, 0.008], secondary),
                        ([x * 0.75, 0.093, 0.045], [0.008, 0.006], primary),
                        ([x, 0.192 - x.abs() * 0.5, 0.038], [0.002; 2], lerp3(primary, accent, 0.6)),
                    ],
                    10,
                ));
            }
            m
        }

        // --- HORNS & ANTLERS (6) ---
        "horn-curved" => {
            // Smooth ram-horn arc sweeping outward & rearward (-X, -Y, +Z) so tips clear midline
            // on frontbrow, sidebrow, dorsal, and glider mounts without sharp kinks.
            let p0 = [0.0, 0.0, 0.0];
            let p1 = [-0.012, -0.012, 0.085];
            let p2 = [-0.038, -0.042, 0.160];
            let p3 = [-0.072, -0.088, 0.210];
            let mid_col = lerp3(accent, secondary, 0.5);
            let mut m = bake_tapered_tube(p0, p1, [0.044, 0.044], [0.034, 0.034], accent, mid_col, 10);
            m.append(&bake_ellipsoid(p1, [0.034; 3], mid_col, 10, 6));
            m.append(&bake_tapered_tube(p1, p2, [0.034, 0.034], [0.021, 0.021], mid_col, secondary, 10));
            m.append(&bake_ellipsoid(p2, [0.021; 3], secondary, 10, 6));
            m.append(&bake_tapered_tube(p2, p3, [0.021, 0.021], [0.006, 0.006], secondary, secondary, 10));
            m
        }
        "horn-straight" => {
            let mut rings = Vec::new();
            for i in 0..=24 {
                let t = i as f32 / 24.;
                let ridge = if i % 3 == 1 { (1. - t).powi(2) } else { 0. };
                let radius = 0.002 + 0.034 * (1. - t).powf(0.84) + 0.003 * ridge;
                rings.push(([0., 0., t * 0.28], [radius; 2], lerp3(accent, secondary, 0.14 + t * 0.81 - ridge * 0.14)));
            }
            bake_curved_tube(&rings, 16)
        }
        "horn-antler" => {
            // Sweeping organic antler: basal coronet burr, smoothly curving main beam, and 3 curved tines.
            let mid_col = lerp3(accent, secondary, 0.5);
            let mut m = bake_ellipsoid([0.0, 0.0, 0.008], [0.034, 0.034, 0.016], secondary, 10, 6);
            m.append(&bake_curved_tube(
                &[
                    ([0.0, 0.0, 0.0], [0.026, 0.026], accent),
                    ([0.004, 0.012, 0.068], [0.021, 0.021], lerp3(accent, mid_col, 0.5)),
                    ([0.006, 0.032, 0.138], [0.017, 0.017], mid_col),
                    ([0.014, 0.044, 0.214], [0.012, 0.012], lerp3(mid_col, secondary, 0.6)),
                    ([0.028, 0.028, 0.296], [0.004, 0.004], secondary),
                ],
                10,
            ));
            // Brow tine curving outward & forward.
            m.append(&bake_curved_tube(
                &[
                    ([0.004, 0.018, 0.092], [0.017, 0.017], accent),
                    ([0.036, 0.044, 0.152], [0.012, 0.012], mid_col),
                    ([0.068, 0.082, 0.222], [0.004, 0.004], secondary),
                ],
                8,
            ));
            // Upper royal tine curving back & inward.
            m.append(&bake_curved_tube(
                &[
                    ([0.006, 0.034, 0.160], [0.015, 0.015], mid_col),
                    ([-0.020, 0.072, 0.226], [0.010, 0.010], lerp3(mid_col, secondary, 0.5)),
                    ([-0.046, 0.112, 0.294], [0.004, 0.004], secondary),
                ],
                8,
            ));
            m
        }
        "horn-rhino" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.04, 0.19],
                [0.052, 0.064],
                [0.008, 0.010],
                secondary,
                accent,
                10,
            );
            let small = bake_tapered_tube(
                [0.0, 0.055, 0.0],
                [0.0, 0.072, 0.095],
                [0.028, 0.032],
                [0.006, 0.006],
                secondary,
                accent,
                8,
            );
            m.append(&small);
            m
        }
        "horn-tusk" => {
            // Upward-curving ivory boar/warthog tusk (+Y up, -X gently outward on cheek/jaw).
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [-0.02, 0.045, 0.10],
                [0.026, 0.026],
                [0.016, 0.016],
                [0.95, 0.92, 0.84],
                [0.98, 0.96, 0.90],
                8,
            );
            let tip = bake_tapered_tube(
                [-0.02, 0.045, 0.10],
                [-0.035, 0.125, 0.15],
                [0.016, 0.016],
                [0.004, 0.004],
                [0.98, 0.96, 0.90],
                [0.99, 0.98, 0.94],
                8,
            );
            m.append(&bake_ellipsoid([-0.02, 0.045, 0.10], [0.016; 3], [0.98, 0.96, 0.90], 10, 6));
            m.append(&tip);
            m
        }
        "horn-crown" => {
            // Joined curved brow circlet uniting all 5 tapered crown spikes.
            let mut band_pts = Vec::with_capacity(9);
            for i in 0..9 {
                let t = i as f32 / 8.0;
                let angle = (t - 0.5) * 1.92;
                let col = lerp3(secondary, accent, 1.0 - (t - 0.5).abs() * 1.4);
                band_pts.push(([angle.sin() * 0.082, angle.cos() * 0.034, 0.010], [0.015, 0.018], col));
            }
            let mut m = bake_curved_tube(&band_pts, 10);
            for i in 0..5 {
                let angle = (i as f32 - 2.0) * 0.42;
                let h = 0.135 - (i as f32 - 2.0).abs() * 0.018;
                let root = [angle.sin() * 0.078, angle.cos() * 0.032, 0.008];
                let mid = [angle.sin() * 0.094, angle.cos() * 0.037, h * 0.52];
                let tip = [angle.sin() * 0.112, angle.cos() * 0.042, h];
                m.append(&bake_curved_tube(
                    &[
                        (root, [0.018, 0.018], accent),
                        (mid, [0.012, 0.012], lerp3(accent, secondary, 0.45)),
                        (tip, [0.004, 0.004], secondary),
                    ],
                    8,
                ));
            }
            m
        }

        // --- SHELLS & ARMOR (6) ---
        "shell-plate" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.035], [0.16, 0.21, 0.085], secondary, 20, 12);
            let rim = bake_ellipsoid([0.0, 0.0, 0.015], [0.175, 0.225, 0.032], accent, 20, 8);
            m.append(&rim);
            // Raised keel and paired growth ridges follow the dome.
            for x in [-0.078_f32, 0., 0.078] {
                let mut arc = Vec::new();
                for i in 0..=14 {
                    let t = i as f32 / 14.;
                    let y = (t - 0.5) * 0.38;
                    let bulge = (t * PI).sin().max(0.);
                    let dx = x * bulge;
                    let z = 0.035 + 0.085 * (1. - (dx / 0.16).powi(2) - (y / 0.21).powi(2)).sqrt();
                    let r = 0.003 + 0.009 * bulge;
                    arc.push(([dx, y, z], [r, r * 0.68], lerp3(secondary, primary, 0.25 + bulge * 0.45)));
                }
                m.append(&bake_curved_tube(&arc, 10));
            }
            m
        }
        "shell-spiral" => {
            // Swept logarithmic helical snail shell: flared dorsal aperture seating into the back
            // and coiling 2.35 turns upward into a lateral apex spire.
            let steps = 40usize;
            let mut pts = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                let u = i as f32 / steps as f32;
                let theta = -0.78 + u * TAU * 2.35;
                let orbit = 0.092 * (1.0 - 0.80 * u);
                let tube_r = 0.070 * (1.0 - 0.84 * u).max(0.08);
                let x = -0.025 + u * 0.125;
                let y = -orbit * theta.cos();
                let z = 0.092 + orbit * theta.sin();
                // Subtle ribbed whorl banding along the spiral coil.
                let band = ((u * 14.0 * PI).sin() * 0.5 + 0.5) * 0.55;
                let col = lerp3(accent, secondary, band);
                pts.push(([x, y, z], [tube_r * 0.94, tube_r], col));
            }
            let mut m = bake_curved_tube(&pts, 14);
            // Soft basal collar seating the shell smoothly onto the creature's back.
            m.append(&bake_ellipsoid([-0.020, -0.028, 0.022], [0.098, 0.118, 0.036], secondary, 12, 6));
            m
        }
        "shell-spiked" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.030], [0.14, 0.18, 0.062], secondary, 18, 10);
            for (sx, sy) in [(-0.07, -0.07), (0.07, -0.07), (0.0, 0.0), (-0.07, 0.07), (0.07, 0.07)] {
                let sp = bake_tapered_tube(
                    [sx, sy, 0.055],
                    [sx * 1.38, sy * 1.38, if sx == 0. { 0.194 } else { 0.155 }],
                    [0.024, 0.024],
                    [0.005, 0.005],
                    accent,
                    secondary,
                    10,
                );
                m.append(&sp);
            }
            m
        }
        "crest-dorsal" => {
            let mut m = BakedMesh::empty();
            for i in 0..4 {
                let z = (i as f32 - 1.5) * 0.075;
                let h = 0.12 - (i as f32 - 1.5).abs() * 0.022;
                let fin = bake_tapered_tube(
                    [0.0, z, 0.0],
                    [0.0, z - 0.02, h],
                    [0.022, 0.038],
                    [0.006, 0.010],
                    secondary,
                    accent,
                    8,
                );
                m.append(&fin);
            }
            m
        }
        "armor-shoulder" => {
            // Smooth contoured pauldron dome with curved central crest and beveled collar lip.
            let mut m = bake_ellipsoid([0.0, 0.0, 0.030], [0.114, 0.090, 0.052], secondary, 16, 10);
            let crest_col = lerp3(accent, secondary, 0.25);
            m.append(&bake_curved_tube(
                &[
                    ([0.0, -0.066, 0.044], [0.014, 0.016], secondary),
                    ([0.0, -0.024, 0.076], [0.020, 0.022], accent),
                    ([0.0, 0.024, 0.088], [0.018, 0.022], accent),
                    ([0.0, 0.064, 0.064], [0.012, 0.014], crest_col),
                    ([0.0, 0.084, 0.036], [0.006, 0.007], secondary),
                ],
                10,
            ));
            m.append(&bake_curved_tube(
                &[
                    ([-0.098, -0.036, 0.022], [0.011, 0.014], accent),
                    ([-0.054, -0.068, 0.038], [0.013, 0.016], accent),
                    ([0.0, -0.080, 0.044], [0.014, 0.017], accent),
                    ([0.054, -0.068, 0.038], [0.013, 0.016], accent),
                    ([0.098, -0.036, 0.022], [0.011, 0.014], accent),
                ],
                10,
            ));
            m
        }
        "armor-scute" => {
            // Arched overlapping armadillo-style dorsal armor bands curving over the spine.
            let mut m = bake_ellipsoid([0.0, 0.0, 0.016], [0.135, 0.165, 0.026], secondary, 12, 6);
            for i in 0..4 {
                let y = (i as f32 - 1.5) * 0.072;
                let width = 0.155 - (i as f32 - 1.5).abs() * 0.012;
                let col_mid = if i % 2 == 0 { secondary } else { accent };
                let col_edge = lerp3(col_mid, primary, 0.25);
                let mut arc = Vec::with_capacity(7);
                for k in 0..7 {
                    let u = k as f32 / 6.0 * 2.0 - 1.0; // -1..1 across back
                    let x = u * width;
                    let arch_z = 0.048 - u * u * 0.046;
                    let sweep_y = y - u * u * 0.018;
                    let r_thick = 0.024 + (1.0 - u * u) * 0.012;
                    let r_len = 0.038 + (1.0 - u * u) * 0.010;
                    let col = lerp3(col_mid, col_edge, u.abs() * 0.7);
                    arc.push(([x, sweep_y, arch_z], [r_thick, r_len], col));
                }
                m.append(&bake_curved_tube(&arc, 10));
            }
            m
        }

        // --- WINGS (2 non-limb) ---
        // On a creature's right flank (+X normal), local +Z points outward, +Y is up, and -X trails REARWARD!
        // When mirrored to the left flank via `mirror_baked_mesh_x`, both wings sweep cleanly rearward.
        "wing-feathered" => {
            // Swept feathered wing with curved leading arm tucked cleanly at root and 7 layered primaries.
            let arm_pts = [
                ([0.006, 0.0, -0.012], [0.034, 0.024], primary),
                ([0.002, 0.036, 0.12], [0.030, 0.021], lerp3(primary, secondary, 0.30)),
                ([-0.012, 0.058, 0.24], [0.024, 0.017], lerp3(primary, secondary, 0.65)),
                ([-0.034, 0.062, 0.36], [0.016, 0.011], secondary),
            ];
            let mut m = bake_curved_tube(&arm_pts, 10);
            for i in 0..7 {
                let t = 0.14 + i as f32 * 0.14;
                let root_x = -0.032 * t * t - 0.006;
                let root_y = 0.062 * (1.0 - (1.0 - t).powi(2));
                let root_z = t * 0.36;
                let length = 0.145 + 0.124 * t;
                let mut vane = Vec::new();
                for j in 0..=12 {
                    let u = j as f32 / 12.;
                    let arch = (u * PI).sin().max(0.);
                    let center = [
                        root_x - length * u,
                        root_y - (0.045 + t * 0.046) * u + 0.026 * arch,
                        root_z + (0.066 + 0.096 * t) * u * u,
                    ];
                    let width = 0.002 + 0.028 * (1. - u) + 0.024 * arch;
                    let tint = lerp3(accent, secondary, 0.14 * (1. - t) + 0.70 * u.powi(3));
                    vane.push((center, [width, 0.003 + 0.009 * (1. - u)], tint));
                }
                m.append(&bake_curved_tube(&vane, 12));
            }
            m
        }
        "wing-bat" => {
            let root = [0.0, 0.0, 0.0];
            let wrist = [-0.02, 0.07, 0.22];
            let tip0 = [-0.04, 0.09, 0.38];
            let tip1 = [-0.15, 0.03, 0.33];
            let tip2 = [-0.23, -0.02, 0.23];
            let tip3 = [-0.24, -0.04, 0.09];
            let trailing_root = [-0.16, -0.04, 0.0];

            let mut m = bake_tapered_tube(root, wrist, [0.024, 0.022], [0.018, 0.016], secondary, secondary, 8);
            for tip in [tip0, tip1, tip2, tip3] {
                let spar = bake_tapered_tube(wrist, tip, [0.013, 0.012], [0.004, 0.004], secondary, secondary, 6);
                m.append(&spar);
            }
            // Continuous double-sided leathery bat membrane spanning between consecutive finger spars.
            let mut edge = vec![tip0];
            for pair in [tip0, tip1, tip2, tip3, trailing_root, root].windows(2) {
                for j in 1..=8 {
                    let t = j as f32 / 8.;
                    let chord = lerp3(pair[0], pair[1], t);
                    edge.push(lerp3(chord, wrist, 0.68 * t * (1. - t)));
                }
            }
            let mem = bake_double_sided_fan_membrane(wrist, &edge, lerp3(primary, accent, 0.24), secondary);
            m.append(&mem);
            m
        }

        // --- SLIME & ORGANIC EXTRAS (5 non-limb) ---
        "slime-drip" => {
            // Continuous viscous teardrop drip with flared root puddle, pinched neck, heavy drop, and side bead.
            let mut m = bake_ellipsoid([0.0, 0.008, 0.014], [0.048, 0.042, 0.020], accent, 10, 6);
            m.append(&bake_curved_tube(
                &[
                    ([0.0, 0.004, 0.006], [0.038, 0.036], accent),
                    ([0.0, -0.028, 0.042], [0.022, 0.022], lerp3(accent, primary, 0.35)),
                    ([0.0, -0.068, 0.074], [0.013, 0.013], primary),
                    ([0.0, -0.102, 0.096], [0.027, 0.027], lerp3(primary, accent, 0.55)),
                    ([0.0, -0.128, 0.104], [0.024, 0.024], accent),
                    ([0.0, -0.144, 0.105], [0.008, 0.008], accent),
                ],
                12,
            ));
            m.append(&bake_ellipsoid([0.034, -0.046, 0.048], [0.016, 0.022, 0.016], primary, 8, 6));
            m
        }
        "slime-blob" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.045], [0.085, 0.078, 0.068], accent, 16, 10);
            let b1 = bake_ellipsoid([-0.055, 0.038, 0.055], [0.046, 0.044, 0.042], primary, 14, 8);
            let b2 = bake_ellipsoid([0.058, -0.028, 0.058], [0.040, 0.038, 0.038], accent, 14, 8);
            let b3 = bake_ellipsoid([0.012, 0.058, 0.072], [0.028, 0.028, 0.028], primary, 12, 8);
            m.append(&b1);
            m.append(&b2);
            m.append(&b3);
            m
        }
        "slime-mantle" => {
            // Smooth single-shell domed gelatinous cape (vertex-color highlight gradient, zero
            // coplanar intersection seams) with 5 varied curved tendrils draping softly.
            let mut m = bake_ellipsoid([0.0, 0.010, 0.024], [0.138, 0.148, 0.058], primary, 16, 10);
            let highlight = lerp3(primary, accent, 0.40);
            for (p, col) in m.positions.iter().zip(&mut m.colors) {
                let z_t = ((p[2] - 0.036) / 0.046).clamp(0.0, 1.0);
                let crest = z_t * z_t * (3.0 - 2.0 * z_t);
                let c = lerp3(primary, highlight, crest);
                *col = [c[0], c[1], c[2], 1.0];
            }
            for (i, &(x, drop_len, z_out)) in [
                (-0.092f32, 0.118f32, 0.044f32),
                (-0.046, 0.148, 0.054),
                (0.0, 0.162, 0.058),
                (0.046, 0.144, 0.052),
                (0.092, 0.114, 0.042),
            ]
            .iter()
            .enumerate()
            {
                let sway = if i % 2 == 0 { 0.008 } else { -0.008 };
                m.append(&bake_curved_tube(
                    &[
                        ([x, -0.022, 0.034], [0.024, 0.022], primary),
                        (
                            [x * 1.03 + sway * 0.5, -0.022 - drop_len * 0.42, z_out],
                            [0.014, 0.014],
                            lerp3(primary, accent, 0.45),
                        ),
                        ([x * 1.06 + sway, -0.022 - drop_len * 0.78, z_out * 0.88], [0.010, 0.010], accent),
                        ([x * 1.06 + sway, -0.022 - drop_len, z_out * 0.78], [0.019, 0.019], accent),
                        ([x * 1.06 + sway, -0.022 - drop_len - 0.014, z_out * 0.74], [0.007, 0.007], accent),
                    ],
                    10,
                ));
            }
            m
        }
        "fin-dorsal" => {
            // Swept curved aquatic dorsal fin tapering cleanly to a pointed trailing apex.
            let mid_col = lerp3(secondary, accent, 0.5);
            bake_curved_tube(
                &[
                    ([0.0, 0.008, -0.008], [0.022, 0.098], secondary),
                    ([0.0, 0.002, 0.056], [0.019, 0.082], lerp3(secondary, mid_col, 0.5)),
                    ([0.0, -0.014, 0.122], [0.015, 0.058], mid_col),
                    ([0.0, -0.042, 0.180], [0.010, 0.034], lerp3(mid_col, accent, 0.65)),
                    ([0.0, -0.078, 0.222], [0.004, 0.010], accent),
                ],
                12,
            )
        }
        "glow-bulb" => {
            // Gracefully arching anglerfish lure stalk + calyx collar + luminous lantern bulb.
            let mut m = bake_curved_tube(
                &[
                    ([0.0, 0.0, 0.0], [0.016, 0.016], secondary),
                    ([0.0, 0.018, 0.064], [0.012, 0.012], secondary),
                    ([0.0, 0.010, 0.132], [0.009, 0.009], lerp3(secondary, accent, 0.35)),
                    ([0.0, -0.028, 0.184], [0.008, 0.008], accent),
                    ([0.0, -0.062, 0.204], [0.016, 0.016], accent),
                ],
                10,
            );
            let glow_core = [0.88, 0.99, 0.74];
            let glow_tip = [0.70, 0.96, 0.56];
            let mut orb = bake_ellipsoid([0.0, -0.076, 0.212], [0.034, 0.038, 0.036], glow_core, 12, 8);
            orb.emission = vec![2.4; orb.positions.len()];
            let mut tip = bake_ellipsoid([0.0, -0.104, 0.216], [0.018, 0.022, 0.018], glow_tip, 10, 6);
            tip.emission = vec![1.8; tip.positions.len()];
            m.append(&orb);
            m.append(&tip);
            m
        }

        _ => {
            let color = match role {
                PartRole::VisionOrgan => iris,
                PartRole::ArmorOrOrnament | PartRole::WingOrFin => secondary,
                PartRole::Mouth | PartRole::ChemicalSensor => accent,
                _ => primary,
            };
            bake_ellipsoid([0.0, 0.0, 0.06], [0.065, 0.065, 0.08], color, 10, 8)
        }
    }
}

/// Mirror a baked procedural part mesh across local `X = 0` while reversing triangle winding
/// so outward face normals and back-face culling remain valid for bilateral left/right pairs.
pub fn mirror_baked_mesh_x(src: &BakedMesh) -> BakedMesh {
    let mut out = src.clone();
    for p in &mut out.positions {
        p[0] = -p[0];
    }
    for n in &mut out.normals {
        n[0] = -n[0];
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
                // Map local foot-* (+X left, +Y forward, +Z down) into creature limb-tip space
                // (-X left, -Z forward, -Y down; strictly right-handed det = +1), seating the
                // sole flat at `tip[1] - r` and bridging into the shin via an ankle dome.
                let sole = m.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
                let s = r / 0.052;
                for p in &mut m.positions {
                    *p = add(tip, [-p[0] * s, (sole - p[2] - 0.052) * s, -p[1] * s + r * z_tuck]);
                }
                for n in &mut m.normals {
                    *n = [-n[0], -n[2], -n[1]];
                }
                m.append(&bake_ellipsoid(
                    add(tip, [0.0, -r * 0.28, -r * 0.12]),
                    [r * 1.06, r * 0.72, r * 1.10],
                    shaft_end,
                    12,
                    8,
                ));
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
                let base = add(tip, [0.0, -r * 0.24, -r * 0.52]);
                let mut m = bake_ellipsoid(base, [r * 1.29, r * 0.76, r * 1.36], foot, 14, 8);
                for (spread, reach) in [(-0.94, 1.49), (-0.32, 1.74), (0.32, 1.74), (0.94, 1.49)] {
                    let toe = add(tip, [r * spread, -r * 0.54, -r * reach]);
                    m.append(&bake_ellipsoid(toe, [r * 0.39, r * 0.46, r * 0.64], toes, 10, 6));
                    let claw = add(toe, [0., -r * 0.08, -r * 0.51]);
                    m.append(&bake_tapered_tube(
                        claw,
                        add(claw, [0., -r * 0.09, -r * 0.27]),
                        [r * 0.105; 2],
                        [r * 0.026; 2],
                        [0.21, 0.16, 0.13],
                        [0.08, 0.07, 0.07],
                        6,
                    ));
                }
                m
            }
            EndEffectorKind::Hand => anatomy::hand(tip, t_fwd, r, primary, secondary, id == "arm-fivefinger"),
            EndEffectorKind::Hoof => {
                // Sculpted fetlock collar matching the shin end + flat-bottomed cloven two-toe dark keratin hoof.
                let mut m = bake_ellipsoid(
                    add(tip, [0.0, r * 0.16, -r * 0.04]),
                    [r * 1.08, r * 0.68, r * 1.08],
                    shaft_end,
                    12,
                    8,
                );
                let hoof_col = [0.16, 0.14, 0.13];
                let top_y = tip[1] + r * 0.06;
                let sole_y = tip[1] - r;
                let height = (top_y - sole_y).max(1e-4);
                for side in [-1.0f32, 1.0] {
                    let mut toe = bake_tapered_tube(
                        [tip[0] + side * r * 0.46, top_y, tip[2] - r * 0.08],
                        [tip[0] + side * r * 0.46, sole_y, tip[2] - r * 0.08],
                        [r * 0.44, r * 0.66],
                        [r * 0.50, r * 0.78],
                        shaft_end,
                        hoof_col,
                        10,
                    );
                    // Shear forward along -Z as height drops while keeping every ring & sole strictly horizontal,
                    // and apply the matching inverse-transpose shear to vertex normals.
                    let shear = 0.24 * r / height;
                    for (p, n) in toe.positions.iter_mut().zip(&mut toe.normals) {
                        let t = ((top_y - p[1]) / height).clamp(0.0, 1.0);
                        p[2] -= t * r * 0.24;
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
                    let claw =
                        bake_tapered_tube(base, end, [r * 0.36, r * 0.34], [r * 0.09, r * 0.09], accent, secondary, 6);
                    m.append(&claw);
                }
                m
            }
            EndEffectorKind::Pincer => {
                // Dual opposing armored crab pincer jaws oriented along the final limb segment.
                let mut m =
                    bake_ellipsoid(add(tip, scale(t_fwd, r * 0.5)), [r * 1.15, r * 0.88, r * 1.15], secondary, 10, 6);
                for side in [-1.0f32, 1.0] {
                    let jaw_base = add(add(tip, scale(t_fwd, r * 0.7)), scale(t_right, side * r * 0.55));
                    let jaw_mid = add(add(tip, scale(t_fwd, r * 1.95)), scale(t_right, side * r * 1.05));
                    let jaw_tip = add(add(tip, scale(t_fwd, r * 2.85)), scale(t_right, side * r * 0.22));
                    let seg1 = bake_tapered_tube(
                        jaw_base,
                        jaw_mid,
                        [r * 0.55, r * 0.42],
                        [r * 0.38, r * 0.30],
                        secondary,
                        accent,
                        8,
                    );
                    let seg2 = bake_tapered_tube(
                        jaw_mid,
                        jaw_tip,
                        [r * 0.38, r * 0.30],
                        [r * 0.10, r * 0.10],
                        accent,
                        secondary,
                        8,
                    );
                    m.append(&seg1);
                    m.append(&bake_ellipsoid(jaw_mid, [r * 0.39; 3], accent, 8, 6));
                    m.append(&seg2);
                }
                m
            }
            EndEffectorKind::Club => {
                // Heavy armored ankylosaur mace aligned to the tail tip with lateral keratin studs.
                let center = add(tip, scale(t_fwd, r * 0.75));
                let mut m = bake_ellipsoid(center, [r * 1.38, r * 1.12, r * 1.38], secondary, 18, 12);
                for dir in [t_right, scale(t_right, -1.0), t_up, scale(t_up, -1.0)] {
                    let stud_start = add(center, scale(dir, r * 0.95));
                    let stud_end = add(center, scale(dir, r * 1.85));
                    let stud = bake_tapered_tube(
                        stud_start,
                        stud_end,
                        [r * 0.34, r * 0.34],
                        [r * 0.08, r * 0.08],
                        accent,
                        secondary,
                        8,
                    );
                    m.append(&stud);
                }
                m
            }
            EndEffectorKind::Flipper => {
                if id == "tail-fin" || limb_id.starts_with("tail-") {
                    // Aquatic tail fluke oriented along the final tail segment direction.
                    let mut m = BakedMesh::empty();
                    let root = tip;
                    let lobe_l = add(add(tip, scale(t_fwd, r * 3.0)), scale(t_right, r * 2.2));
                    let lobe_r = add(add(tip, scale(t_fwd, r * 3.0)), scale(t_right, -r * 2.2));
                    let notch = add(tip, scale(t_fwd, r * 1.85));
                    let blade_l = bake_tapered_tube(
                        root,
                        lobe_l,
                        [r * 0.65, r * 0.34],
                        [r * 0.30, r * 0.14],
                        secondary,
                        accent,
                        8,
                    );
                    let blade_r = bake_tapered_tube(
                        root,
                        lobe_r,
                        [r * 0.65, r * 0.34],
                        [r * 0.30, r * 0.14],
                        secondary,
                        accent,
                        8,
                    );
                    let center_web = bake_tapered_tube(
                        root,
                        notch,
                        [r * 0.85, r * 0.34],
                        [r * 0.50, r * 0.14],
                        primary,
                        secondary,
                        8,
                    );
                    m.append(&blade_l);
                    m.append(&blade_r);
                    m.append(&center_web);
                    m.append(&bake_double_sided_fan_membrane(root, &[lobe_l, notch, lobe_r], primary, accent));
                    m
                } else if id == "foot-flipper" || limb_id.starts_with("leg-") {
                    // Broad, flat-soled forward-facing aquatic foot flipper seated onto the ankle.
                    let mut m = bake_ellipsoid(
                        add(tip, [0.0, -r * 0.28, -r * 0.12]),
                        [r * 1.06, r * 0.72, r * 1.10],
                        shaft_end,
                        12,
                        8,
                    );
                    let blade = bake_ellipsoid(
                        add(tip, [0.0, -r * 0.62, -r * 1.55]),
                        [r * 1.65, r * 0.38, r * 2.20],
                        shaft_end,
                        14,
                        8,
                    );
                    let rim = bake_ellipsoid(
                        add(tip, [0.0, -r * 0.66, -r * 2.25]),
                        [r * 1.42, r * 0.28, r * 1.35],
                        lerp3(secondary, accent, 0.35),
                        12,
                        6,
                    );
                    m.append(&blade);
                    m.append(&rim);
                    m
                } else {
                    // Broad, solid swim flipper paddle for manipulator arms (symmetric left/right).
                    let side = if tip[0] < 0.0 { -1.0 } else { 1.0 };
                    let (blade_w, blade_n) = hand_axes(tip_dir, side);
                    let mut m = bake_ellipsoid(tip, [r * 1.02, r * 0.88, r * 1.02], shaft_end, 10, 6);
                    let mut paddle = bake_ellipsoid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], shaft_end, 14, 10);
                    let tip_col = lerp3(secondary, accent, 0.45);
                    for (p, (n, col)) in
                        paddle.positions.iter_mut().zip(paddle.normals.iter_mut().zip(paddle.colors.iter_mut()))
                    {
                        // Unit sphere coords: u in [-1,1] along length, v along width, w along thickness.
                        let u = p[2];
                        let t = (u + 1.0) * 0.5; // 0 at wrist, 1 at paddle tip
                        let width_profile = (0.68 + 0.82 * (t * PI).sin()).max(0.28);
                        let thick_profile = lerp(0.62, 0.24, t);
                        let local_f = t * r * 3.45;
                        let local_w = p[0] * r * 1.15 * width_profile;
                        let local_n = p[1] * r * 0.48 * thick_profile;
                        *p =
                            add(tip, add(scale(t_fwd, local_f), add(scale(blade_w, local_w), scale(blade_n, local_n))));
                        *n = normalize_or(
                            add(
                                scale(t_fwd, n[2] / 1.7),
                                add(
                                    scale(blade_w, n[0] / (1.15 * width_profile)),
                                    scale(blade_n, n[1] / (0.48 * thick_profile)),
                                ),
                            ),
                            blade_n,
                        );
                        let c = lerp3(shaft_end, tip_col, (t * t).clamp(0.0, 1.0));
                        *col = [c[0], c[1], c[2], 1.0];
                    }
                    // Ensure outward CCW winding matches the right-handed/mirrored basis.
                    if crate::math::dot(cross(blade_w, blade_n), t_fwd) < 0.0 {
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
                // Smoothly rounded tapered plush tip instead of a blunt ball.
                bake_tapered_tube(
                    tip,
                    add(tip, scale(t_fwd, r * 2.2)),
                    [r * 1.0, r * 1.0],
                    [r * 0.25, r * 0.25],
                    accent,
                    accent,
                    10,
                )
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
    let c_in = [inner_rgb[0], inner_rgb[1], inner_rgb[2], 1.0];
    let c_out = [outer_rgb[0], outer_rgb[1], outer_rgb[2], 1.0];
    for w in rim.windows(2) {
        let a = hub;
        let b = w[0];
        let c = w[1];
        let n = normalize_or(cross(sub(b, a), sub(c, a)), [0.0, 1.0, 0.0]);
        let neg_n = scale(n, -1.0);
        let edge_len = len(sub(b, a)).max(len(sub(c, a)));
        let half = (edge_len * 0.004).clamp(0.0006, 0.0022);
        let off_f = scale(n, half);
        let off_b = scale(neg_n, half);
        // Front face (+n), offset slightly to avoid coplanar z-fighting.
        let base_f = mesh.positions.len() as u32;
        for (p, col, uv) in [(a, c_in, [0.5, 0.0]), (b, c_out, [0.0, 1.0]), (c, c_out, [1.0, 1.0])] {
            mesh.positions.push(add(p, off_f));
            mesh.normals.push(n);
            mesh.uvs.push(uv);
            mesh.colors.push(col);
            mesh.joint_indices.push([0, 0, 0, 0]);
            mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        mesh.indices.extend_from_slice(&[base_f, base_f + 1, base_f + 2]);
        // Back face (-n), opposite winding and offset along -n.
        let base_b = mesh.positions.len() as u32;
        for (p, col, uv) in [(a, c_in, [0.5, 0.0]), (c, c_out, [1.0, 1.0]), (b, c_out, [0.0, 1.0])] {
            mesh.positions.push(add(p, off_b));
            mesh.normals.push(neg_n);
            mesh.uvs.push(uv);
            mesh.colors.push(col);
            mesh.joint_indices.push([0, 0, 0, 0]);
            mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        mesh.indices.extend_from_slice(&[base_b, base_b + 1, base_b + 2]);
    }
    mesh.recompute_bounds();
    mesh
}

fn bake_ellipsoid(center: [f32; 3], radii: [f32; 3], rgb: [f32; 3], slices: usize, stacks: usize) -> BakedMesh {
    let mut mesh = BakedMesh::empty();
    let color = [rgb[0], rgb[1], rgb[2], 1.0];
    // Reserve the coarser tessellation for tiny individual details.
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
        let phi = v * PI;
        let (sin_p, cos_p) = phi.sin_cos();
        for i in 0..=slices {
            let u = i as f32 / slices as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();

            let dir = [sin_p * cos_t, cos_p, sin_p * sin_t];
            let pos = [center[0] + dir[0] * radii[0], center[1] + dir[1] * radii[1], center[2] + dir[2] * radii[2]];
            let normal = normalize_or(
                [dir[0] / radii[0].max(1e-4), dir[1] / radii[1].max(1e-4), dir[2] / radii[2].max(1e-4)],
                [0.0, 1.0, 0.0],
            );
            mesh.positions.push(pos);
            mesh.normals.push(normal);
            mesh.uvs.push([u, v]);
            mesh.colors.push(color);
            mesh.joint_indices.push([0, 0, 0, 0]);
            mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
    }

    let ring = slices + 1;
    for j in 0..stacks {
        for i in 0..slices {
            let a = (j * ring + i) as u32;
            let b = ((j + 1) * ring + i) as u32;
            let c = ((j + 1) * ring + i + 1) as u32;
            let d = (j * ring + i + 1) as u32;
            // Outward CCW winding, skipping degenerate zero-area pole triangles.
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
    let mut mesh = BakedMesh::empty();
    let axis = sub(end, start);
    let length = len(axis);
    if length < 1.0e-5 {
        return mesh;
    }
    let (right, up, forward) = basis_from_forward(axis);
    let drx_ds = (end_radii[0] - start_radii[0]) / length;
    let dry_ds = (end_radii[1] - start_radii[1]) / length;
    let rings = 4usize;

    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        let center = lerp3(start, end, t);
        let rx = lerp(start_radii[0], end_radii[0], t);
        let ry = lerp(start_radii[1], end_radii[1], t);
        let rgb = lerp3(start_rgb, end_rgb, t);
        let color = [rgb[0], rgb[1], rgb[2], 1.0];

        for s in 0..=slices {
            let u = s as f32 / slices as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let offset = add(scale(right, cos_t * rx), scale(up, sin_t * ry));
            let pos = add(center, offset);
            let rx_safe = rx.max(1e-4);
            let ry_safe = ry.max(1e-4);
            let slope_fwd = -(cos_t * cos_t * drx_ds / rx_safe + sin_t * sin_t * dry_ds / ry_safe);
            let normal = normalize_or(
                add(add(scale(right, cos_t / rx_safe), scale(up, sin_t / ry_safe)), scale(forward, slope_fwd)),
                forward,
            );
            mesh.positions.push(pos);
            mesh.normals.push(normal);
            mesh.uvs.push([u, t]);
            mesh.colors.push(color);
            mesh.joint_indices.push([0, 0, 0, 0]);
            mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
    }

    let stride = slices + 1;
    // Check orientation of (right, up, forward) so winding is always outward CCW.
    let flip = crate::math::dot(cross(right, up), forward) < 0.0;
    for r in 0..rings {
        for s in 0..slices {
            let a = (r * stride + s) as u32;
            let b = (r * stride + s + 1) as u32;
            let c = ((r + 1) * stride + s + 1) as u32;
            let d = ((r + 1) * stride + s) as u32;
            if !flip {
                mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
            } else {
                mesh.indices.extend_from_slice(&[a, c, b, a, d, c]);
            }
        }
    }

    // Cap start with a closed fan (normal -forward) so bent joints / roots never expose holes.
    let start_center_idx = mesh.positions.len() as u32;
    mesh.positions.push(start);
    mesh.normals.push(scale(forward, -1.0));
    mesh.uvs.push([0.5, 0.0]);
    mesh.colors.push([start_rgb[0], start_rgb[1], start_rgb[2], 1.0]);
    mesh.joint_indices.push([0, 0, 0, 0]);
    mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
    for s in 0..slices as u32 {
        let a = s;
        let b = s + 1;
        if !flip {
            mesh.indices.extend_from_slice(&[start_center_idx, b, a]);
        } else {
            mesh.indices.extend_from_slice(&[start_center_idx, a, b]);
        }
    }

    // Cap end with a simple fan so tubes are closed.
    let end_center_idx = mesh.positions.len() as u32;
    mesh.positions.push(end);
    mesh.normals.push(forward);
    mesh.uvs.push([0.5, 1.0]);
    mesh.colors.push([end_rgb[0], end_rgb[1], end_rgb[2], 1.0]);
    mesh.joint_indices.push([0, 0, 0, 0]);
    mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
    let last_ring_start = (rings * stride) as u32;
    for s in 0..slices as u32 {
        let a = last_ring_start + s;
        let b = last_ring_start + s + 1;
        if !flip {
            mesh.indices.extend_from_slice(&[end_center_idx, a, b]);
        } else {
            mesh.indices.extend_from_slice(&[end_center_idx, b, a]);
        }
    }

    mesh.recompute_bounds();
    mesh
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
        let fallback = if i > 0 { tangents[i - 1] } else { [0.0, 0.0, 1.0] };
        tangents.push(normalize_or(raw, fallback));
    }

    // Build parallel-transport right-handed frames `(right, up, fwd)` with `cross(right, up) = +fwd`.
    let (mut right, mut up, f0) = basis_from_forward(tangents[0]);
    if crate::math::dot(cross(right, up), f0) < 0.0 {
        right = scale(right, -1.0);
    }
    let mut frames = Vec::with_capacity(n);
    frames.push((right, up, tangents[0]));
    for i in 1..n {
        let f_prev = tangents[i - 1];
        let f_curr = tangents[i];
        let axis = cross(f_prev, f_curr);
        let axis_len = len(axis);
        if axis_len > 1.0e-5 {
            let k = scale(axis, 1.0 / axis_len);
            let cos_a = crate::math::dot(f_prev, f_curr).clamp(-1.0, 1.0);
            let (s, c) = (cos_a.acos() * 0.5).sin_cos();
            let q = [k[0] * s, k[1] * s, k[2] * s, c];
            right = normalize_or(crate::math::quat_rotate(q, right), right);
        }
        // Re-orthonormalize strictly against `f_curr`, falling back cleanly on 180° hairpins.
        let proj = sub(right, scale(f_curr, crate::math::dot(right, f_curr)));
        let fallback_r = basis_from_forward(f_curr).0;
        right = normalize_or(proj, fallback_r);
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
        let (slope_rx, slope_ry) = if r == 0 {
            let d = len(sub(rings[1].0, rings[0].0)).max(1.0e-4);
            ((rings[0].1[0] - rings[1].1[0]) / d, (rings[0].1[1] - rings[1].1[1]) / d)
        } else if r == n - 1 {
            let d = len(sub(rings[n - 1].0, rings[n - 2].0)).max(1.0e-4);
            ((rings[n - 2].1[0] - rings[n - 1].1[0]) / d, (rings[n - 2].1[1] - rings[n - 1].1[1]) / d)
        } else {
            let d = len(sub(rings[r + 1].0, rings[r - 1].0)).max(1.0e-4);
            ((rings[r - 1].1[0] - rings[r + 1].1[0]) / d, (rings[r - 1].1[1] - rings[r + 1].1[1]) / d)
        };
        for s in 0..=slices {
            let u = s as f32 / slices as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let radial = add(scale(fr, cos_t * rx), scale(fu, sin_t * ry));
            let pos = add(center, radial);
            let slope_fwd = slope_rx * cos_t * cos_t / rx + slope_ry * sin_t * sin_t / ry;
            let normal = normalize_or(add(add(scale(fr, cos_t / rx), scale(fu, sin_t / ry)), scale(ff, slope_fwd)), ff);
            mesh.positions.push(pos);
            mesh.normals.push(normal);
            mesh.uvs.push([u, v]);
            mesh.colors.push(color);
            mesh.joint_indices.push([0, 0, 0, 0]);
            mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
    }

    // Because `cross(right, up) = +fwd`, `[a, b, c, a, c, d]` is strictly outward CCW.
    for r in 0..(n - 1) {
        for s in 0..slices {
            let a = (r * stride + s) as u32;
            let b = (r * stride + s + 1) as u32;
            let c = ((r + 1) * stride + s + 1) as u32;
            let d = ((r + 1) * stride + s) as u32;
            mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    // Closed start cap (normal -f0).
    let start_idx = mesh.positions.len() as u32;
    let (p0, _, rgb0) = rings[0];
    mesh.positions.push(p0);
    mesh.normals.push(scale(frames[0].2, -1.0));
    mesh.uvs.push([0.5, 0.0]);
    mesh.colors.push([rgb0[0], rgb0[1], rgb0[2], 1.0]);
    mesh.joint_indices.push([0, 0, 0, 0]);
    mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
    for s in 0..slices as u32 {
        mesh.indices.extend_from_slice(&[start_idx, s + 1, s]);
    }

    // Closed end cap (normal +f_last).
    let end_idx = mesh.positions.len() as u32;
    let (pn, _, rgbn) = rings[n - 1];
    mesh.positions.push(pn);
    mesh.normals.push(frames[n - 1].2);
    mesh.uvs.push([0.5, 1.0]);
    mesh.colors.push([rgbn[0], rgbn[1], rgbn[2], 1.0]);
    mesh.joint_indices.push([0, 0, 0, 0]);
    mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
    let last_ring = ((n - 1) * stride) as u32;
    for s in 0..slices as u32 {
        mesh.indices.extend_from_slice(&[end_idx, last_ring + s, last_ring + s + 1]);
    }

    mesh.recompute_bounds();
    mesh
}
