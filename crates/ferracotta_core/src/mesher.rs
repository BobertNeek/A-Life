//! Pure-Rust Surface Nets isosurface mesher + procedural modular part & limb mesh bakers.
//!
//! Emits renderer-agnostic `BakedMesh` buffers with smooth analytic SDF normals,
//! coat/anatomy vertex colors, cylindrical spine UVs, and 4-bone skinning weights.

use std::f32::consts::{PI, TAU};

use crate::blueprint::{CoatAppearance, CoatPattern, CreatureBlueprint, EndEffectorKind, LimbChain, PartRole};
use crate::math::{
    add, basis_from_forward, cross, len, lerp, lerp3, max3, min3, normalize_or, rgb_u8_to_srgb_f32, scale, sub,
};
use crate::sdf::SpineSdf;

mod anatomy;
mod imp;
mod kiln;
mod limb;
pub use anatomy::{bake_jaw, bake_lidded_eye};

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
    let patches = mask_patches(blueprint, &sdf);
    apply_mask(&patches, &blueprint.coat, &mut baked);
    blueprint.design.apply_paint(&mut baked);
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
    let smoothstep = |edge0: f32, edge1: f32, x: f32| -> f32 {
        let t = ((x - edge0) / (edge1 - edge0).max(1.0e-5)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let density = coat.marking_density.clamp(0.0, 1.0);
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
    let belly_mask = if belly_strength > 0.01 {
        let lo = 0.44 - belly_strength * 0.24;
        let hi = lo + 0.24;
        smoothstep(lo, hi, raw_belly) * (0.35 + 0.65 * belly_strength)
    } else {
        0.0
    };

    let mark_mask = match coat.pattern {
        CoatPattern::Solid => 0.0,
        CoatPattern::BellyFade => {
            // Subtle warm dorsal saddle shading along back/crown to complement the light belly.
            let dorsal = (normal[1].max(0.0) * 0.65 + normal[2].max(0.0) * 0.55).clamp(0.0, 1.0);
            dorsal * density * 0.48
        }
        CoatPattern::Striped => {
            let wave = ((spine_u * 18.0 + pos[0].abs() * 5.0).sin() * 0.5 + 0.5).powf(2.0);
            let dorsal_bias = (0.35 + 0.65 * normal[1].max(0.0)).clamp(0.0, 1.0);
            let threshold = 1.0 - density * 0.72;
            ((wave - threshold) / (1.0 - threshold).max(0.08)).clamp(0.0, 1.0) * dorsal_bias
        }
        CoatPattern::Spotted => {
            let fx = (pos[0] * 14.0).sin();
            let fy = (pos[1] * 14.0).cos();
            let fz = (pos[2] * 14.0).sin();
            let spot = (fx * fy * fz * 0.5 + 0.5).clamp(0.0, 1.0);
            let threshold = 0.85 - density * 0.45;
            ((spot - threshold) / (1.0 - threshold).max(0.08)).clamp(0.0, 1.0)
        }
        CoatPattern::Saddle => {
            let mid = (1.0 - ((spine_u - 0.48).abs() * 3.0)).clamp(0.0, 1.0);
            let top = (normal[1] * 0.9 + 0.25).clamp(0.0, 1.0);
            mid * top * (0.35 + 0.65 * density)
        }
        CoatPattern::Banded => {
            let ring = (spine_u * (7.0 + density * 9.0) * std::f32::consts::TAU).sin();
            let sharp = ((ring + 0.15) * 4.0).clamp(0.0, 1.0);
            sharp * (0.45 + 0.55 * density)
        }
        CoatPattern::Dappled => {
            let a = ((pos[0] * 22.0 + pos[2] * 9.0).sin() * (pos[1] * 22.0 - pos[2] * 13.0).cos()).abs();
            let dorsal = (normal[1] * 0.8 + 0.35).clamp(0.0, 1.0);
            let thresh = 0.72 - density * 0.40;
            ((a - thresh) / (1.0 - thresh).max(0.08)).clamp(0.0, 1.0) * dorsal
        }
        CoatPattern::Mask => {
            // Dorsal cape. Face and limb markings follow the actual anchors.
            let shoulder = 1. - smoothstep(0.065, 0.175, (spine_u - 0.51).abs());
            shoulder * smoothstep(-0.62, 0.22, normal[2] + normal[0].abs() * 0.36) * (0.7 + 0.3 * density)
        }
    };

    // Blend markings over base coat, then apply crisp white/cream belly countershading cleanly on top.
    let marked = lerp3(primary, secondary, (mark_mask * (1.0 - belly_mask * 0.85)).clamp(0.0, 0.92));
    let bib = if coat.pattern == CoatPattern::BellyFade {
        // Continue the light throat into the underside of the cheeks.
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
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let iris = rgb_u8_to_srgb_f32(coat.iris_rgb);

    match part_id {
        "shell-kiln" => kiln::furnace(primary, secondary, accent),
        "horn-cinder" => imp::horn(secondary),
        "ear-imp" => imp::ear(primary, secondary, accent),
        "mouth-underbite" => imp::smile(primary, secondary, accent),
        "eye-ember" | "eye-round" | "eye-wide" | "eye-cyclops" | "eye-slit" => {
            bake_lidded_eye(part_id, coat, 0.0).unwrap()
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
            let ball = bake_ellipsoid([0.0, 0.026, 0.155], [0.036, 0.036, 0.034], [0.97, 0.96, 0.94], 10, 8);
            let iris_disc = bake_ellipsoid([0.0, 0.026, 0.180], [0.022, 0.022, 0.014], iris, 10, 6);
            let pupil = bake_ellipsoid([0.0, 0.026, 0.190], [0.011, 0.011, 0.008], [0.05, 0.05, 0.07], 8, 6);
            m.append(&ball);
            m.append(&iris_disc);
            m.append(&pupil);
            m
        }
        "eye-compound" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.018], [0.056, 0.046, 0.038], iris, 12, 8);
            for (ox, oy) in [(-0.020, 0.014), (0.020, 0.014), (0.0, -0.016), (-0.018, -0.012), (0.018, -0.012)] {
                let facet = bake_ellipsoid([ox, oy, 0.042], [0.018, 0.016, 0.014], secondary, 8, 6);
                m.append(&facet);
            }
            m
        }

        // --- EARS (6) ---
        "ear-pointed" | "ear-fennec" | "ear-round" | "ear-tuft" | "ear-floppy" => {
            anatomy::ear(part_id, primary, secondary)
        }
        "ear-frill" => {
            let mut m = BakedMesh::empty();
            for i in 0_i32..3 {
                let spread = (i as f32 - 1.0) * 0.055;
                let frond = bake_tapered_tube(
                    [0.0, 0.0, 0.0],
                    [-0.015, spread, 0.18 + (1 - (i - 1).abs()) as f32 * 0.04],
                    [0.016, 0.022],
                    [0.008, 0.010],
                    accent,
                    secondary,
                    8,
                );
                m.append(&frond);
            }
            m
        }

        "mouth-snout" => anatomy::muzzle(primary, accent),
        "mouth-beak" => {
            // Upper hooked beak curves gently downward; lower mandible sits underneath (-Y).
            let mut m = bake_tapered_tube(
                [0.0, 0.012, 0.0],
                [0.0, 0.004, 0.140],
                [0.070, 0.054],
                [0.026, 0.022],
                [0.92, 0.72, 0.22],
                [0.62, 0.42, 0.14],
                10,
            );
            let amber = [0.62, 0.42, 0.14];
            m.append(&bake_ellipsoid([0.0, 0.004, 0.140], [0.026, 0.022, 0.024], amber, 10, 6));
            m.append(&bake_tapered_tube(
                [0.0, 0.004, 0.140],
                [0.0, -0.039, 0.182],
                [0.026, 0.022],
                [0.006, 0.006],
                amber,
                [0.36, 0.22, 0.08],
                10,
            ));
            m
        }
        "mouth-fangs" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, -0.01],
                [0.0, 0.0, 0.145],
                [0.108, 0.080],
                [0.068, 0.050],
                secondary,
                secondary,
                12,
            );
            let nose = bake_ellipsoid([0.0, 0.024, 0.150], [0.034, 0.022, 0.022], [0.10, 0.09, 0.10], 10, 6);
            // Saber fangs descend downward (-Y) from the upper jaw.
            let fang_l = bake_tapered_tube(
                [-0.036, -0.022, 0.125],
                [-0.038, -0.084, 0.135],
                [0.014, 0.014],
                [0.003, 0.003],
                [0.96, 0.94, 0.88],
                [0.98, 0.97, 0.94],
                8,
            );
            let fang_r = bake_tapered_tube(
                [0.036, -0.022, 0.125],
                [0.038, -0.084, 0.135],
                [0.014, 0.014],
                [0.003, 0.003],
                [0.96, 0.94, 0.88],
                [0.98, 0.97, 0.94],
                8,
            );
            m.append(&nose);
            m.append(&fang_l);
            m.append(&fang_r);
            m
        }
        "mouth-grazer" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, -0.01],
                [0.0, -0.010, 0.135],
                [0.102, 0.084],
                [0.084, 0.060],
                accent,
                accent,
                12,
            );
            let lip = bake_ellipsoid([0.0, -0.020, 0.142], [0.082, 0.040, 0.038], accent, 10, 6);
            let nostril_l = bake_ellipsoid([-0.032, 0.018, 0.152], [0.014, 0.010, 0.010], secondary, 8, 4);
            let nostril_r = bake_ellipsoid([0.032, 0.018, 0.152], [0.014, 0.010, 0.010], secondary, 8, 4);
            m.append(&lip);
            m.append(&nostril_l);
            m.append(&nostril_r);
            m
        }
        "mouth-mandibles" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.03], [0.072, 0.048, 0.042], secondary, 10, 6);
            for side in [-1.0f32, 1.0] {
                let base = bake_tapered_tube(
                    [side * 0.048, 0.0, 0.03],
                    [side * 0.082, -0.010, 0.125],
                    [0.024, 0.020],
                    [0.016, 0.014],
                    secondary,
                    accent,
                    8,
                );
                let pincer = bake_tapered_tube(
                    [side * 0.082, -0.010, 0.125],
                    [side * 0.024, -0.016, 0.195],
                    [0.016, 0.014],
                    [0.004, 0.004],
                    accent,
                    secondary,
                    8,
                );
                m.append(&base);
                m.append(&pincer);
            }
            m
        }
        "mouth-proboscis" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, -0.022, 0.13],
                [0.045, 0.045],
                [0.022, 0.022],
                primary,
                accent,
                10,
            );
            let tip = bake_tapered_tube(
                [0.0, -0.022, 0.13],
                [0.0, -0.078, 0.24],
                [0.022, 0.022],
                [0.012, 0.012],
                accent,
                secondary,
                8,
            );
            m.append(&tip);
            m
        }

        // --- NOSES & SENSES (6) ---
        "nose-button" => bake_ellipsoid([0.0, 0.0, 0.032], [0.040, 0.028, 0.034], [0.14, 0.11, 0.12], 10, 6),
        "nose-pig" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.088],
                [0.062, 0.052],
                [0.060, 0.048],
                [0.92, 0.66, 0.66],
                [0.94, 0.70, 0.70],
                12,
            );
            let nl = bake_ellipsoid([-0.020, 0.0, 0.090], [0.012, 0.016, 0.008], [0.22, 0.12, 0.14], 8, 4);
            let nr = bake_ellipsoid([0.020, 0.0, 0.090], [0.012, 0.016, 0.008], [0.22, 0.12, 0.14], 8, 4);
            m.append(&nl);
            m.append(&nr);
            m
        }
        "nose-trunk" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, -0.035, 0.12],
                [0.058, 0.054],
                [0.038, 0.036],
                primary,
                accent,
                10,
            );
            let mid = bake_tapered_tube(
                [0.0, -0.035, 0.12],
                [0.0, -0.105, 0.21],
                [0.038, 0.036],
                [0.026, 0.024],
                accent,
                secondary,
                10,
            );
            let curl = bake_tapered_tube(
                [0.0, -0.105, 0.21],
                [0.0, -0.095, 0.245],
                [0.026, 0.024],
                [0.020, 0.018],
                secondary,
                accent,
                8,
            );
            m.append(&mid);
            m.append(&curl);
            m
        }
        "nose-ridge" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, -0.012, 0.11],
                [0.044, 0.056],
                [0.024, 0.032],
                secondary,
                primary,
                10,
            );
            let crest = bake_ellipsoid([0.0, 0.022, 0.06], [0.016, 0.030, 0.062], accent, 8, 6);
            m.append(&crest);
            m
        }
        "antennae-feeler" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.08, 0.18],
                [0.018, 0.018],
                [0.009, 0.009],
                secondary,
                accent,
                8,
            );
            let bulb = bake_ellipsoid([0.0, 0.084, 0.188], [0.020, 0.020, 0.024], accent, 8, 6);
            m.append(&bulb);
            m
        }
        "whisker-tuft" => {
            let mut m = BakedMesh::empty();
            for i in 0..3 {
                let dy = (i as f32 - 1.0) * 0.026;
                // Sweep rearward (-X on right cheek, mirrored cleanly on left cheek).
                let w = bake_tapered_tube(
                    [0.0, dy * 0.3, 0.0],
                    [-0.028, dy, 0.16],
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

        // --- FEET & HOOVES (6 standalone attachable parts) ---
        "foot-paw" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.036], [0.068, 0.036, 0.064], secondary, 10, 6);
            for (dx, len_z) in [(-0.046f32, 0.105f32), (-0.016, 0.120), (0.016, 0.120), (0.046, 0.105)] {
                let toe = bake_tapered_tube(
                    [dx * 0.65, -0.004, 0.042],
                    [dx, -0.010, len_z],
                    [0.019, 0.017],
                    [0.015, 0.014],
                    secondary,
                    accent,
                    8,
                );
                let pad = bake_ellipsoid([dx, -0.012, len_z], [0.016, 0.014, 0.018], accent, 6, 4);
                let claw = bake_tapered_tube(
                    [dx, -0.008, len_z + 0.008],
                    [dx, -0.016, len_z + 0.028],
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
            let mut m = bake_tapered_tube(
                [-0.020, 0.0, 0.0],
                [-0.022, 0.0, 0.085],
                [0.026, 0.044],
                [0.028, 0.052],
                secondary,
                [0.18, 0.15, 0.14],
                8,
            );
            let right = bake_tapered_tube(
                [0.020, 0.0, 0.0],
                [0.022, 0.0, 0.085],
                [0.026, 0.044],
                [0.028, 0.052],
                secondary,
                [0.18, 0.15, 0.14],
                8,
            );
            m.append(&right);
            m
        }
        "foot-talon" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.028], [0.044, 0.032, 0.042], secondary, 8, 6);
            for dx in [-0.036f32, 0.0, 0.036] {
                let claw = bake_tapered_tube(
                    [dx * 0.6, 0.0, 0.04],
                    [dx * 1.3, -0.018, 0.14],
                    [0.016, 0.014],
                    [0.003, 0.003],
                    accent,
                    secondary,
                    8,
                );
                m.append(&claw);
            }
            m
        }
        "foot-webbed" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.12],
                [0.045, 0.016],
                [0.095, 0.010],
                primary,
                accent,
                10,
            );
            for dx in [-0.062f32, 0.0, 0.062] {
                let ray = bake_tapered_tube(
                    [dx * 0.3, 0.0, 0.01],
                    [dx, 0.0, 0.135],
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
            let mut m = bake_ellipsoid([0.0, 0.0, 0.03], [0.048, 0.026, 0.044], primary, 8, 6);
            for (dx, dz) in [(-0.045, 0.095), (-0.016, 0.115), (0.016, 0.115), (0.045, 0.095)] {
                let toe = bake_tapered_tube(
                    [dx * 0.4, 0.0, 0.03],
                    [dx, 0.0, dz],
                    [0.010, 0.010],
                    [0.016, 0.010],
                    primary,
                    accent,
                    6,
                );
                let pad = bake_ellipsoid([dx, 0.0, dz + 0.008], [0.018, 0.010, 0.018], accent, 6, 4);
                m.append(&toe);
                m.append(&pad);
            }
            m
        }
        "foot-flipper" => bake_ellipsoid([0.0, 0.0, 0.09], [0.092, 0.022, 0.135], secondary, 12, 6),

        // --- HORNS & ANTLERS (6) ---
        "horn-curved" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.05, 0.13],
                [0.044, 0.044],
                [0.026, 0.026],
                accent,
                secondary,
                10,
            );
            let tip = bake_tapered_tube(
                [0.0, 0.05, 0.13],
                [0.0, 0.14, 0.21],
                [0.026, 0.026],
                [0.006, 0.006],
                secondary,
                secondary,
                10,
            );
            m.append(&bake_ellipsoid([0.0, 0.05, 0.13], [0.026; 3], secondary, 10, 6));
            m.append(&tip);
            m
        }
        "horn-straight" => {
            bake_tapered_tube([0.0, 0.0, 0.0], [0.0, 0.0, 0.28], [0.036, 0.036], [0.005, 0.005], accent, secondary, 10)
        }
        "horn-antler" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, 0.04, 0.18],
                [0.028, 0.028],
                [0.016, 0.016],
                accent,
                secondary,
                8,
            );
            let b1 = bake_tapered_tube(
                [0.0, 0.02, 0.10],
                [0.065, 0.08, 0.22],
                [0.018, 0.018],
                [0.005, 0.005],
                accent,
                secondary,
                8,
            );
            let b2 = bake_tapered_tube(
                [0.0, 0.04, 0.17],
                [-0.045, 0.11, 0.29],
                [0.015, 0.015],
                [0.004, 0.004],
                accent,
                secondary,
                8,
            );
            let b3 = bake_tapered_tube(
                [0.0, 0.04, 0.18],
                [0.030, 0.01, 0.30],
                [0.014, 0.014],
                [0.004, 0.004],
                accent,
                secondary,
                8,
            );
            m.append(&b1);
            m.append(&b2);
            m.append(&b3);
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
            // Upward-curving ivory boar/warthog tusk (+Y up, +X gently outward).
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.02, 0.045, 0.10],
                [0.026, 0.026],
                [0.016, 0.016],
                [0.95, 0.92, 0.84],
                [0.98, 0.96, 0.90],
                8,
            );
            let tip = bake_tapered_tube(
                [0.02, 0.045, 0.10],
                [0.035, 0.125, 0.15],
                [0.016, 0.016],
                [0.004, 0.004],
                [0.98, 0.96, 0.90],
                [0.99, 0.98, 0.94],
                8,
            );
            m.append(&bake_ellipsoid([0.02, 0.045, 0.10], [0.016; 3], [0.98, 0.96, 0.90], 10, 6));
            m.append(&tip);
            m
        }
        "horn-crown" => {
            let mut m = BakedMesh::empty();
            for i in 0..5 {
                let angle = (i as f32 - 2.0) * 0.42;
                let h = 0.13 - (i as f32 - 2.0).abs() * 0.018;
                let spike = bake_tapered_tube(
                    [angle.sin() * 0.075, angle.cos() * 0.03, 0.0],
                    [angle.sin() * 0.11, angle.cos() * 0.04, h],
                    [0.018, 0.018],
                    [0.004, 0.004],
                    accent,
                    secondary,
                    8,
                );
                m.append(&spike);
            }
            m
        }

        // --- SHELLS & ARMOR (6) ---
        "shell-plate" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.035], [0.16, 0.21, 0.085], secondary, 14, 8);
            let rim = bake_ellipsoid([0.0, 0.0, 0.015], [0.175, 0.225, 0.032], accent, 12, 6);
            m.append(&rim);
            m
        }
        "shell-spiral" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.09], [0.13, 0.15, 0.13], accent, 12, 8);
            let w1 = bake_ellipsoid([0.035, 0.02, 0.13], [0.095, 0.105, 0.095], secondary, 10, 6);
            let w2 = bake_ellipsoid([0.068, 0.035, 0.15], [0.056, 0.062, 0.056], accent, 10, 6);
            m.append(&w1);
            m.append(&w2);
            m
        }
        "shell-spiked" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.030], [0.14, 0.18, 0.062], secondary, 12, 8);
            for (sx, sy) in [(-0.07, -0.07), (0.07, -0.07), (0.0, 0.0), (-0.07, 0.07), (0.07, 0.07)] {
                let sp = bake_tapered_tube(
                    [sx, sy, 0.055],
                    [sx * 1.25, sy * 1.25, 0.155],
                    [0.024, 0.024],
                    [0.005, 0.005],
                    accent,
                    secondary,
                    8,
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
            let mut m = bake_ellipsoid([0.0, 0.0, 0.032], [0.11, 0.085, 0.052], secondary, 10, 6);
            let ridge = bake_tapered_tube(
                [0.0, -0.02, 0.045],
                [0.0, 0.04, 0.10],
                [0.026, 0.055],
                [0.008, 0.018],
                accent,
                secondary,
                8,
            );
            m.append(&ridge);
            m
        }
        "armor-scute" => {
            // Overlapping armadillo-style dorsal bands (ry=0.046 > half-spacing 0.0375).
            let mut m = BakedMesh::empty();
            for i in 0..4 {
                let y = (i as f32 - 1.5) * 0.075;
                let band = bake_ellipsoid(
                    [0.0, y, 0.028],
                    [0.15, 0.046, 0.048],
                    if i % 2 == 0 { secondary } else { accent },
                    10,
                    6,
                );
                m.append(&band);
            }
            m
        }

        // --- WINGS (2 non-limb) ---
        // On a creature's right flank (+X normal), local +Z points outward, +Y is up, and -X trails REARWARD!
        // When mirrored to the left flank via `mirror_baked_mesh_x`, both wings sweep cleanly rearward.
        "wing-feathered" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [-0.03, 0.06, 0.36],
                [0.036, 0.026],
                [0.020, 0.012],
                primary,
                secondary,
                8,
            );
            for i in 0..7 {
                let t = 0.14 + i as f32 * 0.14;
                let feather = bake_tapered_tube(
                    [-0.03 * t, 0.06 * t, t * 0.36],
                    [-0.16 - t * 0.12, 0.01 - t * 0.04, t * 0.36 + 0.13],
                    [0.046, 0.012],
                    [0.010, 0.004],
                    accent,
                    secondary,
                    6,
                );
                m.append(&feather);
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
            let mem = bake_double_sided_fan_membrane(
                wrist,
                &[tip0, tip1, tip2, tip3, trailing_root, root],
                primary,
                secondary,
            );
            m.append(&mem);
            m
        }

        // --- SLIME & ORGANIC EXTRAS (5 non-limb) ---
        "slime-drip" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, -0.09, 0.10],
                [0.038, 0.038],
                [0.014, 0.014],
                accent,
                primary,
                10,
            );
            let drop = bake_ellipsoid([0.0, -0.115, 0.11], [0.028, 0.036, 0.028], accent, 10, 6);
            m.append(&drop);
            m
        }
        "slime-blob" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.045], [0.085, 0.078, 0.068], accent, 12, 8);
            let b1 = bake_ellipsoid([-0.055, 0.038, 0.055], [0.046, 0.044, 0.042], primary, 10, 6);
            let b2 = bake_ellipsoid([0.058, -0.028, 0.058], [0.040, 0.038, 0.038], accent, 10, 6);
            let b3 = bake_ellipsoid([0.012, 0.058, 0.072], [0.028, 0.028, 0.028], primary, 8, 6);
            m.append(&b1);
            m.append(&b2);
            m.append(&b3);
            m
        }
        "slime-mantle" => {
            let mut m = bake_ellipsoid([0.0, 0.0, 0.032], [0.13, 0.15, 0.054], primary, 12, 8);
            for i in 0..4 {
                let x = (i as f32 - 1.5) * 0.055;
                let drip = bake_tapered_tube(
                    [x, -0.04, 0.042],
                    [x * 1.05, -0.14, 0.068],
                    [0.024, 0.022],
                    [0.010, 0.010],
                    primary,
                    accent,
                    8,
                );
                let bead = bake_ellipsoid([x * 1.05, -0.15, 0.072], [0.018, 0.022, 0.018], accent, 8, 6);
                m.append(&drip);
                m.append(&bead);
            }
            m
        }
        "fin-dorsal" => {
            bake_tapered_tube([0.0, 0.0, 0.0], [0.0, -0.05, 0.22], [0.022, 0.095], [0.008, 0.022], secondary, accent, 8)
        }
        "glow-bulb" => {
            let mut m = bake_tapered_tube(
                [0.0, 0.0, 0.0],
                [0.0, -0.05, 0.18],
                [0.014, 0.014],
                [0.008, 0.008],
                secondary,
                secondary,
                8,
            );
            let orb = bake_ellipsoid([0.0, -0.06, 0.20], [0.036, 0.036, 0.040], [0.85, 0.98, 0.72], 12, 8);
            m.append(&orb);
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
    let r_scale = if radius_scale.is_finite() { radius_scale.clamp(0.15, 4.0) } else { 1.0 };
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    if joints.len() != chain.segments.len() + 1 {
        return BakedMesh::empty();
    }
    let mut mesh = limb::shaft(id, joints, chain, r_scale, primary, secondary, accent);
    if let (Some(&tip), Some(last_seg)) = (joints.last(), chain.segments.last()) {
        let r = last_seg.end_radius * r_scale;
        let tip_dir = if joints.len() >= 2 {
            normalize_or(sub(tip, joints[joints.len() - 2]), [0.0, 0.0, 1.0])
        } else {
            [0.0, 0.0, 1.0]
        };
        let (t_right, t_up, t_fwd) = basis_from_forward(tip_dir);
        let mut end_mesh = match chain.end_effector {
            EndEffectorKind::Talon | EndEffectorKind::Webbed | EndEffectorKind::Pad => {
                let id = match chain.end_effector {
                    EndEffectorKind::Talon => "foot-talon",
                    EndEffectorKind::Webbed => "foot-webbed",
                    _ => "foot-pad",
                };
                let mut m = bake_fixed_part(id, PartRole::LocomotionLimb, coat);
                // Turn the catalog's outward-facing +Z into model-forward.
                // Seat the lowest pad at the same plane as the original paw.
                let floor = m.positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
                for p in &mut m.positions {
                    *p = add(tip, scale([-p[0], p[1] - floor - 0.052, -p[2]], r / 0.052));
                }
                for n in &mut m.normals {
                    *n = [-n[0], n[1], -n[2]];
                }
                m
            }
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
            EndEffectorKind::Hand => anatomy::hand(tip, t_fwd, r, primary, secondary),
            EndEffectorKind::Hoof => {
                // Sculpted fetlock + cloven two-toe dark keratin hoof with clear center cleft.
                let mut m =
                    bake_ellipsoid(add(tip, [0.0, r * 0.30, 0.0]), [r * 0.96, r * 0.72, r * 0.96], secondary, 8, 6);
                let hoof_col = [0.16, 0.14, 0.13];
                for side in [-1.0f32, 1.0] {
                    let toe = bake_tapered_tube(
                        add(tip, [side * r * 0.36, r * 0.25, 0.0]),
                        add(tip, [side * r * 0.44, -r * 0.85, -r * 0.25]),
                        [r * 0.46, r * 0.78],
                        [r * 0.52, r * 0.92],
                        secondary,
                        hoof_col,
                        8,
                    );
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
                let mut m = bake_ellipsoid(center, [r * 1.38, r * 1.12, r * 1.38], secondary, 12, 8);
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
                        6,
                    );
                    m.append(&stud);
                }
                m
            }
            EndEffectorKind::Flipper => {
                // Aquatic fluke / paddle oriented along the final segment direction (tail fluke sweeps rearward!).
                let mut m = BakedMesh::empty();
                let root = tip;
                let lobe_l = add(add(tip, scale(t_fwd, r * 3.0)), scale(t_right, r * 2.2));
                let lobe_r = add(add(tip, scale(t_fwd, r * 3.0)), scale(t_right, -r * 2.2));
                let notch = add(tip, scale(t_fwd, r * 1.85));
                let blade_l =
                    bake_tapered_tube(root, lobe_l, [r * 0.65, r * 0.34], [r * 0.30, r * 0.14], secondary, accent, 8);
                let blade_r =
                    bake_tapered_tube(root, lobe_r, [r * 0.65, r * 0.34], [r * 0.30, r * 0.14], secondary, accent, 8);
                let center_web =
                    bake_tapered_tube(root, notch, [r * 0.85, r * 0.34], [r * 0.50, r * 0.14], primary, secondary, 8);
                m.append(&blade_l);
                m.append(&blade_r);
                m.append(&center_web);
                m.append(&bake_double_sided_fan_membrane(root, &[lobe_l, notch, lobe_r], primary, accent));
                m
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
        if chain.end_effector != EndEffectorKind::Tip {
            mark_fur_free(&mut end_mesh);
        }
        end_mesh.joint_indices.fill([chain.segments.len() as u16, 0, 0, 0]);
        mesh.append(&end_mesh);
    }

    mesh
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
        // Front face (+n)
        let base_f = mesh.positions.len() as u32;
        for (p, col, uv) in [(a, c_in, [0.5, 0.0]), (b, c_out, [0.0, 1.0]), (c, c_out, [1.0, 1.0])] {
            mesh.positions.push(p);
            mesh.normals.push(n);
            mesh.uvs.push(uv);
            mesh.colors.push(col);
            mesh.joint_indices.push([0, 0, 0, 0]);
            mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        mesh.indices.extend_from_slice(&[base_f, base_f + 1, base_f + 2]);
        // Share the exact edge positions across folds. Opposite winding handles culling.
        let base_b = mesh.positions.len() as u32;
        for (p, col, uv) in [(a, c_in, [0.5, 0.0]), (c, c_out, [1.0, 1.0]), (b, c_out, [0.0, 1.0])] {
            mesh.positions.push(p);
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
