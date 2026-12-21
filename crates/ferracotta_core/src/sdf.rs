//! Analytic smooth-minimum capsule-spline SDF evaluator, surface queries, and raycasting.

use crate::blueprint::{AttachmentAnchor, BodyCore, CreatureBlueprint, PartRole, SpineNode, SymmetryMode};
use crate::math::{
    add, all_finite, distance, dot, is_valid_dir, len, lerp, lerp3, max3, min3, mirror_x, normalize_or, scale,
    smin_poly, sub,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfHit {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
    pub spine_segment: u8,
    pub segment_t: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedAttachmentPoint {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub spine_segment: u8,
    pub mirrored: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfSample {
    pub distance: f32,
    /// Normalized coordinate along the entire spine `[0.0 = tail/base, 1.0 = head/tip]`.
    pub spine_u: f32,
    /// Top 4 influencing spine node indices (for smooth skinning).
    pub joint_indices: [u16; 4],
    /// Normalized skinning weights summing to `1.0`.
    pub joint_weights: [f32; 4],
    /// Dominant spine segment index.
    pub primary_segment: u8,
    /// Parameter `t` in `[0, 1]` along the dominant spine segment.
    pub primary_t: f32,
}

/// Compiled SDF representation of a creature's body core (including smooth-blended
/// shoulder/hip/tail socket collars for attached articulated limbs).
#[derive(Debug, Clone)]
pub struct SpineSdf {
    nodes: Vec<SpineNode>,
    /// Optional seamless smooth-min root collars `(base_node, tip_node, smooth_k)` fusing
    /// attached limb sockets organically into the torso mesh.
    limb_collars: Vec<(SpineNode, SpineNode, f32)>,
    collar_bones: Vec<usize>,
    smooth_k: f32,
    cumulative_u: Vec<f32>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

impl SpineSdf {
    /// Hash the field actually sampled by the mesher. Moving a horn, renaming
    /// an animal, or repainting an eye cannot change these samples.
    pub fn geometry_key(&self, config: crate::MeshConfig) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&config.resolution.to_le_bytes());
        h.update(&config.padding.to_le_bytes());
        h.update(&config.project_steps.to_le_bytes());
        h.update(&self.smooth_k.to_le_bytes());
        h.update(&(self.nodes.len() as u32).to_le_bytes());
        let write = |h: &mut blake3::Hasher, n: &SpineNode| {
            for x in n.position.into_iter().chain(n.stretch).chain([n.radius, n.roll_rad]) {
                h.update(&x.to_le_bytes());
            }
        };
        for n in &self.nodes {
            write(&mut h, n);
        }
        for (a, b, k) in &self.limb_collars {
            write(&mut h, a);
            write(&mut h, b);
            h.update(&k.to_le_bytes());
        }
        for &slot in &self.collar_bones {
            h.update(&(slot as u16).to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
    /// Build a spine-only SDF (without limb root collars), used for resolving limb root anchors.
    pub fn from_blueprint_spine_only(blueprint: &CreatureBlueprint) -> Self {
        match &blueprint.core {
            BodyCore::SdfSpine { nodes, smooth_k } => Self::new(nodes.clone(), *smooth_k),
            BodyCore::RiggedBase { bone_scales, .. } => {
                let spine_scale = bone_scales.get("Spine").copied().unwrap_or([1.0, 1.0, 1.0]);
                let head_scale = bone_scales.get("Head").copied().unwrap_or([1.0, 1.0, 1.0]);
                let nodes = vec![
                    SpineNode::new([0.0, 0.36 * spine_scale[1], 0.04], 0.20 * spine_scale[0])
                        .with_stretch([1.0, 0.95, 0.95]),
                    SpineNode::new([0.0, 0.62 * spine_scale[1], 0.0], 0.21 * spine_scale[0]),
                    SpineNode::new([0.0, 0.88 * spine_scale[1], -0.02], 0.13),
                    SpineNode::new([0.0, 1.02 * spine_scale[1], -0.06], 0.19).with_stretch([
                        head_scale[0],
                        head_scale[1],
                        head_scale[2],
                    ]),
                ];
                Self::new(nodes, 0.12)
            }
        }
    }

    /// Build the full creature torso SDF including seamless smooth-min limb root collars.
    pub fn from_blueprint(blueprint: &CreatureBlueprint) -> Self {
        let mut sdf = Self::from_blueprint_spine_only(blueprint);
        if !matches!(blueprint.core, BodyCore::SdfSpine { .. }) {
            return sdf;
        }

        // Solve neutral idle limb bone directions so each smooth-min shoulder/hip/tail collar
        // aligns 100% collinearly with the actual upper limb segment (zero misplaced bulges!).
        let neutral_pose = crate::ik::solve_creature_pose(blueprint, crate::ik::AnimationActivity::Idle, 0.0, 0.0, 0.0);

        let mut collars = Vec::new();
        for att in &blueprint.attachments {
            let Some(chain) = &att.limb_chain else {
                continue;
            };
            let Some(first_seg) = chain.segments.first() else {
                continue;
            };
            if matches!(att.anchor, AttachmentAnchor::LimbJoint { .. }) {
                continue;
            }
            let mean_scale = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
            let base_r = (first_seg.start_radius * mean_scale * 1.06).clamp(0.028, 0.24);
            let collar_len = (first_seg.length * mean_scale * 0.26).clamp(0.03, 0.10);
            let k = (base_r * 0.68).clamp(0.03, 0.10);

            for (slot, solved) in neutral_pose.limbs.iter().enumerate().filter(|(_, l)| l.attachment_id == att.id) {
                if solved.joints.len() < 2 {
                    continue;
                }
                sdf.collar_bones.push(slot);
                let root = solved.joints[0];
                let next = solved.joints[1];
                let dir = normalize_or(sub(next, root), [0.0, -1.0, 0.0]);
                if att.role == PartRole::ManipulatorLimb {
                    // Girdle from the chest to the acromion, then a rounded
                    // deltoid tapering into the upper arm. The shoulder stays
                    // rooted on the torso when the animated arm swings up.
                    let outward = sdf.normal(root);
                    let cap = add(root, scale(outward, base_r * 0.21));
                    let inner = add(sub(root, scale(outward, base_r * 0.94)), [0., base_r * 0.35, 0.]);
                    let shoulder = SpineNode::new(cap, base_r * 1.13).with_stretch([1.0, 1.02, 0.91]);
                    sdf.collar_bones.push(slot);
                    collars.push((SpineNode::new(inner, base_r * 0.89), shoulder, k));
                    collars.push((
                        shoulder,
                        SpineNode::new(add(cap, scale(dir, collar_len * 1.32)), base_r * 0.82),
                        k * 0.45,
                    ));
                    continue;
                }
                if att.role == PartRole::LocomotionLimb {
                    // A fuller rearward haunch flows into a narrower femur.
                    let crest = add(root, [0., base_r * 0.52, base_r * 0.28]);
                    let belly = add(root, scale(dir, collar_len * 1.38));
                    collars.push((
                        SpineNode::new(crest, base_r * 1.15).with_stretch([1., 1., 1.1]),
                        SpineNode::new(belly, base_r * 0.94),
                        k,
                    ));
                    continue;
                }
                // Embed base slightly inward along -dir so smooth-min creates a clean anatomical socket.
                let inner_base = sub(root, scale(dir, base_r * 0.30));
                let outer_tip = add(root, scale(dir, collar_len));
                collars.push((SpineNode::new(inner_base, base_r * 1.04), SpineNode::new(outer_tip, base_r * 0.86), k));
            }
        }

        if !collars.is_empty() {
            for (a, b, k) in &collars {
                let pad = *k * 0.55;
                for n in [a, b] {
                    let ext =
                        [n.radius * n.stretch[0] + pad, n.radius * n.stretch[1] + pad, n.radius * n.stretch[2] + pad];
                    sdf.bounds_min = min3(sdf.bounds_min, sub(n.position, ext));
                    sdf.bounds_max = max3(sdf.bounds_max, add(n.position, ext));
                }
            }
            sdf.limb_collars = collars;
        }
        sdf
    }

    pub fn new(nodes: Vec<SpineNode>, smooth_k: f32) -> Self {
        let mut cumulative_u = Vec::with_capacity(nodes.len());
        let mut total_len = 0.0f32;
        cumulative_u.push(0.0);
        for pair in nodes.windows(2) {
            total_len += distance(pair[0].position, pair[1].position).max(1.0e-4);
            cumulative_u.push(total_len);
        }
        if total_len > 1.0e-5 {
            for u in &mut cumulative_u {
                *u /= total_len;
            }
        }

        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let blend_pad = smooth_k * 0.5;
        for n in &nodes {
            let ext = [
                n.radius * n.stretch[0] + blend_pad,
                n.radius * n.stretch[1] + blend_pad,
                n.radius * n.stretch[2] + blend_pad,
            ];
            bmin = min3(bmin, sub(n.position, ext));
            bmax = max3(bmax, add(n.position, ext));
        }
        if !all_finite(bmin) || !all_finite(bmax) {
            bmin = [-0.5; 3];
            bmax = [0.5; 3];
        }

        Self {
            nodes,
            limb_collars: Vec::new(),
            collar_bones: Vec::new(),
            smooth_k,
            cumulative_u,
            bounds_min: bmin,
            bounds_max: bmax,
        }
    }

    /// Optionally extend a baked spine palette with one pivot per solved limb.
    /// The collar blends follow the same union as the field, so only the
    /// shoulder actually joined to an arm participates when it swings.
    pub fn bind_collars(&self, mesh: &mut crate::BakedMesh) {
        if self.limb_collars.is_empty() {
            return;
        }
        let mut bare = self.clone();
        bare.limb_collars.clear();
        for ((&pos, idx), w) in mesh.positions.iter().zip(&mut mesh.joint_indices).zip(&mut mesh.joint_weights) {
            let mut d = bare.eval(pos);
            let mut strongest = 0.;
            let mut slot = 0;
            for ((a, b, k), &bone) in self.limb_collars.iter().zip(&self.collar_bones) {
                let (collar, t) = sd_tapered_capsule(pos, a, b);
                let (dist, blend) = smin_poly(d, collar, *k);
                d = dist;
                let weight = blend * (0.33 + 0.57 * t);
                strongest *= 1. - blend;
                if weight > strongest {
                    strongest = weight;
                    slot = bone;
                }
            }
            if strongest < 0.001 || (w[3] > 0.001 && strongest <= w[3]) {
                continue;
            }
            let keep = (1.0 - strongest).clamp(0.0, 1.0);
            let base_sum = w[0] + w[1] + w[2];
            if base_sum > 1.0e-5 {
                let scale = keep / base_sum;
                for v in &mut w[..3] {
                    *v *= scale;
                }
            } else {
                w[0] = keep;
                w[1] = 0.0;
                w[2] = 0.0;
            }
            w[3] = strongest;
            idx[3] = (self.nodes.len() + slot) as u16;
        }
    }

    pub fn limb_collar_count(&self) -> usize {
        self.limb_collars.len()
    }

    pub fn nodes(&self) -> &[SpineNode] {
        &self.nodes
    }

    pub fn smooth_k(&self) -> f32 {
        self.smooth_k
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds_min, self.bounds_max)
    }

    pub fn spine_length(&self) -> f32 {
        self.nodes.windows(2).map(|w| distance(w[0].position, w[1].position)).sum()
    }

    /// Evaluate the scalar signed distance at point `p` (negative inside, positive outside).
    #[inline]
    pub fn eval(&self, p: [f32; 3]) -> f32 {
        if self.nodes.is_empty() {
            return 1.0;
        }
        if self.nodes.len() == 1 {
            return sd_stretched_sphere(p, &self.nodes[0]);
        }

        let mut acc = f32::INFINITY;
        for i in 0..self.nodes.len() - 1 {
            let (seg_d, _) = sd_tapered_capsule(p, &self.nodes[i], &self.nodes[i + 1]);
            if i == 0 {
                acc = seg_d;
            } else {
                let (blended, _) = smin_poly(acc, seg_d, self.smooth_k);
                acc = blended;
            }
        }
        for (a, b, k) in &self.limb_collars {
            let (collar_d, _) = sd_tapered_capsule(p, a, b);
            let (blended, _) = smin_poly(acc, collar_d, *k);
            acc = blended;
        }
        acc
    }

    /// Evaluate signed distance along with normalized spine skinning weights and spine `u`.
    pub fn sample(&self, p: [f32; 3]) -> SdfSample {
        if self.nodes.len() < 2 {
            return SdfSample {
                distance: self.eval(p),
                spine_u: 0.5,
                joint_indices: [0, 0, 0, 0],
                joint_weights: [1.0, 0.0, 0.0, 0.0],
                primary_segment: 0,
                primary_t: 0.0,
            };
        }

        let mut acc = f32::INFINITY;
        let mut best_seg_d = f32::INFINITY;
        let mut primary_segment = 0u8;
        let mut primary_t = 0.0f32;
        let mut spine_u = 0.0f32;

        // Propagate the actual capsule union weights. An unrelated segment
        // passing nearby cannot pull the opposite surface across the gap.
        let mut raw_weights = [0.0f32; 16];
        let node_count = self.nodes.len().min(16);

        for i in 0..self.nodes.len() - 1 {
            let (seg_d, t) = sd_tapered_capsule(p, &self.nodes[i], &self.nodes[i + 1]);
            let seg_u = lerp(self.cumulative_u[i], self.cumulative_u[i + 1], t);

            if i == 0 {
                acc = seg_d;
                spine_u = seg_u;
                raw_weights[0] = 1. - t;
                raw_weights[1] = t;
            } else {
                let (blended, h) = smin_poly(acc, seg_d, self.smooth_k);
                acc = blended;
                spine_u = lerp(spine_u, seg_u, h);
                if h > 0. && i + 1 < node_count {
                    for w in &mut raw_weights[..=i] {
                        *w *= 1. - h;
                    }
                    raw_weights[i] += h * (1. - t);
                    raw_weights[i + 1] = h * t;
                }
            }

            if seg_d < best_seg_d {
                best_seg_d = seg_d;
                primary_segment = i as u8;
                primary_t = t;
            }
        }

        // Blend limb root collars into the sampled distance as well.
        for (a, b, k) in &self.limb_collars {
            let (collar_d, _) = sd_tapered_capsule(p, a, b);
            let (blended, _) = smin_poly(acc, collar_d, *k);
            acc = blended;
        }

        // Keep top 4 node weights and normalize.
        let mut ranked: [(u16, f32); 16] = std::array::from_fn(|idx| (idx as u16, raw_weights[idx]));
        ranked[..node_count].sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut joint_indices = [0u16; 4];
        let mut joint_weights = [0.0f32; 4];
        let mut sum = 0.0f32;
        for slot in 0..4.min(node_count) {
            joint_indices[slot] = ranked[slot].0;
            joint_weights[slot] = ranked[slot].1;
            sum += ranked[slot].1;
        }
        if sum > 1.0e-6 {
            for w in &mut joint_weights {
                *w /= sum;
            }
        } else {
            joint_indices[0] = u16::from(primary_segment);
            joint_weights[0] = 1.0;
        }

        SdfSample {
            distance: acc,
            spine_u: spine_u.clamp(0.0, 1.0),
            joint_indices,
            joint_weights,
            primary_segment,
            primary_t,
        }
    }

    /// Smooth analytic outward unit normal via tetrahedral finite differences.
    #[inline]
    pub fn normal(&self, p: [f32; 3]) -> [f32; 3] {
        const EPS: f32 = 1.5e-3;
        let d0 = self.eval(add(p, [EPS, -EPS, -EPS]));
        let d1 = self.eval(add(p, [-EPS, -EPS, EPS]));
        let d2 = self.eval(add(p, [-EPS, EPS, -EPS]));
        let d3 = self.eval(add(p, [EPS, EPS, EPS]));
        let grad = [d0 - d1 - d2 + d3, -d0 - d1 + d2 + d3, -d0 + d1 - d2 + d3];
        normalize_or(grad, [0.0, 1.0, 0.0])
    }

    /// Sphere-trace a ray against the SDF surface. Used for editor part-snapping.
    pub fn raycast(&self, origin: [f32; 3], direction: [f32; 3], max_dist: f32) -> Option<SdfHit> {
        if max_dist.is_nan() || max_dist <= 0.0 || !all_finite(origin) || !is_valid_dir(direction, 1.0e-6) {
            return None;
        }
        let dir = normalize_or(direction, [0.0, 0.0, -1.0]);
        let extra_pad = if self.nodes.len() > 2 { self.smooth_k.max(0.0) * 0.5 } else { 0.0 };
        let pad = [0.15 + extra_pad; 3];
        let (t_enter, t_exit) = ray_aabb_intersect(origin, dir, sub(self.bounds_min, pad), add(self.bounds_max, pad))?;
        let mut t = t_enter.max(0.0);
        let t_limit = t_exit.min(max_dist);
        if t > t_limit {
            return None;
        }

        for _ in 0..96 {
            let p = add(origin, scale(dir, t));
            let d = self.eval(p);
            if d < 1.0e-3 {
                let refined = self.nearest_surface(p);
                let sample = self.sample(refined);
                return Some(SdfHit {
                    position: refined,
                    normal: self.normal(refined),
                    distance: t,
                    spine_segment: sample.primary_segment,
                    segment_t: sample.primary_t,
                });
            }
            t += d.max(2.0e-3);
            if t > t_limit {
                break;
            }
        }
        None
    }

    /// Project a nearby point onto the `d == 0` isosurface via gradient Newton steps.
    pub fn nearest_surface(&self, mut p: [f32; 3]) -> [f32; 3] {
        for _ in 0..6 {
            let d = self.eval(p);
            if d.abs() < 1.0e-4 {
                break;
            }
            let n = self.normal(p);
            p = sub(p, scale(n, d * 0.85));
        }
        p
    }

    /// Convert an editor hit point into a canonical `AttachmentAnchor::SdfSurface`.
    pub fn hit_to_surface_anchor(&self, hit: SdfHit, embed_depth: f32) -> AttachmentAnchor {
        let seg_idx = usize::from(hit.spine_segment).min(self.nodes.len().saturating_sub(2));
        let center = if self.nodes.len() >= 2 {
            lerp3(self.nodes[seg_idx].position, self.nodes[seg_idx + 1].position, hit.segment_t)
        } else {
            self.nodes.first().map_or([0.0; 3], |n| n.position)
        };
        let radial_dir = normalize_or(sub(hit.position, center), hit.normal);
        AttachmentAnchor::SdfSurface {
            spine_segment: seg_idx as u8,
            t: hit.segment_t.clamp(0.0, 1.0),
            radial_dir,
            embed_depth,
        }
    }

    /// Resolve a blueprint anchor (plus symmetry) into 1 or 2 concrete surface points.
    pub fn cage_anchor(&self, p: [f32; 3], normal: [f32; 3]) -> AttachmentAnchor {
        let mut best = f32::INFINITY;
        let mut u = 0.;
        for (i, pair) in self.nodes.windows(2).enumerate() {
            let axis = sub(pair[1].position, pair[0].position);
            let v = sub(p, pair[0].position);
            let t = (dot(axis, v) / dot(axis, axis).max(1e-9)).clamp(0., 1.);
            let d = len(sub(v, scale(axis, t)));
            if d < best {
                best = d;
                u = (i as f32 + t) / (self.nodes.len() - 1) as f32;
            }
        }
        let (center, r, roll, _) = self.cage_frame(u);
        let unroll = |[x, y, z]: [f32; 3]| {
            let (s, c) = roll.sin_cos();
            [c * x - s * z, y, s * x + c * z]
        };
        let d = unroll(sub(p, center));
        AttachmentAnchor::Cage { u, offset: std::array::from_fn(|i| d[i] / r[i].max(0.001)), normal: unroll(normal) }
    }

    fn cage_frame(&self, u: f32) -> ([f32; 3], [f32; 3], f32, u8) {
        if self.nodes.len() < 2 {
            return self
                .nodes
                .first()
                .map_or(([0.; 3], [1.; 3], 0., 0), |n| (n.position, scale(n.stretch, n.radius), n.roll_rad, 0));
        }
        let a = u.clamp(0., 1.) * (self.nodes.len() - 1) as f32;
        let j = (a as usize).min(self.nodes.len() - 2);
        let t = a - j as f32;
        let (p, q) = (&self.nodes[j], &self.nodes[j + 1]);
        (
            lerp3(p.position, q.position, t),
            scale(lerp3(p.stretch, q.stretch, t), lerp(p.radius, q.radius, t)),
            lerp(p.roll_rad, q.roll_rad, t),
            j as u8,
        )
    }

    pub fn resolve_anchor(&self, anchor: &AttachmentAnchor, symmetry: SymmetryMode) -> Vec<ResolvedAttachmentPoint> {
        self.resolve_anchor_scaled(anchor, symmetry, [1.0, 1.0, 1.0])
    }

    /// Resolve a blueprint anchor with scale-aware embed depth (scaled by outward `+Z` scale)
    /// so small parts never sink completely inside the torso.
    pub fn resolve_anchor_scaled(
        &self,
        anchor: &AttachmentAnchor,
        symmetry: SymmetryMode,
        part_scale: [f32; 3],
    ) -> Vec<ResolvedAttachmentPoint> {
        let base = match anchor {
            AttachmentAnchor::SdfSurface { spine_segment, t, radial_dir, embed_depth } => {
                let seg_idx = usize::from(*spine_segment).min(self.nodes.len().saturating_sub(2));
                let (center, approx_r) = if self.nodes.len() >= 2 {
                    let a = &self.nodes[seg_idx];
                    let b = &self.nodes[seg_idx + 1];
                    (lerp3(a.position, b.position, t.clamp(0.0, 1.0)), lerp(a.radius, b.radius, t.clamp(0.0, 1.0)))
                } else if let Some(n) = self.nodes.first() {
                    (n.position, n.radius)
                } else {
                    ([0.0; 3], 0.2)
                };
                let mut dir = normalize_or(*radial_dir, [1.0, 0.0, 0.0]);
                if symmetry == SymmetryMode::Centerline {
                    dir[0] = 0.0;
                    dir = normalize_or(dir, [0.0, 1.0, 0.0]);
                }
                // March outward from spine centerline until outside, then refine onto surface.
                let stretch_ratio = if self.nodes.len() >= 2 {
                    let s = lerp3(self.nodes[seg_idx].stretch, self.nodes[seg_idx + 1].stretch, t.clamp(0.0, 1.0));
                    let hi = s[0].max(s[1]).max(s[2]);
                    let lo = s[0].min(s[1]).min(s[2]).max(0.05);
                    (hi / lo).clamp(1.0, 8.0)
                } else {
                    1.0
                };
                let max_steps = (32.0 * stretch_ratio).ceil() as usize;
                let mut dist = approx_r * 0.5;
                for _ in 0..max_steps {
                    let probe = add(center, scale(dir, dist));
                    let d = self.eval(probe);
                    if d >= 0.0 {
                        break;
                    }
                    dist += (-d).max(0.02);
                }
                let surface = self.nearest_surface(add(center, scale(dir, dist)));
                let normal = self.normal(surface);
                let z_scale = if part_scale[2].is_finite() { part_scale[2].clamp(0.25, 2.5) } else { 1.0 };
                let effective_embed = *embed_depth * z_scale;
                let mut pos = sub(surface, scale(normal, effective_embed));
                if symmetry == SymmetryMode::Centerline {
                    pos[0] = 0.0;
                }
                ResolvedAttachmentPoint { position: pos, normal, spine_segment: seg_idx as u8, mirrored: false }
            }
            AttachmentAnchor::Cage { u, offset, normal } => {
                let (center, r, roll, spine_segment) = self.cage_frame(*u);
                let rotate = |[x, y, z]: [f32; 3]| {
                    let (s, c) = roll.sin_cos();
                    [c * x + s * z, y, -s * x + c * z]
                };
                let mut position = add(center, rotate(std::array::from_fn(|i| r[i] * offset[i])));
                let mut n = normalize_or(rotate(*normal), [0., 0., 1.]);
                if symmetry == SymmetryMode::Centerline {
                    position[0] = 0.;
                    n[0] = 0.;
                    n = normalize_or(n, [0., 0., 1.]);
                }
                ResolvedAttachmentPoint { position, normal: n, spine_segment, mirrored: false }
            }
            AttachmentAnchor::BoneSocket { socket, local_offset } => {
                let mut pos = add(canonical_socket_position(socket), *local_offset);
                if symmetry == SymmetryMode::Centerline {
                    pos[0] = 0.0;
                }
                let normal = if socket == "import" { [0., 0., 1.] } else { self.normal(pos) };
                ResolvedAttachmentPoint {
                    position: pos,
                    normal,
                    spine_segment: self.sample(pos).primary_segment,
                    mirrored: false,
                }
            }
            AttachmentAnchor::LimbJoint { .. } | AttachmentAnchor::PartSurface { .. } => {
                // LimbJoint and PartSurface attachments are resolved dynamically
                // (see `ik::resolve_attachment_points` / `ik::resolve_limb_joint_points`).
                // Return empty here for torso-only queries.
                return Vec::new();
            }
        };

        match symmetry {
            SymmetryMode::BilateralX => {
                let mirrored = ResolvedAttachmentPoint {
                    position: mirror_x(base.position),
                    normal: mirror_x(base.normal),
                    spine_segment: base.spine_segment,
                    mirrored: true,
                };
                vec![base, mirrored]
            }
            SymmetryMode::Centerline | SymmetryMode::Single => vec![base],
        }
    }

    /// Estimate enclosed volume (m^3) and center of mass via voxel quadrature.
    pub fn estimate_volume_and_centroid(&self, resolution: u32) -> (f32, [f32; 3]) {
        let res = resolution.clamp(8, 48);
        let extra_pad = if self.nodes.len() > 2 { self.smooth_k.max(0.0) * 0.5 } else { 0.0 };
        let pad = [0.08 + extra_pad; 3];
        let bmin = sub(self.bounds_min, pad);
        let bmax = add(self.bounds_max, pad);
        let size = sub(bmax, bmin);
        let step = [size[0] / res as f32, size[1] / res as f32, size[2] / res as f32];
        let cell_vol = step[0] * step[1] * step[2];

        let mut volume = 0.0f32;
        let mut weighted_pos = [0.0f32; 3];

        for z in 0..res {
            let pz = bmin[2] + (z as f32 + 0.5) * step[2];
            for y in 0..res {
                let py = bmin[1] + (y as f32 + 0.5) * step[1];
                for x in 0..res {
                    let px = bmin[0] + (x as f32 + 0.5) * step[0];
                    if self.eval([px, py, pz]) < 0.0 {
                        volume += cell_vol;
                        weighted_pos[0] += px * cell_vol;
                        weighted_pos[1] += py * cell_vol;
                        weighted_pos[2] += pz * cell_vol;
                    }
                }
            }
        }

        if volume > 1.0e-6 {
            (volume, scale(weighted_pos, 1.0 / volume))
        } else {
            let center = lerp3(self.bounds_min, self.bounds_max, 0.5);
            (0.0, center)
        }
    }
}

#[inline]
fn sd_stretched_sphere(p: [f32; 3], node: &SpineNode) -> f32 {
    let rel = sub(p, node.position);
    let q = [rel[0] / node.stretch[0], rel[1] / node.stretch[1], rel[2] / node.stretch[2]];
    let min_stretch = node.stretch[0].min(node.stretch[1]).min(node.stretch[2]);
    (len(q) - node.radius) * min_stretch
}

/// Smooth tapered capsule with anisotropic ellipsoid stretch between two spine nodes.
#[inline]
fn sd_tapered_capsule(p: [f32; 3], a: &SpineNode, b: &SpineNode) -> (f32, f32) {
    let pa = sub(p, a.position);
    let ba = sub(b.position, a.position);
    let ba_dot = dot(ba, ba);
    let t = if ba_dot > 1.0e-7 { (dot(pa, ba) / ba_dot).clamp(0.0, 1.0) } else { 0.0 };
    let closest = add(a.position, scale(ba, t));
    // Ease just the thickness into the end caps. Linear taper meeting
    // a spherical cap at a nonzero slope leaves a visible hard ridge.
    // Keep the axial coordinate itself linear for picking and skinning.
    let end = t.min(1. - t);
    let u = (end / 0.25).min(1.);
    let eased = end * u * (2. - u);
    let profile = if t <= 0.5 { eased } else { 1. - eased };
    let radius = lerp(a.radius, b.radius, profile);
    let stretch = lerp3(a.stretch, b.stretch, profile);
    let rel = sub(p, closest);
    let q = [rel[0] / stretch[0], rel[1] / stretch[1], rel[2] / stretch[2]];
    let min_stretch = stretch[0].min(stretch[1]).min(stretch[2]);
    ((len(q) - radius) * min_stretch, t)
}

fn ray_aabb_intersect(origin: [f32; 3], dir: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> Option<(f32, f32)> {
    if !all_finite(origin) || !all_finite(dir) || !all_finite(bmin) || !all_finite(bmax) {
        return None;
    }
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        if dir[axis].abs() < 1.0e-7 {
            if origin[axis] < bmin[axis] || origin[axis] > bmax[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[axis];
            let mut t1 = (bmin[axis] - origin[axis]) * inv;
            let mut t2 = (bmax[axis] - origin[axis]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    if tmax < 0.0 {
        None
    } else {
        Some((tmin, tmax))
    }
}

/// Canonical fallback socket offsets in right-handed Y-up `-Z` forward space.
pub fn canonical_socket_position(socket: &str) -> [f32; 3] {
    match socket {
        "import" => [0.; 3],
        "head" => [0.0, 0.96, -0.04],
        "neck" => [0.0, 0.80, -0.02],
        "torso" | "torso-frame" => [0.0, 0.58, 0.0],
        "left-shoulder" => [-0.20, 0.72, -0.02],
        "right-shoulder" => [0.20, 0.72, -0.02],
        "left-hip" => [-0.14, 0.36, 0.02],
        "right-hip" => [0.14, 0.36, 0.02],
        "tail-base" => [0.0, 0.36, 0.20],
        _ => [0.0, 0.60, 0.0],
    }
}
