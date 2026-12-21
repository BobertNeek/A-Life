//! Minimal zero-dependency 3D vector, quaternion, and smooth-SDF math helpers.
//!
//! Creature-space coordinate convention
//! right-handed, `+Y` up, `-Z` forward, `+X` right.

#[inline]
pub fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub fn mul_elem(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

#[inline]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub fn len_sq(v: [f32; 3]) -> f32 {
    dot(v, v)
}

#[inline]
pub fn len(v: [f32; 3]) -> f32 {
    len_sq(v).sqrt()
}

#[inline]
pub fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    len(sub(a, b))
}

#[inline]
pub fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l > 1.0e-7 && l.is_finite() {
        scale(v, 1.0 / l)
    } else {
        fallback
    }
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

#[inline]
pub fn min3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline]
pub fn max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[inline]
pub fn all_finite(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

/// True when `v` has all finite components and a finite Euclidean length `>= min_len`.
/// Rejects huge finite vectors like `[1e20, 0, 0]` whose squared norm overflows to `+inf`.
#[inline]
pub fn is_valid_dir(v: [f32; 3], min_len: f32) -> bool {
    if !all_finite(v) {
        return false;
    }
    let l = len(v);
    l.is_finite() && l >= min_len
}

#[inline]
pub fn mirror_x(v: [f32; 3]) -> [f32; 3] {
    [-v[0], v[1], v[2]]
}

/// Polynomial smooth minimum (`smin`) for organic SDF blending.
/// Returns `(blended_distance, blend_factor)` where `blend_factor` is in `[0, 1]`
/// indicating how much `b` dominates (`0` = pure `a`, `1` = pure `b`).
#[inline]
pub fn smin_poly(a: f32, b: f32, k: f32) -> (f32, f32) {
    if !k.is_finite() || k <= 1.0e-6 || !(b - a).is_finite() {
        return if a <= b { (a, 0.0) } else { (b, 1.0) };
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    let dist = lerp(b, a, h) - k * h * (1.0 - h);
    (dist, 1.0 - h)
}

/// Construct an orthonormal frame `(right, up, forward)` around a unit `forward` vector.
pub fn basis_from_forward(forward: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let f = normalize_or(forward, [0.0, 0.0, -1.0]);
    let ref_up = if f[1].abs() < 0.95 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, -1.0] };
    let right = normalize_or(cross(f, ref_up), [1.0, 0.0, 0.0]);
    let up = normalize_or(cross(right, f), [0.0, 1.0, 0.0]);
    (right, up, f)
}

/// Euler XYZ rotation (radians) to quaternion `[x, y, z, w]`.
pub fn quat_from_euler_xyz(euler: [f32; 3]) -> [f32; 4] {
    let (sx, cx) = (euler[0] * 0.5).sin_cos();
    let (sy, cy) = (euler[1] * 0.5).sin_cos();
    let (sz, cz) = (euler[2] * 0.5).sin_cos();
    let q = [
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    ];
    quat_normalize(q)
}

/// Construct a right-handed quaternion `[x, y, z, w]` from orthonormal basis column vectors
/// `(right, up, forward)` where `cross(right, up) == forward`.
pub fn quat_from_basis(right: [f32; 3], up: [f32; 3], forward: [f32; 3]) -> [f32; 4] {
    let m00 = right[0];
    let m01 = up[0];
    let m02 = forward[0];
    let m10 = right[1];
    let m11 = up[1];
    let m12 = forward[1];
    let m20 = right[2];
    let m21 = up[2];
    let m22 = forward[2];
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).max(0.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).max(0.0).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).max(0.0).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).max(0.0).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    quat_normalize(q)
}

/// Up-stabilized right-handed attachment orientation quaternion `[x, y, z, w]`
/// mapping local `+Z` onto `normal` and local `+Y` onto projected creature `+Y`
/// (with deterministic creature-forward `-Z` fallback near vertical normals).
///
/// Crucially, this never flips roll near `-Z` (front face) and preserves exact
/// bilateral mirror symmetry across `X = 0` when paired with X-mirrored local meshes.
pub fn attachment_frame_quat(normal: [f32; 3]) -> [f32; 4] {
    let forward = normalize_or(normal, [0.0, 0.0, -1.0]);
    let ref_up = if forward[1].abs() < 0.96 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, -1.0] };
    let right = normalize_or(cross(ref_up, forward), [1.0, 0.0, 0.0]);
    let up = normalize_or(cross(forward, right), [0.0, 1.0, 0.0]);
    quat_from_basis(right, up, forward)
}

/// Pole-free dorsal/ventral attachment orientation quaternion `[x, y, z, w]`
/// mapping local `+Z` onto `normal` and local `+Y` onto projected creature FRONT (`-Z`),
/// avoiding any 180° flip across the `|normal.y| = 0.96` north/south pole seams while
/// preserving exact bilateral mirror symmetry across `X = 0`.
pub fn dorsal_frame_quat(normal: [f32; 3]) -> [f32; 4] {
    let forward = normalize_or(normal, [0.0, 1.0, 0.0]);
    let ref_up = if forward[2].abs() < 0.96 { [0.0, 0.0, -1.0] } else { [0.0, 1.0, 0.0] };
    let right = normalize_or(cross(ref_up, forward), [1.0, 0.0, 0.0]);
    let up = normalize_or(cross(forward, right), [0.0, 0.0, -1.0]);
    quat_from_basis(right, up, forward)
}

/// Shortest-arc quaternion rotating unit vector `from` to unit vector `to`.
pub fn quat_from_rotation_arc(from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
    let a = normalize_or(from, [0.0, 1.0, 0.0]);
    let b = normalize_or(to, [0.0, 1.0, 0.0]);
    let d = dot(a, b);
    if d >= 1.0 - 1.0e-6 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if d <= -1.0 + 1.0e-6 {
        let ortho = if a[0].abs() < 0.9 { cross(a, [1.0, 0.0, 0.0]) } else { cross(a, [0.0, 1.0, 0.0]) };
        let axis = normalize_or(ortho, [1.0, 0.0, 0.0]);
        return [axis[0], axis[1], axis[2], 0.0];
    }
    let c = cross(a, b);
    quat_normalize([c[0], c[1], c[2], 1.0 + d])
}

#[inline]
pub fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1.0e-7 && n.is_finite() {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline]
pub fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
pub fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let s = q[3];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, s)), cross(u, t))
}

#[inline]
pub fn rgb_u8_to_linear_f32(rgb: [u8; 3]) -> [f32; 3] {
    let conv = |c: u8| {
        let s = f32::from(c) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [conv(rgb[0]), conv(rgb[1]), conv(rgb[2])]
}

#[inline]
pub fn rgb_u8_to_srgb_f32(rgb: [u8; 3]) -> [f32; 3] {
    [f32::from(rgb[0]) / 255.0, f32::from(rgb[1]) / 255.0, f32::from(rgb[2]) / 255.0]
}

/// Deterministic splitmix64 PRNG for reproducible genetic crossover and mutation.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform float in `[-1.0, 1.0]`.
    pub fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    pub fn chance(&mut self, probability: f32) -> bool {
        self.next_f32() < probability.clamp(0.0, 1.0)
    }
}
