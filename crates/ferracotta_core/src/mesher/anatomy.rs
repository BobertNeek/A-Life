//! Curved surfaces for the parts whose silhouette changes with expression or pose.
use super::*;
#[cfg(test)]
use crate::math::dot;

type V3 = [f32; 3];

fn smooth(a: f32, b: f32, value: f32) -> f32 {
    let t = ((value - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// Closed rings with shared seam vertices. The profile advances along the
// longitudinal axis for a tube, or from the outside in for a front-facing disc.
pub(super) fn rings(segments: usize, rows: usize, sample: impl Fn(f32, usize) -> (V3, V3)) -> BakedMesh {
    let mut m = BakedMesh::empty();
    for j in 0..rows {
        for i in 0..segments {
            let u = i as f32 / segments as f32;
            let (p, [r, g, b]) = sample(u * TAU, j);
            m.positions.push(p);
            m.colors.push([r, g, b, 1.0]);
            m.uvs.push([u, j as f32 / (rows - 1) as f32]);
            m.joint_indices.push([0; 4]);
            m.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
        }
    }
    for j in 0..rows {
        for i in 0..segments {
            let a = j * segments + i;
            let b = j * segments + (i + 1) % segments;
            let prev = j * segments + (i + segments - 1) % segments;
            let du = sub(m.positions[b], m.positions[prev]);
            let dv =
                sub(m.positions[(j + 1).min(rows - 1) * segments + i], m.positions[j.saturating_sub(1) * segments + i]);
            // A millimetre-scale bevel can have an area below the length
            // epsilon. Normalize its tangents before taking the cross product.
            m.normals.push(normalize_or(
                cross(normalize_or(du, [1., 0., 0.]), normalize_or(dv, [0., 1., 0.])),
                [0., 0., 1.],
            ));
            if j + 1 < rows {
                let c = b + segments;
                let d = a + segments;
                m.indices.extend([a, b, c, a, c, d].map(|k| k as u32));
            }
        }
    }
    m.recompute_bounds();
    m
}

pub(super) fn close_tip(m: &mut BakedMesh, segments: usize) {
    // The end profile is a tiny convex ring. Triangulate it without
    // collapsing all its vertices onto a single degenerate pole.
    let a = (m.positions.len() - segments) as u32;
    for i in 1..segments as u32 - 1 {
        m.indices.extend([a, a + i, a + i + 1]);
    }
}

const LID_SECTIONS: usize = 48;
const LID_ROWS: usize = 9;

/// The moving lid margin and the iris share a single corneal surface. Closure
/// moves the upper margin farther than the lower one and never squashes the iris.
pub fn bake_lidded_eye(id: &str, coat: &CoatAppearance, closure: f32) -> Option<BakedMesh> {
    let (w, h, upper, lower) = match id {
        "eye-ember" => (0.097, 0.079, 0.65, 0.55),
        "eye-round" => (0.051, 0.046, 0.56, 0.49),
        "eye-wide" => (0.057, 0.050, 0.65, 0.60),
        "eye-cyclops" => (0.067, 0.059, 0.61, 0.58),
        "eye-slit" => (0.054, 0.043, 0.46, 0.48),
        _ => return None,
    };
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let iris = rgb_u8_to_srgb_f32(coat.iris_rgb);
    let dark = lerp3(secondary, [0.065, 0.036, 0.04], 0.87);
    let primary = lerp3(primary, secondary, if id == "eye-ember" { 0.04 } else { 0.18 });
    let crease = lerp3(primary, dark, 0.56);
    let closed = closure.clamp(0.0, 1.0);
    let slope = match id {
        "eye-ember" => -0.196,
        "eye-slit" => -0.19,
        "eye-cyclops" => 0.0,
        _ => -0.055,
    };
    let dome = |x: f32, y: f32| 0.049 - 0.015 * (x * x + y * y);
    let edge = |x: f32, top: bool| {
        let arc = (1.0 - x * x).max(0.0).powf(0.67);
        slope * x + arc * lerp(if top { upper } else { -lower }, -0.135, closed.min(0.91))
    };
    // The last few millimeters form a rolled, dark waterline. Both folds
    // extend below the face at the outside, even with a shallow socket.
    let mut mesh = rings(LID_SECTIONS, LID_ROWS, |angle, row| {
        let (s, c) = angle.sin_cos();
        let top = s >= 0.0;
        let roll = smooth(-0.52, 0.52, s);
        let ridge = lerp(0.001, 0.004, roll);
        let lit = lerp3(primary, [1.0, 0.77, 0.57], if top { 0.09 } else { 0.18 });
        let (t, rise, tint) = [
            (1.0, -0.020, primary),
            (0.78, -0.006, primary),
            (0.61, 0.001, lerp3(primary, secondary, 0.16)),
            (0.50, 0.002, lerp3(primary, crease, if top { 0.68 } else { 0.24 })),
            (0.33, ridge, lerp3(primary, secondary, if top { 0.24 } else { 0.075 })),
            (0.20, ridge * 1.04, lit),
            (lerp(0.099, 0.135, roll), 0.005, lerp3(crease, dark, 0.52 * roll)),
            (0.05, 0.003, lerp3(crease, dark, roll)),
            (0.0, 0.001, dark),
        ][row];
        let x = lerp(c, c * 1.50, t);
        let y = lerp(edge(c, top), s * lerp(1.12, 1.53, roll) + slope * c, t);
        let seat = if id == "eye-ember" { 0.046 * t * t } else { 0. };
        ([x * w, y * h, dome(x, y) + rise - seat], tint)
    });
    let brow = || {
        if id == "eye-ember" {
            return imp::brow(primary, secondary);
        }
        let mut fur = bake_ellipsoid([0.; 3], [1.; 3], [1.; 3], 20, 8);
        for i in 0..fur.positions.len() {
            let [x, y, z] = fur.positions[i];
            let ny = 1.03 - 0.25 * x * x - 0.065 * x;
            let depth = 0.030 - 0.012 * x * x;
            fur.positions[i] = [w * 0.87 * x, h * (ny + 0.126 * y), depth + z * 0.007];
            fur.normals[i] = normalize_or([x * 0.16 + 0.15 * y * x + 0.52 * z * x, y, z], [0., 0., 1.]);
            let [r, g, b] = lerp3(primary, secondary, 0.37 - 0.27 * x * x);
            fur.colors[i] = [r, g, b, 1.];
        }
        fur.recompute_bounds();
        fur
    };
    if closed >= 1.0 {
        // Bridge the waterlines with a narrow strip instead of pinching a
        // ring down to a line. Both arcs already share their corner vertices.
        let first = mesh.positions.len() - LID_SECTIONS;
        let top = |i| (first + i) as u32;
        let bottom = |i| (first + (LID_SECTIONS - i) % LID_SECTIONS) as u32;
        for i in 0..LID_SECTIONS / 2 {
            if i > 0 {
                mesh.indices.extend([top(i), top(i + 1), bottom(i)]);
            }
            if i + 1 < LID_SECTIONS / 2 {
                mesh.indices.extend([bottom(i), top(i + 1), bottom(i + 1)]);
            }
        }
        mesh.append(&brow());
        return Some(mesh);
    }
    mesh.append(&brow());
    // Concentric colour rings keep the pupil round at all viewing distances.
    let gaze = match id {
        "eye-cyclops" => 0.0,
        "eye-ember" => 0.215,
        _ => 0.035,
    };
    let pupil = if id == "eye-slit" {
        [0.115, 0.55]
    } else if id == "eye-ember" {
        [0.288, 0.383]
    } else {
        [0.415, 0.456]
    };
    let black = [0.028, 0.035, 0.048];
    let mut lens = rings(40, 9, |angle, row| {
        let (s, c) = angle.sin_cos();
        let shade = (0.72 - 0.29 * s + 0.04 * (angle * 17.0).cos()).clamp(0.32, 1.0);
        let pigment = scale(iris, shade);
        let white = if id == "eye-ember" { [1., 0.82, 0.51] } else { [0.80, 0.74, 0.66] };
        let (rx, ry, offset, color) = [
            (1.02, 1.02, 0.0, lerp3(white, dark, 0.44)),
            (0.745, 0.81, gaze, white),
            (0.715, 0.785, gaze, lerp3(pigment, black, 0.82)),
            (0.645, 0.70, gaze, lerp3(pigment, black, 0.36)),
            (0.54, 0.60, gaze, pigment),
            (pupil[0] + 0.04, pupil[1] + 0.04, gaze, pigment),
            (pupil[0], pupil[1], gaze, black),
            (0.08, 0.09, gaze, black),
            (0.002, 0.002, gaze, black),
        ][row];
        let amber = id == "eye-ember";
        let x = c * rx * if amber && (1..5).contains(&row) { 0.83 } else { 1. } + offset;
        let y = s * ry + 0.018;
        let shadow = if amber {
            0.68 + 0.32 * smooth(0., 0.28, edge(x, true) - y)
        } else {
            0.39 + 0.61 * smooth(0.0, 0.45, edge(x, true) - y)
        };
        ([x * w, y * h, dome(x, y)], scale(color, shadow))
    });
    close_tip(&mut lens, 40);
    mesh.append(&lens);
    let x = gaze + if id == "eye-ember" { -0.17 } else { 0.17 };
    let y = 0.22;
    let glint = smooth(0.0, 0.16, edge(x, true) - y);
    if glint > 0.02 {
        mesh.append(&bake_ellipsoid(
            [w * x, h * y, dome(x, y)],
            [w * 0.104 * glint, h * 0.115 * glint, 0.002 * glint],
            [1.0, 1.0, 0.98],
            10,
            6,
        ));
    }
    Some(mesh)
}

// The ear's local +X faces the viewer on the positive side. Shape the
// concavity in the shell itself so the rim, bowl and back share a silhouette.
pub(super) fn ear(id: &str, primary: V3, secondary: V3) -> BakedMesh {
    if id == "ear-floppy" {
        // Sweep a folded leaf over the root, falling down the side of the
        // head. Rotate its section with the tangent so the tip stays round.
        let mut m = rings(32, 25, |angle, row| {
            let t = row as f32 / 24.;
            let (s, c) = angle.sin_cos();
            let span = (1. - (1.55 * t - 0.55).powi(2)).max(0.0004).sqrt();
            let (arc, rise) = (2.12 * t).sin_cos();
            let y = 0.038 * (t * PI).sin() - 0.235 * t * t;
            let z = 0.155 * arc + 0.029 * t;
            let dy = 0.038 * PI * (t * PI).cos() - 0.47 * t;
            let dz = 0.155 * 2.12 * rise + 0.029;
            let r = (0.025 + 0.006 * (PI * t).sin()) * span * c / dy.hypot(dz).max(0.001);
            // Ease out the fold before closing the tip so the final ring is planar.
            let fold = c.max(0.) * smooth(0.2, 0.8, t) * (1. - smooth(0.80, 1., t)) * span;
            let width = 0.073 * span;
            let p = [-width * s + 0.022 * t, y + r * dz - 0.012 * fold, z - r * dy - 0.018 * fold];
            let edge = smooth(0.61, 0.98, s.abs()) * 0.25;
            (p, lerp3(primary, secondary, 0.2 + 0.47 * t + edge))
        });
        close_tip(&mut m, 32);
        return m;
    }
    let (height, width) = match id {
        "ear-fennec" => (0.306, 0.109),
        "ear-round" => (0.151, 0.079),
        "ear-tuft" => (0.211, 0.083),
        _ => (0.214, 0.087),
    };
    let bowl = lerp3(secondary, [0.66, 0.28, 0.20], 0.46);
    let rim = lerp3(primary, [1.0, 0.79, 0.61], 0.31);
    let mut m = rings(32, 23, |angle, row| {
        let t = row as f32 / 22.0;
        let (s, c) = angle.sin_cos();
        let span = if id == "ear-round" {
            (1.0 - (1.65 * t - 0.65).powi(2)).max(0.0002).sqrt()
        } else {
            (0.84 + 0.24 * (PI * t).sin()) * (1.0 - 0.995 * t.powf(1.8)).powf(0.65)
        };
        let inner = smooth(0.47, 0.90, c) * smooth(0.11, 0.36, t) * (1.0 - smooth(0.70, 0.91, t));
        let x = (0.041 * c - 0.055 * inner) * span - 0.020 * t * t
            + if id == "ear-round" { 0. } else { 0.032 * smooth(0.73, 1., t) };
        let y = width * s * span + 0.025 * t - 0.032 * smooth(0.65, 1., t);
        let z = height * (t - 0.054 * smooth(0.84, 1., t));
        let outline = lerp3(primary, secondary, 0.76 * smooth(0.68, 1.0, t));
        let lip = lerp3(outline, rim, smooth(0.18, 0.54, c) * (1.0 - smooth(0.66, 0.96, t)));
        let lining = scale(bowl, 0.42 + 0.64 * t + 0.055 * (26. * angle + 12. * t).sin());
        let color = lerp3(lip, lining, inner);
        ([x, y, z], color)
    });
    for (i, uv) in m.uvs.iter_mut().enumerate() {
        let facing = (uv[0] * TAU).cos();
        let height = (i / 32) as f32 / 22.0;
        uv[1] = -1.0 + (1.0 - smooth(0.10, 0.70, facing)) * (0.65 - 0.42 * height);
    }
    close_tip(&mut m, 32);
    if id == "ear-tuft" {
        for i in -1..=1 {
            m.append(&bake_tapered_tube(
                [-0.020, 0.021, height - 0.021],
                [-0.034, 0.036 + i as f32 * 0.017, height + 0.080 - (i as f32).abs() * 0.025],
                [0.013, 0.014],
                [0.001, 0.001],
                primary,
                secondary,
                8,
            ));
        }
    }
    m
}

// One swept cheek-to-chin surface. The bridge falls towards the nose and
// the paired whisker pads emerge from a shallow central groove.
pub(super) fn muzzle(primary: V3, accent: V3) -> BakedMesh {
    let cream = lerp3(accent, primary, 0.14);
    let profile = [
        // depth, half width, half height, lift
        (-0.018, 0.122, 0.090, 0.004),
        (0.015, 0.107, 0.078, 0.001),
        (0.041, 0.096, 0.066, -0.002),
        (0.063, 0.087, 0.059, -0.004),
        (0.084, 0.077, 0.052, -0.005),
        (0.098, 0.062, 0.044, -0.006),
        (0.108, 0.048, 0.036, -0.006),
        (0.115, 0.032, 0.025, -0.006),
        (0.118, 0.017, 0.014, -0.006),
        (0.119, 0.001, 0.001, -0.006),
    ];
    let mut m = rings(40, profile.len(), |angle, row| {
        let (s, c) = angle.sin_cos();
        let (z, rx, ry, lift) = profile[row];
        let x = rx * c;
        let lower = if s < 0. { 1. - 0.51 * smooth(0.017, 0.093, z) } else { 1. };
        let y = ry * s * lower + lift + 0.006 * smooth(0., 0.06, z) * (1. - s.abs()) * (ry / 0.035).min(1.);
        let bridge = smooth(-0.006, 0.044, y - 0.43 * x.abs());
        // Light cheeks wrap around the sides and meet the lower face.
        // Keep pigment on the upper bridge right to the tip of the nose.
        let front = smooth(-0.033, 0.065, z + 0.037 * (1. - s));
        let tint = lerp3(primary, cream, front * (1. - bridge * 0.91));
        let cleft = 0.004 * (1. - smooth(0., 0.020, x.abs())) * smooth(0.085, 0.117, z);
        let pad = smooth(0.004, 0.038, x.abs()) * (1. - smooth(0.012, 0.04, y.abs()));
        ([x, y, z - cleft + 0.0045 * pad * smooth(0.06, 0.104, z)], tint)
    });
    close_tip(&mut m, 40);
    // Short hair over the bridge and cheeks ends at the nose leather.
    for uv in &mut m.uvs {
        uv[1] = -1.0 + 0.37 * (1.0 - smooth(0.06, 0.68, uv[1]));
    }
    let skin_start = m.positions.len();
    let leather = [0.15, 0.10, 0.10];
    let seam = [0.22, 0.12, 0.10];
    // Small, irregular whisker roots sit flush with the cheek. Sample the
    // swept surface directly so both sides follow the muzzle profile.
    for (row, offset, radius) in [(5, 1, 0.0023), (6, -1, 0.0028), (6, 2, 0.0021), (7, 0, 0.0024)] {
        for column in [offset, 20 - offset] {
            let k = (row * 40 + (column + 40) % 40) as usize;
            let p = sub(m.positions[k], scale(m.normals[k], radius * 0.38));
            let tint = lerp3(cream, seam, 0.60);
            m.append(&bake_ellipsoid(p, [radius; 3], tint, 8, 4));
        }
    }
    // Rounded triangular nose leather, wider at the top than at the philtrum.
    let mut nose = bake_ellipsoid([0., 0.017, 0.117], [0.031, 0.021, 0.019], leather, 24, 14);
    for (p, n) in nose.positions.iter_mut().zip(&mut nose.normals) {
        let taper = 0.92 + 15.0 * (p[1] - 0.017);
        *n = normalize_or([n[0] / taper, n[1] - 15.0 * p[0] * n[0] / taper, n[2]], *n);
        p[0] *= taper;
    }
    nose.recompute_bounds();
    m.append(&nose);
    m.append(&bake_tapered_tube([0., 0.002, 0.121], [0., -0.019, 0.114], [0.002; 2], [0.0016; 2], leather, seam, 8));
    for side in [-1.0, 1.0] {
        m.append(&bake_ellipsoid([0.013 * side, 0.013, 0.133], [0.0058, 0.0042, 0.003], [0.035, 0.022, 0.027], 10, 6));
        let lip = [
            (0., -0.018, 0.114),
            (0.012, -0.021, 0.114),
            (0.025, -0.023, 0.110),
            (0.038, -0.022, 0.107),
            (0.054, -0.017, 0.101),
            (0.066, -0.011, 0.093),
        ];
        for pair in lip.windows(2) {
            let [a, b] = [pair[0], pair[1]].map(|(x, y, z)| [side * x, y, z]);
            m.append(&bake_tapered_tube(a, b, [0.0023; 2], [0.0023; 2], seam, seam, 6));
        }
    }
    for uv in &mut m.uvs[skin_start..] {
        uv[1] = -1.0;
    }
    m
}

/// Separate the lower lip, chin and tongue so surface painting and jaw
/// rotation share the exact same neutral attachment frame.
pub fn bake_jaw(id: &str, coat: &CoatAppearance) -> Option<BakedMesh> {
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let shade = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    if id == "mouth-underbite" {
        return Some(imp::jaw(rgb_u8_to_srgb_f32(coat.primary_rgb), shade, accent));
    }
    if id == "mouth-beak" {
        return Some(bake_tapered_tube(
            [0., -0.024, 0.01],
            [0., -0.034, 0.132],
            [0.052, 0.026],
            [0.012, 0.008],
            [0.78, 0.56, 0.18],
            [0.56, 0.38, 0.12],
            12,
        ));
    }
    let (w, y, z, l, h, tint) = match id {
        "mouth-snout" => (0.066, -0.036, 0.044, 0.058, 0.025, lerp3(accent, shade, 0.12)),
        "mouth-grazer" => (0.077, -0.067, 0.092, 0.069, 0.029, accent),
        "mouth-fangs" => (0.071, -0.061, 0.074, 0.067, 0.032, shade),
        _ => return None,
    };
    let mut jaw = bake_ellipsoid([0., y, z], [w, h, l], tint, 28, 12);
    jaw.append(&bake_ellipsoid(
        [0., y + h * 0.72, z + l * 0.22],
        [w * 0.86, h * 0.58, l * 0.84],
        [0.17, 0.052, 0.052],
        26,
        10,
    ));
    jaw.append(&bake_ellipsoid(
        [0., y + h * 1.16, z + l * 0.42],
        [w * 0.55, h * 0.25, l * 0.55],
        [0.70, 0.245, 0.276],
        20,
        8,
    ));
    Some(jaw)
}

pub(super) fn hand(tip: V3, forward: V3, r: f32, primary: V3, secondary: V3) -> BakedMesh {
    let side = if tip[0] < 0.0 { -1.0 } else { 1.0 };
    let (thumb, palm) = hand_axes(forward, side);
    let point = |[x, y, z]: V3| add(add(scale(thumb, x), scale(palm, y)), scale(forward, z));
    let coat = lerp3(primary, secondary, 0.76);
    let pad = lerp3(coat, [0.81, 0.40, 0.29], 0.79);
    let mut m = BakedMesh::empty();
    // Orient the palm, digits and pads in the same wrist frame. Fingers
    // share a broad web at the base and curl towards the palm at their tips.
    let mut oval = |center: V3, radii: V3, bend: f32, spread: f32, color: V3| {
        let mut part = bake_ellipsoid([0.; 3], radii, color, 16, 10);
        let rotate = |[x, y, z]: V3| {
            let (sb, cb) = bend.sin_cos();
            let (ss, cs) = spread.sin_cos();
            let z1 = z * cb - y * sb;
            [x * cs + z1 * ss, y * cb + z * sb, z1 * cs - x * ss]
        };
        for (p, n) in part.positions.iter_mut().zip(&mut part.normals) {
            *p = add(tip, scale(point(add(center, rotate(*p))), r));
            *n = point(rotate(*n));
        }
        if side > 0.0 {
            for tri in part.indices.as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
        }
        part.recompute_bounds();
        m.append(&part);
    };
    oval([0., 0., 0.52], [1.21, 0.80, 1.34], 0., 0., coat);
    oval([0., 0.64, 0.59], [0.68, 0.18, 0.54], 0., 0., pad);
    for (x, reach) in [(-0.87, 1.64), (-0.32, 1.87), (0.29, 1.98), (0.87, 1.78)] {
        oval([x, 0.11, reach], [0.365, 0.406, 0.91], 0.28, 0.12 * x, coat);
        oval([x * 1.07, -0.117, reach + 0.531], [0.191, 0.096, 0.241], 0.39, 0.11 * x, lerp3(coat, primary, 0.32));
        oval([x * 1.05, 0.49, reach + 0.29], [0.225, 0.126, 0.341], 0.08, 0.18 * x, pad);
    }
    oval([1.20, 0.23, 0.74], [0.42, 0.42, 0.74], 0.39, 0.83, coat);
    oval([1.43, 0.61, 0.90], [0.25, 0.145, 0.29], 0.32, 0.74, pad);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lids_travel_over_the_pupil_without_foldovers() {
        for id in ["eye-round", "eye-wide", "eye-slit", "eye-cyclops", "eye-ember"] {
            let mut exposed = f32::INFINITY;
            for step in 0..=10 {
                let m = bake_lidded_eye(id, &CoatAppearance::default(), step as f32 / 10.).unwrap();
                for tri in m.indices.as_chunks::<3>().0 {
                    let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| i as usize);
                    let p = &m.positions;
                    let n = &m.normals;
                    let face = cross(sub(p[b], p[a]), sub(p[c], p[a]));
                    assert!(dot(face, add(n[a], add(n[b], n[c]))) > 0.0, "{id}, step {step}, inverted {tri:?}");
                }
                // The two centreline vertices move together until the
                // sealing strip connects them across the pupil.
                let top = (LID_SECTIONS * (LID_ROWS - 1) + LID_SECTIONS / 4) as u32;
                let bottom = top + (LID_SECTIONS / 2) as u32;
                let sealed = m.indices.as_chunks::<3>().0.iter().any(|t| t.contains(&top) && t.contains(&bottom));
                let gap = if sealed { 0.0 } else { m.positions[top as usize][1] - m.positions[bottom as usize][1] };
                assert!(gap < exposed && gap >= -1.0e-6);
                if step == 0 {
                    assert!(gap > 0.035);
                }
                if step == 10 {
                    assert!(gap.abs() < 1.0e-6);
                }
                exposed = gap;
            }
        }
    }

    #[test]
    fn opposing_hands_match_when_raised_or_lowered() {
        for dir in [[0.25, 0.91, -0.2], [0.0, -1.0, 0.0], [0.4, -0.2, -0.88]] {
            let make = |side: f32| {
                let axis = normalize_or([side * dir[0], dir[1], dir[2]], [0., 1., 0.]);
                hand([side * 0.31, 0.5, 0.], axis, 0.048, [0.6; 3], [0.2; 3])
            };
            let left = mirror_baked_mesh_x(&make(-1.));
            let right = make(1.);
            assert_eq!(left.indices, right.indices);
            for (a, b) in left.positions.iter().zip(&right.positions) {
                assert!(len(sub(*a, *b)) < 1e-5);
            }
        }
    }
}
