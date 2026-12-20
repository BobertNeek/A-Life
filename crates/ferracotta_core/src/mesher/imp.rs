//! Hand-shaped ear cups, brows, cheeks, mandible and digits. Local +Z
//! points out of a socket. Articulated hands and feet use creature space.
use super::{
    anatomy::{close_tip, rings},
    *,
};

type V = [f32; 3];

fn ease(x: f32) -> f32 {
    let x = x.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn oval(p: V, radius: V, tint: V, euler: V) -> BakedMesh {
    use crate::math::{quat_from_euler_xyz, quat_rotate};
    let q = quat_from_euler_xyz(euler);
    let mut mesh = bake_ellipsoid([0.; 3], radius, tint, 24, 12);
    for (v, n) in mesh.positions.iter_mut().zip(&mut mesh.normals) {
        *v = add(p, quat_rotate(q, *v));
        *n = quat_rotate(q, *n);
    }
    mesh.recompute_bounds();
    mesh
}

pub(super) fn brow(clay: V, shade: V) -> BakedMesh {
    let mut m = rings(18, 23, |a, i| {
        let u = (i as f32 / 22. - 0.5) * (PI - 0.05);
        let (x, r) = u.sin_cos();
        let (s, c) = a.sin_cos();
        let y = 0.078 - 0.022 * x - 0.038 * x * x;
        let depth = 0.038 - 0.035 * x * x + 0.017 * x;
        let tint = lerp3(clay, shade, 0.45 * ease(-c));
        ([x * 0.117, y + c * r * (0.022 + 0.009 * x), depth + s * r * 0.037], tint)
    });
    close_tip(&mut m, 18);
    m
}

pub(super) fn ear(clay: V, shade: V, slip: V) -> BakedMesh {
    // The thick upper rim runs right into the tip.
    let mut m = rings(56, 73, |a, i| {
        let t = i as f32 / 72.;
        let (s, c) = a.sin_cos();
        let w = (0.80 + 0.565 * (PI * t).sin()) * (1.002 - t.powf(1.22)).powf(0.605);
        // Roll the helix over a recessed bowl. Concentrate the folds at
        // the base so the interior still has a readable area of shadow.
        let cup = ease((c - 0.435) * 3.03) * ease((t - 0.095) / 0.18) * ease((0.797 - t) / 0.16);
        let arch = (s + 0.41 - 0.58 * t + (t - 0.45).powi(2) * 3.3) * 10.2;
        let fold = 0.019 * (0.5 + 0.5 * arch.cos()).powi(3) * cup * ease((0.76 - t) * 2.8);
        let x = (0.096 * c - 0.125 * cup + fold) * w + 0.038 * t * t;
        let y = 0.155 * s * w + 0.041 * t * t + 0.082 * t * t * t;
        let z = 0.471 * t;
        let lip = lerp3(clay, [1., 0.71, 0.47], 0.078 * ease(c * 1.8));
        let liner = lerp3(scale(shade, 0.75), clay, (0.34 + 0.22 * t + fold * 15.).min(1.));
        let band = ease((0.021 - ((t - 0.814 + 0.013 * s).abs() - 0.048).abs()) * 133.);
        ([x, y, z], lerp3(lerp3(lip, liner, cup), slip, band * 0.89))
    });
    close_tip(&mut m, 56);
    for uv in &mut m.uvs {
        uv[1] = -1.;
    }
    m
}

pub(super) fn horn(shade: V) -> BakedMesh {
    let mut m = rings(24, 25, |a, i| {
        let t = i as f32 / 24.;
        let (s, c) = a.sin_cos();
        let groove = (PI * t * 4.).sin().abs().powi(20);
        let r = 0.067 * (1.009 - t.powf(1.4)).powf(0.59) * (1. - 0.057 * groove);
        let tint = scale(lerp3(shade, [0.113, 0.068, 0.078], 0.37), 1. + 0.34 * t - 0.24 * groove);
        ([r * c - 0.055 * t * t * t, r * s - 0.069 * t * t, 0.173 * t - 0.035 * t * t * t], tint)
    });
    close_tip(&mut m, 24);
    m
}

// Taper both jaws into the cheeks. Both vermilion borders use the
// same smile curve. The dark reveal between them rolls up at the ends.
fn line(x: f32) -> f32 {
    let dimple = ease((x.abs() - 0.36) * 2.85);
    0.014 * x * x + 0.032 * dimple
}

// The corner of the grin disappears into the cheek, well before the
// outer silhouette. The jaw can open under the same overhang.
fn lip_point(x: f32, s: f32, c: f32, lower: bool) -> V {
    let r = (1. - x * x).max(0.).powf(0.40);
    let cheek = ease((x.abs() - 0.55) * 3.46);
    let z = 0.036 - 0.138 * x * x + if lower { 0.032 * cheek } else { -0.012 * cheek };
    let (height, cy, depth, width) = if lower {
        (
            (0.081 + 0.021 * cheek) * r,
            line(x * 0.97) - 0.082 * r - 0.002 - 0.008 * cheek,
            (0.153 + 0.006 * cheek) * r,
            0.347,
        )
    } else {
        let height = (0.046 + 0.047 * cheek) * r;
        (height, lerp(line(x) + 0.046 * r + 0.003, 0.044, cheek), (0.137 + 0.046 * cheek) * r, 0.358)
    };
    // Advance the lip margin monotonically towards the front.
    // Reversing its tangent creates a bright, inside-out sliver.
    let edge = if lower { c > 0. } else { c < 0. };
    let roll = if lower { 0.765 } else { 0.676 };
    let k = if edge { roll * (1. - cheek * 0.88) } else { 0. };
    let front = s + k * (1. - s - 2. * s.min(0.).powi(2));
    [x * width, cy + c * height, z + depth * front]
}

fn lip(clay: V, slip: V, lower: bool) -> BakedMesh {
    let mut m = rings(64, 109, |a, i| {
        let x = ((i as f32 / 108. - 0.5) * (PI - 0.015)).sin();
        let (s, c) = a.sin_cos();
        let pigment = if lower {
            lerp3(clay, [1., 0.63, 0.35], 0.115 * ease(2.8 * c))
        } else {
            lerp3(clay, [0.33, 0.092, 0.055], 0.20 * ease(-c))
        };
        (lip_point(x, s, c, lower), pigment)
    });
    close_tip(&mut m, 64);
    // Slip-painted petals follow the cheek, independent of tessellation.
    // A thin offset keeps them clear of the coarser skin surface below.
    if !lower {
        for side in [-1., 1.] {
            for k in [-1., 0., 1.] {
                let mut petal = rings(20, 9, |a, i| {
                    let (s, c) = a.sin_cos();
                    let r = 1. - 0.999 * i as f32 / 8.;
                    let u = (c * r + 1.) * 0.5;
                    let x = 0.657 + 0.039 * k * k + (0.167 - 0.035 * k * k) * u;
                    let angle = 1.269 + k * (0.14 + 0.295 * u) + s * r * (0.06 + 0.072 * u);
                    let mut p = lip_point(x * side, angle.sin(), angle.cos(), false);
                    p[2] += 0.0017;
                    (p, slip)
                });
                close_tip(&mut petal, 20);
                if side > 0. {
                    for tri in petal.indices.as_chunks_mut::<3>().0 {
                        tri.swap(1, 2);
                    }
                    for n in &mut petal.normals {
                        *n = scale(*n, -1.);
                    }
                }
                m.append(&petal);
            }
        }
    }
    m
}

pub(super) fn smile(clay: V, shade: V, slip: V) -> BakedMesh {
    let mut m = lip(clay, slip, false);
    let mut seam = rings(24, 65, |a, i| {
        let u = (i as f32 / 64. - 0.5) * (PI - 0.02);
        let (x, r) = u.sin_cos();
        let (s, c) = a.sin_cos();
        (
            [0.257 * x, line(x * 0.72) - 0.008 * r + 0.026 * c * r, 0.061 - 0.065 * x * x + 0.069 * s * r],
            lerp3([0.10, 0.035, 0.04], shade, 0.24 * ease(-c)),
        )
    });
    close_tip(&mut seam, 24);
    m.append(&seam);
    // Rounded clay bridge and two rolled, deeply shaded nostril rims.
    m.append(&oval([0., 0.071, 0.115], [0.103, 0.058, 0.077], clay, [0.; 3]));
    for side in [-1., 1.] {
        let mut nostril = rings(22, 7, |a, i| {
            let (s, c) = a.sin_cos();
            let (r, z, d) = [
                (1.7, -0.022, 0.),
                (1.44, -0.004, 0.),
                (1.14, 0.005, 0.),
                (1., 0.005, 0.25),
                (0.84, 0.005, 0.72),
                (0.61, 0.002, 0.94),
                (0.03, 0., 1.),
            ][i];
            let x = r * c * 0.021;
            (
                [side * 0.047 + x, 0.070 + 0.012 * s * r - side * x * 0.39, 0.184 + z - side * x * 0.4],
                lerp3(clay, [0.133, 0.039, 0.018], d),
            )
        });
        close_tip(&mut nostril, 22);
        m.append(&nostril);
    }
    m
}

pub(super) fn jaw(clay: V, shade: V, slip: V) -> BakedMesh {
    let mut m = lip(clay, slip, true);
    m.append(&oval([0., -0.028, 0.058], [0.184, 0.026, 0.077], scale(shade, 0.67), [0.; 3]));
    m.append(&oval([0., -0.021, 0.095], [0.082, 0.017, 0.042], [0.69, 0.17, 0.12], [0.; 3]));
    let enamel = lerp3(slip, [1., 0.94, 0.81], 0.57);
    for side in [-1., 1.] {
        let mut tooth = rings(18, 14, |a, i| {
            let (s, c) = a.sin_cos();
            let t = i as f32 / 13.;
            let r = 0.038 * (1.003 - t.powf(1.32)).powf(0.69);
            (
                [side * (0.141 - 0.006 * t * t) + r * c, -0.046 + 0.103 * t, 0.078 - r * s + 0.061 * t],
                scale(enamel, 0.80 + 0.20 * t),
            )
        });
        close_tip(&mut tooth, 18);
        // Negative U marks polished enamel on a clay part.
        for uv in &mut tooth.uvs {
            uv[0] = -1.;
        }
        m.append(&tooth);
    }
    m
}

fn nail(base: V, r: f32, forward: V, down: V, tint: V) -> BakedMesh {
    let right = normalize_or(cross(down, forward), [1., 0., 0.]);
    let axis = normalize_or(cross(forward, right), [0., -1., 0.]);
    let mut m = rings(14, 12, |a, i| {
        let (s, c) = a.sin_cos();
        let t = i as f32 / 11.;
        let rad = r * (1.003 - t.powf(1.61)).powf(0.67);
        let p = add(add(base, scale(forward, r * 1.87 * t)), scale(axis, r * 1.12 * t * t));
        (add(p, add(scale(right, rad * c), scale(axis, rad * s))), scale(tint, 0.92 + 0.25 * t))
    });
    close_tip(&mut m, 14);
    m
}

pub(super) fn foot(tip: V, r: f32, clay: V, shade: V) -> BakedMesh {
    // Compress the sole onto the support plane. Keep the height above
    // the ankle so the shin has somewhere to land when the knee bends.
    let mut m = bake_ellipsoid(add(tip, [0., -0.13 * r, -0.47 * r]), [1.54 * r, 1.039 * r, 1.58 * r], clay, 28, 16);
    let dark = lerp3(shade, [0.125, 0.085, 0.095], 0.54);
    for side in [-1., 0., 1.] {
        let p = add(tip, [side * r * 0.92, -0.433 * r, r * (-1.25 + 0.18 * side * side)]);
        m.append(&oval(p, [0.655 * r, 0.76 * r, 0.92 * r], clay, [-0.1, -side * 0.085, 0.]));
        let mut claw = rings(24, 15, |a, i| {
            let (s, c) = a.sin_cos();
            let t = i as f32 / 14.;
            let rad = (1.003 - t * t).sqrt();
            let q = [side * t * 0.12 + 0.49 * c * rad, -0.10 - 0.43 * t * t - 0.61 * s * rad, -0.418 - 0.828 * t];
            (add(p, scale(q, r)), scale(dark, 0.89 + 0.17 * t - 0.13 * s))
        });
        close_tip(&mut claw, 24);
        m.append(&claw);
    }
    for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
        if p[1] < tip[1] - 0.935 * r {
            *n = normalize_or(lerp3(*n, [0., -1., 0.], ease(((tip[1] - p[1]) / r - 0.935) / 0.147)), [0., -1., 0.]);
            p[1] = tip[1] - r * (0.935 + 0.065 * ((tip[1] - p[1]) / r * 17. - 15.895).tanh());
        }
    }
    m.recompute_bounds();
    m
}

pub(super) fn claws(tip: V, dir: V, r: f32, clay: V, shade: V) -> BakedMesh {
    let side = if tip[0] < 0. { -1. } else { 1. };
    let (thumb, palm) = hand_axes(dir, side);
    let local = |x, y, z| add(add(scale(thumb, x), scale(palm, y)), scale(dir, z));
    let point = |x, y, z| add(tip, scale(local(x, y, z), r));
    let dark = lerp3(shade, [0.099, 0.059, 0.061], 0.40);
    let mut m = BakedMesh::empty();
    // Keep the web, three tapered digits and the opposable thumb in one
    // wrist frame. The claws curl into the palm, towards the grip.
    let mut pad = |center, rad: V, bend: f32, splay: f32| {
        let mut blob = oval([0.; 3], scale(rad, r), clay, [-bend, splay, 0.]);
        for (p, n) in blob.positions.iter_mut().zip(&mut blob.normals) {
            *p = add(center, local(p[0], p[1], p[2]));
            *n = local(n[0], n[1], n[2]);
        }
        if side > 0. {
            for tri in blob.indices.as_chunks_mut::<3>().0 {
                tri.swap(1, 2);
            }
        }
        m.append(&blob);
    };
    pad(point(0., 0., 0.40), [1.19, 0.89, 1.04], 0., 0.);
    for s in [-1., 0., 1.] {
        pad(point(s * 0.715, 0.065, 1.12 - s * s * 0.135), [0.47, 0.59, 0.81], 0.22, s * 0.25);
    }
    // A thenar pad carries the thumb away from the row of fingers.
    pad(point(1.03, 0.21, 0.44), [0.53, 0.58, 0.78], 0.51, 1.12);
    pad(point(1.45, 0.47, 0.68), [0.405, 0.50, 0.58], 0.4, 0.39);
    for s in [-1., 0., 1.] {
        let axis = normalize_or(local(0.18 * s, 0.41, 1.), dir);
        m.append(&nail(point(s * 0.84, 0.15, 1.55 - s * s * 0.143), r * 0.408, axis, palm, dark));
    }
    m.append(&nail(
        point(1.585, 0.67, 0.82),
        0.376 * r,
        normalize_or(local(0.21, 0.815, 0.67), palm),
        scale(thumb, -1.),
        dark,
    ));
    m.recompute_bounds();
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::dot;

    #[test]
    fn resting_thumb_claws_point_inward_and_presented_ones_point_out() {
        for side in [-1., 1.] {
            for dir in [[0., 0., -1.], [0., -1., 0.], [0., 1., 0.], [0.24 * side, -0.7, -0.67]] {
                let dir = normalize_or(dir, [0., 0., -1.]);
                let (thumb, palm) = hand_axes(dir, side);
                let wrist = [side * 0.38, 0.7, -0.1];
                let m = claws(wrist, dir, 0.060, [0.64; 3], [0.2; 3]);
                let base = &m.positions[m.positions.len() - 14 * 12..][..14];
                let center = scale(base.iter().copied().fold([0.; 3], add), 1. / 14.);
                assert!(dot(sub(center, wrist), thumb) > 0.078);
                assert!(dot(cross(scale(thumb, side), dir), palm) > 0.999);
                if dir[2] == -1. {
                    assert!(palm[1] < -0.60 && palm[0] * side < -0.6 && side * (center[0] - wrist[0]) < -0.075);
                    let relative = sub(center, wrist);
                    let q = crate::math::quat_from_euler_xyz([0., 0., -side * (PI - HAND_REST_ROLL)]);
                    let presented = crate::math::quat_rotate(q, relative);
                    assert!(presented[1] > 0. && side * presented[0] > 0.078);
                }
            }
        }
    }
}
