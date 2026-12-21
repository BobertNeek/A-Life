//! Sculpted parts for small creatures. All dimensions are in attachment
//! space. Pigments follow the active coat, including local part overrides.
use super::anatomy::{close_tip, rings};
use super::*;
use crate::math::dot;

type V = [f32; 3];
const FRONT: V = [0., 0., 1.];
const UP: V = [0., 1., 0.];
const RIGHT: V = [1., 0., 0.];

fn cubic<const N: usize>(p: [[f32; N]; 4], t: f32) -> [f32; N] {
    let s = 1. - t;
    std::array::from_fn(|i| {
        p[0][i] * s * s * s + 3. * p[1][i] * s * s * t + 3. * p[2][i] * s * t * t + p[3][i] * t * t * t
    })
}

// Sweep a tapered elliptical section along a cubic, keeping the wide axis
// aligned to the supplied reference. The fourth and fifth coordinates are
// the two radii. A slight longitudinal ridge breaks up the highlight.
fn lock(path: [[f32; 5]; 4], axis: V, root: V, end: V) -> BakedMesh {
    let point = |u: f32| {
        let [x, y, z, ..] = cubic(path, u);
        [x, y, z]
    };
    let mut m = rings(18, 17, |a, i| {
        let t = i as f32 / 16.;
        let f = normalize_or(sub(point(t + 0.001), point(t - 0.001)), UP);
        let b = normalize_or(cross(f, axis), FRONT);
        let n = cross(b, f);
        let [x, y, z, w, h] = cubic(path, t);
        let (s, c) = a.sin_cos();
        let p = add([x, y, z], add(scale(n, w * c), scale(b, h * s * (0.92 + 0.08 * (5. * a + t * 1.7).cos()))));
        (p, scale(lerp3(root, end, t), 0.96 + 0.04 * (a * 5. + t * 1.7).cos()))
    });
    close_tip(&mut m, 18);
    m
}

// The shell shader reads a negative second UV as a local trim mask.
// A short nap keeps the silhouette of overlapping locks visible.
fn trim(m: &mut BakedMesh, length: f32) {
    for uv in &mut m.uvs {
        uv[1] = length - 1.;
    }
}

fn mirrored(m: &mut BakedMesh, part: BakedMesh) {
    m.append(&mirror_baked_mesh_x(&part));
    m.append(&part);
}

pub(super) fn brow(primary: V, secondary: V, accent: V) -> BakedMesh {
    let mut m = lock(
        [
            [-0.078, 0.066, -0.002, 0.001, 0.001],
            [-0.037, 0.121, 0.024, 0.019, 0.014],
            [0.021, 0.129, 0.014, 0.026, 0.015],
            [0.064, 0.093, 0.001, 0.001, 0.001],
        ],
        UP,
        lerp3(primary, accent, 0.62),
        accent,
    );
    m.append(&lock(
        [
            [-0.083, 0.016, 0.027, 0.0006, 0.0006],
            [-0.063, 0.071, 0.030, 0.006, 0.004],
            [-0.022, 0.1, 0.026, 0.006, 0.005],
            [0.053, 0.069, 0.024, 0.0005, 0.0005],
        ],
        UP,
        lerp3(secondary, primary, 0.22),
        primary,
    ));
    m
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Smile {
    Kit,
    Whisker,
    Skipper,
}

impl Smile {
    pub(super) fn for_part(id: &str) -> Option<Self> {
        match id {
            "mouth-kit" => Some(Self::Kit),
            "mouth-whisker" => Some(Self::Whisker),
            "mouth-skipper" => Some(Self::Skipper),
            _ => None,
        }
    }
}

fn lips(profile: Smile, t: f32) -> V {
    let kit = profile != Smile::Skipper;
    let a = t.abs();
    let x = t * if kit { 0.253 } else { 0.257 };
    let y = match profile {
        Smile::Kit => -0.009 - 0.016 * (a * 7.49).sin() + 0.066 * a * a,
        Smile::Whisker => -0.009 - 0.014 * (a * 7.31).sin() + 0.053 * a * a,
        Smile::Skipper => -0.004 - 0.011 * (a * 8.18).sin() + 0.037 * a * a,
    };
    let z = if kit { 0.18 - 0.23 * a * a - 0.042 * smoothstep(0.0, 0.6, a) } else { 0.116 - 0.205 * a * a };
    [x, y, z]
}

fn pad(profile: Smile, lower: bool, coat: V, dark: V, bridge: V) -> BakedMesh {
    let kit = profile != Smile::Skipper;
    // Walk a section around the lip. The upper and lower strips meet at
    // the same recessed crease and roll outwards on either side of it.
    // Both ends are buried in the cheeks.
    let mut mesh = rings(16, 65, |angle, i| {
        let t = i as f32 / 32. - 1.;
        let w = t.abs();
        let [x, y, z] = lips(profile, t);
        let rim = 1. - smoothstep(0.414, 0.573, w);
        let line = lerp3(coat, dark, rim);
        let inside = lerp3(coat, dark, rim * 0.54);
        let row = (angle * 16. / TAU).round() as usize;
        let k = if lower { row } else { (16 - row) % 16 };
        let (h, d, c) = [
            (0.000, -0.096, dark),
            (0.001, -0.043, dark),
            (0.000, -0.014, line),
            (-0.003, -0.007, line),
            (-0.005, -0.003, inside),
            (-0.010, 0., coat),
            (-0.020, 0.001, coat),
            (-0.035, -0.003, coat),
            (-0.048, -0.011, coat),
            (-0.059, -0.024, coat),
            (-0.071, -0.042, coat),
            (-0.086, -0.073, coat),
            (-0.095, -0.106, coat),
            (-0.083, -0.143, coat),
            (-0.048, -0.158, coat),
            (-0.001, -0.149, coat),
        ][k];
        let width = 1. - smoothstep(0.57, 1.01, w);
        let (rise, cheek_height) = match (lower, profile) {
            (false, _) => (-1.428 + 0.962 * smoothstep(0.05, 0.45, w), y),
            (true, Smile::Whisker) => (1.18 - 0.21 * w, y),
            (true, _) => (1.07 - 0.16 * w, lerp(y, 0.04 * w * w - 0.012, smoothstep(0.016, 0.071, -h))),
        };
        let height = lerp(cheek_height, cheek_height * rim, smoothstep(0.6, 1., w)) + h * rise * width;
        let dip = if !lower && !kit && k >= 5 {
            // A pair of tapered depressions under the nostril rims.
            let u = (x.abs() - 0.041) / 0.022;
            let v = (height - 0.055) / 0.019;
            (1. - u * u - v * v).max(0.) * 0.008
        } else {
            0.
        };
        let depth = z + width * (d - if lower { 0.002 } else { 0. }) - 0.035 * (1. - width) - dip;
        let c = if !lower && k > 5 { lerp3(c, bridge, smoothstep(0.038, 0.093, height)) } else { c };
        ([x, height, depth], c)
    });
    // Match the soft cheek at the ends of the crease and under the chin.
    // Only the exposed pad faces blend. The inside remains a dark recess.
    for (i, (&[x, y, z], n)) in mesh.positions.iter().zip(&mut mesh.normals).enumerate() {
        let k = if lower { i % 16 } else { (16 - i % 16) % 16 };
        if (5..=13).contains(&k) {
            let cheek = normalize_or([x * 0.85, y - 0.05, z + 0.155], FRONT);
            let edge = smoothstep(0.047, 0.151, x.abs()).max(smoothstep(0.042, 0.095, y.abs()));
            let weight = edge * smoothstep(-0.12, 0.57, dot(*n, cheek)) * if kit { 0.72 } else { 0.96 };
            *n = normalize_or(lerp3(*n, cheek, weight), *n);
        }
    }
    mesh
}

pub(super) fn jaw(profile: Smile, accent: V, secondary: V) -> BakedMesh {
    let dark = lerp3(secondary, [0.105, 0.039, 0.032], 0.82);
    let kit = profile != Smile::Skipper;
    let mut chin = pad(profile, true, accent, dark, accent);
    let mut tongue = bake_ellipsoid(
        [0., -0.026, if kit { 0.097 } else { 0.052 }],
        [0.060, 0.014, if kit { 0.041 } else { 0.033 }],
        [0.73, 0.252, 0.233],
        28,
        12,
    );
    mark_fur_free(&mut tongue);
    chin.append(&tongue);
    chin
}

pub(super) fn smile(profile: Smile, primary: V, secondary: V, accent: V) -> BakedMesh {
    let kit = profile != Smile::Skipper;
    let dark = lerp3(secondary, [0.09, 0.04, 0.032], 0.88);
    let mut m = pad(profile, false, accent, dark, primary);
    if kit {
        let mut nose = rings(36, 20, |a, i| {
            let u = (i as f32 / 19. - 0.5) * 3.119;
            let (s, c) = a.sin_cos();
            let w = u.cos() * (1. + 0.29 * u.sin());
            (
                [-0.043 * c * w, 0.044 + 0.028 * u.sin(), 0.181 + 0.026 * s * u.cos()],
                lerp3(dark, [0.36, 0.22, 0.2], 0.48 * (u.sin() + 1.)),
            )
        });
        close_tip(&mut nose, 36);
        m.append(&nose);
        mirrored(&mut m, bake_ellipsoid([0.02, 0.041, 0.204], [0.0085, 0.0055, 0.0035], scale(dark, 0.41), 16, 8));
        m.append(&bake_ellipsoid([0., 0.01, 0.181], [0.0027, 0.015, 0.0029], dark, 12, 6));
        mark_fur_free(&mut m);
        let warm = lerp3(accent, primary, 0.14);
        let locks = if profile == Smile::Whisker {
            [
                (
                    [0.096, 0.018, -0.018, 0.021, 0.016],
                    [0.172, 0.035, 0.046, 0.048, 0.057],
                    [0.269, 0.021, -0.046, 0.031, 0.058],
                    [0.36, 0.064, -0.158, 0.001, 0.001],
                    primary,
                    lerp3(primary, accent, 0.51),
                ),
                (
                    [0.095, -0.023, 0.012, 0.036, 0.021],
                    [0.148, 0.029, 0.072, 0.055, 0.064],
                    [0.258, -0.011, -0.002, 0.045, 0.067],
                    [0.365, 0.008, -0.164, 0.001, 0.001],
                    accent,
                    warm,
                ),
                (
                    [0.079, -0.049, 0.013, 0.026, 0.019],
                    [0.158, -0.011, 0.06, 0.064, 0.074],
                    [0.244, -0.071, -0.018, 0.042, 0.062],
                    [0.313, -0.071, -0.138, 0.001, 0.001],
                    accent,
                    warm,
                ),
                (
                    [0.084, -0.059, -0.028, 0.019, 0.015],
                    [0.128, -0.052, 0.026, 0.052, 0.063],
                    [0.201, -0.061, -0.021, 0.032, 0.041],
                    [0.227, -0.121, -0.10, 0.001, 0.001],
                    accent,
                    warm,
                ),
            ]
        } else {
            [
                (
                    [0.095, 0.009, -0.011, 0.038, 0.028],
                    [0.159, 0.035, 0.054, 0.048, 0.064],
                    [0.261, 0.015, -0.022, 0.037, 0.083],
                    [0.351, 0.085, -0.174, 0.001, 0.001],
                    primary,
                    lerp3(primary, accent, 0.61),
                ),
                (
                    [0.074, -0.018, 0.009, 0.031, 0.034],
                    [0.15, 0.031, 0.081, 0.057, 0.071],
                    [0.246, 0.034, -0.046, 0.046, 0.083],
                    [0.36, 0.004, -0.199, 0.001, 0.001],
                    accent,
                    warm,
                ),
                (
                    [0.057, -0.05, -0.009, 0.046, 0.036],
                    [0.123, -0.042, 0.096, 0.072, 0.078],
                    [0.253, 0.019, -0.03, 0.047, 0.079],
                    [0.319, -0.073, -0.178, 0.001, 0.001],
                    accent,
                    warm,
                ),
                (
                    [0.052, -0.055, -0.028, 0.032, 0.022],
                    [0.113, -0.073, 0.059, 0.044, 0.088],
                    [0.204, -0.017, -0.052, 0.038, 0.074],
                    [0.27, -0.114, -0.132, 0.001, 0.001],
                    accent,
                    warm,
                ),
            ]
        };
        for (base, first, middle, end, root, tip) in locks {
            let mut cheek = lock([base, first, middle, end], UP, root, tip);
            if profile == Smile::Whisker {
                trim(&mut cheek, 0.24);
            } else {
                // Keep the short hairs directed away from the smile.
                for (uv, p) in cheek.uvs.iter_mut().zip(&cheek.positions) {
                    uv[1] = -1. + 0.52 * smoothstep(0.067, 0.287, p[0]);
                }
            }
            mirrored(&mut m, cheek);
        }
    } else {
        mirrored(&mut m, bake_ellipsoid([0.04, 0.052, 0.105], [0.0115, 0.0075, 0.0043], dark, 20, 10));
    }
    m
}

pub(super) fn forelock(primary: V, secondary: V) -> BakedMesh {
    let dark = lerp3(primary, secondary, 0.20);
    let light = lerp3(primary, [1., 0.68, 0.245], 0.49);
    let mut m = BakedMesh::empty();
    for (x, h, dx, depth, width) in [
        (0.103, 0.080, 0.055, -0.045, 0.072),
        (-0.046, 0.104, -0.116, -0.018, 0.081),
        (0.046, 0.127, 0.044, 0.001, 0.073),
        (0.002, 0.168, -0.071, 0.042, 0.089),
    ] {
        m.append(&lock(
            [
                [x, -0.052, 0.006, 0.033, 0.04],
                [x - 0.038, 0.047, 0.075 + depth, width, 0.084],
                [x + dx * 0.33, h + 0.016, 0.014 + depth, width * 0.53, 0.035],
                [x + dx, h - 0.006, depth - 0.106, 0.001, 0.001],
            ],
            RIGHT,
            dark,
            light,
        ));
    }
    trim(&mut m, 0.55);
    // Re-orient into dorsal_frame_quat / TopCrown space: root sits at z = 0,
    // locks rise along +Z and sweep rearward along -Y (det = +1).
    for p in &mut m.positions {
        let [x, y, z] = *p;
        *p = [-x, z, y + 0.052];
    }
    for n in &mut m.normals {
        let [x, y, z] = *n;
        *n = [-x, z, y];
    }
    m.recompute_bounds();
    m
}

pub(super) fn bib(primary: V, accent: V) -> BakedMesh {
    let mut m = BakedMesh::empty();
    let shadow = lerp3(accent, primary, 0.06);
    for (x, y, z, w) in [
        (0.119, -0.107, 0.036, 0.062),
        (0.189, -0.035, 0.009, 0.045),
        (0.162, 0.039, 0.036, 0.047),
        (0.063, -0.174, 0.042, 0.073),
    ] {
        mirrored(
            &mut m,
            lock(
                [
                    [0.017, 0.078, -0.041, 0.044, 0.035],
                    [x * 0.5, 0.023, 0.048, w, 0.066],
                    [x * 0.78, y - 0.002, z + 0.017, w * 0.71, 0.037],
                    [x, y, z, 0.001, 0.001],
                ],
                FRONT,
                shadow,
                accent,
            ),
        );
    }
    m.append(&lock(
        [
            [0., 0.082, -0.016, 0.057, 0.041],
            [0.034, 0.017, 0.058, 0.112, 0.104],
            [-0.018, -0.119, 0.075, 0.104, 0.061],
            [0.014, -0.213, 0.034, 0.001, 0.001],
        ],
        RIGHT,
        shadow,
        accent,
    ));
    trim(&mut m, 0.38);
    m
}

pub(super) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(super) fn ear(primary: V, secondary: V, accent: V) -> BakedMesh {
    // A triangular silhouette with a curled lip, a deep, warm inner ear
    // and a soft layer growing from the inner corner.
    let mut m = rings(64, 18, |a, i| {
        let (s, c) = a.sin_cos();
        let [t, d] = [
            [0.003, -0.098],
            [0.35, -0.093],
            [0.6, -0.082],
            [0.84, -0.055],
            [0.94, -0.026],
            [0.985, 0.001],
            [1., 0.022],
            [0.989, 0.04],
            [0.95, 0.054],
            [0.878, 0.058],
            [0.799, 0.053],
            [0.762, 0.04],
            [0.724, 0.013],
            [0.692, -0.007],
            [0.607, -0.018],
            [0.475, -0.029],
            [0.227, -0.041],
            [0.002, -0.043],
        ][i];
        let r = (s + 1.) * 0.5;
        let y = 0.112 + 0.204 * t * (s + 0.19 * s * s);
        let z = 0.103 + t * (0.106 * s - 0.142 * c * (1.39 - 0.92 * r));
        let x = d - 0.37 * z - 0.032 * t * r;
        if i == 17 {
            return ([x, 0.112 + 0.0006 * s, 0.103 - 0.0006 * c], [0.593, 0.258, 0.212]);
        }
        let edge = lerp3(primary, secondary, smoothstep(0.07, 0.24, y + 0.27 * z + 0.013 * (7. * a).cos()));
        let inner = lerp3([0.43, 0.176, 0.135], [0.88, 0.48, 0.331], r);
        let v = if i < 11 {
            edge
        } else if i == 11 {
            lerp3(secondary, inner, 0.35)
        } else {
            scale(inner, 0.86 + 0.14 * t)
        };
        ([x, y, z], v)
    });
    close_tip(&mut m, 64);
    // Keep the ear bowl visible under long coat settings.
    for uv in &mut m.uvs[64 * 9..] {
        uv[1] = -1.;
    }
    for (h, w, v) in [(0.233, 0.116, 0.036), (0.156, 0.179, 0.041), (0.087, 0.18, 0.034), (0.037, 0.158, 0.03)] {
        let mut tuft = lock(
            [
                [0.035, 0.021, 0.004, 0.039, 0.029],
                [0.043, h * 0.67, 0.067, v * 1.17, 0.031],
                [-0.002, h - 0.028, w - 0.034, v * 0.72, 0.025],
                [-0.052, h, w, 0.0008, 0.0008],
            ],
            UP,
            lerp3(accent, primary, 0.39),
            accent,
        );
        trim(&mut tuft, 0.24);
        m.append(&tuft);
    }
    // Rotate around local +X by +60° so the ear extends outward along local +Z
    // (matching ear-pointed/ear-fennec/ear-imp) while keeping the inner cup facing +X (creature FRONT).
    let (s, c) = std::f32::consts::FRAC_PI_3.sin_cos();
    for p in &mut m.positions {
        let [x, y, z] = *p;
        *p = [x, y * c - z * s, y * s + z * c];
    }
    for n in &mut m.normals {
        let [x, y, z] = *n;
        *n = [x, y * c - z * s, y * s + z * c];
    }
    m.recompute_bounds();
    m
}

// Webbed fins use the same set of curved rays for the ridges and the
// membrane. The scallop between two tips pulls back towards the root.
fn web(rays: &[[V; 4]], primary: V, secondary: V, iris: V) -> BakedMesh {
    let mut m = BakedMesh::empty();
    let gold = lerp3(iris, [1., 0.56, 0.15], 0.6);
    let rim = lerp3(gold, [1., 1., 0.75], 0.81);
    // A folded membrane has a sharp edge where the two skins meet.
    // Generate the two faces separately so normals never interpolate
    // from the front to the back across that edge.
    const N: usize = 20;
    for pair in rays.windows(2) {
        let vertex = |u: f32, t: f32, side: f32| {
            let arch = 4. * u * (1. - u);
            let f = t * (1. - 0.245 * arch);
            let mut p = lerp3(cubic(pair[0], f), cubic(pair[1], f), u);
            p[0] += arch * ((0.009 * side - 0.016) * (PI * t).sin());
            let stripe = (4. * PI * u + 1.75 * f).cos().powi(20) * 0.35;
            let tint = lerp3(lerp3(primary, rim, 0.24), gold, smoothstep(0.03, 0.602, f));
            let col = lerp3(tint, rim, (0.79 * smoothstep(0.87, 1., t) + stripe * f).min(1.));
            (p, col)
        };
        for side in [-1., 1.] {
            let start = m.positions.len();
            for i in 0..=N {
                for j in 0..=N {
                    let (u, t) = (j as f32 / N as f32, i as f32 / N as f32);
                    let (p, [r, g, b]) = vertex(u, t, side);
                    let du = sub(vertex(u + 0.002, t, side).0, vertex(u - 0.002, t, side).0);
                    let dt = sub(vertex(u, t + 0.002, side).0, vertex(u, t - 0.002, side).0);
                    let n = cross(normalize_or(du, UP), normalize_or(dt, FRONT));
                    let sign = if n[0] < 0. { -side } else { side };
                    let n = normalize_or(add(scale(n, sign), scale(RIGHT, 0.37 * side)), scale(RIGHT, side));
                    m.positions.push(p);
                    m.normals.push(n);
                    m.colors.push([r, g, b, 1.]);
                    m.uvs.push([u, t]);
                    m.joint_indices.push([0; 4]);
                    m.joint_weights.push([1., 0., 0., 0.]);
                    if i > 0 && j > 0 {
                        let a = start + (i - 1) * (N + 1) + j - 1;
                        let b = a + 1;
                        let c = b + N + 1;
                        let d = c - 1;
                        for [a, b, c] in [[a, b, c], [a, c, d]] {
                            let face = cross(sub(m.positions[b], m.positions[a]), sub(m.positions[c], m.positions[a]));
                            let v = add(m.normals[a], add(m.normals[b], m.normals[c]));
                            let tri = if dot(face, v) < 0. { [a, c, b] } else { [a, b, c] };
                            m.indices.extend(tri.map(|x| x as u32));
                        }
                    }
                }
            }
        }
    }
    m.recompute_bounds();
    for ray in rays {
        let mut rib = rings(14, 26, |a, i| {
            let t = i as f32 / 25.;
            let p = cubic(*ray, t);
            let f = normalize_or(sub(cubic(*ray, t + 0.003), cubic(*ray, t - 0.003)), FRONT);
            let n = normalize_or(cross(f, RIGHT), UP);
            let (s, c) = a.sin_cos();
            let w = 0.021 * (1. - t).powf(0.9) + 0.001;
            let tone = lerp3(secondary, primary, 0.56 + 0.41 * s);
            (add(p, add(scale(n, w * c), scale(cross(f, n), w * s))), lerp3(tone, rim, smoothstep(0.53, 1., t)))
        });
        // Give the last ring a forward component so its small, planar
        // end cap shades consistently even at a tightly curled tip.
        let axis = normalize_or(sub(ray[3], ray[2]), FRONT);
        for n in rib.normals.iter_mut().rev().take(14) {
            *n = normalize_or(add(*n, scale(axis, 0.34)), axis);
        }
        close_tip(&mut rib, 14);
        m.append(&rib);
    }
    m
}

pub(super) fn fan(primary: V, secondary: V, iris: V) -> BakedMesh {
    web(
        &[
            [[0.018, 0.084, -0.012], [-0.052, 0.103, 0.204], [-0.107, 0.395, 0.151], [-0.149, 0.262, 0.312]],
            [[0.025, 0.048, 0.003], [-0.032, 0.031, 0.158], [-0.085, 0.294, 0.357], [-0.113, 0.109, 0.397]],
            [[0.026, 0.005, 0.002], [-0.033, -0.003, 0.134], [-0.082, 0.147, 0.38], [-0.095, -0.026, 0.39]],
            [[0.013, -0.047, 0.002], [0.036, -0.072, 0.115], [-0.051, 0.00, 0.222], [-0.084, -0.116, 0.278]],
            [[-0.006, -0.073, -0.002], [0.014, -0.088, 0.065], [-0.017, -0.071, 0.172], [-0.042, -0.171, 0.145]],
        ],
        primary,
        secondary,
        iris,
    )
}

pub(super) fn sail(primary: V, iris: V) -> BakedMesh {
    web(
        &[
            [[0., 0.084, -0.018], [0., -0.033, 0.037], [0., 0.025, 0.167], [0., -0.126, 0.136]],
            [[0., 0.002, -0.037], [0., -0.087, -0.019], [0., -0.044, 0.065], [0., -0.137, 0.007]],
        ],
        primary,
        scale(primary, 0.63),
        iris,
    )
}

pub(super) fn fluke(tip: V, dir: V, r: f32, primary: V, iris: V) -> BakedMesh {
    let mut m = web(
        &[
            [[0., 0.019, -0.076], [0., 0.074, 0.055], [0., 0.229, 0.142], [0., 0.156, 0.22]],
            [[0., 0.011, -0.064], [0., 0.099, 0.051], [0., 0.157, 0.294], [0., 0.068, 0.299]],
            [[0., 0., -0.081], [0., 0.053, 0.048], [0., 0.012, 0.282], [0., -0.072, 0.30]],
            [[0., -0.003, -0.05], [0., 0.006, 0.056], [0., -0.018, 0.169], [0., -0.195, 0.217]],
            [[0., -0.035, -0.066], [0., -0.021, 0.013], [0., -0.142, 0.104], [0., -0.213, 0.095]],
        ],
        primary,
        scale(primary, 0.55),
        iris,
    );
    // The paddle is canted across the end of the tail. Its broad face
    // should still read when the chain points straight up at rest.
    let axis = normalize_or(cross(dir, FRONT), RIGHT);
    let x = add(scale(axis, 0.8), scale(cross(dir, axis), 0.6));
    let y = cross(dir, x);
    let orient = |v: V| add(add(scale(x, v[0]), scale(y, v[1])), scale(dir, v[2]));
    for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
        *p = add(tip, scale(orient(*p), r / 0.04));
        *n = orient(*n);
    }
    m.recompute_bounds();
    m
}

pub(super) fn paw(id: &str, tip: V, r: f32, primary: V, secondary: V) -> BakedMesh {
    let tide = id == "leg-tide";
    let base = if tide { lerp3(secondary, primary, 0.3) } else { secondary };
    let mut m = bake_ellipsoid(add(tip, [0., -0.06 * r, -0.52 * r]), scale([1.37, 1.02, 1.74], r), base, 24, 13);
    for i in [-1_f32, 0., 1.] {
        let p = add(tip, scale([i * 0.887, -0.379, -1.75 + 0.254 * i * i], r));
        let col = lerp3(base, primary, 0.052);
        m.append(&bake_ellipsoid(p, scale([0.605, 0.705, 0.943], r), col, 18, 11));
        if tide {
            let start = add(p, scale([0., -0.175, -0.641], r));
            m.append(&bake_ellipsoid(
                start,
                scale([0.392, 0.451, 0.51], r),
                lerp3(primary, [0.55, 1., 0.872], 0.64),
                18,
                11,
            ));
        }
    }
    for p in &mut m.positions {
        p[1] = p[1].max(tip[1] - 0.96 * r);
    }
    m.recompute_bounds();
    m
}

pub(super) fn mitten(tip: V, dir: V, r: f32, secondary: V) -> BakedMesh {
    let (thumb, palm) = hand_axes(dir, tip[0]);
    let local = |v: V| add(add(scale(thumb, v[0]), scale(palm, v[1])), scale(dir, v[2]));
    let mut m = bake_ellipsoid([0., 0., 0.52], [1.35, 1.04, 1.46], secondary, 26, 14);
    for i in [-1_f32, 0., 1.] {
        m.append(&lock(
            [
                [i * 0.71, 0., 0.65, 0.56, 0.55],
                [i * 0.94, -0.07, 1.81, 0.64, 0.65],
                [i * 0.956, 0.43, 2.86 - i * i * 0.31, 0.655, 0.75],
                [i * 0.838, 0.926, 2.33 - i * i * 0.25, 0.045, 0.036],
            ],
            RIGHT,
            secondary,
            scale(secondary, 1.22),
        ));
    }
    m.append(&bake_ellipsoid([1.029, 0.6, 0.948], [0.56, 0.54, 0.89], secondary, 20, 10));
    for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
        *p = add(tip, scale(local(*p), r));
        *n = local(*n);
    }
    if dot(cross(thumb, palm), dir) < 0. {
        for tri in m.indices.as_chunks_mut::<3>().0 {
            tri.swap(0, 2);
        }
    }
    m.recompute_bounds();
    m
}

pub(super) fn pearls(primary: V, accent: V) -> BakedMesh {
    let mut m = BakedMesh::empty();
    let bead = lerp3(primary, [0.49, 1., 0.932], 0.99);
    for (x, y, r) in [
        (-0.081, 0.098, 0.011),
        (-0.085, 0.066, 0.006),
        (-0.071, 0.034, 0.009),
        (-0.043, 0.013, 0.015),
        (0.005, 0.004, 0.02),
        (0.043, -0.005, 0.009),
        (0.068, -0.015, 0.006),
        (-0.014, -0.031, 0.008),
        (-0.062, -0.019, 0.006),
    ] {
        let color = if y < 0. { lerp3(bead, accent, 0.47) } else { bead };
        let depth = 0.002 - 1.66 * x * x - 2.17 * y * y;
        m.append(&bake_ellipsoid([x, y, depth], [r, 1.07 * r, r * 0.27], color, 14, 9));
    }
    m
}
