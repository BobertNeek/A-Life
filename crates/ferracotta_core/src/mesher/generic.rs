//! Small socket-mounted parts. Local +Z leaves the skin, +Y is up.
use super::*;

type V3 = [f32; 3];

pub(super) fn sculpt(id: &str, primary: V3, secondary: V3, accent: V3, iris: V3) -> Option<BakedMesh> {
    Some(match id {
        "brow-arch" | "lash-fan" => brow(id == "lash-fan", secondary),
        "mouth-lips" => lips(secondary, false),
        "tongue-round" | "tongue-forked" => tongue(id == "tongue-forked", accent),
        "tooth-fang" | "tooth-incisor" => tooth(id == "tooth-fang", accent),
        "ear-bear" => teddy_ear(primary, secondary, accent),
        "foot-boot" => pilot_boot(primary, secondary, accent),
        "gill-external" => gill(primary, accent),
        "wing-dragonfly" | "wing-butterfly" => wing(id == "wing-butterfly", primary, secondary, accent, iris),
        _ => return None,
    })
}

// Ankle at the origin, toes along +Y, sole at +Z. The flat-foot binding
// keeps the sole level while the shin bends and when planting on a slope.
fn pilot_boot(primary: V3, secondary: V3, accent: V3) -> BakedMesh {
    let leather = lerp3(primary, [0.47, 0.20, 0.10], 0.65);
    let trim = lerp3(leather, [0.85, 0.43, 0.13], 0.48);
    let sole = scale(secondary, 0.58);
    let mut m = bake_curved_tube(
        &[
            ([0., 0.034, 0.028], [0.056, 0.092], leather),
            ([0., 0.034, 0.032], [0.062, 0.097], trim),
            ([0., 0.034, 0.037], [0.062, 0.097], trim),
            ([0., 0.034, 0.039], [0.063, 0.098], sole),
            ([0., 0.034, 0.049], [0.063, 0.098], sole),
            ([0., 0.034, 0.052], [0.058, 0.093], sole),
        ],
        24,
    );
    m.append(&bake_ellipsoid([0., 0.039, 0.018], [0.059, 0.089, 0.033], leather, 24, 14));
    m.append(&bake_curved_tube(
        &[
            ([0., 0., -0.092], [0.061, 0.062], secondary),
            ([0., 0., -0.087], [0.068, 0.069], trim),
            ([0., 0., -0.065], [0.066, 0.067], leather),
            ([0., 0., -0.061], [0.058, 0.059], secondary),
            ([0., 0., -0.039], [0.056, 0.057], leather),
            ([0., 0., -0.036], [0.059, 0.060], trim),
            ([0., 0., -0.019], [0.059, 0.060], trim),
            ([0., 0., -0.016], [0.055, 0.057], leather),
            ([0., 0., 0.028], [0.056, 0.058], leather),
        ],
        20,
    ));
    m.append(&bake_ellipsoid([0., 0.06, -0.028], [0.016, 0.007, 0.013], accent, 12, 8));
    m
}

fn sweep(steps: usize, section: impl Fn(f32) -> (V3, [f32; 2], V3)) -> BakedMesh {
    let rings: Vec<_> = (0..=steps).map(|i| section(i as f32 / steps as f32)).collect();
    bake_curved_tube(&rings, 12)
}

fn brow(lashes: bool, shade: V3) -> BakedMesh {
    let ink = lerp3(shade, [0.11, 0.052, 0.045], if lashes { 0.77 } else { 0.35 });
    let arch = |t: f32| {
        let u = 2. * t - 1.;
        [0.069 * u, -0.018 * u * u + 0.006 * u, 0.012 - 0.01 * u * u]
    };
    let mut m = sweep(24, |t| {
        let w = 0.001 + (PI * t).sin().sqrt() * (1.3 - 0.73 * t) * if lashes { 0.005 } else { 0.014 };
        (arch(t), [w * 0.81, w], lerp3(ink, shade, t * 0.17))
    });
    if lashes {
        for i in 0..7 {
            let s = i as f32 / 6.;
            let base = arch(0.17 + 0.75 * s);
            m.append(&sweep(8, |t| {
                let lift = (0.019 + 0.021 * s) * t;
                (
                    add(base, [(s - 0.28) * lift, lift * (0.51 + 0.49 * t), lift * (1. - 0.54 * t)]),
                    [0.0046 - 0.004 * t; 2],
                    ink,
                )
            }));
        }
    }
    m
}

pub(super) fn lower_lip(shade: V3) -> BakedMesh {
    lips(shade, true)
}

fn lips(shade: V3, lower: bool) -> BakedMesh {
    let clay = lerp3(shade, [0.85, 0.32, 0.28], if lower { 0.76 } else { 0.60 });
    let mut m = sweep(36, |t| {
        let u = 2. * t - 1.;
        let h = 1. - u * u;
        let bow = (3. * PI * u).cos();
        let y = if lower { -0.014 * h } else { (0.012 - 0.0027 * bow) * h };
        let size = 0.002 + 0.013 * h.sqrt();
        ([0.093 * u, y + 0.01 * u * u, 0.009 + 0.021 * h], [size * 1.17, size * 0.88], lerp3(shade, clay, h.sqrt()))
    });
    if !lower {
        m.append(&bake_ellipsoid([0., 0., 0.015], [0.086, 0.017, 0.017], [0.18, 0.04, 0.042], 32, 12));
    }
    m
}

fn tongue(fork: bool, accent: V3) -> BakedMesh {
    let pink = lerp3([0.94, 0.32, 0.39], accent, 0.21);
    let root = [0.50, 0.09, 0.16];
    let mut m = sweep(24, |t| {
        let taper = if fork { 1. - 0.5 * t } else { (1. - 0.998 * t.powi(6)).sqrt() };
        (
            [0., -0.044 * t * t, 0.135 * t],
            [if fork { 0.024 } else { 0.047 } * taper, 0.016 * taper],
            lerp3(root, pink, t.sqrt()),
        )
    });
    if fork {
        for sign in [-1., 1.] {
            m.append(&sweep(14, |t| {
                (
                    [sign * (0.005 + 0.04 * t * t), -0.042 - 0.047 * t + 0.031 * t * t, 0.13 + 0.079 * t],
                    [0.008 - 0.0073 * t; 2],
                    lerp3(pink, root, 0.34 * t),
                )
            }));
        }
    } else {
        m.append(&sweep(16, |t| {
            let t = 0.80 * t;
            let surface = normalize_or([0., 0.135, 0.088 * t], [0., 1., 0.]);
            let offset = 0.0159 * (1. - 0.998 * t.powi(6)).sqrt();
            (
                add([0., -0.044 * t * t, 0.135 * t], scale(surface, offset)),
                [0.0017 - 0.0015 * t; 2],
                lerp3(root, pink, t * 0.83),
            )
        }));
    }
    m
}

fn tooth(fang: bool, accent: V3) -> BakedMesh {
    let ivory = lerp3([1., 0.965, 0.865], accent, 0.12);
    let gum = lerp3(ivory, [0.60, 0.34, 0.17], 0.42);
    sweep(24, |t| {
        let (y, z, width, depth) = if fang {
            (-0.106 * t, 0.009 + 0.032 * t - 0.041 * t * t, 0.025 - 0.024 * t, 0.023 - 0.022 * t)
        } else {
            let rim = (1. - 0.98 * t.powi(12)).sqrt();
            (-0.063 * t, 0.01 + 0.012 * t, (0.019 + 0.007 * t) * rim, (0.017 - 0.006 * t) * rim)
        };
        ([0., y, z], [width, depth], lerp3(gum, ivory, 1. - (1. - t).powi(3)))
    })
}

// Revolve a padded rim around a recessed bowl facing the listener (+X).
fn teddy_ear(primary: V3, secondary: V3, accent: V3) -> BakedMesh {
    let blush = lerp3(secondary, [0.95, 0.51, 0.41], 0.63);
    let mut m = bake_ellipsoid([0., 0., 0.077], [0.045, 0.102, 0.108], primary, 40, 32);
    for ((p, n), col) in m.positions.iter_mut().zip(&mut m.normals).zip(&mut m.colors) {
        let x = (p[0] / 0.045).max(0.);
        // Curve the disc back in at the middle. Transform its normals by the inverse transpose.
        let shrink = 1. - 0.76 * x.powi(5);
        p[0] *= shrink;
        *n = normalize_or([n[0], n[1] * (1. - 4.56 * x.powi(5)), n[2] * (1. - 4.56 * x.powi(5))], *n);
        let rim = lerp3(primary, accent, 0.47 * (1. - ((x - 0.62) * 4.).abs()).max(0.));
        let c = lerp3(rim, lerp3(blush, secondary, x.powi(10) * 0.55), ((x - 0.69) * 8.).clamp(0., 1.));
        *col = [c[0], c[1], c[2], 1.];
    }
    m.recompute_bounds();
    m
}

fn gill(primary: V3, accent: V3) -> BakedMesh {
    let coral = lerp3([0.88, 0.20, 0.26], primary, 0.25);
    let tip = lerp3(coral, accent, 0.64);
    let mut m = bake_ellipsoid([0., 0., 0.017], [0.047, 0.027, 0.042], primary, 24, 12);
    for angle in [-0.78_f32, 0., 0.78] {
        let (s, c) = angle.sin_cos();
        let length = if angle == 0. { 0.249 } else { 0.195 };
        let point = |t: f32, offset: f32| [s * t * length + c * offset, 0.054 * t * t, c * t * length - s * offset];
        m.append(&sweep(18, |t| (point(t, 0.), [0.018 - 0.015 * t; 2], lerp3(primary, coral, t))));
        for i in 0..9 {
            let t = 0.24 + 0.081 * i as f32;
            for side in [-1., 1.] {
                m.append(&sweep(6, |u| {
                    let w = 0.038 * (1. - 0.85 * t.powi(4));
                    (point(t + 0.11 * u * u, side * w * u), [0.008 - 0.0065 * u; 2], lerp3(coral, tip, u * u))
                }));
            }
        }
    }
    m
}

// Outline each lobe in the local flight plane. Ribs, rim and two-sided
// membrane share the same boundary, including the scalloped hindwing.
fn wing(butterfly: bool, primary: V3, secondary: V3, accent: V3, iris: V3) -> BakedMesh {
    let ink = lerp3(secondary, [0.045, 0.042, 0.08], 0.68);
    let glass = lerp3(iris, accent, 0.55);
    let mut m = bake_ellipsoid([0., 0., 0.024], [0.034, 0.024, 0.049], ink, 20, 10);
    let lobes = if butterfly {
        [(0.49, 0.166, 0.33), (0.375, 0.142, -0.51)]
    } else {
        [(0.62, 0.071, 0.11), (0.49, 0.064, -0.20)]
    };
    for (index, (length, width, angle)) in lobes.into_iter().enumerate() {
        let (s, c) = f32::sin_cos(angle);
        let point = |x: f32, t: f32| [c * x + s * t * length, index as f32 * 0.009, c * t * length - s * x];
        let edge = |a: f32| {
            let (sin, cos) = a.sin_cos();
            let t = 0.5 + 0.5 * cos;
            let scallop = if butterfly && index == 1 { 1. - 0.058 * (8. * a).cos() * t } else { 1. };
            point(width * sin * (0.30 + 1.05 * t) * scallop, t * scallop)
        };
        let hub = point(0., 0.29);
        let rim: Vec<_> = (0..=80).map(|i| edge(TAU * i as f32 / 80.)).collect();
        let (inner, outer) = if butterfly { (lerp3(primary, accent, 0.72), primary) } else { (glass, iris) };
        m.append(&bake_double_sided_fan_membrane(hub, &rim, inner, outer));
        let r = if butterfly { 0.009 } else { 0.004 };
        // The bend radius at the narrow root is smaller than a full rim.
        m.append(&sweep(80, |t| {
            let a = t * TAU;
            (edge(a), [r * (0.14 + 0.86 * (1. + a.cos()).min(1.)); 2], ink)
        }));
        m.append(&sweep(6, |t| (point(0., t * 0.98), [0.009 - 0.006 * t; 2], ink)));
        for side in [-1., 1.] {
            for i in 0..5 {
                let a = side * (0.49 + 0.42 * i as f32);
                let start = if butterfly { hub } else { point(0., 0.81 - 0.16 * i as f32) };
                let end = edge(a);
                m.append(&sweep(5, |t| (lerp3(start, end, t), [r * (0.62 - 0.18 * t); 2], ink)));
                if butterfly {
                    let spot = lerp3(hub, edge(a - 0.21 * side), 0.84);
                    let size = 0.009 + 0.009 * (1. - i as f32 / 4.);
                    m.append(&bake_ellipsoid(spot, [size, 0.005, size], ink, 16, 8));
                    m.append(&bake_ellipsoid(
                        spot,
                        [size * 0.65, 0.006, size * 0.65],
                        if i == 1 { iris } else { accent },
                        16,
                        8,
                    ));
                }
            }
        }
    }
    m
}
