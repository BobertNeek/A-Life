//! A reusable arched kiln insert. All depth, bevels, mortar, tapering
//! flames and grate teeth are geometry in the ordinary attachment frame.
use super::{
    anatomy::{close_tip, rings},
    *,
};

type V = [f32; 3];

// A flattened arch with rounded sill corners. Parameterization stays
// counter-clockwise on both the exposed face and recessed chamber wall.
fn arch(a: f32) -> [f32; 2] {
    let (s, c) = a.sin_cos();
    if s >= 0. {
        [c, s * 1.12]
    } else {
        [c * (1. + 0.31 * s * s), 0.60 * (3.3 * s).tanh()]
    }
}

pub(super) fn furnace(clay: V, soot: V, slip: V) -> BakedMesh {
    let brick = lerp3(clay, slip, 0.405);
    let lining = [0.73, 0.20, 0.044];
    // Radius, projection, pigment, heat. The skirt extends into the torso
    // so the opening remains seated when the handle is pulled around a curve.
    let section: [(f32, f32, V, f32); 13] = [
        (0.170, -0.146, clay, 0.),
        (0.203, -0.064, clay, 0.),
        (0.201, 0.019, lerp3(clay, soot, 0.27), 0.),
        (0.198, 0.033, clay, 0.),
        (0.194, 0.037, lerp3(clay, soot, 0.44), 0.),
        (0.190, 0.043, brick, 0.),
        (0.184, 0.048, lerp3(brick, slip, 0.19), 0.),
        (0.158, 0.051, brick, 0.),
        (0.151, 0.050, lerp3(brick, slip, 0.17), 0.12),
        (0.148, 0.048, clay, 0.34),
        (0.145, 0.044, lining, 0.44),
        (0.144, 0.027, lerp3(lining, soot, 0.65), 0.72),
        (0.142, 0.023, soot, 0.11),
    ];
    let mut m = rings(144, section.len(), |a, row| {
        let [x, y] = arch(a);
        let (radius, z, tint, _) = section[row];
        let notch = if (4..=10).contains(&row) { (9. * a).sin().abs().powi(50) } else { 0. };
        let tint = scale(tint, 1. - notch * 0.42 + 0.04 * (18. * a).sin());
        let bow = (x * x + y * y) * (radius / 0.2).powi(2);
        ([x * radius * 1.095, y * radius * 1.13 - 0.008, z + 0.011 - 0.058 * bow - 0.0028 * notch], tint)
    });
    m.emission = section.iter().flat_map(|row| std::iter::repeat_n(row.3, 144)).collect();

    // A concave firebox. The embers are hottest near the sill, with a
    // dark edge on the crown so the flame silhouette reads in daylight.
    let mut back = rings(72, 14, |a, row| {
        let [x, y] = arch(a);
        let rho = 1. - 0.998 * row as f32 / 13.;
        let y = y * rho;
        let heat = (0.84 - y * 0.72 - (x * rho).powi(2) * 0.48).clamp(0., 1.);
        let c = lerp3([0.19, 0.036, 0.017], [0.89, 0.24, 0.025], heat);
        ([x * 0.162 * rho, y * 0.164 - 0.008, 0.019 - 0.010 * rho * rho], c)
    });
    close_tip(&mut back, 72);
    back.emission = back.positions.iter().map(|p| (0.61 - 5.6 * p[1]).clamp(0.06, 1.58)).collect();
    m.append(&back);

    // Interleaved, swept tongues. Their thin tips curl away from each
    // other. Dye varies continuously even on hosts without postprocessing.
    for (x, z, h, w, bend, hot) in [
        (-0.100, 0.044, 0.086, 0.019, 0.016, 1.87),
        (0.092, 0.045, 0.125, 0.023, -0.019, 2.12),
        (-0.067, 0.047, 0.147, 0.026, 0.021, 2.39),
        (0.008, 0.050, 0.214, 0.039, -0.036, 2.76),
        (0.052, 0.055, 0.089, 0.021, -0.017, 3.66),
        (-0.018, 0.058, 0.133, 0.026, 0.023, 4.47),
        (-0.076, 0.057, 0.063, 0.015, 0.015, 3.34),
    ] {
        let mut flame = rings(18, 32, |a, row| {
            let t = row as f32 / 31.;
            let (s, c) = a.sin_cos();
            let width = (1.001 - t.powf(1.55)).powf(0.91) * (1. + 0.22 * (t * TAU).sin());
            // Ease out the lateral motion before closing the tip. A
            // skidding final ring can turn its end cap inside out.
            let u = ((t - 0.80) * 5.).clamp(0., 1.);
            let drift = t + 0.20 * u * u * (1. - u);
            let sweep = bend * (drift * TAU * 1.19 - 0.47).sin() * (0.66 + 0.34 * drift);
            let tone = (t * 0.84 + c.abs() * 0.21 - 0.09 * (hot - 2.)).clamp(0., 1.);
            let color = lerp3([1., 0.79, 0.061], [1., 0.265, 0.008], tone);
            ([(x + sweep + w * width * c) * 1.085, -0.109 + t * h * 1.21, z - 0.020 - s * 0.006 * width], color)
        });
        close_tip(&mut flame, 18);
        flame.emission = flame.positions.iter().map(|p| hot * (1. - 0.82 * p[1])).collect();
        m.append(&flame);
    }

    let iron = lerp3(soot, [0.078, 0.062, 0.062], 0.57);
    for x in [-0.091, -0.031, 0.031, 0.091] {
        let mut grate = rings(16, 6, |a, row| {
            let (s, c) = a.sin_cos();
            let (r, y) =
                [(0.014, -0.15), (0.016, -0.128), (0.012, -0.083), (0.011, -0.081), (0.009, -0.080), (0.001, -0.079)]
                    [row];
            let color = lerp3(iron, [0.79, 0.26, 0.05], (0.74 * s + 0.032 * row as f32).max(0.));
            ([x + c * r, y + 0.021, 0.046 - s * r], color)
        });
        close_tip(&mut grate, 16);
        m.append(&grate);
    }
    // Keep the entire inner wall ahead of the skin even on a flat host.
    // The skirt still extends well past the socket. Offset the mesh here
    // so previously saved inserts also keep the chamber free of coat color.
    for p in &mut m.positions {
        p[2] += 0.026;
    }
    m
}
