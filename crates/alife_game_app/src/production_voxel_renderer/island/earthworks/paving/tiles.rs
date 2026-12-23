//! Periodic pigment and height fields in linear light. Bake just once per
//! selected finish and filter both the colour and normal through the mip chain.
use super::*;
use crate::production_voxel_renderer::terrain_water::image_with_mips;

const N: i32 = 256;

fn seed(x: i32, y: i32, n: i32) -> f32 {
    let key = (x.rem_euclid(n) + n * y.rem_euclid(n)) as u32;
    let a = key.wrapping_add(0x761b29ad).wrapping_mul(0x7feb352d);
    let a = (a ^ (a >> 15)).wrapping_mul(0x846ca68b);
    ((a ^ (a >> 16)) >> 8) as f32 / 16_777_216.
}

fn noise(uv: Vec2, n: i32) -> f32 {
    let p = uv * n as f32;
    let c = p.floor().as_ivec2();
    let f = p - p.floor();
    let s = f * f * (Vec2::splat(3.) - 2. * f);
    let h = |x, y| seed(c.x + x, c.y + y, n);
    (h(0, 0) * (1. - s.x) + h(1, 0) * s.x) * (1. - s.y) + (h(0, 1) * (1. - s.x) + h(1, 1) * s.x) * s.y
}

fn ease(a: f32, b: f32, d: f32) -> f32 {
    let t = ((d - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn brick(uv: Vec2, chip: f32) -> (Vec3, f32) {
    // One course runs across the ends of the next, alternating every
    // second diagonal. Each pair of squares belongs to one fired brick.
    let p = uv * 16.;
    let cell = p.floor().as_ivec2();
    let k = (cell.x + cell.y).rem_euclid(4);
    let anchor = cell - if k < 2 { IVec2::new(k, 0) } else { IVec2::new(0, k - 2) };
    let clay = seed(anchor.x, anchor.y, 16);
    let q = p - anchor.as_vec2();
    let q = if k < 2 { q } else { q.yx() };
    let r = (q - Vec2::new(1., 0.5)).abs() - Vec2::new(0.87, 0.37);
    let gap = 0.13 - (r.max(Vec2::ZERO).length() + r.max_element().min(0.)) + chip * 0.026;
    let edge = ease(0.017, 0.079, gap);
    let crown = ease(0.031, 0.14, gap);
    let oxide = Vec3::new(0.215, 0.052, 0.024).lerp(Vec3::new(0.53, 0.192, 0.067), clay);
    let face = oxide * (0.95 + 0.27 * (edge - crown));
    let color = Vec3::new(0.073, 0.037, 0.022).lerp(face, edge);
    (color, (0.009 + 0.004 * clay) * crown + 0.004 * gap.max(0.))
}

fn stone(uv: Vec2, chip: f32) -> (Vec3, f32) {
    let p = uv * 9.;
    let home = p.floor().as_ivec2();
    let (mut near, mut next, mut tint) = (f32::MAX, f32::MAX, 0.);
    for j in -1..=1 {
        for i in -1..=1 {
            let c = home + IVec2::new(i, j);
            let offset = Vec2::new(seed(c.x, c.y, 9), seed(c.x - 3, c.y + 4, 9)) * 0.68 + Vec2::splat(0.16);
            let d = (p - c.as_vec2() - offset).length_squared();
            if d < near {
                next = near;
                near = d;
                tint = seed(c.x + 2, c.y - 2, 9);
            } else {
                next = next.min(d);
            }
        }
    }
    let dist = next.sqrt() - near.sqrt() + 0.03 * chip;
    let face = ease(0.021, 0.10, dist);
    let bevel = ease(0.038, 0.18, dist);
    let slate = Vec3::new(0.117, 0.136, 0.145).lerp(Vec3::new(0.413, 0.356, 0.259), tint);
    let seam = Vec3::new(0.054, 0.052, 0.034);
    (seam.lerp(slate, face) * (1. + 0.32 * (face - bevel)), (0.014 + 0.005 * tint) * bevel)
}

fn sample(index: usize, x: i32, y: i32) -> (Vec3, f32) {
    let uv = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / N as f32;
    let grit = seed(x, y, N) - 0.5;
    let chip = noise(uv, 73) - 0.5;
    let patina = noise(uv, 13) - 0.5;
    let age = noise(uv, 5) - 0.5;
    let (rgb, h) = match index {
        0 => brick(uv, chip + grit),
        1 => stone(uv, chip + grit),
        2 => {
            let ridge = ((uv.y * 15. + uv.x * 3. + 0.91 * age + 0.17 * patina) * std::f32::consts::TAU).sin();
            let pebble = ease(0.29, 0.46, chip + grit * 0.31);
            let quartz = Vec3::new(0.50, 0.312, 0.135) * (1. + 0.12 * ridge + 0.23 * chip);
            (quartz.lerp(Vec3::new(0.225, 0.131, 0.064), pebble), 0.006 * ridge + 0.006 * pebble)
        }
        _ => {
            let blade = noise(Vec2::new(uv.x * 3. + uv.y, uv.y), 42);
            let straw = ease(0.57, 0.86, blade + patina * 0.34);
            let leaf = Vec3::new(0.055, 0.103, 0.024).lerp(Vec3::new(0.237, 0.299, 0.064), 0.5 + patina + 0.2 * age);
            (
                leaf.lerp(Vec3::new(0.37, 0.314, 0.081), straw * 0.68) * (0.62 + blade * 0.76),
                0.017 * blade + 0.011 * patina,
            )
        }
    };
    (
        rgb * (1. + 0.24 * grit + 0.34 * chip + 0.31 * patina + 0.24 * age),
        h + 0.003 * grit + 0.007 * chip + 0.008 * patina,
    )
}

pub(super) fn fire(index: usize) -> (Image, Image) {
    let mut pigment = Vec::with_capacity((N * N) as usize);
    let mut height = Vec::with_capacity(pigment.capacity());
    for y in 0..N {
        for x in 0..N {
            let (color, h) = sample(index, x, y);
            pigment.push(color.extend(1.).to_array());
            height.push(h);
        }
    }
    let h = |x: i32, y: i32| height[(x.rem_euclid(N) + y.rem_euclid(N) * N) as usize];
    let mut relief = Vec::with_capacity(height.len());
    for y in 0..N {
        for x in 0..N {
            let n = Vec3::new(h(x - 1, y) - h(x + 1, y), h(x, y - 1) - h(x, y + 1), 2. * REPEAT / N as f32);
            relief.push(n.normalize().extend(1.).to_array());
        }
    }
    (image_with_mips(N as u32, pigment, false, true), image_with_mips(N as u32, relief, true, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seams_match_for_all_four_finishes_and_midtones_vary() {
        for index in 0..4 {
            let mut low = 1f32;
            let mut high = 0f32;
            for x in 0..N {
                let (a, h) = sample(index, x, 38);
                for (u, v) in [(x + N, 38), (x, 38 + N)] {
                    let (b, j) = sample(index, u, v);
                    assert!(a.distance(b) < 0.001 && (h - j).abs() < 0.0001);
                }
                low = low.min(a.y);
                high = high.max(a.y);
            }
            assert!(high - low > 0.1);
        }
    }
}
