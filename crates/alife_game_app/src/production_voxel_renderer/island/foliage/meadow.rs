//! Three nested meshes share all roots and silhouettes at the hand-off.
use super::{scatter, PATCH};
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    mesh::{Indices, PrimitiveTopology},
    prelude::{Image, Mesh, Vec3},
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use std::f32::consts::TAU;

pub(super) fn level(d2: f32) -> usize {
    if d2 < 169.0 {
        2
    } else if d2 < 361.0 {
        1
    } else {
        0
    }
}
fn dir(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0., a.sin())
}

const CLOVER_PTS: [(f32, f32); 11] = [
    (0., 0.50),
    (0., 0.),
    (-0.34, 0.40),
    (-0.41, 0.75),
    (-0.26, 1.),
    (-0.11, 1.),
    (0., 0.90),
    (0.11, 1.),
    (0.26, 1.),
    (0.41, 0.75),
    (0.34, 0.40),
];
const PETAL_PTS: [(f32, f32); 7] =
    [(0., 0.), (-0.91, 0.51), (0.91, 0.51), (-1., 0.82), (1., 0.82), (-0.56, 1.), (0.56, 1.)];
const BLOOM_DYES: [Vec3; 5] = [
    Vec3::new(1., 0.57, 0.03),
    Vec3::new(0.43, 0.16, 0.94),
    Vec3::new(0.95, 0.085, 0.02),
    Vec3::new(0.18, 0.31, 0.92),
    Vec3::new(0.98, 0.89, 0.67),
];

#[derive(Default)]
struct Patch {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    roots: Vec<[f32; 2]>,
    indices: Vec<u16>,
    root: Vec3,
    tier: usize,
}

impl Patch {
    fn pt(&mut self, off: Vec3, n: Vec3, col: Vec3, anchor: f32, uv: [f32; 2]) {
        self.positions.push((self.root + off).to_array());
        self.normals.push(n.normalize().to_array());
        self.colors.push(col.extend(anchor).to_array());
        self.uv.push([uv[0] + 4. * self.tier as f32, uv[1]]);
        self.roots.push([self.root.x, self.root.z]);
    }
    fn start(&self) -> u16 {
        u16::try_from(self.positions.len()).expect("meadow patch vertex budget")
    }

    fn blade(&mut self, seed: u32, angle: f32, vigor: f32) {
        let (out, short) = (dir(angle), self.tier == 1);
        let across = Vec3::Y.cross(out);
        let height = (0.14 + vigor * 0.19) * (0.59 + 0.55 * scatter(seed)) * if short { 0.64 } else { 1. };
        let width = (0.007 + 0.009 * scatter(seed + 1)) * if short { 0.83 } else { 1. };
        let (reach, curl, base, twist) = (
            height * (0.28 + 0.62 * scatter(seed + 2)),
            0.09 + 0.28 * scatter(seed + 3),
            out * (0.013 + 0.039 * scatter(seed + 4)),
            scatter(seed + 5) - 0.5,
        );
        let dye = Vec3::new(0.09 + 0.13 * vigor, 0.22 + 0.20 * vigor, 0.029 + 0.041 * vigor)
            * (0.75 + 0.48 * scatter(seed + 6));
        let (steps, first) = (if self.tier == 2 { 3 } else { 2 }, self.start());
        for j in 0..=steps {
            let t = j as f32 / steps as f32;
            let center = base
                + Vec3::Y * (height * t * (1.0 - curl * t * t))
                + out * (reach * t * (0.32 + 0.68 * t))
                + across * (twist * height * 0.48 * t * t);
            let edge = (across + out * (twist * t * 1.38)).normalize();
            let norm = Vec3::Y * (0.35 + 0.93 * t) - out * (0.85 - curl * t * t);
            if j == steps {
                self.pt(center, norm, dye, 1., [0., 1.]);
            } else {
                for s in [-1., 1.] {
                    self.pt(
                        center + edge * (s * width * (1. - 0.70 * t)),
                        norm + edge * (0.56 * s),
                        dye,
                        t * t,
                        [s, t],
                    );
                }
                let k = first + 2 * j;
                self.indices.extend([k, k + 1, k + 2]);
                if j + 1 < steps {
                    self.indices.extend([k + 1, k + 3, k + 2]);
                }
            }
        }
    }

    fn stem(&mut self, tip: Vec3, radius: f32, anchor: f32) {
        let first = self.start();
        for i in 0..3 {
            let n = dir(TAU * i as f32 / 3.);
            for t in [0., 1.] {
                self.pt(tip * t + n * radius, n + Vec3::Y * 0.47, Vec3::new(0.09, 0.22, 0.03), anchor * t, [0., -5.]);
            }
            let (a, b) = (first + 2 * i, first + 2 * ((i + 1) % 3));
            self.indices.extend([a, b, a + 1, b, b + 1, a + 1]);
        }
    }

    fn clover(&mut self, seed: u32, turn: f32) {
        let hub = Vec3::Y * (0.105 + 0.055 * scatter(seed)) + dir(turn) * 0.042;
        self.stem(hub, 0.0025, 0.27);
        let green = Vec3::new(0.058, 0.235, 0.047) * (0.74 + 0.53 * scatter(seed + 1));
        for i in 0..3 {
            let along = dir(turn + TAU * i as f32 / 3.);
            let side = Vec3::Y.cross(along);
            let (size, lift, k) =
                (0.060 + 0.028 * scatter(seed + i + 2), 0.13 + 0.31 * scatter(seed + i + 5), self.start());
            for (x, z) in CLOVER_PTS {
                let h = z * lift + 0.4 * x.abs() - 0.23 * z * z;
                self.pt(
                    hub + (along * z + side * x + Vec3::Y * h) * size,
                    Vec3::Y + along * (0.46 * z - lift) - side * x,
                    green,
                    0.27 + z * 0.045,
                    [2.42 * x, z - 2.],
                );
            }
            for j in 1..=10 {
                self.indices.extend([k, k + j, k + 1 + j % 10]);
            }
        }
    }

    fn bloom(&mut self, seed: u32, turn: f32, dye: Vec3, petals: u16) {
        let tilt = dir(turn);
        let hub = Vec3::Y * (0.26 + 0.17 * scatter(seed)) + tilt * 0.075;
        self.stem(hub, 0.004, 1.);
        let size = 0.043 + 0.038 * scatter(seed + 1);
        for i in 0..petals {
            let along = dir(turn + TAU * i as f32 / petals as f32);
            let side = Vec3::Y.cross(along);
            let (lift, len, k) =
                (0.35 + 0.29 * tilt.dot(along), size * (0.86 + 0.24 * scatter(seed + i as u32 + 2)), self.start());
            for (x, z) in PETAL_PTS {
                let h = z * lift - 0.21 * z * z + 0.06 * x * x;
                self.pt(
                    hub + (along * z + side * (0.32 * x) + Vec3::Y * h) * len,
                    Vec3::Y + along * (0.42 * z - lift) - side * (x * 0.34),
                    dye * (0.62 + 0.46 * z),
                    1.,
                    [x, z - 4.],
                );
            }
            self.indices.extend([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6].map(|o| k + o));
        }
        let (k, pollen) = (self.start(), Vec3::new(0.98, 0.43, 0.045));
        self.pt(hub + Vec3::Y * (0.26 * size), Vec3::Y, pollen, 1., [0., -6.]);
        for i in 0..7 {
            let n = dir(TAU * i as f32 / 7.);
            self.pt(hub + (n * 0.29 + Vec3::Y * 0.11) * size, Vec3::Y + n, pollen * 0.64, 1., [0., -6.]);
            self.indices.extend([k, k + 1 + i, k + 1 + (i + 1) % 7]);
        }
    }

    fn grow(&mut self, tier: usize) {
        self.tier = tier;
        for i in 0..256 {
            let (seed, turn, vigor) = (i * 128, scatter(i * 11 + 4) * TAU, scatter(i + 613));
            self.root = Vec3::new(
                ((i % 16) as f32 + scatter(i * 13)) * PATCH / 16. - PATCH * 0.5,
                0.,
                ((i / 16) as f32 + scatter(i * 7 + 19)) * PATCH / 16. - PATCH * 0.5,
            );
            if tier == 1 {
                self.root += dir(turn) * (0.12 + 0.15 * scatter(seed + 61));
            }
            for j in 0..[3, 2, 4][tier] {
                self.blade(seed + j * 8, turn + 2.399_963 * (j + 3 * tier as u32) as f32, vigor);
            }
            if tier == 1 && scatter(i + 2104) < 0.12 {
                self.clover(seed + 40, turn);
            }
            if tier == 0 && scatter(i + 813) < 0.024 {
                let (dye, center) = (BLOOM_DYES[(i % 5) as usize], self.root);
                for j in 0..(2 + i % 2) {
                    self.root = center + dir(turn + 2.4 * j as f32) * 0.146;
                    self.bloom(seed + 68 + j * 14, turn + 1.7 * j as f32, dye, if i % 2 == 0 { 5 } else { 8 });
                }
            }
        }
    }
}

pub(super) fn mesh(level: usize) -> Mesh {
    let mut p = Patch::default();
    for tier in 0..=level {
        p.grow(tier);
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, p.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, p.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, p.colors)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, p.uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, p.roots)
        .with_inserted_indices(Indices::U16(p.indices))
}

pub(super) fn root_map() -> Image {
    const N: i32 = 512;
    let scale = N as f32 / (PATCH + 1.);
    let mut pixels = vec![0_u8; (N * N * 4) as usize];
    let mut patch = Patch::default();
    for tier in 0..3 {
        let first = patch.positions.len();
        patch.grow(tier);
        for &[x, y, z] in &patch.positions[first..] {
            if y > 0.18 {
                continue;
            }
            let (u, v, rad, pwr) = (
                x * scale + (N as f32 - 1.) * 0.5,
                z * scale + (N as f32 - 1.) * 0.5,
                (0.078 + 0.29 * y) * scale,
                44. / (1. + 13. * y),
            );
            for row in (v - rad).ceil().max(0.) as i32..=(v + rad).min((N - 1) as f32) as i32 {
                for col in (u - rad).ceil().max(0.) as i32..=(u + rad).min((N - 1) as f32) as i32 {
                    let (dx, dz) = ((col as f32 - u) / rad, (row as f32 - v) / rad);
                    let w = (1. - dx * dx - dz * dz).max(0.);
                    let dst = &mut pixels[((row * N + col) * 4) as usize + tier];
                    *dst = dst.saturating_add((w * w * pwr).round() as u8);
                }
            }
        }
    }
    let mut img = Image::new(
        Extent3d { width: N as u32, height: N as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::linear();
    img
}

#[test]
fn meadow_tiers_sway_bounds_and_contact_map_stay_consistent() {
    let mut patch = Patch::default();
    let map = root_map();
    let pixels = map.data.as_ref().unwrap();
    for tier in 0..=2 {
        let (first, idx0) = (patch.start(), patch.indices.len());
        patch.grow(tier);
        let count = patch.positions.len();
        assert!(mesh(tier).count_vertices() == count && count <= [5400, 9600, 17000][tier]);
        for f in patch.indices[idx0..].as_chunks::<3>().0 {
            assert!(f.iter().all(|&v| v >= first && usize::from(v) < count));
            let pt = |i: usize| Vec3::from_array(patch.positions[usize::from(f[i])]);
            assert!((pt(1) - pt(0)).cross(pt(2) - pt(0)).length_squared() > 1e-16);
            for &v in f {
                let vi = usize::from(v);
                assert!(
                    patch.roots[vi] == patch.roots[usize::from(f[0])]
                        && ((patch.uv[vi][0] + 2.) / 4.).floor() as usize == tier
                        && Vec3::from_array(patch.normals[vi]).is_normalized()
                );
            }
        }
        let filled = pixels.as_chunks::<4>().0.iter().filter(|p| p[tier] > 0).count();
        assert!(filled > 1000 && filled < pixels.len() / 8);
        for v in usize::from(first)..count {
            if patch.positions[v][1] == 0. {
                let [x, z] = patch.roots[v];
                let at = |f: f32| ((f / (PATCH + 1.) + 0.5) * map.width() as f32) as usize;
                assert!(pixels[4 * (at(z) * map.width() as usize + at(x)) + tier] > 0);
            }
        }
    }
    let (max_g, max_w) = (1.42_f32, 0.93 * 0.32 * 0.88 * 1.42 * 1_f32.hypot(0.54));
    for (i, &[x, y, z]) in patch.positions.iter().enumerate() {
        assert!(x.abs().max(z.abs()) < 4.5);
        let [rx, rz] = patch.roots[i];
        let spread = if patch.uv[i][1] < -2.5 { 1.5 } else { 1. };
        assert!(
            ((x - rx).hypot(z - rz) * spread + 0.018 + max_w).hypot(((y + 0.011) * max_g - 0.346).max(0.346)) < 1.10
        );
    }
}
