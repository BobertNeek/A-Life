//! Three nested meshes share all roots and silhouettes at the hand-off.
//! UV0.x packs blade width and detail tier, UV0.y identifies the organ.
//! UV1 holds the root so the wind and slope never tear a flower apart.
use super::{scatter, PATCH};
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    mesh::{Indices, PrimitiveTopology},
    prelude::{Image, Mesh, Vec3},
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use std::f32::consts::TAU;

// Detail fades to zero at 13 m and 7 m from focus. Include the half diagonal
// of the patch, the jitter of a root, and the focus update threshold.
pub(super) fn level(distance_squared: f32) -> usize {
    if distance_squared < 13.0 * 13.0 {
        2
    } else if distance_squared < 19.0 * 19.0 {
        1
    } else {
        0
    }
}

fn direction(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0., angle.sin())
}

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
    fn point(&mut self, offset: Vec3, n: Vec3, color: Vec3, anchor: f32, uv: [f32; 2]) {
        let p = self.root + offset;
        self.positions.push(p.to_array());
        self.normals.push(n.normalize().to_array());
        self.colors.push(color.extend(anchor).to_array());
        self.uv.push([uv[0] + 4. * self.tier as f32, uv[1]]);
        self.roots.push([self.root.x, self.root.z]);
    }

    fn start(&self) -> u16 {
        u16::try_from(self.positions.len()).expect("meadow patch vertex budget")
    }

    fn blade(&mut self, seed: u32, angle: f32, vigor: f32) {
        let outward = direction(angle);
        let across = Vec3::Y.cross(outward);
        let short = self.tier == 1;
        let height =
            (0.14 + vigor * 0.19) * (0.59 + 0.55 * scatter(seed)) * if short { 0.64 } else { 1. };
        let width = (0.007 + 0.009 * scatter(seed + 1)) * if short { 0.83 } else { 1. };
        let reach = height * (0.28 + 0.62 * scatter(seed + 2));
        let curl = 0.09 + 0.28 * scatter(seed + 3);
        let base = outward * (0.013 + 0.039 * scatter(seed + 4));
        let twist = scatter(seed + 5) - 0.5;
        let dye = Vec3::new(
            0.09 + 0.13 * vigor,
            0.22 + 0.20 * vigor,
            0.029 + 0.041 * vigor,
        ) * (0.75 + 0.48 * scatter(seed + 6));
        let steps = if self.tier == 2 { 3 } else { 2 };
        let first = self.start();
        for j in 0..=steps {
            let t = j as f32 / steps as f32;
            let center = base
                + Vec3::Y * (height * t * (1.0 - curl * t * t))
                + outward * (reach * t * (0.32 + 0.68 * t))
                + across * (twist * height * 0.48 * t * t);
            let edge = (across + outward * (twist * t * 1.38)).normalize();
            let normal = Vec3::Y * (0.35 + 0.93 * t) - outward * (0.85 - curl * t * t);
            if j == steps {
                self.point(center, normal, dye, 1., [0., 1.]);
            } else {
                for side in [-1., 1.] {
                    self.point(
                        center + edge * (side * width * (1. - 0.70 * t)),
                        normal + edge * (0.56 * side),
                        dye,
                        t * t,
                        [side, t],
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
            let n = direction(TAU * i as f32 / 3.);
            for t in [0., 1.] {
                self.point(
                    tip * t + n * radius,
                    n + Vec3::Y * 0.47,
                    Vec3::new(0.09, 0.22, 0.03),
                    anchor * t,
                    [0., -5.],
                );
            }
            let a = first + 2 * i;
            let b = first + 2 * ((i + 1) % 3);
            self.indices.extend([a, b, a + 1, b, b + 1, a + 1]);
        }
    }

    // A shallow folded leaflet. The central notch and two rounded lobes
    // remain visible in silhouette without an alpha-tested cutout.
    fn clover(&mut self, seed: u32, turn: f32) {
        let hub = Vec3::Y * (0.105 + 0.055 * scatter(seed)) + direction(turn) * 0.042;
        self.stem(hub, 0.0025, 0.27);
        let green = Vec3::new(0.058, 0.235, 0.047) * (0.74 + 0.53 * scatter(seed + 1));
        for i in 0..3 {
            let along = direction(turn + TAU * i as f32 / 3.);
            let side = Vec3::Y.cross(along);
            let size = 0.060 + 0.028 * scatter(seed + i + 2);
            let lift = 0.13 + 0.31 * scatter(seed + i + 5);
            let k = self.start();
            for (x, z) in [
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
            ] {
                let edge = (x as f32).abs();
                let h = z * lift + 0.4 * edge - 0.23 * z * z;
                self.point(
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
        let tilt = direction(turn);
        let hub = Vec3::Y * (0.26 + 0.17 * scatter(seed)) + tilt * 0.075;
        self.stem(hub, 0.004, 1.);
        let size = 0.043 + 0.038 * scatter(seed + 1);
        for i in 0..petals {
            let along = direction(turn + TAU * i as f32 / petals as f32);
            let side = Vec3::Y.cross(along);
            let lift = 0.35 + 0.29 * tilt.dot(along);
            let length = size * (0.86 + 0.24 * scatter(seed + i as u32 + 2));
            let k = self.start();
            for (x, z) in [
                (0., 0.),
                (-0.91, 0.51),
                (0.91, 0.51),
                (-1., 0.82),
                (1., 0.82),
                (-0.56, 1.),
                (0.56, 1.),
            ] {
                let h = z * lift - 0.21 * z * z + 0.06 * x * x;
                self.point(
                    hub + (along * z + side * (0.32 * x) + Vec3::Y * h) * length,
                    Vec3::Y + along * (0.42 * z - lift) - side * (x * 0.34),
                    dye * (0.62 + 0.46 * z),
                    1.,
                    [x, z - 4.],
                );
            }
            self.indices
                .extend([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6].map(|i| k + i));
        }
        let k = self.start();
        let pollen = Vec3::new(0.98, 0.43, 0.045);
        self.point(
            hub + Vec3::Y * (0.26 * size),
            Vec3::Y,
            pollen,
            1.,
            [0., -6.],
        );
        for i in 0..7 {
            let n = direction(TAU * i as f32 / 7.);
            self.point(
                hub + (n * 0.29 + Vec3::Y * 0.11) * size,
                Vec3::Y + n,
                pollen * 0.64,
                1.,
                [0., -6.],
            );
            self.indices.extend([k, k + 1 + i, k + 1 + (i + 1) % 7]);
        }
    }

    fn grow(&mut self, tier: usize) {
        self.tier = tier;
        for i in 0..256 {
            let seed = i * 128;
            let turn = scatter(i * 11 + 4) * TAU;
            let vigor = scatter(i + 613);
            self.root = Vec3::new(
                ((i % 16) as f32 + scatter(i * 13)) * PATCH / 16. - PATCH * 0.5,
                0.,
                ((i / 16) as f32 + scatter(i * 7 + 19)) * PATCH / 16. - PATCH * 0.5,
            );
            if tier == 1 {
                // A shorter understory grows between the taller clumps.
                self.root += direction(turn) * (0.12 + 0.15 * scatter(seed + 61));
            }
            let count = [3, 2, 4][tier];
            for j in 0..count {
                self.blade(
                    seed + j * 8,
                    turn + 2.399_963 * (j + 3 * tier as u32) as f32,
                    vigor,
                );
            }
            if tier == 1 && scatter(i + 2104) < 0.12 {
                self.clover(seed + 40, turn);
            }
            if tier == 0 && scatter(i + 813) < 0.024 {
                // Clusters share a flower colour, with different heights and tilt.
                let dye = match i % 5 {
                    0 => Vec3::new(1., 0.57, 0.03),
                    1 => Vec3::new(0.43, 0.16, 0.94),
                    2 => Vec3::new(0.95, 0.085, 0.02),
                    3 => Vec3::new(0.18, 0.31, 0.92),
                    _ => Vec3::new(0.98, 0.89, 0.67),
                };
                let center = self.root;
                for j in 0..(2 + i % 2) {
                    self.root = center + direction(turn + 2.4 * j as f32) * 0.146;
                    self.bloom(
                        seed + 68 + j * 14,
                        turn + 1.7 * j as f32,
                        dye,
                        if i % 2 == 0 { 5 } else { 8 },
                    );
                }
            }
        }
    }
}

pub(super) fn mesh(level: usize) -> Mesh {
    let mut patch = Patch::default();
    for tier in 0..=level {
        patch.grow(tier);
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, patch.positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, patch.normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, patch.colors)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, patch.uv)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, patch.roots)
    .with_inserted_indices(Indices::U16(patch.indices))
}

// Once per island, bake soft ambient contact from the same low vertices
// used by the three meshes. The channels fade with their respective tiers.
// The margin beyond the last cell keeps the linear filter off the edge.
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
            let u = x * scale + (N as f32 - 1.) * 0.5;
            let v = z * scale + (N as f32 - 1.) * 0.5;
            let radius = (0.078 + 0.29 * y) * scale;
            let power = 44. / (1. + 13. * y);
            let left = (u - radius).ceil().max(0.) as i32;
            let top = (v - radius).ceil().max(0.) as i32;
            for row in top..=(v + radius).min((N - 1) as f32) as i32 {
                for col in left..=(u + radius).min((N - 1) as f32) as i32 {
                    let dx = (col as f32 - u) / radius;
                    let dz = (row as f32 - v) / radius;
                    let weight = (1. - dx * dx - dz * dz).max(0.);
                    let dst = &mut pixels[((row * N + col) * 4) as usize + tier];
                    *dst = dst.saturating_add((weight * weight * power).round() as u8);
                }
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: N as u32,
            height: N as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

#[test]
fn meadow_tiers_keep_whole_plants_inside_the_patch_bounds() {
    let mut patch = Patch::default();
    for tier in 0..=2 {
        let first = patch.start();
        let index = patch.indices.len();
        patch.grow(tier);
        let count = patch.positions.len();
        assert_eq!(mesh(tier).count_vertices(), count);
        assert!(count <= [5400, 9600, 17000][tier]);
        for face in patch.indices[index..].chunks_exact(3) {
            assert!(face.iter().all(|&v| v >= first && usize::from(v) < count));
            let point = |i: usize| Vec3::from_array(patch.positions[usize::from(face[i])]);
            let area = (point(1) - point(0)).cross(point(2) - point(0));
            assert!(area.length_squared() > 1e-16);
            for &vertex in face {
                let v = usize::from(vertex);
                assert_eq!(patch.roots[v], patch.roots[usize::from(face[0])]);
                assert_eq!(((patch.uv[v][0] + 2.) / 4.).floor() as usize, tier);
                assert!(Vec3::from_array(patch.normals[v]).is_normalized());
            }
        }
    }
    for [x, _, z] in patch.positions {
        assert!(x.abs().max(z.abs()) < 4.5);
    }
}

#[test]
fn meadow_view_culling_encloses_plants_at_full_sway() {
    let mut patch = Patch::default();
    for tier in 0..3 {
        patch.grow(tier);
    }
    // Bound the displacement in island_foliage.wgsl independently of
    // view direction, quarter turn, growth, gust phase and flower colour.
    let max_growth = 1.09 + 0.33;
    let max_wind = 0.93 * 0.32 * 0.88 * max_growth * 1_f32.hypot(0.54);
    for (i, &[x, y, z]) in patch.positions.iter().enumerate() {
        let [rx, rz] = patch.roots[i];
        let flower = patch.uv[i][1] < -2.5;
        let spread = if flower { 1.02 + 0.12 + 0.36 } else { 1. };
        let horizontal = (x - rx).hypot(z - rz) * spread + 0.018 + max_wind;
        let centre = 0.32 + 0.026;
        let vertical = ((y + 0.011) * max_growth - centre).max(centre);
        assert!(horizontal.hypot(vertical) < 1.10);
    }
}

#[test]
fn contact_map_shades_planted_roots_and_leaves_open_ground() {
    let map = root_map();
    let pixels = map.data.as_ref().unwrap();
    let mut patch = Patch::default();
    for tier in 0..3 {
        let start = patch.roots.len();
        patch.grow(tier);
        let filled = pixels.chunks_exact(4).filter(|p| p[tier] > 0).count();
        assert!(filled > 1000 && filled < pixels.len() / 8);
        for v in start..patch.positions.len() {
            if patch.positions[v][1] == 0. {
                let [x, z] = patch.roots[v];
                let at = |f: f32| ((f / (PATCH + 1.) + 0.5) * map.width() as f32) as usize;
                let offset = 4 * (at(z) * map.width() as usize + at(x));
                assert!(pixels[offset + tier] > 0);
            }
        }
    }
}
