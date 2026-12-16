//! Close-range details for the nursery. All work happens once at scene load.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::EntityCommands,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
};
use foliage::scatter;
use std::f32::consts::{PI, TAU};

const FLAX: Vec3 = Vec3::new(0.53, 0.34, 0.16);
const IVORY: Vec3 = Vec3::new(0.86, 0.73, 0.51);
const JADE: Vec3 = Vec3::new(0.033, 0.24, 0.21);
const OCHRE: Vec3 = Vec3::new(0.47, 0.11, 0.046);
const THROW_PROFILE: [(f32, f32); 13] = [
    (2.781, 0.359),
    (2.802, 0.489),
    (2.81, 0.564),
    (2.822, 0.598),
    (2.853, 0.614),
    (3.01, 0.615),
    (3.125, 0.612),
    (3.28, 0.616),
    (3.39, 0.614),
    (3.419, 0.604),
    (3.432, 0.574),
    (3.446, 0.41),
    (3.44, 0.316),
];

pub(super) fn dress(
    roof: &mut EntityCommands,
    mesh: &Mesh3d,
    mat: &MeshMaterial3d<StandardMaterial>,
    shapes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    if let Some(mut thatch) = materials.get(&mat.0).cloned() {
        thatch.base_color = Color::linear_rgb(0.52, 0.62, 0.72);
        roof.insert(MeshMaterial3d(materials.add(thatch)));
    }
    let mut detail = Detail::default();
    if let Some(surface) = shapes.get(&mesh.0) {
        detail.thatch(surface);
    }
    detail.joinery();
    detail.mobile();
    detail.throw();
    let mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, detail.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, detail.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, detail.colors)
        .with_inserted_indices(Indices::U32(detail.indices));
    roof.with_child((
        Name::new("Pavilion reeds, lashings and nursery textiles"),
        Mesh3d(shapes.add(mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            perceptual_roughness: 0.89,
            double_sided: true,
            cull_mode: None,
            ..default()
        })),
        VisibilityRange { start_margin: 0.0..0.0, end_margin: 32.0..51.0, use_aabb: false },
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
    ));
}

#[derive(Default)]
struct Detail {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Detail {
    fn v(&mut self, p: Vec3, n: Vec3, color: Vec3) {
        self.positions.push(p.to_array());
        self.normals.push(n.to_array());
        self.colors.push(color.extend(1.).to_array());
    }
    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend([a, b, c, a, c, d]);
    }

    fn thatch(&mut self, surface: &Mesh) {
        let (Some(VertexAttributeValues::Float32x3(pos)), Some(VertexAttributeValues::Float32x2(uv)), Some(indices)) =
            (surface.attribute(Mesh::ATTRIBUTE_POSITION), surface.attribute(Mesh::ATTRIBUTE_UV_0), surface.indices())
        else {
            return;
        };
        let faces: Vec<_> = indices.iter().collect();
        let mut tris = faces.chunks_exact(3).map(|f| [f[0], f[1], f[2]]).peekable();
        let mut seed = 0;
        while let Some([a, b, c]) = tris.next() {
            if uv[a][1] < 1.47 || uv[b][1] < 1.47 || uv[c][1] > 0.01 {
                continue;
            }
            let d = match tris.peek() {
                Some(&[i, j, k]) if i == a && j == c => k,
                _ => c,
            };
            let [left, right, high, low] = [a, b, c, d].map(|i| Vec3::from_array(pos[i]));
            let across = (right - left).normalize();
            let n = across.cross(high - left).normalize();
            let (count, eave) = ((left.distance(right) * 46.).ceil() as u32, left.y < 3.4);
            for i in 0..count {
                seed += 7;
                let t = (i as f32 + scatter(seed)) / count as f32;
                let (foot, head) = (left.lerp(right, t), low.lerp(high, t));
                let out = (foot - head).normalize();
                let tint = FLAX.lerp(IVORY, 0.33 * scatter(seed + 1)) * (0.44 + 0.52 * scatter(seed + 2));
                let (reach, width, lift) = (
                    0.045 + scatter(seed + 3) * if eave { 0.23 } else { 0.13 },
                    0.01 + scatter(seed + 4) * 0.014,
                    0.009 + scatter(seed + 5) * 0.025,
                );
                let tip = foot + out * reach + across * (scatter(seed + 6) - 0.5) * 0.068
                    - Vec3::Y * reach * if eave { 0.84 } else { 0.29 };
                let first = self.positions.len() as u32;
                for (p, r, light) in [
                    (head.lerp(foot, 0.12) + n * 0.004, if d == c { 0.12 } else { 0.75 }, 0.51),
                    (foot + n * lift, 1., 1.),
                    (tip, 0.38, 0.74),
                ] {
                    for s in [-1.0_f32, 0., 1.] {
                        self.v(
                            p + across * (s * width * r) + n * ((1. - s.abs()) * width * 0.48),
                            (n + across * s * 0.63).normalize(),
                            tint * light * (1. - 0.28 * s.abs()),
                        );
                    }
                }
                for k in [first, first + 1, first + 3, first + 4] {
                    self.quad(k, k + 3, k + 4, k + 1);
                }
            }
        }
    }

    fn cord(&mut self, points: &[(Vec3, f32)], color: Vec3, sides: u32) {
        let mut side = (points[1].0 - points[0].0).normalize().any_orthonormal_vector();
        for (i, &(p, r)) in points.iter().enumerate() {
            let axis = (points[(i + 1).min(points.len() - 1)].0 - points[i.saturating_sub(1)].0).normalize();
            let up = axis.cross(side).normalize();
            side = up.cross(axis);
            let base = self.positions.len() as u32;
            for j in 0..sides {
                let (s, c) = (TAU * j as f32 / sides as f32).sin_cos();
                let n = side * c + up * s;
                self.v(p + n * r, n, color * (0.84 + 0.16 * scatter(j)));
                if i > 0 {
                    let (a, b) = (base + j, base + (j + 1) % sides);
                    self.quad(a - sides, b - sides, b, a);
                }
            }
        }
    }

    fn joinery(&mut self) {
        for x in [-1., 1.] {
            for z in [-1., 1.] {
                let pole: Vec<_> = (0..=12)
                    .map(|i| {
                        let t = i as f32 / 12.;
                        (
                            Vec3::new(
                                x * (4.17 - 2.03 * t),
                                3.29 + 2.46 * t - 0.29 * (PI * t).sin(),
                                z * (3.64 - 3.64 * t),
                            ),
                            0.078 + 0.013 * (7. * t).sin(),
                        )
                    })
                    .collect();
                self.cord(&pole, Vec3::new(0.19, 0.101, 0.048), 9);
                self.cord(
                    &[(pole[0].0, 0.077), (pole[0].0 - (pole[1].0 - pole[0].0).normalize() * 0.022, 0.002)],
                    FLAX,
                    9,
                );
                for h in [0.57, 2.44] {
                    let turns: Vec<_> = (0..=80)
                        .map(|j| {
                            let (s, c) = (TAU * j as f32 / 16.).sin_cos();
                            let rad = if j == 0 || j == 80 { 0.15 } else { (0.201 / c.abs().max(s.abs())).min(0.25) };
                            let y = h + 0.00215 * j as f32 + 0.009 * s;
                            (Vec3::new(x * (3.45 + 0.02 * (y - 0.21)) + rad * c, y, z * 2.84 + rad * s), 0.0185)
                        })
                        .collect();
                    self.cord(&turns, FLAX, 6);
                }
            }
        }
    }

    fn mobile(&mut self) {
        let branch = |t: f32| Vec3::new(-2.57 + t * 1.40, 2.69 - 0.064 * (PI * t).sin(), 2.85 + 0.048 * (5. * t).sin());
        let twig: Vec<_> = (0..=12).map(|i| (branch(i as f32 / 12.), 0.033 - i as f32 * 0.0009)).collect();
        self.cord(&twig, FLAX * 0.54, 7);
        for t in [0.12, 0.88] {
            let p = branch(t);
            self.cord(&[(p, 0.012), (p + Vec3::Y * 0.4, 0.012)], FLAX, 5);
        }
        for i in 0..7 {
            let top = branch(0.05 + 0.15 * i as f32);
            let bead = top - Vec3::Y * (0.15 + 0.22 * scatter(i * 9));
            self.cord(&[(top, 0.008), (bead - Vec3::Y * 0.055, 0.008)], FLAX, 5);
            self.cord(
                &[(bead + Vec3::Y * 0.038, 0.012), (bead, 0.041), (bead - Vec3::Y * 0.038, 0.012)],
                if i % 3 == 0 { OCHRE } else { JADE },
                9,
            );
            let (q, first, origin) = (
                Quat::from_rotation_y((scatter(i + 8) - 0.5) * 2.1),
                self.positions.len() as u32,
                bead - Vec3::Y * 0.036,
            );
            for j in 0..=14 {
                let ((s, c), rib) = ((1.19 * (j as f32 / 14. - 0.5)).sin_cos(), (j % 2) as f32);
                let (ray, n) = (
                    q * Vec3::new(s, -c, 0.16 + 0.045 * rib),
                    q * Vec3::new(s * 0.72 + 0.43 * (rib - 0.5), -0.13, 1.).normalize(),
                );
                self.v(origin + ray * 0.012, n, FLAX);
                self.v(origin + ray * (0.157 + rib * 0.008), n, IVORY * (0.81 + rib * 0.19));
                if j > 0 {
                    let k = first + 2 * j;
                    self.quad(k - 2, k - 1, k + 1, k);
                }
            }
        }
    }

    fn throw(&mut self) {
        let p = |i: usize, j: usize| {
            let ((x, y), u, v) = (THROW_PROFILE[i], i as f32, j as f32);
            let w = 0.007 * (0.79 * v + 0.24 * u).sin() + 0.005 * (v * 0.35).cos();
            Vec3::new(x + w * (x - 3.12) * 3., y + w, -0.15 + v * 0.014 + 0.043 * (0.35 * u).cos())
        };
        for j in 0..72 {
            let yarn = match j.min(71 - j) {
                1 | 4 | 12 | 13 => OCHRE,
                0 | 2 | 3 | 5 | 6 | 10 | 11 | 15 => IVORY,
                _ => JADE,
            } * (0.75 + 0.25 * scatter(j as u32));
            for i in 0..THROW_PROFILE.len() - 1 {
                let [a, b, c, d] = [p(i, j), p(i, j + 1), p(i + 1, j + 1), p(i + 1, j)];
                let (n, k) = ((b - a).cross(d - a).normalize(), self.positions.len() as u32);
                for pt in [a, b, c, d] {
                    self.v(pt, n, yarn);
                }
                self.quad(k, k + 1, k + 2, k + 3);
            }
            for i in [0, THROW_PROFILE.len() - 1] {
                let end = p(i, j);
                self.cord(&[(end, 0.005), (end - Vec3::Y * (0.046 + 0.034 * scatter(j as u32)), 0.002)], yarn, 4);
            }
        }
    }
}
