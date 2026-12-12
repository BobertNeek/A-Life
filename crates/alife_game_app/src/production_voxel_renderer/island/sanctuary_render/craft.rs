//! Close-range details for the nursery. All work happens once at scene load.
//! The roof, posts and benches share the local frame in build_sanctuary_props.py.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::EntityCommands,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
};
use foliage::scatter;
use std::f32::consts::{PI, TAU};

pub(super) fn dress(
    roof: &mut EntityCommands,
    mesh: &Mesh3d,
    material: &MeshMaterial3d<StandardMaterial>,
    shapes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    if let Some(mut thatch) = materials.get(&material.0).cloned() {
        // Weathered straw stays a little darker in the gaps between the bundles.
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
    detail.firewood();
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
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
        VisibilityRange {
            start_margin: 0.0..0.0,
            end_margin: 32.0..51.0,
            use_aabb: false,
        },
        // The underlying structure already casts its silhouette into shadow maps.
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

const FLAX: Vec3 = Vec3::new(0.53, 0.34, 0.16);
const IVORY: Vec3 = Vec3::new(0.86, 0.73, 0.51);
const JADE: Vec3 = Vec3::new(0.033, 0.24, 0.21);
const OCHRE: Vec3 = Vec3::new(0.47, 0.11, 0.046);

impl Detail {
    fn vertex(&mut self, p: Vec3, n: Vec3, color: Vec3) {
        self.positions.push(p.to_array());
        self.normals.push(n.to_array());
        self.colors.push(color.extend(1.).to_array());
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend([a, b, c, a, c, d]);
    }

    // Fit the two exposed ends of build_sanctuary_props.hearth's Cinder tubes.
    // The bark burns away toward the crossing, revealing the emissive mesh below.
    fn firewood(&mut self) {
        let center = COALS + Vec3::new(0., 0.03, -0.02);
        for (angle, reach, radius, seed) in
            [(PI - 0.72, 0.57, 0.14, 387_u32), (0.48, 0.58, 0.12, 912)]
        {
            let axis = Vec3::new(angle.cos(), 0., angle.sin());
            let side = axis.cross(Vec3::Y);
            let tilt = Vec3::Y * 0.16 + side * (0.21 * axis.x);
            let face = (axis + tilt).normalize();
            // The front stones reach almost to the centreline of the GLB logs.
            // Rest the ends on their shoulders and keep the burned crossing fixed.
            let rise = if axis.x < 0. { 0.045 } else { 0.055 };
            let bow = if axis.x < 0. { 0.032 } else { 0. };
            let end = center + axis * (reach + 0.053) + Vec3::Y * rise;
            let pith = end + side * 0.009 - Vec3::Y * 0.006;
            let soot = Vec3::new(0.019, 0.014, 0.012);
            let bark = Vec3::new(0.115, 0.048, 0.021);
            let ash = Vec3::new(0.27, 0.233, 0.19);
            let wood = Vec3::new(0.32, 0.143, 0.055);
            const SIDES: u32 = 40;
            // Walk out along the bark, turn over the bevel and work inward
            // through the growth rings. Shared spokes keep the cut edge closed.
            for row in 0..=26_u32 {
                let base = self.positions.len() as u32;
                for j in 0..SIDES {
                    let grain = scatter(seed + j);
                    let chip = scatter(seed + 71 * row + j);
                    let theta = TAU * (j as f32 + 0.38 * grain) / SIDES as f32;
                    let (s, c) = theta.sin_cos();
                    let ray = Vec3::Y * c + side * s;
                    let tangent = side * c - Vec3::Y * s;
                    let ridge = 0.042 * (3. * theta + angle).sin() + 0.085 * grain;
                    if row <= 12 {
                        let t = row as f32 / 12.;
                        let burn = (1.35 - 2.3 * t + 0.48 * (chip - 0.5)).clamp(0., 1.);
                        let r = radius * (1.04 + ridge + 0.06 * chip - 0.29 * burn);
                        let along = (reach + 0.053 - r * ray.dot(tilt)) * t;
                        let drift = 0.024 * (chip - 0.5) * (PI * t).sin();
                        let lift = rise * t + bow * (PI * t).sin();
                        let p = center + axis * (along + drift) + ray * r + Vec3::Y * lift;
                        let n = (ray + tangent * (grain - 0.5) + axis * (chip - 0.5) * 0.38)
                            .normalize();
                        let flake = (chip - 0.64).max(0.) * c.max(0.) * (1. - t);
                        let color = bark.lerp(soot, burn).lerp(ash, flake);
                        self.vertex(p, n, color * (0.28 + grain * 0.72) * (0.7 + chip * 0.5));
                    } else {
                        let f = (27 - row) as f32 / 14.;
                        let rim = ray * radius * (0.95 + ridge);
                        let edge = end + rim - axis * rim.dot(tilt);
                        let p = pith.lerp(edge, f) + face * (0.005 + 0.002 * chip);
                        let split = matches!(j, 3 | 19 | 32) && f > 0.16 + 0.6 * grain;
                        let ring = if row % 2 == 0 { 0.67 } else { 1. };
                        let charred = (4. * f - 3. + 0.22 * grain).clamp(0., 1.);
                        let color = if split {
                            soot
                        } else {
                            wood.lerp(soot, charred) * ring
                        };
                        self.vertex(p, face, color * (0.64 + 0.36 * chip));
                    }
                    if row > 0 {
                        let a = base + j;
                        let b = base + (j + 1) % SIDES;
                        self.quad(a - SIDES, b - SIDES, b, a);
                    }
                }
            }
            let tip = self.positions.len() as u32;
            self.vertex(pith + face * 0.005, face, wood * 0.35);
            for j in 0..SIDES {
                let base = tip - SIDES;
                self.indices.extend([base + j, base + (j + 1) % SIDES, tip]);
            }
        }
    }

    // In the authored UVs each straw course runs from V=0 at its head to
    // V=1.48 at the cut. Sample the actual faces so the fibres follow each
    // scallop. The last course at either hip converges to a single apex.
    fn thatch(&mut self, surface: &Mesh) {
        let (
            Some(VertexAttributeValues::Float32x3(pos)),
            Some(VertexAttributeValues::Float32x2(uv)),
            Some(indices),
        ) = (
            surface.attribute(Mesh::ATTRIBUTE_POSITION),
            surface.attribute(Mesh::ATTRIBUTE_UV_0),
            surface.indices(),
        )
        else {
            return;
        };
        let faces: Vec<_> = indices.iter().collect();
        let mut triangles = faces.chunks_exact(3).map(|f| [f[0], f[1], f[2]]).peekable();
        let mut seed = 0;
        while let Some([a, b, c]) = triangles.next() {
            if uv[a][1] < 1.47 || uv[b][1] < 1.47 || uv[c][1] > 0.01 {
                continue;
            }
            let d = match triangles.peek() {
                Some(&[i, j, k]) if i == a && j == c => k,
                _ => c,
            };
            let [left, right, high, low] = [a, b, c, d].map(|i| Vec3::from_array(pos[i]));
            let across = (right - left).normalize();
            let n = across.cross(high - left).normalize();
            let count = (left.distance(right) * 46.).ceil() as u32;
            let eave = left.y < 3.4;
            for i in 0..count {
                seed += 7;
                let t = (i as f32 + scatter(seed)) / count as f32;
                let foot = left.lerp(right, t);
                let head = low.lerp(high, t);
                let out = (foot - head).normalize();
                let tint =
                    FLAX.lerp(IVORY, 0.33 * scatter(seed + 1)) * (0.44 + 0.52 * scatter(seed + 2));
                let reach = 0.045 + scatter(seed + 3) * if eave { 0.23 } else { 0.13 };
                let width = 0.01 + scatter(seed + 4) * 0.014;
                let lift = 0.009 + scatter(seed + 5) * 0.025;
                let tip = foot + out * reach + across * (scatter(seed + 6) - 0.5) * 0.068
                    - Vec3::Y * reach * if eave { 0.84 } else { 0.29 };
                let first = self.positions.len() as u32;
                for (p, r, light) in [
                    (
                        head.lerp(foot, 0.12) + n * 0.004,
                        if d == c { 0.12 } else { 0.75 },
                        0.51,
                    ),
                    (foot + n * lift, 1., 1.),
                    (tip, 0.38, 0.74),
                ] {
                    for s in [-1.0_f32, 0., 1.] {
                        self.vertex(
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

    // Sweep rings along gently bending poles, bindings and fired-clay beads.
    fn cord(&mut self, points: &[(Vec3, f32)], color: Vec3, sides: u32) {
        let mut side = (points[1].0 - points[0].0)
            .normalize()
            .any_orthonormal_vector();
        for (i, &(p, r)) in points.iter().enumerate() {
            let axis = (points[(i + 1).min(points.len() - 1)].0 - points[i.saturating_sub(1)].0)
                .normalize();
            let up = axis.cross(side).normalize();
            side = up.cross(axis);
            let base = self.positions.len() as u32;
            for j in 0..sides {
                let (s, c) = (TAU * j as f32 / sides as f32).sin_cos();
                let n = side * c + up * s;
                self.vertex(p + n * r, n, color * (0.84 + 0.16 * scatter(j)));
                if i > 0 {
                    let a = base + j;
                    let b = base + (j + 1) % sides;
                    self.quad(a - sides, b - sides, b, a);
                }
            }
        }
    }

    fn joinery(&mut self) {
        for x in [-1., 1.] {
            for z in [-1., 1.] {
                // Split willow poles hold down each hip, with a worn pale end.
                let mut pole = vec![];
                for i in 0..=12 {
                    let t = i as f32 / 12.;
                    let p = Vec3::new(
                        x * (4.17 - 2.03 * t),
                        3.29 + 2.46 * t - 0.29 * (PI * t).sin(),
                        z * (3.64 - 3.64 * t),
                    );
                    pole.push((p, 0.078 + 0.013 * (7. * t).sin()));
                }
                self.cord(&pole, Vec3::new(0.19, 0.101, 0.048), 9);
                let axis = (pole[1].0 - pole[0].0).normalize();
                self.cord(
                    &[(pole[0].0, 0.077), (pole[0].0 - axis * 0.022, 0.002)],
                    FLAX,
                    9,
                );
                // A helix fitted around the chamfered post. Tuck the ends
                // into the timber at the lower and upper collars.
                for h in [0.57, 2.44] {
                    let mut turns = vec![];
                    for j in 0..=80 {
                        let (s, c) = (TAU * j as f32 / 16.).sin_cos();
                        let radius = if j == 0 || j == 80 {
                            0.15
                        } else {
                            (0.201 / c.abs().max(s.abs())).min(0.25)
                        };
                        let y = h + 0.00215 * j as f32 + 0.009 * s;
                        let p = Vec3::new(
                            x * (3.45 + 0.02 * (y - 0.21)) + radius * c,
                            y,
                            z * 2.84 + radius * s,
                        );
                        turns.push((p, 0.0185));
                    }
                    self.cord(&turns, FLAX, 6);
                }
            }
        }
    }

    // A hanging strand of sea glass and pale shells over the left nesting
    // alcove. Keep the central entrance clear for the Hand and the camera.
    fn mobile(&mut self) {
        let branch = |t: f32| {
            Vec3::new(
                -2.57 + t * 1.40,
                2.69 - 0.064 * (PI * t).sin(),
                2.85 + 0.048 * (5. * t).sin(),
            )
        };
        let twig: Vec<_> = (0..=12)
            .map(|i| (branch(i as f32 / 12.), 0.033 - i as f32 * 0.0009))
            .collect();
        self.cord(&twig, FLAX * 0.54, 7);
        for t in [0.12, 0.88] {
            let p = branch(t);
            self.cord(&[(p, 0.012), (p + Vec3::Y * 0.4, 0.012)], FLAX, 5);
        }
        for i in 0..7 {
            let top = branch(0.05 + 0.15 * i as f32);
            let height = 0.15 + 0.22 * scatter(i * 9);
            let bead = top - Vec3::Y * height;
            self.cord(&[(top, 0.008), (bead - Vec3::Y * 0.055, 0.008)], FLAX, 5);
            self.cord(
                &[
                    (bead + Vec3::Y * 0.038, 0.012),
                    (bead, 0.041),
                    (bead - Vec3::Y * 0.038, 0.012),
                ],
                if i % 3 == 0 { OCHRE } else { JADE },
                9,
            );
            let q = Quat::from_rotation_y((scatter(i + 8) - 0.5) * 2.1);
            let first = self.positions.len() as u32;
            for j in 0..=14 {
                let angle = 1.19 * (j as f32 / 14. - 0.5);
                let (s, c) = angle.sin_cos();
                let rib = (j % 2) as f32;
                let ray = q * Vec3::new(s, -c, 0.16 + 0.045 * rib);
                let n = q * Vec3::new(s * 0.72 + 0.43 * (rib - 0.5), -0.13, 1.).normalize();
                let origin = bead - Vec3::Y * 0.036;
                self.vertex(origin + ray * 0.012, n, FLAX);
                self.vertex(
                    origin + ray * (0.157 + rib * 0.008),
                    n,
                    IVORY * (0.81 + rib * 0.19),
                );
                let k = first + 2 * j;
                if j > 0 {
                    self.quad(k - 2, k - 1, k + 1, k);
                }
            }
        }
    }

    // A striped handwoven throw wraps over the two planks of the right bench.
    fn throw(&mut self) {
        let profile = [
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
        let p = |i: usize, j: usize| {
            let (x, y) = profile[i];
            let (u, v) = (i as f32, j as f32);
            let wrinkle = 0.007 * (0.79 * v + 0.24 * u).sin() + 0.005 * (v * 0.35).cos();
            Vec3::new(
                x + wrinkle * (x - 3.12) * 3.,
                y + wrinkle,
                -0.15 + v * 0.014 + 0.043 * (0.35 * u).cos(),
            )
        };
        for j in 0..72 {
            let border = j.min(71 - j);
            let yarn = match border {
                1 | 4 | 12 | 13 => OCHRE,
                0 | 2 | 3 | 5 | 6 | 10 | 11 | 15 => IVORY,
                _ => JADE,
            } * (0.75 + 0.25 * scatter(j as u32));
            for i in 0..profile.len() - 1 {
                let [a, b, c, d] = [p(i, j), p(i, j + 1), p(i + 1, j + 1), p(i + 1, j)];
                let n = (b - a).cross(d - a).normalize();
                let k = self.positions.len() as u32;
                for point in [a, b, c, d] {
                    self.vertex(point, n, yarn);
                }
                self.quad(k, k + 1, k + 2, k + 3);
            }
            for i in [0, profile.len() - 1] {
                let end = p(i, j);
                self.cord(
                    &[
                        (end, 0.005),
                        (end - Vec3::Y * (0.046 + 0.034 * scatter(j as u32)), 0.002),
                    ],
                    yarn,
                    4,
                );
            }
        }
    }
}
