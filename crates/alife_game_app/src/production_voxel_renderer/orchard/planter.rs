//! Joinery for the island's raised beds. Keep the authored soil, posts and
//! planting coordinates together, including when the bed follows a slope.
use bevy::{
    asset::RenderAssetUsages,
    gltf::GltfMaterialName,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    scene::SceneInstanceReady,
};

pub(super) fn seat(center: Vec3, height: impl Fn(Vec3) -> Option<f32>) -> Transform {
    // Fit the slope across the footprint, not a single terrain triangle.
    let grade = |offset: Vec3| match (height(center + offset), height(center - offset)) {
        (Some(a), Some(b)) => (a - b) / (2. * offset.length()),
        _ => 0.,
    };
    let slope = Vec2::new(grade(Vec3::X * 1.03), grade(Vec3::Z * 0.68)).clamp_length_max(0.35);
    let normal = Vec3::new(-slope.x, 1., -slope.y).normalize();
    Transform::from_translation(center).with_rotation(Quat::from_rotation_arc(Vec3::Y, normal))
}

#[derive(Resource)]
pub(super) struct Frame(Handle<Mesh>);

impl FromWorld for Frame {
    fn from_world(world: &mut World) -> Self {
        Self(world.resource_mut::<Assets<Mesh>>().add(frame_mesh()))
    }
}

pub(super) fn fit_rails(
    ready: On<SceneInstanceReady>,
    children: Query<&Children>,
    mut parts: Query<(&GltfMaterialName, &mut Mesh3d)>,
    frame: Res<Frame>,
) {
    for child in children.iter_descendants(ready.entity) {
        if let Ok((name, mut mesh)) = parts.get_mut(child) {
            if name.0 == "Timber" {
                // Keep the glTF's timber albedo, normal and roughness maps.
                mesh.0 = frame.0.clone();
                return;
            }
        }
    }
}

fn frame_mesh() -> Mesh {
    let mut wood = Wood::default();
    for (i, out) in [Vec3::Z, Vec3::X, Vec3::NEG_Z, Vec3::NEG_X]
        .into_iter()
        .enumerate()
    {
        // Alternate the through boards at the corners, like a boxed joint.
        let long = i % 2 == 0;
        let (radius, half_width, span) = if long {
            (0.68, 0.07, 1.09)
        } else {
            (1.03, 0.06, 0.75)
        };
        for upper in [false, true] {
            let through = long == upper;
            let reach = if through {
                span
            } else if long {
                0.971
            } else {
                0.611
            };
            let offset = i as f32 * 0.37 + if upper { 0.15 } else { 0.68 };
            wood.board(out * radius, half_width, reach, upper, offset);
            if through {
                for sign in [-1., 1.] {
                    let at = out * (radius + half_width)
                        + Vec3::Y * if upper { 0.18 } else { 0.054 }
                        + Vec3::Y.cross(out) * sign * if long { 1.0 } else { 0.68 };
                    wood.dowel(at, out);
                }
            }
        }
    }
    for x in [-1., 1.] {
        for z in [-0.68, 0.68] {
            // The bundled corner stakes lean 14 mm in +X from foot to tip.
            wood.binding(Vec3::new(x + 0.012, 0.254, z));
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, wood.positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, wood.uv)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, wood.colors)
    .with_inserted_indices(Indices::U32(wood.indices));
    // Millimetre-scale dowel faces fall below the angle-weighted cutoff.
    mesh.compute_area_weighted_normals();
    mesh.generate_tangents()
        .expect("planter has continuous grain UVs");
    mesh
}

#[derive(Default)]
struct Wood {
    positions: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Wood {
    fn vertex(&mut self, p: Vec3, uv: Vec2, color: Vec3) {
        self.positions.push(p.to_array());
        self.uv.push(uv.to_array());
        self.colors.push(color.extend(1.).to_array());
    }

    fn strip(&mut self, first: u32, count: u32) {
        for i in 0..count {
            let a = first + i * 2;
            self.indices.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
        }
    }

    fn board(&mut self, center: Vec3, w: f32, reach: f32, upper: bool, offset: f32) {
        let out = center.normalize();
        let along = Vec3::Y.cross(out);
        let (lo, hi) = if upper {
            (0.105, 0.25)
        } else {
            (-0.085, 0.105)
        };
        let bevel = 0.009;
        // Cross-section from the inner lip around the weathered outer face.
        // Shadow the seam and soil line, leaving a lighter worn edge on top.
        let rim = if upper { 0.95 } else { 0.37 };
        let profile = [
            (-w + bevel, hi, rim * 0.83),
            (w - bevel, hi, rim),
            (w, hi - bevel, if upper { 0.84 } else { 0.46 }),
            (w, hi - 0.038, 0.75),
            (w, lo + 0.041, if upper { 0.68 } else { 0.18 }),
            (w, lo + bevel, 0.32),
            (w - bevel, lo, 0.18),
            (-w + bevel, lo, 0.18),
            (-w, lo + bevel, 0.23),
            (-w, hi - bevel, 0.48),
        ];
        let point = |x, y, z| center + along * x + Vec3::Y * y + out * z;
        let tint = Vec3::new(0.82, 0.94, 1.08);
        let mut u = offset;
        let steps = if reach > 0.9 { 10 } else { 6 };
        for (j, &(z, y, shade)) in profile.iter().enumerate() {
            let (nz, ny, next_shade) = profile[(j + 1) % profile.len()];
            // The texture grain runs along V. Unwrap across the bevels in
            // metres so a narrow edge doesn't repeat a whole board of knots.
            let next_u = u + 1.32 * Vec2::new(nz - z, ny - y).length();
            let first = self.positions.len() as u32;
            for i in 0..=steps {
                let t = 2. * i as f32 / steps as f32 - 1.;
                let x = t * reach;
                let grain = (x * 15. + offset * 19.).sin();
                let wear = (1. - t.abs()) * (grain * 0.003 + 0.002 * (x * 7.).cos());
                let tone = (0.93 + grain * 0.07) * (1. - 0.30 * t.powi(8));
                for (v, h, light, across) in [(z, y, shade, u), (nz, ny, next_shade, next_u)] {
                    let lift = if h > 0.20 { wear } else { 0. };
                    self.vertex(
                        point(x, h + lift, v),
                        Vec2::new(across + wear, offset + x * 1.32),
                        tint * (light * tone),
                    );
                }
            }
            self.strip(first, steps);
            u = next_u;
        }
        // Cut faces use the concentric grain around a knot in timber-paint.
        for sign in [-1., 1.] {
            let first = self.positions.len() as u32;
            let mid = (lo + hi) * 0.5;
            let knot = Vec2::new(0.185, 0.174);
            self.vertex(point(sign * reach, mid, 0.), knot, tint * 0.67);
            for &(z, y, light) in &profile {
                self.vertex(
                    point(sign * reach, y, z),
                    knot + Vec2::new(z, y - mid) * 0.82,
                    tint * (light * 0.68),
                );
            }
            for i in 0..profile.len() as u32 {
                let a = first + 1 + i;
                let b = first + 1 + (i + 1) % profile.len() as u32;
                self.indices.extend(if sign > 0. {
                    [first, a, b]
                } else {
                    [first, b, a]
                });
            }
        }
    }

    fn dowel(&mut self, at: Vec3, out: Vec3) {
        let right = Vec3::Y.cross(out);
        let first = self.positions.len() as u32;
        for i in 0..=10 {
            let (s, c) = (std::f32::consts::TAU * i as f32 / 10.).sin_cos();
            let radial = right * c + Vec3::Y * s;
            for (radius, depth, value) in [(0.018, 0.009, 0.64), (0.024, -0.001, 0.19)] {
                self.vertex(
                    at + out * depth + radial * radius,
                    Vec2::new(0.80, 0.76) + Vec2::new(c, s) * radius * 2.,
                    Vec3::splat(value),
                );
            }
        }
        self.strip(first, 10);
        for i in 1..9 {
            self.indices
                .extend([first, first + 2 * i, first + 2 * i + 2]);
        }
    }

    fn binding(&mut self, foot: Vec3) {
        // Three turns of flax taper with the stake. The first and last
        // edges tuck into the post, so the binding has no open ends.
        let flax = Vec3::new(1.04, 1.42, 1.68);
        for turn in 0..3 {
            let first = self.positions.len() as u32;
            for i in 0..=12 {
                let t = i as f32 / 12.;
                let (s, c) = (std::f32::consts::TAU * t).sin_cos();
                let radial = Vec3::new(c, 0., -s);
                let lift = turn as f32 * 0.011 + 0.002 * s;
                for (height, radius, value) in
                    [(0., 0.026, 0.27), (0.006, 0.042, 1.), (0.012, 0.026, 0.36)]
                {
                    self.vertex(
                        foot + radial * (radius - 0.001 * turn as f32) + Vec3::Y * (lift + height),
                        Vec2::new(0.36 + height * 5., 0.48 * t),
                        flax * value,
                    );
                }
                if i > 0 {
                    let a = first + 3 * (i - 1);
                    for b in [a, a + 1] {
                        self.indices.extend([b, b + 3, b + 4, b, b + 4, b + 1]);
                    }
                }
            }
        }
    }
}
