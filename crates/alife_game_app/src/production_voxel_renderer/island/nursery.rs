//! Groundcover for the nursery clearing and planting detail for live orchard beds.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{
        Indices, PrimitiveTopology,
        VertexAttributeValues::{Float32x2, Float32x3, Float32x4},
    },
    render::render_resource::Face,
};
use foliage::scatter;
use std::f32::consts::TAU;

// Keep three reusable leaf shapes per crop stage. The glTF source stays
// untouched, including any food, flower and seed meshes on the same plant.
#[derive(Default)]
pub(super) struct Vines {
    shapes: BTreeMap<(Handle<Mesh>, i32), Handle<Mesh>>,
    materials: BTreeMap<Handle<StandardMaterial>, Handle<StandardMaterial>>,
}

impl Vines {
    pub(super) fn dress(
        &mut self,
        at: Vec3,
        mesh: &Mesh3d,
        material: &MeshMaterial3d<StandardMaterial>,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Option<(Mesh3d, MeshMaterial3d<StandardMaterial>)> {
        let variant = ((at.x * 1.72 + at.z * 0.83).round() as i32).rem_euclid(3);
        let key = (mesh.0.clone(), variant);
        let shape = if let Some(shape) = self.shapes.get(&key) {
            shape.clone()
        } else {
            let vine = vine_mesh(meshes.get(&mesh.0)?, variant as f32 * 0.5)?;
            let shape = meshes.add(vine);
            self.shapes.insert(key, shape.clone());
            shape
        };
        let leaf = if let Some(leaf) = self.materials.get(&material.0) {
            leaf.clone()
        } else {
            let mut leaf = materials.get(&material.0)?.clone();
            leaf.cull_mode = Some(Face::Back);
            leaf.double_sided = false;
            let leaf = materials.add(leaf);
            self.materials.insert(material.0.clone(), leaf.clone());
            leaf
        };
        Some((Mesh3d(shape), MeshMaterial3d(leaf)))
    }
}

fn vine_mesh(source: &Mesh, vigor: f32) -> Option<Mesh> {
    let Float32x2(uv) = source.try_attribute(Mesh::ATTRIBUTE_UV_0).ok()? else {
        return None;
    };
    let Float32x3(points) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else {
        return None;
    };
    let Float32x4(colors) = source.try_attribute(Mesh::ATTRIBUTE_COLOR).ok()? else {
        return None;
    };
    // In build_island_botanicals the stalks wrap down negative V. Only
    // the open leaf blades need a reverse face. Keep both in one draw.
    let indices: Vec<_> = source.try_indices().ok()?.iter().collect();
    let mut back = Vec::new();
    let mut blade_vertices = vec![false; points.len()];
    for tri in indices.chunks_exact(3) {
        if tri.iter().any(|&i| uv[i][1] > 0.) {
            for &i in tri.iter().rev() {
                blade_vertices[i] = true;
                back.push(i as u32);
            }
        }
    }
    if back.is_empty() {
        return None;
    }
    let green = Vec3::new(0.61, 0.86, 0.71).lerp(Vec3::new(1.01, 0.99, 0.65), vigor);
    let mut positions = points.clone();
    let mut top = colors.clone();
    let mut bottom = colors.clone();
    for (i, &[u, v]) in uv.iter().enumerate() {
        if !blade_vertices[i] {
            continue;
        }
        let [x, y, z] = points[i];
        // Roll the tips up or down without moving the petiole at V=1.
        // Scale by clearance so a small sprout never curls through the soil.
        let curl = 0.12 * (x * 8. + z * 5. + vigor * 4.).sin() + 0.14 * (vigor - 0.5);
        positions[i][1] += y.min(0.12) * curl * (1. - v).powi(2);
        let vein = (1. - (u - 0.5).abs() * 35.).max(0.);
        let light = 0.69 + 0.30 * (y * 6.).min(1.) + 0.09 * (x * 15. + z * 9.).sin();
        let blade = Vec4::from_array(colors[i]).truncate() * green * light;
        let edge = (2. * (u - 0.5)).abs().powi(4);
        let upper = blade * (1. + 0.19 * edge + 0.15 * vein);
        let lower = blade * Vec3::new(1.18, 1.09, 1.42) + Vec3::splat(0.08 + 0.11 * vein);
        top[i] = upper.extend(1.).to_array();
        bottom[i] = lower.extend(1.).to_array();
    }
    let mut mesh = source.clone();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, top);
    mesh.compute_smooth_normals();
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents().ok()?;
    }
    let mut underside = mesh.clone();
    underside.insert_indices(Indices::U32(back));
    underside.insert_attribute(Mesh::ATTRIBUTE_COLOR, bottom);
    let Float32x3(normals) = underside.attribute_mut(Mesh::ATTRIBUTE_NORMAL)? else {
        return None;
    };
    for n in normals {
        *n = (-Vec3::from_array(*n)).to_array();
    }
    if let Some(Float32x4(tangents)) = underside.attribute_mut(Mesh::ATTRIBUTE_TANGENT) {
        for t in tangents {
            t[3] = -t[3];
        }
    }
    mesh.merge(&underside).ok()?;
    Some(mesh)
}

#[test]
fn vine_backs_reverse_only_the_blades_and_keep_the_normal_map_orientation() {
    let source = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [0., 0., 0.],
            [0., 0., 0.1],
            [0.01, 0.1, 0.],
            [0., 0.1, 0.],
            [-0.04, 0.1, 0.1],
            [0.04, 0.1, 0.1],
        ],
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 1., 0.]; 6])
    .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1., 0., 0., 1.]; 6])
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.5, 0.8, 0.4, 1.]; 6])
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![
            [0., 0.],
            [1., 0.],
            [0.5, -0.2],
            [0.5, 1.],
            [0.04, 0.],
            [0.96, 0.],
        ],
    )
    .with_inserted_indices(Indices::U16(vec![0, 1, 2, 3, 4, 5]));
    let mesh = vine_mesh(&source, 0.5).unwrap();
    let Float32x3(p) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else {
        panic!()
    };
    let indices: Vec<_> = mesh.indices().unwrap().iter().map(|i| p[i]).collect();
    assert_eq!(indices.len(), 9);
    assert_eq!(indices[3], [0., 0.1, 0.]);
    assert_eq!(indices[3..6], [indices[8], indices[7], indices[6]]);
    let Float32x3(n) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap() else {
        panic!()
    };
    let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
        panic!()
    };
    assert_eq!(n[3][1], -n[9][1]);
    assert_eq!(t[3][3], -t[9][3]);
}

#[derive(Default)]
struct Margin {
    points: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

fn radial(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0., -angle.sin())
}

impl Margin {
    fn point(&mut self, p: Vec3, color: Vec3) {
        self.points.push(p.to_array());
        self.colors.push(color.extend(1.).to_array());
    }

    fn clod(&mut self, root: Vec3, seed: u32) {
        let base = self.points.len() as u32;
        let size = 0.011 + 0.030 * scatter(seed).powi(2);
        let tint = Vec3::new(0.063, 0.031, 0.015)
            .lerp(Vec3::new(0.27, 0.185, 0.10), scatter(seed + 1).powi(3));
        self.point(root + Vec3::Y * (size * 0.72), tint);
        for i in 0..5 {
            let a = TAU * (i as f32 * 0.2 + scatter(seed + 2));
            let offset = radial(a) * size * (0.7 + 0.5 * scatter(seed + 3 + i));
            self.point(root + offset * 0.64 + Vec3::Y * (size * 0.41), tint * 0.78);
            self.point(root + offset - Vec3::Y * 0.008, tint * 0.28);
            let p = base + 1 + 2 * i;
            let q = base + 1 + 2 * ((i + 1) % 5);
            self.indices
                .extend([base, p, q, p, p + 1, q, q, p + 1, q + 1]);
        }
    }

    // A shaded crown, folded blade and a drooping rim. Drier tips sit low
    // between the stones, the younger leaves open above them.
    fn rosette(&mut self, root: Vec3, seed: u32) {
        let turn = TAU * scatter(seed);
        let size = 0.076 + 0.075 * scatter(seed + 1);
        let broad = scatter(seed + 2);
        for i in 0..6 {
            let s = seed + 10 + i * 5;
            let forward = radial(turn + 2.4 * i as f32);
            let side = Vec3::Y.cross(forward);
            let length = size * (0.65 + 0.47 * scatter(s));
            let lift = 0.36 + 0.55 * scatter(s + 1) + 0.3 * (1. - broad);
            let twist = scatter(s + 2) - 0.5;
            let tint = if i == 0 && scatter(s + 3) < 0.42 {
                Vec3::new(0.34, 0.17, 0.036)
            } else {
                Vec3::new(0.043, 0.136, 0.027).lerp(Vec3::new(0.24, 0.34, 0.033), scatter(s + 4))
            };
            for (j, width) in [0.06, 0.43, 0.94, 0.80, 0.05].into_iter().enumerate() {
                let t = j as f32 * 0.25;
                let span = width * (0.09 + 0.18 * broad);
                let center = forward * t
                    + side * (twist * t * t * 0.4)
                    + Vec3::Y * (lift * t * (1.55 - t * t));
                let base = self.points.len() as u32;
                for u in [-1.0_f32, 0., 1.] {
                    let blade = center + span * (side * u + Vec3::Y * (u * twist - 0.31 * u.abs()));
                    let light = (0.26 + 0.78 * t) * (1.18 - 0.28 * u.abs());
                    self.point(root + length * blade, tint * light);
                }
                if j > 0 {
                    for k in [base, base + 1] {
                        self.indices.extend([k - 3, k, k - 2, k - 2, k, k + 1]);
                    }
                }
            }
        }
    }
}

pub(super) fn bed_margin(
    bed: &Transform,
    frame: Vec2,
    surface: &alife_world::TerrainSurface,
) -> Option<Mesh> {
    let mut margin = Margin::default();
    let seed =
        (bed.translation.x.to_bits().rotate_left(11) ^ bed.translation.z.to_bits()) % 100_000;
    // Use the same terrain triangles as the grass. The frame is level even
    // where its two ends meet the ground at different heights.
    let ground = |p: Vec3| {
        let world = bed.transform_point(p);
        surface
            .height(world.x, world.z)
            .map(|y| p.with_y(y - bed.translation.y))
    };
    for (i, outward) in [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z]
        .into_iter()
        .enumerate()
    {
        let along = Vec3::Y.cross(outward);
        let (depth, half) = if i % 2 == 0 {
            (frame.x, frame.y)
        } else {
            (frame.y, frame.x)
        };
        for j in 0..3 {
            let s = seed + i as u32 * 500 + j * 130;
            let t = (j as f32 - 1. + 0.67 * (scatter(s) - 0.5)) * 0.72;
            let foot = outward * (depth + 0.075 + 0.21 * scatter(s + 1)) + along * (half * t);
            if j != 1 && scatter(s + 2) < 0.58 {
                if let Some(root) = ground(foot) {
                    margin.rosette(root - Vec3::Y * 0.009, s + 3);
                }
            }
            for k in 0..5 {
                let key = s + 50 + k * 12;
                let drift =
                    along * (scatter(key) - 0.5) * 0.32 + outward * (scatter(key + 1) - 0.5) * 0.10;
                if let Some(root) = ground(foot + drift) {
                    margin.clod(root, key + 2);
                }
            }
        }
    }
    if margin.points.is_empty() {
        return None;
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, margin.points)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, margin.colors)
    .with_inserted_indices(Indices::U32(margin.indices));
    mesh.compute_smooth_normals();
    Some(mesh)
}

pub(super) fn plant(world: &mut World, surface: &alife_world::TerrainSurface) {
    let server = world.resource::<AssetServer>();
    let silverbell = server.load(
        bevy::gltf::GltfAssetLabel::Primitive {
            mesh: 0,
            primitive: 0,
        }
        .from_asset("care/silverbell.glb"),
    );
    let understory =
        server.load(bevy::gltf::GltfAssetLabel::Scene(0).from_asset("care/nursery/understory.glb"));
    plant_margins(world, surface, silverbell);
    if let Some(height) = surface.height(81.25, 250.) {
        world
            .spawn((
                Name::new("Grounded nursery understory"),
                SceneRoot(understory),
                Transform::from_xyz(81.25, height, 250.),
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ))
            .observe(ignore_understory_geometry);
    }
}

// Decoration never receives a Hand interaction or darkens the physical ground below.
fn ignore_understory_geometry(
    ready: On<bevy::scene::SceneInstanceReady>,
    children: Query<&Children>,
    mut commands: Commands,
) {
    for entity in children.iter_descendants(ready.entity) {
        commands
            .entity(entity)
            .insert((bevy::picking::Pickable::IGNORE, NotShadowCaster));
    }
}

/// A fixed clearing at the island's nursery, never decoration that follows a creature.
/// Keep the middle open for the Hand. Low groundcover has no interaction or collision.
fn plant_margins(world: &mut World, surface: &alife_world::TerrainSurface, flowers: Handle<Mesh>) {
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            perceptual_roughness: 0.86,
            ..default()
        });
    let mut plant = |mesh: &Handle<Mesh>, x: f32, z: f32, yaw: f32, size: f32, foot: f32| {
        let Some(y) = surface.height(x, z) else {
            return;
        };
        world.spawn((
            Name::new("Nursery groundcover"),
            groundlight::ContactArea::new(foot * size),
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_xyz(x, y, z)
                .with_rotation(Quat::from_rotation_y(yaw))
                .with_scale(Vec3::splat(size)),
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    };
    // Three irregular drifts, not a fence: each opens onto the original island.
    for (cx, cz, length, turn) in [
        (-2.8, -1.8, 5, 0.22),
        (3.4, 1.8, 6, 2.31),
        (-0.9, 4.3, 4, 4.45),
    ] {
        for j in 0..length {
            let t = j as f32;
            let a = turn + t * 2.39996;
            let reach = 0.51 * t.sqrt();
            plant(
                &flowers,
                83.0 + cx + reach * a.cos(),
                250.0 + cz + reach * a.sin(),
                a,
                0.75 + 0.20 * (t + turn).cos(),
                0.38,
            );
        }
    }
}
