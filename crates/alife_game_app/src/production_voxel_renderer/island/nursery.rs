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
        mat: &MeshMaterial3d<StandardMaterial>,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Option<(Mesh3d, MeshMaterial3d<StandardMaterial>)> {
        let variant = ((at.x * 1.72 + at.z * 0.83).round() as i32).rem_euclid(3);
        let key = (mesh.0.clone(), variant);
        let shape = match self.shapes.get(&key) {
            Some(s) => s.clone(),
            None => {
                let s = meshes.add(vine_mesh(meshes.get(&mesh.0)?, variant as f32 * 0.5)?);
                self.shapes.insert(key, s.clone());
                s
            }
        };
        let leaf = match self.materials.get(&mat.0) {
            Some(l) => l.clone(),
            None => {
                let mut l = materials.get(&mat.0)?.clone();
                (l.cull_mode, l.double_sided) = (Some(Face::Back), false);
                let l = materials.add(l);
                self.materials.insert(mat.0.clone(), l.clone());
                l
            }
        };
        Some((Mesh3d(shape), MeshMaterial3d(leaf)))
    }
}

fn vine_mesh(source: &Mesh, vigor: f32) -> Option<Mesh> {
    let (Float32x2(uv), Float32x3(pts), Float32x4(cols)) = (
        source.try_attribute(Mesh::ATTRIBUTE_UV_0).ok()?,
        source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()?,
        source.try_attribute(Mesh::ATTRIBUTE_COLOR).ok()?,
    ) else {
        return None;
    };
    let indices: Vec<_> = source.try_indices().ok()?.iter().collect();
    let (mut back, mut blades) = (Vec::new(), vec![false; pts.len()]);
    for tri in indices.as_chunks::<3>().0 {
        if tri.iter().any(|&i| uv[i][1] > 0.) {
            for &i in tri.iter().rev() {
                blades[i] = true;
                back.push(i as u32);
            }
        }
    }
    if back.is_empty() {
        return None;
    }
    let green = Vec3::new(0.61, 0.86, 0.71).lerp(Vec3::new(1.01, 0.99, 0.65), vigor);
    let (mut pos, mut top, mut bot) = (pts.clone(), cols.clone(), cols.clone());
    for (i, &[u, v]) in uv.iter().enumerate() {
        if !blades[i] {
            continue;
        }
        let [x, y, z] = pts[i];
        let curl = 0.12 * (x * 8. + z * 5. + vigor * 4.).sin() + 0.14 * (vigor - 0.5);
        pos[i][1] += y.min(0.12) * curl * (1. - v).powi(2);
        let vein = (1. - (u - 0.5).abs() * 35.).max(0.);
        let blade = Vec4::from_array(cols[i]).truncate()
            * green
            * (0.69 + 0.30 * (y * 6.).min(1.) + 0.09 * (x * 15. + z * 9.).sin());
        top[i] = (blade * (1. + 0.19 * (2. * (u - 0.5)).abs().powi(4) + 0.15 * vein)).extend(1.).to_array();
        bot[i] = (blade * Vec3::new(1.18, 1.09, 1.42) + Vec3::splat(0.08 + 0.11 * vein)).extend(1.).to_array();
    }
    let mut mesh = source.clone();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, top);
    mesh.compute_smooth_normals();
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents().ok()?;
    }
    let mut under = mesh.clone();
    under.insert_indices(Indices::U32(back));
    under.insert_attribute(Mesh::ATTRIBUTE_COLOR, bot);
    let Float32x3(norms) = under.attribute_mut(Mesh::ATTRIBUTE_NORMAL)? else { return None };
    for n in norms {
        *n = (-Vec3::from_array(*n)).to_array();
    }
    if let Some(Float32x4(tans)) = under.attribute_mut(Mesh::ATTRIBUTE_TANGENT) {
        for t in tans {
            t[3] = -t[3];
        }
    }
    mesh.merge(&under).ok()?;
    Some(mesh)
}

#[derive(Default)]
struct Margin {
    points: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

fn radial(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0., -a.sin())
}

impl Margin {
    fn pt(&mut self, p: Vec3, c: Vec3) {
        self.points.push(p.to_array());
        self.colors.push(c.extend(1.).to_array());
    }

    fn clod(&mut self, root: Vec3, seed: u32) {
        let base = self.points.len() as u32;
        let size = 0.011 + 0.030 * scatter(seed).powi(2);
        let tint = Vec3::new(0.063, 0.031, 0.015).lerp(Vec3::new(0.27, 0.185, 0.10), scatter(seed + 1).powi(3));
        self.pt(root + Vec3::Y * (size * 0.72), tint);
        for i in 0..5 {
            let off = radial(TAU * (i as f32 * 0.2 + scatter(seed + 2))) * size * (0.7 + 0.5 * scatter(seed + 3 + i));
            self.pt(root + off * 0.64 + Vec3::Y * (size * 0.41), tint * 0.78);
            self.pt(root + off - Vec3::Y * 0.008, tint * 0.28);
            let (p, q) = (base + 1 + 2 * i, base + 1 + 2 * ((i + 1) % 5));
            self.indices.extend([base, p, q, p, p + 1, q, q, p + 1, q + 1]);
        }
    }

    fn rosette(&mut self, root: Vec3, seed: u32) {
        let (turn, size, broad) = (TAU * scatter(seed), 0.076 + 0.075 * scatter(seed + 1), scatter(seed + 2));
        for i in 0..6 {
            let s = seed + 10 + i * 5;
            let fwd = radial(turn + 2.4 * i as f32);
            let side = Vec3::Y.cross(fwd);
            let (len, lift, twist) = (
                size * (0.65 + 0.47 * scatter(s)),
                0.36 + 0.55 * scatter(s + 1) + 0.3 * (1. - broad),
                scatter(s + 2) - 0.5,
            );
            let tint = if i == 0 && scatter(s + 3) < 0.42 {
                Vec3::new(0.34, 0.17, 0.036)
            } else {
                Vec3::new(0.043, 0.136, 0.027).lerp(Vec3::new(0.24, 0.34, 0.033), scatter(s + 4))
            };
            for (j, w) in [0.06, 0.43, 0.94, 0.80, 0.05].into_iter().enumerate() {
                let (t, span) = (j as f32 * 0.25, w * (0.09 + 0.18 * broad));
                let center = fwd * t + side * (twist * t * t * 0.4) + Vec3::Y * (lift * t * (1.55 - t * t));
                let base = self.points.len() as u32;
                for u in [-1.0_f32, 0., 1.] {
                    let blade = center + span * (side * u + Vec3::Y * (u * twist - 0.31 * u.abs()));
                    self.pt(root + len * blade, tint * (0.26 + 0.78 * t) * (1.18 - 0.28 * u.abs()));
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

pub(super) fn bed_margin(bed: &Transform, frame: Vec2, surface: &alife_world::TerrainSurface) -> Option<Mesh> {
    let mut margin = Margin::default();
    let seed = (bed.translation.x.to_bits().rotate_left(11) ^ bed.translation.z.to_bits()) % 100_000;
    let ground = |p: Vec3| {
        let w = bed.transform_point(p);
        surface.height(w.x, w.z).map(|y| p.with_y(y - bed.translation.y))
    };
    for (i, out) in [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z].into_iter().enumerate() {
        let along = Vec3::Y.cross(out);
        let (depth, half) = if i % 2 == 0 { (frame.x, frame.y) } else { (frame.y, frame.x) };
        for j in 0..3 {
            let s = seed + i as u32 * 500 + j * 130;
            let foot = out * (depth + 0.075 + 0.21 * scatter(s + 1))
                + along * (half * (j as f32 - 1. + 0.67 * (scatter(s) - 0.5)) * 0.72);
            if j != 1 && scatter(s + 2) < 0.58 {
                if let Some(r) = ground(foot) {
                    margin.rosette(r - Vec3::Y * 0.009, s + 3);
                }
            }
            for k in 0..5 {
                let key = s + 50 + k * 12;
                if let Some(r) =
                    ground(foot + along * (scatter(key) - 0.5) * 0.32 + out * (scatter(key + 1) - 0.5) * 0.10)
                {
                    margin.clod(r, key + 2);
                }
            }
        }
    }
    if margin.points.is_empty() {
        return None;
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, margin.points)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, margin.colors)
        .with_inserted_indices(Indices::U32(margin.indices));
    mesh.compute_smooth_normals();
    Some(mesh)
}

pub(super) fn plant(world: &mut World, surface: &alife_world::TerrainSurface) {
    let server = world.resource::<AssetServer>();
    let flowers =
        server.load(bevy::gltf::GltfAssetLabel::Primitive { mesh: 0, primitive: 0 }.from_asset("care/silverbell.glb"));
    let understory = server.load(bevy::gltf::GltfAssetLabel::Scene(0).from_asset("care/nursery/understory.glb"));
    let mat = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial { perceptual_roughness: 0.86, ..default() });
    for (cx, cz, len, turn) in [(-2.8, -1.8, 5, 0.22), (3.4, 1.8, 6, 2.31), (-0.9, 4.3, 4, 4.45)] {
        for j in 0..len {
            let (t, a) = (j as f32, turn + j as f32 * 2.39996);
            let (x, z, size) = (
                83.0 + cx + 0.51 * t.sqrt() * a.cos(),
                250.0 + cz + 0.51 * t.sqrt() * a.sin(),
                0.75 + 0.20 * (t + turn).cos(),
            );
            if let Some(y) = surface.height(x, z) {
                world.spawn((
                    Name::new("Nursery groundcover"),
                    groundlight::ContactArea::new(0.38 * size),
                    Mesh3d(flowers.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::from_xyz(x, y, z).with_rotation(Quat::from_rotation_y(a)).with_scale(Vec3::splat(size)),
                    bevy::picking::Pickable::IGNORE,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
    }
    if let Some(h) = surface.height(81.25, 250.) {
        world
            .spawn((
                Name::new("Grounded nursery understory"),
                WorldAssetRoot(understory),
                Transform::from_xyz(81.25, h, 250.),
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ))
            .observe(
                |ready: On<bevy::world_serialization::WorldInstanceReady>,
                 children: Query<&Children>,
                 mut commands: Commands| {
                    for e in children.iter_descendants(ready.entity) {
                        commands.entity(e).insert((bevy::picking::Pickable::IGNORE, NotShadowCaster));
                    }
                },
            );
    }
}
