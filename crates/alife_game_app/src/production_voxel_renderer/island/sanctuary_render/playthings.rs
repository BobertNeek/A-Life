//! Finish the moving care props and floating lotus scenes when their art loads.
use crate::production_voxel_renderer::{
    island::water_surface::BakedWater, live_food_projection::CareArt,
};
use bevy::{
    asset::{AssetPath, RenderAssetUsages},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    scene::SceneInstanceReady,
};
use std::f32::consts::TAU;

#[derive(Debug, PartialEq, Eq)]
enum Part {
    Hangers,
    Gunwales,
    Sail,
}

fn part(path: &AssetPath<'_>) -> Option<Part> {
    let file = path.path().strip_prefix("landscape/island-v2/props").ok()?;
    match (file.to_str()?, path.label()?) {
        ("rope_swing.glb", "Mesh3/Primitive0") => Some(Part::Hangers),
        ("floating_leaf_boat.glb", "Mesh1/Primitive0") => Some(Part::Gunwales),
        ("floating_leaf_boat.glb", "Mesh2/Primitive0") => Some(Part::Sail),
        _ => None,
    }
}

pub(super) fn dress(
    ready: On<SceneInstanceReady>,
    water: Option<Res<BakedWater>>,
    mut roots: Query<(Has<CareArt>, Option<&Name>, &mut Transform)>,
    children: Query<&Children>,
    parts: Query<&Mesh3d>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
) {
    let Ok((care_art, name, mut pose)) = roots.get_mut(ready.entity) else {
        return;
    };
    if !care_art {
        // Some marsh placements use a lower stage than the rendered water.
        // Correct the scene root once per LOD load. Dry banks and sea pads
        // have no inland sample and retain their authored height.
        let (Some(water), Some(name)) = (water, name) else {
            return;
        };
        if name.as_str() != "lotus_pad_bloom" {
            return;
        }
        let level = water.height(Vec2::new(pose.translation.x, pose.translation.z));
        if level.is_finite() && level > pose.translation.y + 0.005 {
            pose.translation.y = level;
        }
        return;
    }
    for id in children.iter_descendants(ready.entity) {
        let Ok(mesh) = parts.get(id) else { continue };
        // Instance-local replacements have no file path, so a repeated ready
        // event cannot add a second set of bindings.
        let Some(target) = mesh.0.path().and_then(part) else {
            continue;
        };
        let Some(source) = meshes.get(&mesh.0) else {
            continue;
        };
        let finished = match target {
            // The hinge tracks the original Wicker entity. Leave the seat
            // and fixed braces in Timber to toy_play::articulation.
            Part::Hangers => swing().append_to(source),
            Part::Gunwales => boat().append_to(source),
            Part::Sail => sail(source),
        };
        if let Some(mesh) = finished {
            commands.entity(id).insert(Mesh3d(meshes.add(mesh)));
        }
    }
}

#[derive(Default)]
struct Weave {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl Weave {
    fn vertex(&mut self, p: Vec3, n: Vec3, color: Vec3, uv: Vec2) {
        self.positions.push(p.to_array());
        self.normals.push(n.to_array());
        self.colors.push(color.extend(1.).to_array());
        self.uv.push(uv.to_array());
    }

    fn join(&mut self, stride: u32) {
        let d = self.positions.len() as u32 - 1;
        let a = d - stride - 1;
        self.indices.extend([a, d - 1, a + 1, a + 1, d - 1, d]);
    }

    // Wind a continuous cord with the cut ends tucked into the parent rope.
    fn bind(&mut self, start: Vec3, end: Vec3, radius: f32, cord: f32, turns: f32) {
        let axis = (end - start).normalize();
        let across = axis.any_orthonormal_vector();
        let around = axis.cross(across);
        let steps = (turns * 8.).round() as u32;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let (sin, cos) = (TAU * turns * t).sin_cos();
            let radial = across * cos + around * sin;
            let (offset, width) = if i == 0 || i == steps {
                (0.12 * radius, 0.5 * cord)
            } else {
                (radius, cord)
            };
            let center = start.lerp(end, t) + radial * offset;
            for j in 0..=4 {
                let (s, c) = (TAU * j as f32 / 4.).sin_cos();
                let normal = radial * c + axis * s;
                let flax = Vec3::new(0.94, 0.78, 0.58) * (0.81 + 0.22 * c + 0.06 * sin);
                self.vertex(
                    center + normal * width,
                    normal,
                    flax,
                    Vec2::new(t * turns, j as f32 * 0.08),
                );
                if i > 0 && j > 0 {
                    self.join(5);
                }
            }
        }
    }

    fn mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uv)
        .with_inserted_indices(Indices::U32(self.indices))
    }

    fn append_to(self, source: &Mesh) -> Option<Mesh> {
        let mut detail = self.mesh();
        if source.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
            detail.generate_tangents().ok()?;
        }
        let mut mesh = source.clone();
        mesh.merge(&detail).ok()?;
        Some(mesh)
    }
}

fn swing() -> Weave {
    let mut rope = Weave::default();
    for x in [-0.38, 0.38] {
        // The hangers lean towards +Z as they descend. Bind both the upper
        // anchors under the oak crosspiece and the forks above the seat.
        rope.bind(
            Vec3::new(x, 2.414, 0.003),
            Vec3::new(x, 2.458, 0.002),
            0.023,
            0.010,
            2.25,
        );
        rope.bind(
            Vec3::new(x, 0.70, 0.069),
            Vec3::new(x, 0.746, 0.064),
            0.025,
            0.011,
            2.25,
        );
    }
    rope
}

fn mast(y: f32) -> Vec3 {
    Vec3::new(0.035, 0.024, 0.).lerp(Vec3::new(0.006, 0.292, -0.012), (y - 0.024) / 0.268)
}

fn boat() -> Weave {
    let mut reed = Weave::default();
    // The curved gunwales already exist. Whip across each rail at hull
    // stations 4 and 8, following its longitudinal slope and flare.
    for side in [-1., 1.] {
        for end in [-1., 1.] {
            let center = Vec3::new(end * 0.09167, 0.06711, side * 0.10993);
            let half = Vec3::new(1., end * 0.177, -side * end * 0.26) * 0.004;
            reed.bind(center - half, center + half, 0.0095, 0.0035, 1.);
        }
    }
    reed.bind(mast(0.106), mast(0.118), 0.009, 0.004, 1.5);
    reed.bind(mast(0.265), mast(0.274), 0.006, 0.003, 1.5);

    // The authored mast stops about 9 mm above the hull. Seat it in a
    // flared foot with a rolled lip that closes inside the mast.
    for i in 0..=8 {
        let (s, c) = (TAU * i as f32 / 8.).sin_cos();
        let out = Vec3::new(s, 0., c);
        for (j, (y, radius, lift)) in [
            (0.0135, 0.018, 0.25),
            (0.030, 0.013, 0.3),
            (0.034, 0.012, 0.8),
            (0.034, 0.005, 1.),
        ]
        .into_iter()
        .enumerate()
        {
            let n = out.lerp(Vec3::Y, lift).normalize();
            reed.vertex(
                mast(y) + out * radius,
                n,
                Vec3::splat(0.64 + 0.28 * lift),
                Vec2::new(i as f32 / 8., j as f32 * 0.12),
            );
            if i > 0 && j > 0 {
                reed.join(4);
            }
        }
    }
    reed
}

// Replace the two flat sail triangles. Turn the loose lower corner into
// the lashing and curl the blade around a raised central vein.
fn sail(source: &Mesh) -> Option<Mesh> {
    let [head, edge, tip, foot] = source.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()? else {
        return None;
    };
    let [head, edge, tip, foot] = [*head, *edge, *tip, *foot].map(Vec3::from_array);
    let foot = foot.lerp(mast(foot.y), 0.55);
    let mut leaf = Weave::default();
    let stations = [0., 0.18, 0.20, 0.36, 0.38, 0.55, 0.57, 0.735, 0.755, 0.90];
    let ribs = [0., 0.14, 0.33, 0.46, 0.5, 0.54, 0.67, 0.86, 1.];
    let stride = ribs.len() as u32;
    for (i, u) in stations.into_iter().enumerate() {
        for (j, v) in ribs.into_iter().enumerate() {
            let across = (2.0_f32 * v - 1.).abs();
            let t = u + 0.38 * u * (1. - u) * across;
            let arc = 4. * t * (1. - t);
            let rim = head.lerp(tip, t) + arc * (edge - head.lerp(tip, 0.5));
            let heel = foot.lerp(tip, t) - Vec3::Y * (arc * 0.005);
            let vein = if j == 4 { 1. } else { 0. };
            let fold = if i % 2 == 1 && i < 9 { 1. } else { 0. };
            let mut p = rim.lerp(heel, v);
            p.z += arc * (0.013 * (1. - across * across) + 0.002 * vein + 0.001 * fold);
            let tint = Vec3::new(0.78, 1.07, 0.76)
                + Vec3::new(0.82, 0.52, 0.09) * (vein + 0.22 * fold + 0.45 * across);
            leaf.vertex(p, Vec3::ZERO, tint, Vec2::new(v, t));
            if i > 0 && j > 0 {
                leaf.join(stride);
            }
        }
    }
    let last = leaf.positions.len() as u32;
    leaf.vertex(
        tip,
        Vec3::ZERO,
        Vec3::new(1.26, 0.98, 0.62),
        Vec2::new(0.5, 1.),
    );
    for i in last - stride..last - 1 {
        leaf.indices.extend([i, last, i + 1]);
    }
    let mut mesh = leaf.mesh();
    mesh.compute_smooth_normals();
    mesh.generate_tangents().ok()?;
    Some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_world::island_dressing::IslandCareKind;
    use bevy::gltf::GltfAssetLabel;

    #[test]
    fn live_playthings_target_only_the_hanging_rope_rails_and_sail() {
        let cases = [
            (
                IslandCareKind::Swing,
                &include_bytes!("../../../../assets/landscape/island-v2/props/rope_swing.glb")[..],
            ),
            (
                IslandCareKind::LeafBoat,
                &include_bytes!(
                    "../../../../assets/landscape/island-v2/props/floating_leaf_boat.glb"
                )[..],
            ),
        ];
        for (kind, glb) in cases {
            let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
            let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
            let file = format!("landscape/island-v2/props/{}.glb", kind.asset());
            let mut matched = Vec::new();
            for (mesh, node) in doc["meshes"].as_array().unwrap().iter().enumerate() {
                for (primitive, surface) in
                    node["primitives"].as_array().unwrap().iter().enumerate()
                {
                    let label = GltfAssetLabel::Primitive { mesh, primitive };
                    if let Some(target) = part(&label.from_asset(file.clone())) {
                        let material = surface["material"].as_u64().unwrap() as usize;
                        matched
                            .push((target, doc["materials"][material]["name"].as_str().unwrap()));
                    }
                }
            }
            if kind == IslandCareKind::Swing {
                assert_eq!(matched, [(Part::Hangers, "Wicker")]);
            } else {
                assert_eq!(matched, [(Part::Gunwales, "Wicker"), (Part::Sail, "Leaf")]);
            }
        }
    }
}
