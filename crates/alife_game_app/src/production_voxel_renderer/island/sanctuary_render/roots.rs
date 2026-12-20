//! Seat the shared glTF root fans on the local bank when a tree changes LOD.
use super::*;
use bevy::{
    camera::primitives::MeshAabb,
    mesh::VertexAttributeValues::{Float32x3, Float32x4},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn fit(
    ready: On<bevy::world_serialization::WorldInstanceReady>,
    island: Option<Res<IslandAssets>>,
    poses: Query<&Transform>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    names: Query<&Name>,
    parts: Query<&Mesh3d>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
) {
    let (Some(island), Ok(pose)) = (island, poses.get(ready.entity)) else { return };
    for child in children.iter_descendants(ready.entity) {
        let Ok(part) = parts.get(child) else { continue };
        if !std::iter::once(child)
            .chain(parents.get(child).ok().map(ChildOf::parent))
            .any(|id| names.get(id).is_ok_and(|n| n.as_str().starts_with("Body_")))
        {
            continue;
        }
        let Some(mesh) = meshes.get(&part.0).and_then(|s| conform(s, pose, &island.surface)) else { continue };
        if let Some(bounds) = mesh.get_aabb() {
            commands.entity(child).insert((Mesh3d(meshes.add(mesh)), bounds));
        }
    }
}

fn conform(source: &Mesh, pose: &Transform, ground: &alife_world::TerrainSurface) -> Option<Mesh> {
    let Float32x3(pts) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
    let (mut mesh, mut fitted) = (source.clone(), pts.clone());
    let mut colors = match mesh.attribute_mut(Mesh::ATTRIBUTE_COLOR) {
        Some(Float32x4(t)) => Some(t),
        _ => None,
    };
    for (i, p) in fitted.iter_mut().enumerate() {
        let t = ((p[1] - 0.25) / 0.90).clamp(0., 1.);
        if t >= 1. {
            continue;
        }
        let w = pose.transform_point(Vec3::from_array(*p));
        let grade = (ground.bed_height(w.x, w.z)? - pose.translation.y) / pose.scale.y;
        let depth = 0.067 + 0.075 * (Vec2::new(p[0], p[2]).length() - 0.78).max(0.).powi(2);
        p[1] += (grade - depth) * (1. - t * t * (3. - 2. * t));
        if let Some(tints) = &mut colors {
            let k = 0.46 + ((p[1] - grade) / 0.40).clamp(0., 1.) * 0.54;
            for ch in &mut tints[i][..3] {
                *ch *= k;
            }
        }
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, fitted);
    mesh.compute_normals();
    Some(mesh)
}
