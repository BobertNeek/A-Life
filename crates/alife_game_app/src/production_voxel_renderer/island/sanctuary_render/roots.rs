//! Seat the shared glTF root fans on the local bank when a tree changes LOD.
use super::*;
use bevy::{
    camera::primitives::MeshAabb,
    mesh::VertexAttributeValues::{Float32x3, Float32x4},
};

#[allow(
    clippy::too_many_arguments,
    reason = "Independent scene, terrain and mesh queries"
)]
pub(super) fn fit(
    ready: On<bevy::scene::SceneInstanceReady>,
    island: Option<Res<IslandAssets>>,
    poses: Query<&Transform>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    names: Query<&Name>,
    parts: Query<&Mesh3d>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
) {
    let (Some(island), Ok(pose)) = (island, poses.get(ready.entity)) else {
        return;
    };
    // The sanctuary exporter bakes tree parts in tree-local coordinates.
    // Body includes the root bark and its matching thin strips of moss.
    // Keep the large Wood and Canopy meshes shared between instances.
    for child in children.iter_descendants(ready.entity) {
        let Ok(part) = parts.get(child) else { continue };
        if !std::iter::once(child)
            .chain(parents.get(child).ok().map(ChildOf::parent))
            .any(|id| {
                names
                    .get(id)
                    .is_ok_and(|name| name.as_str().starts_with("Body_"))
            })
        {
            continue;
        }
        let Some(mesh) = meshes
            .get(&part.0)
            .and_then(|source| conform(source, pose, &island.surface))
        else {
            continue;
        };
        if let Some(bounds) = mesh.compute_aabb() {
            commands
                .entity(child)
                .insert((Mesh3d(meshes.add(mesh)), bounds));
        }
    }
}

fn conform(source: &Mesh, pose: &Transform, ground: &alife_world::TerrainSurface) -> Option<Mesh> {
    let Float32x3(points) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else {
        return None;
    };
    let mut mesh = source.clone();
    let mut fitted = points.clone();
    let mut colors = match mesh.attribute_mut(Mesh::ATTRIBUTE_COLOR) {
        Some(Float32x4(tints)) => Some(tints),
        _ => None,
    };
    for (i, p) in fitted.iter_mut().enumerate() {
        // Pine, cypress and willow also carry trunk vertices in Body.
        // Fade the bend out above the flare so branches stay on their sockets.
        let t = ((p[1] - 0.25) / 0.90).clamp(0., 1.);
        if t >= 1. {
            continue;
        }
        let world = pose.transform_point(Vec3::from_array(*p));
        let bed = ground.bed_height(world.x, world.z)?;
        let grade = (bed - pose.translation.y) / pose.scale.y;
        // Dip the long, straight tips underground. Use the same envelope for
        // moss and bark, including where a chord spans two terrain cells.
        let radius = Vec2::new(p[0], p[2]).length();
        let depth = 0.067 + 0.075 * (radius - 0.78).max(0.).powi(2);
        p[1] += (grade - depth) * (1. - t * t * (3. - 2. * t));
        // Bake contact darkening into the existing linear vertex tint.
        if let Some(tints) = &mut colors {
            let contact = ((p[1] - grade) / 0.40).clamp(0., 1.);
            for channel in &mut tints[i][..3] {
                *channel *= 0.46 + contact * 0.54;
            }
        }
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, fitted);
    mesh.compute_normals();
    Some(mesh)
}
