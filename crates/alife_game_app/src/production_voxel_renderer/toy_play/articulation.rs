//! Transfer the care projection's strike angle to the hanging parts only.
use super::*;
use bevy::{
    gltf::GltfMaterialName,
    mesh::{Indices, VertexAttributeValues},
    scene::SceneInstanceReady,
    transform::TransformSystems,
};
use live_food_projection::CareArt;

pub(super) fn install(app: &mut App) {
    app.add_observer(articulate)
        .add_systems(PostUpdate, swing.before(TransformSystems::Propagate));
}

#[derive(Component)]
struct Hinge {
    pivot: Vec3,
    moving: Vec<Entity>,
}

// The exporter batches the seat or wooden pipes together with the braces.
// Separate their indices once, retaining every triangle and material attribute.
fn split_timber(mesh: &Mesh) -> Option<(Mesh, Mesh)> {
    let VertexAttributeValues::Float32x3(points) =
        mesh.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()?
    else {
        return None;
    };
    let indices: Vec<_> = mesh.try_indices().ok()?.iter().collect();
    let mut braces = Vec::new();
    let mut hanging = Vec::new();
    for face in indices.chunks_exact(3) {
        // The lower brace caps sit outboard, the upper caps meet the crossbar.
        // All hanging timber lies within |x| <= 0.606 and below y = 1.89 m.
        let fixed = face
            .iter()
            .any(|&i| points[i][0].abs() > 0.75 || points[i][1] > 2.);
        let target = if fixed { &mut braces } else { &mut hanging };
        target.extend(face.iter().map(|&i| i as u32));
    }
    if braces.is_empty() || hanging.is_empty() {
        return None;
    }
    Some((
        mesh.clone().with_inserted_indices(Indices::U32(braces)),
        mesh.clone().with_inserted_indices(Indices::U32(hanging)),
    ))
}

fn articulate(
    ready: On<SceneInstanceReady>,
    art: Query<&SceneRoot, With<CareArt>>,
    children: Query<&Children>,
    parts: Query<(
        &GltfMaterialName,
        &Mesh3d,
        &MeshMaterial3d<StandardMaterial>,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
) {
    let Ok(scene) = art.get(ready.entity) else {
        return;
    };
    let Some(path) = scene.0.path() else { return };
    let pivot = match path.path().file_name().and_then(|name| name.to_str()) {
        Some("rope_swing.glb") => Vec3::new(0., 2.56, 0.),
        Some("wind_chime_arch.glb") => Vec3::new(0., 2.12, -0.02),
        _ => return,
    };
    let mut moving = Vec::new();
    for id in children.iter_descendants(ready.entity) {
        let Ok((name, mesh, material)) = parts.get(id) else {
            continue;
        };
        match name.0.as_str() {
            // Keep the original rope entity so its additional bindings follow it.
            "Wicker" | "Brass" => moving.push(id),
            "Timber" => {
                let Some((fixed, loose)) = meshes.get(&mesh.0).and_then(split_timber) else {
                    return;
                };
                commands.entity(id).insert(Mesh3d(meshes.add(fixed)));
                moving.push(
                    commands
                        .spawn((
                            ChildOf(id),
                            Mesh3d(meshes.add(loose)),
                            material.clone(),
                            bevy::picking::Pickable::IGNORE,
                        ))
                        .id(),
                );
            }
            _ => {}
        }
    }
    commands
        .entity(ready.entity)
        .insert(Hinge { pivot, moving });
}

fn swing(
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    mut art: Query<(&mut Transform, Ref<Hinge>), With<CareArt>>,
    mut parts: Query<&mut Transform, Without<CareArt>>,
) {
    let projected = frame.is_some_and(|frame| frame.is_changed());
    for (mut pose, hinge) in &mut art {
        // A paused frame already holds the corrected yaw. Don't interpret it
        // as a new zero strike until the world publishes another pose.
        if !projected && !hinge.is_added() {
            continue;
        }
        let (yaw, _, angle) = pose.rotation.to_euler(EulerRot::YXZ);
        if angle != 0. {
            pose.rotation = Quat::from_rotation_y(yaw);
        }
        let rotation = Quat::from_rotation_x(angle);
        let local = Transform::from_translation(hinge.pivot - rotation * hinge.pivot)
            .with_rotation(rotation);
        for &part in &hinge.moving {
            if let Ok(mut transform) = parts.get_mut(part) {
                transform.set_if_neq(local);
            }
        }
    }
}
