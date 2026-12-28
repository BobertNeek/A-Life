//! Wordless sleep feedback, read only from the living individual's current sleep phase.
use super::live_care_feedback::{CueCamera, CuePose, CueSide};
use super::*;
use bevy::prelude::{Annulus, Query};

const MAX_CUES: usize = 8;

#[derive(Component)]
pub(super) struct SleepCue {
    root: Entity,
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    seconds: f32,
}

#[derive(Component)]
pub(super) struct SleepBubble(usize);

#[derive(Default)]
pub(super) struct SharedAssets {
    handles: Option<(Handle<Mesh>, Handle<StandardMaterial>)>,
}

fn sleeping_individual(
    frame: &LiveBrainPresentationFrame,
    root: &ProductionCreatureAssemblyRoot,
    visual: &Fvr04ProductionCreatureVisualMarker,
) -> bool {
    let (Some(object), Some(row)) = (frame.object(root.stable_id), frame.organism(root.stable_id)) else {
        return false;
    };
    visual.stable_id == root.stable_id
        && visual.organism_id == root.organism_id
        && object.id == root.stable_id
        && object.kind == WorldObjectKind::Agent
        && object.organism_id == Some(root.organism_id)
        && row.world_entity_id == root.stable_id
        && row.organism_id == root.organism_id
        && row.object.id == root.stable_id
        && row.object.kind == WorldObjectKind::Agent
        && row.object.organism_id == Some(root.organism_id)
        && row.lifecycle.is_alive()
        && matches!(
            row.sleep_phase,
            alife_core::SleepPhase::EnteringSleep
                | alife_core::SleepPhase::Consolidating
                | alife_core::SleepPhase::ForcedRecoverySleep
        )
}

// One camera-facing mesh with an amber stroke and a dark rim. The rim stays
// visible against the nursery straw without adding another draw per bubble.
fn bubble_mesh() -> Mesh {
    let band = |inner, outer, color: [f32; 4]| {
        let mut mesh = Mesh::from(Annulus::new(inner, outer));
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![color; mesh.count_vertices()]);
        mesh
    };
    let mut ring = band(0.48, 0.82, [1., 0.72, 0.29, 1.]);
    ring.merge(&band(0.82, 1., [0.04, 0.014, 0.008, 1.])).expect("matching annulus layouts");
    ring
}

fn bubble_transform(rotation: Quat, seconds: f32, index: usize) -> Transform {
    let (x, y, radius) = [(0.0, 0.0, 0.045), (0.14, 0.16, 0.065), (0.33, 0.35, 0.085)][index];
    let pulse = 1.0 + (seconds * 1.3).sin() * 0.04;
    Transform { translation: rotation * Vec3::new(x, y, 0.0) * pulse, rotation, scale: Vec3::splat(radius * pulse) }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn sync(
    mut commands: Commands,
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    roots: Query<
        (
            Entity,
            &ProductionCreatureAssemblyRoot,
            &Fvr04ProductionCreatureVisualMarker,
            &Transform,
            Option<&hearthling::HearthlingVisual>,
        ),
        Without<SleepCue>,
    >,
    cameras: Query<CueCamera<'_>, (With<Fvr03ProductionVoxelCamera>, Without<SleepCue>)>,
    mut cues: Query<(Entity, &mut SleepCue, &mut Transform, &Children), Without<ProductionCreatureAssemblyRoot>>,
    mut bubbles: Query<
        (&SleepBubble, &mut Transform),
        (Without<SleepCue>, Without<ProductionCreatureAssemblyRoot>, Without<Fvr03ProductionVoxelCamera>),
    >,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut shared: Local<SharedAssets>,
) {
    let paused = ux.as_ref().is_some_and(|u| u.settings.paused);
    let speed = ux.as_ref().map_or(1.0, |u| u.animation_speed);
    let show_cues = settings.as_deref().is_none_or(|s| s.live_preview().gameplay.care_and_sleep_cues);
    let reduced_motion = settings.as_deref().is_some_and(|s| s.live_preview().accessibility.reduced_motion);
    let camera = cameras.iter().next();

    let mut eligible = BTreeMap::new();
    if show_cues {
        if let Some(frame) = frame.as_ref() {
            for (entity, root, visual, transform, model) in &roots {
                if transform.scale.is_finite()
                    && transform.scale.abs().min_element() > f32::EPSILON
                    && sleeping_individual(&frame.current, root, visual)
                {
                    let stage = model.map_or(1., hearthling::HearthlingVisual::portrait_scale);
                    let pose = CuePose::new(transform, visual.local_bounds, stage, camera, CueSide::Sleep);
                    eligible.insert((root.stable_id.raw(), root.organism_id.raw()), (entity, pose));
                }
            }
        }
    }
    if eligible.is_empty() && cues.is_empty() {
        return;
    }
    let mut eligible: BTreeMap<_, _> = eligible.into_iter().take(MAX_CUES).collect();

    for (entity, mut cue, mut transform, children) in &mut cues {
        let key = (cue.stable_id.raw(), cue.organism_id.raw());
        if let Some((_, pose)) = eligible.get(&key).filter(|(r, _)| *r == cue.root) {
            cue.seconds = if reduced_motion {
                0.0
            } else {
                advance_fvr04_animation_phase(cue.seconds, time.delta_secs(), speed, paused)
            };
            transform.set_if_neq(pose.transform(cue.seconds));
            for child in children {
                if let Ok((b, mut tf)) = bubbles.get_mut(*child) {
                    tf.set_if_neq(bubble_transform(pose.facing, cue.seconds, b.0));
                }
            }
            eligible.remove(&key);
        } else {
            commands.entity(entity).despawn();
        }
    }
    if eligible.is_empty() {
        return;
    }
    let (mesh, material) = shared.handles.get_or_insert_with(|| {
        (meshes.add(bubble_mesh()), materials.add(StandardMaterial { unlit: true, ..default() }))
    });
    for ((stable_id, organism_id), (root, pose)) in eligible {
        commands
            .spawn((
                Name::new("Live sleeping individual: quiet bubbles"),
                SleepCue {
                    root,
                    stable_id: WorldEntityId(stable_id),
                    organism_id: OrganismId(organism_id),
                    seconds: 0.0,
                },
                pose.transform(0.0),
                Visibility::Inherited,
                bevy::picking::Pickable::IGNORE,
                ChildOf(root),
            ))
            .with_children(|parent| {
                for index in 0..3 {
                    parent.spawn((
                        SleepBubble(index),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        bubble_transform(pose.facing, 0.0, index),
                        bevy::picking::Pickable::IGNORE,
                        bevy::light::NotShadowCaster,
                        bevy::light::NotShadowReceiver,
                    ));
                }
            });
    }
}

#[cfg(test)]
mod tests;
