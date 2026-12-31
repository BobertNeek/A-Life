//! Keep the actual face of the selected form in the small status portrait.

use super::PORTRAIT_FOV;
use crate::production_voxel_renderer::{portrait::Framing, Fvr03ProductionVoxelCamera};
use bevy::{mesh::skinning::SkinnedMesh, prelude::*};
use bevy_ferracotta::{
    ferracotta_core::{AttachmentAnchor, BodyCore, CreatureBlueprint, PartRole, SolvedCreaturePose},
    CreatureBlueprintComponent, CreatureVisualRig,
};

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct PortraitRigs<'w, 's> {
    actors: Query<'w, 's, (&'static CreatureBlueprintComponent, &'static CreatureVisualRig)>,
    skins: Query<'w, 's, &'static SkinnedMesh>,
    parents: Query<'w, 's, &'static ChildOf>,
    parts: Query<'w, 's, &'static Transform, (Without<Fvr03ProductionVoxelCamera>, Without<super::PortraitCamera>)>,
}

struct Head {
    center: Vec3,
    front: Vec3,
    radius: f32,
}

impl PortraitRigs<'_, '_> {
    // Binding a whole Studio form welds its attachments into the body. The
    // captured eye pivots still share a parent on the fitted spine. Its skin
    // matrix maps absolute bind positions, not offsets from the joint.
    fn bound_head(&self, entity: Entity, host: Transform) -> Option<Head> {
        let (skin, visual) = self.actors.get(entity).ok()?;
        let form = &skin.blueprint;
        let rig = form.design.rig.as_ref()?;
        let source = form.design.source.as_ref()?;
        let BodyCore::SdfSpine { nodes, .. } = &form.core else { return None };
        let eye = rig.bones.iter().find(|b| b.name.starts_with("eye-"))?;
        let parent = usize::from(eye.parent?);
        let pivot = source.fitted_position(rig.bones.get(parent)?.position, nodes);
        let distance = |n: &bevy_ferracotta::ferracotta_core::SpineNode| {
            Vec3::from(n.position).distance_squared(Vec3::from(pivot))
        };
        let head = nodes.iter().min_by(|a, b| distance(a).total_cmp(&distance(b)))?;
        let joints = &self.skins.get(visual.body_entity).ok()?.joints;
        // During the first breath the visual root has a temporary pivot.
        let mut model = GlobalTransform::from(host);
        let parent_entity = self.parents.get(visual.root).ok()?.parent();
        if parent_entity != entity {
            model = model.mul_transform(*self.parts.get(parent_entity).ok()?);
        }
        let model = model
            .mul_transform(*self.parts.get(visual.root).ok()?)
            .mul_transform(*self.parts.get(visual.body_entity).ok()?)
            .mul_transform(*self.parts.get(*joints.get(parent)?).ok()?);
        let center = model.transform_point(Vec3::from(head.position));
        let axes = model.affine().matrix3;
        let scale = Vec3::new(axes.x_axis.length(), axes.y_axis.length(), axes.z_axis.length());
        let radius = (scale * Vec3::from(head.stretch)).max_element() * head.radius;
        let front = model.affine().transform_vector3(Vec3::new(-0.18, 0.065, -1.0)).try_normalize()?;
        (center.is_finite() && radius.is_finite() && radius > 0.).then_some(Head { center, radius, front })
    }

    pub(in crate::production_voxel_renderer) fn follow(
        &self,
        entity: Entity,
        host: Transform,
        stage: Framing,
    ) -> Framing {
        let Some(head) = self.bound_head(entity, host) else {
            // Modular cards keep separate eyes and ears. Use the rest cage at
            // the rendered family and host scales so breathing, a stride or a
            // hand lift cannot move the camera. Keep the usual close view for
            // forms that already fit (including the smaller founders).
            let Ok((skin, rig)) = self.actors.get(entity) else { return stage };
            let BodyCore::SdfSpine { nodes, .. } = &skin.blueprint.core else { return stage };
            let Ok(root) = self.parts.get(rig.root) else { return stage };
            let scale = (host.scale * root.scale).abs();
            let height = nodes
                .iter()
                .map(|n| {
                    // As for a bound head, allow the widest radius above the centre.
                    n.position[1] * scale.y + (Vec3::from(n.stretch) * scale).max_element() * n.radius
                })
                .fold(0.0_f32, f32::max);
            // Aim a little above halfway to clear the upper notice and
            // projecting ears. At Find's 0.55 rad lens, allow about 60%
            // of the frame for the cage and keep near toes above the dock.
            let size = 0.54 * height / 0.73;
            return if size.is_finite() && size > stage.size { Framing { size, reach: 4. * size } } else { stage };
        };
        // Centre between the feet and crown. At the 0.55 rad close lens leave
        // room for the projecting ears, foreground toes and the care dock.
        let size = (head.center.y - host.translation.y + head.radius) / (2. * 0.73);
        Framing { size: stage.size.max(size), reach: stage.reach.max(3.85 * size) }
    }

    pub(super) fn ferracotta(&self, entity: Entity, host: Transform) -> Option<(Transform, f32, f32)> {
        if let Some(head) = self.bound_head(entity, host) {
            return Some(shot(head, 1.26));
        }
        let (skin, rig) = self.actors.get(entity).ok()?;
        let model = host.mul_transform(*self.parts.get(rig.root).ok()?);
        frame_face(&skin.blueprint, rig.last_pose.as_ref()?, model)
    }
}

fn frame_face(form: &CreatureBlueprint, pose: &SolvedCreaturePose, model: Transform) -> Option<(Transform, f32, f32)> {
    let BodyCore::SdfSpine { nodes, .. } = &form.core else { return None };
    if nodes.is_empty() || nodes.len() != pose.spine_positions.len() {
        return None;
    }
    // An artist can mount the eyes on any section. Use that section's solved
    // center, so blinks, gaze changes and eyelid motion cannot shake the shot.
    let section =
        form.attachments.iter().filter(|a| a.role == PartRole::VisionOrgan).find_map(|a| match &a.anchor {
            AttachmentAnchor::Cage { u, .. } => Some(u * (nodes.len() - 1) as f32),
            AttachmentAnchor::SdfSurface { spine_segment, t, .. } => Some(f32::from(*spine_segment) + t),
            _ => None,
        })?;
    let i = section.floor() as usize;
    let j = (i + 1).min(nodes.len() - 1);
    let t = section.fract();
    let a = Vec3::from(*pose.spine_positions.get(i)?);
    let b = Vec3::from(pose.spine_positions[j]);
    let center = model.transform_point(a.lerp(b, t));
    let radii = |index: usize| Vec3::from(nodes[index].stretch) * nodes[index].radius;
    let radius = (radii(i).lerp(radii(j), t) * model.scale.abs()).max_element();
    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    // Ferracotta looks down local -Z. Leave room for ears and the jaw, and
    // exclude scenery between the camera and the face where possible.
    let front = model.rotation * Vec3::new(-0.18, 0.065, -1.0).normalize();
    Some(shot(Head { center, front, radius }, 1.18))
}

fn shot(Head { center, front, radius }: Head, margin: f32) -> (Transform, f32, f32) {
    let distance = margin * radius / (PORTRAIT_FOV * 0.5).sin();
    let camera = Transform::from_translation(center + front * distance).looking_at(center, Vec3::Y);
    (camera, distance - 2.0 * radius, distance + 2.0 * radius)
}

