//! Keep the actual face of the selected form in the small status portrait.
use super::PORTRAIT_FOV;
use crate::production_voxel_renderer::{portrait::Framing, VoxelCamera};
use bevy::{mesh::skinning::SkinnedMesh, prelude::*};
use bevy_ferracotta::{
    ferracotta_core::{AttachmentAnchor, BodyCore, CreatureBlueprint, PartRole, SolvedCreaturePose},
    CreatureBlueprintComponent, CreatureVisualRig,
};

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct PortraitRigs<'w, 's> {
    actors: Query<'w, 's, (&'static CreatureBlueprintComponent, &'static CreatureVisualRig)>,
    attachments: Query<
        'w,
        's,
        (
            Entity,
            &'static ChildOf,
            &'static bevy_ferracotta::CreatureAttachmentMesh,
            &'static bevy::camera::primitives::Aabb,
        ),
    >,
    skins: Query<'w, 's, &'static SkinnedMesh>,
    parents: Query<'w, 's, &'static ChildOf>,
    parts: Query<'w, 's, &'static Transform, (Without<VoxelCamera>, Without<super::PortraitCamera>)>,
}

struct Head {
    center: Vec3,
    front: Vec3,
    radius: f32,
}

impl PortraitRigs<'_, '_> {
    // Captured eye pivots share a spine parent whose skin matrix maps absolute bind positions.
    fn bound_head(&self, entity: Entity, host: Transform) -> Option<Head> {
        let (skin, visual) = self.actors.get(entity).ok()?;
        let form = &skin.blueprint;
        let (rig, source) = (form.design.rig.as_ref()?, form.design.source.as_ref()?);
        let BodyCore::SdfSpine { nodes, .. } = &form.core else { return None };
        let parent = usize::from(rig.bones.iter().find(|b| b.name.starts_with("eye-"))?.parent?);
        let pivot = Vec3::from(source.fitted_position(rig.bones.get(parent)?.position, nodes));
        let head = nodes.iter().min_by(|a, b| {
            Vec3::from(a.position).distance_squared(pivot).total_cmp(&Vec3::from(b.position).distance_squared(pivot))
        })?;
        let joints = &self.skins.get(visual.body_entity).ok()?.joints;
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
            let Ok((skin, rig)) = self.actors.get(entity) else { return stage };
            let BodyCore::SdfSpine { nodes, .. } = &skin.blueprint.core else { return stage };
            let Ok(root) = self.parts.get(rig.root) else { return stage };
            let scale = (host.scale * root.scale).abs();
            let height = nodes
                .iter()
                .map(|n| n.position[1] * scale.y + (Vec3::from(n.stretch) * scale).max_element() * n.radius)
                .fold(0.0_f32, f32::max);
            let size = 0.54 * height / 0.73;
            return if size.is_finite() && size > stage.size { Framing { size, reach: 4. * size } } else { stage };
        };
        let size = (head.center.y - host.translation.y + head.radius) / (2. * 0.73);
        Framing { size: stage.size.max(size), reach: stage.reach.max(3.85 * size) }
    }

    pub(super) fn ferracotta(&self, entity: Entity, host: Transform) -> Option<(Transform, f32, f32)> {
        if let Some(head) = self.bound_head(entity, host) {
            return Some(shot(head, 1.26));
        }
        let (skin, rig) = self.actors.get(entity).ok()?;
        let model = host.mul_transform(*self.parts.get(rig.root).ok()?);
        // Eyes mounted on a separate sculpt sit above the neck joint. Use
        // the animated parent mesh, including the artist's offset and scale.
        if let Some(face) = skin.blueprint.attachments.iter().find_map(|part| {
            if part.role != PartRole::VisionOrgan {
                return None;
            }
            match part.anchor {
                AttachmentAnchor::PartSurface { parent_attachment_id, .. } => Some(parent_attachment_id),
                _ => None,
            }
        }) {
            if let Some((piece, _, _, bounds)) = self.attachments.iter().find(|(_, parent, part, _)| {
                parent.parent() == rig.root && part.attachment_id == face && !part.mirrored
            }) {
                let pose = model.mul_transform(*self.parts.get(piece).ok()?);
                let center = pose.transform_point(Vec3::from(bounds.center));
                let radius = (Vec3::from(bounds.half_extents) * pose.scale.abs()).max_element();
                let front = model.rotation * Vec3::new(-0.18, 0.065, -1.).normalize();
                if center.is_finite() && radius.is_finite() && radius > 0. {
                    return Some(shot(Head { center, front, radius }, 1.34));
                }
            }
        }
        frame_face(&skin.blueprint, rig.last_pose.as_ref()?, model)
    }
}

fn frame_face(form: &CreatureBlueprint, pose: &SolvedCreaturePose, model: Transform) -> Option<(Transform, f32, f32)> {
    let BodyCore::SdfSpine { nodes, .. } = &form.core else { return None };
    if nodes.is_empty() || nodes.len() != pose.spine_positions.len() {
        return None;
    }
    let section =
        form.attachments.iter().filter(|a| a.role == PartRole::VisionOrgan).find_map(|a| match &a.anchor {
            AttachmentAnchor::Cage { u, .. } => Some(u * (nodes.len() - 1) as f32),
            AttachmentAnchor::SdfSurface { spine_segment, t, .. } => Some(f32::from(*spine_segment) + t),
            _ => None,
        })?;
    let i = section.floor() as usize;
    let j = (i + 1).min(nodes.len() - 1);
    let t = section.fract();
    let center =
        model.transform_point(Vec3::from(*pose.spine_positions.get(i)?).lerp(Vec3::from(pose.spine_positions[j]), t));
    let radii = |idx: usize| Vec3::from(nodes[idx].stretch) * nodes[idx].radius;
    let radius = (radii(i).lerp(radii(j), t) * model.scale.abs()).max_element();
    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    let front = model.rotation * Vec3::new(-0.18, 0.065, -1.0).normalize();
    Some(shot(Head { center, front, radius }, 1.18))
}

fn shot(Head { center, front, radius }: Head, margin: f32) -> (Transform, f32, f32) {
    let distance = margin * radius / (PORTRAIT_FOV * 0.5).sin();
    let camera = Transform::from_translation(center + front * distance).looking_at(center, Vec3::Y);
    (camera, distance - 2.0 * radius, distance + 2.0 * radius)
}
