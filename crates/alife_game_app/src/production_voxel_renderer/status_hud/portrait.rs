//! Keep the actual face of the selected form in the small status portrait.

use super::PORTRAIT_FOV;
use bevy::prelude::*;
use bevy_ferracotta::{
    ferracotta_core::{AttachmentAnchor, BodyCore, CreatureBlueprint, PartRole, SolvedCreaturePose},
    CreatureBlueprintComponent, CreatureVisualRig,
};

pub(super) fn ferracotta(world: &World, entity: Entity, host: Transform) -> Option<(Transform, f32, f32)> {
    let skin = world.get::<CreatureBlueprintComponent>(entity)?;
    let rig = world.get::<CreatureVisualRig>(entity)?;
    let model = host.mul_transform(*world.get::<Transform>(rig.root)?);
    frame_face(&skin.blueprint, rig.last_pose.as_ref()?, model)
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
    let distance = 1.18 * radius / (PORTRAIT_FOV * 0.5).sin();
    let front = model.rotation * Vec3::new(-0.18, 0.065, -1.0).normalize();
    let camera = Transform::from_translation(center + front * distance).looking_at(center, Vec3::Y);
    Some((camera, distance - 2.0 * radius, distance + 2.0 * radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ferracotta::ferracotta_core::{solve_creature_pose, AnimationActivity, SpineSdf};

    #[test]
    fn kilnkin_portrait_keeps_eyes_and_mouth_inside_the_lens_across_forms_and_motion() {
        let mut adult =
            CreatureBlueprintComponent::from_bytes(include_bytes!("../../../assets/creatures/kilnkin.json"))
                .unwrap()
                .blueprint;
        if adult.variants.is_none() {
            adult.auto_generate_variants();
        }
        let variants = adult.variants.as_ref().unwrap();
        let forms: [(&str, &CreatureBlueprint, f32); 7] = [
            ("baby", &variants.baby, 1.0),
            ("child", &variants.baby, 1.12),
            ("adolescent", &adult, 0.88),
            ("adult", &adult, 1.0),
            ("male", &variants.male, 1.0),
            ("pregnant", &variants.pregnant, 1.0),
            ("elder", &variants.elder, 1.0),
        ];
        for (name, form, stage_scale) in forms {
            let sdf = SpineSdf::from_blueprint(form);
            let head = Vec3::from(sdf.nodes().last().unwrap().position);
            let landmarks: Vec<_> = form
                .attachments
                .iter()
                .filter(|a| matches!(a.role, PartRole::VisionOrgan | PartRole::Mouth))
                .flat_map(|a| sdf.resolve_anchor(&a.anchor, a.symmetry))
                .collect();
            assert_eq!(landmarks.len(), 3, "{name} must have two eyes and a mouth");
            for activity in [AnimationActivity::Idle, AnimationActivity::Moving, AnimationActivity::Sleeping] {
                let pose = solve_creature_pose(form, activity, 0.37, 0.9, 0.0);
                let delta = Vec3::from(*pose.spine_positions.last().unwrap()) - head;
                let model = Transform {
                    translation: Vec3::new(7.2, 1.2, -4.8),
                    rotation: Quat::from_rotation_y(2.1) * Quat::from_rotation_x(-0.15),
                    scale: Vec3::splat(0.515 * stage_scale),
                };
                let (camera, near, far) = frame_face(form, &pose, model).unwrap();
                for landmark in &landmarks {
                    let point = model.transform_point(Vec3::from(landmark.position) + delta);
                    let local = camera.rotation.inverse() * (point - camera.translation);
                    let depth = -local.z;
                    let uv = local.truncate() / (depth * (PORTRAIT_FOV * 0.5).tan());
                    assert!((near..far).contains(&depth), "{name} {activity:?} depth {depth}");
                    assert!(uv.abs().max_element() < 0.85, "{name} {activity:?} clipped at {uv:?}");
                }
            }
        }
    }
}
