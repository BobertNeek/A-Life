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

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{ecs::system::RunSystemOnce, mesh::VertexAttributeValues};
    use bevy_ferracotta::{
        ferracotta_core::{solve_creature_pose, AnimationActivity, SpineSdf},
        CreatureAnimationDriver, RenderTier,
    };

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

    fn rig_app() -> App {
        use bevy::{asset::AssetPlugin, mesh::skinning::SkinnedMeshInverseBindposes};
        use bevy_ferracotta::{ferracotta_core::MeshConfig, FerracottaRuntimePlugin};

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<Mesh>()
            .init_asset::<SkinnedMeshInverseBindposes>()
            .init_asset::<Shader>()
            .init_asset::<StandardMaterial>()
            .init_asset::<Image>()
            .add_plugins(FerracottaRuntimePlugin { mesh_config: MeshConfig::INTERACTIVE });
        app
    }

    // Ears use rigid meshes. Feet and welded forms use skinning.
    // Ferracotta joints already include the inverse bind.
    fn posed_vertices(world: &World, piece: Entity) -> impl Iterator<Item = (Vec3, [u16; 4], [f32; 4])> + '_ {
        let mesh = world.resource::<Assets<Mesh>>().get(world.get::<Mesh3d>(piece).unwrap()).unwrap();
        let points = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().as_float3().unwrap();
        let model = world.get::<GlobalTransform>(piece).unwrap();
        let skin = world.get::<SkinnedMesh>(piece).map(|skin| {
            let Some(VertexAttributeValues::Uint16x4(ids)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) else {
                panic!()
            };
            let Some(VertexAttributeValues::Float32x4(weights)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) else {
                panic!()
            };
            let joints: Vec<_> = skin.joints.iter().map(|&id| world.get::<GlobalTransform>(id).unwrap()).collect();
            (ids, weights, joints)
        });
        points.iter().enumerate().map(move |(i, &p)| {
            let Some((ids, weights, joints)) = &skin else {
                return (model.transform_point(Vec3::from(p)), [0; 4], [0.; 4]);
            };
            let point: Vec3 = ids[i]
                .into_iter()
                .zip(weights[i])
                .map(|(id, weight)| joints[id as usize].transform_point(Vec3::from(p)) * weight)
                .sum();
            (point, ids[i], weights[i])
        })
    }

    #[test]
    fn find_fits_stock_newborn_attachments_and_preserves_the_founder_close_up() {
        use crate::production_voxel_renderer::{
            camera_navigation, field_portrait, hearthling, island, portrait_heading, portrait_zoom,
        };
        use alife_world::CreatureAppearanceGenome;
        use bevy_ferracotta::CreatureAttachmentMesh;

        let mut lens = Projection::Perspective(default());
        camera_navigation::frame_creature(&mut lens);
        let Projection::Perspective(lens) = lens else { unreachable!() };
        let founder = CreatureBlueprintComponent::from_bytes(include_bytes!("../../../assets/creatures/kilnkin.json"))
            .unwrap()
            .blueprint;
        // Reproduce the founder and fired male's host scales (mass genes 9 and 2).
        for (mut adult, relative, seed) in [(founder, 0.70, 87), (CreatureBlueprint::preset_kilnivore(), 1., 8)] {
            // The fired card is unbound. Family scale comes from the adult,
            // even while the renderer shows the baby cage and its own parts.
            let height = SpineSdf::from_blueprint(&adult)
                .nodes()
                .iter()
                .map(|n| n.position[1] + n.radius * n.stretch[1])
                .fold(0.0_f32, f32::max);
            if adult.variants.is_none() {
                adult.auto_generate_variants();
            }
            let baby = *adult.variants.unwrap().baby;
            let mut app = rig_app();
            let host = Transform::from_rotation(hearthling::body_rotation(0.))
                .with_scale(hearthling::scale(CreatureAppearanceGenome::founder_for_species(0, seed)));
            let driver = CreatureAnimationDriver {
                paused: true,
                time_sec: 0.37,
                visual_scale: relative * 1.05 / height,
                turntable_yaw: std::f32::consts::PI,
                ..default()
            };
            let entity =
                app.world_mut().spawn((host, CreatureBlueprintComponent::new(baby), driver, RenderTier::Near)).id();
            app.update();
            app.update();
            let stage = Framing::from(0.58);
            let fit =
                app.world_mut().run_system_once(move |rigs: PortraitRigs| rigs.follow(entity, host, stage)).unwrap();
            if relative < 1. {
                assert_eq!((fit.size, fit.reach), (stage.size, stage.reach));
                continue;
            }
            let body = host.translation;
            let field = island::field_view(body);
            let heading = portrait_heading(field, body, 0., fit, &[], |_, _| false);
            let camera = field_portrait(field, body, heading, fit, portrait_zoom(lens.fov));
            let world = app.world();
            let root = world.get::<CreatureVisualRig>(entity).unwrap().root;
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut parts = std::collections::BTreeSet::new();
            for &piece in world.get::<Children>(root).unwrap() {
                if world.get::<Mesh3d>(piece).is_none() {
                    continue;
                }
                if let Some(part) = world.get::<CreatureAttachmentMesh>(piece) {
                    parts.insert(part.attachment_id);
                }
                for (point, ..) in posed_vertices(world, piece) {
                    let view = camera.rotation.inverse() * (point - camera.translation);
                    let ndc = view.truncate() / (-view.z * (0.5 * lens.fov).tan());
                    assert!(view.z < 0. && ndc.x.abs() < 16. / 9.);
                    lo = lo.min(ndc.y);
                    hi = hi.max(ndc.y);
                }
            }
            assert!(parts.contains(&2) && parts.contains(&5), "missing ears or feet");
            assert!(lo > -0.83 && hi < 0.77 && hi - lo > 1., "Find silhouette {lo}..{hi}");
        }
    }

    #[test]
    fn bound_studio_newborn_fits_follow_and_shows_its_face_in_the_status_portrait() {
        use crate::production_voxel_renderer::{field_portrait, hearthling, island};
        use bevy_ferracotta::ferracotta_core::rig;

        // Same whole-form bind and growth as a Studio card. In particular,
        // the baby shares the adult mesh but fits it to a different cage.
        let mut adult = CreatureBlueprint::preset_kilnivore();
        rig::apply(&mut adult, &rig::Change::Bind { body_only: false }).unwrap();
        adult.auto_generate_variants();
        let height = SpineSdf::from_blueprint(&adult)
            .nodes()
            .iter()
            .map(|n| n.position[1] + n.radius * n.stretch[1])
            .fold(0.0_f32, f32::max);
        let baby = *adult.variants.unwrap().baby;
        assert!(baby.attachments.is_empty());
        let bones = &baby.design.rig.as_ref().unwrap().bones;
        let facial: Vec<_> = bones
            .iter()
            .enumerate()
            .filter(|(_, b)| b.name.starts_with("eye-") || b.name.starts_with("mouth-"))
            .map(|(i, _)| i as u16)
            .collect();
        assert!(facial.len() >= 3);
        let yaw = 0.8;
        let host = Transform::from_rotation(hearthling::body_rotation(yaw)).with_scale(hearthling::scale(default()));
        let mut app = rig_app();
        let entity = app.world_mut().spawn((host, CreatureBlueprintComponent::new(baby), RenderTier::Near)).id();
        for activity in [AnimationActivity::Idle, AnimationActivity::Moving, AnimationActivity::Signaling] {
            app.world_mut().entity_mut(entity).insert(CreatureAnimationDriver {
                activity,
                time_sec: 0.37,
                paused: true,
                visual_scale: 1.05 / height,
                turntable_yaw: std::f32::consts::PI,
                ..default()
            });
            app.update();
            app.update();
            let (fit, (camera, near, far)) = app
                .world_mut()
                .run_system_once(move |rigs: PortraitRigs| {
                    (rigs.follow(entity, host, 0.58.into()), rigs.ferracotta(entity, host).unwrap())
                })
                .unwrap();
            let body = host.translation;
            let field = island::field_view(body);
            assert_eq!(field_portrait(field, body, yaw, fit, 0.), field);
            let follow = field_portrait(field, body, yaw + 0.43, fit, 1.);
            let world = app.world();
            let mesh_entity = world.get::<CreatureVisualRig>(entity).unwrap().body_entity;
            let mut seen = vec![false; facial.len()];
            let mut height_range = (f32::INFINITY, f32::NEG_INFINITY);
            for (point, ids, weights) in posed_vertices(world, mesh_entity) {
                let view = follow.rotation.inverse() * (point - follow.translation);
                let ndc = view.truncate() / (-view.z * 0.275_f32.tan());
                assert!(view.z < 0. && ndc.x.abs() < 16. / 9.);
                height_range = (height_range.0.min(ndc.y), height_range.1.max(ndc.y));
                for (id, weight) in ids.into_iter().zip(weights) {
                    if weight <= 0.5 {
                        continue;
                    }
                    let Some(index) = facial.iter().position(|&bone| bone == id) else { continue };
                    seen[index] = true;
                    let local = camera.rotation.inverse() * (point - camera.translation);
                    let uv = local.truncate() / (-local.z * (PORTRAIT_FOV * 0.5).tan());
                    assert!((near..far).contains(&-local.z) && uv.abs().max_element() < 1., "{activity:?} {uv:?}");
                }
            }
            assert!(seen.iter().all(|&hit| hit), "missing eye or mouth geometry: {seen:?}");
            // Keep the silhouette between the top notice and bottom dock at
            // 1080p, and still fill at least half the screen on Find.
            let (lo, hi) = height_range;
            assert!(lo > -0.83 && hi < 0.78 && hi - lo > 1., "{activity:?} {height_range:?}");
        }
    }
}
