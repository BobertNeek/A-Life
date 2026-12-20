//! Soft contact under each planted foot. Driven by the existing solved pose,
//! including turntable rotation, without touching a creature mesh or save.
use super::*;

#[derive(Component)]
pub(in crate::editor) struct Contacts {
    mesh: Handle<Mesh>,
    mask: Handle<Image>,
    spots: Vec<Entity>,
}

#[derive(Component)]
pub(in crate::editor) struct Spot;

pub(super) fn setup(commands: &mut Commands, meshes: &mut Assets<Mesh>, images: &mut Assets<Image>) {
    let mut rgba = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128 {
        for x in 0..128 {
            let d = (Vec2::new(x as f32, y as f32) - 63.5).length() / 64.;
            let t = (1. - d * d).max(0.);
            rgba.extend([4, 2, 4, (237. * t.powi(3)) as u8]);
        }
    }
    commands.spawn((
        Stage,
        Transform::IDENTITY,
        Visibility::Inherited,
        Contacts {
            mesh: meshes.add(Plane3d::default().mesh().size(2., 2.)),
            mask: images.add(ui::image(128, 128, rgba)),
            spots: Vec::new(),
        },
    ));
}

pub(in crate::editor) fn update(
    mut commands: Commands,
    mut stage: Query<(Entity, &mut Contacts, &Visibility), Without<Spot>>,
    mut spots: Query<(&mut Transform, &MeshMaterial3d<StandardMaterial>, &mut Visibility), With<Spot>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    subject: Query<
        (&CreatureBlueprintComponent, &crate::runtime::CreatureVisualRig, &CreatureAnimationDriver, &GlobalTransform),
        With<StudioCreatureRoot>,
    >,
) {
    let Ok((root, mut pool, visible)) = stage.single_mut() else { return };
    if *visible == Visibility::Hidden {
        return;
    }
    let Ok((bp, rig, driver, world)) = subject.single() else { return };
    let Some(pose) = &rig.last_pose else { return };
    let model = world.affine() * crate::runtime::visual_transform(driver, pose).compute_affine();
    let mut used = 0;
    for limb in &pose.limbs {
        if limb.role != ferracotta_core::PartRole::LocomotionLimb {
            continue;
        }
        let Some(a) = bp.blueprint.attachments.iter().find(|a| a.id == limb.attachment_id) else { continue };
        let Some(end) = a.limb_chain.as_ref().and_then(|c| c.segments.last()) else { continue };
        let Some(tip) = limb.joints.last() else { continue };
        let radius = end.end_radius * a.scale.iter().sum::<f32>() / 3.;
        let r = radius * model.matrix3.y_axis.length();
        let at = model.transform_point3(Vec3::from_array(*tip) + Vec3::NEG_Z * radius * 0.58);
        let lift = ((at.y - r) / r.max(0.001)).clamp(0., 1.);
        let spread = ((2.85 + lift) * r).min(0.761 - at.xz().length());
        if spread <= 0. || lift >= 1. {
            continue;
        }
        let tf = Transform::from_xyz(at.x, 0.0008, at.z).with_scale(Vec3::splat(spread));
        let color = Color::WHITE.with_alpha(1. - lift);
        if let Some(&id) = pool.spots.get(used) {
            if let Ok((mut pos, handle, mut visibility)) = spots.get_mut(id) {
                visibility.set_if_neq(Visibility::Inherited);
                pos.set_if_neq(tf);
                if materials.get(&handle.0).is_some_and(|m| m.base_color != color) {
                    if let Some(mut mat) = materials.get_mut(&handle.0) {
                        mat.base_color = color;
                    }
                }
            }
        } else {
            let mat = materials.add(StandardMaterial {
                base_color: color,
                base_color_texture: Some(pool.mask.clone()),
                unlit: true,
                alpha_mode: AlphaMode::Blend,
                ..default()
            });
            let id = commands
                .spawn((
                    Spot,
                    Mesh3d(pool.mesh.clone()),
                    MeshMaterial3d(mat),
                    tf,
                    NotShadowCaster,
                    NotShadowReceiver,
                    ChildOf(root),
                ))
                .id();
            pool.spots.push(id);
        }
        used += 1;
    }
    // Keep the same tiny pool through the airborne portion of the gait.
    for id in &pool.spots[used..] {
        if let Ok((_, _, mut visibility)) = spots.get_mut(*id) {
            visibility.set_if_neq(Visibility::Hidden);
        }
    }
}
