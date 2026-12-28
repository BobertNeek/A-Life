//! Soft contact under each planted foot. Driven by the existing solved pose,
//! including turntable rotation, without touching a creature mesh or save.
use super::*;

#[derive(Component)]
pub(in crate::editor) struct Contacts {
    mesh: Handle<Mesh>,
    mask: Handle<Image>,
    spots: Vec<Entity>,
    pub(super) skin: Vec<Footprint>,
}

/// In a captured mesh the old tips and radii no longer describe the feet.
/// Give each joint one contact patch. Vertices near the stand count most so
/// the shadow rolls across a paw instead of jumping to the lowest toe.
#[derive(Default)]
pub(super) struct Footprint {
    xz: Vec2,
    squared: f32,
    mass: f32,
    low: Option<f32>,
}

impl Footprint {
    pub(super) const REACH: f32 = 0.055;

    pub(super) fn sample(&mut self, p: Vec3, floor: f32) {
        let weight = (1. - (p.y - floor) / Self::REACH).clamp(0., 1.).powi(2);
        if weight > 0. {
            self.xz += p.xz() * weight;
            self.squared += p.xz().length_squared() * weight;
            self.mass += weight;
            self.low = Some(self.low.map_or(p.y, |y| y.min(p.y)));
        }
    }

    fn spot(&self, floor: f32) -> Option<(Vec2, f32, f32)> {
        let lift = ((self.low? - floor) / Self::REACH).clamp(0., 1.);
        let at = self.xz / self.mass;
        let width = (self.squared / self.mass - at.length_squared()).max(0.).sqrt();
        let radius = (width * 1.5).clamp(0.022, 0.085);
        Some((at, radius, lift))
    }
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
        game::Owned,
        Stage(0.),
        Transform::IDENTITY,
        Visibility::Inherited,
        Contacts {
            mesh: meshes.add(Plane3d::default().mesh().size(2., 2.)),
            mask: images.add(ui::image(128, 128, rgba)),
            spots: Vec::new(),
            skin: Vec::new(),
        },
    ));
}

type Subject<'a> = (
    &'a CreatureBlueprintComponent,
    &'a crate::runtime::CreatureVisualRig,
    &'a CreatureAnimationDriver,
    &'a Transform,
    Option<&'a crate::runtime::PlacementPreview>,
);

pub(in crate::editor) fn update(
    mut commands: Commands,
    mut stage: Query<(Entity, &mut Contacts, &Visibility, &Transform), Without<Spot>>,
    mut spots: Query<(&mut Transform, &MeshMaterial3d<StandardMaterial>, &mut Visibility), With<Spot>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    subject: Query<Subject, (With<StudioCreatureRoot>, Without<Spot>)>,
) {
    let Ok((root, mut pool, visible, platform)) = stage.single_mut() else { return };
    if *visible == Visibility::Hidden {
        return;
    }
    let Ok((bp, rig, driver, world, preview)) = subject.single() else { return };
    let Some(pose) = &rig.last_pose else { return };
    let bp = preview.map_or(&bp.blueprint, |p| p.0.as_ref());
    let mut model = world.compute_affine() * crate::runtime::visual_transform(driver, pose).compute_affine();
    model.translation.y -= platform.translation.y;
    let mut used = 0;
    let limbs = pose.limbs.iter().filter_map(|limb| {
        if limb.role != ferracotta_core::PartRole::LocomotionLimb {
            return None;
        }
        let a = bp.attachments.iter().find(|a| a.id == limb.attachment_id)?;
        let end = a.limb_chain.as_ref()?.segments.last()?;
        let tip = limb.joints.last()?;
        let radius = end.end_radius * a.scale.iter().sum::<f32>() / 3.;
        let r = radius * model.matrix3.y_axis.length();
        let at = model.transform_point3(Vec3::from_array(*tip) + Vec3::NEG_Z * radius * 0.58);
        let lift = ((at.y - r) / r.max(0.001)).clamp(0., 1.);
        Some((at.xz(), r, lift))
    });
    let pool = &mut *pool;
    let surface = pool.skin.iter().filter_map(|patch| patch.spot(platform.translation.y));
    for (at, r, lift) in limbs.chain(surface) {
        let radial = at.length();
        let edge = 0.761 - radial;
        let spread = ((2.85 + lift) * r).min(edge);
        if spread <= 0. || lift >= 1. || radial > 0.765 {
            continue;
        }
        let tf = Transform::from_xyz(at.x, 0.0008, at.y).with_scale(Vec3::splat(spread));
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
                    Visibility::Inherited,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RenderTier;
    use bevy::ecs::system::RunSystemOnce;

    #[test]
    fn a_lifted_patch_fades_and_the_center_follows_the_low_toes() {
        let mut patch = Footprint::default();
        let y = 0.24;
        patch.sample(Vec3::new(0., y, 0.), y);
        patch.sample(Vec3::new(0.05, y, 0.), y);
        patch.sample(Vec3::new(0.35, y + 0.2, 0.), y);
        let (at, radius, lift) = patch.spot(y).unwrap();
        assert!((at.x - 0.025).abs() < 1e-5 && radius > 0.03 && lift == 0.);
        let half = patch.spot(y - Footprint::REACH * 0.5).unwrap().2;
        assert!((half - 0.5).abs() < 1e-5);
        assert_eq!(patch.spot(y - 0.1).unwrap().2, 1.);
    }

    #[test]
    fn contact_spots_hide_beyond_plinth_radius() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<Mesh>()
            .init_asset::<bevy::mesh::skinning::SkinnedMeshInverseBindposes>()
            .init_asset::<Shader>()
            .init_asset::<StandardMaterial>()
            .init_asset::<Image>()
            .add_plugins(crate::FerracottaRuntimePlugin { mesh_config: ferracotta_core::MeshConfig::INTERACTIVE });
        app.world_mut()
            .run_system_once(|mut c: Commands, mut m: ResMut<Assets<Mesh>>, mut img: ResMut<Assets<Image>>| {
                setup(&mut c, &mut m, &mut img);
            })
            .unwrap();
        let actor = app
            .world_mut()
            .spawn((
                StudioCreatureRoot,
                CreatureBlueprintComponent::new(ferracotta_core::CreatureBlueprint::preset_biped()),
                CreatureAnimationDriver::default(),
                Transform::IDENTITY,
                RenderTier::Near,
            ))
            .id();
        app.update();
        app.update();
        app.world_mut().run_system_once(update).unwrap();
        let centered_spots = app
            .world_mut()
            .query_filtered::<&Visibility, With<Spot>>()
            .iter(app.world())
            .filter(|v| **v != Visibility::Hidden)
            .count();
        assert!(centered_spots >= 2, "centered biped should cast contact spots on plinth");

        // Whole-form binding consumes the limb attachments. The two visible
        // feet must keep casting separate shadows from the skinned surface.
        let mut bound = app.world().get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        ferracotta_core::rig::apply(&mut bound, &ferracotta_core::rig::Change::Bind { body_only: false }).unwrap();
        assert!(bound.attachments.is_empty());
        app.world_mut().entity_mut(actor).insert(CreatureBlueprintComponent::new(bound));
        app.update();
        app.update();
        app.world_mut().run_system_once(super::super::floor::seat).unwrap();
        app.world_mut().run_system_once(update).unwrap();
        let planted: Vec<_> = app
            .world_mut()
            .query_filtered::<(&Transform, &Visibility), With<Spot>>()
            .iter(app.world())
            .filter(|(_, v)| **v != Visibility::Hidden)
            .map(|(t, _)| t.translation.x)
            .collect();
        assert!(planted.iter().any(|&x| x < -0.01) && planted.iter().any(|&x| x > 0.01), "{planted:?}");

        // Moving beyond the 0.765 plinth rim hides all contact spots (no floating rim shadows).
        *app.world_mut().get_mut::<Transform>(actor).unwrap() = Transform::from_xyz(1.05, 0.0, 0.0);
        app.update();
        app.update();
        app.world_mut().run_system_once(super::super::floor::seat).unwrap();
        app.world_mut().run_system_once(update).unwrap();
        let off_rim_spots = app
            .world_mut()
            .query_filtered::<&Visibility, With<Spot>>()
            .iter(app.world())
            .filter(|v| **v != Visibility::Hidden)
            .count();
        assert_eq!(off_rim_spots, 0, "contact shadows must hide beyond the 0.765 plinth rim");
    }
}
