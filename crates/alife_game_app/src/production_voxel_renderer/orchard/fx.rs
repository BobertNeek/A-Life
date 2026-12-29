//! Targeting preview light and brief particles emitted only from a real tool receipt.
use super::*;
use alife_world::orchard::OrchardReceipt;

#[derive(Component)]
pub(in crate::production_voxel_renderer) struct SoilPreview;
#[derive(Component)]
pub(in crate::production_voxel_renderer) struct Mote {
    base: Transform,
    index: u8,
    kind: Kind,
    age: f32,
}
#[derive(Clone, Copy)]
enum Kind {
    Soil,
    Rain,
    Observe,
    Pollen,
}
#[derive(Default)]
pub(in crate::production_voxel_renderer) struct Art(Option<EffectArt>);
struct EffectArt {
    ring: Handle<Mesh>,
    bead: Handle<Mesh>,
    pigment: [Handle<StandardMaterial>; 4],
}

fn ground(tile: VoxelTileCoord, surface: &creature_grounding::RenderedTerrainSurface) -> Vec3 {
    let p = Vec3::new(tile.x as f32 + 0.5, 0., tile.z as f32 + 0.5);
    Vec3::new(p.x, surface.height(p).unwrap_or(0.) + 0.035, p.z)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::production_voxel_renderer) fn project(
    mut commands: Commands,
    mut cache: Local<Art>,
    mut dock: ResMut<care_dock::State>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    beds: Query<(&plants::GardenScene, &Transform), Without<SoilPreview>>,
    mut preview: Query<(Entity, &mut Transform), With<SoilPreview>>,
) {
    let target = if dock.garden_armed {
        runtime
            .as_ref()
            .and_then(|r| marker_tile(r.runtime.world(), dock.garden_pointer, selection.hovered, dock.garden_cursor))
    } else {
        None
    };
    let effect = dock.garden_effect.take();
    if target.is_none() && effect.is_none() {
        for (e, _) in &mut preview {
            commands.entity(e).despawn();
        }
        return;
    }
    let soil_pose = |tile| {
        if let Some((_, bed)) = beds.iter().find(|(g, _)| g.0 == tile) {
            let mut pose = *bed;
            pose.translation = bed.transform_point(Vec3::Y * 0.25);
            pose
        } else {
            Transform::from_translation(ground(tile, &surface))
        }
    };
    let EffectArt { ring, bead, pigment } = cache.0.get_or_insert_with(|| EffectArt {
        ring: meshes.add(Annulus::new(0.30, 0.33)),
        bead: meshes.add(Sphere::new(1.).mesh().ico(1).unwrap()),
        pigment: [
            Color::srgb(0.93, 0.69, 0.34),
            Color::srgb(0.44, 0.84, 0.90),
            Color::srgb(0.54, 0.94, 0.72),
            Color::srgb(1., 0.65, 0.29),
        ]
        .map(|base_color| materials.add(StandardMaterial { base_color, unlit: true, ..default() })),
    });
    if let Some(tile) = target {
        let mut transform = soil_pose(tile);
        transform.rotate_local_x(-std::f32::consts::FRAC_PI_2);
        if let Ok((_, mut t)) = preview.single_mut() {
            t.set_if_neq(transform);
        } else {
            commands.spawn((
                Name::new("Soil under the Hand"),
                SoilPreview,
                Mesh3d(ring.clone()),
                MeshMaterial3d(pigment[2].clone()),
                transform,
                bevy::picking::Pickable::IGNORE,
            ));
        }
    } else {
        for (e, _) in &mut preview {
            commands.entity(e).despawn();
        }
    }
    if let Some((tile, receipt)) = effect {
        let (kind, index) = match receipt {
            OrchardReceipt::Sown => (Kind::Soil, 0),
            OrchardReceipt::Watered => (Kind::Rain, 1),
            OrchardReceipt::Watching => (Kind::Observe, 2),
            OrchardReceipt::Picked(_) => (Kind::Pollen, 3),
        };
        let base = soil_pose(tile);
        for i in 0..7 {
            commands.spawn((
                Mote { base, index: i, kind, age: 0. },
                Mesh3d(bead.clone()),
                MeshMaterial3d(pigment[index].clone()),
                Transform::from_translation(base.translation).with_scale(Vec3::ZERO),
                bevy::picking::Pickable::IGNORE,
            ));
        }
    }
}

pub(in crate::production_voxel_renderer) fn drift(
    mut commands: Commands,
    time: Res<Time>,
    mut query: Query<(Entity, &mut Mote, &mut Transform)>,
) {
    for (entity, mut mote, mut pose) in &mut query {
        mote.age += time.delta_secs();
        let t = (mote.age - mote.index as f32 * 0.045) / 0.85;
        if t >= 1. {
            commands.entity(entity).despawn();
            continue;
        }
        if t < 0. {
            continue;
        }
        let angle = mote.index as f32 * 2.39996;
        let (rad, height, scale) = match mote.kind {
            Kind::Rain => (0.22 + 0.04 * angle.cos(), 0.09 + (1. - t * t) * 0.81, Vec3::new(0.017, 0.053, 0.017)),
            Kind::Soil => (0.12 + 0.23 * t, 0.07 + 0.25 * (t * std::f32::consts::PI).sin(), Vec3::splat(0.025)),
            Kind::Observe => (0.38 - 0.1 * t, 0.08 + 0.22 * t, Vec3::splat(0.019)),
            Kind::Pollen => {
                (0.1 + 0.41 * t, 0.60 + 0.32 * (t * std::f32::consts::PI).sin() - 0.25 * t, Vec3::splat(0.026))
            }
        };
        pose.translation =
            mote.base.transform_point(Vec3::new(rad * angle.cos(), 0., rad * angle.sin())) + Vec3::Y * height;
        pose.scale = scale * (1. - t * t);
    }
}

// The overhead view uses a distant eye and an orthographic zoom. Reusing
// that eye under perspective shrinks the bed to a speck. Keep the player's
// bearing and fit the same patch of ground at the current field of view.
const PATCH_HEIGHT: f32 = 5.6;
const PATCH_DROP: f32 = 0.265;

fn perspective_patch(pose: &Transform, fov: f32, at: Vec3) -> Transform {
    let back = pose.rotation * Vec3::Z;
    let horizontal = back.with_y(0.).try_normalize().unwrap_or(Vec3::Z);
    let direction = (horizontal + Vec3::Y * 0.90).normalize();
    let distance = (PATCH_HEIGHT * 0.5 / (0.5 * fov).tan()).clamp(3.8, 18.);
    let target = at + Vec3::Y * 0.70;
    Transform::from_translation(target + direction * distance).looking_at(target, Vec3::Y)
}

// Probe the body of a small fruit, lower than the camera pivot. A clear
// centre alone can leave almost the whole fruit behind the edge of a bench.
fn gift_obstructions(
    pose: &Transform,
    center: Vec3,
    perspective: bool,
    mut clear: impl FnMut(Ray3d, f32) -> bool,
) -> usize {
    let mut visible = |side: f32| {
        let point = center + pose.right() * side;
        let to_eye = pose.translation - point;
        let origin = if perspective { pose.translation } else { point + pose.back() * to_eye.dot(*pose.back()) };
        Dir3::new_and_length(point - origin).is_ok_and(|(dir, depth)| clear(Ray3d::new(origin, dir), depth))
    };
    // A blocked centre loses to any view showing the centre.
    if !visible(0.) {
        return 3;
    }
    usize::from(!visible(-0.09)) + usize::from(!visible(0.09))
}

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct GiftView<'w, 's> {
    offset: Local<'s, Option<Transform>>,
    rays: Option<bevy::picking::mesh_picking::ray_cast::MeshRayCast<'w, 's>>,
    obstacles: Query<'w, 's, (), With<PortraitObstacle>>,
}

impl GiftView<'_, '_> {
    fn frame(
        &mut self,
        mut pose: Transform,
        at: Vec3,
        perspective: bool,
        village: Option<&alife_world::Village>,
    ) -> Transform {
        use bevy::picking::mesh_picking::ray_cast::{MeshRayCastSettings, RayCastVisibility};
        // Solve once per Find, after the live world becomes available. Keep
        // tracking the gift without feeding a partially eased turn back in.
        if let Some(offset) = *self.offset {
            return Transform { translation: at + offset.translation, ..offset };
        }
        let obstacles = &self.obstacles;
        let filter = |e| obstacles.contains(e);
        let settings = MeshRayCastSettings::default()
            .with_visibility(RayCastVisibility::Visible)
            .with_filter(&filter)
            .always_early_exit();
        let focus = at + Vec3::Y * 0.70;
        let center = at + Vec3::Y * (PATCH_DROP + 0.16);
        camera_navigation::choose_bearing(&mut pose, focus, village, |candidate| {
            let Some(rays) = self.rays.as_mut().filter(|_| !obstacles.is_empty()) else { return 0 };
            gift_obstructions(candidate, center, perspective, |ray, depth| {
                rays.cast_ray(ray, &settings).first().is_none_or(|(_, hit)| hit.distance >= depth)
            })
        });
        *self.offset = Some(Transform { translation: pose.translation - at, ..pose });
        pose
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::production_voxel_renderer) fn frame_hand_focus(
    mut dock: ResMut<care_dock::State>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    follow: Res<Fvr04ProductionCreatureFollowResource>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut scroll: MessageReader<bevy::input::mouse::MouseWheel>,
    time: Res<Time>,
    menu: Option<Res<menu::MenuState>>,
    conversation: Option<Res<ProductionConversationLineageUiState>>,
    settings: Option<Res<crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    committed_climate: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    mut camera: Query<(&Fvr03ProductionVoxelCamera, &mut Transform, &mut Projection)>,
    mut gift_view: GiftView,
) {
    if let Some(tile) = dock.hand_focus.take() {
        *gift_view.offset = None;
        dock.framing = Some((tile, 0.));
    }
    let wheel = scroll.read().count() > 0;
    let Some((focus, age)) = dock.framing else { return };
    if selection.selected != focus.guard
        || follow.enabled
        || wheel
        || mouse.pressed(MouseButton::Middle)
        || keys.any_pressed([
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::Home,
        ])
        || menu.as_deref().is_some_and(menu::captures_input_state)
        || conversation.as_deref().is_some_and(|s| s.blocks_world_shortcuts())
    {
        dock.framing = None;
        return;
    }
    // A bed is stationary. Only tracking a particular gift needs the live
    // world. Camera input above must always cancel travel, even between ticks.
    if focus.gift.is_some() && runtime.is_none() && committed_climate.is_some() {
        return;
    }
    let dt = time.delta_secs().min(0.1);
    if age >= 0.85 {
        dock.framing =
            (focus.gift.is_some() && age + dt < field_signs::glass::SIGN_SECONDS).then_some((focus, age + dt));
        return;
    }
    let instant = settings.as_deref().is_some_and(|s| {
        let live = s.live_preview();
        !live.gameplay.smooth_portrait_camera || live.accessibility.reduced_motion
    });
    let settle = instant || age + dt >= 0.85;
    let blend = if settle { 1. } else { 1. - (-7.5 * dt).exp() };
    let point = if let Some(id) = focus.gift {
        let Some(p) = runtime.as_ref().and_then(|r| field_signs::glass::current_point(r.runtime.world(), id)) else {
            dock.framing = None;
            return;
        };
        p
    } else {
        focus.point
    };
    let mut position = Vec3::new(point.x, 0., point.y);
    position.y = surface.height(position).unwrap_or(0.) - PATCH_DROP;
    for (mode, mut transform, mut projection) in &mut camera {
        let target = match &*projection {
            Projection::Perspective(p) => perspective_patch(&transform, p.fov, position),
            _ => production_follow_camera_transform(mode.mode, production_camera_extent(scene.profile_id), position),
        };
        let target = if focus.gift.is_some() {
            let village = runtime.as_ref().and_then(|r| r.runtime.world().island_dressing_state()?.village.as_deref());
            gift_view.frame(target, position, matches!(&*projection, Projection::Perspective(_)), village)
        } else {
            target
        };
        transform.translation = transform.translation.lerp(target.translation, blend);
        transform.rotation = transform.rotation.slerp(target.rotation, blend);
        if let Projection::Orthographic(p) = projection.as_mut() {
            if let bevy::camera::ScalingMode::FixedVertical { viewport_height } = p.scaling_mode {
                let wanted = (PATCH_HEIGHT / viewport_height).min(p.scale);
                p.scale += (wanted - p.scale) * blend;
            }
        }
    }
    dock.framing = if instant {
        focus.gift.map(|_| (focus, 0.85))
    } else {
        (!settle || focus.gift.is_some()).then_some((focus, age + dt))
    };
}

#[test]
fn find_gift_clears_the_pavilion_post_and_the_near_end_of_the_bench() {
    use alife_world::{sanctuary::Building, Piece, Village};
    let mut village = Village::default();
    village
        .pieces
        .insert(1, Piece { kind: Building::Pavilion.asset().into(), x: 95., z: 185., yaw: 0., scale: 1., born: 0 });
    let ground = Vec3::new(98.5, 0.1, 185.5);
    let at = ground - Vec3::Y * PATCH_DROP;
    let focus = at + Vec3::Y * 0.70;
    let mut pose = perspective_patch(&Transform::IDENTITY, 0.68, at);
    let distance = pose.translation.distance(focus);
    let post = Vec3::new(98.48, 0., 187.84);
    assert!((post - ground).dot(*pose.right()).abs() < 0.1);
    camera_navigation::choose_bearing(&mut pose, focus, Some(&village), |candidate| {
        gift_obstructions(candidate, ground + Vec3::Y * 0.16, true, |ray, depth| {
            // The seat top in the pavilion mesh reaches x=3.395 and z=0.84.
            let t = (0.59 - ray.origin.y) / ray.direction.y;
            let p = ray.get_point(t);
            t >= depth || !(97.845..=98.395).contains(&p.x) || !(183.265..=185.84).contains(&p.z)
        })
    });
    assert!((post - ground).dot(*pose.right()).abs() > 0.96);
    let eye = pose.translation - focus;
    assert!((eye.x.atan2(eye.z) - std::f32::consts::FRAC_PI_6).abs() < 1e-4);
    assert!(pose.translation.distance(focus + pose.back() * distance) < 1e-4);
}

#[test]
fn find_gift_keeps_clear_views_and_checks_both_edges_in_each_projection() {
    let center = Vec3::new(11., 1., 23.);
    let focus = center + Vec3::Y * 0.275;
    let original = Transform::from_translation(focus + Vec3::new(4., 5., 7.)).looking_at(focus, Vec3::Y);
    for perspective in [false, true] {
        let mut pose = original;
        let mut samples = Vec::new();
        camera_navigation::choose_bearing(&mut pose, focus, None, |candidate| {
            gift_obstructions(candidate, center, perspective, |ray, depth| {
                if perspective {
                    assert_eq!(ray.origin, original.translation);
                } else {
                    assert!(ray.direction.dot(*original.forward()) > 0.99999);
                }
                samples.push((ray.get_point(depth) - center).dot(*original.right()));
                true
            })
        });
        assert_eq!(pose, original);
        assert_eq!(samples.len(), 3);
        assert!(samples[0].abs() < 1e-4 && samples[1] < -0.08 && samples[2] > 0.08);
    }
}

#[test]
fn find_gift_prefers_a_visible_center_when_every_view_has_a_blocked_edge() {
    let mut pose = Transform::from_xyz(0., 5., 7.).looking_at(Vec3::ZERO, Vec3::Y);
    camera_navigation::choose_bearing(&mut pose, Vec3::ZERO, None, |candidate| {
        gift_obstructions(candidate, Vec3::ZERO, true, |ray, depth| {
            ray.origin.x > 1. && ray.get_point(depth).dot(*candidate.right()) < 0.05
        })
    });
    assert!((pose.translation.x - 3.5).abs() < 1e-4);
}

#[test]
fn perspective_focus_keeps_the_harvest_in_reach_without_flipping_the_view() {
    let at = Vec3::new(112., 7.3, 64.);
    let focus = at + Vec3::Y * 0.70;
    for fov in [0.55, 0.68, 0.94, 1.20] {
        for heading in [Vec3::Z, Vec3::X, -Vec3::Z, -Vec3::X] {
            let pose = Transform::from_translation(focus + heading * 41. + Vec3::Y * 25.).looking_at(focus, Vec3::Y);
            let target = perspective_patch(&pose, fov, at);
            let eye = target.translation - focus;
            let height = 2. * eye.length() * (fov * 0.5).tan();
            assert!((height - PATCH_HEIGHT).abs() < 0.01);
            assert!(eye.normalize().dot(heading) > 0.68);
            assert!(eye.y > 2.5);
            assert!(target.forward().dot(-eye.normalize()) > 0.999);
        }
    }
}
