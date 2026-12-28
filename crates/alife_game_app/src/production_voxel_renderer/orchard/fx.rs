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
        (if dock.garden_pointer { soil_tile(selection.hovered) } else { dock.garden_cursor })
            .filter(|t| runtime.as_ref().is_some_and(|r| r.runtime.world().orchard_gesture(*t).is_some()))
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

fn perspective_patch(pose: &Transform, fov: f32, at: Vec3) -> Transform {
    let back = pose.rotation * Vec3::Z;
    let horizontal = back.with_y(0.).try_normalize().unwrap_or(Vec3::Z);
    let direction = (horizontal + Vec3::Y * 0.90).normalize();
    let distance = (PATCH_HEIGHT * 0.5 / (0.5 * fov).tan()).clamp(3.8, 18.);
    let target = at + Vec3::Y * 0.70;
    Transform::from_translation(target + direction * distance).looking_at(target, Vec3::Y)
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
) {
    if let Some(tile) = dock.hand_focus.take() {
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
    position.y = surface.height(position).unwrap_or(0.) - 0.265;
    for (mode, mut transform, mut projection) in &mut camera {
        let target = match &*projection {
            Projection::Perspective(p) => perspective_patch(&transform, p.fov, position),
            _ => production_follow_camera_transform(mode.mode, production_camera_extent(scene.profile_id), position),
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
