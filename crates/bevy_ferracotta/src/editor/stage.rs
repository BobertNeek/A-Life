//! The lighting and camera belong exclusively to the stand-alone editor.
use super::*;
use bevy::{
    camera::visibility::NoFrustumCulling,
    light::{NotShadowCaster, NotShadowReceiver},
};

#[derive(Component)]
pub(super) struct Stage(f32);
#[derive(Component)]
pub(super) struct Key(pub usize);
#[derive(Component)]
pub(super) struct Hearth;

/// One warm bounce light for the studio subject. It follows the actual
/// socket, even after a mirror or a drag. Hosts own their lights.
pub(super) fn firelight(
    state: Res<StudioState>,
    creature: Query<
        (&CreatureBlueprintComponent, &crate::runtime::CreatureVisualRig, &CreatureAnimationDriver),
        With<StudioCreatureRoot>,
    >,
    pieces: Query<(&CreatureAttachmentMesh, &ChildOf, &GlobalTransform)>,
    mut hearth: Query<(&mut PointLight, &mut Transform), With<Hearth>>,
) {
    let Ok((mut light, mut tf)) = hearth.single_mut() else { return };
    if state.tools.light == 3 {
        light.intensity = 0.;
        return;
    }
    let Some((affine, time)) = creature.single().ok().and_then(|(bp, rig, driver)| {
        let a = bp.blueprint.attachments.iter().find(|a| a.part_id == "shell-kiln")?;
        let (_, _, pose) = pieces
            .iter()
            .find(|(p, parent, _)| parent.parent() == rig.root && p.attachment_id == a.id && !p.mirrored)
            .or_else(|| pieces.iter().find(|(p, parent, _)| parent.parent() == rig.root && p.attachment_id == a.id))?;
        Some((pose.affine(), driver.time_sec))
    }) else {
        light.intensity = 0.;
        return;
    };
    let size = affine.matrix3.y_axis.length().clamp(0.025, 5.);
    light.range = 0.6 * size;
    light.intensity = size * size * (4030. + 320. * (time * 8.8).sin() + 44. * (time * 15.8).sin());
    tf.translation = affine.transform_point3(Vec3::new(0., -0.073, 0.152));
}
#[derive(Component)]
pub(super) struct Backdrop(pub [Handle<StandardMaterial>; 4]);

pub(super) mod contact;
mod finish;
pub(super) mod floor;
pub(super) use finish::{apply, Tint};

pub(super) fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    bank: Res<StudioFormBank>,
    orbit: Res<StudioOrbitCamera>,
    session: Option<Res<StudioSession>>,
) {
    commands.spawn((
        game::Owned,
        Hearth,
        PointLight { color: Color::srgb(1., 0.486, 0.021), intensity: 0., radius: 0.075, ..default() },
        Transform::default(),
    ));
    commands.spawn((
        game::Owned,
        Key(0),
        bevy::light::CascadeShadowConfigBuilder {
            num_cascades: 3,
            first_cascade_far_bound: 3.9,
            maximum_distance: 40.,
            ..default()
        }
        .build(),
        DirectionalLight {
            illuminance: 4820.,
            color: Color::srgb(1., 0.883, 0.738),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(3.2, 4.8, -3.9).looking_at(Vec3::Y * 0.58, Vec3::Y),
    ));
    commands.spawn((
        game::Owned,
        Key(1),
        // Limit the rim to the visible silhouette. Without occlusion a
        // back light also reaches the inside of an almost closed mouth.
        bevy::light::CascadeShadowConfigBuilder {
            num_cascades: 2,
            first_cascade_far_bound: 4.2,
            maximum_distance: 16.,
            ..default()
        }
        .build(),
        DirectionalLight {
            illuminance: 6550.,
            color: Color::srgb(0.74, 0.79, 1.),
            shadow_maps_enabled: true,
            shadow_normal_bias: 0.65,
            ..default()
        },
        Transform::from_xyz(-2.8, 2.25, 4.2).looking_at(Vec3::Y * 0.67, Vec3::Y),
    ));
    commands.spawn((
        game::Owned,
        Key(2),
        DirectionalLight { illuminance: 1980., color: Color::srgb(0.97, 0.883, 0.774), ..default() },
        Transform::from_xyz(-2.4, 1.65, -3.6).looking_at(Vec3::Y * 0.7, Vec3::Y),
    ));
    contact::setup(&mut commands, &mut meshes, &mut images);
    let stone = images.add(finish::stone());
    for (radius, h, y, tint, cap, seam) in [
        (0.765, 0.044, -0.022, Tint(|t| t.plinth), true, false),
        (0.768, 0.006, -0.047, Tint(|t| t.trim), false, true),
        (0.763, 0.038, -0.069, Tint(|t| theme::mix(t.plinth, t.ink, 0.55)), false, false),
        (0.71, 0.033, -0.101, Tint(|t| t.ink), false, false),
    ] {
        let mut platform = commands.spawn((
            game::Owned,
            Stage(y),
            tint,
            NotShadowReceiver,
            Mesh3d(meshes.add(Cylinder::new(radius, h).mesh().resolution(128))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color_texture: cap.then(|| stone.clone()),
                perceptual_roughness: 0.89,
                reflectance: 0.095,
                metallic: 0.05,
                ..default()
            })),
            Transform::from_xyz(0., y, 0.),
        ));
        if seam {
            platform.insert(finish::Seam);
        }
    }
    commands.spawn((
        game::Owned,
        Stage(-0.001),
        Tint(|t| theme::mix(t.plinth, t.rim, 0.48)),
        NotShadowCaster,
        NotShadowReceiver,
        Mesh3d(meshes.add(Torus::new(0.761, 0.765).mesh().major_resolution(160))),
        MeshMaterial3d(materials.add(StandardMaterial {
            metallic: 0.08,
            reflectance: 0.09,
            perceptual_roughness: 0.84,
            ..default()
        })),
        Transform::from_xyz(0., -0.001, 0.),
    ));
    let camera = commands
        .spawn((
            StudioCamera,
            game::Owned,
            game::camera(session.as_deref()),
            bevy::light::AmbientLight { color: Color::srgb(0.91, 0.94, 1.0), brightness: 208., ..default() },
            Camera3d::default(),
            bevy::core_pipeline::tonemapping::Tonemapping::TonyMcMapface,
            // The host owns its own camera and can choose bloom independently.
            bevy::post_process::bloom::Bloom {
                intensity: 0.118,
                prefilter: bevy::post_process::bloom::BloomPrefilter { threshold: 1.1, threshold_softness: 0.36 },
                composite_mode: bevy::post_process::bloom::BloomCompositeMode::Additive,
                ..default()
            },
            bevy::render::view::NoIndirectDrawing,
            Transform::from_translation(orbit_camera_position(&orbit)).looking_at(orbit.target, Vec3::Y),
        ))
        .id();
    if session.is_none() {
        commands.entity(camera).insert(IsDefaultUiCamera);
    }
    let mats = std::array::from_fn(|_| materials.add(StandardMaterial { unlit: true, ..default() }));
    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(172., 68.))),
        MeshMaterial3d(mats[0].clone()),
        Backdrop(mats),
        NotShadowCaster,
        NotShadowReceiver,
        NoFrustumCulling,
        Transform::from_xyz(0., 0., -80.),
        ChildOf(camera),
    ));
    commands.spawn((
        game::Owned,
        Name::new("StudioCreature"),
        StudioCreatureRoot,
        crate::RenderTier::Studio,
        CreatureBlueprintComponent::new(bank.get_form(bank.active_form)),
        CreatureAnimationDriver::default(),
    ));
}
