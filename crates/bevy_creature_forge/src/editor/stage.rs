//! The lighting and camera belong exclusively to the stand-alone editor.
use super::*;
use bevy::{
    camera::visibility::NoFrustumCulling,
    light::{NotShadowCaster, NotShadowReceiver},
};

#[derive(Component)]
pub(super) struct Stage;
#[derive(Component)]
pub(super) struct Key;
#[derive(Component)]
pub(super) struct Backdrop(pub [Handle<StandardMaterial>; 3]);

fn backdrop(theme: usize) -> Image {
    let (a, b, c) = match theme {
        1 => (Vec3::new(66., 45., 58.), Vec3::new(194., 125., 81.), Vec3::new(95., 63., 68.)),
        2 => (Vec3::new(7., 23., 31.), Vec3::new(28., 104., 88.), Vec3::new(32., 65., 67.)),
        _ => (Vec3::new(4., 13., 30.), Vec3::new(17., 79., 105.), Vec3::new(27., 49., 75.)),
    };
    let mut pixels = Vec::with_capacity(512 * 256 * 4);
    for y in 0..256 {
        for x in 0..512 {
            let uv = Vec2::new(x as f32 / 512., y as f32 / 256.);
            let d = ((uv - Vec2::new(0.506, 0.424)) * Vec2::new(2., 1.02)).length();
            let glow = (1. - d * 1.3).max(0.).powi(2);
            let floor = 1. / (1. + (120. * (0.778 - uv.y)).exp());
            let grain = ((x * 337 + y * 777 + x * y * 931) % 23) as f32 * 0.094 - 1.;
            let top = a.lerp(b, glow);
            let ground = a.lerp(c, (1. - d).clamp(0., 1.) * (1.6 - uv.y));
            let rgb = top.lerp(ground, floor) + Vec3::splat(grain);
            pixels.extend([rgb.x as u8, rgb.y as u8, rgb.z as u8, 255]);
        }
    }
    ui::image(512, 256, pixels)
}

pub(super) fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    state: Res<StudioState>,
    orbit: Res<StudioOrbitCamera>,
) {
    commands.insert_resource(ClearColor(Color::srgb_u8(4, 13, 30)));
    commands.insert_resource(GlobalAmbientLight { color: Color::srgb(0.91, 0.94, 1.0), brightness: 295., ..default() });
    commands.spawn((
        Key,
        DirectionalLight {
            illuminance: 9650.,
            color: Color::srgb(1., 0.883, 0.738),
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(3.6, 4.6, -2.9).looking_at(Vec3::Y * 0.58, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { illuminance: 6350., color: Color::srgb(0.45, 0.83, 1.), ..default() },
        Transform::from_xyz(-3.1, 2.3, 3.6).looking_at(Vec3::Y * 0.67, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { illuminance: 2100., color: Color::srgb(0.65, 0.84, 1.), ..default() },
        Transform::from_xyz(-2., 0.4, -3.6).looking_at(Vec3::Y * 0.7, Vec3::Y),
    ));
    for (radius, h, y, c, glow) in [
        (0.765, 0.044, -0.022, Color::srgb_u8(25, 39, 57), false),
        (0.768, 0.007, -0.047, Color::srgb_u8(69, 255, 227), true),
        (0.763, 0.038, -0.069, Color::srgb_u8(19, 34, 51), false),
        (0.71, 0.033, -0.101, Color::srgb_u8(9, 21, 36), false),
    ] {
        commands.spawn((
            Stage,
            Mesh3d(meshes.add(Cylinder::new(radius, h).mesh().resolution(128))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: c,
                perceptual_roughness: 0.91,
                metallic: 0.06,
                unlit: glow,
                ..default()
            })),
            Transform::from_xyz(0., y, 0.),
        ));
    }
    let camera = commands
        .spawn((
            StudioCamera,
            Camera3d::default(),
            IsDefaultUiCamera,
            bevy::render::view::NoIndirectDrawing,
            Transform::from_translation(orbit_camera_position(&orbit)).looking_at(orbit.target, Vec3::Y),
        ))
        .id();
    let mats = std::array::from_fn(|i| {
        materials.add(StandardMaterial { unlit: true, base_color_texture: Some(images.add(backdrop(i))), ..default() })
    });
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
        Name::new("StudioCreature"),
        StudioCreatureRoot,
        crate::RenderTier::Studio,
        CreatureBlueprintComponent::new(state.initial_blueprint.clone()),
        CreatureAnimationDriver::default(),
    ));
}
