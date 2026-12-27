//! Shared scene for the ignored Studio and wildlife comparison tests.
use bevy::prelude::*;

pub(super) fn scene(width: u32, height: u32, aim: Vec3, view_height: f32) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(bevy::asset::AssetPlugin {
                file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").to_owned(),
                ..default()
            })
            .set(bevy::winit::WinitPlugin { run_on_any_thread: true, ..default() })
            .set(bevy::render::RenderPlugin { synchronous_pipeline_compilation: true, ..default() })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    visible: false,
                    focused: false,
                    resolution: (width, height).into(),
                    ..default()
                }),
                ..default()
            })
            .disable::<bevy::audio::AudioPlugin>(),
    )
    .add_plugins(bevy_ferracotta::FerracottaRuntimePlugin::default())
    .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(std::time::Duration::from_secs_f64(1. / 30.)))
    .insert_resource(ClearColor(Color::srgb(0.17, 0.21, 0.2)));
    let world = app.world_mut();
    world.spawn((
        Camera3d::default(),
        Transform::from_translation(aim + Vec3::new(0., 1.23, 5.6)).looking_at(aim, Vec3::Y),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::FixedVertical { viewport_height: view_height },
            ..OrthographicProjection::default_3d()
        }),
    ));
    for (p, lux, color) in [
        (Vec3::new(2.4, 4.2, 3.), 5800., Color::srgb(1., 0.95, 0.87)),
        (Vec3::new(-2., 1.8, 2.), 2200., Color::srgb(0.85, 0.94, 1.)),
        (Vec3::new(-1., 2., -3.), 5600., Color::srgb(1., 0.87, 0.73)),
    ] {
        world.spawn((
            DirectionalLight { illuminance: lux, color, shadow_maps_enabled: lux == 5800., ..default() },
            Transform::from_translation(p).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
    let mesh = world.resource_mut::<Assets<Mesh>>().add(Cuboid::new(18., 0.08, 9.));
    let mat = world.resource_mut::<Assets<StandardMaterial>>().add(Color::srgb(0.28, 0.34, 0.29));
    world.spawn((Mesh3d(mesh), MeshMaterial3d(mat), Transform::from_xyz(0., -0.04, 0.)));
    app
}
