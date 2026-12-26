//! Repeatable game-scale review of an editable Studio family.
//! Render three ages on the same floor, using Qualia's stride clock.
use super::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
use bevy_ferracotta::{
    ferracotta_core::{math, solve_creature_pose},
    runtime::RigPlayback,
};
use std::io::Write;

const STEPS: u32 = 24;
const AGES: [Form; 3] = [Form::Baby, Form::AdultFemale, Form::Pregnant];

fn check_support(family: &Family, dir: &Path) {
    let mut report = std::fs::File::create(dir.join("contact.csv")).unwrap();
    writeln!(report, "age,step,minimum_height,maximum_height").unwrap();
    for age in AGES {
        let bp = family.form(age);
        let source = bp.design.source.as_ref().unwrap();
        let rig = bp.design.rig.as_ref().unwrap();
        let sdf = SpineSdf::from_blueprint(&bp);
        let rest = rig.rest(source, sdf.nodes());
        let pts = source.vertices.iter().map(|&p| source.fitted_position(p, sdf.nodes())).collect::<Vec<_>>();
        let mut driver = Driver { activity: AnimationActivity::Moving, ..default() };
        for step in 0..STEPS {
            set_stride(&mut driver, &bp, step as f32 / STEPS as f32);
            let pose = solve_creature_pose(&bp, driver.activity, driver.time_sec, driver.speed, 0.);
            let turn = math::quat_from_euler_xyz(pose.root_rotation_xyz);
            let palette = rig.palette(&rest, driver.activity, driver.time_sec, 0.);
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            for (&p, w) in pts.iter().zip(rig.skin.iter()) {
                let q = w.iter().fold([0.; 3], |sum, (j, weight)| {
                    math::add(sum, math::scale(palette[j as usize].point(p), weight))
                });
                let y = (math::quat_rotate(turn, q)[1] + pose.root_y_offset) * family.scale;
                low = low.min(y);
                high = high.max(y);
            }
            writeln!(report, "{age:?},{step},{low:.7},{high:.7}").unwrap();
            assert!(low.is_finite() && high > low);
        }
    }
}

#[derive(Resource, Default)]
struct Capture {
    frame: u32,
    saved: u32,
}

#[test]
#[ignore = "Use QUALIA_RIG_STUDY and QUALIA_RIG_CAPTURE for a silent GPU review of one bound family."]
fn render_studio_family_stride_and_clip() {
    let source = std::env::var_os("QUALIA_RIG_STUDY").unwrap();
    let dir = std::path::PathBuf::from(std::env::var_os("QUALIA_RIG_CAPTURE").unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    assert!(dir.read_dir().unwrap().next().is_none(), "use an empty capture folder");
    let skin = Skin::from_bytes(&std::fs::read(source).unwrap()).unwrap();
    let family = Family::new(skin.blueprint).unwrap();
    check_support(&family, &dir);
    let clip = family.adult.design.rig.as_ref().unwrap().animations.first().cloned();
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(bevy::winit::WinitPlugin { run_on_any_thread: true, ..default() })
            .set(bevy::render::RenderPlugin { synchronous_pipeline_compilation: true, ..default() })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    visible: false,
                    focused: false,
                    resolution: (1536, 560).into(),
                    ..default()
                }),
                ..default()
            })
            .disable::<bevy::audio::AudioPlugin>(),
    )
    .add_plugins(bevy_ferracotta::FerracottaRuntimePlugin::default())
    .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(std::time::Duration::from_secs_f64(1. / 30.)))
    .insert_resource(ClearColor(Color::srgb(0.17, 0.21, 0.2)))
    .init_resource::<Capture>();
    let world = app.world_mut();
    for (age, x) in AGES.into_iter().zip([-2.02, 0., 2.02]) {
        world.spawn((
            Transform::from_xyz(x, 0., 0.),
            Visibility::Inherited,
            Skin::new(family.form(age)),
            Driver {
                paused: true,
                visual_scale: family.scale,
                turntable_yaw: std::f32::consts::PI - 0.89,
                ..default()
            },
            RenderTier::Near,
        ));
    }
    world.spawn((
        Camera3d::default(),
        Transform::from_xyz(0., 1.8, 5.6).looking_at(Vec3::Y * 0.57, Vec3::Y),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::FixedVertical { viewport_height: 2.32 },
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
    let total = STEPS + if clip.is_some() { STEPS } else { 0 };
    app.add_systems(
        First,
        move |mut commands: Commands,
              mut state: ResMut<Capture>,
              mut drivers: Query<(Entity, &Skin, &mut Driver)>,
              mut exit: MessageWriter<AppExit>| {
            let tick = state.frame;
            state.frame += 1;
            if tick < 12 {
                return;
            }
            let index = (tick - 12) / 3;
            if index < total {
                if (tick - 12) % 3 == 0 {
                    let phase = (index % STEPS) as f32 / STEPS as f32;
                    for (id, skin, mut driver) in &mut drivers {
                        if index < STEPS {
                            driver.activity = AnimationActivity::Moving;
                            set_stride(&mut driver, &skin.blueprint, phase);
                        } else if let Some(key) = &clip {
                            driver.activity = AnimationActivity::Idle;
                            driver.time_sec = 0.;
                            driver.turntable_yaw = std::f32::consts::PI - 0.35;
                            commands
                                .entity(id)
                                .insert(RigPlayback { name: key.name.clone(), seconds: phase * key.duration() });
                        }
                    }
                } else if (tick - 12) % 3 == 2 {
                    let name = if index < STEPS { "stride" } else { "clip" };
                    let target = dir.join(format!("{name}-{:02}.png", index % STEPS));
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(save_to_disk(target))
                        .observe(|_: On<ScreenshotCaptured>, mut state: ResMut<Capture>| state.saved += 1);
                }
            }
            if state.saved == total {
                exit.write(AppExit::Success);
            }
            if tick > total * 3 + 150 {
                exit.write(AppExit::error());
            }
        },
    );
    assert!(app.run().is_success());
}
