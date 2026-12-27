//! Repeatable game-scale review of an editable Studio family.
//! Render three ages on the same floor, using Qualia's stride clock.
use super::*;
use bevy::{
    mesh::{skinning::SkinnedMesh, VertexAttributeValues},
    render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
};
use bevy_ferracotta::{runtime::RigPlayback, CreatureVisualRig};
use std::io::Write;

const STEPS: u32 = 24;
const AGES: [Form; 3] = [Form::Baby, Form::AdultFemale, Form::Pregnant];

#[derive(Component)]
struct Age(Form);

// Measure the render mesh with its final joint transforms, including the
// host's yaw, scale and pose. Sampling the core solver separately can miss a
// stale playback frame or a difference in the game's grounding adjustment.
fn skin_extents(mesh: &Mesh, skin: &SkinnedMesh, transforms: &Query<&GlobalTransform>) -> (f32, f32) {
    let Some(VertexAttributeValues::Float32x3(points)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        panic!("missing body positions")
    };
    let Some(VertexAttributeValues::Uint16x4(ids)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) else {
        panic!("missing joint indices")
    };
    let Some(VertexAttributeValues::Float32x4(weights)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) else {
        panic!("missing skin weights")
    };
    // Ferracotta's bone transforms include the inverse binds.
    let rows: Vec<_> = skin.joints.iter().map(|id| transforms.get(*id).unwrap().to_matrix().row(1)).collect();
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    let mut visible = vec![mesh.indices().is_none(); points.len()];
    if let Some(indices) = mesh.indices() {
        for i in indices.iter() {
            visible[i] = true;
        }
    }
    for (index, ((p, indices), weights)) in points.iter().zip(ids).zip(weights).enumerate() {
        if !visible[index] {
            continue;
        }
        let p = Vec3::from_array(*p).extend(1.);
        let y = indices
            .iter()
            .zip(weights)
            .filter(|(_, w)| **w > 0.)
            .map(|(&i, &weight)| rows[i as usize].dot(p) * weight)
            .sum::<f32>();
        assert!(y.is_finite());
        low = low.min(y);
        high = high.max(y);
    }
    assert!(high > low);
    (low, high)
}

#[derive(Resource, Default)]
struct Capture {
    frame: u32,
    saved: u32,
    sample: Option<(&'static str, u32)>,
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
    let mut report = std::fs::File::create_new(dir.join("contact.csv")).unwrap();
    writeln!(report, "age,action,step,minimum_height,maximum_height").unwrap();
    let animations = &family.adult.design.rig.as_ref().unwrap().animations;
    let clip =
        animations.iter().find(|c| c.greet).or_else(|| animations.iter().find(|c| !c.eyelids && !c.walk)).cloned();
    let blink = animations.iter().any(|c| c.eyelids);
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
    let mut strides = std::fs::File::create_new(dir.join("stride.csv")).unwrap();
    writeln!(strides, "age,model_metres,actor_metres").unwrap();
    for (age, x) in AGES.into_iter().zip([-2.02, 0., 2.02]) {
        let bp = family.form(age);
        if let Some(length) = stride::authored_stride(&bp) {
            writeln!(strides, "{age:?},{length:.7},{:.7}", length * family.scale).unwrap();
        }
        world.spawn((
            Age(age),
            Transform::from_xyz(x, 0., 0.),
            Visibility::Inherited,
            Skin::new(bp),
            Driver {
                paused: true,
                visual_scale: family.scale,
                turntable_yaw: std::f32::consts::PI - 0.89,
                ..default()
            },
            RenderTier::Near,
        ));
    }
    // Keep the floor, the raised tail and the larger pregnant form in shot.
    // Only framing changes. Scale, light and the angle stay the same.
    let points = &family.adult.design.source.as_ref().unwrap().vertices;
    let low = points.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let high = points.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let aim = Vec3::Y * ((high - low) * family.scale * 0.63).clamp(0.48, 0.91);
    world.spawn((
        Camera3d::default(),
        Transform::from_translation(aim + Vec3::new(0., 1.23, 5.6)).looking_at(aim, Vec3::Y),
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
    let blink_at = STEPS * (1 + u32::from(clip.is_some()));
    let total = blink_at + STEPS * u32::from(blink);
    app.add_systems(
        Last,
        move |mut state: ResMut<Capture>,
              actors: Query<(&Age, &CreatureVisualRig)>,
              pieces: Query<(&Mesh3d, &SkinnedMesh)>,
              meshes: Res<Assets<Mesh>>,
              transforms: Query<&GlobalTransform>| {
            let Some((name, step)) = state.sample.take() else { return };
            assert_eq!(actors.iter().count(), AGES.len());
            for (Age(age), visual) in &actors {
                let (mesh, skin) = pieces.get(visual.body_entity).unwrap();
                let (low, high) = skin_extents(meshes.get(mesh).unwrap(), skin, &transforms);
                writeln!(report, "{age:?},{name},{step},{low:.7},{high:.7}").unwrap();
                assert!(low.abs() < 0.0001, "{age:?} {name} step {step} has height {low}");
            }
        },
    );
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
                        } else if index >= blink_at {
                            // Exercise the actual expression clock, after explicit playback.
                            commands.entity(id).remove::<RigPlayback>();
                            driver.activity = AnimationActivity::Idle;
                            driver.time_sec = 2.21 + phase * 0.42;
                            driver.turntable_yaw = std::f32::consts::PI - 0.35;
                        } else if let Some(key) = &clip {
                            driver.turntable_yaw = std::f32::consts::PI - 0.35;
                            if key.greet {
                                // Use the same activity as a signalling creature, without any explicit playback.
                                commands.entity(id).remove::<RigPlayback>();
                                driver.activity = AnimationActivity::Signaling;
                                driver.time_sec = phase * key.duration();
                            } else {
                                driver.activity = AnimationActivity::Idle;
                                driver.time_sec = 0.;
                                commands
                                    .entity(id)
                                    .insert(RigPlayback { name: key.name.clone(), seconds: phase * key.duration() });
                            }
                        }
                    }
                } else if (tick - 12) % 3 == 2 {
                    let name = if index < STEPS {
                        "stride"
                    } else if index >= blink_at {
                        "blink"
                    } else if clip.as_ref().is_some_and(|c| c.greet) {
                        "greet"
                    } else {
                        "clip"
                    };
                    let target = dir.join(format!("{name}-{:02}.png", index % STEPS));
                    state.sample = Some((name, index % STEPS));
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
