//! Capture the loaded game asset and the solver's wire mesh side by side.
//! Validate the actual skinned scene's joints after transform propagation.
use super::*;
use crate::terrain_lighting::player_guide_layer;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};

#[derive(Resource, Default)]
struct Review {
    output: std::path::PathBuf,
    skin: &'static str,
    ready_frames: u32,
    elapsed: u32,
    written: u32,
    wire: Option<(Entity, Handle<Mesh>)>,
    wrist: Wrist,
    ball: Option<Entity>,
}
const MOTION: u32 = 180;
const VIEWS: [&str; 4] = ["side", "palm", "game", "tips"];
const GRIPS: [&str; 3] = ["pinch", "carry", "carry-ball"];
const FRAMES: u32 = MOTION + (VIEWS.len() * GRIPS.len()) as u32;
const WARMUP: u32 = 18;

fn closeup(view: &str, hand: &HandPlayer) -> Transform {
    let rotation = match view {
        "side" => grip_view(-19., 14., 43.),
        "palm" => grip_view(17., -52., 27.),
        "tips" => grip_view(-13., -7., 49.),
        _ => {
            let camera = Quat::from_rotation_x(-55_f32.to_radians());
            camera.inverse() * anchored_pose(camera, Vec3::ZERO, 1., hand.action).rotation
        }
    };
    // Frame the full cuff and all five fingers, or just the two pads. Fit
    // before adding the ball so the paired views overlay exactly.
    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    let mut fit = |p: Vec3, radius: f32| {
        let p = rotation * p;
        lo = lo.min(p - Vec3::splat(radius));
        hi = hi.max(p + Vec3::splat(radius));
    };
    if view == "tips" {
        fit(hand.pivot, 0.55);
    } else {
        for f in &hand.digits {
            for p in f.joints {
                fit(p, 0.16);
            }
        }
        for x in [-0.4, 0., 0.4] {
            for z in [-0.25, 0.25] {
                fit(Vec3::new(x, -0.14, z), 0.1);
                fit(Vec3::new(x, 0.25, z), 0.1);
            }
        }
        fit(hand.pivot, CARRY_RADIUS);
    }
    let size = hi - lo;
    let scale = (5.76 / size.x).min(2.86 / size.y);
    Transform::from_translation(-(lo + hi) * 0.5 * scale).with_rotation(rotation).with_scale(Vec3::splat(scale))
}

fn pose(
    mut commands: Commands,
    mut review: ResMut<Review>,
    mut hands: Query<(&mut Transform, &mut Visibility, &mut HandPlayer), With<GodHand>>,
    mut bones: Query<&mut Transform, (Without<GodHand>, Without<Fvr03ProductionVoxelCamera>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut exit: MessageWriter<AppExit>,
) {
    review.elapsed += 1;
    if review.elapsed > 1200 {
        exit.write(AppExit::error());
        return;
    }
    let Ok((mut tf, mut visible, mut hand)) = hands.single_mut() else { return };
    *visible = Visibility::Inherited;
    let n = review.ready_frames.saturating_sub(WARMUP);
    if n >= FRAMES {
        return;
    }
    if let Some(i) = n.checked_sub(MOTION).map(|n| n as usize) {
        let grip = GRIPS[i / VIEWS.len()];
        let view = VIEWS[i % VIEWS.len()];
        if let Some((wire, _)) = review.wire.take() {
            commands.entity(wire).despawn();
        }
        hand.drive(if grip == "pinch" { 2 } else { 3 }, CARRY_RADIUS, 1., 0., &Wrist::default());
        hand.apply(&mut bones);
        *tf = closeup(view, &hand);
        if grip == "carry-ball" {
            let ball = Transform::from_translation(hand.anchor(&tf)).with_scale(tf.scale);
            if let Some(e) = review.ball {
                *bones.get_mut(e).unwrap() = ball;
            } else {
                let material = materials.add(StandardMaterial {
                    base_color: Color::srgb(0.105, 0.49, 0.46),
                    perceptual_roughness: 0.34,
                    ..default()
                });
                review.ball = Some(
                    commands
                        .spawn((
                            Mesh3d(meshes.add(Sphere::new(CARRY_RADIUS).mesh().ico(8).unwrap())),
                            MeshMaterial3d(material),
                            ball,
                            player_guide_layer(),
                        ))
                        .id(),
                );
            }
        }
        review.ready_frames += 1;
        return;
    }
    let t = n as f32 / 30.;
    let action = match n {
        0..25 | 157.. => 0,
        25..52 | 132..157 => 1,
        52..75 => 2,
        75..112 => 3,
        _ => 4,
    };
    let grip = if action == 3 { 0.26 } else { 0. };
    let angle = 21. + 49. * (0.5 - 0.5 * (t * std::f32::consts::TAU / 6.).cos());
    let view = Quat::from_rotation_x(-angle.to_radians());
    let mut pose = anchored_pose(view, Vec3::ZERO, 1., action);
    review.wrist.place(&mut pose, action, None, 1. / 30., t, true);
    let rotation = view.inverse() * pose.rotation;
    hand.drive(action, grip, 1. / 30., t, &review.wrist);
    hand.apply(&mut bones);
    let offset = rotation * Vec3::new(0.11, 1.14, 0.14);
    *tf = Transform::from_translation(Vec3::NEG_X * 1.49 - offset).with_rotation(rotation);
    let right = Transform::from_translation(Vec3::X * 1.49 - offset).with_rotation(rotation);
    let overlay = wire::skeleton(&hand);
    if let Some((entity, h)) = &review.wire {
        *meshes.get_mut(h).unwrap() = overlay;
        *bones.get_mut(*entity).unwrap() = right;
    } else {
        let mesh = meshes.add(overlay);
        let mat = materials.add(StandardMaterial { unlit: true, cull_mode: None, ..default() });
        let e = commands
            .spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(mat),
                right,
                player_guide_layer(),
                bevy::camera::visibility::NoFrustumCulling,
            ))
            .id();
        review.wire = Some((e, mesh));
    }
    review.ready_frames += 1;
}

fn record(
    mut commands: Commands,
    review: Res<Review>,
    mut requested: Local<u32>,
    hands: Query<(&Transform, &HandPlayer), With<GodHand>>,
    bones: Query<&GlobalTransform>,
    clay: Query<&bevy::gltf::GltfMaterialName, With<MeshMaterial3d<bevy_ferracotta::CreatureSurfaceMaterial>>>,
    mut exit: MessageWriter<AppExit>,
) {
    if review.written == FRAMES {
        exit.write(AppExit::Success);
        return;
    }
    let Some(index) = review.ready_frames.checked_sub(WARMUP + 1).filter(|n| *n < FRAMES) else { return };
    // The last pose stays visible until the GPU returns every pending
    // screenshot. Do not count repeated requests for that pose as frames.
    if index < *requested {
        return;
    }
    assert_eq!(index, *requested);
    *requested += 1;
    let (tf, hand) = hands.single().unwrap();
    assert!(clay.iter().any(|name| &**name == review.skin), "missing skin material {}", review.skin);
    for digit in &hand.digits {
        for (i, &joint) in digit.bones.iter().enumerate() {
            let actual = bones.get(joint).unwrap().translation();
            let predicted = tf.transform_point(digit.joints[i]);
            assert!(actual.distance(predicted) < 0.001, "frame {index}, bone {joint}, {actual:?} vs {predicted:?}");
        }
    }
    let path = &review.output;
    let file = if let Some(i) = index.checked_sub(MOTION).map(|n| n as usize) {
        format!("{}-{}.png", GRIPS[i / VIEWS.len()], VIEWS[i % VIEWS.len()])
    } else {
        format!("{index:03}.png")
    };
    commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path.join(file))).observe(
        |_: On<ScreenshotCaptured>, mut state: ResMut<Review>| {
            state.written += 1;
        },
    );
}

#[test]
#[ignore = "Silent hidden-window GPU rig inspection. Run individually with --ignored."]
fn render_hand_rig() {
    let output = std::env::var_os("QUALIA_HAND_REVIEW_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/shaper-hand/live"));
    render(bevy::asset::AssetPlugin::default(), output, "Kiln red | burnished slip");
}

#[test]
#[ignore = "Run alone with a separate QUALIA_HAND_REVIEW_ROOT and QUALIA_HAND_REVIEW_OUTPUT."]
fn render_ferracotta_candidate() {
    let file_path = std::env::var("QUALIA_HAND_REVIEW_ROOT").expect("directory containing hand/wizard-god-hand.glb");
    let output =
        std::path::PathBuf::from(std::env::var_os("QUALIA_HAND_REVIEW_OUTPUT").expect("fresh capture directory"));
    assert!(std::path::Path::new(&file_path).join(PATH).is_file());
    assert!(!output.exists() || output.read_dir().unwrap().next().is_none(), "use a new directory for this review");
    render(bevy::asset::AssetPlugin { file_path, ..default() }, output, "Body • Terracotta");
}

fn render(assets: bevy::asset::AssetPlugin, output: std::path::PathBuf, skin: &'static str) {
    std::fs::create_dir_all(&output).unwrap();
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(assets)
            .set(bevy::winit::WinitPlugin { run_on_any_thread: true, ..default() })
            .set(bevy::render::RenderPlugin { synchronous_pipeline_compilation: true, ..default() })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    visible: false,
                    focused: false,
                    resolution: (1440, 720).into(),
                    ..default()
                }),
                ..default()
            })
            .disable::<bevy::audio::AudioPlugin>(),
    )
    .add_plugins(bevy_ferracotta::FerracottaRuntimePlugin::default())
    .insert_resource(ClearColor(Color::srgb(0.118, 0.081, 0.089)))
    .insert_resource(Review { output, skin, ..default() })
    .add_systems(Update, pose)
    .add_systems(PostUpdate, record.after(bevy::transform::TransformSystems::Propagate));
    let world = app.world_mut();
    super::super::spawn(world);
    world.spawn((
        Camera3d::default(),
        player_guide_layer(),
        Transform::from_xyz(0., 0., 7.),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::FixedVertical { viewport_height: 3.05 },
            ..OrthographicProjection::default_3d()
        }),
    ));
    for (at, lux, rgb) in [
        (Vec3::new(-3., 5., 4.), 6600., Color::srgb(1., 0.92, 0.83)),
        (Vec3::new(4., 1., 3.), 2350., Color::srgb(0.81, 0.93, 1.)),
        (Vec3::new(2., 3., -2.), 8200., Color::srgb(1., 0.66, 0.43)),
    ] {
        world.spawn((
            DirectionalLight { illuminance: lux, color: rgb, ..default() },
            player_guide_layer(),
            Transform::from_translation(at).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
    assert!(app.run().is_success());
}
