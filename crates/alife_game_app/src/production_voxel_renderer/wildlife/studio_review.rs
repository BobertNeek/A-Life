//! Compare the real five-joint wildlife actor with two Studio candidates at its width.
//! The game never loads these alternatives in a player's world.
use super::*;
use crate::production_voxel_renderer::{motion_clock::MotionStep, rig_review};
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
use bevy_ferracotta::{
    ferracotta_core::{AnimationActivity, SpineSdf},
    CreatureAnimationDriver as Driver, CreatureBlueprintComponent as Skin, RenderTier,
};

const STEPS: u32 = 24;
const SCALES: [u32; 4] = [3, 6, 10, 22];
const TOTAL: u32 = STEPS * 2 + SCALES.len() as u32;
const HEIGHT: u32 = 480;

#[derive(Component)]
struct RestWidth(f32);

#[derive(Default, Resource)]
struct Capture {
    frame: u32,
    ready: u32,
    saved: u32,
}

fn candidate(world: &mut World, var: &str, x: f32) {
    let file = std::env::var_os(var).expect("provide a Studio crab card or JSON");
    let skin = Skin::from_bytes(&std::fs::read(file).unwrap()).unwrap();
    let bp = &skin.blueprint;
    let source = bp.design.source.as_ref().unwrap();
    let sdf = SpineSdf::from_blueprint(bp);
    let (left, right) = source.vertices.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &point| {
        let x = source.fitted_position(point, sdf.nodes())[0];
        (lo.min(x), hi.max(x))
    });
    // The live GLB spans 370 mm along local Z. Studio uses local X for width.
    let scale = 0.37 / (right - left);
    assert!(scale.is_finite() && scale > 0.);
    let rig = bp.design.rig.as_ref().unwrap();
    assert!(rig.walk_duration().is_some() && rig.animations.iter().any(|clip| clip.greet));
    println!("{var} scale={scale:.6} joints={} triangles={}", rig.bones.len(), source.triangles.len());
    world.spawn((
        // The animation driver's appearance setting bottoms out at 35%.
        // Put physical size on the host so even a tiny crab fits its actor.
        RestWidth(right - left),
        Transform::from_xyz(x, 0., 0.).with_scale(Vec3::splat(scale)),
        Visibility::Inherited,
        skin,
        Driver { paused: true, speed: 1., turntable_yaw: std::f32::consts::PI - 0.22, ..default() },
        RenderTier::Near,
    ));
}

#[test]
#[ignore = "Set QUALIA_CRAB_FULL, QUALIA_CRAB_SMALL and QUALIA_CRAB_CAPTURE for a silent GPU comparison."]
fn compare_tide_crabs_at_wildlife_scale() {
    let dir = std::path::PathBuf::from(std::env::var_os("QUALIA_CRAB_CAPTURE").unwrap());
    std::fs::create_dir_all(&dir).unwrap();
    assert!(dir.read_dir().unwrap().next().is_none());
    let mut app = rig_review::scene(1536, HEIGHT, Vec3::Y * 0.103, 0.52);
    app.init_resource::<Capture>();
    let world = app.world_mut();
    let kind = WildlifeKind::TideCrab;
    let model = kind.asset();
    let scene = world
        .resource::<AssetServer>()
        .load(GltfAssetLabel::Scene(0).from_asset(format!("creatures/wildlife/{model}.glb")));
    let pose =
        Transform::from_xyz(-0.55, 0., 0.).with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - 0.22));
    let target = gait::Target { tick: 1, kind, pose, swim: 0., carried: false, leap: 0. };
    world.spawn((
        WildlifeActor { id: 1, model, joints: Vec::new(), target, track: gait::Track::new(target) },
        WorldAssetRoot(scene.clone()),
        pose,
    ));
    candidate(world, "QUALIA_CRAB_FULL", 0.);
    candidate(world, "QUALIA_CRAB_SMALL", 0.55);
    app.add_systems(
        Update,
        move |mut commands: Commands,
              server: Res<AssetServer>,
              mut actors: Query<(Entity, &mut WildlifeActor)>,
              mut drivers: Query<(&Skin, &mut Driver)>,
              visuals: Query<(&RestWidth, &bevy_ferracotta::CreatureVisualRig)>,
              transforms: Query<&GlobalTransform>,
              mut motion: motion::Motion,
              mut camera: Query<&mut Projection, With<Camera3d>>,
              mut state: ResMut<Capture>,
              mut exit: MessageWriter<AppExit>| {
            state.frame += 1;
            if state.saved == TOTAL {
                exit.write(AppExit::Success);
                return;
            }
            if state.frame > 800 {
                exit.write(AppExit::error());
                return;
            }
            let (id, mut actor) = actors.single_mut().unwrap();
            if !server.is_loaded_with_dependencies(scene.id()) {
                return;
            }
            let index = state.ready.saturating_sub(12) / 3;
            let walk = state.ready >= 12 && index < STEPS;
            if actor.joints.is_empty() || state.ready.is_multiple_of(3) {
                // Advance the live stride by distance, keeping the stage fixed.
                let mut next = actor.target;
                if walk {
                    next.pose.translation.z += gait::stride(kind) / STEPS as f32;
                }
                let dt = 1. / 30.;
                let sample = actor.track.advance(
                    next,
                    MotionStep {
                        frame_seconds: dt,
                        changed: true,
                        reset: false,
                        fraction: 1.,
                        tick: index as f32,
                        committed_seconds: dt,
                        stalled: false,
                    },
                );
                actor.target = next;
                motion.animate(&mut commands, id, &mut actor, index as f32, sample);
                if actor.joints.is_empty() {
                    return;
                }
                assert_eq!(actor.joints.len(), 5);
                let phase = (index % STEPS) as f32 / STEPS as f32;
                for (skin, mut driver) in &mut drivers {
                    let rig = skin.blueprint.design.rig.as_ref().unwrap();
                    if walk {
                        driver.activity = AnimationActivity::Moving;
                        driver.time_sec = phase * rig.walk_duration().unwrap();
                    } else if index < STEPS * 2 {
                        driver.activity = AnimationActivity::Signaling;
                        driver.time_sec = phase * rig.animations.iter().find(|clip| clip.greet).unwrap().duration();
                    } else {
                        driver.activity = AnimationActivity::Idle;
                        driver.time_sec = 0.;
                    }
                }
                if (STEPS * 2..TOTAL).contains(&index) {
                    // Match the central pixel scale of a 720p camera at 0.82 rad vertical FOV.
                    let distance = SCALES[(index - STEPS * 2) as usize] as f32;
                    let height = 2. * 0.41_f32.tan() * distance * HEIGHT as f32 / 720.;
                    let mut projection = camera.single_mut().unwrap();
                    let Projection::Orthographic(p) = &mut *projection else { unreachable!() };
                    p.scaling_mode = bevy::camera::ScalingMode::FixedVertical { viewport_height: height };
                }
            }
            if state.ready >= 12 && state.ready % 3 == 2 && index < TOTAL {
                assert_eq!(visuals.iter().count(), 2);
                for (width, visual) in &visuals {
                    let root = transforms.get(visual.root).unwrap();
                    let span = root.affine().transform_vector3(Vec3::X * width.0).length();
                    assert!((span - 0.37).abs() < 1e-5, "wrong actor scale, got {span} m");
                }
                let name = if index < STEPS {
                    format!("stride-{index:02}")
                } else if index < STEPS * 2 {
                    format!("greet-{:02}", index - STEPS)
                } else {
                    format!("distance-{:02}m", SCALES[(index - STEPS * 2) as usize])
                };
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_to_disk(dir.join(format!("{name}.png"))))
                    .observe(|_: On<ScreenshotCaptured>, mut state: ResMut<Capture>| state.saved += 1);
            }
            state.ready += 1;
        },
    );
    assert!(app.run().is_success());
}
