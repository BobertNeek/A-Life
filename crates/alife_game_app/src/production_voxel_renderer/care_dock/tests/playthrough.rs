//! Exercise the real frontend on an isolated new island. Run this ignored
//! test alone. No desktop clicks, audio, saved settings or hand-built rigs.
mod care;

use super::super::*;
use crate::{ProductionFrontendProfileId, ProductionVoxelLaunchConfig, ProductionWorldSource};
use bevy::{
    render::view::screenshot::{save_to_disk, Screenshot},
    window::PrimaryWindow,
};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[derive(Resource, Default, Clone)]
struct Finished(Arc<AtomicBool>);

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/shaper-playthrough")
}

fn aim(world: &mut World, at: Vec3, offset: Vec3) {
    world.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
    let (mut tf, mut projection, mut view) =
        world.query::<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>().single_mut(world).unwrap();
    *tf = Transform::from_translation(at + offset).looking_at(at, Vec3::Y);
    *projection = Projection::Perspective(PerspectiveProjection { fov: 0.68, near: 0.08, far: 2600., ..default() });
    view.mode = Fvr03ProductionVoxelCameraMode::Orbit;
}

fn position(world: &mut World, p: Vec3) -> Vec2 {
    let (cam, tf) =
        world.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(world).unwrap();
    cam.world_to_viewport(tf, p).unwrap()
}

fn shot(world: &mut World, name: &str) {
    world.spawn(Screenshot::primary_window()).observe(save_to_disk(folder().join(format!("{name}.png"))));
}

#[derive(Default)]
struct Playback {
    frame: u32,
    start: Option<Vec3>,
    walking: bool,
    before: Option<Quat>,
    errors: Vec<&'static str>,
    previous_balls: usize,
    pickup_cursor: Option<Vec2>,
    pickup_at: Option<Vec2>,
    ball: Option<WorldEntityId>,
    show_grip_at: f64,
    design: Option<Arc<bevy_ferracotta::ferracotta_core::CreatureBlueprint>>,
    kiln: Option<Vec3>,
    shots: usize,
}

// The real desktop runner hands its runtime to a worker between updates.
// Send camera and gameplay gestures only on a turn with world ownership.
// The embedded editor uses Bevy's ordinary PreUpdate pointer, even between
// simulation ticks. Keep all test focus and input inside this hidden window.
fn virtual_window(
    mut commands: Commands,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    studio: Res<bevy_ferracotta::StudioSession>,
    mut count: Local<usize>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
) {
    let mut primary = windows.single_mut().unwrap();
    let w = primary.bypass_change_detection();
    w.focused = true;
    if studio.is_open() {
        *count += 1;
        let size = w.size();
        if *count == 45 {
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(folder().join("studio.png")));
        }
        if *count >= 50 {
            w.set_cursor_position(Some(Vec2::new(229., 45.) * (size.x / 1280.).min(size.y / 760.)));
        }
        if *count == 55 {
            mouse.press(MouseButton::Left);
        }
        assert!(*count < 100, "Studio did not respond to Create ball");
    }
    if *count == 55 && !studio.is_open() || *count == 56 {
        mouse.release(MouseButton::Left);
        *count = 57;
    }
}

fn input(world: &mut World, mut state: Local<Playback>) {
    if state.frame == 109 && world.resource::<bevy_ferracotta::StudioSession>().is_open() {
        return;
    }
    if state.frame == 169 && world.resource::<hearthling::ferracotta::kiln::Kiln>().active() {
        let times = [(0.24, "lit"), (1.42, "pull"), (2.91, "form"), (4.19, "turn"), (5.99, "ears"), (7.12, "eyes")];
        if let (Some(&(at, name)), Some(t)) =
            (times.get(state.shots), hearthling::ferracotta::birth::review_clock(world))
        {
            if t >= at {
                shot(world, name);
                state.shots += 1;
            }
        }
        return;
    }
    if !world.get_resource::<island::IslandAssets>().is_some_and(|a| a.spawned) {
        return;
    }
    if state.frame == 0
        && world.query_filtered::<&Name, With<ImageNode>>().iter(world).any(|n| n.as_str() == "First light")
    {
        return;
    }
    let Some((marker, pose)) = world.query::<(&Fvr04ProductionCreatureVisualMarker, &Transform)>().iter(world).next()
    else {
        return;
    };
    let (id, p, animation) = (marker.stable_id, pose.translation, marker.animation);
    let scene = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
    let lead = scene.led_creature();
    let held = scene.player_held_object();
    let eggs = scene.island_dressing_state().unwrap().eggs.len();
    let stored = scene.island_dressing_state().unwrap().satchel.len();
    let frame = state.frame;
    state.frame += 1;
    let window = world.query_filtered::<&Window, With<PrimaryWindow>>().single(world).unwrap();
    let size = window.size();
    let cursor = match frame {
        34..=39 | 64..=65 => position(world, p + Vec3::Y * 0.35),
        66..=68 => state.pickup_cursor.unwrap(),
        40..=59 => size * Vec2::new(0.82, 0.58),
        69..=80 => size * Vec2::new(0.63, 0.54),
        84..=88 => size * Vec2::new(0.76, 0.39),
        89..=92 => size * Vec2::new(0.44, 0.61),
        110..=113 => Vec2::new(229., 45.) * (size.x / 1280.).min(size.y / 760.),
        129..=135 => size * Vec2::new(0.48, 0.59),
        _ => size * Vec2::new(0.66, 0.48),
    };
    // Feed only Bevy's virtual input state. Winit never receives focus or
    // position requests. The OS cursor remains on the user's own desktop.
    let mut primary = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
    let w = primary.bypass_change_detection();
    w.focused = true;
    w.set_cursor_position(Some(cursor));
    if frame == 0 {
        let mut clock = world.resource_mut::<ProductionGpuBrainTickScheduleResource>();
        if clock.is_paused() {
            clock.toggle_playback();
        }
        world.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
    }
    if frame < 4 {
        return;
    }
    if frame.is_multiple_of(5) {
        eprintln!(
            "playthrough {frame} at {p:.2?} {animation:?}, lead {lead:?}, held {held:?}, balls {eggs}, stored {stored}"
        );
    }
    let right = MouseButton::Right;
    let left = MouseButton::Left;
    match frame {
        4 => {
            let mut live = world.non_send_mut::<ProductionGpuBrainRuntimeResource>();
            use alife_world::shaping::Brush;
            for (i, tool) in [Brush::Soil, Brush::Stone, Brush::Sand, Brush::Grass].into_iter().enumerate() {
                for k in -6..=6 {
                    let z = k as f32;
                    let x = 84. + i as f32 * 3.5 + 1.35 * (z * 0.47).sin();
                    live.runtime
                        .shape_island(alife_world::Shape::Paint {
                            center: [x, 195. + z],
                            tool,
                            radius: 1.16,
                            strength: 1.,
                            softness: 0.55,
                            target: 0.,
                        })
                        .unwrap();
                }
            }
            aim(world, Vec3::new(93., 9., 185.), Vec3::new(14., 29., 37.));
        }
        18 => shot(world, "island"),
        19 => {
            let s = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world().terrain().unwrap().surface();
            aim(world, Vec3::new(89., s.bed_height(89., 195.).unwrap(), 195.), Vec3::new(1., 9., 9.));
        }
        24 => shot(world, "paths"),
        25 => aim(world, p + Vec3::Y * 0.36, Vec3::new(0.45, 1.36, 3.42)),
        27 | 31 => {
            let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
            for k in [KeyCode::ControlLeft, KeyCode::ShiftLeft, KeyCode::KeyH] {
                keys.press(k);
            }
        }
        28 | 32 => {
            let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
            for k in [KeyCode::ControlLeft, KeyCode::ShiftLeft, KeyCode::KeyH] {
                keys.release(k);
            }
        }
        30 => shot(world, "bones"),
        33 => {
            if world.query::<&god_hand::HandPlayer>().iter(world).next().is_none() {
                state.errors.push("hand skeleton missing");
            }
            if !world.query_filtered::<&bevy::gltf::GltfMaterialName, With<MeshMaterial3d<bevy_ferracotta::CreatureSurfaceMaterial>>>()
                .iter(world).any(|n| &**n=="Kiln red | burnished slip") {
                state.errors.push("the hand is missing its Ferracotta clay material");
            }
            shot(world, "hover");
        }
        37 => {
            state.start = Some(p);
            world.resource_mut::<ButtonInput<MouseButton>>().press(right);
        }
        38 => {
            if lead != Some(id) {
                state.errors.push("right press missed the creature");
            }
        }
        41..=58 => {
            if world
                .query::<(&Fvr04ProductionCreatureVisualMarker, &bevy_ferracotta::CreatureAnimationDriver)>()
                .iter(world)
                .any(|(m, a)| {
                    m.stable_id == id
                        && a.activity == bevy_ferracotta::ferracotta_core::AnimationActivity::Moving
                        && a.target.is_some()
                })
            {
                state.walking = true;
            }
            if frame == 47 || frame == 57 {
                shot(world, &format!("lead-{frame}"));
            }
        }
        59 => {
            if !state.walking || state.start.unwrap().distance(p) < 0.055 {
                state.errors.push("leading did not move the rig");
            }
            world.resource_mut::<ButtonInput<MouseButton>>().release(right);
        }
        61 => {
            if lead.is_some() {
                state.errors.push("leading stuck after release");
            }
            aim(world, p + Vec3::Y * 0.4, Vec3::new(0.68, 1.82, 4.1));
        }
        65 => {
            state.pickup_cursor = Some(cursor);
            state.pickup_at = Some(p.xz());
            world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
            world.resource_mut::<ButtonInput<MouseButton>>().press(right);
        }
        66 => {
            if held != Some(id) {
                state.errors.push("pickup missed the creature");
            }
            world.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::ShiftLeft);
            world.resource_mut::<ButtonInput<MouseButton>>().release(right);
        }
        68 => {
            if state.pickup_at.unwrap().distance(p.xz()) > 0.15 {
                state.errors.push("the initial lift jumped to a tile behind the creature");
            }
            shot(world, "lift");
        }
        72 => {
            if held != Some(id) {
                state.errors.push("a stationary Shift + right-click did not keep the creature in hand");
            }
            shot(world, "carry");
        }
        75 => world.resource_mut::<ButtonInput<MouseButton>>().press(left),
        76 => world.resource_mut::<ButtonInput<MouseButton>>().release(left),
        81 => {
            if held.is_some() {
                state.errors.push("creature was not released");
            }
            aim(world, Vec3::new(95., 9., 185.), Vec3::new(1., 7., 12.));
        }
        85 => {
            state.before = Some(
                world.query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>().single(world).unwrap().rotation,
            );
            world.resource_mut::<ButtonInput<MouseButton>>().press(right);
        }
        92 => {
            let rot =
                world.query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>().single(world).unwrap().rotation;
            if state.before.unwrap().angle_between(rot) < 0.08 {
                state.errors.push("no camera orbit");
            }
            world.resource_mut::<ButtonInput<MouseButton>>().release(right);
        }
        94 => shot(world, "pavilion"),
        96 => {
            state.previous_balls = eggs;
            world.resource_mut::<hearthling::ferracotta::kiln::Kiln>().pending_pick =
                Some(Ray3d::new(Vec3::new(97.07, 80., 179.8), Dir3::NEG_Y));
        }
        108 => {
            if !world.resource::<bevy_ferracotta::StudioSession>().is_open() {
                state.errors.push("Studio not open");
            }
            if world.query_filtered::<&Visibility, With<DockRoot>>().iter(world).any(|v| *v != Visibility::Hidden) {
                state.errors.push("care controls visible in the Studio");
            }
            shot(world, "studio-opening");
        }
        119 => {
            shot(world, "new-ball");
            if eggs <= state.previous_balls {
                state.errors.push("Create ball did not create a clay ball");
            }
        }
        121 => {
            let mut live = world.non_send_mut::<ProductionGpuBrainRuntimeResource>();
            if let Some(&ball) = live.runtime.world().island_dressing_state().unwrap().eggs.keys().next_back() {
                state.design = live.runtime.world().island_dressing_state().unwrap().eggs[&ball].form.clone();
                let ball = WorldEntityId(ball);
                state.ball = Some(ball);
                live.runtime.begin_player_hold(ball).unwrap();
                world.resource_mut::<god_hand::HandInteraction>().pin(ball);
            }
            world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyX);
        }
        122 => world.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::KeyX),
        128 => {
            if stored != 1 {
                state.errors.push("ball did not reach inventory");
            }
            shot(world, "inventory");
        }
        129 => {
            let scene = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
            let ground = scene.terrain().unwrap().surface().bed_height(94., 194.).unwrap();
            aim(world, Vec3::new(94., ground, 194.), Vec3::new(0.3, 2.9, 3.7));
        }
        131 => {
            let slot = world
                .query::<(Entity, &AccessibilityNode, &UiPointer)>()
                .iter(world)
                .find_map(|(e, a, _)| {
                    a.label().is_some_and(|s| s.starts_with("Take ") && s.contains("Awakening paused")).then_some(e)
                })
                .expect("stored clay ball in satchel");
            world.entity_mut(slot).insert(UiPointer::Pressed);
            world.resource_mut::<ButtonInput<MouseButton>>().press(left);
        }
        132 => {
            assert_eq!(held, state.ball);
            assert_eq!(stored, 0);
            world.resource_mut::<ButtonInput<MouseButton>>().release(left);
            state.show_grip_at = world.resource::<Time<Real>>().elapsed_secs_f64() + 0.6;
        }
        133 => {
            // Settle the live fingers around the actual Studio ball, including
            // the close-zoom offset, before dropping it for Kiln selection.
            assert_eq!(held, state.ball);
            if world.resource::<Time<Real>>().elapsed_secs_f64() < state.show_grip_at {
                state.frame = 133;
            } else {
                shot(world, "carry-ball");
            }
        }
        134 => world.resource_mut::<ButtonInput<MouseButton>>().press(left),
        135 => world.resource_mut::<ButtonInput<MouseButton>>().release(left),
        138 => {
            assert!(held.is_none());
            let scene = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
            let village = scene.village_snapshot();
            let kiln = village.pieces.values().find(|p| p.kind == "egg_incubator_cradle").unwrap();
            let pos = Vec3::new(kiln.x, scene.terrain().unwrap().surface().bed_height(kiln.x, kiln.z).unwrap(), kiln.z);
            state.kiln = Some(pos);
            world.resource_mut::<hearthling::ferracotta::kiln::Kiln>().pending_pick =
                Some(Ray3d::new(pos + Vec3::Y * 50., Dir3::NEG_Y));
        }
        144 | 164 => {
            assert!(world.resource::<hearthling::ferracotta::kiln::Kiln>().active());
            world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Enter);
        }
        145 | 165 => world.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::Enter),
        161 => shot(world, "kiln"),
        168 => {
            assert!(world.resource::<hearthling::ferracotta::kiln::Kiln>().active());
        }
        169 => {
            assert_eq!(state.shots, 6, "the kiln closed before the live awakening finished");
            assert!(hearthling::ferracotta::birth::review_clock(world).is_none());
            let layer = bevy::camera::visibility::RenderLayers::layer(27);
            assert!(
                !world
                    .query_filtered::<&bevy::camera::visibility::RenderLayers, With<Mesh3d>>()
                    .iter(world)
                    .any(|l| *l == layer),
                "the newborn is still isolated in the kiln"
            );
            aim(world, state.kiln.unwrap() + Vec3::Y * 0.35, Vec3::new(1.4, 1.6, 3.2));
        }
        182 => shot(world, "awake"),
        205 => {
            assert_eq!(eggs, state.previous_balls);
            let scene = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
            let forms = &scene.island_dressing_state().unwrap().clay_forms;
            assert!(forms.len() >= 2 && state.design.as_ref().is_some_and(|bp| forms.values().any(|v| v == bp)));
            assert!(world.query::<&Fvr04ProductionCreatureVisualMarker>().iter(world).count() >= 2);
            assert!(state.errors.is_empty(), "{:?}", state.errors);
            world.resource::<Finished>().0.store(true, Ordering::Relaxed);
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

#[test]
#[ignore = "Silent hidden-window GPU playthrough. Run individually with --ignored --test-threads=1."]
fn workshop_playthrough() {
    std::fs::create_dir_all(folder()).unwrap();
    let session = folder().join(format!(
        "test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis()
    ));
    std::fs::create_dir_all(&session).unwrap();
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::MinSpecComfort1080p,
    )
    .unwrap();
    launch.app_launch.start_paused = false;
    launch.world_source = ProductionWorldSource::NewGame { seed: 1797992995685 };
    launch.smoke_seconds = Some(600);
    launch.population = Some(1);
    launch.ui_settings_path = Some(session.join("settings.json"));
    launch.run_mode = Some(crate::ProductionRunMode::OneX);
    let (mut app, _) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    let world = app.world_mut();
    let mut win = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
    win.visible = false;
    win.focused = false;
    win.mode = bevy::window::WindowMode::Windowed;
    let done = Finished::default();
    app.insert_resource(done.clone())
        .insert_resource(menu::MenuState::default())
        .add_systems(PreUpdate, virtual_window.after(bevy::input::InputSystems))
        .add_systems(Update, input.before(ProductionVoxelPresentationSet::Input))
        .add_systems(Last, |mut windows: Query<&mut Window, With<PrimaryWindow>>| {
            let mut primary = windows.single_mut().unwrap();
            let w = primary.bypass_change_detection();
            w.focused = false;
            w.set_cursor_position(None);
        });
    assert!(app.run().is_success());
    assert!(done.0.load(Ordering::Relaxed), "playthrough timed out");
}
