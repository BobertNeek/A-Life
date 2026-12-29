//! Exercise the real frontend on an isolated new island. Run this ignored
//! test alone. No desktop clicks, audio, saved settings or hand-built rigs.
mod care;

use super::super::*;
use crate::{ProductionFrontendProfileId, ProductionVoxelLaunchConfig, ProductionWorldSource};
use bevy::{
    render::view::screenshot::{save_to_disk, Screenshot},
    window::{FileDragAndDrop, PrimaryWindow},
};
use bevy_ferracotta::{CreatureBlueprintComponent, CreatureVisualRig};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[derive(Resource, Default, Clone)]
struct Finished(Arc<AtomicBool>);

const WORKSHOP_FOV: f32 = 0.68;
const CARRY_CAMERA: Vec3 = Vec3::new(0.68, 1.82, 4.1);

fn folder() -> PathBuf {
    // A packaged test must not overwrite the checkout's images or settings.
    crate::ca12_workspace_root().join("target/shaper-playthrough")
}

#[derive(Resource)]
struct WorkshopCard {
    path: PathBuf,
    family: bevy_ferracotta::ferracotta_core::CreatureBlueprint,
}

impl WorkshopCard {
    fn read(path: PathBuf) -> Self {
        let family = bevy_ferracotta::decode_card(&std::fs::read(&path).unwrap()).expect("editable PNG family");
        assert!(family.variants.is_some(), "provide a complete five-form family");
        Self { path, family }
    }
}

fn load_workshop_card(app: &mut App) {
    if let Some(path) = std::env::var_os("QUALIA_WORKSHOP_CARD").map(PathBuf::from) {
        app.insert_resource(WorkshopCard::read(path));
    }
}

fn aim(world: &mut World, at: Vec3, offset: Vec3) {
    world.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
    // Match production CameraTravel::cancel so an in-flight orchard HandFocus or
    // map glide cannot pull the staged camera away before pointer projection.
    #[cfg(feature = "gpu-runtime")]
    if let Some(mut dock) = world.get_resource_mut::<State>() {
        dock.hand_focus = None;
        dock.framing = None;
    }
    if let Some(mut glide) = world.get_resource_mut::<menu::island_map::Glide>() {
        glide.cancel();
    }
    let (mut tf, mut projection, mut view) =
        world.query::<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>().single_mut(world).unwrap();
    *tf = Transform::from_translation(at + offset).looking_at(at, Vec3::Y);
    *projection =
        Projection::Perspective(PerspectiveProjection { fov: WORKSHOP_FOV, near: 0.08, far: 2600., ..default() });
    view.mode = Fvr03ProductionVoxelCameraMode::Orbit;
}

fn position(world: &mut World, p: Vec3) -> Vec2 {
    try_position(world, p).expect("staged point must be in front of the camera")
}

fn try_position(world: &mut World, p: Vec3) -> Option<Vec2> {
    let (cam, tf) =
        world.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(world).unwrap();
    cam.world_to_viewport(tf, p).ok()
}

fn shot(world: &mut World, name: &str) {
    world.spawn(Screenshot::primary_window()).observe(save_to_disk(folder().join(format!("{name}.png"))));
}

// Use the propagated skin and the actual ball in the frame before release.
// A creature with its own terracotta surface must not satisfy the hand check.
fn record_carry(world: &mut World, id: WorldEntityId) {
    use bevy::mesh::skinning::SkinnedMesh;
    use live_food_projection::LiveCareObject;
    let (root, pose, rig, visibility) = world
        .query::<(Entity, &Transform, &god_hand::HandPlayer, &Visibility)>()
        .single(world)
        .expect("one bound Shaper hand");
    assert_ne!(*visibility, Visibility::Hidden);
    let (anchor, scale) = (rig.anchor(pose), pose.scale.x);
    let mut parts = vec![root];
    let mut clay = None;
    while let Some(part) = parts.pop() {
        if let Some(children) = world.get::<Children>(part) {
            parts.extend(children.iter());
        }
        let Some(label) = world.get::<bevy::gltf::GltfMaterialName>(part) else { continue };
        if matches!(&**label, "Kiln red | burnished slip" | "Body • Terracotta")
            && world.get::<MeshMaterial3d<bevy_ferracotta::CreatureSurfaceMaterial>>(part).is_some()
        {
            clay = Some((part, label.0.clone()));
            break;
        }
    }
    let (part, material) = clay.expect("the hand is missing its Ferracotta clay material");
    let mut joints = std::collections::BTreeMap::new();
    for &bone in &world.get::<SkinnedMesh>(part).expect("skinned clay").joints {
        let name = world.get::<Name>(bone).unwrap().as_str().to_owned();
        let matrix = world.get::<GlobalTransform>(bone).unwrap().to_matrix();
        assert!(joints.insert(name, matrix.to_cols_array()).is_none());
    }
    let (_, ball_pose, mesh) = world
        .query_filtered::<(&ChildOf, &GlobalTransform, &Mesh3d), With<hearthling::ferracotta::birth::Ball>>()
        .iter(world)
        .find(|(parent, ..)| world.get::<LiveCareObject>(parent.parent()).is_some_and(|obj| obj.0 == id))
        .expect("the held ball has a visible mesh");
    let center = ball_pose.translation();
    // The nominal grip radius does not include the ripples in the wet clay.
    let mesh = world.resource::<Assets<Mesh>>().get(&mesh.0).expect("held clay mesh");
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(vertices)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        panic!("missing clay positions");
    };
    let indices: Vec<_> = mesh.indices().expect("indexed clay").iter().collect();
    let hand = world.resource::<god_hand::HandInteraction>();
    assert_eq!(hand.held, Some(id));
    assert_eq!(hand.grip_radius, live_food_projection::CLAY_RADIUS);
    let contact = hand.position.expect("contact with the clay ball");
    let report = serde_json::json!({
        "ball": id.raw(), "center": center.to_array(), "radius": hand.grip_radius,
        "contact": contact.to_array(), "hand_scale": scale, "anchor": anchor.to_array(),
        "material": material, "joints": joints, "clay": {
            "transform": ball_pose.to_matrix().to_cols_array(), "vertices": vertices, "indices": indices
        }
    });
    std::fs::write(folder().join("carry-ball.json"), serde_json::to_vec(&report).unwrap()).unwrap();
}

#[derive(Default)]
struct Playback {
    frame: u32,
    founder: Option<WorldEntityId>,
    start: Option<Vec3>,
    walking: bool,
    before: Option<Quat>,
    errors: Vec<&'static str>,
    previous_balls: usize,
    pickup_cursor: Option<Vec2>,
    pickup_at: Option<Vec2>,
    carry_site: usize,
    refocus: u32,
    drop_site: usize,
    ball: Option<WorldEntityId>,
    show_grip_at: f64,
    grip_wait: u32,
    grip_frames: u32,
    design: Option<Arc<bevy_ferracotta::ferracotta_core::CreatureBlueprint>>,
    kiln: Option<Vec3>,
    shots: usize,
}

impl Playback {
    fn carry_cursor(&mut self, frame: u32, valid: Option<bool>) -> Vec2 {
        // Input runs before the hand. Probe at 69, use the preceding hover's
        // ring to retry once per update, then click in place at 75.
        const SITES: [Vec2; 4] =
            [Vec2::new(0.63, 0.54), Vec2::new(0.50, 0.75), Vec2::new(0.35, 0.62), Vec2::new(0.74, 0.68)];
        if (70..=74).contains(&frame) && valid != Some(true) {
            self.carry_site += 1;
        }
        *SITES.get(self.carry_site).expect("no valid set-down preview around the creature")
    }
}

#[test]
fn workshop_carry_waits_for_clear_ground_at_the_pavilion_hearth() {
    // The recorded post-lead view put the first cursor inside the hearth.
    let root = Vec3::new(94.45, 9.93, 183.67);
    let center = alife_world::NURSERY_CENTER;
    let mut scene = alife_world::HeadlessScenarioBuilder::new(1797992995685)
        .agent("walker", OrganismId(1), Vec3f::new(root.x - center.x, root.z - center.z, 0.))
        .build()
        .unwrap();
    scene.enable_island_v2_for_new_game().unwrap();
    let terrain = scene.terrain().unwrap().clone();
    let focus = root + Vec3::Y * 0.4;
    let camera = Transform::from_translation(focus + CARRY_CAMERA).looking_at(focus, Vec3::Y);
    let hit = |uv| {
        let ray = god_hand::hover_ray(&camera, WORKSHOP_FOV, Vec2::new(1920., 1080.), uv).normalize();
        let point = |v: Vec3| Vec3f::new(v.x, v.y, v.z);
        terrain.surface().ray_hit(point(camera.translation), point(ray), 10_000.).unwrap()
    };
    let id = scene.entity_id("walker").unwrap();
    let mut playback = Playback::default();
    let lifted = scene.begin_player_hold(id).unwrap();
    let blocked = hit(playback.carry_cursor(69, Some(true)));
    let valid = scene.move_player_hold(blocked).is_ok();
    assert!(!valid);
    assert_eq!(scene.entity(id).unwrap().position, lifted);
    assert_eq!(scene.player_held_object(), Some(id));

    let retry = playback.carry_cursor(70, Some(valid));
    let clear = hit(retry);
    let valid = scene.move_player_hold(clear).is_ok();
    assert!(valid);
    for frame in 71..=75 {
        assert_eq!(playback.carry_cursor(frame, Some(valid)), retry);
    }
    assert_eq!(scene.release_player_hold().unwrap(), Some(id));
    let landed = scene.entity(id).unwrap().position;
    assert_eq!((landed.x, landed.z), (clear.x, clear.z));
}

#[derive(bevy::ecs::system::SystemParam)]
struct StudioInput<'w, 's> {
    card: Option<Res<'w, WorkshopCard>>,
    bank: Option<Res<'w, bevy_ferracotta::StudioFormBank>>,
    drops: MessageWriter<'w, FileDragAndDrop>,
    labels: Query<'w, 's, (&'static Text, &'static ComputedNode, &'static bevy::ui::UiGlobalTransform)>,
}

// The real desktop runner hands its runtime to a worker between updates.
// Send camera and gameplay gestures only on a turn with world ownership.
// The embedded editor uses Bevy's ordinary PreUpdate pointer, even between
// simulation ticks. Keep all test focus and input inside this hidden window.
fn virtual_window(
    mut commands: Commands,
    mut windows: Query<(Entity, &mut Window), With<PrimaryWindow>>,
    studio: Res<bevy_ferracotta::StudioSession>,
    mut count: Local<usize>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    mut editor: StudioInput,
) {
    let (window, mut primary) = windows.single_mut().unwrap();
    let w = primary.bypass_change_detection();
    w.focused = true;
    if studio.is_open() {
        *count += 1;
        if let Some(card) = editor.card.as_deref() {
            if *count == 8 {
                editor.drops.write(FileDragAndDrop::DroppedFile { window, path_buf: card.path.clone() });
            }
            if *count == 45 {
                let bank = editor.bank.as_deref().expect("Studio form bank");
                assert!(bank.pack_for_save() == card.family, "Studio did not import the dropped family");
            }
        }
        if *count == 45 {
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(folder().join("studio.png")));
        }
        if (50..=55).contains(&*count) {
            // File buttons in a card-enabled session change the toolbar width.
            // Point at the actual label in physical pixels, then convert to the window's logical units.
            let (_, _, button) = editor
                .labels
                .iter()
                .find(|(text, node, _)| text.as_str() == "Create ball" && node.size().min_element() > 0.)
                .expect("visible Create ball button");
            let cursor = button.translation / w.scale_factor();
            w.set_cursor_position(Some(cursor));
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
    let feet = scene.entity(id).map(|o| Vec2::new(o.position.x, o.position.z));
    let eggs = scene.island_dressing_state().unwrap().eggs.len();
    let stored = scene.island_dressing_state().unwrap().satchel.len();
    let frame = state.frame;
    state.frame += 1;
    let window = world.query_filtered::<&Window, With<PrimaryWindow>>().single(world).unwrap();
    let size = window.size();
    let cursor = match frame {
        34..=37 | 63..=65 => {
            // A running founder can move out of the close-up while the camera settles.
            // Reframe it and wait for a real hover before starting either gesture.
            let at = p + Vec3::Y * 0.35;
            let hit = world.resource::<Fvr03ProductionVoxelSelectionResource>().hovered;
            let poised = !matches!(frame, 37 | 65) || hit.is_some_and(|h| h.stable_id == Some(id));
            let Some(cursor) =
                try_position(world, at).filter(|c| poised && (*c / size - Vec2::splat(0.5)).abs().max_element() < 0.36)
            else {
                state.refocus += 1;
                assert!(state.refocus <= 12, "could not point at the founder, hovered {hit:?}");
                aim(world, at, Vec3::new(0.4, 2.6, 4.5));
                state.frame = if frame < 40 { 34 } else { 63 };
                return;
            };
            cursor
        }
        38..=39 => try_position(world, p + Vec3::Y * 0.35).unwrap_or(size * 0.5),
        66..=68 => state.pickup_cursor.unwrap(),
        40..=59 => size * Vec2::new(0.82, 0.58),
        69..=80 => size * state.carry_cursor(frame, world.resource::<god_hand::HandInteraction>().placement_valid),
        84..=88 => size * Vec2::new(0.76, 0.39),
        89..=92 => size * Vec2::new(0.44, 0.61),
        129..=135 => {
            let sites = [[0.48, 0.59], [0.38, 0.68], [0.62, 0.56], [0.42, 0.74], [0.68, 0.69]];
            size * Vec2::from(*sites.get(state.drop_site).expect("no clear place for the ball"))
        }
        _ => size * Vec2::new(0.66, 0.48),
    };
    // Feed only Bevy's virtual input state. Winit never receives focus or
    // position requests. The OS cursor remains on the user's own desktop.
    let mut primary = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
    let w = primary.bypass_change_detection();
    w.focused = true;
    w.set_cursor_position(Some(cursor));
    if frame == 0 {
        state.founder = Some(id);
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
            aim(world, p + Vec3::Y * 0.4, CARRY_CAMERA);
        }
        65 => {
            state.pickup_cursor = Some(cursor);
            state.pickup_at = feet;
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
            if state.pickup_at.unwrap().distance(feet.unwrap()) > 0.15 {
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
        75 => {
            let hand = world.resource::<god_hand::HandInteraction>();
            assert_eq!(hand.held, Some(id));
            assert_eq!(held, Some(id));
            assert_eq!(hand.placement_valid, Some(true), "invalid set-down at {:?}", hand.ground);
            let ground = hand.ground.expect("set-down terrain hit");
            let raised =
                world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world().entity(id).unwrap().position;
            assert!(Vec2::new(raised.x, raised.z).distance(ground.xz()) < 0.01, "hold missed {ground:?}");
            assert!(state.pickup_at.unwrap().distance(ground.xz()) > 0.15, "carry did not move the creature");
            eprintln!("set-down preview {} at {ground:.3?} via {cursor:.1?}", state.carry_site);
            world.resource_mut::<ButtonInput<MouseButton>>().press(left);
        }
        76 => {
            // A pinned carry drops on press. Check both receivers before
            // mouse-up or the later right-click can mask a failed set-down.
            assert_eq!(held, None, "the world retained the creature after left press");
            assert_eq!(world.resource::<god_hand::HandInteraction>().held, None, "the hand retained the creature");
            eprintln!("playthrough 76 confirmed release before mouse-up");
            world.resource_mut::<ButtonInput<MouseButton>>().release(left);
        }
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
            if let Some(card) = world.get_resource::<WorkshopCard>() {
                assert!(state.design.as_deref() == Some(&card.family), "Create ball changed the family");
                eprintln!("Studio ball family {}", state.design.as_deref().unwrap().digest_hex());
            }
            world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyX);
        }
        122 => world.resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::KeyX),
        128 => {
            state.drop_site = 0;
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
        }
        133 => {
            // The satchel captures the pointer through the release. A slow
            // frame can span the whole grip animation while the hand is hidden.
            assert_eq!(held, state.ball);
            let visible = *world.query_filtered::<&Visibility, With<god_hand::HandPlayer>>().single(world).unwrap()
                != Visibility::Hidden;
            let grip = world.resource::<god_hand::HandInteraction>();
            let now = world.resource::<Time<Real>>().elapsed_secs_f64();
            state.grip_wait += 1;
            if state.grip_wait == 1 || state.grip_wait.is_multiple_of(12) {
                eprintln!(
                    "Satchel grip: visible {visible}, contact {:?}, placement {:?}, radius {}",
                    grip.position, grip.placement_valid, grip.grip_radius
                );
            }
            assert!(state.grip_wait < 90, "the satchel did not return the ball to the visible hand");
            if visible && grip.placement_valid == Some(false) {
                state.drop_site += 1;
            }
            if visible
                && grip.placement_valid == Some(true)
                && grip.position.is_some()
                && grip.grip_radius == live_food_projection::CLAY_RADIUS
            {
                if state.grip_frames == 0 {
                    state.show_grip_at = now + 0.6;
                }
                state.grip_frames += 1;
            } else {
                state.grip_frames = 0;
            }
            if state.grip_frames < 10 || now < state.show_grip_at {
                state.frame = 133;
            } else {
                record_carry(world, held.expect("ball in the Shaper's hand"));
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
            let (child, skin) = world
                .query_filtered::<(&Fvr04ProductionCreatureVisualMarker, &CreatureBlueprintComponent), With<CreatureVisualRig>>()
                .iter(world)
                .find(|(m, _)| Some(m.stable_id) != state.founder)
                .expect("a new creature with a rendered rig");
            let scene = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
            let forms = &scene.island_dressing_state().unwrap().clay_forms;
            let saved = forms.get(&child.organism_id.raw()).expect("newborn has a saved Studio family");
            assert!(forms.len() >= 2 && state.design.as_ref() == Some(saved));
            if world.contains_resource::<WorkshopCard>() {
                let baby = saved.variants.as_ref().unwrap().baby.as_ref();
                assert!(baby == &skin.blueprint, "the rendered newborn differs from the card's baby");
                eprintln!("Awakened family {}", saved.digest_hex());
                eprintln!("Rendered baby {} on organism {}", skin.blueprint.digest_hex(), child.organism_id.raw());
            }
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
    load_workshop_card(&mut app);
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
