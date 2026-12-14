//! God hand presentation and pointer translation. Physical carrying stays in world.
use super::*;
use bevy::{gltf::Gltf, prelude::*, scene::SceneInstanceReady, window::CursorOptions};

const PATH: &str = "hand/wizard-god-hand.glb";
// Measured from the approved normalized five-pose source, in glTF model space.
const POSE_CONTACTS: [Vec3; 5] = [
    Vec3::new(0.429072, 2.320183, 0.345747),
    Vec3::new(0.447459, 2.356355, 0.230186),
    Vec3::new(0.320020, 1.459_97, 0.589970),
    Vec3::new(0.320020, 1.459_97, 0.589970),
    Vec3::new(0.439802, 2.342351, 0.279382),
];

fn pose_transform(camera_rotation: Quat, contact: Vec3, extent: f32, state: usize) -> Transform {
    let scale = pointer_scale(extent, state == 3);
    let lift = if matches!(state, 2 | 3) {
        0.0
    } else {
        extent * 0.012
    };
    anchored_pose(camera_rotation, contact + Vec3::Y * lift, scale, state)
}

fn anchored_pose(camera_rotation: Quat, anchor: Vec3, scale: f32, state: usize) -> Transform {
    // Right-hand asset: fingers +Y, dorsal surface -Z, thumb +X. Only the
    // camera heading follows the player. The palm stays over the ground
    // even when looking straight down. Reach from the lower right.
    let right = camera_rotation * Vec3::X;
    let heading = (-right.z).atan2(right.x);
    let dip: f32 = match state {
        1 => 8.0,
        2 | 3 => 11.0,
        _ => 5.0,
    };
    let rotation = Quat::from_rotation_y(heading + 37_f32.to_radians())
        * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2 - dip.to_radians())
        * Quat::from_rotation_y(std::f32::consts::PI);
    Transform {
        translation: anchor - rotation * (POSE_CONTACTS[state] * scale),
        rotation,
        scale: Vec3::splat(scale),
    }
}

fn pointer_scale(extent: f32, carrying: bool) -> f32 {
    if carrying {
        1.0
    } else {
        (extent / 24.0).clamp(0.1, 70.0)
    }
}

/// The live simulation can keep its last pick for several display frames.
/// Project the pointer through the current lens and camera after follow motion.
/// Only the visual hover moves here. Input owns the pick, stroke and grip.
fn hover_ray(camera: &Transform, fov: f32, size: Vec2, uv: Vec2) -> Vec3 {
    let screen = (uv - Vec2::splat(0.5)) * Vec2::new(size.x / size.y, -1.);
    camera.rotation * (screen * (2. * (0.5 * fov).tan())).extend(-1.)
}

fn body_hover_pose(
    camera: &Transform,
    lens: &bevy::camera::PerspectiveProjection,
    ray: Vec3,
    contact: Vec3,
    creature: bool,
) -> Transform {
    // The grip sits behind the head and can be entirely above a portrait.
    // Use its depth, keeping the fingertip on the viewer's side of the fur.
    // The ray has unit *forward* depth, even at the edges of the screen.
    let depth = (contact - camera.translation).dot(*camera.forward());
    let clearance: f32 = if creature { 0.82 } else { 0.45 };
    let depth = (depth - clearance.min(depth * 0.5)).max(2. * lens.near);
    let tip = camera.translation + ray * depth;
    let extent = 2. * depth * (lens.fov * 0.5).tan();
    // At portrait distances a world-space minimum can cover half the face.
    anchored_pose(camera.rotation, tip, (extent / 19.).min(70.), 1)
}

fn ground_under_pointer(eye: Vec3, ray: Vec3, terrain: &alife_world::WorldTerrain) -> Option<Vec3> {
    let direction = ray.normalize();
    let hit = terrain.surface().ray_hit(
        Vec3f::new(eye.x, eye.y, eye.z),
        Vec3f::new(direction.x, direction.y, direction.z),
        10000.,
    )?;
    Some(Vec3::new(hit.x, hit.y, hit.z))
}

/// Raise only the visible hand. Keep the ray hit and the pose's X/Z anchor fixed.
fn clear_ground(
    pose: &mut Transform,
    state: usize,
    ground: Vec3,
    height: impl Fn(Vec3) -> Option<f32>,
) {
    let scale = pose.scale.x;
    let across = pose.rotation * Vec3::NEG_X;
    let back = across.cross(Vec3::Y);
    // Bounds of the skinned Hover and Release poses at five degrees. The
    // fingers reach 0.196 below the anchor, the wrist sits at least 0.21 above.
    let mut floor = ground.y + 0.20 * scale;
    for z in [-0.10, 0.50, 1.10, 1.70, 2.32] {
        let depth = if z <= 1.10 { 0.20 } else { -0.18 };
        for x in [-0.50, 0.22, 0.94] {
            let at = ground + (across * x + back * z) * scale;
            if let Some(y) = height(at) {
                floor = floor.max(y + depth * scale);
            }
        }
    }
    let anchor = pose.transform_point(POSE_CONTACTS[state]);
    pose.translation.y += (floor + 0.07 - anchor.y).max(0.);
}

#[derive(Clone, Copy)]
struct FurRub {
    target: StableVoxelObjectRef,
    id: WorldEntityId,
    anchor_x: f32,
    last_x: f32,
    direction: i8,
    travel: f32,
    visual_offset: f32,
    last_pet_at: f64,
}

const RUB_REVERSAL_PX: f32 = 24.0;
const RUB_PET_COOLDOWN_SECS: f64 = 0.85;

impl FurRub {
    fn start(target: StableVoxelObjectRef, id: WorldEntityId, cursor_x: f32, now: f64) -> Self {
        Self {
            target,
            id,
            anchor_x: cursor_x,
            last_x: cursor_x,
            direction: 0,
            travel: 0.0,
            visual_offset: 0.0,
            last_pet_at: now,
        }
    }

    /// Track back-and-forth lateral stroking across fur. Returns `true` only when
    /// a genuine stroke reversal completes past the cooldown so holding still never spams.
    fn advance(&mut self, cursor_x: f32, now: f64) -> bool {
        if !cursor_x.is_finite() {
            return false;
        }
        let dx = cursor_x - self.last_x;
        self.last_x = cursor_x;
        self.visual_offset = ((cursor_x - self.anchor_x) / 140.0).clamp(-0.24, 0.24);
        if dx.abs() < 1.5 {
            return false;
        }
        let sign = if dx > 0.0 { 1 } else { -1 };
        if self.direction == 0 {
            self.direction = sign;
            self.travel = dx.abs();
            return false;
        }
        if sign == self.direction {
            self.travel = (self.travel + dx.abs()).min(160.0);
            return false;
        }
        let crossed = self.travel >= RUB_REVERSAL_PX;
        self.direction = sign;
        self.travel = dx.abs();
        self.anchor_x = self.anchor_x * 0.5 + cursor_x * 0.5;
        if crossed && now - self.last_pet_at >= RUB_PET_COOLDOWN_SECS {
            self.last_pet_at = now;
            true
        } else {
            false
        }
    }
}

#[derive(Resource, Default)]
pub(super) struct HandInteraction {
    pub ground: Option<Vec3>,
    ground_hover: bool,
    pressed: Option<(StableVoxelObjectRef, f64, Vec2)>,
    pending_pluck: Option<(VoxelTileCoord, f64)>,
    pub held: Option<WorldEntityId>,
    pub placement_valid: Option<bool>,
    #[cfg(feature = "gpu-runtime")]
    flick: Option<(Vec2, f64)>,
    #[cfg(feature = "gpu-runtime")]
    direct_prey_aim: Option<DirectPreyAim>,
    release_until: f64,
    stroke: Option<(WorldEntityId, f64)>,
    rub: Option<FurRub>,
    purr_cue: Option<Vec3>,
    pub position: Option<Vec3>,
    last_tile_click: Option<(VoxelTileCoord, f64)>,
    resume_follow_after_drop: bool,
    #[cfg(any(feature = "gpu-runtime", test))]
    reopened_chime: Option<ReopenedChimeGrip>,
}

impl HandInteraction {
    pub(super) fn is_stroking(&self, id: WorldEntityId) -> bool {
        self.stroke.is_some_and(|(target, _)| target == id)
            || self.rub.is_some_and(|rub| rub.id == id)
    }

    pub(super) fn take_purr_cue(&mut self) -> Option<Vec3> {
        self.purr_cue.take()
    }
}
const STROKE_SECONDS: f64 = 0.42;

/// A stroke starts and settles at the same point on the fur. A press causes
/// exactly one touch; holding the mouse cannot farm repeated care receipts.
fn stroke_offset(start: f64, now: f64, camera: Quat, extent: f32) -> Vec3 {
    let phase = (now - start) / STROKE_SECONDS;
    if !(0.0..1.0).contains(&phase) {
        return Vec3::ZERO;
    }
    let arc = (std::f32::consts::PI * phase as f32).sin();
    let sweep = (std::f32::consts::TAU * phase as f32).sin();
    pointer_scale(extent, false) * arc * (camera * Vec3::X * sweep * 0.22 - Vec3::Y * 0.045)
}

#[derive(Component)]
pub(super) struct GodHand;
#[derive(Component)]
struct HandSource(Handle<Gltf>);

fn hold_activation_delay_secs(kind: StableVoxelRefKind) -> f64 {
    match kind {
        StableVoxelRefKind::Resource => 0.08,
        _ => 0.4,
    }
}

fn should_recenter_camera_on_click(
    hovered: Option<StableVoxelObjectRef>,
    now: f64,
    last_tile_click: &mut Option<(VoxelTileCoord, f64)>,
) -> bool {
    let Some(tile) = hovered
        .filter(|s| s.kind == StableVoxelRefKind::Tile)
        .and_then(|s| s.tile)
    else {
        *last_tile_click = None;
        return false;
    };
    let is_double_click = last_tile_click.is_some_and(|(prev_tile, prev_at)| {
        prev_tile == tile && (0.0..=0.35).contains(&(now - prev_at))
    });
    if is_double_click {
        *last_tile_click = None;
        true
    } else {
        *last_tile_click = Some((tile, now));
        false
    }
}

fn grab_intent_target(
    hovered: Option<StableVoxelObjectRef>,
    world: Option<&alife_world::HeadlessWorld>,
) -> Option<StableVoxelObjectRef> {
    let target = hovered?;
    let id = target.stable_id?;
    (matches!(
        target.kind,
        StableVoxelRefKind::Creature | StableVoxelRefKind::Resource
    ) && world?.can_begin_player_hold(id))
    .then_some(target)
}

fn ripe_garden_tile(
    hovered: Option<StableVoxelObjectRef>,
    world: Option<&alife_world::HeadlessWorld>,
) -> Option<VoxelTileCoord> {
    let world = world?;
    if world.player_held_object().is_some() {
        return None;
    }
    let tile = hovered
        .filter(|s| s.kind == StableVoxelRefKind::Tile)
        .and_then(|s| s.tile)?;
    (world.orchard_gesture(tile) == Some(alife_world::orchard::OrchardGesture::Pick))
        .then_some(tile)
}
#[cfg(any(feature = "gpu-runtime", test))]
struct ReopenedChimeGrip {
    press: Vec2,
    moved: bool,
    direct: Option<ChimeDirectSeat>,
}

/// Review only. A retaken saved Chime is not ordinary first-party pickup.
#[cfg(any(feature = "gpu-runtime", test))]
const REOPENED_CHIME_COMMIT_REVIEW: bool = super::QUALIA_VILLAGE_REVIEW;

#[cfg(any(feature = "gpu-runtime", test))]
#[derive(Clone, Copy)]
struct ChimeDirectSeat {
    id: WorldEntityId,
    aim: Vec3f,
    raised: Vec3f,
}

#[cfg(any(feature = "gpu-runtime", test))]
struct ChimePointerEnd {
    focused: bool,
    escaped: bool,
    fresh_left_up: bool,
    cursor: Option<Vec2>,
    ground: Option<Vec3f>,
}

#[cfg(any(feature = "gpu-runtime", test))]
enum ReopenedChimeEnd<R> {
    Stock,
    Retained,
    Native(R),
}

#[cfg(any(feature = "gpu-runtime", test))]
fn live_reopened_chime_pose(world: &alife_world::HeadlessWorld) -> Option<(WorldEntityId, Vec3f)> {
    if world.terrain().is_none() || !world.player_holds_original_chime() {
        return None;
    }
    let id = world.player_held_object()?;
    Some((id, world.entity(id)?.position))
}

/// The existing exact native motion request; a denied or unsampled aim cannot
/// authorize a later release at a previously accepted World support.
#[cfg(any(feature = "gpu-runtime", test))]
fn submit_chime_direct_aim<E>(
    hand: &mut HandInteraction,
    aim: Vec3f,
    move_exact: impl FnOnce(Vec3f) -> Result<Vec3f, E>,
) {
    let raised = move_exact(aim).ok();
    if REOPENED_CHIME_COMMIT_REVIEW {
        if let Some(grip) = hand.reopened_chime.as_mut() {
            grip.direct =
                hand.held
                    .zip(raised)
                    .map(|(id, raised)| ChimeDirectSeat { id, aim, raised });
        }
    }
}

/// Reopened release exclusively uses a fresh focused pointer-up, an actual
/// crossed drag threshold, and the same accepted signed aim/raised pose.
/// The closure is the one native World release (and still rechecks its foot).
#[cfg(any(feature = "gpu-runtime", test))]
fn end_reopened_chime_pointer<R>(
    hand: &mut HandInteraction,
    live: Option<(WorldEntityId, Vec3f)>,
    input: ChimePointerEnd,
    release_exact: impl FnOnce() -> R,
) -> ReopenedChimeEnd<R> {
    if !REOPENED_CHIME_COMMIT_REVIEW {
        return ReopenedChimeEnd::Stock;
    }
    let Some(grip) = hand.reopened_chime.as_ref() else {
        return ReopenedChimeEnd::Stock;
    };
    let fits = input.focused
        && !input.escaped
        && input.fresh_left_up
        && input.cursor.is_some_and(|p| p.is_finite())
        && grip.moved
        && grip.direct.is_some_and(|w| {
            hand.held == Some(w.id) && live == Some((w.id, w.raised)) && input.ground == Some(w.aim)
        });
    if fits {
        return ReopenedChimeEnd::Native(release_exact());
    }
    reset_chime_hand(hand);
    hand.last_tile_click = None;
    ReopenedChimeEnd::Retained
}

#[cfg(feature = "gpu-runtime")]
fn keep_reopened_chime_on_menu(hand: &mut HandInteraction) -> bool {
    if !REOPENED_CHIME_COMMIT_REVIEW || hand.reopened_chime.is_none() {
        return false;
    }
    // Menu takes the pointer, not the saved raised World object.
    reset_chime_hand(hand);
    hand.last_tile_click = None;
    true
}

#[cfg(any(feature = "gpu-runtime", test))]
fn focused_left_press(
    focused: bool,
    mouse: &ButtonInput<MouseButton>,
    keyboard: &ButtonInput<KeyCode>,
) -> bool {
    focused
        && mouse.just_pressed(MouseButton::Left)
        && mouse.pressed(MouseButton::Left)
        && !keyboard.just_pressed(KeyCode::Escape)
}

/// Eligibility comes from the same feature-gated World Hand authority. No
/// generic ActivityToy is made selectable; a restored hold is not a new pickup.
#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn chime_body_pick_id(world: &alife_world::HeadlessWorld) -> Option<WorldEntityId> {
    if world.player_holds_original_chime() {
        return world.player_held_object();
    }
    world.entity_id("player-activity-toy").filter(|&id| {
        world
            .entity(id)
            .is_some_and(|object| object.kind == WorldObjectKind::ActivityToy)
            && world.can_begin_player_hold(id)
    })
}

#[cfg(any(feature = "gpu-runtime", test))]
fn adopt_reopened_chime(
    hand: &mut HandInteraction,
    world: &alife_world::HeadlessWorld,
    hovered: Option<StableVoxelObjectRef>,
    cursor: Option<Vec2>,
    clean_press: bool,
) -> bool {
    if !clean_press || hand.held.is_some() || !world.player_holds_original_chime() {
        return false;
    }
    let Some(id) = world.player_held_object() else {
        return false;
    };
    let Some(press) = cursor.filter(|p| p.is_finite()) else {
        return false;
    };
    if !hovered
        .is_some_and(|hit| hit.kind == StableVoxelRefKind::Resource && hit.stable_id == Some(id))
    {
        return false;
    }
    // Only the App gesture attaches here. World keeps its existing ID,
    // raised pose, last accepted support and pending release authority.
    hand.held = Some(id);
    hand.pressed = None;
    hand.stroke = None;
    hand.resume_follow_after_drop = false;
    hand.reopened_chime = Some(ReopenedChimeGrip {
        press,
        moved: false,
        direct: None,
    });
    true
}

#[cfg(any(feature = "gpu-runtime", test))]
fn allows_held_motion(hand: &mut HandInteraction, cursor: Option<Vec2>) -> bool {
    let Some(grip) = hand.reopened_chime.as_mut() else {
        return true;
    };
    let Some(cursor) = cursor.filter(|p| p.is_finite()) else {
        return false;
    };
    // A press or stationary button hold must not shift the seat toward the ray.
    grip.moved |= cursor.distance_squared(grip.press) >= 4.0 * 4.0;
    grip.moved
}

#[cfg(any(feature = "gpu-runtime", test))]
fn may_release_hand(local_id: Option<WorldEntityId>, world: &alife_world::HeadlessWorld) -> bool {
    let held = world.player_held_object();
    held.is_some() && (!world.player_holds_original_chime() || local_id == held)
}

#[cfg(any(feature = "gpu-runtime", test))]
fn reset_chime_hand(hand: &mut HandInteraction) {
    hand.reopened_chime = None;
    hand.held = None;
    hand.pressed = None;
    hand.resume_follow_after_drop = false;
}

#[cfg(any(feature = "gpu-runtime", test))]
fn detach_denied_reopened_chime(hand: &mut HandInteraction) {
    if hand.reopened_chime.is_some() {
        // Failed release leaves the World hold alive. A later deliberate
        // press may resume it; idle frames cannot retry or steer it.
        reset_chime_hand(hand);
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn clear_chime_hand_on_load(world: &mut World) {
    if !super::QUALIA_VILLAGE_REVIEW {
        return;
    }
    let restored = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .is_some_and(|runtime| runtime.runtime.world().player_holds_original_chime());
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        // Called only after the actual runtime/scene commit, not load staging.
        // Identical numeric ID, pose and ray can recur across loaded worlds.
        hand.direct_prey_aim = None;
        if restored || hand.reopened_chime.is_some() {
            // Even the same numeric ID from a committed reload needs a new
            // real press. Do not reset ordinary stock carry on load.
            reset_chime_hand(&mut hand);
        }
    }
}

#[derive(Component)]
pub(super) struct HandPlayer {
    clips: Vec<AnimationNodeIndex>,
    state: usize,
}

impl HandPlayer {
    pub(super) fn anchor(&self, pose: &Transform) -> Vec3 {
        pose.transform_point(POSE_CONTACTS[self.state])
    }
}
#[derive(Component)]
pub(super) struct SelectedTint {
    original: Handle<StandardMaterial>,
    highlighted: Handle<StandardMaterial>,
}

pub(super) fn spawn(world: &mut World) {
    world.init_resource::<HandInteraction>();
    let Some(server) = world.get_resource::<AssetServer>() else {
        return;
    };
    let scene = server.load(GltfAssetLabel::Scene(0).from_asset(PATH));
    let gltf = server.load(PATH);
    world
        .spawn((
            Name::new("Disembodied wizard god hand"),
            GodHand,
            HandSource(gltf),
            SceneRoot(scene),
            Transform::default(),
            Visibility::Hidden,
            Fvr04ProductionRuntimeSceneRoot,
        ))
        .observe(ready)
        .observe(shade_hand);
}

// Bake into the instance's vertex colors once. The same PBR pass and skinning
// then carry these details through every clip without screen-space shimmer.
fn shade_hand(
    event: On<SceneInstanceReady>,
    mut commands: Commands,
    children: Query<&Children>,
    parts: Query<(&Mesh3d, &bevy::gltf::GltfMaterialName)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for entity in children.iter_descendants(event.entity) {
        let Ok((handle, material)) = parts.get(entity) else {
            continue;
        };
        let Some(source) = meshes.get(&handle.0) else {
            continue;
        };
        if let Some(colors) = hand_colors(source, material) {
            let mut instance = source.clone();
            instance.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
            commands.entity(entity).insert(Mesh3d(meshes.add(instance)));
        }
    }
}

fn hand_colors(mesh: &Mesh, material: &str) -> Option<Vec<[f32; 4]>> {
    use bevy::mesh::VertexAttributeValues::{Float32x3, Float32x4};
    let Float32x3(positions) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    if material == "Short rounded ivory nails" {
        // Let the authored ivory show through at the free edge of each nail.
        let min = positions.iter().map(|p| p[1]).reduce(f32::min)?;
        let max = positions.iter().map(|p| p[1]).reduce(f32::max)?;
        return Some(
            positions
                .iter()
                .map(|p| {
                    let t = (p[1] - min) / (max - min).max(0.001);
                    let edge = ((t - 0.68) / 0.24).clamp(0., 1.);
                    [0.88 + 0.12 * t, 0.65 + 0.35 * edge, 0.72 + 0.28 * edge, 1.]
                })
                .collect(),
        );
    }
    if material != "Wizard warm skin" {
        return None;
    }
    let Float32x4(colors) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)? else {
        return None;
    };
    let Float32x4(weights) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)? else {
        return None;
    };
    let Float32x3(normals) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)? else {
        return None;
    };
    let mut result = colors.clone();
    for (i, color) in result.iter_mut().enumerate() {
        let [x, y, _] = positions[i];
        let [nx, _, nz] = normals[i];
        // Blended bone weights locate the flexion zones, including the thumb.
        let joint = (2. * (1. - weights[i].iter().copied().fold(0., f32::max))).min(1.);
        let dorsal = (-nz).max(0.);
        let tip = ((y - 1.8) * 2.)
            .clamp(0., 1.)
            .max(((x - 0.8) * 4.).clamp(0., 1.));
        let flush = (joint + 0.75 * tip).min(1.);
        // A shallow ridge over each extensor, fanning from wrist to finger root.
        let fan = (0.26 + 0.58 * y).min(1.);
        let mut ridge = 0_f32;
        for root in [0.345, 0.11, -0.135, -0.345] {
            let d = (x - root * fan) / 0.07;
            ridge = ridge.max((1. - d * d).max(0.).powi(2));
        }
        let palm = (1. - ((y - 0.84) / 0.55).powi(2)).max(0.);
        let between_fingers = nx * nx * ((y - 1.1) * 4.).clamp(0., 1.) * (1. - tip);
        let shade = 1. + dorsal * palm * (0.14 * ridge - 0.05) - 0.22 * between_fingers;
        color[0] *= shade * (0.95 + 0.06 * flush);
        color[1] *= shade * (0.96 - 0.19 * flush);
        color[2] *= shade * (1.13 - 0.15 * flush);
    }
    Some(result)
}

fn ready(
    event: On<SceneInstanceReady>,
    mut commands: Commands,
    sources: Query<&HandSource>,
    children: Query<&Children>,
    gltfs: Res<Assets<Gltf>>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut players: Query<&mut AnimationPlayer>,
) {
    let Ok(source) = sources.get(event.entity) else {
        return;
    };
    let Some(gltf) = gltfs.get(&source.0) else {
        return;
    };
    let (graph, clips) = AnimationGraph::from_clips(
        ["Hover", "Point", "Grab", "Carry", "Release"]
            .map(|name| gltf.named_animations[name].clone()),
    );
    let graph = graphs.add(graph);
    for entity in children.iter_descendants(event.entity) {
        // Render layers are per entity, not inherited by a glTF hierarchy.
        commands
            .entity(entity)
            .insert(crate::terrain_lighting::player_guide_layer());
        if let Ok(mut player) = players.get_mut(entity) {
            player.play(clips[0]).repeat();
            commands.entity(entity).insert((
                AnimationGraphHandle(graph.clone()),
                HandPlayer {
                    clips: clips.clone(),
                    state: 0,
                },
            ));
        }
    }
}

#[cfg(any(feature = "gpu-runtime", test))]
fn object_contact_position(
    object: &alife_world::WorldObject,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
    creature_scale: Vec3,
) -> Vec3 {
    let base = world_position_for_render(object.position, terrain_bound);
    match object.kind {
        WorldObjectKind::Agent => {
            base + Vec3::Y * creature_scale.y
                - Vec3::new(object.body_yaw.cos(), 0.0, object.body_yaw.sin())
                    * (0.18 * creature_scale.x)
        }
        WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy => {
            live_food_projection::care_object_center(object, terrain_bound, surface)
        }
        _ => base + Vec3::Y * 0.30,
    }
}

#[cfg(any(feature = "gpu-runtime", test))]
fn contact_id(hand: &HandInteraction) -> Option<WorldEntityId> {
    hand.held
        .or_else(|| hand.pressed.and_then(|(target, _, _)| target.stable_id))
}

#[cfg(any(feature = "gpu-runtime", test))]
/// Ring radii (metres) searched around the cursor when the exact carry point is unsupported.
const HOLD_SLIDE_RADII: [f32; 4] = [0.45, 0.9, 1.5, 2.2];

#[cfg(any(feature = "gpu-runtime", test))]
/// Ordered ground points for carrying an object toward `desired`.
///
/// The exact cursor point is tried first. When it lies on a boulder, shoreline, or steep bank
/// the world rejects it, so nearby rings are searched starting from the side facing the
/// object's current carry position (`current`). The held creature or food therefore slides
/// along the obstacle boundary under the hand instead of freezing on the far side of it.
/// The world remains the only authority that accepts or rejects each candidate.
fn hold_slide_candidates(
    desired: Vec3f,
    current: Option<Vec3f>,
    terrain_bound: bool,
) -> Vec<Vec3f> {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let lateral = |p: Vec3f| if terrain_bound { p.z } else { p.y };
    let at = |dx: f32, dl: f32| {
        if terrain_bound {
            Vec3f::new(desired.x + dx, desired.y, desired.z + dl)
        } else {
            Vec3f::new(desired.x + dx, desired.y + dl, desired.z)
        }
    };
    let toward_current = current
        .map(|c| (lateral(c) - lateral(desired), c.x - desired.x))
        .filter(|(dl, dx)| dl.hypot(*dx) > 1.0e-4)
        .map_or(0.0, |(dl, dx)| dl.atan2(dx));
    let mut candidates = Vec::with_capacity(1 + HOLD_SLIDE_RADII.len() * 8);
    candidates.push(desired);
    for radius in HOLD_SLIDE_RADII {
        for offset in [
            0.0,
            FRAC_PI_4,
            -FRAC_PI_4,
            FRAC_PI_2,
            -FRAC_PI_2,
            3.0 * FRAC_PI_4,
            -3.0 * FRAC_PI_4,
            PI,
        ] {
            let angle = toward_current + offset;
            candidates.push(at(radius * angle.cos(), radius * angle.sin()));
        }
    }
    candidates
}

#[cfg(any(feature = "gpu-runtime", test))]
/// Moves the current player hold to the first world-accepted slide candidate.
/// Returns the accepted ground point, or `None` when the hold stays where it was.
fn slide_player_hold(
    desired: Vec3f,
    current: Option<Vec3f>,
    terrain_bound: bool,
    mut try_move: impl FnMut(Vec3f) -> bool,
) -> Option<Vec3f> {
    // Ordinary open-ground movement needs neither allocation nor a ring search.
    if try_move(desired) {
        return Some(desired);
    }
    hold_slide_candidates(desired, current, terrain_bound)
        .into_iter()
        .skip(1)
        .find(|candidate| try_move(*candidate))
}

#[cfg(any(feature = "gpu-runtime", test))]
#[derive(Clone, Copy)]
struct DirectPreyAim {
    id: WorldEntityId,
    aim: Vec3f,
    held_pose: Vec3f,
}

#[cfg(any(feature = "gpu-runtime", test))]
impl DirectPreyAim {
    fn observe(
        id: WorldEntityId,
        aim: Vec3f,
        offered: Option<Vec3f>,
        held_pose: Vec3f,
    ) -> Option<Self> {
        // A nearby success is a carry preview, never consent to place there.
        (offered == Some(aim)).then_some(Self { id, aim, held_pose })
    }
}

#[cfg(any(feature = "gpu-runtime", test))]
fn terrain_prey_hold(
    local: Option<WorldEntityId>,
    world: &alife_world::HeadlessWorld,
) -> Option<(WorldEntityId, Vec3f)> {
    if !super::QUALIA_VILLAGE_REVIEW {
        return None;
    }
    let id = local?;
    if world.terrain().is_none() || world.player_held_object() != Some(id) {
        return None;
    }
    let body = world.entity(id)?;
    (body.kind == WorldObjectKind::Food
        && !body.consumed
        && body.carried_by.is_none()
        && !body.activity_hold
        && world.autonomous_critter(id).is_some())
    .then_some((id, body.position))
}

#[cfg(any(feature = "gpu-runtime", test))]
fn allows_prey_pointer_setdown(
    held: Option<(WorldEntityId, Vec3f)>,
    prior_direct: Option<DirectPreyAim>,
    pointer_up: bool,
    pointer_ground: Option<Vec3f>,
) -> bool {
    // This gate applies only to an ordinary focused pointer gesture with
    // matching custody. No retry on an idle frame after a refused release.
    let Some((id, pose)) = held else {
        return true;
    };
    pointer_up
        && prior_direct.is_some_and(|direct| {
            direct.id == id && direct.held_pose == pose && Some(direct.aim) == pointer_ground
        })
}

#[cfg(any(feature = "gpu-runtime", test))]
/// Live selection reference for a creature after it has been set down, so the HUD,
/// care dock, and speech target the creature at its landing tile.
fn dropped_creature_selection(
    id: WorldEntityId,
    ground: Vec3f,
    terrain_bound: bool,
) -> StableVoxelObjectRef {
    let tile = VoxelTileCoord::new(
        ground.x.floor() as i32,
        if terrain_bound { ground.z } else { ground.y }.floor() as i32,
    );
    StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(super) fn input(
    time: Res<Time<bevy::time::Real>>,
    mouse: Res<ButtonInput<MouseButton>>,
    keyboard: Res<ButtonInput<KeyCode>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut hand: ResMut<HandInteraction>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    #[cfg(feature = "gpu-runtime")] mut runtime: Option<
        NonSendMut<ProductionGpuBrainRuntimeResource>,
    >,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] mut ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    #[cfg(feature = "gpu-runtime")] surface: Res<creature_grounding::RenderedTerrainSurface>,
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_variables))] creatures: Query<
        (&Fvr04ProductionCreatureVisualMarker, &Transform),
        Without<Fvr03ProductionVoxelCamera>,
    >,
    mut cameras: Query<&mut Transform, With<Fvr03ProductionVoxelCamera>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let now = time.elapsed_secs_f64();
    if !window.focused || keyboard.just_pressed(KeyCode::Escape) {
        hand.last_tile_click = None;
    }
    if mouse.just_pressed(MouseButton::Left) && window.focused {
        #[cfg(feature = "gpu-runtime")]
        {
            hand.direct_prey_aim = None;
        }
        #[cfg(feature = "gpu-runtime")]
        let grab_target = grab_intent_target(
            selection.hovered,
            runtime.as_deref().map(|runtime| runtime.runtime.world()),
        );
        #[cfg(not(feature = "gpu-runtime"))]
        let grab_target = None::<StableVoxelObjectRef>;
        hand.pressed = grab_target.and_then(|s| window.cursor_position().map(|p| (s, now, p)));
        #[cfg(feature = "gpu-runtime")]
        {
            hand.pending_pluck = if grab_target.is_none() {
                ripe_garden_tile(
                    selection.hovered,
                    runtime.as_deref().map(|runtime| runtime.runtime.world()),
                )
                .map(|tile| (tile, now))
            } else {
                None
            };
        }
        if let Some(s) = selection
            .hovered
            .filter(|s| s.kind == StableVoxelRefKind::Creature)
        {
            hand.last_tile_click = None;
            follow.target_stable_id = s.stable_id;
            if settings
                .as_deref()
                .is_none_or(|ps| ps.live_preview().gameplay.auto_follow_selection)
            {
                follow.enabled = true;
            }
        } else if should_recenter_camera_on_click(selection.hovered, now, &mut hand.last_tile_click)
        {
            follow.enabled = false;
            if let (Some(target), Some(terrain)) = (hand.ground, terrain.as_ref()) {
                for mut camera in &mut cameras {
                    let focus = island::focus_on_surface(&camera, terrain.0.surface());
                    camera.translation += Vec3::new(target.x - focus.x, 0.0, target.z - focus.z);
                }
            }
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(runtime) = runtime.as_deref_mut() {
        if hand
            .stroke
            .is_some_and(|(_, start)| now - start >= STROKE_SECONDS)
            || !window.focused
            || keyboard.just_pressed(KeyCode::Escape)
            || hand.pressed.is_some()
        {
            hand.stroke = None;
        }
        if !window.focused
            || keyboard.just_pressed(KeyCode::Escape)
            || !mouse.pressed(MouseButton::Right)
            || mouse.pressed(MouseButton::Left)
            || runtime.runtime.world().player_held_object().is_some()
        {
            hand.rub = None;
        }
        let pet_press = window.focused
            && !keyboard.just_pressed(KeyCode::Escape)
            && !mouse.pressed(MouseButton::Left)
            && mouse.just_pressed(MouseButton::Right)
            && runtime.runtime.world().player_held_object().is_none();
        let target = selection
            .hovered
            .filter(|s| pet_press && s.kind == StableVoxelRefKind::Creature)
            .and_then(|s| s.stable_id.map(|id| (s, id)));
        if let (Some((target, id)), Some(ux), Some(frame)) =
            (target, ux.as_deref_mut(), frame.as_deref_mut())
        {
            let outcome = care_dock::dispatch(
                care_dock::Action::Pet,
                Some(target),
                ux,
                Some(&mut runtime.runtime),
                frame,
            );
            if outcome == care_dock::Evidence::Queued {
                selection.selected = Some(target);
                hand.stroke = Some((id, now));
                if let Some(cursor) = window.cursor_position() {
                    hand.rub = Some(FurRub::start(target, id, cursor.x, now));
                }
                if let Some(pos) = runtime.runtime.world().entity(id).map(|o| o.position) {
                    hand.purr_cue = Some(Vec3::new(pos.x, pos.y, pos.z));
                }
            }
        } else if let (Some(mut rub), Some(cursor)) = (hand.rub, window.cursor_position()) {
            let alive = runtime
                .runtime
                .world()
                .entity(rub.id)
                .is_some_and(|o| o.kind == WorldObjectKind::Agent && !o.consumed);
            if alive {
                let completed_stroke = rub.advance(cursor.x, now);
                hand.rub = Some(rub);
                if completed_stroke {
                    if let (Some(ux), Some(frame)) = (ux.as_deref_mut(), frame.as_deref_mut()) {
                        let outcome = care_dock::dispatch(
                            care_dock::Action::Pet,
                            Some(rub.target),
                            ux,
                            Some(&mut runtime.runtime),
                            frame,
                        );
                        if outcome == care_dock::Evidence::Queued {
                            if let Some(pos) =
                                runtime.runtime.world().entity(rub.id).map(|o| o.position)
                            {
                                hand.purr_cue = Some(Vec3::new(pos.x, pos.y, pos.z));
                            }
                        }
                    }
                }
            } else {
                hand.rub = None;
            }
        }
        if hand.held.is_some() && runtime.runtime.world().player_held_object() != hand.held {
            hand.reopened_chime = None;
            hand.held = None;
            hand.direct_prey_aim = None;
            hand.resume_follow_after_drop = false;
            hand.release_until = now + 0.18;
        }
        let cancel = !window.focused
            || keyboard.just_pressed(KeyCode::Escape)
            || !mouse.pressed(MouseButton::Left);
        if !cancel {
            adopt_reopened_chime(
                &mut hand,
                runtime.runtime.world(),
                selection.hovered,
                window.cursor_position(),
                focused_left_press(window.focused, &mouse, &keyboard),
            );
        }
        if cancel {
            let verified_held = if REOPENED_CHIME_COMMIT_REVIEW && hand.reopened_chime.is_some() {
                live_reopened_chime_pose(runtime.runtime.world())
            } else {
                None
            };
            let end = ChimePointerEnd {
                focused: window.focused,
                escaped: keyboard.just_pressed(KeyCode::Escape),
                fresh_left_up: mouse.just_released(MouseButton::Left),
                cursor: window.cursor_position(),
                ground: hand.ground.map(|p| Vec3f::new(p.x, p.y, p.z)),
            };
            let reopened = end_reopened_chime_pointer(&mut hand, verified_held, end, || {
                runtime.runtime.release_player_hold()
            });
            if matches!(&reopened, ReopenedChimeEnd::Retained) {
                return;
            }
            if matches!(&reopened, ReopenedChimeEnd::Native(_))
                || may_release_hand(hand.held, runtime.runtime.world())
            {
                // A deliberate drop (button released in a focused window) keeps the creature in
                // the player's attention, as in Black & White: the HUD, care dock, and speech stay
                // on it at its landing tile, and the camera resumes following it.
                let natural_drop = window.focused && !keyboard.just_pressed(KeyCode::Escape);
                let scoped_prey = terrain_prey_hold(hand.held, runtime.runtime.world());
                let prior_direct = hand.direct_prey_aim.take();
                let pointer_ground = hand.ground.map(|p| Vec3f::new(p.x, p.y, p.z));
                if natural_drop
                    && !allows_prey_pointer_setdown(
                        scoped_prey,
                        prior_direct,
                        mouse.just_released(MouseButton::Left),
                        pointer_ground,
                    )
                {
                    // The approved nearby carry preview is not placement.
                    hand.pressed = None;
                    return;
                }
                let native_island = runtime.runtime.world().island_dressing_state().is_some();
                if native_island && natural_drop && hand.placement_valid == Some(false) {
                    // Keep the item raised when the actual pointer footprint is blocked.
                    hand.pressed = None;
                    return;
                }
                let flick =
                    if native_island && natural_drop && mouse.just_released(MouseButton::Left) {
                        hand.flick
                            .take()
                            .filter(|(_, at)| now - at < 0.105)
                            .map(|(offset, _)| offset)
                    } else {
                        None
                    };
                let release = match reopened {
                    ReopenedChimeEnd::Native(receipt) => receipt,
                    ReopenedChimeEnd::Stock => runtime.runtime.release_player_hold(),
                    ReopenedChimeEnd::Retained => {
                        unreachable!("reopened detach returned before release")
                    }
                };
                let released = match release {
                    Ok(released) => {
                        if let (Some(id), Some(flick)) = (released, flick) {
                            if runtime.runtime.world().can_roll_toy(id) {
                                let _ =
                                    runtime.runtime.roll_player_toy(id, (flick * 4.).to_array());
                            }
                        }
                        released
                    }
                    Err(error) => {
                        // The world still owns this hold. Retain local contact and follow
                        // intent so a later successful retry can finish the same gesture.
                        hand.pressed = None;
                        detach_denied_reopened_chime(&mut hand);
                        if let Some(ux) = ux.as_deref_mut() {
                            ux.last_error = Some(error.to_string());
                            ux.last_action = "Hand release failed; hold retained".into();
                        }
                        if let Some(frame) = frame.as_deref_mut() {
                            frame.refresh_world_objects(runtime.runtime.world());
                        }
                        return;
                    }
                };
                hand.held = None;
                hand.reopened_chime = None;
                let resume_follow = std::mem::take(&mut hand.resume_follow_after_drop);
                if let Some(ux) = ux.as_deref_mut() {
                    if ux.last_action == "Hand release failed; hold retained" {
                        ux.last_error = None;
                        ux.last_action = "Hand released".into();
                    }
                }
                if let Some(released) = released {
                    let world = runtime.runtime.world();
                    let terrain_bound = world.terrain().is_some();
                    let landed = world
                        .entity(released)
                        .filter(|o| o.kind == WorldObjectKind::Agent && o.organism_id.is_some())
                        .map(|o| o.position);
                    if let (true, Some(ground)) = (natural_drop, landed) {
                        selection.selected =
                            Some(dropped_creature_selection(released, ground, terrain_bound));
                        follow.target_stable_id = Some(released);
                        if resume_follow {
                            follow.enabled = true;
                        }
                    }
                }
                if let Some(frame) = frame.as_deref_mut() {
                    frame.refresh_world_objects(runtime.runtime.world());
                }
                hand.release_until = now + 0.18;
            }
            hand.pressed = None;
            hand.pending_pluck = None;
        } else if let Some((target, started, _)) = hand.pressed {
            let hold_delay = settings.as_deref().map_or_else(
                || hold_activation_delay_secs(target.kind),
                |s| {
                    s.live_preview()
                        .accessibility
                        .hold_to_grab_timing
                        .delay_seconds(target.kind == StableVoxelRefKind::Resource)
                },
            );
            if hand.held.is_none() && now - started >= hold_delay {
                if let Some(id) = target.stable_id.filter(|_| {
                    matches!(
                        target.kind,
                        StableVoxelRefKind::Creature | StableVoxelRefKind::Resource
                    )
                }) {
                    if runtime.runtime.begin_player_hold(id).is_ok() {
                        hand.held = Some(id);
                        hand.resume_follow_after_drop = target.kind == StableVoxelRefKind::Creature
                            && follow.enabled
                            && follow.target_stable_id == Some(id);
                        if target.kind == StableVoxelRefKind::Creature {
                            follow.enabled = false;
                        }
                    }
                }
                hand.pressed = None;
            }
        } else if let Some((tile, started)) = hand.pending_pluck {
            let pluck_delay = settings.as_deref().map_or_else(
                || hold_activation_delay_secs(StableVoxelRefKind::Resource),
                |s| {
                    s.live_preview()
                        .accessibility
                        .hold_to_grab_timing
                        .delay_seconds(true)
                },
            );
            if hand.held.is_none() && now - started >= pluck_delay {
                if let Ok(alife_world::orchard::OrchardReceipt::Picked(fruit_id)) =
                    runtime.runtime.tend_player_orchard(tile)
                {
                    if runtime.runtime.begin_player_hold(fruit_id).is_ok() {
                        hand.held = Some(fruit_id);
                    }
                    if let Some(frame) = frame.as_deref_mut() {
                        frame.refresh_world_objects(runtime.runtime.world());
                    }
                }
                hand.pending_pluck = None;
            }
        }
        if hand.held.is_some() {
            hand.direct_prey_aim = None;
            hand.placement_valid = Some(false);
            if REOPENED_CHIME_COMMIT_REVIEW {
                if let Some(grip) = hand.reopened_chime.as_mut() {
                    // Every new held input sample must prove its own direct seat.
                    grip.direct = None;
                }
            }
            let ground = hand.ground;
            if let Some(p) =
                ground.filter(|_| allows_held_motion(&mut hand, window.cursor_position()))
            {
                let desired = Vec3f::new(p.x, p.y, p.z);
                let terrain_bound = runtime.runtime.world().terrain().is_some();
                let current = hand
                    .held
                    .and_then(|id| runtime.runtime.world().entity(id))
                    .map(|object| object.position);
                if runtime.runtime.world().player_holds_original_chime() {
                    // Keep the native retained support when this exact
                    // ground fails. Don't silently slide the one fixture.
                    submit_chime_direct_aim(&mut hand, desired, |aim| {
                        runtime.runtime.move_player_hold(aim)
                    });
                } else if runtime.runtime.world().island_dressing_state().is_some() {
                    let accepted = runtime.runtime.move_player_hold(desired).is_ok();
                    hand.placement_valid = Some(accepted);
                    if accepted {
                        if let Some(previous) = current {
                            let delta = Vec2::new(desired.x - previous.x, desired.z - previous.z);
                            if delta.length_squared() > 0.13_f32.powi(2) {
                                hand.flick = Some((delta, now));
                            }
                        }
                    }
                } else {
                    let offered = slide_player_hold(desired, current, terrain_bound, |candidate| {
                        runtime.runtime.move_player_hold(candidate).is_ok()
                    });
                    hand.direct_prey_aim = terrain_prey_hold(hand.held, runtime.runtime.world())
                        .and_then(|(id, pose)| DirectPreyAim::observe(id, desired, offered, pose));
                }
            }
            if let Some(frame) = frame.as_deref_mut() {
                frame.refresh_world_objects(runtime.runtime.world());
            }
        }
        // A committed hold or stroke takes priority over the hovered body.
        let contact = contact_id(&hand)
            .or_else(|| hand.rub.map(|rub| rub.id))
            .or_else(|| hand.stroke.map(|(id, _)| id))
            .or_else(|| selection.hovered.and_then(|target| target.stable_id));
        hand.ground_hover = contact.is_none();
        if let Some(id) = contact {
            hand.position = runtime.runtime.world().entity(id).map(|object| {
                let scale = creatures
                    .iter()
                    .find(|(visual, _)| visual.stable_id == id)
                    .map_or(Vec3::ONE, |(_, transform)| transform.scale);
                object_contact_position(
                    object,
                    runtime.runtime.world().terrain().is_some(),
                    &surface,
                    scale,
                )
            });
        } else {
            hand.position = hand.ground;
        }
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        hand.ground_hover = true;
        hand.position = hand.ground;
        let _ = &mut frame;
        let _ = &mut selection;
    }
}

type HandCameraFilter = (With<Fvr03ProductionVoxelCamera>, Without<GodHand>);
type HandTransformFilter = (With<GodHand>, Without<Fvr03ProductionVoxelCamera>);

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(super) fn animate(
    time: Res<Time<bevy::time::Real>>,
    review: Option<Res<graphics_capture::ReviewPointer>>,
    menu: Option<Res<menu::MenuState>>,
    dock: Option<Res<care_dock::State>>,
    hand: Res<HandInteraction>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    cameras: Query<(&Transform, &Projection, Option<&Camera>), HandCameraFilter>,
    mut hands: Query<(&mut Transform, &mut Visibility), HandTransformFilter>,
    mut windows: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut players: Query<(&mut AnimationPlayer, &mut HandPlayer)>,
) {
    let Some((camera, projection, view)) = cameras.iter().next() else {
        return;
    };
    let pointer = windows.single().ok().map(|(window, _)| {
        let viewport = super::camera_navigation::game_viewport(window, view);
        let cursor = super::camera_navigation::viewport_cursor(window, viewport);
        (viewport, cursor)
    });
    let visible = !(super::renderer_benchmark::enabled()
        && std::env::var_os("ALIFE_GRAPHICS_CAPTURE_FAMILY").is_some())
        && !menu::captures_input(menu)
        && !care_dock::captures_input(dock)
        && (review.is_some() || pointer.is_some_and(|(_, pos)| pos.is_some()))
        && hand.position.is_some();
    let state = if hand.held.is_some() {
        3
    } else if time.elapsed_secs_f64() < hand.release_until {
        4
    } else if hand.pressed.is_some() {
        2
    } else if selection.hovered.is_some_and(|s| s.stable_id.is_some()) {
        1
    } else {
        0
    };
    for (mut player, mut pose) in &mut players {
        if state != pose.state {
            player.stop_all();
            player.play(pose.clips[state]).repeat();
            pose.state = state;
        }
    }
    let mut contact = hand.position;
    let mut hover = None;
    if visible && hand.stroke.is_none() && hand.rub.is_none() && matches!(state, 0 | 1) {
        if let (Projection::Perspective(lens), Some((viewport, cursor)), Some(point)) =
            (projection, pointer, contact)
        {
            let size = viewport.size();
            let uv = review
                .as_ref()
                .map(|p| p.0)
                .or_else(|| cursor.map(|pos| (pos - viewport.min) / size));
            if let Some(uv) = uv.filter(|uv| size.min_element() > 0. && uv.is_finite()) {
                let ray = hover_ray(camera, lens.fov, size, uv);
                if state == 1 {
                    let creature = selection
                        .hovered
                        .is_some_and(|s| s.kind == StableVoxelRefKind::Creature);
                    hover = Some(body_hover_pose(camera, lens, ray, point, creature));
                } else if let Some(terrain) = terrain.as_deref().filter(|_| hand.ground_hover) {
                    let offset = point - camera.translation;
                    let depth = offset.dot(*camera.forward());
                    if depth <= 0. || (ray * depth - offset).length_squared() > 1e-5 {
                        contact =
                            ground_under_pointer(camera.translation, ray, &terrain.0).or(contact);
                    }
                }
            }
        }
    }
    let extent = match projection {
        Projection::Orthographic(p) => match p.scaling_mode {
            bevy::camera::ScalingMode::FixedVertical { viewport_height } => {
                viewport_height * p.scale
            }
            _ => 10.0,
        },
        Projection::Perspective(p) => {
            // Bound apparent size when the camera comes close to the target.
            let depth = contact.map_or(5., |position| {
                (position - camera.translation).dot(*camera.forward())
            });
            (2. * depth * (p.fov * 0.5).tan()).max(0.1)
        }
        _ => 10.0,
    };
    for (mut transform, mut visibility) in &mut hands {
        *visibility = if visible {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if let Some(hover) = hover {
            *transform = hover;
        } else if let Some(contact) = contact {
            let stroke = if let Some(rub) = hand.rub {
                pointer_scale(extent, false)
                    * (camera.rotation * Vec3::X * rub.visual_offset - Vec3::Y * 0.04)
            } else {
                hand.stroke.map_or(Vec3::ZERO, |(_, start)| {
                    stroke_offset(start, time.elapsed_secs_f64(), camera.rotation, extent)
                })
            };
            *transform = pose_transform(camera.rotation, contact + stroke, extent, state);
            if visible && hand.ground_hover && matches!(state, 0 | 4) {
                clear_ground(&mut transform, state, contact, |at| surface.height(at));
            }
        }
    }
    if let Ok((_, mut cursor)) = windows.single_mut() {
        cursor.visible = !visible;
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(super) fn highlight(
    mut commands: Commands,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    children: Query<&Children>,
    roots: Query<(
        Entity,
        &ProductionCreatureAssemblyRoot,
        Has<hearthling::HearthlingVisual>,
    )>,
    objects: Query<(Entity, &live_food_projection::LiveCareObject)>,
    mut meshes: Query<
        (
            Entity,
            &mut MeshMaterial3d<StandardMaterial>,
            Option<&SelectedTint>,
        ),
        Without<live_sleep_feedback::SleepBubble>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut markers: Query<&mut Visibility, With<Fvr03ProductionVoxelSelectionMarker>>,
    tinted: Query<Entity, With<SelectedTint>>,
) {
    for mut v in &mut markers {
        if *v != Visibility::Hidden {
            *v = Visibility::Hidden;
        }
    }
    let selected = selection.selected.and_then(|s| s.stable_id);
    let target = match roots
        .iter()
        .find(|(_, root, _)| Some(root.stable_id) == selected)
    {
        // The creature card identifies the selected Hearthling.
        // Keep its authored materials out of the emissive prop highlight.
        Some((_, _, true)) => None,
        Some((entity, _, false)) => Some(entity),
        None => objects
            .iter()
            .find(|(_, object)| Some(object.0) == selected)
            .map(|(entity, _)| entity),
    };
    // Resolve the current hierarchy every frame so late glTF meshes, reparenting
    // and replacement roots need no separate invalidation cache. Unrelated
    // terrain and prop materials are never visited by this presentation pass.
    let descendants: BTreeSet<_> = target
        .into_iter()
        .flat_map(|root| std::iter::once(root).chain(children.iter_descendants(root)))
        .collect();
    for entity in &tinted {
        if !descendants.contains(&entity) {
            if let Ok((_, mut handle, Some(tint))) = meshes.get_mut(entity) {
                if handle.0 != tint.original {
                    handle.0 = tint.original.clone();
                }
            }
        }
    }
    for entity in descendants {
        let Ok((_, mut handle, tint)) = meshes.get_mut(entity) else {
            continue;
        };
        if let Some(tint) = tint {
            if handle.0 != tint.highlighted {
                handle.0 = tint.highlighted.clone();
            }
        } else if let Some(source) = materials.get(&handle.0) {
            let mut highlighted = source.clone();
            highlighted.emissive = bevy::color::LinearRgba::rgb(0.12, 0.095, 0.025);
            let highlighted = materials.add(highlighted);
            let original = handle.0.clone();
            handle.0 = highlighted.clone();
            commands.entity(entity).insert(SelectedTint {
                original,
                highlighted,
            });
        }
    }
}

/// Cancel a pointer gesture before the menu owns input. Carrying remains a world API.
pub(super) fn cancel_for_menu(world: &mut World) {
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        hand.pressed = None;
        hand.stroke = None;
        hand.last_tile_click = None;
        hand.pending_pluck = None;
        hand.rub = None;
        #[cfg(feature = "gpu-runtime")]
        {
            hand.flick = None;
            hand.direct_prey_aim = None;
            if keep_reopened_chime_on_menu(&mut hand) {
                return;
            }
        }
    }
    #[cfg(feature = "gpu-runtime")]
    let local_hold = world
        .get_resource::<HandInteraction>()
        .and_then(|hand| hand.held);
    #[cfg(feature = "gpu-runtime")]
    let released = if let Some(mut runtime) =
        world.get_non_send_resource_mut::<ProductionGpuBrainRuntimeResource>()
    {
        if may_release_hand(local_hold, runtime.runtime.world()) {
            match runtime.runtime.release_player_hold() {
                Ok(id) => id.is_some(),
                Err(error) => {
                    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
                        detach_denied_reopened_chime(&mut hand);
                    }
                    if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>()
                    {
                        ux.last_error = Some(error.to_string());
                        ux.last_action = "Hand release failed; menu remains paused".into();
                    }
                    return;
                }
            }
        } else {
            false
        }
    } else {
        false
    };
    // Hovering the dock calls this every update. Only a real drop changes
    // the world and needs a fresh snapshot of the island while paused.
    #[cfg(feature = "gpu-runtime")]
    if released {
        world.resource_scope(
            |world, mut frame: Mut<LiveBrainPresentationFrameResource>| {
                if let Some(runtime) =
                    world.get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
                {
                    frame.refresh_world_objects(runtime.runtime.world());
                }
            },
        );
    }
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        hand.held = None;
        #[cfg(feature = "gpu-runtime")]
        {
            hand.reopened_chime = None;
        }
        hand.resume_follow_after_drop = false;
        hand.placement_valid = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn empty_hand_menu_hover_clears_gestures_without_needing_a_world_snapshot() {
        let mut world = World::new();
        world.insert_resource(HandInteraction {
            flick: Some((Vec2::X, 1.)),
            last_tile_click: Some((VoxelTileCoord::new(2, 3), 1.)),
            placement_valid: Some(false),
            ..default()
        });
        for _ in 0..2 {
            cancel_for_menu(&mut world);
            let hand = world.resource::<HandInteraction>();
            assert!(hand.flick.is_none() && hand.last_tile_click.is_none());
            assert!(hand.placement_valid.is_none());
        }
    }

    #[test]
    fn palm_faces_ground_and_all_five_contacts_remain_anchored() {
        let point = Vec3::new(4., 1., -2.);
        for pitch in [0.0, -0.6, -1.55] {
            let camera = Quat::from_rotation_y(1.2) * Quat::from_rotation_x(pitch);
            for (state, anchor) in POSE_CONTACTS.into_iter().enumerate() {
                let pose = pose_transform(camera, point, 20., state);
                assert!((pose.rotation * Vec3::NEG_Z).y > 0.98);
                let scale = if state == 3 { 1. } else { 20. / 24. };
                assert_eq!(pose.scale, Vec3::splat(scale));
                let fingers = pose.rotation * Vec3::Y;
                assert!(fingers.dot(camera * Vec3::X) < -0.5);
                assert!((-0.4..0.0).contains(&fingers.y));
                let lift = if matches!(state, 2 | 3) { 0. } else { 0.24 };
                assert!(
                    pose.transform_point(anchor)
                        .distance(point + Vec3::Y * lift)
                        < 1e-5
                );
            }
        }
    }

    #[test]
    fn portrait_hover_tracks_the_screen_between_picks_and_preserves_grip() {
        use bevy::camera::{CameraProjection, PerspectiveProjection};
        let mut world = World::new();
        let id = WorldEntityId(11);
        let body = target(StableVoxelRefKind::Creature, Some(id));
        let grip = Vec3::new(88.98, 11.47, 178.47);
        world.init_resource::<Time<bevy::time::Real>>();
        world.insert_resource(HandInteraction {
            position: Some(grip),
            ..default()
        });
        world.insert_resource(Fvr03ProductionVoxelSelectionResource {
            selected: None,
            hovered: Some(body),
        });
        world.insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
            [],
            1.,
        ));
        let mut window = Window::default();
        window.resolution.set(1920., 1080.);
        let size = window.size();
        world.spawn((window, PrimaryWindow, CursorOptions::default()));
        let camera = Transform::from_xyz(88.08, 10.84, 176.64)
            .looking_at(Vec3::new(88.93, 10.63, 178.28), Vec3::Y);
        let lens = PerspectiveProjection {
            fov: 0.55,
            aspect_ratio: size.x / size.y,
            near: 0.12,
            ..default()
        };
        let clip = lens.get_clip_from_view() * camera.to_matrix().inverse();
        assert!(clip.project_point3(grip).y > 1.);
        world.spawn((
            Fvr03ProductionVoxelCamera {
                mode: Fvr03ProductionVoxelCameraMode::Orbit,
            },
            camera,
            Projection::Perspective(lens),
        ));
        let root = world
            .spawn((GodHand, Transform::default(), Visibility::Hidden))
            .id();
        for uv in [Vec2::new(0.67, 0.68), Vec2::new(0.32, 0.28)] {
            world.insert_resource(graphics_capture::ReviewPointer(uv));
            world.run_system_cached(animate).unwrap();
            assert_eq!(world.get::<Visibility>(root), Some(&Visibility::Visible));
            let pose = world.get::<Transform>(root).unwrap();
            let tip = clip.project_point3(pose.transform_point(POSE_CONTACTS[1]));
            let actual = tip.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5);
            assert!(((actual - uv) * size).length() < 0.1);
            assert!((0.0..1.0).contains(&tip.z));
            assert_eq!(world.resource::<HandInteraction>().position, Some(grip));
            assert_eq!(
                world
                    .resource::<Fvr03ProductionVoxelSelectionResource>()
                    .hovered,
                Some(body)
            );
        }
        world.resource_mut::<HandInteraction>().held = Some(id);
        world.run_system_cached(animate).unwrap();
        let pose = world.get::<Transform>(root).unwrap();
        assert!(pose.transform_point(POSE_CONTACTS[3]).distance(grip) < 1e-4);
        assert_eq!(pose.scale, Vec3::ONE);
    }

    #[test]
    fn ground_hover_clears_fingers_and_wrist_without_moving_the_aim() {
        let ground = Vec3::new(3., 7., -2.);
        // Lowest skinned fingertip in each clip and the trailing wrist.
        for (state, tip) in [
            (0, Vec3::new(-0.15797, 2.15985, 0.55599)),
            (4, Vec3::new(-0.16386, 2.21449, 0.48093)),
        ] {
            for extent in [1., 8., 30., 96.] {
                for yaw in [0., 1.4, -2.5] {
                    let camera = Quat::from_rotation_y(yaw);
                    let original = pose_transform(camera, ground, extent, state);
                    for grade in [Vec3::ZERO, Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
                        let height = |at: Vec3| ground.y + (at - ground).dot(grade) * 0.65;
                        let mut pose = original;
                        clear_ground(&mut pose, state, ground, |at| Some(height(at)));
                        let aim = pose.transform_point(POSE_CONTACTS[state]);
                        assert!((aim - ground).with_y(0.).length() < 1e-5);
                        assert_eq!(pose.scale, original.scale);
                        assert_eq!(pose.rotation, original.rotation);
                        if grade == Vec3::ZERO && extent <= 30. {
                            assert!(aim.y - ground.y < 0.4);
                        }
                        for point in [tip, Vec3::new(0.07339, 0.0002, 0.04114)] {
                            let p = pose.transform_point(point);
                            assert!(p.y >= height(p) + 0.06);
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(feature = "qualia-village-review"))]
    #[test]
    fn default_world_and_app_keep_stock_chime_ineligible_and_prey_setdown() {
        // Same signed boulder/control as the genuine activated case; no GPU.
        const CURSOR_X: f32 = f32::from_bits(0x42932d66);
        const START_X: f32 = f32::from_bits(0x4295_2847);
        const Z: f32 = f32::from_bits(0x4345_e09a);
        let terrain = alife_world::island_terrain();
        let floor = |x, z| Vec3f::new(x, terrain.surface().height(x, z).unwrap(), z);
        let cursor = floor(CURSOR_X, Z);
        let fallback = floor(CURSOR_X + 0.45, Z);
        assert!(!terrain.walkable(cursor.x, cursor.z) && terrain.walkable(fallback.x, fallback.z));
        let mut world = alife_world::HeadlessWorld::new(17);
        world
            .enable_terrain_for_new_game(terrain.clone(), Vec3f::ZERO)
            .unwrap();
        let chime = world
            .spawn_toy("player-activity-toy", floor(80.0, 251.5), false)
            .unwrap();
        assert!(chime_body_pick_id(&world).is_none());
        assert!(world.begin_player_hold(chime).is_err());
        let prey = world
            .editor_spawn_object(alife_world::WorldEditorSpawnSpec {
                label: "signed-default-prey".into(),
                kind: WorldObjectKind::Food,
                organism_id: None,
                position: floor(START_X, Z),
                nutrition: 0.34,
                hazard_pain: 0.0,
                radius: 0.34,
                token_id: None,
            })
            .unwrap();
        assert_eq!(
            world.tend_orchard(VoxelTileCoord::new(79, 250)).unwrap(),
            alife_world::orchard::OrchardReceipt::Sown
        );
        assert!(world
            .movable_orchard_planter(VoxelTileCoord::new(79, 250))
            .is_none());
        assert!(world.orchard_court_care().is_none());
        assert!(world.orchard_court_home(chime).is_none());
        world
            .enable_autonomous_critter(prey, 17, 0.040, 4.0)
            .unwrap();
        world.begin_player_hold(prey).unwrap();
        let tick = world.tick();
        let held_pos = world.entity(prey).unwrap().position;
        let offered = slide_player_hold(cursor, Some(held_pos), true, |candidate| {
            world.move_player_hold(candidate).is_ok()
        });
        let stock_slide = Vec3f::new(fallback.x, cursor.y, Z);
        assert_eq!(offered, Some(stock_slide));
        let scoped = terrain_prey_hold(Some(prey), &world);
        assert!(
            scoped.is_none(),
            "default cannot activate the special direct-prey gate"
        );
        assert!(may_release_hand(Some(prey), &world));
        assert!(allows_prey_pointer_setdown(
            scoped,
            None,
            true,
            Some(cursor)
        ));
        assert_eq!(world.release_player_hold().unwrap(), Some(prey));
        assert_eq!(world.entity(prey).unwrap().position, fallback);
        assert_eq!(world.tick(), tick);
    }

    fn target(kind: StableVoxelRefKind, id: Option<WorldEntityId>) -> StableVoxelObjectRef {
        let tile = VoxelTileCoord::new(0, 0);
        StableVoxelObjectRef {
            kind,
            stable_id: id,
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        }
    }

    #[test]
    fn terrain_misses_and_ui_captured_pointer_samples_never_start_grab() {
        let world = alife_world::HeadlessScenarioBuilder::new(17)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .build()
            .unwrap();
        let creature = target(StableVoxelRefKind::Creature, world.entity_id("walker"));
        let terrain = target(StableVoxelRefKind::Tile, None);
        assert_eq!(grab_intent_target(Some(terrain), Some(&world)), None);
        assert_eq!(grab_intent_target(None, Some(&world)), None);
        assert_eq!(grab_intent_target(Some(creature), None), None);

        let mut selection = Fvr03ProductionVoxelSelectionResource {
            hovered: Some(creature),
            selected: Some(terrain),
        };
        // UI capture and ray misses supply no hover; the prior selection remains.
        apply_fvr03_pointer_sample(&mut selection, None, true);
        assert_eq!(grab_intent_target(selection.hovered, Some(&world)), None);
        assert_eq!(selection.selected, Some(terrain));
        apply_fvr03_pointer_sample(&mut selection, Some(terrain), true);
        assert_eq!(selection.selected, Some(terrain));
        assert_eq!(grab_intent_target(selection.hovered, Some(&world)), None);
    }

    #[test]
    fn pending_grab_accepts_creatures_and_movable_objects_but_not_fixed_scenery() {
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .toy("ball", Vec3f::new(4.0, 0.0, 0.0), true)
            .token("token", Vec3f::new(6.0, 0.0, 0.0), 1)
            .toy("fixed toy", Vec3f::new(8.0, 0.0, 0.0), false)
            .build()
            .unwrap();
        for label in ["walker", "food", "ball", "token"] {
            let kind = if label == "walker" {
                StableVoxelRefKind::Creature
            } else {
                StableVoxelRefKind::Resource
            };
            let selected = target(kind, world.entity_id(label));
            assert_eq!(
                grab_intent_target(Some(selected), Some(&world)),
                Some(selected)
            );
        }
        assert_eq!(
            grab_intent_target(
                Some(target(
                    StableVoxelRefKind::Resource,
                    world.entity_id("fixed toy")
                )),
                Some(&world)
            ),
            None
        );
        assert_eq!(
            grab_intent_target(
                Some(target(
                    StableVoxelRefKind::Resource,
                    Some(WorldEntityId(u64::MAX))
                )),
                Some(&world)
            ),
            None
        );
        assert_eq!(
            grab_intent_target(
                Some(target(StableVoxelRefKind::Creature, None)),
                Some(&world)
            ),
            None
        );
        world
            .begin_player_hold(world.entity_id("walker").unwrap())
            .unwrap();
        assert_eq!(
            grab_intent_target(
                Some(target(
                    StableVoxelRefKind::Resource,
                    world.entity_id("ball")
                )),
                Some(&world)
            ),
            None
        );
    }

    #[test]
    fn world_grab_move_drop_and_regrab_recompute_care_display_without_height_feedback() {
        // Compose the real world hold APIs, immediate frame refresh, care-object
        // ECS projection and hand contact helpers. The GPU-runtime-backed mouse
        // input system and actual GLB animation are deliberately not exercised.
        for terrain_bound in [false, true] {
            for measured in [false, true] {
                let mut world = alife_world::HeadlessScenarioBuilder::new(17)
                    .food("food", Vec3f::new(0.5, 2.0, 0.5), 0.5)
                    .toy("ball", Vec3f::new(0.5, 2.0, 0.5), true)
                    .build()
                    .unwrap();
                if terrain_bound {
                    let terrain = alife_world::WorldTerrain::new(
                        alife_world::TerrainData {
                            width: 2,
                            depth: 2,
                            origin_x: -5.0,
                            origin_z: -5.0,
                            spacing: 10.0,
                            heights: vec![2.0; 4],
                            obstacles: Vec::new(),
                            water_level: None,
                        },
                        alife_world::LocomotionLimits::default(),
                    )
                    .unwrap();
                    world
                        .enable_terrain_for_new_game(terrain, Vec3f::ZERO)
                        .unwrap();
                }
                let mut mesh = Mesh::new(
                    PrimitiveTopology::TriangleList,
                    RenderAssetUsages::default(),
                );
                mesh.insert_attribute(
                    Mesh::ATTRIBUTE_POSITION,
                    (0..4)
                        .flat_map(|z| {
                            (0..4).flat_map(move |x| {
                                let (x, z) = (x as f32, z as f32);
                                [
                                    [x, 0.9, z],
                                    [x, 0.9, z + 1.0],
                                    [x + 1.0, 0.9, z + 1.0],
                                    [x + 1.0, 0.9, z],
                                ]
                            })
                        })
                        .collect::<Vec<_>>(),
                );
                let mut app = App::new();
                app.insert_resource(
                    LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap(),
                )
                .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
                    measured.then_some(&mesh),
                    1.0,
                ))
                .insert_resource(Assets::<Mesh>::default())
                .insert_resource(Assets::<StandardMaterial>::default())
                .add_systems(Update, live_food_projection::sync_care_objects);
                if let Some(terrain) = world.terrain() {
                    app.insert_resource(creature_grounding::SelectedTerrain(terrain.clone()));
                }
                let assert_projection = |app: &mut App,
                                         world: &alife_world::HeadlessWorld,
                                         id,
                                         expected: Vec3f| {
                    let snapshots = world.object_snapshots();
                    let object = world.entity(id).unwrap();
                    assert_eq!(object.position, expected);
                    app.world_mut()
                        .resource_mut::<LiveBrainPresentationFrameResource>()
                        .refresh_world_objects(world);
                    app.update();
                    let frame = app.world().resource::<LiveBrainPresentationFrameResource>();
                    assert_eq!(frame.current.object(id), Some(object));
                    assert_eq!(frame.current.authoritative_world_tick, world.tick());
                    let surface = app
                        .world()
                        .resource::<creature_grounding::RenderedTerrainSurface>();
                    let sampled = surface.height(Vec3::new(expected.x, 0.0, expected.z));
                    assert_eq!(sampled.is_some(), measured);
                    if let Some(height) = sampled {
                        assert!((height - 0.9).abs() < 1e-5);
                    }
                    let center =
                        live_food_projection::care_object_center(object, terrain_bound, surface);
                    let lift = if terrain_bound {
                        0.0
                    } else if measured {
                        0.9
                    } else {
                        0.44
                    };
                    let expected_center = Vec3::new(
                        expected.x,
                        expected.y + lift + live_food_projection::keepsake_lift(object),
                        expected.z,
                    );
                    assert!((center - expected_center).length() < 1e-5);
                    let contact =
                        object_contact_position(object, terrain_bound, surface, Vec3::ONE);
                    assert_eq!(contact, center);
                    let transform = pose_transform(Quat::IDENTITY, contact, 28.0, 3);
                    assert!((transform.transform_point(POSE_CONTACTS[3]) - center).length() < 1e-5);
                    let mut query = app
                        .world_mut()
                        .query::<(&live_food_projection::LiveCareObject, &Transform)>();
                    let displayed = query
                        .iter(app.world())
                        .find(|(marker, _)| marker.0 == id)
                        .unwrap()
                        .1;
                    assert_eq!(displayed.translation, center);
                    assert_eq!(world.object_snapshots(), snapshots);
                };
                for label in ["food", "ball"] {
                    let id = world.entity_id(label).unwrap();
                    let mut ground = world.entity(id).unwrap().position;
                    assert_projection(&mut app, &world, id, ground);
                    for destination in [Vec3f::new(1.5, 4.0, 2.0), Vec3f::new(2.5, 5.0, 3.0)] {
                        let mut raised = ground;
                        if terrain_bound {
                            raised.y += 1.3;
                        } else {
                            raised.z = 1.3;
                        }
                        assert_eq!(world.begin_player_hold(id).unwrap(), raised);
                        assert_eq!(world.player_held_object(), Some(id));
                        assert_projection(&mut app, &world, id, raised);
                        ground = if terrain_bound {
                            Vec3f::new(destination.x, 2.0, destination.z)
                        } else {
                            Vec3f::new(destination.x, destination.y, 0.0)
                        };
                        raised = ground;
                        if terrain_bound {
                            raised.y += 1.3;
                        } else {
                            raised.z += 1.3;
                        }
                        assert_eq!(world.move_player_hold(destination).unwrap(), raised);
                        assert_projection(&mut app, &world, id, raised);
                        assert_eq!(world.release_player_hold().unwrap(), Some(id));
                        assert_eq!(world.player_held_object(), None);
                        assert!(world.can_begin_player_hold(id));
                        assert_projection(&mut app, &world, id, ground);
                    }
                }
            }
        }
    }

    #[test]
    fn single_clicks_on_ground_or_resources_do_not_teleport_camera_until_double_click() {
        let tile_a = VoxelTileCoord::new(4, 7);
        let tile_b = VoxelTileCoord::new(5, 7);
        let ref_tile_a = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile_a),
            tile: Some(tile_a),
        };
        let ref_tile_b = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile_b),
            tile: Some(tile_b),
        };
        let ref_food = target(StableVoxelRefKind::Resource, Some(WorldEntityId(9)));
        let mut last = None;

        // Single click on ground records the tile without recentering.
        assert!(!should_recenter_camera_on_click(
            Some(ref_tile_a),
            1.0,
            &mut last
        ));
        assert_eq!(last, Some((tile_a, 1.0)));

        // Clicking a resource clears the double-click chain without recentering.
        assert!(!should_recenter_camera_on_click(
            Some(ref_food),
            1.1,
            &mut last
        ));
        assert_eq!(last, None);

        // Clicking two different tiles rapidly does not recenter.
        assert!(!should_recenter_camera_on_click(
            Some(ref_tile_a),
            2.0,
            &mut last
        ));
        assert!(!should_recenter_camera_on_click(
            Some(ref_tile_b),
            2.15,
            &mut last
        ));
        assert_eq!(last, Some((tile_b, 2.15)));

        // Double-clicking the same tile within 0.35s recenters and consumes the state.
        assert!(should_recenter_camera_on_click(
            Some(ref_tile_b),
            2.40,
            &mut last
        ));
        assert_eq!(last, None);
    }

    #[test]
    fn slide_uses_world_rejection_and_drops_at_accepted_ground() {
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .food("food", Vec3f::ZERO, 0.5)
            .obstacle("rock", Vec3f::new(4.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let id = world.entity_id("food").unwrap();
        world.begin_player_hold(id).unwrap();
        let current = world.entity(id).unwrap().position;
        let desired = Vec3f::new(4.0, 0.0, 0.0);
        let accepted = slide_player_hold(desired, Some(current), false, |point| {
            world.move_player_hold(point).is_ok()
        })
        .unwrap();
        assert_ne!(accepted, desired);
        assert!(accepted.x < desired.x);
        assert_eq!(world.player_held_object(), Some(id));
        assert_eq!(world.release_player_hold().unwrap(), Some(id));
        assert_eq!(world.entity(id).unwrap().position, accepted);
        assert_eq!(world.player_held_object(), None);
    }

    #[test]
    fn fur_rub_requires_back_and_forth_reversal_and_cooldown_without_spam() {
        let mut rub = FurRub::start(
            target(StableVoxelRefKind::Creature, Some(WorldEntityId(7))),
            WorldEntityId(7),
            200.0,
            1.0,
        );
        // Holding still or dragging only one direction never triggers a second receipt.
        assert!(!rub.advance(200.0, 1.2));
        assert!(!rub.advance(236.0, 1.4));
        assert!(rub.visual_offset > 0.0);
        // Reversing too early (before cooldown) does not fire.
        assert!(!rub.advance(204.0, 1.6));
        // Reversing past threshold after cooldown fires once, then cools down again.
        assert!(rub.advance(245.0, 1.95));
        assert!(!rub.advance(210.0, 2.1));
        assert!(!rub.advance(250.0, 2.25));
        assert!(rub.advance(210.0, 2.9));
    }

    #[test]
    fn ripe_garden_tile_detects_only_ready_orchard_beds() {
        let mut world = alife_world::HeadlessWorld::new(26);
        world.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(95, 190);
        let tile_ref = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        };
        assert_eq!(ripe_garden_tile(Some(tile_ref), Some(&world)), None);
        world.tend_orchard(tile).unwrap();
        assert_eq!(ripe_garden_tile(Some(tile_ref), Some(&world)), None);
        for _ in 0..8_000 {
            world.try_advance_tick().unwrap();
            if ripe_garden_tile(Some(tile_ref), Some(&world)).is_some() {
                break;
            }
        }
        assert_eq!(ripe_garden_tile(Some(tile_ref), Some(&world)), Some(tile));
    }
}
