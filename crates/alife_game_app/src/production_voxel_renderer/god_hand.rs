//! God hand presentation and pointer translation. Physical carrying stays in world.
use super::*;
use crate::production_voxel_renderer::ui_kit::set_vis_if_changed;
use bevy::{gltf::Gltf, prelude::*, window::CursorOptions, world_serialization::WorldInstanceReady};

const PATH: &str = "hand/wizard-god-hand.glb";
const POSE_CONTACTS: [Vec3; 5] = [
    Vec3::new(0.429072, 2.320183, 0.345747),
    Vec3::new(0.447459, 2.356355, 0.230186),
    Vec3::new(0.320020, 1.459_97, 0.589970),
    Vec3::new(0.320020, 1.459_97, 0.589970),
    Vec3::new(0.439802, 2.342351, 0.279382),
];
#[cfg(any(feature = "gpu-runtime", test))]
const RUB_REVERSAL_PX: f32 = 24.0;
#[cfg(any(feature = "gpu-runtime", test))]
const RUB_PET_COOLDOWN_SECS: f64 = 0.85;
const STROKE_SECONDS: f64 = 0.42;
#[cfg(feature = "gpu-runtime")]
const REOPENED_CHIME_COMMIT_REVIEW: bool = super::QUALIA_VILLAGE_REVIEW;
#[cfg(any(feature = "gpu-runtime", test))]
const HOLD_SLIDE_RADII: [f32; 4] = [0.45, 0.9, 1.5, 2.2];

// Keep close-up gestures intact. Beyond the normal field view the hand grows with
// the square root of distance, down to a fifth of its normal screen size.
fn hand_extent(extent: f32) -> f32 {
    const NEAR: f32 = camera_navigation::FIELD_HEIGHT;
    if extent <= NEAR {
        extent
    } else {
        (NEAR * extent).sqrt().max(0.2 * extent)
    }
}

fn pointer_scale(extent: f32, carrying: bool) -> f32 {
    (hand_extent(extent) / 24.0).clamp(if carrying { 1.0 } else { 0.1 }, 70.0)
}

fn anchored_pose(camera_rotation: Quat, anchor: Vec3, scale: f32, state: usize) -> Transform {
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
    Transform { translation: anchor - rotation * (POSE_CONTACTS[state] * scale), rotation, scale: Vec3::splat(scale) }
}

fn pose_transform(camera_rotation: Quat, contact: Vec3, extent: f32, state: usize) -> Transform {
    let lift = if matches!(state, 2 | 3) { 0.0 } else { hand_extent(extent) * 0.012 };
    anchored_pose(camera_rotation, contact + Vec3::Y * lift, pointer_scale(extent, state == 3), state)
}

pub(super) fn hover_ray(camera: &Transform, fov: f32, size: Vec2, uv: Vec2) -> Vec3 {
    let screen = (uv - Vec2::splat(0.5)) * Vec2::new(size.x / size.y, -1.0);
    camera.rotation * (screen * (2.0 * (0.5 * fov).tan())).extend(-1.0)
}

fn body_hover_pose(
    camera: &Transform,
    lens: &bevy::camera::PerspectiveProjection,
    ray: Vec3,
    contact: Vec3,
    creature: bool,
) -> Transform {
    let depth = (contact - camera.translation).dot(*camera.forward());
    let clearance: f32 = if creature { 0.82 } else { 0.45 };
    let depth = (depth - clearance.min(depth * 0.5)).max(2.0 * lens.near);
    let extent = 2.0 * depth * (lens.fov * 0.5).tan();
    anchored_pose(camera.rotation, camera.translation + ray * depth, (hand_extent(extent) / 19.0).min(70.0), 1)
}

fn ground_under_pointer(eye: Vec3, ray: Vec3, terrain: &alife_world::WorldTerrain) -> Option<Vec3> {
    let dir = ray.normalize();
    let hit = terrain.surface().ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 10_000.0)?;
    Some(Vec3::new(hit.x, hit.y, hit.z))
}

fn clear_ground(pose: &mut Transform, state: usize, ground: Vec3, height: impl Fn(Vec3) -> Option<f32>) {
    let scale = pose.scale.x;
    let across = pose.rotation * Vec3::NEG_X;
    let back = across.cross(Vec3::Y);
    let mut floor = ground.y + 0.20 * scale;
    for z in [-0.10, 0.50, 1.10, 1.70, 2.32] {
        let depth = if z <= 1.10 { 0.20 } else { -0.18 };
        for x in [-0.50, 0.22, 0.94] {
            if let Some(y) = height(ground + (across * x + back * z) * scale) {
                floor = floor.max(y + depth * scale);
            }
        }
    }
    let anchor = pose.transform_point(POSE_CONTACTS[state]);
    pose.translation.y += (floor + 0.07 - anchor.y).max(0.0);
}

#[derive(Clone, Copy)]
struct FurRub {
    #[cfg(any(feature = "gpu-runtime", test))]
    target: StableVoxelObjectRef,
    id: WorldEntityId,
    #[cfg(any(feature = "gpu-runtime", test))]
    anchor_x: f32,
    #[cfg(any(feature = "gpu-runtime", test))]
    last_x: f32,
    #[cfg(any(feature = "gpu-runtime", test))]
    direction: i8,
    #[cfg(any(feature = "gpu-runtime", test))]
    travel: f32,
    visual_offset: f32,
    #[cfg(any(feature = "gpu-runtime", test))]
    last_pet_at: f64,
}

#[cfg(any(feature = "gpu-runtime", test))]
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

struct GroundDrag {
    tile: StableVoxelObjectRef,
    point: Vec3,
    cursor: Vec2,
    active: bool,
}

impl GroundDrag {
    fn moved(&self, cursor: Vec2) -> bool {
        self.active || cursor.distance_squared(self.cursor) >= 16.0
    }
}

#[derive(Resource, Default)]
pub(super) struct HandInteraction {
    pub ground: Option<Vec3>,
    ground_drag: Option<GroundDrag>,
    ground_hover: bool,
    pressed: Option<(StableVoxelObjectRef, f64, Vec2)>,
    pending_pluck: Option<(VoxelTileCoord, f64)>,
    pub held: Option<WorldEntityId>,
    pub placement_valid: Option<bool>,
    #[cfg_attr(not(any(feature = "gpu-runtime", test)), allow(dead_code))]
    awaiting_valid_drop: bool,
    #[cfg(feature = "gpu-runtime")]
    flick: Option<(Vec2, f64)>,
    #[cfg(feature = "gpu-runtime")]
    direct_prey_aim: Option<DirectPreyAim>,
    release_until: f64,
    stroke: Option<(WorldEntityId, f64)>,
    rub: Option<FurRub>,
    #[cfg(feature = "gpu-runtime")]
    purr_cue: Option<Vec3>,
    pub position: Option<Vec3>,
    last_tile_click: Option<(VoxelTileCoord, f64)>,
    resume_follow_after_drop: bool,
    #[cfg(feature = "gpu-runtime")]
    reopened_chime: Option<ReopenedChimeGrip>,
}

impl HandInteraction {
    // Hold a terrain click until release so panning never deselects a creature.
    pub(super) fn begin_ground_drag(&mut self, target: StableVoxelObjectRef, cursor: Vec2) -> bool {
        self.ground_drag = None;
        let Some(point) = self.ground else { return false };
        if self.held.is_some() || target.kind != StableVoxelRefKind::Tile || target.stable_id.is_some() {
            return false;
        }
        self.ground_drag = Some(GroundDrag { tile: target, point, cursor, active: false });
        true
    }

    pub(super) fn drag_ground(&mut self, cursor: Option<Vec2>) -> Option<(Vec2, f32)> {
        let Some(cursor) = cursor.filter(|p| p.is_finite() && self.held.is_none()) else {
            self.ground_drag = None;
            return None;
        };
        let drag = self.ground_drag.as_mut()?;
        let delta = cursor - drag.cursor;
        if !drag.moved(cursor) {
            return Some((Vec2::ZERO, drag.point.y));
        }
        drag.active = true;
        drag.cursor = cursor;
        self.last_tile_click = None;
        Some((delta, drag.point.y))
    }

    fn dragged_ground(&self) -> Option<Vec3> {
        self.ground_drag.as_ref().filter(|d| d.active).map(|d| d.point)
    }

    pub(super) fn is_stroking(&self, id: WorldEntityId) -> bool {
        self.stroke.is_some_and(|(t, _)| t == id) || self.rub.is_some_and(|r| r.id == id)
    }
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn take_purr_cue(&mut self) -> Option<Vec3> {
        self.purr_cue.take()
    }
}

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

#[cfg(feature = "gpu-runtime")]
fn hold_activation_delay_secs(kind: StableVoxelRefKind) -> f64 {
    if kind == StableVoxelRefKind::Resource {
        0.08
    } else {
        0.4
    }
}

fn should_recenter_camera_on_click(
    hovered: Option<StableVoxelObjectRef>,
    now: f64,
    last_tile_click: &mut Option<(VoxelTileCoord, f64)>,
) -> bool {
    let Some(tile) = hovered.filter(|s| s.kind == StableVoxelRefKind::Tile).and_then(|s| s.tile) else {
        *last_tile_click = None;
        return false;
    };
    if last_tile_click.is_some_and(|(pt, pa)| pt == tile && (0.0..=0.35).contains(&(now - pa))) {
        *last_tile_click = None;
        true
    } else {
        *last_tile_click = Some((tile, now));
        false
    }
}

#[cfg(any(feature = "gpu-runtime", test))]
fn grab_intent_target(
    hovered: Option<StableVoxelObjectRef>,
    world: Option<&alife_world::HeadlessWorld>,
) -> Option<StableVoxelObjectRef> {
    let target = hovered?;
    let id = target.stable_id?;
    (matches!(target.kind, StableVoxelRefKind::Creature | StableVoxelRefKind::Resource)
        && world?.can_begin_player_hold(id))
    .then_some(target)
}

#[cfg(any(feature = "gpu-runtime", test))]
fn ripe_garden_tile(
    hovered: Option<StableVoxelObjectRef>,
    world: Option<&alife_world::HeadlessWorld>,
) -> Option<VoxelTileCoord> {
    let world = world?;
    if world.player_held_object().is_some() {
        return None;
    }
    let tile = hovered.filter(|s| s.kind == StableVoxelRefKind::Tile).and_then(|s| s.tile)?;
    (world.orchard_gesture(tile) == Some(alife_world::orchard::OrchardGesture::Pick)).then_some(tile)
}

#[cfg(feature = "gpu-runtime")]
struct ReopenedChimeGrip {
    press: Vec2,
    moved: bool,
    direct: Option<ChimeDirectSeat>,
}
#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
struct ChimeDirectSeat {
    id: WorldEntityId,
    aim: Vec3f,
    raised: Vec3f,
}
#[cfg(feature = "gpu-runtime")]
struct ChimePointerEnd {
    focused: bool,
    escaped: bool,
    fresh_left_up: bool,
    cursor: Option<Vec2>,
    ground: Option<Vec3f>,
}
#[cfg(feature = "gpu-runtime")]
enum ReopenedChimeEnd<R> {
    Stock,
    Retained,
    Native(R),
}

#[cfg(feature = "gpu-runtime")]
fn live_reopened_chime_pose(world: &alife_world::HeadlessWorld) -> Option<(WorldEntityId, Vec3f)> {
    if world.terrain().is_none() || !world.player_holds_original_chime() {
        return None;
    }
    let id = world.player_held_object()?;
    Some((id, world.entity(id)?.position))
}

#[cfg(feature = "gpu-runtime")]
fn submit_chime_direct_aim<E>(
    hand: &mut HandInteraction,
    aim: Vec3f,
    move_exact: impl FnOnce(Vec3f) -> Result<Vec3f, E>,
) {
    let raised = move_exact(aim).ok();
    hand.placement_valid = Some(raised.is_some());
    if REOPENED_CHIME_COMMIT_REVIEW {
        if let Some(grip) = hand.reopened_chime.as_mut() {
            grip.direct = hand.held.zip(raised).map(|(id, raised)| ChimeDirectSeat { id, aim, raised });
        }
    }
}

#[cfg(feature = "gpu-runtime")]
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
        && input.cursor.is_some_and(Vec2::is_finite)
        && grip.moved
        && grip
            .direct
            .is_some_and(|w| hand.held == Some(w.id) && live == Some((w.id, w.raised)) && input.ground == Some(w.aim));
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
    reset_chime_hand(hand);
    hand.last_tile_click = None;
    true
}

#[cfg(feature = "gpu-runtime")]
fn focused_left_press(focused: bool, mouse: &ButtonInput<MouseButton>, keyboard: &ButtonInput<KeyCode>) -> bool {
    focused
        && mouse.just_pressed(MouseButton::Left)
        && mouse.pressed(MouseButton::Left)
        && !keyboard.just_pressed(KeyCode::Escape)
}

#[cfg(any(feature = "gpu-runtime", all(test, not(feature = "qualia-village-review"))))]
pub(super) fn chime_body_pick_id(world: &alife_world::HeadlessWorld) -> Option<WorldEntityId> {
    if world.player_holds_original_chime() {
        return world.player_held_object();
    }
    world.entity_id("player-activity-toy").filter(|&id| {
        world.entity(id).is_some_and(|o| o.kind == WorldObjectKind::ActivityToy) && world.can_begin_player_hold(id)
    })
}

#[cfg(feature = "gpu-runtime")]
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
    let (Some(id), Some(press)) = (world.player_held_object(), cursor.filter(|p| p.is_finite())) else {
        return false;
    };
    if !hovered.is_some_and(|h| h.kind == StableVoxelRefKind::Resource && h.stable_id == Some(id)) {
        return false;
    }
    hand.held = Some(id);
    hand.pressed = None;
    hand.stroke = None;
    hand.resume_follow_after_drop = false;
    hand.reopened_chime = Some(ReopenedChimeGrip { press, moved: false, direct: None });
    true
}

#[cfg(feature = "gpu-runtime")]
fn allows_held_motion(hand: &mut HandInteraction, cursor: Option<Vec2>) -> bool {
    let Some(grip) = hand.reopened_chime.as_mut() else {
        return true;
    };
    let Some(cursor) = cursor.filter(|p| p.is_finite()) else {
        return false;
    };
    grip.moved |= cursor.distance_squared(grip.press) >= 16.0;
    grip.moved
}

#[cfg(feature = "gpu-runtime")]
fn may_release_hand(local_id: Option<WorldEntityId>, world: &alife_world::HeadlessWorld) -> bool {
    let held = world.player_held_object();
    held.is_some() && (!world.player_holds_original_chime() || local_id == held)
}

#[cfg(feature = "gpu-runtime")]
fn reset_chime_hand(hand: &mut HandInteraction) {
    hand.reopened_chime = None;
    hand.held = None;
    hand.pressed = None;
    hand.placement_valid = None;
    hand.awaiting_valid_drop = false;
    hand.resume_follow_after_drop = false;
}

#[cfg(feature = "gpu-runtime")]
fn detach_denied_reopened_chime(hand: &mut HandInteraction) {
    if hand.reopened_chime.is_some() {
        reset_chime_hand(hand);
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn clear_chime_hand_on_load(world: &mut World) {
    if !super::QUALIA_VILLAGE_REVIEW {
        return;
    }
    let restored = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .is_some_and(|r| r.runtime.world().player_holds_original_chime());
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        hand.direct_prey_aim = None;
        if restored || hand.reopened_chime.is_some() {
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
    let Some(server) = world.get_resource::<AssetServer>() else { return };
    let scene = server.load(GltfAssetLabel::Scene(0).from_asset(PATH));
    let gltf = server.load(PATH);
    world
        .spawn((
            Name::new("Disembodied wizard god hand"),
            GodHand,
            HandSource(gltf),
            WorldAssetRoot(scene),
            Transform::default(),
            Visibility::Hidden,
            Fvr04ProductionRuntimeSceneRoot,
        ))
        .observe(ready)
        .observe(shade_hand);
}

fn shade_hand(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    children: Query<&Children>,
    parts: Query<(&Mesh3d, &bevy::gltf::GltfMaterialName)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for entity in children.iter_descendants(event.entity) {
        let Ok((handle, material)) = parts.get(entity) else { continue };
        let Some(colors) = meshes.get(&handle.0).and_then(|src| hand_colors(src, material)) else { continue };
        let mut instance = meshes.get(&handle.0).unwrap().clone();
        instance.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        commands.entity(entity).insert(Mesh3d(meshes.add(instance)));
    }
}

fn hand_colors(mesh: &Mesh, material: &str) -> Option<Vec<[f32; 4]>> {
    use bevy::mesh::VertexAttributeValues::{Float32x3, Float32x4};
    let Float32x3(positions) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)? else { return None };
    if material == "Short rounded ivory nails" {
        let min = positions.iter().map(|p| p[1]).reduce(f32::min)?;
        let max = positions.iter().map(|p| p[1]).reduce(f32::max)?;
        return Some(
            positions
                .iter()
                .map(|p| {
                    let t = (p[1] - min) / (max - min).max(0.001);
                    let edge = ((t - 0.68) / 0.24).clamp(0.0, 1.0);
                    [0.88 + 0.12 * t, 0.65 + 0.35 * edge, 0.72 + 0.28 * edge, 1.0]
                })
                .collect(),
        );
    }
    if material != "Wizard warm skin" {
        return None;
    }
    let Float32x4(colors) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)? else { return None };
    let Float32x4(weights) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)? else { return None };
    let Float32x3(normals) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)? else { return None };
    let mut result = colors.clone();
    for (i, color) in result.iter_mut().enumerate() {
        let ([x, y, _], [nx, _, nz]) = (positions[i], normals[i]);
        let joint = (2.0 * (1.0 - weights[i].iter().copied().fold(0.0, f32::max))).min(1.0);
        let dorsal = (-nz).max(0.0);
        let tip = ((y - 1.8) * 2.0).clamp(0.0, 1.0).max(((x - 0.8) * 4.0).clamp(0.0, 1.0));
        let flush = (joint + 0.75 * tip).min(1.0);
        let fan = (0.26 + 0.58 * y).min(1.0);
        let ridge = [0.345, 0.11, -0.135, -0.345].into_iter().fold(0.0_f32, |acc, root| {
            let d = (x - root * fan) / 0.07;
            acc.max((1.0 - d * d).max(0.0).powi(2))
        });
        let palm = (1.0 - ((y - 0.84) / 0.55).powi(2)).max(0.0);
        let between = nx * nx * ((y - 1.1) * 4.0).clamp(0.0, 1.0) * (1.0 - tip);
        let shade = 1.0 + dorsal * palm * (0.14 * ridge - 0.05) - 0.22 * between;
        color[0] *= shade * (0.95 + 0.06 * flush);
        color[1] *= shade * (0.96 - 0.19 * flush);
        color[2] *= shade * (1.13 - 0.15 * flush);
    }
    Some(result)
}

fn ready(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    sources: Query<&HandSource>,
    children: Query<&Children>,
    gltfs: Res<Assets<Gltf>>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut players: Query<&mut AnimationPlayer>,
) {
    let Some(gltf) = sources.get(event.entity).ok().and_then(|s| gltfs.get(&s.0)) else { return };
    let (graph, clips) = AnimationGraph::from_clips(
        ["Hover", "Point", "Grab", "Carry", "Release"].map(|n| gltf.named_animations[n].clone()),
    );
    let graph = graphs.add(graph);
    for entity in children.iter_descendants(event.entity) {
        commands.entity(entity).insert(crate::terrain_lighting::player_guide_layer());
        if let Ok(mut player) = players.get_mut(entity) {
            player.play(clips[0]).repeat();
            commands
                .entity(entity)
                .insert((AnimationGraphHandle(graph.clone()), HandPlayer { clips: clips.clone(), state: 0 }));
        }
    }
}

#[cfg(feature = "gpu-runtime")]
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
                - Vec3::new(object.body_yaw.cos(), 0.0, object.body_yaw.sin()) * (0.18 * creature_scale.x)
        }
        WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy => {
            live_food_projection::care_object_center(object, terrain_bound, surface)
        }
        _ => base + Vec3::Y * 0.30,
    }
}

#[cfg(feature = "gpu-runtime")]
fn contact_id(hand: &HandInteraction) -> Option<WorldEntityId> {
    hand.held.or_else(|| hand.pressed.and_then(|(target, _, _)| target.stable_id))
}

#[cfg(any(feature = "gpu-runtime", test))]
fn slide_player_hold(
    desired: Vec3f,
    current: Option<Vec3f>,
    terrain_bound: bool,
    mut try_move: impl FnMut(Vec3f) -> bool,
) -> Option<Vec3f> {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    if try_move(desired) {
        return Some(desired);
    }
    let lateral = |p: Vec3f| if terrain_bound { p.z } else { p.y };
    let toward = current
        .map(|c| (lateral(c) - lateral(desired), c.x - desired.x))
        .filter(|(dl, dx)| dl.hypot(*dx) > 1.0e-4)
        .map_or(0.0, |(dl, dx)| dl.atan2(dx));
    for radius in HOLD_SLIDE_RADII {
        for offset in [0.0, FRAC_PI_4, -FRAC_PI_4, FRAC_PI_2, -FRAC_PI_2, 3.0 * FRAC_PI_4, -3.0 * FRAC_PI_4, PI] {
            let (dx, dl) = (radius * (toward + offset).cos(), radius * (toward + offset).sin());
            let cand = if terrain_bound {
                Vec3f::new(desired.x + dx, desired.y, desired.z + dl)
            } else {
                Vec3f::new(desired.x + dx, desired.y + dl, desired.z)
            };
            if try_move(cand) {
                return Some(cand);
            }
        }
    }
    None
}

#[cfg(any(feature = "gpu-runtime", all(test, not(feature = "qualia-village-review"))))]
#[derive(Clone, Copy)]
struct DirectPreyAim {
    id: WorldEntityId,
    aim: Vec3f,
    held_pose: Vec3f,
}

#[cfg(feature = "gpu-runtime")]
impl DirectPreyAim {
    fn observe(id: WorldEntityId, aim: Vec3f, offered: Option<Vec3f>, held_pose: Vec3f) -> Option<Self> {
        (offered == Some(aim)).then_some(Self { id, aim, held_pose })
    }
}

#[cfg(any(feature = "gpu-runtime", all(test, not(feature = "qualia-village-review"))))]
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

#[cfg(any(feature = "gpu-runtime", all(test, not(feature = "qualia-village-review"))))]
fn allows_prey_pointer_setdown(
    held: Option<(WorldEntityId, Vec3f)>,
    prior_direct: Option<DirectPreyAim>,
    pointer_up: bool,
    pointer_ground: Option<Vec3f>,
) -> bool {
    let Some((id, pose)) = held else {
        return true;
    };
    pointer_up && prior_direct.is_some_and(|d| d.id == id && d.held_pose == pose && Some(d.aim) == pointer_ground)
}

#[cfg(any(feature = "gpu-runtime", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeDropDecision {
    Proceed,
    DeferAndTrack,
}

#[cfg(any(feature = "gpu-runtime", test))]
fn native_drop_decision(
    native_island: bool,
    natural_drop: bool,
    reopened_native_release: bool,
    placement_valid: Option<bool>,
    awaiting_valid_drop: &mut bool,
    just_pressed_left: bool,
) -> NativeDropDecision {
    if !native_island || !natural_drop || reopened_native_release {
        *awaiting_valid_drop = false;
        return NativeDropDecision::Proceed;
    }
    if just_pressed_left {
        *awaiting_valid_drop = false;
    }
    if placement_valid == Some(false) {
        *awaiting_valid_drop = true;
        return NativeDropDecision::DeferAndTrack;
    }
    if *awaiting_valid_drop {
        return NativeDropDecision::DeferAndTrack;
    }
    NativeDropDecision::Proceed
}

#[cfg(feature = "gpu-runtime")]
fn dropped_creature_selection(id: WorldEntityId, ground: Vec3f, terrain_bound: bool) -> StableVoxelObjectRef {
    let tile =
        VoxelTileCoord::new(ground.x.floor() as i32, if terrain_bound { ground.z } else { ground.y }.floor() as i32);
    StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn input(
    time: Res<Time<bevy::time::Real>>,
    mouse: Res<ButtonInput<MouseButton>>,
    keyboard: Res<ButtonInput<KeyCode>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    #[cfg(feature = "production-voxel-frontend")] mut kiln: Option<ResMut<hearthling::ferracotta::kiln::Kiln>>,
    mut hand: ResMut<HandInteraction>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    #[cfg(feature = "gpu-runtime")] mut runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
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
    let Ok(window) = windows.single() else { return };
    let now = time.elapsed_secs_f64();
    if !window.focused || keyboard.just_pressed(KeyCode::Escape) {
        hand.last_tile_click = None;
        hand.ground_drag = None;
    }
    if mouse.just_released(MouseButton::Left) && !mouse.pressed(MouseButton::Left) {
        // Leave the last motion sample for pan_camera, including fast drags
        // whose only movement arrives on the release frame.
        if let Some(drag) = hand.ground_drag.take_if(|d| window.cursor_position().is_some_and(|p| !d.moved(p))) {
            selection.selected = Some(drag.tile);
            if should_recenter_camera_on_click(Some(drag.tile), now, &mut hand.last_tile_click) {
                follow.enabled = false;
                if let Some(terrain) = terrain.as_ref() {
                    for mut camera in &mut cameras {
                        let focus = island::focus_on_surface(&camera, terrain.0.surface());
                        camera.translation += (drag.point - focus).with_y(0.0);
                    }
                }
            }
        }
    }
    if mouse.just_pressed(MouseButton::Left) && window.focused {
        #[cfg(feature = "gpu-runtime")]
        {
            hand.direct_prey_aim = None;
        }
        if hand.held.is_some() {
            hand.awaiting_valid_drop = false;
        } else {
            #[cfg(feature = "gpu-runtime")]
            let grab_target = grab_intent_target(selection.hovered, runtime.as_deref().map(|r| r.runtime.world()));
            #[cfg(not(feature = "gpu-runtime"))]
            let grab_target = None::<StableVoxelObjectRef>;
            hand.pressed = grab_target.and_then(|s| window.cursor_position().map(|p| (s, now, p)));
            #[cfg(feature = "gpu-runtime")]
            {
                hand.pending_pluck = grab_target
                    .is_none()
                    .then(|| {
                        ripe_garden_tile(selection.hovered, runtime.as_deref().map(|r| r.runtime.world()))
                            .map(|t| (t, now))
                    })
                    .flatten();
            }
            if let Some(s) = selection.hovered.filter(|s| s.kind == StableVoxelRefKind::Creature) {
                hand.last_tile_click = None;
                follow.target_stable_id = s.stable_id;
                if settings.as_deref().is_none_or(|ps| ps.live_preview().gameplay.auto_follow_selection) {
                    follow.enabled = true;
                }
            } else if hand.pending_pluck.is_some() {
                hand.ground_drag = None;
                selection.selected = selection.hovered;
                hand.last_tile_click = None;
            } else if hand.ground_drag.is_none() {
                hand.last_tile_click = None;
            }
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(runtime) = runtime.as_deref_mut() {
        let esc = keyboard.just_pressed(KeyCode::Escape);
        if hand.stroke.is_some_and(|(_, st)| now - st >= STROKE_SECONDS)
            || !window.focused
            || esc
            || hand.pressed.is_some()
        {
            hand.stroke = None;
        }
        if !window.focused
            || esc
            || !mouse.pressed(MouseButton::Right)
            || mouse.pressed(MouseButton::Left)
            || runtime.runtime.world().player_held_object().is_some()
        {
            hand.rub = None;
        }
        let pet_press = window.focused
            && !esc
            && !mouse.pressed(MouseButton::Left)
            && mouse.just_pressed(MouseButton::Right)
            && runtime.runtime.world().player_held_object().is_none();
        let target = selection
            .hovered
            .filter(|s| pet_press && s.kind == StableVoxelRefKind::Creature)
            .and_then(|s| s.stable_id.map(|id| (s, id)));
        if let (Some((target, id)), Some(ux), Some(frame)) = (target, ux.as_deref_mut(), frame.as_deref_mut()) {
            if care_dock::dispatch(care_dock::Action::Pet, Some(target), ux, Some(&mut runtime.runtime), frame)
                == care_dock::Evidence::Queued
            {
                selection.selected = Some(target);
                hand.stroke = Some((id, now));
                if let Some(cursor) = window.cursor_position() {
                    hand.rub = Some(FurRub::start(target, id, cursor.x, now));
                }
                if let Some(p) = runtime.runtime.world().entity(id).map(|o| o.position) {
                    hand.purr_cue = Some(Vec3::new(p.x, p.y, p.z));
                }
            }
        } else if let (Some(mut rub), Some(cursor)) = (hand.rub, window.cursor_position()) {
            if runtime.runtime.world().entity(rub.id).is_some_and(|o| o.kind == WorldObjectKind::Agent && !o.consumed) {
                let done = rub.advance(cursor.x, now);
                hand.rub = Some(rub);
                if done {
                    if let (Some(ux), Some(frame)) = (ux.as_deref_mut(), frame.as_deref_mut()) {
                        if care_dock::dispatch(
                            care_dock::Action::Pet,
                            Some(rub.target),
                            ux,
                            Some(&mut runtime.runtime),
                            frame,
                        ) == care_dock::Evidence::Queued
                        {
                            if let Some(p) = runtime.runtime.world().entity(rub.id).map(|o| o.position) {
                                hand.purr_cue = Some(Vec3::new(p.x, p.y, p.z));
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
            hand.placement_valid = None;
            hand.awaiting_valid_drop = false;
            hand.resume_follow_after_drop = false;
            hand.release_until = now + 0.18;
        }
        let cancel = !window.focused || esc || !mouse.pressed(MouseButton::Left);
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
            let verified_held = (REOPENED_CHIME_COMMIT_REVIEW && hand.reopened_chime.is_some())
                .then(|| live_reopened_chime_pose(runtime.runtime.world()))
                .flatten();
            let end = ChimePointerEnd {
                focused: window.focused,
                escaped: esc,
                fresh_left_up: mouse.just_released(MouseButton::Left),
                cursor: window.cursor_position(),
                ground: hand.ground.map(|p| Vec3f::new(p.x, p.y, p.z)),
            };
            let reopened =
                end_reopened_chime_pointer(&mut hand, verified_held, end, || runtime.runtime.release_player_hold());
            if matches!(&reopened, ReopenedChimeEnd::Retained) {
                return;
            }
            if matches!(&reopened, ReopenedChimeEnd::Native(_)) || may_release_hand(hand.held, runtime.runtime.world())
            {
                let natural_drop = window.focused && !esc;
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
                    hand.pressed = None;
                    return;
                }
                let native_island = runtime.runtime.world().island_dressing_state().is_some();
                let drop_decision = native_drop_decision(
                    native_island,
                    natural_drop,
                    matches!(&reopened, ReopenedChimeEnd::Native(_)),
                    hand.placement_valid,
                    &mut hand.awaiting_valid_drop,
                    mouse.just_pressed(MouseButton::Left),
                );
                if drop_decision == NativeDropDecision::Proceed {
                    let flick = (native_island && natural_drop && mouse.just_released(MouseButton::Left))
                        .then(|| hand.flick.take().filter(|(_, at)| now - at < 0.105).map(|(o, _)| o))
                        .flatten();
                    let release = match reopened {
                        ReopenedChimeEnd::Native(r) => r,
                        ReopenedChimeEnd::Stock => runtime.runtime.release_player_hold(),
                        ReopenedChimeEnd::Retained => unreachable!(),
                    };
                    let released = match release {
                        Ok(released) => {
                            if let (Some(id), Some(flick)) = (released, flick) {
                                if runtime.runtime.world().can_roll_toy(id) {
                                    let _ = runtime.runtime.roll_player_toy(id, (flick * 4.0).to_array());
                                }
                            }
                            released
                        }
                        Err(error) => {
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
                    hand.placement_valid = None;
                    hand.awaiting_valid_drop = false;
                    let resume_follow = std::mem::take(&mut hand.resume_follow_after_drop);
                    if let Some(ux) = ux.as_deref_mut() {
                        if ux.last_action == "Hand release failed; hold retained" {
                            ux.last_error = None;
                            ux.last_action = "Hand released".into();
                        }
                    }
                    if let Some(released) = released {
                        let w = runtime.runtime.world();
                        #[cfg(feature = "production-voxel-frontend")]
                        if natural_drop {
                            if let Some(kiln) = kiln.as_mut() {
                                kiln.drop_ball(w, released);
                            }
                        }
                        let landed = w
                            .entity(released)
                            .filter(|o| o.kind == WorldObjectKind::Agent && o.organism_id.is_some())
                            .map(|o| o.position);
                        if let (true, Some(ground)) = (natural_drop, landed) {
                            selection.selected =
                                Some(dropped_creature_selection(released, ground, w.terrain().is_some()));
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
                if let Some(id) = target
                    .stable_id
                    .filter(|_| matches!(target.kind, StableVoxelRefKind::Creature | StableVoxelRefKind::Resource))
                {
                    if runtime.runtime.begin_player_hold(id).is_ok() {
                        hand.held = Some(id);
                        hand.awaiting_valid_drop = false;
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
                |s| s.live_preview().accessibility.hold_to_grab_timing.delay_seconds(true),
            );
            if hand.held.is_none() && now - started >= pluck_delay {
                if let Ok(alife_world::orchard::OrchardReceipt::Picked(fruit_id)) =
                    runtime.runtime.tend_player_orchard(tile)
                {
                    if runtime.runtime.begin_player_hold(fruit_id).is_ok() {
                        hand.held = Some(fruit_id);
                        hand.awaiting_valid_drop = false;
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
                    grip.direct = None;
                }
            }
            if let Some(p) = hand.ground.filter(|_| allows_held_motion(&mut hand, window.cursor_position())) {
                let desired = Vec3f::new(p.x, p.y, p.z);
                let terrain_bound = runtime.runtime.world().terrain().is_some();
                let current = hand.held.and_then(|id| runtime.runtime.world().entity(id)).map(|o| o.position);
                if runtime.runtime.world().player_holds_original_chime() {
                    submit_chime_direct_aim(&mut hand, desired, |aim| runtime.runtime.move_player_hold(aim));
                } else if runtime.runtime.world().island_dressing_state().is_some() {
                    let accepted = runtime.runtime.move_player_hold(desired).is_ok();
                    hand.placement_valid = Some(accepted);
                    hand.direct_prey_aim = terrain_prey_hold(hand.held, runtime.runtime.world())
                        .and_then(|(id, pose)| DirectPreyAim::observe(id, desired, accepted.then_some(desired), pose));
                    if accepted {
                        if let Some(prev) = current {
                            let delta = Vec2::new(desired.x - prev.x, desired.z - prev.z);
                            if delta.length_squared() > 0.13_f32.powi(2) {
                                hand.flick = Some((delta, now));
                            }
                        }
                    }
                } else {
                    let offered = slide_player_hold(desired, current, terrain_bound, |c| {
                        runtime.runtime.move_player_hold(c).is_ok()
                    });
                    hand.direct_prey_aim = terrain_prey_hold(hand.held, runtime.runtime.world())
                        .and_then(|(id, pose)| DirectPreyAim::observe(id, desired, offered, pose));
                }
            }
            if let Some(frame) = frame.as_deref_mut() {
                frame.refresh_world_objects(runtime.runtime.world());
            }
        }
        let contact = contact_id(&hand)
            .or_else(|| hand.rub.map(|r| r.id))
            .or_else(|| hand.stroke.map(|(id, _)| id))
            .or_else(|| selection.hovered.and_then(|t| t.stable_id));
        hand.ground_hover = contact.is_none();
        hand.position = if let Some(id) = contact {
            runtime.runtime.world().entity(id).map(|object| {
                let scale = creatures.iter().find(|(v, _)| v.stable_id == id).map_or(Vec3::ONE, |(_, tf)| tf.scale);
                object_contact_position(object, runtime.runtime.world().terrain().is_some(), &surface, scale)
            })
        } else {
            hand.ground
        };
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        hand.ground_hover = true;
        hand.position = hand.ground;
        let _ = (&mut frame, &mut selection);
    }
}

type HandCameraFilter = (With<Fvr03ProductionVoxelCamera>, Without<GodHand>);
type HandTransformFilter = (With<GodHand>, Without<Fvr03ProductionVoxelCamera>);

#[allow(clippy::too_many_arguments)]
pub(super) fn animate(
    #[cfg(feature = "production-voxel-frontend")] tray: Option<Res<super::shaper::Tray>>,
    #[cfg(feature = "production-voxel-frontend")] workshop: Option<Res<hearthling::ferracotta::kiln::Kiln>>,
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
    let Some((camera, projection, view)) = cameras.iter().next() else { return };
    let pointer = windows.single().ok().map(|(w, _)| {
        let vp = super::camera_navigation::game_viewport(w, view);
        (vp, super::camera_navigation::viewport_cursor(w, vp))
    });
    let family_capture =
        super::renderer_benchmark::enabled() && std::env::var_os("ALIFE_GRAPHICS_CAPTURE_FAMILY").is_some();
    #[cfg(feature = "production-voxel-frontend")]
    let shaping = tray.as_ref().is_some_and(|t| t.captured()) || workshop.as_deref().is_some_and(|w| w.active());
    #[cfg(feature = "production-voxel-frontend")]
    let pose = tray.as_ref().and_then(|t| t.hand_pose());
    #[cfg(not(feature = "production-voxel-frontend"))]
    let (shaping, pose): (bool, Option<(Vec3, usize)>) = (false, None);
    let drag = hand.dragged_ground();
    let mut contact = if shaping { pose.map(|(p, _)| p) } else { drag.or(hand.position) };
    let visible = !family_capture
        && !menu::captures_input(menu)
        && !care_dock::captures_input(dock)
        && (review.is_some() || pointer.is_some_and(|(_, p)| p.is_some()))
        && contact.is_some();
    let state = if let Some((_, state)) = pose {
        state
    } else if hand.held.is_some() {
        3
    } else if time.elapsed_secs_f64() < hand.release_until {
        4
    } else if hand.pressed.is_some() || drag.is_some() {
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
    let mut hover = None;
    if visible && hand.stroke.is_none() && hand.rub.is_none() && matches!(state, 0 | 1) {
        if let (Projection::Perspective(lens), Some((viewport, cursor)), Some(point)) = (projection, pointer, contact) {
            let size = viewport.size();
            let uv = review.as_ref().map(|p| p.0).or_else(|| cursor.map(|pos| (pos - viewport.min) / size));
            if let Some(uv) = uv.filter(|uv| size.min_element() > 0.0 && uv.is_finite()) {
                let ray = hover_ray(camera, lens.fov, size, uv);
                if state == 1 {
                    hover = Some(body_hover_pose(
                        camera,
                        lens,
                        ray,
                        point,
                        selection.hovered.is_some_and(|s| s.kind == StableVoxelRefKind::Creature),
                    ));
                } else if let Some(terrain) = terrain.as_deref().filter(|_| hand.ground_hover) {
                    let offset = point - camera.translation;
                    let depth = offset.dot(*camera.forward());
                    if depth <= 0.0 || (ray * depth - offset).length_squared() > 1e-5 {
                        contact = ground_under_pointer(camera.translation, ray, &terrain.0).or(contact);
                    }
                }
            }
        }
    }
    let extent = match projection {
        Projection::Orthographic(p) => match p.scaling_mode {
            bevy::camera::ScalingMode::FixedVertical { viewport_height } => viewport_height * p.scale,
            _ => 10.0,
        },
        Projection::Perspective(p) => {
            let depth = contact.map_or(5.0, |pos| (pos - camera.translation).dot(*camera.forward()));
            (2.0 * depth * (p.fov * 0.5).tan()).max(0.1)
        }
        _ => 10.0,
    };
    for (mut transform, mut visibility) in &mut hands {
        set_vis_if_changed(&mut visibility, visible);
        if let Some(hover) = hover {
            *transform = hover;
        } else if let Some(contact) = contact {
            let stroke = if let Some(rub) = hand.rub {
                pointer_scale(extent, false) * (camera.rotation * Vec3::X * rub.visual_offset - Vec3::Y * 0.04)
            } else {
                hand.stroke
                    .map_or(Vec3::ZERO, |(_, st)| stroke_offset(st, time.elapsed_secs_f64(), camera.rotation, extent))
            };
            *transform = pose_transform(camera.rotation, contact + stroke, extent, state);
            if visible && !shaping && hand.ground_hover && matches!(state, 0 | 4) {
                clear_ground(&mut transform, state, contact, |at| surface.height(at));
            }
        }
    }
    if let Ok((_, mut cursor)) = windows.single_mut() {
        if cursor.visible == visible {
            cursor.visible = !visible;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn highlight(
    mut commands: Commands,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    children: Query<&Children>,
    roots: Query<(Entity, &ProductionCreatureAssemblyRoot, Has<hearthling::HearthlingVisual>)>,
    objects: Query<(Entity, &live_food_projection::LiveCareObject)>,
    mut meshes: Query<
        (Entity, &mut MeshMaterial3d<StandardMaterial>, Option<&SelectedTint>),
        Without<live_sleep_feedback::SleepBubble>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut markers: Query<&mut Visibility, With<Fvr03ProductionVoxelSelectionMarker>>,
    tinted: Query<Entity, With<SelectedTint>>,
) {
    for mut v in &mut markers {
        set_vis_if_changed(&mut v, false);
    }
    let selected = selection.selected.and_then(|s| s.stable_id);
    let target = match roots.iter().find(|(_, r, _)| Some(r.stable_id) == selected) {
        Some((_, _, true)) => None,
        Some((e, _, false)) => Some(e),
        None => objects.iter().find(|(_, o)| Some(o.0) == selected).map(|(e, _)| e),
    };
    if target.is_none() && tinted.is_empty() {
        return;
    }
    let descendants: BTreeSet<_> =
        target.into_iter().flat_map(|root| std::iter::once(root).chain(children.iter_descendants(root))).collect();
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
        let Ok((_, mut handle, tint)) = meshes.get_mut(entity) else { continue };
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
            commands.entity(entity).insert(SelectedTint { original, highlighted });
        }
    }
}

pub(super) fn cancel_for_menu(world: &mut World) {
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        hand.ground_drag = None;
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
    let local_hold = world.get_resource::<HandInteraction>().and_then(|h| h.held);
    #[cfg(feature = "gpu-runtime")]
    let released = if let Some(mut runtime) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() {
        if may_release_hand(local_hold, runtime.runtime.world()) {
            match runtime.runtime.release_player_hold() {
                Ok(id) => id.is_some(),
                Err(error) => {
                    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
                        detach_denied_reopened_chime(&mut hand);
                    }
                    if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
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
    #[cfg(feature = "gpu-runtime")]
    if released {
        world.resource_scope(|world, mut frame: Mut<LiveBrainPresentationFrameResource>| {
            if let Some(runtime) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
                frame.refresh_world_objects(runtime.runtime.world());
            }
        });
    }
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        hand.held = None;
        #[cfg(feature = "gpu-runtime")]
        {
            hand.reopened_chime = None;
        }
        hand.resume_follow_after_drop = false;
        hand.placement_valid = None;
        hand.awaiting_valid_drop = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(kind: StableVoxelRefKind, id: Option<WorldEntityId>) -> StableVoxelObjectRef {
        let tile = VoxelTileCoord::new(0, 0);
        StableVoxelObjectRef { kind, stable_id: id, chunk: VoxelChunkCoord::for_tile(16, tile), tile: Some(tile) }
    }

    #[test]
    fn zoom_out_reduces_screen_size_without_losing_the_hand_or_moving_the_grip() {
        let grip = Vec3::new(91.0, 6.0, 178.0);
        let lens = bevy::camera::PerspectiveProjection::default();
        for (extent, fraction) in [(9.8, 1.0), (39.2, 0.5), (156.8, 0.25), (1600.0, 0.2)] {
            for state in [0, 2, 3, 4] {
                let pose = pose_transform(Quat::IDENTITY, grip, extent, state);
                let expected: f32 = extent * fraction / 24.0;
                let scale = if state == 3 { expected.max(1.0) } else { expected };
                assert!((pose.scale.x - scale).abs() < 1e-5);
                if matches!(state, 2 | 3) {
                    assert!(pose.transform_point(POSE_CONTACTS[state]).distance(grip) < 1e-4);
                }
            }
            let depth = extent / (2.0 * (lens.fov * 0.5).tan());
            let cam = Transform::from_translation(grip + Vec3::Z * (depth + 0.82));
            let hover = body_hover_pose(&cam, &lens, Vec3::NEG_Z, grip, true);
            assert!((hover.scale.x * 19.0 / extent - fraction).abs() < 1e-5);
        }
    }

    #[test]
    fn poses_portrait_hover_and_ground_clearance_stay_anchored() {
        use bevy::camera::{CameraProjection, PerspectiveProjection};
        let point = Vec3::new(4.0, 1.0, -2.0);
        for pitch in [0.0, -0.6, -1.55] {
            let camera = Quat::from_rotation_y(1.2) * Quat::from_rotation_x(pitch);
            for (state, anchor) in POSE_CONTACTS.into_iter().enumerate() {
                let pose = pose_transform(camera, point, 9.0, state);
                assert!((pose.rotation * Vec3::NEG_Z).y > 0.98);
                let lift = if matches!(state, 2 | 3) { 0.0 } else { 0.108 };
                assert!(pose.transform_point(anchor).distance(point + Vec3::Y * lift) < 1e-5);
            }
        }
        // Ground clearance preserves X/Z aim while keeping fingers & wrist above slope
        let ground = Vec3::new(3.0, 7.0, -2.0);
        let original = pose_transform(Quat::from_rotation_y(1.4), ground, 30.0, 0);
        let height = |at: Vec3| ground.y + (at - ground).dot(Vec3::X) * 0.65;
        let mut cleared = original;
        clear_ground(&mut cleared, 0, ground, |at| Some(height(at)));
        assert!((cleared.transform_point(POSE_CONTACTS[0]) - ground).with_y(0.0).length() < 1e-5);
        for p in [Vec3::new(-0.15797, 2.15985, 0.55599), Vec3::new(0.07339, 0.0002, 0.04114)] {
            let wp = cleared.transform_point(p);
            assert!(wp.y >= height(wp) + 0.06);
        }
        // Portrait hover projects fingertip onto screen UV and preserves grip
        let mut world = World::new();
        let id = WorldEntityId(11);
        let grip = Vec3::new(88.98, 11.47, 178.47);
        world.init_resource::<Time<bevy::time::Real>>();
        world.insert_resource(HandInteraction { position: Some(grip), ..default() });
        world.insert_resource(Fvr03ProductionVoxelSelectionResource {
            selected: None,
            hovered: Some(target(StableVoxelRefKind::Creature, Some(id))),
        });
        world.insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 1.0));
        let mut window = Window::default();
        window.resolution.set(1920.0, 1080.0);
        let size = window.size();
        world.spawn((window, PrimaryWindow, CursorOptions::default()));
        let cam = Transform::from_xyz(88.08, 10.84, 176.64).looking_at(Vec3::new(88.93, 10.63, 178.28), Vec3::Y);
        let lens = PerspectiveProjection { fov: 0.55, aspect_ratio: size.x / size.y, near: 0.12, ..default() };
        let clip = lens.get_clip_from_view() * cam.to_matrix().inverse();
        world.spawn((
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
            cam,
            Projection::Perspective(lens),
        ));
        let root = world.spawn((GodHand, Transform::default(), Visibility::Hidden)).id();
        let uv = Vec2::new(0.67, 0.68);
        world.insert_resource(graphics_capture::ReviewPointer(uv));
        world.run_system_cached(animate).unwrap();
        let tip = clip.project_point3(world.get::<Transform>(root).unwrap().transform_point(POSE_CONTACTS[1]));
        let actual = tip.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5);
        assert!(((actual - uv) * size).length() < 0.1);
        world.resource_mut::<HandInteraction>().held = Some(id);
        world.run_system_cached(animate).unwrap();
        assert!(world.get::<Transform>(root).unwrap().transform_point(POSE_CONTACTS[3]).distance(grip) < 1e-4);
    }

    #[test]
    fn grab_eligibility_double_click_fur_rub_and_menu_cancel_behave_cleanly() {
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .food("food", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .toy("ball", Vec3f::new(4.0, 0.0, 0.0), true)
            .toy("fixed", Vec3f::new(8.0, 0.0, 0.0), false)
            .build()
            .unwrap();
        assert!(grab_intent_target(Some(target(StableVoxelRefKind::Tile, None)), Some(&world)).is_none());
        assert!(grab_intent_target(Some(target(StableVoxelRefKind::Resource, world.entity_id("fixed"))), Some(&world))
            .is_none());
        for (lbl, kind) in [
            ("walker", StableVoxelRefKind::Creature),
            ("food", StableVoxelRefKind::Resource),
            ("ball", StableVoxelRefKind::Resource),
        ] {
            let t = target(kind, world.entity_id(lbl));
            assert_eq!(grab_intent_target(Some(t), Some(&world)), Some(t));
        }
        world.begin_player_hold(world.entity_id("walker").unwrap()).unwrap();
        assert!(grab_intent_target(Some(target(StableVoxelRefKind::Resource, world.entity_id("ball"))), Some(&world))
            .is_none());

        // Double click recenter
        let tile = VoxelTileCoord::new(4, 7);
        let tile_ref = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::for_tile(16, tile),
            tile: Some(tile),
        };
        let mut last = None;
        assert!(!should_recenter_camera_on_click(Some(tile_ref), 1.0, &mut last));
        assert!(should_recenter_camera_on_click(Some(tile_ref), 1.25, &mut last));
        assert_eq!(last, None);

        // Fur rub reversal + cooldown
        let mut rub =
            FurRub::start(target(StableVoxelRefKind::Creature, Some(WorldEntityId(7))), WorldEntityId(7), 200.0, 1.0);
        assert!(!rub.advance(236.0, 1.4));
        assert!(!rub.advance(204.0, 1.6));
        assert!(rub.advance(245.0, 1.95));
        assert_eq!(rub.target.stable_id, Some(rub.id));
        assert!(!rub.advance(210.0, 2.1));

        // Empty hand menu cancel
        let mut ecs = World::new();
        ecs.insert_resource(HandInteraction {
            last_tile_click: Some((tile, 1.0)),
            placement_valid: Some(false),
            ..default()
        });
        cancel_for_menu(&mut ecs);
        assert!(
            ecs.resource::<HandInteraction>().last_tile_click.is_none()
                && ecs.resource::<HandInteraction>().placement_valid.is_none()
        );
    }

    #[test]
    fn world_grab_move_slide_and_drop_recompute_care_display_without_drift() {
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .food("food", Vec3f::ZERO, 0.5)
            .obstacle("rock", Vec3f::new(4.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let id = world.entity_id("food").unwrap();
        world.begin_player_hold(id).unwrap();
        let cur = world.entity(id).unwrap().position;
        let desired = Vec3f::new(4.0, 0.0, 0.0);
        let accepted = slide_player_hold(desired, Some(cur), false, |p| world.move_player_hold(p).is_ok()).unwrap();
        assert!(accepted != desired && accepted.x < desired.x);
        assert_eq!(world.release_player_hold().unwrap(), Some(id));
        assert_eq!(world.entity(id).unwrap().position, accepted);

        let mut app = App::new();
        app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap())
            .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 1.0))
            .insert_resource(Assets::<Mesh>::default())
            .insert_resource(Assets::<StandardMaterial>::default())
            .add_systems(Update, live_food_projection::sync_care_objects);
        app.update();
        let obj = world.entity(id).unwrap();
        let center = live_food_projection::care_object_center(
            obj,
            false,
            app.world().resource::<creature_grounding::RenderedTerrainSurface>(),
        );
        let displayed = app
            .world_mut()
            .query::<(&live_food_projection::LiveCareObject, &Transform)>()
            .iter(app.world())
            .find(|(m, _)| m.0 == id)
            .unwrap()
            .1
            .translation;
        assert_eq!(displayed, center);
    }

    #[cfg(not(feature = "qualia-village-review"))]
    #[test]
    fn default_world_keeps_stock_chime_ineligible_and_prey_setdown() {
        const CURSOR_X: f32 = f32::from_bits(0x42932d66);
        const START_X: f32 = f32::from_bits(0x4295_2847);
        const Z: f32 = f32::from_bits(0x4345_e09a);
        let terrain = alife_world::island_terrain();
        let floor = |x, z| Vec3f::new(x, terrain.surface().height(x, z).unwrap(), z);
        let mut world = alife_world::HeadlessWorld::new(17);
        world.enable_terrain_for_new_game(terrain.clone(), Vec3f::ZERO).unwrap();
        let chime = world.spawn_toy("player-activity-toy", floor(80.0, 251.5), false).unwrap();
        assert!(chime_body_pick_id(&world).is_none() && world.begin_player_hold(chime).is_err());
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
        world.enable_autonomous_critter(prey, 17, 0.040, 4.0).unwrap();
        world.begin_player_hold(prey).unwrap();
        let cursor = floor(CURSOR_X, Z);
        let held_pos = world.entity(prey).unwrap().position;
        assert!(slide_player_hold(cursor, Some(held_pos), true, |c| world.move_player_hold(c).is_ok()).is_some());
        let scoped = terrain_prey_hold(Some(prey), &world);
        assert!(scoped.is_none() && allows_prey_pointer_setdown(scoped, None, true, Some(cursor)));
        assert_eq!(world.release_player_hold().unwrap(), Some(prey));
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
        for _ in 0..8_000 {
            world.try_advance_tick().unwrap();
            if ripe_garden_tile(Some(tile_ref), Some(&world)).is_some() {
                break;
            }
        }
        assert_eq!(ripe_garden_tile(Some(tile_ref), Some(&world)), Some(tile));
    }

    #[test]
    fn invalid_native_drop_recovers_on_valid_ground_without_teleport_or_hold_loss() {
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .food("food", Vec3f::ZERO, 0.5)
            .obstacle("rock", Vec3f::new(4.0, 0.0, 0.0), 0.8)
            .build()
            .unwrap();
        let id = world.entity_id("food").unwrap();
        world.begin_player_hold(id).unwrap();
        let valid_start = Vec3f::new(1.0, 0.0, 0.0);
        assert!(world.move_player_hold(valid_start).is_ok());

        // Drag onto obstacle -> invalid placement, world hold stays at valid_start.
        let blocked = Vec3f::new(4.0, 0.0, 0.0);
        assert!(world.move_player_hold(blocked).is_err());
        let mut placement_valid = Some(false);
        let mut awaiting_valid_drop = false;

        // LMB up over invalid placement defers release and enters recovery tracking.
        assert_eq!(
            native_drop_decision(true, true, false, placement_valid, &mut awaiting_valid_drop, false),
            NativeDropDecision::DeferAndTrack
        );
        assert!(awaiting_valid_drop);
        assert_eq!(world.player_held_object(), Some(id));
        assert_eq!(world.entity(id).unwrap().position, Vec3f::new(1.0, 0.0, 1.3));

        // While LMB stays up, moving cursor back to valid ground updates hold & ring
        // without prematurely dropping on the first edge pixel.
        let valid_dest = Vec3f::new(2.0, 0.0, 0.0);
        assert!(world.move_player_hold(valid_dest).is_ok());
        placement_valid = Some(true);
        assert_eq!(
            native_drop_decision(true, true, false, placement_valid, &mut awaiting_valid_drop, false),
            NativeDropDecision::DeferAndTrack
        );
        assert_eq!(world.player_held_object(), Some(id));

        // Clicking LMB on valid ground proceeds and releases at valid_dest.
        assert_eq!(
            native_drop_decision(true, true, false, placement_valid, &mut awaiting_valid_drop, true),
            NativeDropDecision::Proceed
        );
        assert!(!awaiting_valid_drop);
        assert_eq!(world.release_player_hold().unwrap(), Some(id));
        assert_eq!(world.entity(id).unwrap().position, valid_dest);

        // Escape / focus loss (natural_drop = false) cancels recovery cleanly without stall.
        awaiting_valid_drop = true;
        assert_eq!(
            native_drop_decision(true, false, false, Some(false), &mut awaiting_valid_drop, false),
            NativeDropDecision::Proceed
        );
        assert!(!awaiting_valid_drop);
    }
}
