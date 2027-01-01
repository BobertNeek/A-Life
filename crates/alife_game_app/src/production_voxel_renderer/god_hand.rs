//! God hand presentation and pointer translation. Physical carrying stays in world.
use super::*;
use crate::production_voxel_renderer::ui_kit::set_vis_if_changed;
use bevy::{
    gltf::{Gltf, GltfLoaderSettings},
    prelude::*,
    window::CursorOptions,
    world_serialization::WorldInstanceReady,
};

pub(super) mod picking;
mod rig;
pub(super) use rig::{inspect_skeleton, HandPlayer};

const PATH: &str = "hand/wizard-god-hand.glb";
const POSE_CONTACTS: [Vec3; 5] = [
    Vec3::new(0.429072, 2.320183, 0.345747),
    Vec3::new(0.447459, 2.356355, 0.230186),
    Vec3::new(0.412, 1.386, 0.716),
    Vec3::new(0.477, 1.354, 0.775),
    Vec3::new(0.439802, 2.342351, 0.279382),
];
const RUB_REVERSAL_PX: f32 = 24.0;
const RUB_PET_COOLDOWN_SECS: f64 = 0.85;
const STROKE_SECONDS: f64 = 0.42;
const REOPENED_CHIME_COMMIT_REVIEW: bool = super::QUALIA_VILLAGE_REVIEW;
const HOLD_SLIDE_RADII: [f32; 4] = [0.45, 0.9, 1.5, 2.2];

fn vec3f(p: Vec3) -> Vec3f {
    Vec3f::new(p.x, p.y, p.z)
}

fn hand_extent(extent: f32) -> f32 {
    const NEAR: f32 = camera_navigation::FIELD_HEIGHT;
    if extent <= NEAR {
        extent
    } else {
        (NEAR * extent).sqrt().max(0.2 * extent)
    }
}

fn pointer_scale(extent: f32) -> f32 {
    (hand_extent(extent) / 24.0).clamp(0.1, 70.0)
}

fn grip_view(azimuth: f32, elevation: f32, slant: f32) -> Quat {
    let ((a, b), (c, d), (e, f)) =
        (azimuth.to_radians().sin_cos(), elevation.to_radians().sin_cos(), slant.to_radians().sin_cos());
    let eye = Vec3::new(b * d, a * d, -c);
    let right = Vec3::new(0., e, -f).cross(eye).normalize();
    Quat::from_mat3(&Mat3::from_cols(right, eye.cross(right), eye)).inverse()
}

fn anchored_pose(camera_rotation: Quat, anchor: Vec3, scale: f32, state: usize) -> Transform {
    let down = (camera_rotation * Vec3::Z).y.clamp(0., 1.);
    let pitch = down.asin().to_degrees();
    let rotation = if matches!(state, 2 | 3) {
        camera_rotation * grip_view(-17., (pitch - 28.).max(28.), (23. + pitch * 0.9).min(34.))
    } else {
        let right = camera_rotation * Vec3::X;
        let heading = (-right.z).atan2(right.x);
        let dip: f32 = if state == 1 { 8. } else { 5. };
        let top = ((down - 0.6) / 0.36).clamp(0., 1.);
        let roll = ((pitch - 39.) * 0.85).clamp(-17., 23.).to_radians();
        let tip = ((32. - pitch).max(0.) * 0.71).to_radians();
        Quat::from_rotation_y(heading)
            * Quat::from_rotation_x(tip)
            * Quat::from_rotation_y((48. - 11. * top).to_radians())
            * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2 - dip.to_radians())
            * Quat::from_rotation_y(std::f32::consts::PI + roll)
    };
    Transform { translation: anchor - rotation * (POSE_CONTACTS[state] * scale), rotation, scale: Vec3::splat(scale) }
}

fn pose_transform(camera_rotation: Quat, contact: Vec3, extent: f32, state: usize) -> Transform {
    let lift = if matches!(state, 2 | 3) { 0.0 } else { hand_extent(extent) * 0.012 };
    anchored_pose(camera_rotation, contact + Vec3::Y * lift, pointer_scale(extent), state)
}

pub(super) fn hover_ray(camera: &Transform, fov: f32, size: Vec2, uv: Vec2) -> Vec3 {
    let screen = (uv - Vec2::splat(0.5)) * Vec2::new(size.x / size.y, -1.0);
    camera.rotation * (screen * (2.0 * (0.5 * fov).tan())).extend(-1.0)
}

fn body_hover_depth(camera: &Transform, lens: &PerspectiveProjection, contact: Vec3, creature: bool) -> f32 {
    let depth = (contact - camera.translation).dot(*camera.forward());
    (depth - (if creature { 0.82f32 } else { 0.45 }).min(depth * 0.5)).max(2.0 * lens.near)
}

fn ground_under_pointer(eye: Vec3, ray: Vec3, terrain: &alife_world::WorldTerrain) -> Option<Vec3> {
    let hit = terrain.surface().ray_hit(vec3f(eye), vec3f(ray.normalize()), 10_000.0)?;
    Some(Vec3::new(hit.x, hit.y, hit.z))
}

#[allow(clippy::too_many_arguments)]
fn ortho_aim(camera: &Transform, uv: Vec2, extent: f32, aspect: f32, ground: Vec3, scale: f32, lift: f32) -> Vec3 {
    let plane =
        camera.translation + camera.rotation * Vec3::new((uv.x - 0.5) * extent * aspect, (0.5 - uv.y) * extent, 0.);
    let ray = *camera.forward();
    plane + ray * (ground - plane).dot(ray) - ray * ((lift + 0.20 * scale + 0.07) / (-ray.y).max(0.16))
}

fn clear_ground(
    pose: &mut Transform,
    state: usize,
    ground: Vec3,
    rig: Option<&HandPlayer>,
    height: impl Fn(Vec3) -> Option<f32>,
) {
    let (scale, anchor) = (pose.scale.x, POSE_CONTACTS[state]);
    let mut lift = ground.y + 0.20 * scale - pose.transform_point(anchor).y;
    let mut support = |local: Vec3, radius: f32| {
        let p = pose.transform_point(local);
        if let Some(y) = height(p) {
            lift = lift.max(y + radius * scale - p.y);
        }
    };
    for x in [-0.35, 0., 0.35] {
        support(Vec3::new(x, 0., 0.08), 0.31 - 0.43 * x.abs());
        support(Vec3::new(x, 0.96, 0.), 0.21);
    }
    if let Some(rig) = rig {
        for tip in rig.pads_from_anchor() {
            support(anchor + tip, 0.108);
        }
    } else {
        for p in [Vec3::new(-0.20, 2.08, 0.71), Vec3::new(0.06, 2.28, 0.62), Vec3::new(0.91, 1.29, 0.45)] {
            support(p, 0.11);
        }
    }
    pose.translation.y += (lift + 0.07).max(0.);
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
    started: bool,
    last_pet_at: f64,
}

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
            started: false,
            last_pet_at: now,
        }
    }
    fn advance(&mut self, cursor_x: f32, now: f64) -> bool {
        if !cursor_x.is_finite() {
            return false;
        }
        let dx = cursor_x - self.last_x;
        self.visual_offset = ((cursor_x - self.anchor_x) / 140.0).clamp(-0.24, 0.24);
        self.started |= (cursor_x - self.anchor_x).abs() >= 5.;
        if dx.abs() < 1.5 {
            return false;
        }
        self.last_x = cursor_x;
        let sign = if dx > 0.0 { 1 } else { -1 };
        if self.direction == 0 || sign == self.direction {
            self.direction = sign;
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

#[derive(Default, Clone, Copy)]
enum CarryGesture {
    #[default]
    Left,
    Right(Vec2),
    Pinned,
    Suspended(Option<Vec2>),
}

impl CarryGesture {
    fn needs_final_aim(self, mouse: &ButtonInput<MouseButton>) -> bool {
        match self {
            Self::Left => mouse.just_released(MouseButton::Left),
            Self::Right(_) | Self::Pinned | Self::Suspended(_) => true,
        }
    }
    fn released(&mut self, mouse: &ButtonInput<MouseButton>, cursor: Option<Vec2>) -> bool {
        match *self {
            Self::Left => !mouse.pressed(MouseButton::Left),
            Self::Right(origin) => {
                if mouse.pressed(MouseButton::Right) {
                    false
                } else if cursor.is_some_and(|p| p.distance_squared(origin) < 25.) {
                    *self = Self::Pinned;
                    false
                } else {
                    true
                }
            }
            Self::Pinned => mouse.any_just_pressed([MouseButton::Left, MouseButton::Right]),
            Self::Suspended(origin) => {
                let click = mouse.any_just_pressed([MouseButton::Left, MouseButton::Right]);
                if click || origin.zip(cursor).is_some_and(|(p, q)| p.distance_squared(q) >= 25.) {
                    *self = Self::Pinned;
                } else if origin.is_none() {
                    *self = Self::Suspended(cursor);
                }
                click
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RestoredHold {
    id: WorldEntityId,
    saved_ground: Vec3,
    gameplay_cursor: Option<Vec2>,
    entered_gameplay: bool,
}

#[derive(Resource, Default)]
pub(super) struct HandInteraction {
    pub ground: Option<Vec3>,
    pub(super) right_claimed: bool,
    press_cursor: Option<Vec2>,
    pub(super) right_press: Option<RightPress>,
    ground_drag: Option<GroundDrag>,
    ground_hover: bool,
    station_front: Option<Vec3>,
    pending_pluck: Option<(VoxelTileCoord, f64)>,
    pub held: Option<WorldEntityId>,
    pub leading: Option<WorldEntityId>,
    pub(super) grip_radius: f32,
    round_carry: bool,
    #[cfg(feature = "production-voxel-frontend")]
    pub(super) carrying_clay: bool,
    #[cfg(feature = "production-voxel-frontend")]
    station_hint: Option<&'static str>,
    carry: CarryGesture,
    lifted_from: Option<(Vec2, Vec3)>,
    pickup: Option<(alife_world::PhysicalTrackingKey, Vec2)>,
    lead_origin: Option<Vec2>,
    pub placement_valid: Option<bool>,
    awaiting_valid_drop: bool,
    flick: Option<(Vec2, f64)>,
    direct_prey_aim: Option<DirectPreyAim>,
    release_until: f64,
    stroke: Option<(WorldEntityId, f64)>,
    rub: Option<FurRub>,
    purr_cue: Option<Vec3>,
    pub position: Option<Vec3>,
    last_tile_click: Option<(VoxelTileCoord, f64)>,
    resume_follow_after_drop: bool,
    reopened_chime: Option<ReopenedChimeGrip>,
    restored_hold: Option<RestoredHold>,
    pending_menu_cancel: bool,
    focus_interrupted: bool,
}

impl HandInteraction {
    pub(super) fn dragging_item(&self) -> bool {
        if !matches!(self.carry, CarryGesture::Left)
            || self.focus_interrupted
            || self.awaiting_valid_drop
            || self.pending_menu_cancel
        {
            return false;
        }
        self.held.is_some()
    }
    fn take_flick(&mut self, mouse: &ButtonInput<MouseButton>, now: f64) -> Option<Vec2> {
        if !self.dragging_item() || !mouse.just_released(MouseButton::Left) {
            return None;
        }
        self.flick.take().filter(|(_, at)| now - at < 0.105).map(|(delta, _)| delta)
    }
    fn can_point_at_station(&self, now: f64) -> bool {
        self.held.is_none()
            && self.leading.is_none()
            && self.ground_drag.is_none()
            && self.pending_pluck.is_none()
            && self.rub.is_none()
            && self.stroke.is_none()
            && now >= self.release_until
    }
    pub(super) fn carry_hint(&self) -> Option<&'static str> {
        self.held?;
        #[cfg(feature = "production-voxel-frontend")]
        if self.carrying_clay {
            return Some(self.station_hint.unwrap_or(
                "Drop on the pottery wheel or Studio to edit, the Kiln to load, or clear ground to place.",
            ));
        }
        Some(if self.placement_valid == Some(false) {
            "No room here. Move to clear ground to set down."
        } else if self.awaiting_valid_drop || matches!(self.carry, CarryGesture::Pinned | CarryGesture::Suspended(_)) {
            "Click clear ground to set down."
        } else {
            "Release over clear ground to set down."
        })
    }
    fn end_lead(&mut self, now: f64) {
        self.leading = None;
        self.lead_origin = None;
        self.release_until = now + 0.18;
    }
    pub(super) fn lead_ground(&self, cursor: Option<Vec2>) -> Option<Vec3> {
        self.leading?;
        let (origin, cursor) = self.lead_origin.zip(cursor)?;
        self.ground.filter(|_| origin.distance_squared(cursor) >= 9.)
    }
    fn carry_ground(&mut self, cursor: Option<Vec2>) -> Option<Vec3> {
        if let Some(restored) = self.restored_hold {
            if self.held == Some(restored.id) {
                return Some(restored.saved_ground);
            }
            self.restored_hold = None;
        }
        if self.held.is_none() || self.lifted_from.zip(cursor).is_some_and(|((at, _), p)| at.distance_squared(p) >= 25.)
        {
            self.lifted_from = None;
        }
        cursor.and(self.lifted_from.map(|(_, p)| p).or(self.ground))
    }
    fn remember_pickup(&mut self, item: &alife_world::WorldObject) {
        if item.kind == WorldObjectKind::Food {
            self.pickup.get_or_insert_with(|| (item.tracking_key, Vec2::new(item.position.x, item.position.z)));
        }
    }
    fn deliberate_drop(&self, mouse: &ButtonInput<MouseButton>, natural: bool) -> bool {
        natural
            && self.placement_valid == Some(true)
            && !self.pending_menu_cancel
            && match self.carry {
                CarryGesture::Left => mouse.just_released(MouseButton::Left),
                CarryGesture::Right(_) => mouse.just_released(MouseButton::Right),
                CarryGesture::Pinned | CarryGesture::Suspended(_) => {
                    mouse.any_just_pressed([MouseButton::Left, MouseButton::Right])
                }
            }
    }
    fn is_unentered_restored_hold(&self, id: WorldEntityId) -> bool {
        self.held == Some(id) && self.restored_hold.is_some_and(|r| r.id == id && !r.entered_gameplay)
    }
    pub(super) fn stored(&mut self) {
        clear_hold_state(self);
        self.pending_menu_cancel = false;
        self.focus_interrupted = false;
    }
    pub(super) fn pin(&mut self, id: WorldEntityId) {
        self.stored();
        self.held = Some(id);
        self.ground_drag = None;
        self.pending_pluck = None;
        self.carry = CarryGesture::Pinned;
    }
    pub(super) fn begin_ground_drag(&mut self, target: StableVoxelObjectRef, cursor: Vec2) -> bool {
        {
            self.press_cursor = target.stable_id.map(|_| cursor);
        }
        self.ground_drag = None;
        let Some(point) = self.ground else { return false };
        if self.held.is_some()
            || self.leading.is_some()
            || target.kind != StableVoxelRefKind::Tile
            || target.stable_id.is_some()
        {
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
    pub(super) fn stroke_target(&self) -> Option<WorldEntityId> {
        match self.rub {
            Some(rub) => rub.started.then_some(rub.id),
            None => self.stroke.map(|(id, _)| id),
        }
    }
    pub(super) fn take_purr_cue(&mut self) -> Option<Vec3> {
        self.purr_cue.take()
    }
}

fn stroke_offset(start: f64, now: f64, camera: Quat, extent: f32) -> Vec3 {
    let phase = (now - start) / STROKE_SECONDS;
    if !(0.0..1.0).contains(&phase) {
        return Vec3::ZERO;
    }
    let (arc, sweep) = ((std::f32::consts::PI * phase as f32).sin(), (std::f32::consts::TAU * phase as f32).sin());
    pointer_scale(extent) * arc * (camera * Vec3::X * sweep * 0.22 - Vec3::Y * 0.045)
}

#[derive(Component)]
pub(super) struct GodHand;
#[derive(Component)]
struct HandSource(Handle<Gltf>);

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

fn ripe_garden_tile(
    hovered: Option<StableVoxelObjectRef>,
    world: Option<&alife_world::HeadlessWorld>,
) -> Option<VoxelTileCoord> {
    let world = world.filter(|w| w.player_held_object().is_none())?;
    let tile = hovered.filter(|s| s.kind == StableVoxelRefKind::Tile).and_then(|s| s.tile)?;
    world.ecology().orchard_beds.iter().find_map(|b| {
        (b.tile == tile && b.stage(world.tick()) == alife_world::orchard::OrchardStage::Ripe).then_some(tile)
    })
}

struct ReopenedChimeGrip {
    press: Vec2,
    moved: bool,
    direct: Option<(WorldEntityId, Vec3f, Vec3f)>,
}
enum ReopenedChimeEnd<R> {
    Stock,
    Retained,
    Native(R),
}

fn live_reopened_chime_pose(world: &alife_world::HeadlessWorld) -> Option<(WorldEntityId, Vec3f)> {
    if world.terrain().is_none() || !world.player_holds_original_chime() {
        return None;
    }
    let id = world.player_held_object()?;
    Some((id, world.entity(id)?.position))
}

#[allow(clippy::too_many_arguments)]
fn end_reopened_chime_pointer<R>(
    hand: &mut HandInteraction,
    live: Option<(WorldEntityId, Vec3f)>,
    focused: bool,
    escaped: bool,
    fresh_left_up: bool,
    cursor: Option<Vec2>,
    ground: Option<Vec3f>,
    release_exact: impl FnOnce() -> R,
) -> ReopenedChimeEnd<R> {
    if !REOPENED_CHIME_COMMIT_REVIEW {
        return ReopenedChimeEnd::Stock;
    }
    let Some(grip) = hand.reopened_chime.as_ref() else { return ReopenedChimeEnd::Stock };
    let fits = focused
        && !escaped
        && fresh_left_up
        && cursor.is_some_and(Vec2::is_finite)
        && grip.moved
        && grip.direct.is_some_and(|(id, aim, raised)| {
            hand.held == Some(id) && live == Some((id, raised)) && ground == Some(aim)
        });
    if fits {
        return ReopenedChimeEnd::Native(release_exact());
    }
    reset_chime_hand(hand);
    hand.last_tile_click = None;
    ReopenedChimeEnd::Retained
}

fn keep_reopened_chime_on_menu(hand: &mut HandInteraction) -> bool {
    if !REOPENED_CHIME_COMMIT_REVIEW || hand.reopened_chime.is_none() {
        return false;
    }
    reset_chime_hand(hand);
    hand.last_tile_click = None;
    true
}

pub(super) fn chime_body_pick_id(world: &alife_world::HeadlessWorld) -> Option<WorldEntityId> {
    if world.player_holds_original_chime() {
        return world.player_held_object();
    }
    world.entity_id("player-activity-toy").filter(|&id| {
        world.entity(id).is_some_and(|o| o.kind == WorldObjectKind::ActivityToy) && world.can_begin_player_hold(id)
    })
}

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
    let (Some(id), Some(press)) = (world.player_held_object(), cursor.filter(|p| p.is_finite())) else { return false };
    if !hovered.is_some_and(|h| h.kind == StableVoxelRefKind::Resource && h.stable_id == Some(id)) {
        return false;
    }
    hand.held = Some(id);
    hand.stroke = None;
    hand.resume_follow_after_drop = false;
    hand.reopened_chime = Some(ReopenedChimeGrip { press, moved: false, direct: None });
    true
}

fn allows_held_motion(hand: &mut HandInteraction, cursor: Option<Vec2>) -> bool {
    let Some(grip) = hand.reopened_chime.as_mut() else { return true };
    let Some(cursor) = cursor.filter(|p| p.is_finite()) else { return false };
    grip.moved |= cursor.distance_squared(grip.press) >= 16.0;
    grip.moved
}

fn may_release_hand(local_id: Option<WorldEntityId>, world: &alife_world::HeadlessWorld) -> bool {
    let held = world.player_held_object();
    held.is_some() && (!world.player_holds_original_chime() || local_id == held)
}

fn clear_transient_gestures(hand: &mut HandInteraction) {
    hand.ground_drag = None;
    hand.stroke = None;
    hand.last_tile_click = None;
    hand.pending_pluck = None;
    hand.rub = None;
    {
        hand.focus_interrupted = false;
        hand.press_cursor = None;
        hand.right_press = None;
        hand.flick = None;
        hand.direct_prey_aim = None;
    }
}

fn clear_hold_state(hand: &mut HandInteraction) {
    #[cfg(feature = "production-voxel-frontend")]
    {
        hand.carrying_clay = false;
        hand.station_hint = None;
    }
    hand.held = None;
    hand.resume_follow_after_drop = false;
    hand.placement_valid = None;
    hand.awaiting_valid_drop = false;
    {
        hand.lifted_from = None;
        hand.pickup = None;
        hand.carry = CarryGesture::Left;
        hand.flick = None;
        hand.direct_prey_aim = None;
        hand.reopened_chime = None;
        hand.restored_hold = None;
    }
}

fn saved_hold_ground(world: &alife_world::HeadlessWorld, id: WorldEntityId) -> Option<Vec3> {
    let pos = world.entity(id)?.position;
    if let Some(terrain) = world.terrain() {
        let y = if terrain.walkable(pos.x, pos.z) {
            terrain.surface().height(pos.x, pos.z).unwrap_or(pos.y - 1.3)
        } else {
            pos.y - 1.3
        };
        Some(Vec3::new(pos.x, y, pos.z))
    } else {
        Some(Vec3::new(pos.x, pos.y, 0.0))
    }
}

fn adopt_restored_hold(hand: &mut HandInteraction, world: &alife_world::HeadlessWorld) -> bool {
    if hand.held.is_some() || world.player_holds_original_chime() {
        return false;
    }
    let Some(id) = world.player_held_object() else { return false };
    let Some(saved_ground) = saved_hold_ground(world, id) else { return false };
    hand.pin(id);
    hand.restored_hold = Some(RestoredHold { id, saved_ground, gameplay_cursor: None, entered_gameplay: false });
    true
}

fn sync_hand_hold_from_world(hand: &mut HandInteraction, world: &alife_world::HeadlessWorld) {
    clear_transient_gestures(hand);
    hand.pending_menu_cancel = false;
    if world.led_creature().is_none() {
        hand.leading = None;
        hand.lead_origin = None;
    }
    if world.player_holds_original_chime() {
        reset_chime_hand(hand);
        return;
    }
    if hand.reopened_chime.is_some() {
        reset_chime_hand(hand);
    }
    clear_hold_state(hand);
    adopt_restored_hold(hand, world);
}

fn advance_restored_hold(hand: &mut HandInteraction, focused: bool, cursor: Option<Vec2>) {
    let Some(restored) = hand.restored_hold.as_mut() else { return };
    if hand.held != Some(restored.id) {
        hand.restored_hold = None;
        return;
    }
    if !focused {
        return;
    }
    restored.entered_gameplay = true;
    let Some(cursor) = cursor.filter(|p| p.is_finite()) else { return };
    match restored.gameplay_cursor {
        None => restored.gameplay_cursor = Some(cursor),
        Some(origin) if origin.distance_squared(cursor) >= 25.0 => hand.restored_hold = None,
        Some(_) => {}
    }
}

fn live_gpu_runtime_temporarily_absent(world: &World) -> bool {
    world.get_non_send::<BrainRuntime>().is_none()
        && world.get_resource::<BrainAuthority>().is_some_and(|a| a.telemetry.authoritative)
}

trait HandRuntimePort {
    fn world(&self) -> &alife_world::HeadlessWorld;
    fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool;
    fn stop_leading(&mut self);
}
impl HandRuntimePort for crate::GpuLiveBrainRuntime {
    fn world(&self) -> &alife_world::HeadlessWorld {
        Self::world(self)
    }
    fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool {
        Self::lead_by_hand(self, id, target)
    }
    fn stop_leading(&mut self) {
        Self::stop_leading(self);
    }
}
#[cfg(test)]
impl HandRuntimePort for alife_world::HeadlessWorld {
    fn world(&self) -> &alife_world::HeadlessWorld {
        self
    }
    fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool {
        Self::lead_by_hand(self, id, target)
    }
    fn stop_leading(&mut self) {
        Self::stop_leading(self);
    }
}

fn cancel_for_menu_with_port(hand: &mut HandInteraction, runtime: &mut impl HandRuntimePort) {
    clear_transient_gestures(hand);
    hand.pending_menu_cancel = false;
    runtime.stop_leading();
    hand.leading = None;
    hand.lead_origin = None;
    if keep_reopened_chime_on_menu(hand) {
        return;
    }
    let world = runtime.world();
    if hand.held != world.player_held_object() {
        sync_hand_hold_from_world(hand, world);
    }
    if hand.held.is_some() {
        hand.carry = CarryGesture::Pinned;
    }
}

pub(super) fn interrupt_pointer_on_exit(
    mut events: MessageReader<bevy::window::WindowEvent>,
    mut mouse: Option<ResMut<ButtonInput<MouseButton>>>,
    windows: Query<Entity, With<PrimaryWindow>>,
    mut hand: ResMut<HandInteraction>,
    time: Res<Time<bevy::time::Real>>,
) {
    use bevy::window::WindowEvent;
    if let Ok(window) = windows.single() {
        for event in events.read() {
            match event {
                WindowEvent::WindowFocused(e) if e.window == window && !e.focused => {
                    let captured = if hand.leading.is_some() {
                        Some(MouseButton::Right)
                    } else if hand.held.is_some() {
                        match hand.carry {
                            CarryGesture::Right(_) => Some(MouseButton::Right),
                            CarryGesture::Left => Some(MouseButton::Left),
                            _ => None,
                        }
                    } else if hand.pending_pluck.is_some() {
                        Some(MouseButton::Left)
                    } else {
                        None
                    };
                    if let (Some(button), Some(mouse)) = (captured, mouse.as_deref_mut()) {
                        mouse.reset(button);
                    }
                    let interrupted = hand.focus_interrupted || hand.held.is_some() || hand.pending_pluck.is_some();
                    clear_transient_gestures(&mut hand);
                    hand.focus_interrupted = interrupted;
                }
                WindowEvent::CursorLeft(e) if e.window == window => {}
                _ => continue,
            }
            if hand.leading.is_some() {
                hand.end_lead(time.elapsed_secs_f64());
            }
        }
    }
    events.clear();
}

fn suspend_interrupted_hand(
    hand: &mut HandInteraction,
    world: &alife_world::HeadlessWorld,
    focused: bool,
    cursor: Option<Vec2>,
) -> bool {
    if focused && !hand.focus_interrupted {
        return false;
    }
    if world.player_holds_original_chime() || terrain_prey_hold(hand.held, world).is_some() {
        hand.focus_interrupted = false;
        return false;
    }
    clear_transient_gestures(hand);
    let Some(id) = hand.held else { return true };
    if world.player_held_object() != Some(id) {
        clear_hold_state(hand);
        return true;
    }
    hand.focus_interrupted = !focused;
    if let Some(restored) = hand.restored_hold.as_mut() {
        restored.gameplay_cursor = None;
        advance_restored_hold(hand, focused, cursor);
    } else {
        hand.carry = CarryGesture::Suspended(cursor.filter(|_| focused));
        hand.lifted_from = None;
        hand.placement_valid = None;
    }
    true
}

fn update_lead(
    hand: &mut HandInteraction,
    runtime: &mut impl HandRuntimePort,
    mouse: &ButtonInput<MouseButton>,
    cursor: Option<Vec2>,
    now: f64,
) -> Option<String> {
    let id = hand.leading?;
    let active = runtime.world().led_creature() == Some(id) && cursor.is_some() && !mouse.pressed(MouseButton::Left);
    if active && mouse.pressed(MouseButton::Right) {
        let aim = hand.lead_ground(cursor).map(vec3f).or_else(|| runtime.world().entity(id).map(|o| o.position));
        if aim.is_some_and(|p| runtime.lead_by_hand(id, p)) {
            return None;
        }
    }
    runtime.stop_leading();
    hand.end_lead(now);
    (active && mouse.just_released(MouseButton::Right) && !mouse.pressed(MouseButton::Right))
        .then(|| runtime.world().entity(id).map(|body| format!("You let go of {}.", body.label)))
        .flatten()
}

fn reset_chime_hand(hand: &mut HandInteraction) {
    hand.reopened_chime = None;
    hand.restored_hold = None;
    hand.pending_menu_cancel = false;
    hand.held = None;
    hand.placement_valid = None;
    hand.awaiting_valid_drop = false;
    hand.resume_follow_after_drop = false;
}

fn recover_denied_release(hand: &mut HandInteraction, world: &alife_world::HeadlessWorld) {
    if hand.reopened_chime.is_some() {
        reset_chime_hand(hand);
    } else if hand.held.is_some_and(|id| {
        world.player_held_object() == Some(id) && world.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Agent)
    }) {
        hand.placement_valid = Some(false);
        hand.awaiting_valid_drop = true;
    }
}

pub(super) fn clear_chime_hand_on_load(world: &mut World) {
    let _ = world.try_resource_scope(|world, mut hand: Mut<HandInteraction>| {
        if let Some(runtime) = world.get_non_send::<BrainRuntime>() {
            sync_hand_hold_from_world(&mut hand, runtime.runtime.world());
        } else if !live_gpu_runtime_temporarily_absent(world) {
            clear_transient_gestures(&mut hand);
            clear_hold_state(&mut hand);
            hand.leading = None;
            hand.lead_origin = None;
            hand.pending_menu_cancel = false;
        }
    });
}

#[derive(Component)]
pub(super) struct SelectedTint {
    original: Handle<StandardMaterial>,
    highlighted: Handle<StandardMaterial>,
}

pub(super) fn spawn(world: &mut World) {
    world.init_resource::<HandInteraction>();
    clear_chime_hand_on_load(world);
    let Some(server) = world.get_resource::<AssetServer>() else { return };
    let load = |s: &mut GltfLoaderSettings| {
        s.load_animations = false;
        s.include_source = true;
    };
    let gltf = server.load_builder().with_settings(load).load(PATH);
    let scene = server.load_builder().with_settings(load).load(GltfAssetLabel::Scene(0).from_asset(PATH));
    let mut root = world.spawn((
        Name::new("Shaper • terracotta hand"),
        GodHand,
        HandSource(gltf),
        WorldAssetRoot(scene),
        Transform::default(),
        Visibility::Hidden,
        RuntimeSceneRoot,
    ));
    root.observe(ready);
    #[cfg(feature = "production-voxel-frontend")]
    root.observe(shade_hand);
}

#[cfg(feature = "production-voxel-frontend")]
fn shade_hand(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    children: Query<&Children>,
    parts: Query<&bevy::gltf::GltfMaterialName>,
    textures: Option<Res<bevy_ferracotta::CreatureTextureLibrary>>,
    materials: Option<ResMut<Assets<bevy_ferracotta::CreatureSurfaceMaterial>>>,
) {
    use bevy_ferracotta::ferracotta_core::{CoatAppearance, SurfaceTexture};
    let (Some(lib), Some(mut materials)) = (textures, materials) else { return };
    for e in children.iter_descendants(event.entity) {
        if parts.get(e).is_ok_and(|n| matches!(&**n, "Kiln red | burnished slip" | "Body • Terracotta")) {
            let coat = CoatAppearance { surface: SurfaceTexture::Terracotta, ..default() };
            let mat = bevy_ferracotta::textures::create_surface_material(&coat, &lib, &mut materials);
            commands.entity(e).remove::<MeshMaterial3d<StandardMaterial>>().insert(MeshMaterial3d(mat));
        }
    }
}

fn ready(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    sources: Query<&HandSource>,
    children: Query<&Children>,
    gltfs: Res<Assets<Gltf>>,
    names: Query<&Name>,
) {
    for entity in children.iter_descendants(event.entity) {
        if names.get(entity).is_ok_and(|n| n.as_str() == "Ferracotta Orientation") {
            commands.entity(entity).insert(Transform::IDENTITY);
        }
        commands.entity(entity).insert((crate::terrain_lighting::player_guide_layer(), bevy::light::NotShadowReceiver));
    }
    let rig =
        sources.get(event.entity).ok().and_then(|s| gltfs.get(&s.0)).and_then(|g| g.source.as_ref()).and_then(|g| {
            HandPlayer::bind(g, |label| {
                children.iter_descendants(event.entity).find(|&e| names.get(e).is_ok_and(|n| n.as_str() == label))
            })
        });
    if let Some(rig) = rig {
        commands.entity(event.entity).insert(rig);
    } else {
        bevy::log::error!("Shaper hand could not bind the five finger chains from {PATH}");
    }
}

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
            let (dl, dx) = (toward + offset).sin_cos();
            let cand = if terrain_bound {
                Vec3f::new(desired.x + radius * dx, desired.y, desired.z + radius * dl)
            } else {
                Vec3f::new(desired.x + radius * dx, desired.y + radius * dl, desired.z)
            };
            if try_move(cand) {
                return Some(cand);
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct DirectPreyAim {
    id: WorldEntityId,
    aim: Vec3f,
    held_pose: Vec3f,
}
impl DirectPreyAim {
    fn observe(id: WorldEntityId, aim: Vec3f, offered: Option<Vec3f>, held_pose: Vec3f) -> Option<Self> {
        (offered == Some(aim)).then_some(Self { id, aim, held_pose })
    }
}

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

fn allows_prey_pointer_setdown(
    held: Option<(WorldEntityId, Vec3f)>,
    prior_direct: Option<DirectPreyAim>,
    pointer_up: bool,
    pointer_ground: Option<Vec3f>,
) -> bool {
    let Some((id, pose)) = held else { return true };
    pointer_up && prior_direct.is_some_and(|d| d.id == id && d.held_pose == pose && Some(d.aim) == pointer_ground)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeDropDecision {
    Proceed,
    DeferAndTrack,
}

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
    }
    if *awaiting_valid_drop {
        NativeDropDecision::DeferAndTrack
    } else {
        NativeDropDecision::Proceed
    }
}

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

fn refresh_frame(frame: &mut Option<ResMut<PresentationFrames>>, world: &alife_world::HeadlessWorld) {
    if let Some(frame) = frame.as_deref_mut() {
        frame.refresh_world_objects(world);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn input(
    time: Res<Time<bevy::time::Real>>,
    mouse: Res<ButtonInput<MouseButton>>,
    keyboard: Res<ButtonInput<KeyCode>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    #[cfg(feature = "production-voxel-frontend")] mut stations: picking::StationPointer,
    mut hand: ResMut<HandInteraction>,
    mut selection: ResMut<VoxelSelection>,
    mut follow: ResMut<CreatureFollow>,
    mut runtime: Option<NonSendMut<BrainRuntime>>,
    mut frame: Option<ResMut<PresentationFrames>>,
    care_ui: (Option<ResMut<PlayState>>, Option<ResMut<care_dock::State>>),
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    creatures: Query<(&CreatureVisualMarker, &Transform), Without<VoxelCamera>>,
    mut cameras: Query<&mut Transform, With<VoxelCamera>>,
) {
    let (mut ux, mut dock) = care_ui;
    let right_press = hand.right_press.take();
    let Ok(window) = windows.single() else { return };
    let now = time.elapsed_secs_f64();
    if let Some(runtime) = runtime.as_deref_mut() {
        if hand.pending_menu_cancel {
            cancel_for_menu_with_port(&mut hand, &mut runtime.runtime);
        }
        adopt_restored_hold(&mut hand, runtime.runtime.world());
        if suspend_interrupted_hand(&mut hand, runtime.runtime.world(), window.focused, window.cursor_position()) {
            return;
        }
    }
    hand.right_claimed = mouse.just_pressed(MouseButton::Right) && (hand.held.is_some() || hand.right_claimed);
    let press_cursor = hand.press_cursor.take().or_else(|| window.cursor_position());
    if !window.focused || keyboard.just_pressed(KeyCode::Escape) {
        hand.last_tile_click = None;
        hand.ground_drag = None;
    }
    if mouse.just_released(MouseButton::Left) && !mouse.pressed(MouseButton::Left) {
        if let Some(drag) = hand.ground_drag.take_if(|d| window.cursor_position().is_some_and(|p| !d.moved(p))) {
            selection.selected = Some(drag.tile);
            if should_recenter_camera_on_click(Some(drag.tile), now, &mut hand.last_tile_click) {
                follow.enabled = false;
                if let Some(terrain) = terrain.as_ref() {
                    for mut camera in &mut cameras {
                        let shift = (drag.point - island::focus_on_surface(&camera, terrain.0.surface())).with_y(0.0);
                        camera.translation += shift;
                    }
                }
            }
        }
    }
    if mouse.just_pressed(MouseButton::Left) && window.focused && hand.leading.is_none() {
        {
            hand.direct_prey_aim = None;
        }
        if hand.held.is_some() {
            hand.awaiting_valid_drop = false;
        } else {
            {
                hand.pending_pluck = selection
                    .hovered
                    .filter(|s| s.kind == StableVoxelRefKind::Tile)
                    .and_then(|s| ripe_garden_tile(Some(s), runtime.as_deref().map(|r| r.runtime.world())))
                    .map(|t| (t, now));
            }
            if let Some(s) = selection.hovered.filter(|s| s.kind == StableVoxelRefKind::Creature) {
                hand.last_tile_click = None;
                if let (Some(id), Some(p)) = (s.stable_id, press_cursor) {
                    hand.rub = Some(FurRub::start(s, id, p.x, now));
                }
                follow.target_stable_id = s.stable_id;
                follow.enabled = false;
            } else if hand.pending_pluck.is_some() {
                hand.ground_drag = None;
                selection.selected = selection.hovered;
                hand.last_tile_click = None;
            } else if hand.ground_drag.is_none() {
                hand.last_tile_click = None;
            }
        }
    }
    if let Some(runtime) = runtime.as_deref_mut() {
        let rt = &mut runtime.runtime;
        let esc = keyboard.just_pressed(KeyCode::Escape);
        if hand.stroke.is_some_and(|(_, st)| now - st >= STROKE_SECONDS) || !window.focused || esc {
            hand.stroke = None;
        }
        if !window.focused
            || esc
            || !mouse.pressed(MouseButton::Left)
            || mouse.pressed(MouseButton::Right)
            || rt.world().player_held_object().is_some()
        {
            hand.rub = None;
        }
        if mouse.just_pressed(MouseButton::Right) && hand.leading.take().is_some() {
            rt.stop_leading();
            hand.lead_origin = None;
        }
        let hand_press = window.focused
            && !esc
            && !mouse.pressed(MouseButton::Left)
            && mouse.just_pressed(MouseButton::Right)
            && rt.world().player_held_object().is_none();
        let right_press = right_press.filter(|_| hand_press);
        let item = right_press.filter(|p| !p.lift).and_then(|press| {
            let target = grab_intent_target(selection.hovered, Some(rt.world()))?;
            let id = (target.kind == StableVoxelRefKind::Resource).then_some(target.stable_id?)?;
            Some((id, press, rt.world().entity(id)?.position))
        });
        let target = right_press.and_then(|press| {
            let target = selection.hovered.filter(|s| s.kind == StableVoxelRefKind::Creature)?;
            let id = target.stable_id?;
            let body = rt.world().entity(id)?;
            if body.kind != WorldObjectKind::Agent
                || body.organism_id.is_none()
                || body.organism_id != frame.as_deref()?.current.object(id)?.organism_id
                || body.consumed
                || body.carried_by.is_some()
            {
                return None;
            }
            if press.lift {
                grab_intent_target(Some(target), Some(rt.world()))?;
            }
            Some((target, id, press, body.position))
        });
        let (mut carry_cursor, mut picked_up) = (window.cursor_position(), false);
        if let Some((id, press, pos)) = item {
            if rt.begin_player_hold(id).is_ok() {
                hand.pin(id);
                picked_up = true;
                hand.stroke = None;
                hand.lifted_from = Some((press.origin, Vec3::new(pos.x, pos.y, pos.z)));
                carry_cursor = Some(press.at);
            }
        } else if let Some((target, id, press, pos)) = target {
            hand.ground_drag = None;
            hand.stroke = None;
            hand.pending_pluck = None;
            selection.selected = Some(target);
            if press.lift {
                if rt.begin_player_hold(id).is_ok() {
                    carry_cursor = Some(press.at);
                    hand.pin(id);
                    hand.carry = CarryGesture::Right(press.origin);
                    hand.lifted_from = Some((press.origin, Vec3::new(pos.x, pos.y, pos.z)));
                    hand.resume_follow_after_drop = follow.enabled && follow.target_stable_id == Some(id);
                    follow.enabled = false;
                }
            } else if rt.lead_by_hand(id, pos) {
                follow.enabled = false;
                hand.leading = Some(id);
                hand.lead_origin = Some(press.origin);
            }
        } else if let (Some(mut rub), Some(cursor)) = (hand.rub, window.cursor_position()) {
            if rt.world().entity(rub.id).is_some_and(|o| o.kind == WorldObjectKind::Agent && !o.consumed) {
                let done = rub.advance(cursor.x, now);
                hand.rub = Some(rub);
                if done {
                    if let (Some(ux), Some(frame)) = (ux.as_deref_mut(), frame.as_deref_mut()) {
                        let outcome =
                            care_dock::dispatch(care_dock::Action::Pet, Some(rub.target), ux, Some(rt), frame);
                        if let Some(dock) = dock.as_deref_mut() {
                            dock.record_targeted(care_dock::Action::Pet, outcome, Some(rub.target), &frame.current);
                        }
                        if outcome == care_dock::Evidence::Queued {
                            if let Some(p) = rt.world().entity(rub.id).map(|o| o.position) {
                                hand.stroke = Some((rub.id, now));
                                hand.purr_cue = Some(Vec3::new(p.x, p.y, p.z));
                            }
                        }
                    }
                }
            } else {
                hand.rub = None;
            }
        }
        if hand.leading.is_some() {
            let cursor = window.cursor_position().filter(|_| window.focused && !esc);
            if let Some(message) = update_lead(&mut hand, rt, &mouse, cursor, now) {
                if settings.as_deref().is_none_or(|s| s.live_preview().gameplay.contextual_hints) {
                    if let Some(dock) = dock.as_deref_mut() {
                        dock.garden_note(message);
                    }
                }
            }
        } else if rt.world().led_creature().is_some() {
            rt.stop_leading();
        }
        if hand.held.is_some() && rt.world().player_held_object() != hand.held {
            clear_hold_state(&mut hand);
            hand.release_until = now + 0.18;
        }
        if hand.held.is_some() && follow.enabled {
            follow.enabled = false;
        }
        advance_restored_hold(&mut hand, window.focused, window.cursor_position());
        let preserve_unentered =
            !window.focused && !esc && hand.held.is_some_and(|id| hand.is_unentered_restored_hold(id));
        let cancel = (!window.focused && !preserve_unentered)
            || esc
            || (!picked_up && hand.carry.released(&mouse, carry_cursor));
        #[cfg(feature = "production-voxel-frontend")]
        {
            hand.carrying_clay = hand
                .held
                .is_some_and(|id| rt.world().island_dressing_state().is_some_and(|s| s.eggs.contains_key(&id.raw())));
            hand.station_hint = None;
            if hand.carrying_clay {
                if let Some((piece, studio)) = stations.destination(window, rt.world(), hand.ground) {
                    hand.station_hint = Some(if studio {
                        "Drop here to edit this ball in Studio."
                    } else {
                        "Drop here to load this ball in the Kiln."
                    });
                    if cancel
                        && !esc
                        && window.focused
                        && (mouse.any_just_pressed([MouseButton::Left, MouseButton::Right])
                            || mouse.any_just_released([MouseButton::Left, MouseButton::Right]))
                    {
                        let id = hand.held.unwrap();
                        if rt.dock_held_clay(id, piece) {
                            clear_hold_state(&mut hand);
                            hand.release_until = now + 0.18;
                            refresh_frame(&mut frame, rt.world());
                            stations.kiln.as_mut().unwrap().receive(piece, id);
                        } else if let Some(dock) = dock.as_deref_mut() {
                            dock.garden_note("Still holding the ball. Finish building and clear the entrance.");
                        }
                        return;
                    }
                }
            }
        }
        if !cancel {
            let clean_press =
                window.focused && mouse.just_pressed(MouseButton::Left) && mouse.pressed(MouseButton::Left) && !esc;
            adopt_reopened_chime(&mut hand, rt.world(), selection.hovered, window.cursor_position(), clean_press);
        }
        if cancel {
            let verified = (REOPENED_CHIME_COMMIT_REVIEW && hand.reopened_chime.is_some())
                .then(|| live_reopened_chime_pose(rt.world()))
                .flatten();
            let ground = hand.ground.map(vec3f);
            let reopened = end_reopened_chime_pointer(
                &mut hand,
                verified,
                window.focused,
                esc,
                mouse.just_released(MouseButton::Left),
                window.cursor_position(),
                ground,
                || rt.release_player_hold(),
            );
            if matches!(&reopened, ReopenedChimeEnd::Retained) {
                return;
            }
            if matches!(&reopened, ReopenedChimeEnd::Native(_)) || may_release_hand(hand.held, rt.world()) {
                let natural_drop = window.focused && !esc;
                let scoped_prey = terrain_prey_hold(hand.held, rt.world());
                let prior_direct = hand.direct_prey_aim.take();
                let pointer_ground = hand.carry_ground(carry_cursor).map(vec3f);
                if natural_drop
                    && !allows_prey_pointer_setdown(
                        scoped_prey,
                        prior_direct,
                        mouse.just_released(MouseButton::Left),
                        pointer_ground,
                    )
                {
                    return;
                }
                let native_island = rt.world().island_dressing_state().is_some();
                if native_island
                    && natural_drop
                    && scoped_prey.is_none()
                    && hand.carry.needs_final_aim(&mouse)
                    && !rt.world().player_holds_original_chime()
                {
                    if hand.pickup.is_none() {
                        if let Some(item) = hand.held.and_then(|id| rt.world().entity(id)) {
                            hand.remember_pickup(item);
                        }
                    }
                    hand.placement_valid = Some(pointer_ground.is_some_and(|p| rt.move_player_hold(p).is_ok()));
                }
                let decision = native_drop_decision(
                    native_island,
                    natural_drop,
                    matches!(&reopened, ReopenedChimeEnd::Native(_)),
                    hand.placement_valid,
                    &mut hand.awaiting_valid_drop,
                    mouse.any_just_pressed([MouseButton::Left, MouseButton::Right]),
                );
                if decision == NativeDropDecision::Proceed {
                    let flick = if native_island && natural_drop { hand.take_flick(&mouse, now) } else { None };
                    let release = match reopened {
                        ReopenedChimeEnd::Native(r) => r,
                        ReopenedChimeEnd::Stock => rt.release_player_hold(),
                        ReopenedChimeEnd::Retained => unreachable!(),
                    };
                    let released = match release {
                        Ok(released) => {
                            if let (Some(id), Some(flick)) = (released, flick) {
                                if rt.world().can_roll_toy(id) {
                                    let _ = rt.roll_player_toy(id, (flick * 4.0).to_array());
                                }
                            }
                            released
                        }
                        Err(error) => {
                            recover_denied_release(&mut hand, rt.world());
                            if let Some(ux) = ux.as_deref_mut() {
                                ux.last_error = Some(error.to_string());
                                ux.last_action = "Hand release failed; hold retained".into();
                            }
                            refresh_frame(&mut frame, rt.world());
                            return;
                        }
                    };
                    if native_island && hand.deliberate_drop(&mouse, natural_drop) {
                        if let (Some(id), Some((key, from)), Some(dock)) =
                            (released.filter(|&id| hand.held == Some(id)), hand.pickup, dock.as_deref_mut())
                        {
                            dock.produce_set_down(rt.world(), id, key, from);
                        }
                    }
                    let resume_follow = std::mem::take(&mut hand.resume_follow_after_drop);
                    clear_hold_state(&mut hand);
                    hand.pending_menu_cancel = false;
                    if let Some(ux) = ux.as_deref_mut() {
                        if ux.last_action == "Hand release failed; hold retained" {
                            ux.last_error = None;
                            ux.last_action = "Hand released".into();
                        }
                    }
                    if let Some(released) = released {
                        let w = rt.world();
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
                    refresh_frame(&mut frame, rt.world());
                    hand.release_until = now + 0.18;
                } else {
                    hand.restored_hold = None;
                }
            }
            hand.pending_pluck = None;
        } else if let Some((tile, started)) = hand.pending_pluck {
            let timing =
                settings.as_deref().map(|s| s.live_preview().accessibility.hold_to_grab_timing).unwrap_or_default();
            if mouse.pressed(MouseButton::Right)
                || window.cursor_position().is_none()
                || ripe_garden_tile(selection.hovered, Some(rt.world())) != Some(tile)
            {
                hand.pending_pluck = None;
            } else if hand.held.is_none() && now - started >= timing.delay_seconds(false) {
                hand.pending_pluck = None;
                if let Ok(receipt) = rt.tend_player_orchard(tile) {
                    if let alife_world::orchard::OrchardReceipt::Picked(fruit_id) = receipt {
                        if rt.begin_player_hold(fruit_id).is_ok() {
                            hand.pin(fruit_id);
                            follow.enabled = false;
                            hand.lifted_from = window.cursor_position().and_then(|p| {
                                rt.world().island_dressing_state()?;
                                let at = rt.world().entity(fruit_id)?.position;
                                Some((p, Vec3::new(at.x, at.y, at.z)))
                            });
                        }
                    }
                    if let Some(dock) = dock.as_deref_mut() {
                        orchard::show_tending(dock, rt.world(), tile, receipt);
                    }
                    refresh_frame(&mut frame, rt.world());
                } else if let Some(dock) = dock.as_deref_mut() {
                    dock.garden_note("Couldn't pick the pear. Try clearing space beside the bed.");
                }
            }
        }
        if hand.held.is_some() {
            hand.direct_prey_aim = None;
            if hand.restored_hold.is_none() && !matches!(hand.carry, CarryGesture::Suspended(_)) {
                hand.placement_valid = Some(false);
                if REOPENED_CHIME_COMMIT_REVIEW {
                    if let Some(grip) = hand.reopened_chime.as_mut() {
                        grip.direct = None;
                    }
                }
                if let Some(p) =
                    hand.carry_ground(carry_cursor).filter(|_| allows_held_motion(&mut hand, window.cursor_position()))
                {
                    let desired = vec3f(p);
                    let terrain_bound = rt.world().terrain().is_some();
                    let held = hand.held.and_then(|id| rt.world().entity(id));
                    let current = held.map(|o| o.position);
                    if rt.world().player_holds_original_chime() {
                        let raised = rt.move_player_hold(desired).ok();
                        hand.placement_valid = Some(raised.is_some());
                        if REOPENED_CHIME_COMMIT_REVIEW {
                            let direct = hand.held.zip(raised).map(|(id, r)| (id, desired, r));
                            if let Some(grip) = hand.reopened_chime.as_mut() {
                                grip.direct = direct;
                            }
                        }
                    } else if rt.world().island_dressing_state().is_some() {
                        if let Some(item) = held {
                            hand.remember_pickup(item);
                        }
                        let accepted = rt.move_player_hold(desired).is_ok();
                        hand.placement_valid = Some(accepted);
                        hand.direct_prey_aim = terrain_prey_hold(hand.held, rt.world()).and_then(|(id, pose)| {
                            DirectPreyAim::observe(id, desired, accepted.then_some(desired), pose)
                        });
                        if accepted && hand.dragging_item() {
                            if let Some(prev) = current {
                                let delta = Vec2::new(desired.x - prev.x, desired.z - prev.z);
                                if delta.length_squared() > 0.13_f32.powi(2) {
                                    hand.flick = Some((delta, now));
                                }
                            }
                        }
                    } else {
                        let offered =
                            slide_player_hold(desired, current, terrain_bound, |c| rt.move_player_hold(c).is_ok());
                        hand.direct_prey_aim = terrain_prey_hold(hand.held, rt.world())
                            .and_then(|(id, pose)| DirectPreyAim::observe(id, desired, offered, pose));
                    }
                }
                refresh_frame(&mut frame, rt.world());
            }
        }
        #[cfg(feature = "production-voxel-frontend")]
        if hand.can_point_at_station(now)
            && !mouse.any_pressed([MouseButton::Left, MouseButton::Right])
            && !mouse.any_just_released([MouseButton::Left, MouseButton::Right])
            && !dock.as_deref().is_some_and(care_dock::State::owns_ground_press)
            && !ux.as_deref().is_some_and(|s| s.pending_food_move.is_some())
            && terrain.as_ref().is_some_and(|s| island::is_v2(&s.0))
        {
            hand.station_front = frame
                .as_deref()
                .and_then(|f| stations.hover(window, rt.world(), &hand, selection.hovered, &f.current, &surface));
        }
        let world = rt.world();
        let contact = hand
            .leading
            .or(hand.held)
            .or_else(|| hand.rub.map(|r| r.id))
            .or_else(|| hand.stroke.map(|(id, _)| id))
            .or_else(|| selection.hovered.and_then(|t| t.stable_id));
        hand.ground_hover = contact.is_none();
        hand.round_carry = hand.held.and_then(|id| world.entity(id)).is_some_and(|o| o.kind == WorldObjectKind::Ball);
        hand.grip_radius = if hand.leading.is_some() {
            0.035
        } else {
            contact.and_then(|id| world.entity(id)).map_or(0., |o| o.radius)
        };
        hand.position = contact.map_or(hand.ground, |id| {
            world.entity(id).map(|obj| {
                let scale = creatures.iter().find(|(v, _)| v.stable_id == id).map_or(Vec3::ONE, |(_, tf)| tf.scale);
                object_contact_position(obj, world.terrain().is_some(), &surface, scale)
            })
        });
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(ball) = hand
            .held
            .filter(|&id| {
                world.island_care(id).is_some_and(|c| c.kind == alife_world::island_dressing::IslandCareKind::Egg)
            })
            .and_then(|id| world.entity(id))
        {
            let center = live_food_projection::care_object_center(ball, world.terrain().is_some(), &surface);
            hand.position = Some(center + Vec3::Y * live_food_projection::CLAY_OFFSET);
            hand.grip_radius = live_food_projection::CLAY_RADIUS;
            hand.round_carry = true;
        }
    }
}

type HandCameraFilter = (With<VoxelCamera>, Without<GodHand>);
type HandTransformFilter = (With<GodHand>, Without<VoxelCamera>);

#[derive(Default)]
pub(super) struct Wrist {
    cursor: Option<Vec2>,
    swing: Vec2,
    hover_lift: f32,
    pivot: Vec3,
    size: f32,
    turn: Quat,
    state: usize,
    transition: f32,
    from: Vec3,
}

impl Wrist {
    fn lift(&mut self, target: f32, dt: f32) -> f32 {
        let blend = if self.size == 0. || dt > 0.25 { 1. } else { 1. - (-16. * dt).exp() };
        self.hover_lift += (target - self.hover_lift) * blend;
        self.hover_lift
    }
    fn place(&mut self, pose: &mut Transform, state: usize, cursor: Option<Vec2>, dt: f32, time: f32, moving: bool) {
        let aim = pose.transform_point(POSE_CONTACTS[state]);
        if self.size == 0. || dt <= 0. || dt > 0.25 {
            (self.size, self.turn, self.pivot, self.from, self.transition, self.swing) =
                (pose.scale.x, pose.rotation, POSE_CONTACTS[state], POSE_CONTACTS[state], 1., Vec2::ZERO);
        } else if state != self.state {
            self.from = self.pivot;
            self.transition = 0.;
        }
        let pixels = cursor.zip(self.cursor).map_or(Vec2::ZERO, |(a, b)| a - b);
        self.cursor = cursor;
        self.state = state;
        let tilt = if moving && dt > 0. { (pixels / (dt * 1350.)).clamp_length_max(1.) } else { Vec2::ZERO };
        self.swing = self.swing.lerp(tilt, 1. - (-12. * dt).exp());
        self.transition = (self.transition + dt / blend_seconds(state)).min(1.);
        let t = self.transition;
        self.pivot = self.from.lerp(POSE_CONTACTS[state], t * t * (3. - 2. * t));
        self.size += (pose.scale.x - self.size) * (1. - (-15. * dt).exp());
        let breathe = if moving && state < 2 { 0.018 * (time * 2.45).sin() } else { 0. };
        let aim_turn = pose.rotation
            * Quat::from_euler(
                EulerRot::YXZ,
                0.11 * self.swing.x + breathe,
                0.08 * self.swing.y,
                0.13 * self.swing.x + breathe,
            );
        self.turn = self.turn.slerp(aim_turn, 1. - (-21. * dt).exp());
        pose.scale = Vec3::splat(self.size);
        pose.rotation = self.turn;
        pose.translation = aim - self.turn * (self.pivot * self.size);
    }
}

fn blend_seconds(state: usize) -> f32 {
    match state {
        2 | 3 => 0.17,
        4 => 0.19,
        _ => 0.145,
    }
}

fn food_grip_view(camera: &Transform, projection: &Projection, center: Vec3, extent: f32) -> Option<(Vec3, f32)> {
    let offset = center - camera.translation;
    let (depth, height) = (offset.dot(*camera.forward()), offset.dot(*camera.up()) / extent);
    if height <= 0.27 || depth <= 0. || !height.is_finite() {
        return None;
    }
    let excess = height - 0.27;
    let lower = (0.8 * excess).max(height - 0.33) * extent;
    let clearance = 3.5 * (excess / 0.15).min(1.);
    let aim = center - *camera.up() * lower;
    match projection {
        Projection::Perspective(lens) if depth > lens.near => {
            let scale = 1. - clearance.min((depth - lens.near) * 0.5) / depth;
            Some((camera.translation.lerp(aim, scale), scale))
        }
        Projection::Orthographic(lens) if depth > lens.near => {
            Some((aim - *camera.forward() * clearance.min((depth - lens.near) * 0.5), 1.))
        }
        _ => None,
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct HandParts<'w, 's> {
    transforms: Query<'w, 's, &'static mut Transform, (Without<GodHand>, Without<VoxelCamera>)>,
    food: Query<'w, 's, (Entity, &'static ChildOf, &'static live_food_projection::FoodArt)>,
    last_food: Local<'s, Option<Entity>>,
}

impl HandParts<'_, '_> {
    fn restore_food(&mut self) {
        let Some(entity) = self.last_food.take() else { return };
        if let (Ok((_, _, model)), Ok(mut pose)) = (self.food.get(entity), self.transforms.get_mut(entity)) {
            pose.set_if_neq(model.local);
        }
    }
    fn show_food(&mut self, id: WorldEntityId, aim: Vec3, scale: f32) -> Option<()> {
        let (entity, parent, model) = self.food.iter().find(|(_, _, m)| m.id == id)?;
        let root = self.transforms.get(parent.parent()).ok()?.compute_affine();
        let mut pose = self.transforms.get_mut(entity).ok()?;
        pose.translation = root.inverse().transform_point3(aim) + model.local.translation * scale;
        pose.scale = model.local.scale * scale;
        *self.last_food = Some(entity);
        Some(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn animate(
    #[cfg(feature = "production-voxel-frontend")] tray: Option<Res<super::shaper::Tray>>,
    #[cfg(feature = "production-voxel-frontend")] workshop: Option<Res<hearthling::ferracotta::kiln::Kiln>>,
    time: Res<Time<bevy::time::Real>>,
    review: Option<Res<graphics_capture::ReviewPointer>>,
    menu: Option<Res<menu::MenuState>>,
    dock: Option<Res<care_dock::State>>,
    mut hand: ResMut<HandInteraction>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    selection: Res<VoxelSelection>,
    cameras: Query<(&Transform, &Projection, Option<&Camera>), HandCameraFilter>,
    mut hands: Query<(&mut Transform, &mut Visibility, Option<&mut HandPlayer>), HandTransformFilter>,
    mut windows: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut parts: HandParts,
    mut wrist: Local<Wrist>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
) {
    parts.restore_food();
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
    let station = hand
        .bypass_change_detection()
        .station_front
        .take()
        .filter(|_| !shaping && review.is_none() && hand.can_point_at_station(time.elapsed_secs_f64()));
    let drag = hand.ground_drag.as_ref().filter(|d| d.active).map(|d| d.point);
    let hidden_review = review.is_some() && windows.single().is_ok_and(|(w, _)| !w.visible && !w.focused);
    let menu_blocks_hand =
        if hidden_review { menu.as_deref().is_some_and(menu::is_open) } else { !menu::world_input_allowed(menu) };
    let contact = if shaping {
        pose.map(|(p, _)| p)
    } else if hidden_review && drag.is_none() && hand.position.is_none() {
        match (review.as_deref(), projection, pointer, terrain.as_deref()) {
            (Some(marker), Projection::Perspective(lens), Some((vp, _)), Some(ground))
                if vp.size().min_element() > 0.0 =>
            {
                ground_under_pointer(camera.translation, hover_ray(camera, lens.fov, vp.size(), marker.0), &ground.0)
            }
            _ => None,
        }
    } else {
        drag.or(station).or(hand.position)
    };
    let visible = !family_capture
        && !menu_blocks_hand
        && !care_dock::captures_input(dock)
        && (review.is_some() || pointer.is_some_and(|(_, p)| p.is_some()))
        && contact.is_some();
    let state = if let Some((_, s)) = pose {
        s
    } else if hand.held.is_some() || hand.leading.is_some() {
        3
    } else if time.elapsed_secs_f64() < hand.release_until {
        4
    } else if drag.is_some() {
        2
    } else if station.is_some() || selection.hovered.is_some_and(|s| s.stable_id.is_some()) {
        1
    } else {
        0
    };
    let dt = time.delta_secs();
    let motion = settings.as_ref().is_none_or(|s| !s.live_preview().accessibility.reduced_motion);
    if !visible {
        *wrist = Wrist::default();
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
    let cursor = pointer.and_then(|(_, c)| c);
    let mut hover = None;
    let free_hover = visible && !shaping && hand.stroke_target().is_none() && matches!(state, 0 | 1 | 4);
    if free_hover {
        if let Some((viewport, _)) = pointer {
            let uv = review.as_ref().map(|p| p.0).or_else(|| cursor.map(|p| (p - viewport.min) / viewport.size()));
            if let Some(uv) = uv.filter(|uv| viewport.size().min_element() > 0.0 && uv.is_finite()) {
                match projection {
                    Projection::Perspective(lens) => {
                        if let Some(point) = contact {
                            let ray = hover_ray(camera, lens.fov, viewport.size(), uv);
                            let mut ground = hand.ground.unwrap_or(point);
                            if let Some(terrain) = terrain.as_deref() {
                                let offset = ground - camera.translation;
                                let depth = offset.dot(*camera.forward());
                                if depth <= 0.0 || (ray * depth - offset).length_squared() > 1e-5 {
                                    ground =
                                        ground_under_pointer(camera.translation, ray, &terrain.0).unwrap_or(ground);
                                }
                            }
                            let ground_depth = (ground - camera.translation).dot(*camera.forward());
                            let span = 2. * (0.5 * lens.fov).tan();
                            let mut surface_pose =
                                anchored_pose(camera.rotation, ground, pointer_scale(span * ground_depth), state);
                            let rig = hands.iter().find_map(|(_, _, rig)| rig);
                            clear_ground(&mut surface_pose, state, ground, rig, |p| surface.height(p));
                            let lift = surface_pose.transform_point(POSE_CONTACTS[state]).y - ground.y;
                            let floor = (ground_depth - lift / (-ray.y).max(0.12)).max(2. * lens.near);
                            let lift = if state == 1 || (state == 4 && !hand.ground_hover) {
                                let is_creature = station.is_none()
                                    && selection.hovered.is_some_and(|s| s.kind == StableVoxelRefKind::Creature);
                                (floor - body_hover_depth(camera, lens, point, is_creature)).max(0.)
                            } else {
                                0.
                            };
                            wrist.hover_lift =
                                if station.is_some() { lift } else { wrist.hover_lift.min(lift.max(0.35 * floor)) };
                            let depth = (floor - wrist.lift(lift, dt)).max(2. * lens.near);
                            hover = Some(anchored_pose(
                                camera.rotation,
                                camera.translation + ray * depth,
                                pointer_scale(span * depth),
                                state,
                            ));
                        }
                    }
                    Projection::Orthographic(_) => {
                        if let Some(ground) = station.or(hand.ground) {
                            let scale = pointer_scale(extent);
                            let lift = if state == 1 || (state == 4 && !hand.ground_hover) {
                                (contact.unwrap_or(ground).y - ground.y).max(0.)
                            } else {
                                0.
                            };
                            let rise = if station.is_some() { 0. } else { wrist.lift(lift, dt) };
                            let aim = ortho_aim(
                                camera,
                                uv,
                                extent,
                                viewport.width() / viewport.height(),
                                ground,
                                scale,
                                rise,
                            );
                            hover = Some(anchored_pose(camera.rotation, aim, scale, state));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let food_view =
        hand.held.zip(contact).filter(|_| visible && !shaping && hand.leading.is_none()).and_then(|(id, center)| {
            let (aim, scale) = food_grip_view(camera, projection, center, extent)?;
            parts.show_food(id, aim, scale)?;
            Some((center, aim, scale))
        });
    for (mut transform, mut visibility, rig) in &mut hands {
        set_vis_if_changed(&mut visibility, visible);
        if let Some(hover) = hover {
            *transform = hover;
        } else if let Some(contact) = contact {
            let stroke = if let Some(rub) = hand.rub {
                pointer_scale(extent) * (camera.rotation * Vec3::X * rub.visual_offset - Vec3::Y * 0.04)
            } else {
                hand.stroke
                    .map_or(Vec3::ZERO, |(_, st)| stroke_offset(st, time.elapsed_secs_f64(), camera.rotation, extent))
            };
            *transform = if hand.leading.is_some() {
                anchored_pose(camera.rotation, contact, pointer_scale(extent).min(0.31), state)
            } else {
                pose_transform(camera.rotation, contact + stroke, extent, state)
            };
            if visible && !shaping && hand.ground_hover && matches!(state, 0 | 4) {
                clear_ground(&mut transform, state, contact, rig.as_deref(), |at| surface.height(at));
            }
        }
        if visible {
            wrist.place(&mut transform, state, cursor, dt, time.elapsed_secs(), motion);
            if let Some(mut rig) = rig {
                let grip = hand.grip_radius / transform.scale.x.max(0.01);
                let anchor = transform.transform_point(wrist.pivot);
                let mut tip = rig.drive(state, grip, dt, if motion { time.elapsed_secs() } else { 0. }, &wrist);
                if state == 3 && hand.round_carry && hand.held.is_some() {
                    tip -= rig.ball_lift(grip);
                }
                rig.apply(&mut parts.transforms);
                transform.translation = anchor - transform.rotation * (tip * transform.scale);
            }
            if let Some((center, aim, scale)) = food_view {
                transform.translation = aim + (transform.translation - center) * scale;
                transform.scale *= scale;
            }
        }
    }
    if let Ok((_, mut cursor)) = windows.single_mut() {
        let hide = visible && hand.leading.is_none();
        if !hidden_review && cursor.visible == hide {
            cursor.visible = !hide;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn highlight(
    mut commands: Commands,
    selection: Res<VoxelSelection>,
    children: Query<&Children>,
    roots: Query<(Entity, &CreatureAssemblyRoot, Has<hearthling::HearthlingVisual>)>,
    objects: Query<(Entity, &live_food_projection::LiveCareObject)>,
    mut meshes: Query<
        (Entity, &mut MeshMaterial3d<StandardMaterial>, Option<&SelectedTint>),
        Without<live_sleep_feedback::SleepBubble>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut markers: Query<&mut Visibility, With<VoxelSelectionMarker>>,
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
        target.into_iter().flat_map(|r| std::iter::once(r).chain(children.iter_descendants(r))).collect();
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

fn with_runtime_hand(world: &mut World, f: impl FnOnce(&mut HandInteraction, &mut crate::GpuLiveBrainRuntime)) {
    let mut handled = false;
    let _ = world.try_resource_scope(|world, mut hand: Mut<HandInteraction>| {
        handled = true;
        if let Some(mut r) = world.get_non_send_mut::<BrainRuntime>() {
            f(&mut hand, &mut r.runtime);
        }
    });
    if !handled {
        if let Some(mut r) = world.get_non_send_mut::<BrainRuntime>() {
            r.runtime.stop_leading();
        }
    }
}

pub(super) fn release_interrupted_lead(world: &mut World) {
    let (has_lead, pending_cancel) = world
        .get_resource::<HandInteraction>()
        .map_or((false, false), |h| (h.leading.is_some(), h.pending_menu_cancel));
    let world_led = world.get_non_send::<BrainRuntime>().is_some_and(|r| r.runtime.world().led_creature().is_some());
    if !has_lead && !pending_cancel && !world_led {
        return;
    }
    let pressed = world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|m| m.pressed(MouseButton::Right));
    let focused = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .any(|w| w.focused && w.cursor_position().is_some());
    let playing = ordinary_world_input(world)
        && !world.get_resource::<care_dock::State>().is_some_and(care_dock::State::blocks_hud_shortcuts)
        && !world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        && !world.get_resource::<ConversationLineageUi>().is_some_and(|c| c.blocks_world_shortcuts());
    let now = world.get_resource::<Time<bevy::time::Real>>().map_or(0.0, |t| t.elapsed_secs_f64());

    if world.get_non_send::<BrainRuntime>().is_some() {
        with_runtime_hand(world, |hand, runtime| {
            if hand.pending_menu_cancel {
                cancel_for_menu_with_port(hand, runtime);
            } else if let Some(id) = hand.leading {
                if !(pressed && focused && playing && runtime.world().led_creature() == Some(id)) {
                    runtime.stop_leading();
                    hand.end_lead(now);
                }
            } else if runtime.world().led_creature().is_some() {
                runtime.stop_leading();
            }
        });
    } else if live_gpu_runtime_temporarily_absent(world) {
        if has_lead && !pending_cancel && !(pressed && focused && playing) {
            world.resource_mut::<HandInteraction>().end_lead(now);
        }
    } else if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        if hand.pending_menu_cancel {
            clear_transient_gestures(&mut hand);
            clear_hold_state(&mut hand);
            hand.pending_menu_cancel = false;
        }
        if hand.leading.is_some() {
            hand.end_lead(now);
        }
    }
}

pub(super) fn cancel_for_menu(world: &mut World) {
    if live_gpu_runtime_temporarily_absent(world) {
        if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
            clear_transient_gestures(&mut hand);
            if keep_reopened_chime_on_menu(&mut hand)
                || (hand.leading.is_none() && hand.held.is_some_and(|id| hand.is_unentered_restored_hold(id)))
            {
                return;
            }
            if hand.held.is_some() || hand.leading.is_some() {
                hand.pending_menu_cancel = true;
            } else {
                clear_hold_state(&mut hand);
                hand.pending_menu_cancel = false;
            }
        }
    } else if world.get_non_send::<BrainRuntime>().is_some() {
        with_runtime_hand(world, |hand, runtime| cancel_for_menu_with_port(hand, runtime));
    } else if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        clear_transient_gestures(&mut hand);
        hand.leading = None;
        hand.lead_origin = None;
        hand.pending_menu_cancel = false;
        if !keep_reopened_chime_on_menu(&mut hand) {
            clear_hold_state(&mut hand);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(kind: StableVoxelRefKind, id: Option<WorldEntityId>) -> StableVoxelObjectRef {
        crate::tests::obj_ref(kind, id, 0, 0)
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

        let tile = VoxelTileCoord::new(4, 7);
        let tile_ref = crate::tests::obj_ref(StableVoxelRefKind::Tile, None, 4, 7);
        let mut last = None;
        assert!(!should_recenter_camera_on_click(Some(tile_ref), 1.0, &mut last));
        assert!(should_recenter_camera_on_click(Some(tile_ref), 1.25, &mut last) && last.is_none());

        let mut rub =
            FurRub::start(target(StableVoxelRefKind::Creature, Some(WorldEntityId(7))), WorldEntityId(7), 200.0, 1.0);
        assert!(
            !rub.advance(236.0, 1.4)
                && !rub.advance(204.0, 1.6)
                && rub.advance(245.0, 1.95)
                && !rub.advance(210.0, 2.1)
        );
        assert_eq!(rub.target.stable_id, Some(rub.id));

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
    fn world_grab_slide_and_invalid_native_drop_recovery() {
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
        app.insert_resource(PresentationFrames::from_authoritative_world(&world).unwrap())
            .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 1.0))
            .insert_resource(Assets::<Mesh>::default())
            .insert_resource(Assets::<StandardMaterial>::default())
            .add_systems(Update, live_food_projection::sync_care_objects);
        app.update();
        let center = live_food_projection::care_object_center(
            world.entity(id).unwrap(),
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

        // Native invalid drop defers release until a click on valid ground; Escape cancels cleanly.
        world.begin_player_hold(id).unwrap();
        assert!(world.move_player_hold(Vec3f::new(1.0, 0.0, 0.0)).is_ok());
        assert!(world.move_player_hold(desired).is_err());
        let mut awaiting = false;
        assert_eq!(
            native_drop_decision(true, true, false, Some(false), &mut awaiting, false),
            NativeDropDecision::DeferAndTrack
        );
        assert!(
            awaiting
                && world.player_held_object() == Some(id)
                && world.entity(id).unwrap().position == Vec3f::new(1.0, 0.0, 1.3)
        );
        let valid_dest = Vec3f::new(2.0, 0.0, 0.0);
        assert!(world.move_player_hold(valid_dest).is_ok());
        assert_eq!(
            native_drop_decision(true, true, false, Some(true), &mut awaiting, false),
            NativeDropDecision::DeferAndTrack
        );
        assert_eq!(
            native_drop_decision(true, true, false, Some(true), &mut awaiting, true),
            NativeDropDecision::Proceed
        );
        assert!(
            !awaiting
                && world.release_player_hold().unwrap() == Some(id)
                && world.entity(id).unwrap().position == valid_dest
        );
        awaiting = true;
        assert_eq!(
            native_drop_decision(true, false, false, Some(false), &mut awaiting, false),
            NativeDropDecision::Proceed
        );
        assert!(!awaiting);
    }

    #[test]
    fn quicksave_hold_of_creature_and_newborn_restores_playably_without_hidden_opening_drop() {
        use alife_core::BrainScaleTier;
        use alife_world::{
            persistence::{AssetManifest, PortableSaveFile, RuntimeConfig},
            WorldEditorSpawnSpec,
        };

        const START_X: f32 = f32::from_bits(0x4295_2847);
        const UNWALKABLE_X: f32 = f32::from_bits(0x42932d66);
        const Z: f32 = f32::from_bits(0x4345_e09a);
        let terrain = alife_world::island_terrain();
        let dest_x = UNWALKABLE_X + 0.45;
        assert!(terrain.walkable(START_X, Z) && !terrain.walkable(UNWALKABLE_X, Z) && terrain.walkable(dest_x, Z));
        let floor = |x, z| Vec3f::new(x, terrain.surface().height(x, z).unwrap(), z);

        let verify = |save: &PortableSaveFile,
                      id: WorldEntityId,
                      org: Option<OrganismId>,
                      digest: alife_world::HeadlessWorldSignatureDigest,
                      blocked: Option<Vec3f>,
                      dest: Vec3f,
                      birth_digest: Option<alife_core::Blake3Digest>| {
            let mut restored = save.restore_headless_world().unwrap();
            assert_eq!(
                (restored.canonical_signature_digest().unwrap(), restored.player_held_object()),
                (digest, Some(id))
            );

            let mut hand = HandInteraction::default();
            sync_hand_hold_from_world(&mut hand, &restored);
            assert!(
                hand.held == Some(id) && matches!(hand.carry, CarryGesture::Pinned) && hand.placement_valid.is_none()
            );
            assert_eq!(hand.carry_hint(), Some("Click clear ground to set down."));

            cancel_for_menu_with_port(&mut hand, &mut restored);
            assert_eq!(
                (restored.player_held_object(), restored.canonical_signature_digest().unwrap()),
                (Some(id), digest)
            );
            let mut late = HandInteraction::default();
            cancel_for_menu_with_port(&mut late, &mut restored);
            assert_eq!((late.held, restored.player_held_object()), (Some(id), Some(id)));

            let cursor = Vec2::new(400.0, 300.0);
            advance_restored_hold(&mut hand, false, Some(cursor));
            assert!(hand.is_unentered_restored_hold(id));

            let mut mouse = ButtonInput::<MouseButton>::default();
            advance_restored_hold(&mut hand, true, Some(cursor));
            assert!(
                !hand.is_unentered_restored_hold(id)
                    && hand.restored_hold.is_some()
                    && !hand.carry.released(&mouse, Some(cursor))
            );
            assert_eq!(hand.carry_ground(Some(cursor)), saved_hold_ground(&restored, id));

            let moved = cursor + Vec2::new(12.0, 0.0);
            advance_restored_hold(&mut hand, true, Some(moved));
            assert!(hand.restored_hold.is_none());
            if let Some(b) = blocked {
                assert!(restored.move_player_hold(b).is_err() && restored.player_held_object() == Some(id));
                assert_eq!(restored.canonical_signature_digest().unwrap(), digest);
            }
            assert!(restored.move_player_hold(dest).is_ok());
            mouse.press(MouseButton::Left);
            assert!(hand.carry.released(&mouse, Some(moved)));
            assert_eq!(restored.release_player_hold().unwrap(), Some(id));
            assert_eq!(restored.entity(id).unwrap().position, dest);
            if let Some(org) = org {
                let rec = restored.organism_registry().get(org).expect("organism record preserved");
                assert!(rec.lifecycle().is_alive());
                if let Some(expected) = birth_digest {
                    assert_eq!(rec.archive().birth_manifest_digest(), Some(expected));
                }
            }

            let mut menu_world = save.restore_headless_world().unwrap();
            let mut menu_hand = HandInteraction::default();
            sync_hand_hold_from_world(&mut menu_hand, &menu_world);
            advance_restored_hold(&mut menu_hand, true, Some(cursor));
            cancel_for_menu_with_port(&mut menu_hand, &mut menu_world);
            assert_eq!((menu_hand.held, menu_world.player_held_object()), (Some(id), Some(id)));
        };

        let fixture_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let mut newborn_save = crate::tests::fixtures::current_scene_save(&fixture_root, 1);
        let mut newborn_world = newborn_save.restore_headless_world().unwrap();
        let (org, id) = newborn_world.organism_entity_ids()[0];
        let birth_digest = alife_core::Blake3Digest::from_bytes([0x42; 32]);
        let mut rec = newborn_world.organism_registry().get(org).unwrap().clone();
        rec.link_birth_manifest(birth_digest).unwrap();
        newborn_world.replace_organism_record_exact(rec).unwrap();
        let start = newborn_world.entity(id).unwrap().position;
        newborn_world.begin_player_hold(id).unwrap();
        let digest = newborn_world.canonical_signature_digest().unwrap();
        newborn_save.replace_headless_world_snapshot(&newborn_world).unwrap();
        verify(
            &newborn_save,
            id,
            Some(org),
            digest,
            None,
            Vec3f::new(start.x + 0.75, start.y, 0.0),
            Some(birth_digest),
        );

        let mut island_world = alife_world::HeadlessWorld::new(17);
        island_world.enable_terrain_for_new_game(terrain.clone(), Vec3f::ZERO).unwrap();
        let island_id = island_world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "held-island-creature".into(),
                kind: WorldObjectKind::Agent,
                organism_id: Some(OrganismId(1)),
                position: floor(START_X, Z),
                nutrition: 0.0,
                hazard_pain: 0.0,
                radius: 0.45,
                token_id: None,
            })
            .unwrap();
        island_world.begin_player_hold(island_id).unwrap();
        let island_digest = island_world.canonical_signature_digest().unwrap();
        let island_save = PortableSaveFile::from_headless_world(
            "island-held-quicksave",
            &island_world,
            RuntimeConfig::deterministic_default(17, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        verify(&island_save, island_id, None, island_digest, Some(floor(UNWALKABLE_X, Z)), floor(dest_x, Z), None);
    }
}
