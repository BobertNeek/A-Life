//! God hand presentation and pointer translation. Physical carrying stays in world.
use super::*;
use crate::production_voxel_renderer::ui_kit::set_vis_if_changed;
use bevy::{
    gltf::{Gltf, GltfLoaderSettings},
    prelude::*,
    window::CursorOptions,
    world_serialization::WorldInstanceReady,
};

#[cfg(feature = "gpu-runtime")]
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

fn pointer_scale(extent: f32) -> f32 {
    // Carrying used to force the entire model to at least world scale one.
    // At portrait zoom that made it grow across almost the whole screen.
    (hand_extent(extent) / 24.0).clamp(0.1, 70.0)
}

/// Present the opening between the fingertips toward the player. The wrist
/// can roll about a fixed contact independently of the world-space target.
fn grip_view(azimuth: f32, elevation: f32, slant: f32) -> Quat {
    let (a, b) = azimuth.to_radians().sin_cos();
    let (c, d) = elevation.to_radians().sin_cos();
    let (e, f) = slant.to_radians().sin_cos();
    let eye = Vec3::new(b * d, a * d, -c);
    let right = Vec3::new(0., e, -f).cross(eye).normalize();
    let up = eye.cross(right);
    Quat::from_mat3(&Mat3::from_cols(right, up, eye)).inverse()
}

fn anchored_pose(camera_rotation: Quat, anchor: Vec3, scale: f32, state: usize) -> Transform {
    let down = (camera_rotation * Vec3::Z).y.clamp(0., 1.);
    let pitch = down.asin().to_degrees();
    if matches!(state, 2 | 3) {
        let rotation = camera_rotation * grip_view(-17., (pitch - 28.).max(28.), (23. + pitch * 0.9).min(34.));
        return Transform {
            translation: anchor - rotation * (POSE_CONTACTS[state] * scale),
            rotation,
            scale: Vec3::splat(scale),
        };
    }
    let right = camera_rotation * Vec3::X;
    let heading = (-right.z).atan2(right.x);
    let dip: f32 = if state == 1 { 8. } else { 5. };
    // As the camera descends, turn the thumb toward the player. At eye
    // level, pitch the wrist too, keeping the back of the hand in view.
    let top = ((down - 0.6) / 0.36).clamp(0., 1.);
    let roll = ((pitch - 39.) * 0.85).clamp(-17., 23.).to_radians();
    let tip = ((32. - pitch).max(0.) * 0.71).to_radians();
    let rotation = Quat::from_rotation_y(heading)
        * Quat::from_rotation_x(tip)
        * Quat::from_rotation_y((48. - 11. * top).to_radians())
        * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2 - dip.to_radians())
        * Quat::from_rotation_y(std::f32::consts::PI + roll);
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
    let clearance: f32 = if creature { 0.82 } else { 0.45 };
    (depth - clearance.min(depth * 0.5)).max(2.0 * lens.near)
}

fn ground_under_pointer(eye: Vec3, ray: Vec3, terrain: &alife_world::WorldTerrain) -> Option<Vec3> {
    let dir = ray.normalize();
    let hit = terrain.surface().ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 10_000.0)?;
    Some(Vec3::new(hit.x, hit.y, hit.z))
}

// Move along the ray through the cursor even if a selectable object is
// considerably wider or taller than the area under the fingertip.
#[allow(clippy::too_many_arguments)]
fn ortho_aim(camera: &Transform, uv: Vec2, extent: f32, aspect: f32, ground: Vec3, scale: f32, lift: f32) -> Vec3 {
    let plane =
        camera.translation + camera.rotation * Vec3::new((uv.x - 0.5) * extent * aspect, (0.5 - uv.y) * extent, 0.);
    let ray = *camera.forward();
    let at_ground = plane + ray * (ground - plane).dot(ray);
    let rise = lift + 0.20 * scale + 0.07;
    at_ground - ray * (rise / (-ray.y).max(0.16))
}

fn clear_ground(
    pose: &mut Transform,
    state: usize,
    ground: Vec3,
    rig: Option<&HandPlayer>,
    height: impl Fn(Vec3) -> Option<f32>,
) {
    let scale = pose.scale.x;
    let anchor = POSE_CONTACTS[state];
    let mut lift = ground.y + 0.20 * scale - pose.transform_point(anchor).y;
    // Follow the rolled palm and the cuff in 3D. A flat rectangle under
    // the palm missed the downhill side when viewing a slope at eye level.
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
        // The scene can be visible for a frame before the armature binds.
        support(Vec3::new(-0.20, 2.08, 0.71), 0.11);
        support(Vec3::new(0.06, 2.28, 0.62), 0.11);
        support(Vec3::new(0.91, 1.29, 0.45), 0.11);
    }
    pose.translation.y += (lift + 0.07).max(0.);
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
    started: bool,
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
        // The centre of each return stroke is still part of the rub. Switching
        // back to free hover there snaps the fingers through the animal's face.
        self.started |= (cursor_x - self.anchor_x).abs() >= 5.;
        if dx.abs() < 1.5 {
            return false;
        }
        // Accumulate sub-threshold motion. Discarding each small step made
        // a slow stroke impossible on a fast display.
        self.last_x = cursor_x;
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

#[cfg(any(feature = "gpu-runtime", test))]
#[derive(Default, Clone, Copy)]
enum CarryGesture {
    #[default]
    Left,
    Right(Vec2),
    // A quick Shift + right click or taking an item from the satchel
    // keeps it in the hand until the next click on a valid location.
    Pinned,
    // After a focus change, wait for deliberate motion or a new click
    // before aiming a pinned carry through the returned cursor.
    #[cfg(feature = "gpu-runtime")]
    Suspended(Option<Vec2>),
}

#[cfg(any(feature = "gpu-runtime", test))]
impl CarryGesture {
    #[cfg(feature = "gpu-runtime")]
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
                    return false;
                }
                if cursor.is_some_and(|p| p.distance_squared(origin) < 25.) {
                    *self = Self::Pinned;
                    false
                } else {
                    true
                }
            }
            Self::Pinned => mouse.just_pressed(MouseButton::Left) || mouse.just_pressed(MouseButton::Right),
            #[cfg(feature = "gpu-runtime")]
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

impl GroundDrag {
    fn moved(&self, cursor: Vec2) -> bool {
        self.active || cursor.distance_squared(self.cursor) >= 16.0
    }
}

#[cfg(feature = "gpu-runtime")]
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
    // PostUpdate must still know who owned the press after a successful
    // pinned drop clears held in Update.
    pub(super) right_claimed: bool,
    #[cfg(feature = "gpu-runtime")]
    press_cursor: Option<Vec2>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) right_press: Option<RightPress>,
    ground_drag: Option<GroundDrag>,
    ground_hover: bool,
    // Render-only, consumed once in PostUpdate. Never replace the terrain,
    // object contact, selection, or drop target with a wall.
    station_front: Option<Vec3>,
    pressed: Option<(StableVoxelObjectRef, f64, Vec2)>,
    pending_pluck: Option<(VoxelTileCoord, f64)>,
    pub held: Option<WorldEntityId>,
    pub leading: Option<WorldEntityId>,
    pub(super) grip_radius: f32,
    round_carry: bool,
    #[cfg(feature = "gpu-runtime")]
    carry: CarryGesture,
    #[cfg(feature = "gpu-runtime")]
    lifted_from: Option<(Vec2, Vec3)>,
    // Unlike lifted_from, retain the original support after the drag threshold.
    #[cfg(feature = "gpu-runtime")]
    pickup: Option<(alife_world::PhysicalTrackingKey, Vec2)>,
    #[cfg(feature = "gpu-runtime")]
    lead_origin: Option<Vec2>,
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
    #[cfg(feature = "gpu-runtime")]
    restored_hold: Option<RestoredHold>,
    #[cfg(feature = "gpu-runtime")]
    pending_menu_cancel: bool,
    #[cfg(feature = "gpu-runtime")]
    focus_interrupted: bool,
}

impl HandInteraction {
    // A mouse-up belongs to the satchel and to throwing only when this
    // carry actually started as a left drag. Pinned items land on a click.
    pub(super) fn dragging_item(&self) -> bool {
        #[cfg(feature = "gpu-runtime")]
        if !matches!(self.carry, CarryGesture::Left)
            || self.focus_interrupted
            || self.awaiting_valid_drop
            || self.pending_menu_cancel
        {
            return false;
        }
        self.held.is_some()
    }

    #[cfg(feature = "gpu-runtime")]
    fn take_flick(&mut self, mouse: &ButtonInput<MouseButton>, now: f64) -> Option<Vec2> {
        if !self.dragging_item() || !mouse.just_released(MouseButton::Left) {
            return None;
        }
        self.flick.take().filter(|(_, at)| now - at < 0.105).map(|(delta, _)| delta)
    }

    fn can_point_at_station(&self, now: f64) -> bool {
        self.held.is_none()
            && self.leading.is_none()
            && self.pressed.is_none()
            && self.ground_drag.is_none()
            && self.pending_pluck.is_none()
            && self.rub.is_none()
            && self.stroke.is_none()
            && now >= self.release_until
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn carry_hint(&self) -> Option<&'static str> {
        self.held?;
        if self.placement_valid == Some(false) {
            return Some("No room here. Move to clear ground to set down.");
        }
        if self.awaiting_valid_drop || matches!(self.carry, CarryGesture::Pinned | CarryGesture::Suspended(_)) {
            Some("Click clear ground to set down.")
        } else {
            Some("Release over clear ground to set down.")
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn end_lead(&mut self, now: f64) {
        self.leading = None;
        self.lead_origin = None;
        self.release_until = now + 0.18;
    }

    // A stationary press takes the hand without walking toward the
    // ground behind the creature's head. Show only the aim we submit.
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn lead_ground(&self, cursor: Option<Vec2>) -> Option<Vec3> {
        self.leading?;
        let (origin, cursor) = self.lead_origin.zip(cursor)?;
        self.ground.filter(|_| origin.distance_squared(cursor) >= 9.)
    }

    #[cfg(feature = "gpu-runtime")]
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

    #[cfg(feature = "gpu-runtime")]
    fn remember_pickup(&mut self, item: &alife_world::WorldObject) {
        if item.kind == WorldObjectKind::Food {
            self.pickup.get_or_insert_with(|| (item.tracking_key, Vec2::new(item.position.x, item.position.z)));
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn deliberate_drop(&self, mouse: &ButtonInput<MouseButton>, natural: bool) -> bool {
        // A lost button state can end a hold without a player release.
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

    #[cfg(feature = "gpu-runtime")]
    fn is_unentered_restored_hold(&self, id: WorldEntityId) -> bool {
        self.held == Some(id) && self.restored_hold.is_some_and(|r| r.id == id && !r.entered_gameplay)
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn pin(&mut self, id: WorldEntityId) {
        self.held = Some(id);
        self.pickup = None;
        self.lifted_from = None;
        self.pressed = None;
        self.ground_drag = None;
        self.pending_pluck = None;
        self.placement_valid = None;
        self.awaiting_valid_drop = false;
        self.carry = CarryGesture::Pinned;
        self.flick = None;
        self.direct_prey_aim = None;
        self.reopened_chime = None;
        self.restored_hold = None;
        self.pending_menu_cancel = false;
        self.focus_interrupted = false;
    }
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn stored(&mut self) {
        self.held = None;
        self.pickup = None;
        self.lifted_from = None;
        self.placement_valid = None;
        self.awaiting_valid_drop = false;
        self.carry = CarryGesture::Left;
        self.direct_prey_aim = None;
        self.flick = None;
        self.resume_follow_after_drop = false;
        self.reopened_chime = None;
        self.restored_hold = None;
        self.pending_menu_cancel = false;
        self.focus_interrupted = false;
    }
    // Hold a terrain click until release so panning never deselects a creature.
    pub(super) fn begin_ground_drag(&mut self, target: StableVoxelObjectRef, cursor: Vec2) -> bool {
        // The picker recovered the button-down coordinate from window
        // events. Keep it for object grabs and strokes as well as terrain.
        #[cfg(feature = "gpu-runtime")]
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

    fn dragged_ground(&self) -> Option<Vec3> {
        self.ground_drag.as_ref().filter(|d| d.active).map(|d| d.point)
    }

    #[cfg(all(test, feature = "gpu-runtime"))]
    pub(super) fn rub_origin(&self) -> Option<(WorldEntityId, f32)> {
        self.rub.map(|rub| (rub.id, rub.anchor_x))
    }

    pub(super) fn stroke_target(&self) -> Option<WorldEntityId> {
        match self.rub {
            Some(rub) => rub.started.then_some(rub.id),
            None => self.stroke.map(|(id, _)| id),
        }
    }

    pub(super) fn is_stroking(&self, id: WorldEntityId) -> bool {
        self.stroke_target() == Some(id)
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
    pointer_scale(extent) * arc * (camera * Vec3::X * sweep * 0.22 - Vec3::Y * 0.045)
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
    // A ripe bed with no clear landing is still a bed. Let tending
    // explain the obstruction rather than silently starting a camera pan.
    world.ecology().orchard_beds.iter().find_map(|bed| {
        (bed.tile == tile && bed.stage(world.tick()) == alife_world::orchard::OrchardStage::Ripe).then_some(tile)
    })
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

fn clear_transient_gestures(hand: &mut HandInteraction) {
    hand.ground_drag = None;
    hand.pressed = None;
    hand.stroke = None;
    hand.last_tile_click = None;
    hand.pending_pluck = None;
    hand.rub = None;
    #[cfg(feature = "gpu-runtime")]
    {
        hand.focus_interrupted = false;
        hand.press_cursor = None;
        hand.right_press = None;
        hand.flick = None;
        hand.direct_prey_aim = None;
    }
}

fn clear_hold_state(hand: &mut HandInteraction) {
    hand.held = None;
    hand.resume_follow_after_drop = false;
    hand.placement_valid = None;
    hand.awaiting_valid_drop = false;
    #[cfg(feature = "gpu-runtime")]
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

#[cfg(feature = "gpu-runtime")]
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

/// Reconcile local hand state with the authoritative world hold on spawn or load.
/// Preserves `qualia-village-review` reopened-chime semantics while restoring ordinary
/// QuickSave holds (creatures, newborns, food, toys) into a playable pinned carry.
#[cfg(feature = "gpu-runtime")]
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
    let Some(id) = world.player_held_object() else {
        clear_hold_state(hand);
        return;
    };
    let Some(saved_ground) = saved_hold_ground(world, id) else {
        clear_hold_state(hand);
        return;
    };
    hand.pin(id);
    hand.resume_follow_after_drop = false;
    hand.restored_hold = Some(RestoredHold { id, saved_ground, gameplay_cursor: None, entered_gameplay: false });
}

#[cfg(feature = "gpu-runtime")]
fn adopt_restored_hold(hand: &mut HandInteraction, world: &alife_world::HeadlessWorld) -> bool {
    if hand.held.is_some() || world.player_holds_original_chime() {
        return false;
    }
    let Some(id) = world.player_held_object() else {
        return false;
    };
    let Some(saved_ground) = saved_hold_ground(world, id) else {
        return false;
    };
    hand.pin(id);
    hand.resume_follow_after_drop = false;
    hand.restored_hold = Some(RestoredHold { id, saved_ground, gameplay_cursor: None, entered_gameplay: false });
    true
}

#[cfg(feature = "gpu-runtime")]
fn advance_restored_hold(hand: &mut HandInteraction, focused: bool, cursor: Option<Vec2>) {
    let Some(restored) = hand.restored_hold.as_mut() else {
        return;
    };
    if hand.held != Some(restored.id) {
        hand.restored_hold = None;
        return;
    }
    if !focused {
        return;
    }
    restored.entered_gameplay = true;
    let Some(cursor) = cursor.filter(|p| p.is_finite()) else {
        return;
    };
    match restored.gameplay_cursor {
        None => restored.gameplay_cursor = Some(cursor),
        Some(origin) if origin.distance_squared(cursor) >= 25.0 => {
            hand.restored_hold = None;
        }
        Some(_) => {}
    }
}

#[cfg(feature = "gpu-runtime")]
fn live_gpu_runtime_temporarily_absent(world: &World) -> bool {
    world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none()
        && world
            .get_resource::<ProductionGpuBrainAuthorityResource>()
            .is_some_and(|authority| authority.telemetry.authoritative)
}

#[cfg(feature = "gpu-runtime")]
trait HandRuntimePort {
    fn world(&self) -> &alife_world::HeadlessWorld;
    fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool;
    fn stop_leading(&mut self);
    fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, String>;
}

#[cfg(feature = "gpu-runtime")]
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
    fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, String> {
        Self::release_player_hold(self).map_err(|e| e.to_string())
    }
}

#[cfg(all(test, feature = "gpu-runtime"))]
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
    fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, String> {
        Self::release_player_hold(self).map_err(|e| e.to_string())
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, PartialEq, Eq)]
enum CancelForMenuOutcome {
    Cleared { released: bool },
    PreservedRestoredHold,
    ReleaseFailed(String),
}

#[cfg(feature = "gpu-runtime")]
fn cancel_for_menu_with_port(hand: &mut HandInteraction, runtime: &mut impl HandRuntimePort) -> CancelForMenuOutcome {
    clear_transient_gestures(hand);
    hand.pending_menu_cancel = false;
    runtime.stop_leading();
    hand.leading = None;
    hand.lead_origin = None;
    if keep_reopened_chime_on_menu(hand) {
        return CancelForMenuOutcome::Cleared { released: false };
    }
    if let Some(world_held) = runtime.world().player_held_object() {
        if !runtime.world().player_holds_original_chime() {
            if hand.is_unentered_restored_hold(world_held) {
                return CancelForMenuOutcome::PreservedRestoredHold;
            }
            // Launch/load can open the initial menu before gameplay or god_hand::spawn
            // observes the runtime; adopt the saved hold without a hidden world drop.
            if hand.held.is_none() && adopt_restored_hold(hand, runtime.world()) {
                return CancelForMenuOutcome::PreservedRestoredHold;
            }
        }
    }
    let released = if may_release_hand(hand.held, runtime.world()) {
        match runtime.release_player_hold() {
            Ok(id) => id.is_some(),
            Err(error) => {
                recover_denied_release(hand, runtime.world());
                return CancelForMenuOutcome::ReleaseFailed(error);
            }
        }
    } else {
        false
    };
    clear_hold_state(hand);
    CancelForMenuOutcome::Cleared { released }
}

/// The pointer can leave and return within one frame. Only losing window
/// focus interrupts carries. Crossing the viewport still ends a lead.
#[cfg(feature = "gpu-runtime")]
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
                    // A release outside the game may never reach Bevy. Forget only
                    // the captured button so the next click still has a down edge.
                    let captured = if hand.leading.is_some() {
                        Some(MouseButton::Right)
                    } else if hand.held.is_some() {
                        match hand.carry {
                            CarryGesture::Right(_) => Some(MouseButton::Right),
                            CarryGesture::Left => Some(MouseButton::Left),
                            _ => None,
                        }
                    } else if hand.pressed.is_some() || hand.pending_pluck.is_some() {
                        Some(MouseButton::Left)
                    } else {
                        None
                    };
                    if let (Some(button), Some(mouse)) = (captured, mouse.as_deref_mut()) {
                        mouse.reset(button);
                    }
                    let interrupted = hand.focus_interrupted
                        || hand.held.is_some()
                        || hand.pressed.is_some()
                        || hand.pending_pluck.is_some();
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

#[cfg(feature = "gpu-runtime")]
fn suspend_interrupted_hand(
    hand: &mut HandInteraction,
    world: &alife_world::HeadlessWorld,
    focused: bool,
    cursor: Option<Vec2>,
) -> bool {
    if focused && !hand.focus_interrupted {
        return false;
    }
    // Review-only pointers have their own exact release protocol.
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
    // Preserve pickup provenance and follow intent. Ignore the refocus
    // click itself and anchor on the first focused cursor sample.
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

// Only a fresh creature press can start a lead. Updating the aim uses the
// same world API, so first confirm the world still owns this gesture.
#[cfg(feature = "gpu-runtime")]
fn update_lead(
    hand: &mut HandInteraction,
    runtime: &mut impl HandRuntimePort,
    mouse: &ButtonInput<MouseButton>,
    cursor: Option<Vec2>,
    now: f64,
) -> Option<String> {
    let id = hand.leading?;
    let owned = runtime.world().led_creature() == Some(id);
    let active = owned && cursor.is_some() && !mouse.pressed(MouseButton::Left);
    if active && mouse.pressed(MouseButton::Right) {
        let aim = hand
            .lead_ground(cursor)
            .map(|p| Vec3f::new(p.x, p.y, p.z))
            .or_else(|| runtime.world().entity(id).map(|o| o.position));
        if aim.is_some_and(|p| runtime.lead_by_hand(id, p)) {
            return None;
        }
    }
    runtime.stop_leading();
    hand.end_lead(now);
    // Lost focus, cancellation and a vanished body are not a player release.
    if active && mouse.just_released(MouseButton::Right) && !mouse.pressed(MouseButton::Right) {
        let body = runtime.world().entity(id)?;
        return Some(format!("You let go of {}.", body.label));
    }
    None
}

#[cfg(feature = "gpu-runtime")]
fn release_interrupted_lead_with_port(
    hand: &mut HandInteraction,
    runtime: &mut impl HandRuntimePort,
    right_pressed: bool,
    focused_in_window: bool,
    playing: bool,
    now: f64,
) -> (bool, Option<String>) {
    if hand.pending_menu_cancel {
        return match cancel_for_menu_with_port(hand, runtime) {
            CancelForMenuOutcome::Cleared { released } => (released, None),
            CancelForMenuOutcome::PreservedRestoredHold => (false, None),
            CancelForMenuOutcome::ReleaseFailed(err) => (false, Some(err)),
        };
    }
    let Some(id) = hand.leading else {
        if runtime.world().led_creature().is_some() {
            runtime.stop_leading();
        }
        return (false, None);
    };
    if right_pressed && focused_in_window && playing && runtime.world().led_creature() == Some(id) {
        return (false, None);
    }
    runtime.stop_leading();
    hand.end_lead(now);
    (false, None)
}

#[cfg(feature = "gpu-runtime")]
fn reset_chime_hand(hand: &mut HandInteraction) {
    hand.reopened_chime = None;
    hand.restored_hold = None;
    hand.pending_menu_cancel = false;
    hand.held = None;
    hand.pressed = None;
    hand.placement_valid = None;
    hand.awaiting_valid_drop = false;
    hand.resume_follow_after_drop = false;
}

#[cfg(feature = "gpu-runtime")]
fn recover_denied_release(hand: &mut HandInteraction, world: &alife_world::HeadlessWorld) {
    if hand.reopened_chime.is_some() {
        reset_chime_hand(hand);
    } else if hand.held.is_some_and(|id| {
        world.player_held_object() == Some(id) && world.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Agent)
    }) {
        // A building can finish under a raised resident before a menu
        // or Escape tries to put them down. Wait for a new click.
        hand.placement_valid = Some(false);
        hand.awaiting_valid_drop = true;
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn clear_chime_hand_on_load(world: &mut World) {
    let _ = world.try_resource_scope(|world, mut hand: Mut<HandInteraction>| {
        if let Some(runtime) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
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
    #[cfg(feature = "gpu-runtime")]
    clear_chime_hand_on_load(world);
    let Some(server) = world.get_resource::<AssetServer>() else { return };
    let load = |settings: &mut GltfLoaderSettings| {
        // Use the authored poses for joint limits and targets. No player
        // may write a second set of rotations on top of the solved bones.
        settings.load_animations = false;
        settings.include_source = true;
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
        Fvr04ProductionRuntimeSceneRoot,
    ));
    root.observe(ready);
    #[cfg(feature = "production-voxel-frontend")]
    root.observe(shade_hand);
}

// The game and Studio sample exactly the same fired clay. The cuff, inlays
// and nail slip keep their individual exported PBR materials.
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
        // Ferracotta's GLB wrapper turns its -Z front towards glTF +Z.
        // The hand solver already operates in the artist's local frame.
        if names.get(entity).is_ok_and(|n| n.as_str() == "Ferracotta Orientation") {
            commands.entity(entity).insert(Transform::IDENTITY);
        }
        // The pointer must remain readable against dark clay and under a
        // pavilion. Keep sunlight and material shading on the fingers.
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
    #[cfg(feature = "production-voxel-frontend")] mut stations: picking::StationPointer,
    mut hand: ResMut<HandInteraction>,
    mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    #[cfg(feature = "gpu-runtime")] mut runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] care_ui: (
        Option<ResMut<Fvr05ProductionUxStateResource>>,
        Option<ResMut<care_dock::State>>,
    ),
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    #[cfg(feature = "gpu-runtime")] surface: Res<creature_grounding::RenderedTerrainSurface>,
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_variables))] creatures: Query<
        (&Fvr04ProductionCreatureVisualMarker, &Transform),
        Without<Fvr03ProductionVoxelCamera>,
    >,
    mut cameras: Query<&mut Transform, With<Fvr03ProductionVoxelCamera>>,
) {
    #[cfg(feature = "gpu-runtime")]
    let (mut ux, mut dock) = care_ui;
    // The desktop worker reclaims the runtime for button edges. Even in a
    // detached world this sample expires here, never on a later update.
    #[cfg(feature = "gpu-runtime")]
    let right_press = hand.right_press.take();
    let Ok(window) = windows.single() else { return };
    let now = time.elapsed_secs_f64();
    #[cfg(feature = "gpu-runtime")]
    if let Some(runtime) = runtime.as_deref_mut() {
        if hand.pending_menu_cancel {
            match cancel_for_menu_with_port(&mut hand, &mut runtime.runtime) {
                CancelForMenuOutcome::Cleared { released: true } => {
                    if let Some(frame) = frame.as_deref_mut() {
                        frame.refresh_world_objects(runtime.runtime.world());
                    }
                }
                CancelForMenuOutcome::ReleaseFailed(error) => {
                    if let Some(ux) = ux.as_deref_mut() {
                        ux.last_error = Some(error);
                        ux.last_action = "Hand release failed; menu remains paused".into();
                    }
                }
                CancelForMenuOutcome::Cleared { released: false } | CancelForMenuOutcome::PreservedRestoredHold => {}
            }
        }
        adopt_restored_hold(&mut hand, runtime.runtime.world());
        if suspend_interrupted_hand(&mut hand, runtime.runtime.world(), window.focused, window.cursor_position()) {
            return;
        }
    }
    hand.right_claimed = mouse.just_pressed(MouseButton::Right) && (hand.held.is_some() || hand.right_claimed);
    #[cfg(feature = "gpu-runtime")]
    let press_cursor = hand.press_cursor.take().or_else(|| window.cursor_position());
    #[cfg(not(feature = "gpu-runtime"))]
    let press_cursor = window.cursor_position();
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
    if mouse.just_pressed(MouseButton::Left) && window.focused && hand.leading.is_none() {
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
            hand.pressed = grab_target
                .filter(|s| s.kind == StableVoxelRefKind::Resource)
                .and_then(|s| press_cursor.map(|p| (s, now, p)));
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
                #[cfg(feature = "gpu-runtime")]
                if let (Some(id), Some(p)) = (s.stable_id, press_cursor) {
                    hand.rub = Some(FurRub::start(s, id, p.x, now));
                }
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
            || !mouse.pressed(MouseButton::Left)
            || mouse.pressed(MouseButton::Right)
            || runtime.runtime.world().player_held_object().is_some()
        {
            hand.rub = None;
        }
        // A release and a new press can share an update. The old lead
        // must end even when the new press hits bare ground or is rejected.
        if mouse.just_pressed(MouseButton::Right) && hand.leading.take().is_some() {
            runtime.runtime.stop_leading();
            hand.lead_origin = None;
        }
        let creature_press = window.focused
            && !esc
            && !mouse.pressed(MouseButton::Left)
            && mouse.just_pressed(MouseButton::Right)
            && runtime.runtime.world().player_held_object().is_none();
        let target = right_press.filter(|_| creature_press).and_then(|press| {
            let target = selection.hovered.filter(|s| s.kind == StableVoxelRefKind::Creature)?;
            let id = target.stable_id?;
            let world = runtime.runtime.world();
            let body = world.entity(id)?;
            if body.kind != WorldObjectKind::Agent
                || body.organism_id.is_none()
                || body.organism_id != frame.as_deref()?.current.object(id)?.organism_id
                || body.consumed
                || body.carried_by.is_some()
            {
                return None;
            }
            if press.lift {
                grab_intent_target(Some(target), Some(world))?;
            }
            Some((target, id, press, body.position))
        });
        let mut carry_cursor = window.cursor_position();
        if let Some((target, id, press, pos)) = target {
            let cursor = press.origin;
            hand.pressed = None;
            hand.ground_drag = None;
            hand.stroke = None;
            hand.pending_pluck = None;
            selection.selected = Some(target);
            if press.lift {
                if runtime.runtime.begin_player_hold(id).is_ok() {
                    carry_cursor = Some(press.at);
                    hand.pin(id);
                    hand.carry = CarryGesture::Right(cursor);
                    hand.lifted_from = Some((cursor, Vec3::new(pos.x, pos.y, pos.z)));
                    hand.resume_follow_after_drop = follow.enabled && follow.target_stable_id == Some(id);
                    follow.enabled = false;
                }
            } else if runtime.runtime.lead_by_hand(id, pos) {
                follow.enabled = false;
                hand.leading = Some(id);
                hand.lead_origin = Some(cursor);
            }
        } else if let (Some(mut rub), Some(cursor)) = (hand.rub, window.cursor_position()) {
            if runtime.runtime.world().entity(rub.id).is_some_and(|o| o.kind == WorldObjectKind::Agent && !o.consumed) {
                let done = rub.advance(cursor.x, now);
                hand.rub = Some(rub);
                if done {
                    if let (Some(ux), Some(frame)) = (ux.as_deref_mut(), frame.as_deref_mut()) {
                        let outcome = care_dock::dispatch(
                            care_dock::Action::Pet,
                            Some(rub.target),
                            ux,
                            Some(&mut runtime.runtime),
                            frame,
                        );
                        if let Some(dock) = dock.as_deref_mut() {
                            dock.record_targeted(care_dock::Action::Pet, outcome, Some(rub.target), &frame.current);
                        }
                        if outcome == care_dock::Evidence::Queued {
                            if let Some(p) = runtime.runtime.world().entity(rub.id).map(|o| o.position) {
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
            if let Some(message) = update_lead(&mut hand, &mut runtime.runtime, &mouse, cursor, now) {
                let hints = settings.as_deref().is_none_or(|s| s.live_preview().gameplay.contextual_hints);
                if let Some(dock) = dock.as_deref_mut().filter(|_| hints) {
                    dock.garden_note(message);
                }
            }
        } else if runtime.runtime.world().led_creature().is_some() {
            runtime.runtime.stop_leading();
        }
        if hand.held.is_some() && runtime.runtime.world().player_held_object() != hand.held {
            clear_hold_state(&mut hand);
            hand.release_until = now + 0.18;
        }
        advance_restored_hold(&mut hand, window.focused, window.cursor_position());
        let preserve_unentered_hold =
            !window.focused && !esc && hand.held.is_some_and(|id| hand.is_unentered_restored_hold(id));
        let cancel = (!window.focused && !preserve_unentered_hold) || esc || hand.carry.released(&mouse, carry_cursor);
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
                let pointer_ground = hand.carry_ground(carry_cursor).map(|p| Vec3f::new(p.x, p.y, p.z));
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
                // Motion can arrive in the same frame as release. Validate
                // the final sample, including when it moved off valid ground.
                if native_island
                    && natural_drop
                    && scoped_prey.is_none()
                    && hand.carry.needs_final_aim(&mouse)
                    && !runtime.runtime.world().player_holds_original_chime()
                {
                    // A pinned item can receive its first aim on the set-down click.
                    if hand.pickup.is_none() {
                        if let Some(item) = hand.held.and_then(|id| runtime.runtime.world().entity(id)) {
                            hand.remember_pickup(item);
                        }
                    }
                    hand.placement_valid =
                        Some(pointer_ground.is_some_and(|p| runtime.runtime.move_player_hold(p).is_ok()));
                }
                let drop_decision = native_drop_decision(
                    native_island,
                    natural_drop,
                    matches!(&reopened, ReopenedChimeEnd::Native(_)),
                    hand.placement_valid,
                    &mut hand.awaiting_valid_drop,
                    mouse.just_pressed(MouseButton::Left) || mouse.just_pressed(MouseButton::Right),
                );
                if drop_decision == NativeDropDecision::Proceed {
                    let flick = if native_island && natural_drop { hand.take_flick(&mouse, now) } else { None };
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
                            recover_denied_release(&mut hand, runtime.runtime.world());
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
                    if native_island && hand.deliberate_drop(&mouse, natural_drop) {
                        if let (Some(id), Some((key, from)), Some(dock)) =
                            (released.filter(|&id| hand.held == Some(id)), hand.pickup, dock.as_deref_mut())
                        {
                            dock.produce_set_down(runtime.runtime.world(), id, key, from);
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
                        let w = runtime.runtime.world();
                        #[cfg(feature = "production-voxel-frontend")]
                        if natural_drop {
                            if let Some(kiln) = stations.kiln.as_mut() {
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
                } else {
                    hand.restored_hold = None;
                }
            }
            hand.pressed = None;
            hand.pending_pluck = None;
        } else if let Some((target, started, press)) = hand.pressed {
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
                    // At a low angle even a small fruit projects far beyond
                    // its base. Lift in place until the player actually drags.
                    let origin = runtime.runtime.world().entity(id).map(|o| o.position);
                    if runtime.runtime.begin_player_hold(id).is_ok() {
                        hand.held = Some(id);
                        hand.flick = None;
                        let world = runtime.runtime.world();
                        hand.lifted_from = None;
                        if world.island_dressing_state().is_some()
                            && terrain_prey_hold(Some(id), world).is_none()
                            && !world.player_holds_original_chime()
                        {
                            hand.lifted_from = origin.map(|p| (press, Vec3::new(p.x, p.y, p.z)));
                        }
                        hand.carry = CarryGesture::Left;
                        hand.restored_hold = None;
                        hand.pending_menu_cancel = false;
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
            // A bed is also a ground selection. Give an ordinary click time
            // to end before picking, retaining Short and Instant hand timing.
            let timing =
                settings.as_deref().map(|s| s.live_preview().accessibility.hold_to_grab_timing).unwrap_or_default();
            if mouse.pressed(MouseButton::Right)
                || window.cursor_position().is_none()
                || ripe_garden_tile(selection.hovered, Some(runtime.runtime.world())) != Some(tile)
            {
                hand.pending_pluck = None;
            } else if hand.held.is_none() && now - started >= timing.delay_seconds(false) {
                hand.pending_pluck = None;
                if let Ok(receipt) = runtime.runtime.tend_player_orchard(tile) {
                    if let alife_world::orchard::OrchardReceipt::Picked(fruit_id) = receipt {
                        if runtime.runtime.begin_player_hold(fruit_id).is_ok() {
                            hand.carry = CarryGesture::Left;
                            hand.held = Some(fruit_id);
                            hand.flick = None;
                            hand.restored_hold = None;
                            hand.pending_menu_cancel = false;
                            hand.awaiting_valid_drop = false;
                            // As with loose fruit, don't project a stationary
                            // hand through the plant, behind the raised bed.
                            let world = runtime.runtime.world();
                            hand.lifted_from = window.cursor_position().and_then(|p| {
                                world.island_dressing_state()?;
                                let at = world.entity(fruit_id)?.position;
                                Some((p, Vec3::new(at.x, at.y, at.z)))
                            });
                        }
                    }
                    if let Some(dock) = dock.as_deref_mut() {
                        orchard::show_tending(dock, runtime.runtime.world(), tile, receipt);
                    }
                    if let Some(frame) = frame.as_deref_mut() {
                        frame.refresh_world_objects(runtime.runtime.world());
                    }
                } else if let Some(dock) = dock.as_deref_mut() {
                    dock.garden_note("Couldn't pick the pear. Try clearing space beside the bed.");
                }
            }
        }
        if hand.held.is_some() {
            hand.direct_prey_aim = None;
            // Only a new aim can move a saved or interrupted hold.
            if hand.restored_hold.is_none() && !matches!(hand.carry, CarryGesture::Suspended(_)) {
                hand.placement_valid = Some(false);
                if REOPENED_CHIME_COMMIT_REVIEW {
                    if let Some(grip) = hand.reopened_chime.as_mut() {
                        grip.direct = None;
                    }
                }
                let carry_ground = hand.carry_ground(carry_cursor);
                if let Some(p) = carry_ground.filter(|_| allows_held_motion(&mut hand, window.cursor_position())) {
                    let desired = Vec3f::new(p.x, p.y, p.z);
                    let terrain_bound = runtime.runtime.world().terrain().is_some();
                    let held = hand.held.and_then(|id| runtime.runtime.world().entity(id));
                    let current = held.map(|o| o.position);
                    if runtime.runtime.world().player_holds_original_chime() {
                        submit_chime_direct_aim(&mut hand, desired, |aim| runtime.runtime.move_player_hold(aim));
                    } else if runtime.runtime.world().island_dressing_state().is_some() {
                        if let Some(item) = held {
                            hand.remember_pickup(item);
                        }
                        let accepted = runtime.runtime.move_player_hold(desired).is_ok();
                        hand.placement_valid = Some(accepted);
                        hand.direct_prey_aim =
                            terrain_prey_hold(hand.held, runtime.runtime.world()).and_then(|(id, pose)| {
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
        }
        #[cfg(feature = "production-voxel-frontend")]
        if hand.can_point_at_station(now)
            && !mouse.any_pressed([MouseButton::Left, MouseButton::Right])
            && !mouse.any_just_released([MouseButton::Left, MouseButton::Right])
            && !dock.as_deref().is_some_and(care_dock::State::owns_ground_press)
            && !ux.as_deref().is_some_and(|s| s.pending_food_move.is_some())
            && terrain.as_ref().is_some_and(|s| island::is_v2(&s.0))
        {
            hand.station_front = frame.as_deref().and_then(|f| {
                stations.hover(window, runtime.runtime.world(), &hand, selection.hovered, &f.current, &surface)
            });
        }
        let contact = hand
            .leading
            .or_else(|| contact_id(&hand))
            .or_else(|| hand.rub.map(|r| r.id))
            .or_else(|| hand.stroke.map(|(id, _)| id))
            .or_else(|| selection.hovered.and_then(|t| t.stable_id));
        hand.ground_hover = contact.is_none();
        hand.round_carry = hand
            .held
            .and_then(|id| runtime.runtime.world().entity(id))
            .is_some_and(|o| o.kind == WorldObjectKind::Ball);
        hand.grip_radius = if hand.leading.is_some() {
            0.035
        } else {
            contact.and_then(|id| runtime.runtime.world().entity(id)).map_or(0., |o| o.radius)
        };
        hand.position = if let Some(id) = contact {
            runtime.runtime.world().entity(id).map(|object| {
                let scale = creatures.iter().find(|(v, _)| v.stable_id == id).map_or(Vec3::ONE, |(_, tf)| tf.scale);
                object_contact_position(object, runtime.runtime.world().terrain().is_some(), &surface, scale)
            })
        } else {
            hand.ground
        };
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(ball) = hand
            .held
            .filter(|&id| {
                runtime
                    .runtime
                    .world()
                    .island_care(id)
                    .is_some_and(|c| c.kind == alife_world::island_dressing::IslandCareKind::Egg)
            })
            .and_then(|id| runtime.runtime.world().entity(id))
        {
            let center =
                live_food_projection::care_object_center(ball, runtime.runtime.world().terrain().is_some(), &surface);
            hand.position = Some(center + Vec3::Y * live_food_projection::CLAY_OFFSET);
            hand.grip_radius = live_food_projection::CLAY_RADIUS;
            hand.round_carry = true;
        }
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
        // Keep the contact on the pick ray. Only the wrist, finger curl and
        // distance from the camera have inertia, never the mouse coordinates.
        let aim = pose.transform_point(POSE_CONTACTS[state]);
        let change = state != self.state;
        if self.size == 0. || dt <= 0. || dt > 0.25 {
            self.size = pose.scale.x;
            self.turn = pose.rotation;
            self.pivot = POSE_CONTACTS[state];
            self.from = self.pivot;
            self.transition = 1.;
            self.swing = Vec2::ZERO;
        } else if change {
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
        // The joints ease into a new pose around this frame's contact. A
        // world-space lerp here trails a fast drag and jumps on camera cuts.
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

// A raised fruit can project into the eaves or out above the viewport while
// the placement ring is still well inside it. Ease only that upper part of
// the carry into the foreground. The pick ray, ring and physical root stay put.
fn food_grip_view(camera: &Transform, projection: &Projection, center: Vec3, extent: f32) -> Option<(Vec3, f32)> {
    let offset = center - camera.translation;
    let depth = offset.dot(*camera.forward());
    let height = offset.dot(*camera.up()) / extent;
    if height <= 0.27 || depth <= 0. || !height.is_finite() {
        return None;
    }
    // Keep some vertical travel even at the edge. Leave the top sixth clear
    // for the wrist and captions, and clear nearby timbers along the sightline.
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
    transforms: Query<'w, 's, &'static mut Transform, (Without<GodHand>, Without<Fvr03ProductionVoxelCamera>)>,
    food: Query<'w, 's, (Entity, &'static ChildOf, &'static live_food_projection::FoodArt)>,
    last_food: Local<'s, Option<Entity>>,
}

impl HandParts<'_, '_> {
    // Restore on release, pointer capture or a camera change even if the
    // authoritative projection skipped an unchanged frame.
    fn restore_food(&mut self) {
        let Some(entity) = self.last_food.take() else { return };
        if let (Ok((_, _, model)), Ok(mut pose)) = (self.food.get(entity), self.transforms.get_mut(entity)) {
            pose.set_if_neq(model.local);
        }
    }

    fn show_food(&mut self, id: WorldEntityId, aim: Vec3, scale: f32) -> Option<()> {
        let (entity, parent, model) = self.food.iter().find(|(_, _, model)| model.id == id)?;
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
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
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
    let drag = hand.dragged_ground();
    // A background screenshot has no focused OS window. Menu input stays
    // captured, but the requested marker may render over the unobscured island.
    let hidden_review = review.is_some() && windows.single().is_ok_and(|(w, _)| !w.visible && !w.focused);
    // Text entry and family panels own the pointer too. Give them the normal
    // cursor instead of leaving the last 3D hand frozen over the listener.
    let menu_blocks_hand =
        if hidden_review { menu.as_deref().is_some_and(menu::is_open) } else { !menu::world_input_allowed(menu) };
    let contact = if shaping {
        pose.map(|(p, _)| p)
    } else if hidden_review && drag.is_none() && hand.position.is_none() {
        match (review.as_deref(), projection, pointer, terrain.as_deref()) {
            (Some(marker), Projection::Perspective(lens), Some((vp, _)), Some(ground))
                if vp.size().min_element() > 0.0 =>
            {
                let ray = hover_ray(camera, lens.fov, vp.size(), marker.0);
                ground_under_pointer(camera.translation, ray, &ground.0)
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
    let state = if let Some((_, state)) = pose {
        state
    } else if hand.held.is_some() || hand.leading.is_some() {
        3
    } else if time.elapsed_secs_f64() < hand.release_until {
        4
    } else if hand.pressed.is_some() || drag.is_some() {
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
    let mut hover = None;
    let free_hover = visible && !shaping && hand.stroke_target().is_none() && matches!(state, 0 | 1 | 4);
    if free_hover {
        if let (Projection::Perspective(lens), Some((viewport, cursor)), Some(point)) = (projection, pointer, contact) {
            let size = viewport.size();
            let uv = review.as_ref().map(|p| p.0).or_else(|| cursor.map(|pos| (pos - viewport.min) / size));
            if let Some(uv) = uv.filter(|uv| size.min_element() > 0.0 && uv.is_finite()) {
                let ray = hover_ray(camera, lens.fov, size, uv);
                let mut ground = hand.ground.unwrap_or(point);
                if let Some(terrain) = terrain.as_deref() {
                    let offset = ground - camera.translation;
                    let depth = offset.dot(*camera.forward());
                    if depth <= 0.0 || (ray * depth - offset).length_squared() > 1e-5 {
                        ground = ground_under_pointer(camera.translation, ray, &terrain.0).unwrap_or(ground);
                    }
                }
                let ground_depth = (ground - camera.translation).dot(*camera.forward());
                let span = 2. * (0.5 * lens.fov).tan();
                let scale = pointer_scale(span * ground_depth);
                let mut surface_pose = anchored_pose(camera.rotation, ground, scale, state);
                let rig = hands.iter().find_map(|(_, _, rig)| rig);
                clear_ground(&mut surface_pose, state, ground, rig, |p| surface.height(p));
                let lift = surface_pose.transform_point(POSE_CONTACTS[state]).y - ground.y;
                let floor = (ground_depth - lift / (-ray.y).max(0.12)).max(2. * lens.near);
                let lift = if state == 1 || (state == 4 && !hand.ground_hover) {
                    let near = body_hover_depth(
                        camera,
                        lens,
                        point,
                        station.is_none() && selection.hovered.is_some_and(|s| s.kind == StableVoxelRefKind::Creature),
                    );
                    (floor - near).max(0.)
                } else {
                    0.
                };
                // Ease away from objects too. The pick ray always comes
                // from this frame, even when the depth is still settling.
                // A distant backdrop can leave a large lift behind when the
                // pointer returns to the foreground. Keep the eased part
                // relative to the new depth so the palm can't fill the lens.
                // A solid wall cannot be crossed while easing in. Keep the
                // wrist and fingers blending, and ease back out as usual.
                wrist.hover_lift = if station.is_some() { lift } else { wrist.hover_lift.min(lift.max(0.35 * floor)) };
                let depth = (floor - wrist.lift(lift, dt)).max(2. * lens.near);
                hover = Some(anchored_pose(
                    camera.rotation,
                    camera.translation + ray * depth,
                    pointer_scale(span * depth),
                    state,
                ));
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
    let cursor = pointer.and_then(|(_, c)| c);
    if free_hover {
        if let (Projection::Orthographic(_), Some((view, _)), Some(ground)) =
            (projection, pointer, station.or(hand.ground))
        {
            let uv = review.as_ref().map(|p| p.0).or_else(|| cursor.map(|p| (p - view.min) / view.size()));
            if let Some(uv) = uv.filter(|uv| uv.is_finite() && view.height() > 0.) {
                let scale = pointer_scale(extent);
                let lift = if state == 1 || (state == 4 && !hand.ground_hover) {
                    (contact.unwrap_or(ground).y - ground.y).max(0.)
                } else {
                    0.
                };
                let rise = if station.is_some() { 0. } else { wrist.lift(lift, dt) };
                let aim = ortho_aim(camera, uv, extent, view.width() / view.height(), ground, scale, rise);
                hover = Some(anchored_pose(camera.rotation, aim, scale, state));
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
            *transform = pose_transform(camera.rotation, contact + stroke, extent, state);
            if hand.leading.is_some() {
                *transform = anchored_pose(camera.rotation, contact, pointer_scale(extent).min(0.31), state);
            }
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
                // Pivot on the solved tips through every intermediate pose.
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

/// The ordinary hand input system is skipped over UI and while sculpting.
/// Never let a mouse-up in those frames leave brain control suspended.
#[cfg(feature = "gpu-runtime")]
pub(super) fn release_interrupted_lead(world: &mut World) {
    let (has_lead, pending_cancel) = world
        .get_resource::<HandInteraction>()
        .map_or((false, false), |h| (h.leading.is_some(), h.pending_menu_cancel));
    let world_led = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .is_some_and(|r| r.runtime.world().led_creature().is_some());
    if !has_lead && !pending_cancel && !world_led {
        return;
    }
    let pressed = world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|m| m.pressed(MouseButton::Right));
    let focused = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .any(|w| w.focused && w.cursor_position().is_some());
    // Crossing the dock during a carry is intentional. A lead has no
    // destination there and must not keep walking to the last island hit.
    let playing = ordinary_world_input(world)
        && !world.get_resource::<care_dock::State>().is_some_and(care_dock::State::blocks_hud_shortcuts)
        && !world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        && !world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|c| c.blocks_world_shortcuts());
    let now = world.get_resource::<Time<bevy::time::Real>>().map_or(0.0, |t| t.elapsed_secs_f64());

    let mut refreshed = false;
    let mut release_error = None;
    let runtime_present = world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_some();
    if runtime_present {
        let mut handled = false;
        let _ = world.try_resource_scope(|world, mut hand: Mut<HandInteraction>| {
            handled = true;
            if let Some(mut r) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() {
                let (released, err) =
                    release_interrupted_lead_with_port(&mut hand, &mut r.runtime, pressed, focused, playing, now);
                refreshed = released;
                release_error = err;
            }
        });
        if !handled {
            if let Some(mut r) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() {
                r.runtime.stop_leading();
            }
        }
    } else if live_gpu_runtime_temporarily_absent(world) {
        // Capture can end before the worker returns. The orphan check will
        // retire the constraint on return, even with the button still down.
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
    if let Some(err) = release_error {
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.last_error = Some(err);
            ux.last_action = "Hand release failed; menu remains paused".into();
        }
    }
    if refreshed {
        let _ = world.try_resource_scope(|world, mut frame: Mut<LiveBrainPresentationFrameResource>| {
            if let Some(runtime) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
                frame.refresh_world_objects(runtime.runtime.world());
            }
        });
    }
}

pub(super) fn cancel_for_menu(world: &mut World) {
    #[cfg(not(feature = "gpu-runtime"))]
    if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
        clear_transient_gestures(&mut hand);
        clear_hold_state(&mut hand);
        hand.leading = None;
    }

    #[cfg(feature = "gpu-runtime")]
    {
        if live_gpu_runtime_temporarily_absent(world) {
            if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
                clear_transient_gestures(&mut hand);
                if keep_reopened_chime_on_menu(&mut hand) {
                    return;
                }
                if hand.leading.is_none() && hand.held.is_some_and(|id| hand.is_unentered_restored_hold(id)) {
                    return;
                }
                if hand.held.is_some() || hand.leading.is_some() {
                    hand.pending_menu_cancel = true;
                } else {
                    clear_hold_state(&mut hand);
                    hand.pending_menu_cancel = false;
                }
            }
            return;
        }
        let runtime_present = world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_some();
        if !runtime_present {
            if let Some(mut hand) = world.get_resource_mut::<HandInteraction>() {
                clear_transient_gestures(&mut hand);
                hand.leading = None;
                hand.lead_origin = None;
                hand.pending_menu_cancel = false;
                if keep_reopened_chime_on_menu(&mut hand) {
                    return;
                }
                clear_hold_state(&mut hand);
            }
            return;
        }

        let mut outcome = CancelForMenuOutcome::Cleared { released: false };
        let mut had_hand = false;
        let _ = world.try_resource_scope(|world, mut hand: Mut<HandInteraction>| {
            had_hand = true;
            if let Some(mut runtime) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() {
                outcome = cancel_for_menu_with_port(&mut hand, &mut runtime.runtime);
            }
        });
        if !had_hand {
            if let Some(mut runtime) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() {
                runtime.runtime.stop_leading();
            }
        }
        match outcome {
            CancelForMenuOutcome::Cleared { released: true } => {
                let _ = world.try_resource_scope(|world, mut frame: Mut<LiveBrainPresentationFrameResource>| {
                    if let Some(runtime) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
                        frame.refresh_world_objects(runtime.runtime.world());
                    }
                });
            }
            CancelForMenuOutcome::ReleaseFailed(error) => {
                if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
                    ux.last_error = Some(error);
                    ux.last_action = "Hand release failed; menu remains paused".into();
                }
            }
            CancelForMenuOutcome::Cleared { released: false } | CancelForMenuOutcome::PreservedRestoredHold => {}
        }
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
    fn orthographic_hover_lifts_along_the_cursor_ray_and_wrist_blends_without_lateral_jump() {
        let camera = Transform::from_xyz(5., 15., -30.).looking_at(Vec3::ZERO, Vec3::Y);
        let uv = Vec2::new(0.35, 0.62);
        let mut wrist = Wrist::default();
        for step in 0..18 {
            let mix = step as f32 / 17.;
            let aim = ortho_aim(&camera, uv, 10., 2., Vec3::ZERO, 0.5, mix * 3.);
            let xy = (camera.rotation.inverse() * (aim - camera.translation)).truncate();
            assert!(xy.distance(Vec2::new(-3., -1.2)) < 0.0001);
            let state = usize::from(step != 0);
            let mut pose = anchored_pose(camera.rotation, aim, 0.5, state);
            let previous = wrist.pivot;
            wrist.place(&mut pose, state, Some(uv * 1000.), 1. / 60., mix, true);
            assert!(pose.transform_point(wrist.pivot).distance(aim) < 1e-4);
            if step > 0 {
                assert!(previous.distance(wrist.pivot) < 0.025);
            }
        }
        assert!(wrist.pivot.distance(POSE_CONTACTS[1]) < 1e-5);
    }

    #[test]
    fn hover_settles_in_both_directions_and_between_different_height_objects() {
        let mut wrist = Wrist { size: 0.5, ..default() };
        let dt = 1. / 60.;
        let rise = wrist.lift(1., dt);
        assert!(rise > 0. && rise < 0.4);
        let high = wrist.lift(2., dt);
        assert!(high > rise && high < 1.);
        let release = wrist.lift(0., dt);
        assert!(release < high && release > rise);
        for _ in 0..30 {
            wrist.lift(0., dt);
        }
        assert!(wrist.hover_lift < 0.001);
    }

    #[test]
    fn a_click_keeps_the_cursor_but_an_active_rub_stays_on_the_crown_across_the_centre() {
        let id = WorldEntityId(7);
        let mut hand = HandInteraction {
            rub: Some(FurRub::start(target(StableVoxelRefKind::Creature, Some(id)), id, 200., 0.)),
            ..default()
        };
        assert!(!hand.is_stroking(id));
        assert!(!hand.rub.as_mut().unwrap().advance(202., 0.1));
        assert_eq!(hand.stroke_target(), None);
        assert!(!hand.rub.as_mut().unwrap().advance(230., 0.5));
        assert_eq!(hand.stroke_target(), Some(id));
        assert!(hand.rub.as_mut().unwrap().advance(200., 1.0));
        assert!(hand.is_stroking(id));
        assert!(!hand.is_stroking(WorldEntityId(8)));
        hand.rub = None;
        assert_eq!(hand.stroke_target(), None);
    }

    #[test]
    fn fine_motion_strokes_and_fast_grips_keep_their_contact() {
        let id = WorldEntityId(7);
        let mut rub = FurRub::start(target(StableVoxelRefKind::Creature, Some(id)), id, 200., 0.);
        for i in 1..=32 {
            assert!(!rub.advance(200. + i as f32, i as f64 / 32.));
        }
        assert!(!rub.advance(231., 1.01));
        assert!(rub.advance(230., 1.02));
        assert!(!rub.advance(232., 1.03));

        let mut wrist = Wrist::default();
        for (step, state) in [0, 1, 2, 3, 3, 4, 0].into_iter().enumerate() {
            let at = Vec3::new(20. + step as f32, 7., -4.);
            let mut pose = anchored_pose(Quat::IDENTITY, at, 0.4, state);
            wrist.place(&mut pose, state, Some(Vec2::X * step as f32 * 15.), 1. / 120., 1., true);
            assert!(pose.transform_point(wrist.pivot).distance(at) < 1e-4);
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn lead_ground_requires_a_drag_and_ends_on_release() {
        let mut hand = HandInteraction {
            leading: Some(WorldEntityId(1)),
            lead_origin: Some(Vec2::ZERO),
            ground: Some(Vec3::Z),
            ..default()
        };
        assert_eq!(hand.lead_ground(None), None);
        assert_eq!(hand.lead_ground(Some(Vec2::X * 2.9)), None);
        assert_eq!(hand.lead_ground(Some(Vec2::X * 3.)), Some(Vec3::Z));
        hand.leading = None;
        assert_eq!(hand.lead_ground(Some(Vec2::X * 3.)), None);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn crop_notice_requires_a_new_drop_edge_and_the_original_support() {
        let mut hand = HandInteraction { placement_valid: Some(true), ..default() };
        let mut mouse = ButtonInput::default();
        assert!(hand.carry.released(&mouse, None));
        assert!(!hand.deliberate_drop(&mouse, true));
        mouse.press(MouseButton::Left);
        mouse.release(MouseButton::Left);
        assert!(hand.deliberate_drop(&mouse, true));
        assert!(!hand.deliberate_drop(&mouse, false), "Escape or focus loss");
        hand.placement_valid = Some(false);
        assert!(!hand.deliberate_drop(&mouse, true));
        let mut scene = alife_world::HeadlessScenarioBuilder::new(17).food("fruit", Vec3f::ZERO, 0.5).build().unwrap();
        // The production Island lifts along Y. A flat scenario lifts along Z,
        // which is one of the two ground coordinates used by the crop prompt.
        scene.enable_terrain_for_new_game(alife_world::island_terrain(), Vec3f::new(90., 0., 193.)).unwrap();
        let id = scene.entity_id("fruit").unwrap();
        let initial = scene.entity(id).unwrap();
        let from = Vec2::new(initial.position.x, initial.position.z);
        let key = initial.tracking_key;
        scene.begin_player_hold(id).unwrap();
        hand.remember_pickup(scene.entity(id).unwrap());
        let at = [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y]
            .into_iter()
            .map(|direction| from + direction)
            .find(|p| scene.terrain().unwrap().walkable(p.x, p.y))
            .unwrap();
        let held = scene.move_player_hold(Vec3f::new(at.x, 0., at.y)).unwrap();
        assert_eq!(Vec2::new(held.x, held.z), at);
        hand.remember_pickup(scene.entity(id).unwrap());
        assert_eq!(hand.pickup, Some((key, from)));
        hand.stored();
        assert!(hand.pickup.is_none());
        hand.pin(id);
        hand.placement_valid = Some(true);
        mouse.clear();
        assert!(!hand.deliberate_drop(&mouse, true));
        mouse.press(MouseButton::Right);
        assert!(hand.deliberate_drop(&mouse, true));
        hand.pending_menu_cancel = true;
        assert!(!hand.deliberate_drop(&mouse, true));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn loose_pickup_stays_put_then_validates_the_release_frame() {
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .food("fruit", Vec3f::ZERO, 0.5)
            .obstacle("rock", Vec3f::new(4., 0., 0.), 0.8)
            .build()
            .unwrap();
        let id = world.entity_id("fruit").unwrap();
        world.begin_player_hold(id).unwrap();
        let start = Vec2::new(300., 200.);
        let mut hand = HandInteraction {
            held: Some(id),
            ground: Some(Vec3::new(10., 0., 0.)),
            lifted_from: Some((start, Vec3::ZERO)),
            ..default()
        };
        let mut mouse = ButtonInput::default();
        assert!(!hand.begin_ground_drag(target(StableVoxelRefKind::Resource, Some(id)), start));
        assert_eq!(hand.press_cursor.take(), Some(start));
        mouse.press(MouseButton::Left);
        assert_eq!(hand.carry_ground(Some(start + Vec2::X)), Some(Vec3::ZERO));
        assert!(!hand.carry.needs_final_aim(&mouse));
        let drag = start + Vec2::X * 80.;
        hand.ground = Some(Vec3::X);
        assert_eq!(hand.carry_ground(Some(drag)), Some(Vec3::X));
        world.move_player_hold(Vec3f::new(1., 0., 0.)).unwrap();
        mouse.clear();
        mouse.release(MouseButton::Left);
        hand.ground = Some(Vec3::X * 4.);
        assert!(hand.carry.released(&mouse, Some(drag + Vec2::X * 90.)));
        assert!(hand.carry.needs_final_aim(&mouse));
        let p = hand.carry_ground(Some(drag + Vec2::X * 90.)).unwrap();
        let valid = world.move_player_hold(Vec3f::new(p.x, p.y, p.z)).is_ok();
        assert_eq!(
            native_drop_decision(true, true, false, Some(valid), &mut hand.awaiting_valid_drop, false),
            NativeDropDecision::DeferAndTrack
        );
        assert_eq!(world.player_held_object(), Some(id));
        assert!(hand.carry_ground(None).is_none());
    }

    #[test]
    fn shift_pickup_can_drag_or_stay_pinned_until_the_next_click() {
        let mut mouse = ButtonInput::default();
        mouse.press(MouseButton::Right);
        let mut carry = CarryGesture::Right(Vec2::ZERO);
        assert!(!carry.released(&mouse, Some(Vec2::new(0., 21.))));
        mouse.release(MouseButton::Right);
        assert!(carry.released(&mouse, Some(Vec2::new(0., 21.))));
        assert!(!carry.released(&mouse, Some(Vec2::new(0., 1.))));
        assert!(matches!(carry, CarryGesture::Pinned));
        mouse.clear();
        assert!(!carry.released(&mouse, Some(Vec2::new(27., 61.))));
        mouse.press(MouseButton::Left);
        assert!(carry.released(&mouse, Some(Vec2::new(27., 61.))));
    }

    #[test]
    fn zoom_out_reduces_screen_size_without_losing_the_hand_or_moving_the_grip() {
        let grip = Vec3::new(91.0, 6.0, 178.0);
        let lens = bevy::camera::PerspectiveProjection::default();
        for (extent, fraction) in [(2.5, 1.0), (9.8, 1.0), (39.2, 0.5), (156.8, 0.25), (1600.0, 0.2)] {
            for (state, anchor) in POSE_CONTACTS.into_iter().enumerate() {
                let pose = pose_transform(Quat::IDENTITY, grip, extent, state);
                let scale = extent * fraction / 24.0;
                assert!((pose.scale.x - scale).abs() < 1e-5);
                if matches!(state, 2 | 3) {
                    assert!(pose.transform_point(anchor).distance(grip) < 1e-4);
                }
            }
            let depth = extent / (2.0 * (lens.fov * 0.5).tan());
            let cam = Transform::from_translation(grip + Vec3::Z * (depth + 0.82));
            assert!((body_hover_depth(&cam, &lens, grip, true) - depth).abs() < 0.0002);
        }
    }

    #[test]
    fn food_grip_keeps_normal_contacts_and_orthographic_size() {
        let eye = Transform::from_xyz(0., 0., 10.);
        let lens = Projection::Orthographic(OrthographicProjection::default_3d());
        let center = Vec3::new(1., 0., 0.);
        assert!(food_grip_view(&eye, &lens, center, 6.).is_none());
        assert!(food_grip_view(&eye, &Projection::Perspective(default()), center, 6.).is_none());
        let (aim, scale) = food_grip_view(&eye, &lens, center.with_y(2.8), 6.).unwrap();
        assert_eq!((aim.x, scale), (center.x, 1.));
        assert!(aim.z > 0. && (1.6..2.).contains(&aim.y));
    }

    #[test]
    fn raised_food_and_grip_clear_the_top_edge_without_moving_the_drop() {
        use bevy::camera::CameraProjection;
        use live_food_projection::{FoodArt, LiveCareObject};

        let size = Vec2::new(1920., 1080.);
        let camera = Transform::from_xyz(0.3, 5., 6.).looking_at(Vec3::ZERO, Vec3::Y);
        let lens = PerspectiveProjection { fov: 0.68, near: 0.08, aspect_ratio: size.x / size.y, ..default() };
        let clip = lens.get_clip_from_view() * camera.to_matrix().inverse();
        let pixel = |p| (clip.project_point3(p).truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5)) * size;
        let ground = Vec3::new(-1., 0., -2.2);
        let center = ground + Vec3::Y * 1.60;
        assert!(pixel(center).y < 100.);
        let mut world = World::new();
        world.init_resource::<Time<bevy::time::Real>>();
        world.insert_resource(Fvr03ProductionVoxelSelectionResource { selected: None, hovered: None });
        world.insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 1.));
        let mut window = Window { focused: true, ..default() };
        window.resolution.set(size.x, size.y);
        window.set_cursor_position(Some(pixel(ground)));
        world.spawn((window, PrimaryWindow, CursorOptions::default()));
        world.spawn((
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
            camera,
            Projection::Perspective(lens),
        ));
        let id = WorldEntityId(11);
        world.insert_resource(HandInteraction {
            position: Some(center),
            ground: Some(ground),
            held: Some(id),
            placement_valid: Some(true),
            ..default()
        });
        let hand = world.spawn((GodHand, Transform::default(), Visibility::Hidden)).id();
        let physical = Transform::from_translation(center).with_rotation(Quat::from_rotation_x(0.4));
        let root = world.spawn((LiveCareObject(id), physical)).id();
        let local = Transform::from_xyz(0., -0.3, 0.).with_scale(Vec3::new(1.02, 0.96, 1.02));
        let pivot = local.compute_affine().inverse().transform_point3(Vec3::ZERO);
        let fruit = world.spawn((ChildOf(root), FoodArt { id, local }, local)).id();
        for _ in 0..3 {
            world.run_system_cached(animate).unwrap();
            let grip = world.get::<Transform>(hand).unwrap().transform_point(POSE_CONTACTS[3]);
            let model = physical.transform_point(world.get::<Transform>(fruit).unwrap().transform_point(pivot));
            assert!(model.distance(grip) < 1e-4);
            assert!((pixel(grip).x - pixel(center).x).abs() < 0.1);
            assert!((180.0..pixel(ground).y - 45.).contains(&pixel(grip).y));
            assert!(camera.translation.distance(grip) < camera.translation.distance(center) - 2.);
            assert_eq!(world.get::<Transform>(root), Some(&physical));
            let contact = world.resource::<HandInteraction>();
            assert_eq!(
                (contact.position, contact.ground, contact.placement_valid),
                (Some(center), Some(ground), Some(true))
            );
        }
        world.resource_mut::<HandInteraction>().held = None;
        world.run_system_cached(animate).unwrap();
        assert_eq!(world.get::<Transform>(fruit), Some(&local));
    }

    #[test]
    fn poses_portrait_hover_and_ground_clearance_stay_anchored() {
        use bevy::camera::{CameraProjection, PerspectiveProjection};
        let point = Vec3::new(4.0, 1.0, -2.0);
        for degrees in 0..=90 {
            let pitch = -(degrees as f32).to_radians();
            let camera = Quat::from_rotation_y(1.2) * Quat::from_rotation_x(pitch);
            for (state, anchor) in POSE_CONTACTS.into_iter().enumerate() {
                let pose = pose_transform(camera, point, 9.0, state);
                let dorsal = pose.rotation * Vec3::NEG_Z;
                assert!(dorsal.y > 0.79, "wrist turned away from the ground");
                assert!(dorsal.dot(camera * Vec3::Z) > 0.44, "edge-on palm at {degrees} degrees");
                let lift = if matches!(state, 2 | 3) { 0.0 } else { 0.108 };
                assert!(pose.transform_point(anchor).distance(point + Vec3::Y * lift) < 1e-5);
            }
        }
        // Ground clearance preserves X/Z aim while keeping fingers & wrist above slope
        let ground = Vec3::new(3.0, 7.0, -2.0);
        let original = pose_transform(Quat::from_rotation_y(1.4), ground, 30.0, 0);
        let height = |at: Vec3| ground.y + (at - ground).dot(Vec3::X) * 0.65;
        let mut cleared = original;
        clear_ground(&mut cleared, 0, ground, None, |at| Some(height(at)));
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
    fn hidden_capture_projects_only_an_explicit_review_cursor_onto_the_island() {
        use bevy::camera::{CameraProjection, PerspectiveProjection};
        let mut world = World::new();
        world.init_resource::<Time<bevy::time::Real>>();
        world.init_resource::<ButtonInput<KeyCode>>();
        world.init_resource::<ButtonInput<MouseButton>>();
        world.init_resource::<menu::MenuState>();
        world.init_resource::<HandInteraction>();
        world.insert_resource(Fvr03ProductionVoxelSelectionResource { selected: None, hovered: None });
        world.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_terrain()));
        world.insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 1.0));
        let mut window = Window { focused: false, visible: false, ..default() };
        window.resolution.set(1280.0, 720.0);
        let size = window.size();
        let primary = world.spawn((window, PrimaryWindow, CursorOptions::default())).id();
        menu::handle_input(&mut world);
        assert!(menu::is_captured(world.resource::<menu::MenuState>()));
        let camera = Transform::from_xyz(104.0, 15.2, 209.1).looking_at(Vec3::new(102.0, 10.0, 183.0), Vec3::Y);
        let lens = PerspectiveProjection { fov: 0.92, aspect_ratio: size.x / size.y, near: 0.12, ..default() };
        let clip = lens.get_clip_from_view() * camera.to_matrix().inverse();
        world.spawn((
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
            camera,
            Projection::Perspective(lens),
        ));
        let root = world.spawn((GodHand, Transform::default(), Visibility::Hidden)).id();
        world.run_system_cached(animate).unwrap();
        assert_eq!(*world.get::<Visibility>(root).unwrap(), Visibility::Hidden);
        let uv = Vec2::new(0.394, 0.68);
        world.insert_resource(graphics_capture::ReviewPointer(uv));
        world.run_system_cached(animate).unwrap();
        assert_ne!(*world.get::<Visibility>(root).unwrap(), Visibility::Hidden);
        let tip = clip.project_point3(world.get::<Transform>(root).unwrap().transform_point(POSE_CONTACTS[0]));
        let actual = tip.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5);
        assert!(((actual - uv) * size).length() < 0.1);
        let interaction = world.resource::<HandInteraction>();
        assert!(interaction.position.is_none() && interaction.ground.is_none() && interaction.held.is_none());
        assert!(world.get::<CursorOptions>(primary).unwrap().visible);
        assert!(menu::is_captured(world.resource::<menu::MenuState>()));
        world.get_mut::<Window>(primary).unwrap().visible = true;
        world.run_system_cached(animate).unwrap();
        assert_eq!(*world.get::<Visibility>(root).unwrap(), Visibility::Hidden);
        world.get_mut::<Window>(primary).unwrap().visible = false;
        world.remove_resource::<graphics_capture::ReviewPointer>();
        world.run_system_cached(animate).unwrap();
        assert_eq!(*world.get::<Visibility>(root).unwrap(), Visibility::Hidden);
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
        let previous = world.spawn_player_food(Vec3f::new(5., 0., 5.), alife_world::FoodVariety::SweetRoot).unwrap();
        let receipt = world.tend_orchard(tile).unwrap();
        let alife_world::orchard::OrchardReceipt::Picked(pear) = receipt else { panic!("expected ripe pear") };
        assert_ne!(previous, pear);
        assert_eq!(world.last_player_gift(), Some(pear));
        assert_eq!(ripe_garden_tile(Some(tile_ref), Some(&world)), None);

        #[cfg(feature = "gpu-runtime")]
        {
            let mut dock = care_dock::State::default();
            dock.last_gift = Some(previous);
            orchard::show_tending(&mut dock, &world, tile, receipt);
            assert_eq!(dock.last_gift, Some(pear));
            assert_eq!(dock.garden_effect, Some((tile, receipt)));
            world.begin_player_hold(pear).unwrap();
            world.release_player_hold().unwrap();
            let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: None };
            field_signs::glass::look(&world, None, &mut dock, &mut follow);
            assert_eq!(dock.hand_focus.unwrap().gift, Some(pear));
        }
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

        // Escape (natural_drop = false) cancels recovery cleanly without stall.
        awaiting_valid_drop = true;
        assert_eq!(
            native_drop_decision(true, false, false, Some(false), &mut awaiting_valid_drop, false),
            NativeDropDecision::Proceed
        );
        assert!(!awaiting_valid_drop);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn only_an_owned_right_release_names_the_creature_and_stops_the_walk() {
        let mut scene = alife_world::HeadlessScenarioBuilder::new(4108)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .build()
            .unwrap();
        let id = scene.entity_id("walker").unwrap();
        let cursor = Some(Vec2::X * 20.);
        let mut mouse = ButtonInput::default();
        mouse.press(MouseButton::Right);
        mouse.clear();
        let start = |w: &mut alife_world::HeadlessWorld| {
            assert!(w.lead_by_hand(id, Vec3f::new(4., 0., 0.)));
            HandInteraction {
                leading: Some(id),
                lead_origin: Some(Vec2::ZERO),
                ground: Some(Vec3::X * 4.),
                ..default()
            }
        };

        let mut hand = start(&mut scene);
        assert_eq!(update_lead(&mut hand, &mut scene, &mouse, cursor, 0.), None);
        assert_eq!(scene.led_creature(), Some(id));
        // The body is still eligible, but the constraint has ended.
        scene.stop_leading();
        assert_eq!(update_lead(&mut hand, &mut scene, &mouse, cursor, 1.), None);
        assert!(hand.leading.is_none() && hand.lead_origin.is_none() && scene.led_creature().is_none());

        mouse.release(MouseButton::Right);
        let mut hand = start(&mut scene);
        assert_eq!(update_lead(&mut hand, &mut scene, &mouse, None, 2.), None);
        assert!(hand.leading.is_none() && scene.led_creature().is_none());

        let mut hand = start(&mut scene);
        scene.stop_leading();
        assert_eq!(update_lead(&mut hand, &mut scene, &mouse, cursor, 2.), None);

        let mut hand = start(&mut scene);
        scene.rename_agent(id, "Fern").unwrap();
        let before = scene.entity(id).unwrap().position;
        assert_eq!(update_lead(&mut hand, &mut scene, &mouse, cursor, 3.).as_deref(), Some("You let go of Fern."));
        assert!(hand.leading.is_none() && hand.lead_origin.is_none() && scene.led_creature().is_none());
        assert_eq!(update_lead(&mut hand, &mut scene, &mouse, cursor, 3.), None);
        scene.try_advance_tick().unwrap();
        assert_eq!(scene.entity(id).unwrap().position, before);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn interrupted_carry_ignores_refocus_and_late_release_until_a_new_click() {
        use bevy::input::{
            mouse::{mouse_button_input_system, MouseButtonInput},
            ButtonState,
        };
        use bevy::window::{WindowEvent, WindowFocused};

        for (button, label) in
            [(MouseButton::Right, "walker"), (MouseButton::Left, "fruit"), (MouseButton::Left, "ball")]
        {
            let mut scene = alife_world::HeadlessScenarioBuilder::new(17)
                .agent("walker", OrganismId(1), Vec3f::ZERO)
                .food("fruit", Vec3f::new(2., 0., 0.), 0.5)
                .toy("ball", Vec3f::new(4., 0., 0.), true)
                .build()
                .unwrap();
            let id = scene.entity_id(label).unwrap();
            let mut hand = HandInteraction {
                held: Some(id),
                carry: if button == MouseButton::Right { CarryGesture::Right(Vec2::ZERO) } else { CarryGesture::Left },
                flick: Some((Vec2::X, 1.)),
                resume_follow_after_drop: button == MouseButton::Right,
                placement_valid: Some(true),
                ..default()
            };
            hand.remember_pickup(scene.entity(id).unwrap());
            let pickup = hand.pickup;
            scene.begin_player_hold(id).unwrap();
            let before = scene.canonical_signature_digest().unwrap();

            let mut app = App::new();
            app.add_message::<WindowEvent>()
                .add_message::<MouseButtonInput>()
                .init_resource::<ButtonInput<MouseButton>>()
                .init_resource::<Time<bevy::time::Real>>()
                .insert_resource(hand)
                .add_systems(PreUpdate, mouse_button_input_system)
                .add_systems(Update, interrupt_pointer_on_exit);
            let window = app.world_mut().spawn(PrimaryWindow).id();
            let focus = |focused| WindowEvent::WindowFocused(WindowFocused { window, focused });
            let edge = |state| MouseButtonInput { window, button, state };
            app.world_mut().write_message(edge(ButtonState::Pressed));
            app.update();
            app.world_mut().write_message(focus(false));
            if button == MouseButton::Left {
                app.update();
                let mut h = app.world_mut().resource_mut::<HandInteraction>();
                assert!(suspend_interrupted_hand(&mut h, &scene, false, None));
            }
            // Shift carry loses and regains focus in one batch. No mouse-up yet.
            app.world_mut().write_message(focus(true));
            app.update();
            let mouse = app.world().resource::<ButtonInput<MouseButton>>();
            assert!(!mouse.pressed(button) && !mouse.just_released(button));
            let cursor = Some(Vec2::X * 200.);
            {
                let mut h = app.world_mut().resource_mut::<HandInteraction>();
                assert!(suspend_interrupted_hand(&mut h, &scene, true, cursor));
                assert_eq!(h.held, Some(id));
                assert_eq!(h.pickup, pickup);
                assert_eq!(h.resume_follow_after_drop, button == MouseButton::Right);
                assert!(h.flick.is_none() && h.placement_valid.is_none());
                assert_eq!(h.carry_hint(), Some("Click clear ground to set down."));
            }
            // The walker never delivers a button-up. The other cases deliver it late.
            if label != "walker" {
                app.world_mut().write_message(edge(ButtonState::Released));
            }
            app.update();
            let mouse = app.world().resource::<ButtonInput<MouseButton>>().clone();
            let mut h = app.world_mut().resource_mut::<HandInteraction>();
            assert!(!h.dragging_item() && !mouse.pressed(button));
            assert!(!suspend_interrupted_hand(&mut h, &scene, true, cursor));
            assert!(!h.carry.released(&mouse, cursor));
            assert!(matches!(h.carry, CarryGesture::Suspended(_)));
            assert_eq!(scene.canonical_signature_digest().unwrap(), before);
            assert_eq!(scene.player_held_object(), Some(id));
            if label == "ball" {
                assert!(!h.carry.released(&mouse, Some(Vec2::X * 205.)));
                assert!(matches!(h.carry, CarryGesture::Pinned));
            }
            app.world_mut().write_message(edge(ButtonState::Pressed));
            app.update();
            let mouse = app.world().resource::<ButtonInput<MouseButton>>().clone();
            let mut h = app.world_mut().resource_mut::<HandInteraction>();
            assert!(mouse.just_pressed(button), "lost the fresh placement click");
            assert!(!h.dragging_item());
            assert!(h.carry.released(&mouse, cursor) && h.carry.needs_final_aim(&mouse));
            assert_eq!(scene.release_player_hold().unwrap(), Some(id));
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn same_frame_placement_click_cannot_throw_a_pinned_item() {
        let mut mouse = ButtonInput::default();
        mouse.press(MouseButton::Left);
        mouse.release(MouseButton::Left);
        for carry in [CarryGesture::Pinned, CarryGesture::Suspended(Some(Vec2::ZERO))] {
            let mut h =
                HandInteraction { held: Some(WorldEntityId(91)), carry, flick: Some((Vec2::X, 2.)), ..default() };
            assert!(h.carry.released(&mouse, Some(Vec2::X)));
            assert!(h.take_flick(&mouse, 2.01).is_none());
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn ordinary_drag_release_keeps_final_aim_and_flick() {
        for button in [MouseButton::Left, MouseButton::Right] {
            let mut scene = alife_world::HeadlessScenarioBuilder::new(17)
                .agent("walker", OrganismId(1), Vec3f::ZERO)
                .toy("ball", Vec3f::new(4., 0., 0.), true)
                .build()
                .unwrap();
            let id = scene.entity_id(if button == MouseButton::Left { "ball" } else { "walker" }).unwrap();
            scene.begin_player_hold(id).unwrap();
            let mut hand = HandInteraction {
                held: Some(id),
                carry: if button == MouseButton::Right { CarryGesture::Right(Vec2::ZERO) } else { CarryGesture::Left },
                flick: Some((Vec2::X, 1.)),
                placement_valid: Some(true),
                ..default()
            };
            let mut mouse = ButtonInput::default();
            mouse.press(button);
            mouse.clear();
            mouse.release(button);
            let cursor = Some(Vec2::X * 40.);
            assert!(!suspend_interrupted_hand(&mut hand, &scene, true, cursor));
            assert!(hand.carry.released(&mouse, cursor) && hand.carry.needs_final_aim(&mouse));
            assert!(hand.deliberate_drop(&mouse, true));
            assert_eq!(hand.flick, Some((Vec2::X, 1.)));
            assert_eq!(hand.take_flick(&mouse, 1.04), (button == MouseButton::Left).then_some(Vec2::X));
            assert_eq!(scene.release_player_hold().unwrap(), Some(id));
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn refocusing_while_input_is_blocked_forgets_the_throw_but_keeps_the_same_object() {
        use bevy::window::{WindowEvent, WindowFocused};
        let mut app = App::new();
        let item = WorldEntityId(96);
        let flick = Some((Vec2::X, 1.));
        app.add_message::<WindowEvent>()
            .init_resource::<Time<bevy::time::Real>>()
            .insert_resource(HandInteraction { held: Some(item), flick, ..default() })
            .add_systems(Update, interrupt_pointer_on_exit);
        let window = app.world_mut().spawn(PrimaryWindow).id();
        let other = app.world_mut().spawn_empty().id();
        let focus = |window, focused| WindowEvent::WindowFocused(WindowFocused { window, focused });
        app.world_mut().write_message(focus(other, false));
        app.update();
        assert_eq!(app.world().resource::<HandInteraction>().flick, flick);
        app.world_mut().write_message(focus(window, false));
        app.world_mut().write_message(focus(window, true));
        app.update();
        let hand = app.world().resource::<HandInteraction>();
        assert_eq!(hand.held, Some(item));
        assert!(hand.flick.is_none(), "a stale throw can be replayed when input returns");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn lost_lead_does_not_resume_on_reentry_or_affect_an_unrelated_hold() {
        use bevy::window::{CursorEntered, CursorLeft, WindowEvent, WindowFocused};
        let mut app = App::new();
        app.add_message::<WindowEvent>()
            .init_resource::<Time<bevy::time::Real>>()
            .init_resource::<HandInteraction>()
            .add_systems(Update, interrupt_pointer_on_exit);
        let window = app.world_mut().spawn(PrimaryWindow).id();
        let other = app.world_mut().spawn_empty().id();
        let who = WorldEntityId(18);
        for (exit, back) in [
            (WindowEvent::CursorLeft(CursorLeft { window }), WindowEvent::CursorEntered(CursorEntered { window })),
            (
                WindowEvent::WindowFocused(WindowFocused { window, focused: false }),
                WindowEvent::WindowFocused(WindowFocused { window, focused: true }),
            ),
        ] {
            let mut hand = app.world_mut().resource_mut::<HandInteraction>();
            hand.leading = Some(who);
            hand.lead_origin = Some(Vec2::X);
            app.world_mut().write_message(WindowEvent::CursorLeft(CursorLeft { window: other }));
            app.update();
            assert_eq!(app.world().resource::<HandInteraction>().leading, Some(who));
            app.world_mut().write_message(exit);
            app.world_mut().write_message(back);
            app.update();
            let hand = app.world().resource::<HandInteraction>();
            assert!(hand.leading.is_none() && hand.lead_origin.is_none());
        }
        app.world_mut().resource_mut::<HandInteraction>().held = Some(who);
        app.world_mut().write_message(WindowEvent::WindowFocused(WindowFocused { window: other, focused: false }));
        app.world_mut().write_message(WindowEvent::CursorLeft(CursorLeft { window }));
        app.update();
        let hand = app.world().resource::<HandInteraction>();
        assert_eq!(hand.held, Some(who));
        assert!(!hand.focus_interrupted && !hand.pending_menu_cancel);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn menu_rejection_keeps_a_reopened_resident_in_hand_until_a_clear_click() {
        use alife_core::BrainScaleTier;
        use alife_world::{
            create_canonical_new_game,
            persistence::{AssetManifest, PortableSaveFile, RuntimeConfig},
            CanonicalNewGameConfig, Piece, Shape,
        };
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let f = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let created = create_canonical_new_game(&config, &f).unwrap();
        let mut w = created.world;
        w.enable_island_v2_for_new_game().unwrap();
        let (_, id) = w.organism_entity_ids()[0];
        let v = w.village_snapshot();
        let (&roof, pavilion) = v.pieces.iter().find(|(_, p)| p.kind == "hearth_pavilion").unwrap();
        w.shape_island(Shape::Remove(roof)).unwrap();
        w.shape_island(Shape::Place(pavilion.clone(), None)).unwrap();
        w.advance_shaping(31., None, None).unwrap();
        let kiln = Piece { kind: "egg_incubator_cradle".into(), x: 96., z: 183., yaw: 0., scale: 1., born: 0 };
        w.shape_island(Shape::Place(kiln, None)).unwrap();
        w.advance_shaping(8., None, None).unwrap();
        w.begin_player_hold(id).unwrap();
        let saved = w.move_player_hold(Vec3f::new(95.33, 0., 182.85)).unwrap();
        w.advance_shaping(1.5, None, None).unwrap();
        w.advance_shaping(1., None, None).unwrap();

        // The landing disappeared under the Hand, but the raised pose
        // remains valid through save, load and the opening menu.
        let save = PortableSaveFile::from_headless_world(
            "held-over-new-building",
            &w,
            RuntimeConfig::deterministic_default(config.world_seed, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            created.creatures,
        )
        .unwrap();
        let mut w = save.restore_headless_world().unwrap();
        let mut hand = HandInteraction::default();
        sync_hand_hold_from_world(&mut hand, &w);
        assert_eq!(cancel_for_menu_with_port(&mut hand, &mut w), CancelForMenuOutcome::PreservedRestoredHold);
        let cursor = Vec2::new(405., 220.);
        advance_restored_hold(&mut hand, true, Some(cursor));
        assert!(matches!(cancel_for_menu_with_port(&mut hand, &mut w), CancelForMenuOutcome::ReleaseFailed(_)));
        assert_eq!(hand.held, Some(id));
        assert_eq!(w.player_held_object(), Some(id));
        assert_eq!(w.entity(id).unwrap().position, saved);
        assert_eq!(hand.carry_hint(), Some("No room here. Move to clear ground to set down."));
        advance_restored_hold(&mut hand, true, Some(cursor + Vec2::X * 15.));
        assert!(hand.restored_hold.is_none());
        let at = Vec3f::new(pavilion.x, 0., pavilion.z);
        hand.placement_valid = Some(w.move_player_hold(at).is_ok());
        assert_eq!(hand.carry_hint(), Some("Click clear ground to set down."));
        assert_eq!(
            native_drop_decision(true, true, false, hand.placement_valid, &mut hand.awaiting_valid_drop, false),
            NativeDropDecision::DeferAndTrack
        );
        assert_eq!(
            native_drop_decision(true, true, false, hand.placement_valid, &mut hand.awaiting_valid_drop, true),
            NativeDropDecision::Proceed
        );
        assert_eq!(w.release_player_hold().unwrap(), Some(id));
        assert_eq!(w.player_held_object(), None);
        assert_eq!(w.entity(id).unwrap().position.x, at.x);
        assert_eq!(w.entity(id).unwrap().position.z, at.z);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn quicksave_hold_of_creature_and_newborn_restores_playably_without_hidden_opening_drop() {
        use alife_core::BrainScaleTier;
        use alife_world::{
            persistence::{AssetManifest, PortableSaveFile, RuntimeConfig},
            WorldEditorSpawnSpec,
        };

        const START_X: f32 = f32::from_bits(0x4295_2847);
        // Same baked-rock boundary as default_world_keeps_stock_chime_ineligible_and_prey_setdown:
        // UNWALKABLE_X is rejected by island terrain, while UNWALKABLE_X + 0.45 is clear ground.
        const UNWALKABLE_X: f32 = f32::from_bits(0x42932d66);
        const Z: f32 = f32::from_bits(0x4345_e09a);
        let terrain = alife_world::island_terrain();
        let dest_x = UNWALKABLE_X + 0.45;
        assert!(terrain.walkable(START_X, Z));
        assert!(!terrain.walkable(UNWALKABLE_X, Z));
        assert!(terrain.walkable(dest_x, Z));
        let floor = |x, z| Vec3f::new(x, terrain.surface().height(x, z).unwrap(), z);

        let verify_round_trip = |save: &PortableSaveFile,
                                 id: WorldEntityId,
                                 org_id: Option<OrganismId>,
                                 expected_digest: alife_world::HeadlessWorldSignatureDigest,
                                 blocked_dest: Option<Vec3f>,
                                 dest: Vec3f,
                                 birth_digest: Option<alife_core::Blake3Digest>| {
            let mut restored = save.restore_headless_world().unwrap();
            assert_eq!(restored.canonical_signature_digest().unwrap(), expected_digest);
            assert_eq!(restored.player_held_object(), Some(id));

            // Spawn/load sync restores a playable pinned carry without misleading placement ring.
            let mut hand = HandInteraction::default();
            sync_hand_hold_from_world(&mut hand, &restored);
            assert_eq!(hand.held, Some(id));
            assert!(matches!(hand.carry, CarryGesture::Pinned));
            assert_eq!(hand.placement_valid, None);
            assert_eq!(hand.carry_hint(), Some("Click clear ground to set down."));

            // Frame-1 opening menu cancel_for_menu preserves the saved hold with zero hidden world actions.
            assert_eq!(
                cancel_for_menu_with_port(&mut hand, &mut restored),
                CancelForMenuOutcome::PreservedRestoredHold
            );
            assert_eq!(restored.player_held_object(), Some(id));
            assert_eq!(restored.canonical_signature_digest().unwrap(), expected_digest);

            // Even if runtime appeared after god_hand::spawn, opening menu adopts without dropping.
            let mut late_hand = HandInteraction::default();
            assert_eq!(
                cancel_for_menu_with_port(&mut late_hand, &mut restored),
                CancelForMenuOutcome::PreservedRestoredHold
            );
            assert_eq!(late_hand.held, Some(id));
            assert_eq!(restored.canonical_signature_digest().unwrap(), expected_digest);

            // Unfocused pre-gameplay frame never drops an unentered restored hold.
            let cursor = Vec2::new(400.0, 300.0);
            advance_restored_hold(&mut hand, false, Some(cursor));
            assert!(hand.is_unentered_restored_hold(id));

            // Entering focused gameplay keeps the saved hold stationary until cursor drags >= 5px,
            // and does not drop when mouse buttons are up.
            let mut mouse = ButtonInput::<MouseButton>::default();
            advance_restored_hold(&mut hand, true, Some(cursor));
            assert!(!hand.is_unentered_restored_hold(id));
            assert!(hand.restored_hold.is_some());
            assert!(!hand.carry.released(&mouse, Some(cursor)));
            let saved_ground = saved_hold_ground(&restored, id).unwrap();
            assert_eq!(hand.carry_ground(Some(cursor)), Some(saved_ground));

            // Moving cursor >= 5px unlocks live pinned tracking; invalid ground rejects without losing
            // the hold, and clicking clear ground sets the creature/newborn down cleanly.
            let moved_cursor = cursor + Vec2::new(12.0, 0.0);
            advance_restored_hold(&mut hand, true, Some(moved_cursor));
            assert!(hand.restored_hold.is_none());
            if let Some(blocked) = blocked_dest {
                assert!(restored.move_player_hold(blocked).is_err());
                assert_eq!(restored.player_held_object(), Some(id));
                assert_eq!(restored.canonical_signature_digest().unwrap(), expected_digest);
            }
            assert!(restored.move_player_hold(dest).is_ok());
            mouse.press(MouseButton::Left);
            assert!(hand.carry.released(&mouse, Some(moved_cursor)));
            assert_eq!(restored.release_player_hold().unwrap(), Some(id));
            assert_eq!(restored.entity(id).unwrap().position, dest);
            if let Some(org_id) = org_id {
                let record = restored.organism_registry().get(org_id).expect("organism record preserved");
                assert!(record.lifecycle().is_alive());
                if let Some(expected_birth) = birth_digest {
                    assert_eq!(record.archive().birth_manifest_digest(), Some(expected_birth));
                }
            }

            // After entering gameplay, opening the pause menu / care dock / native close releases cleanly.
            let mut menu_restored = save.restore_headless_world().unwrap();
            let mut menu_hand = HandInteraction::default();
            sync_hand_hold_from_world(&mut menu_hand, &menu_restored);
            advance_restored_hold(&mut menu_hand, true, Some(cursor));
            assert_eq!(
                cancel_for_menu_with_port(&mut menu_hand, &mut menu_restored),
                CancelForMenuOutcome::Cleared { released: true }
            );
            assert_eq!(menu_hand.held, None);
            assert_eq!(menu_restored.player_held_object(), None);
        };

        // 1. Held newborn with linked birth manifest through PortableSaveFile round-trip.
        let fixture_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let mut newborn_save = crate::tests::fixtures::current_scene_save(&fixture_root, 1);
        let mut newborn_world = newborn_save.restore_headless_world().unwrap();
        let (newborn_org, newborn_id) = newborn_world.organism_entity_ids()[0];
        let birth_digest = alife_core::Blake3Digest::from_bytes([0x42; 32]);
        let mut record = newborn_world.organism_registry().get(newborn_org).unwrap().clone();
        record.link_birth_manifest(birth_digest).unwrap();
        newborn_world.replace_organism_record_exact(record).unwrap();
        let newborn_start = newborn_world.entity(newborn_id).unwrap().position;
        newborn_world.begin_player_hold(newborn_id).unwrap();
        let newborn_digest = newborn_world.canonical_signature_digest().unwrap();
        newborn_save.replace_headless_world_snapshot(&newborn_world).unwrap();
        verify_round_trip(
            &newborn_save,
            newborn_id,
            Some(newborn_org),
            newborn_digest,
            None,
            Vec3f::new(newborn_start.x + 0.75, newborn_start.y, 0.0),
            Some(birth_digest),
        );

        // 2. Held creature on island terrain through PortableSaveFile round-trip.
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
        verify_round_trip(
            &island_save,
            island_id,
            None,
            island_digest,
            Some(floor(UNWALKABLE_X, Z)),
            floor(dest_x, Z),
            None,
        );
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn cancel_for_menu_and_interrupted_lead_respect_runtime_authority_and_preserve_carry_on_error() {
        struct FailingReleasePort<'a>(&'a mut alife_world::HeadlessWorld);
        impl HandRuntimePort for FailingReleasePort<'_> {
            fn world(&self) -> &alife_world::HeadlessWorld {
                self.0
            }
            fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool {
                self.0.lead_by_hand(id, target)
            }
            fn stop_leading(&mut self) {
                self.0.stop_leading();
            }
            fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, String> {
                Err("release denied".into())
            }
        }

        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .food("fruit", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .build()
            .unwrap();
        let walker = world.entity_id("walker").unwrap();
        let fruit = world.entity_id("fruit").unwrap();
        world.begin_player_hold(fruit).unwrap();

        // 1. Live GPU authority active while runtime is temporarily absent (e.g. owned by worker):
        // cancel_for_menu and release_interrupted_lead must NOT clear local hold/lead early;
        // they defer via pending_menu_cancel and complete once runtime returns.
        let mut ecs = World::new();
        let mut telemetry = crate::GpuBrainAuthorityTelemetry::pending("N2048");
        telemetry.authoritative = true;
        ecs.insert_resource(ProductionGpuBrainAuthorityResource { telemetry });
        ecs.init_resource::<ButtonInput<MouseButton>>();
        ecs.init_resource::<Time<bevy::time::Real>>();
        let mut hand = HandInteraction::default();
        hand.pin(fruit);
        hand.leading = Some(walker);
        ecs.insert_resource(hand);

        cancel_for_menu(&mut ecs);
        {
            let h = ecs.resource::<HandInteraction>();
            assert_eq!(h.held, Some(fruit));
            assert!(matches!(h.carry, CarryGesture::Pinned));
            assert_eq!(h.leading, Some(walker));
            assert!(h.pending_menu_cancel);
        }
        release_interrupted_lead(&mut ecs);
        {
            let h = ecs.resource::<HandInteraction>();
            assert_eq!(h.leading, Some(walker));
            assert!(h.pending_menu_cancel);
        }

        // Once the runtime returns, pending_menu_cancel completes against the authoritative world.
        let mut resumed_hand = ecs.remove_resource::<HandInteraction>().unwrap();
        let (released, err) =
            release_interrupted_lead_with_port(&mut resumed_hand, &mut world, false, true, false, 1.0);
        assert!(released && err.is_none());
        assert_eq!(world.player_held_object(), None);
        assert_eq!(resumed_hand.held, None);
        assert_eq!(resumed_hand.leading, None);
        assert!(!resumed_hand.pending_menu_cancel);

        // 2. If release_player_hold fails, cancel_for_menu must preserve hand.carry and hand.held
        // instead of corrupting Pinned/Right carry to Left.
        world.begin_player_hold(fruit).unwrap();
        let mut err_hand = HandInteraction::default();
        err_hand.pin(fruit);
        let outcome = cancel_for_menu_with_port(&mut err_hand, &mut FailingReleasePort(&mut world));
        assert_eq!(outcome, CancelForMenuOutcome::ReleaseFailed("release denied".into()));
        assert_eq!(err_hand.held, Some(fruit));
        assert!(matches!(err_hand.carry, CarryGesture::Pinned));
        assert_eq!(world.player_held_object(), Some(fruit));
        assert_eq!(world.release_player_hold().unwrap(), Some(fruit));

        // 3. Orphaned world lead (world.led_creature() == Some while hand.leading == None) is stopped.
        let walker_pos = world.entity(walker).unwrap().position;
        assert!(world.lead_by_hand(walker, walker_pos));
        assert_eq!(world.led_creature(), Some(walker));
        let mut empty_hand = HandInteraction::default();
        let (released, err) = release_interrupted_lead_with_port(&mut empty_hand, &mut world, false, true, false, 2.0);
        assert!(!released && err.is_none());
        assert_eq!(world.led_creature(), None);

        // 4. Pure UI fixture without runtime or live GPU authority still clears cleanly.
        let mut ui_only = World::new();
        let mut ui_hand = HandInteraction::default();
        ui_hand.pin(fruit);
        ui_hand.leading = Some(walker);
        ui_only.insert_resource(ui_hand);
        cancel_for_menu(&mut ui_only);
        let h = ui_only.resource::<HandInteraction>();
        assert_eq!(h.held, None);
        assert_eq!(h.leading, None);
        assert!(!h.pending_menu_cancel);
    }
}
