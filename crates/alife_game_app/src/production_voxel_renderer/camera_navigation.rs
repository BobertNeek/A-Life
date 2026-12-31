//! Camera input in game-window coordinates, independent of monitor layout.

use super::*;
use crate::terrain_lighting::PRODUCTION_CAMERA_MAX_ZOOM;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::math::{Rect, Vec2};
use bevy::prelude::Query;

pub(super) const ENCOUNTER_HEIGHT: f32 = 4.8;
pub(super) const FIELD_HEIGHT: f32 = 9.8;
const EDGE: f32 = 16.0;

pub(super) fn carried_position(save: &PortableSaveFile) -> Option<Vec3> {
    let held = save.world.player_hold.as_ref()?.object_id;
    let obj = save.world.objects.iter().find(|o| o.id == held && !o.consumed)?;
    Some(world_position_for_render(obj.position, save.world.terrain.is_some()))
}

pub(super) fn returning_portrait(
    residents: impl Iterator<Item = StableVoxelObjectRef>,
    hand: Option<WorldEntityId>,
    remembered: Option<WorldEntityId>,
) -> Option<StableVoxelObjectRef> {
    let mut recipient = None;
    for r in residents.filter(|r| r.kind == StableVoxelRefKind::Creature && r.stable_id.is_some()) {
        if r.stable_id == hand {
            return Some(r);
        }
        if r.stable_id == remembered {
            recipient = Some(r);
            if hand.is_none() {
                break;
            }
        }
    }
    recipient
}

pub(super) struct Arrival {
    ground: Vec3,
    resident: Option<(WorldEntityId, std::sync::Arc<alife_world::Village>)>,
}

pub(super) fn arrival_target(prepared: &PreparedRuntimeScene, held: Option<Vec3>) -> Option<Arrival> {
    let state = &prepared.candidate.runtime_state;
    let terrain = state.terrain.as_ref().filter(|t| island::is_v2(t))?;
    let (p, resident) = if let Some(hand) = held {
        (hand, None)
    } else {
        let selected = prepared.candidate.selected?;
        let creature = prepared.creatures.creatures.iter().find(|c| c.record.stable_ref == selected)?;
        (creature.root_transform.translation, selected.stable_id.zip(state.returning_village.clone()))
    };
    Some(Arrival { ground: Vec3::new(p.x, terrain.surface().height(p.x, p.z).unwrap_or(p.y), p.z), resident })
}

#[derive(Resource)]
pub(super) struct ReturnField {
    pub id: WorldEntityId,
    pub mode: VoxelCameraMode,
    pub height: f32,
    offset: Transform,
}

impl ReturnField {
    pub(super) fn at(&self, body: Vec3) -> Transform {
        Transform { translation: body + self.offset.translation, ..self.offset }
    }
}

impl Arrival {
    pub(super) fn frame(
        &self,
        pose: &mut Transform,
        projection: &mut Projection,
        mode: VoxelCameraMode,
        extent: f32,
        distance: f32,
    ) -> Option<ReturnField> {
        arrival_view(pose, projection, mode, extent, distance, self.ground);
        let (id, village) = self.resident.as_ref()?;
        let focus = self.ground + Vec3::Y * 0.70;
        let height = FIELD_HEIGHT * distance;
        match projection {
            Projection::Orthographic(p) => p.scale = height / extent,
            Projection::Perspective(p) => {
                pose.translation = focus - pose.forward() * (0.5 * height / (0.5 * p.fov).tan())
            }
            _ => return None,
        }
        choose_bearing(pose, focus, Some(village), |_| 0);
        let offset = Transform { translation: pose.translation - self.ground, ..*pose };
        Some(ReturnField { id: *id, mode, height: island::view_height(projection), offset })
    }
}

pub(super) fn choose_bearing(
    pose: &mut Transform,
    focus: Vec3,
    village: Option<&alife_world::Village>,
    mut obstructions: impl FnMut(&Transform) -> usize,
) {
    use alife_world::sanctuary::Building;
    let mut obstacles = Vec::new();
    for piece in village.into_iter().flat_map(|v| v.pieces.values()) {
        let center = Vec3::new(piece.x, focus.y, piece.z);
        if piece.kind == Building::Pavilion.asset() {
            let turn = Quat::from_rotation_y(piece.yaw);
            for (x, z) in [(-3.48, -2.84), (-3.48, 2.84), (3.48, -2.84), (3.48, 2.84)] {
                obstacles.push((
                    center + turn * Vec3::new(x, 0., z) * piece.scale,
                    0.36 * piece.scale,
                    3.1 * piece.scale,
                ));
            }
        } else if piece.kind == Building::Kiln.asset() {
            obstacles.push((center, piece.radius(), 1.43 * piece.scale));
        }
    }
    let (mut best, mut fewest) = (*pose, usize::MAX);
    for step in [0., 1., -1., 2., -2., 3., -3., 4., -4., 5., -5., 6.] {
        let mut cand = *pose;
        if step != 0. {
            revolve(&mut cand, focus, Vec2::new(step * std::f32::consts::FRAC_PI_6, 0.));
        }
        let eye = cand.translation - focus;
        let reach = eye.with_y(0.).length();
        let (along, slope) = (eye.with_y(0.) / reach, eye.y / reach);
        let clear = obstacles.iter().all(|&(center, radius, height)| {
            let delta = center - focus;
            let depth = delta.dot(along);
            depth <= 0.
                || depth - radius > reach
                || (depth - radius) * slope > height
                || delta.dot(*cand.right()).abs() > radius + 0.60
        });
        if clear {
            let blocked = obstructions(&cand);
            if blocked < fewest {
                (best, fewest) = (cand, blocked);
                if blocked == 0 {
                    break;
                }
            }
        }
    }
    *pose = best;
}

pub(super) fn arrival_view(
    pose: &mut Transform,
    projection: &mut Projection,
    mode: VoxelCameraMode,
    extent: f32,
    distance: f32,
    target: Vec3,
) {
    match projection {
        Projection::Perspective(p) => {
            let focus = target + Vec3::Y * 0.70;
            *pose = island::field_view(target);
            pose.translation = focus + (pose.translation - focus) * distance;
            p.fov = island::FIELD_FOV;
        }
        Projection::Orthographic(p) => {
            *pose = production_follow_camera_transform(mode, extent, target);
            p.scaling_mode = ScalingMode::FixedVertical { viewport_height: extent };
            p.scale = distance;
        }
        _ => {}
    }
}

pub(super) fn frame_nursery(projection: &mut Projection) {
    if let Projection::Orthographic(camera) = projection {
        if let ScalingMode::FixedVertical { viewport_height } = camera.scaling_mode {
            if viewport_height > 14. {
                camera.scale *= 14. / viewport_height;
            }
        }
    }
}

pub(super) fn frame_creature(projection: &mut Projection) {
    match projection {
        Projection::Perspective(camera) => camera.fov = 0.55,
        Projection::Orthographic(camera) => {
            if let ScalingMode::FixedVertical { viewport_height } = camera.scaling_mode {
                camera.scale = ENCOUNTER_HEIGHT / viewport_height;
            }
        }
        _ => {}
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct CameraTravel<'w> {
    map: Option<ResMut<'w, menu::island_map::Glide>>,
    pub(super) dock: Option<ResMut<'w, care_dock::State>>,
}

impl CameraTravel<'_> {
    pub(super) fn interrupt(&mut self) {
        if let Some(map) = self.map.as_deref_mut() {
            map.cancel();
        }
        if let Some(dock) = self.dock.as_deref_mut() {
            dock.hand_focus = None;
            dock.framing = None;
        }
    }
}

pub(super) fn yield_map_to_focus(
    follow: Res<CreatureFollow>,
    map: Option<ResMut<menu::island_map::Glide>>,
    dock: Option<Res<care_dock::State>>,
) {
    let focus = follow.enabled;
    let focus = focus || dock.is_some_and(|d| d.hand_focus.is_some());
    if focus {
        if let Some(mut map) = map {
            map.cancel();
        }
    }
}

pub(super) fn game_viewport(window: &Window, camera: Option<&Camera>) -> Rect {
    let Some(view) = camera.and_then(|c| c.viewport.as_ref()) else {
        return Rect::from_corners(Vec2::ZERO, window.size());
    };
    let scale = window.resolution.scale_factor();
    Rect {
        min: view.physical_position.as_vec2() / scale,
        max: (view.physical_position + view.physical_size).as_vec2() / scale,
    }
}

pub(super) fn viewport_cursor(window: &Window, viewport: Rect) -> Option<Vec2> {
    window.cursor_position().filter(|p| window.focused && p.cmpge(viewport.min).all() && p.cmplt(viewport.max).all())
}

fn ortho_viewport_height(p: &OrthographicProjection, fallback: f32) -> f32 {
    match p.scaling_mode {
        ScalingMode::FixedVertical { viewport_height } => viewport_height,
        _ => fallback,
    }
}

fn horizontal_axes(rot: Quat) -> (Vec3, Vec3) {
    ((rot * Vec3::X).with_y(0.0).normalize_or_zero(), (rot * Vec3::NEG_Z).with_y(0.0).normalize_or_zero())
}

fn drag_sensitivity(settings: Option<&super::settings_runtime::PlayerSettingsState>) -> Vec2 {
    settings.map_or(Vec2::ONE, |s| {
        let k = &s.live_preview().kbm;
        Vec2::new(
            f32::from(k.drag_sensitivity_x) * if k.invert_drag_x { -0.01 } else { 0.01 },
            f32::from(k.drag_sensitivity_y) * if k.invert_drag_y { -0.01 } else { 0.01 },
        )
    })
}

fn perspective_depth(camera: &Transform, terrain: Option<&creature_grounding::SelectedTerrain>) -> f32 {
    terrain.map_or(24.0, |t| camera.translation.distance(island::focus_on_surface(camera, t.0.surface())))
}

fn scroll_lines(event: &MouseWheel, scale_factor: f32) -> Option<f32> {
    let lines = match event.unit {
        MouseScrollUnit::Line => event.y,
        MouseScrollUnit::Pixel if scale_factor.is_finite() && scale_factor > 0.0 => event.y / scale_factor / 100.0,
        MouseScrollUnit::Pixel => return None,
    };
    (event.y.is_finite() && lines.is_finite()).then_some(lines)
}

pub(super) fn zoom_camera(world: &mut World) {
    world.run_system_cached(apply_zoom).expect("camera zoom system");
}

pub(crate) fn camera_navigation_only_between_ticks(world: &mut World) -> bool {
    if !ordinary_world_input(world) {
        return false;
    }
    #[allow(clippy::too_many_arguments, reason = "Bevy injects independent system parameters and query filters.")]
    fn camera_only(
        menu_state: Option<Res<menu::MenuState>>,
        dock: Option<Res<care_dock::State>>,
        ux: Option<Res<PlayState>>,
        conversation: Option<Res<ConversationLineageUi>>,
        pad: Option<Res<settings_runtime::GamepadWorldInput>>,
        hud: Option<Res<status_hud::HudInput>>,
        interactions: Query<&UiPointer>,
        windows: Query<&Window, With<PrimaryWindow>>,
    ) -> bool {
        windows.iter().all(|w| w.focused)
            && menu_state.as_ref().is_none_or(|s| s.deferred_shortcut.is_none())
            && menu::world_input_allowed(menu_state)
            && !hud.is_some_and(|s| s.action.is_some() || s.deferred_panel.is_some() || s.held)
            && !dock.as_ref().is_some_and(|s| {
                s.hand_focus.is_some() || s.framing.is_some() || s.garden_armed || s.garden_ground_click
            })
            && care_dock::world_input_allowed(dock)
            && !ux.as_ref().is_some_and(|s| s.debug_mode)
            && !conversation.is_some_and(|s| s.blocks_world_shortcuts())
            && !pad.is_some_and(|s| s.just_pressed.iter().any(|&a| !camera_button_action(a)))
            && interactions.iter().all(|i| *i == UiPointer::None)
    }
    world.run_system_cached(camera_only).unwrap_or(false)
}

pub(crate) fn is_camera_only_key(world: &World, key: KeyCode) -> bool {
    use crate::player_settings::GameAction as GA;
    use KeyCode::*;
    if world.get_resource::<ButtonInput<KeyCode>>().is_some_and(ux_input::system_chord)
        || matches!(
            key,
            Escape
                | Enter
                | NumpadEnter
                | Backspace
                | Space
                | KeyM
                | KeyQ
                | Digit1
                | Digit2
                | Digit3
                | F1
                | F2
                | F3
                | F4
                | F5
                | F6
                | F7
                | F8
                | F9
                | F10
                | F11
                | F12
        )
    {
        return false;
    }
    const CAMERA_ONLY: [GA; 12] = [
        GA::PanUp,
        GA::PanDown,
        GA::PanLeft,
        GA::PanRight,
        GA::CameraOrbit,
        GA::CameraIsometric,
        GA::CameraReset,
        GA::FindCreature,
        GA::FollowToggle,
        GA::PrevCreature,
        GA::NextCreature,
        GA::UrgentCreature,
    ];
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let uses = |action: GA| {
        let slot = settings.map_or_else(|| action.default_slot(), |s| s.live_preview().kbm.slot_for(action));
        [slot.primary, slot.secondary].into_iter().flatten().any(|b| settings_runtime::bindable_to_keycode(b) == key)
    };
    CAMERA_ONLY.into_iter().any(uses) && !GA::ALL.into_iter().any(|a| !CAMERA_ONLY.contains(&a) && uses(a))
}

fn camera_button_action(action: crate::player_settings::GamepadAction) -> bool {
    use crate::player_settings::GamepadAction::*;
    matches!(action, NextCreature | PrevCreature | UrgentCreature | FollowToggle | ResetView)
}

pub(crate) fn is_camera_only_button(world: &World, button: bevy::input::gamepad::GamepadButton) -> bool {
    use crate::player_settings::GamepadAction;
    let Some(pad) = world.get_resource::<settings_runtime::GamepadWorldInput>() else { return false };
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let mut matches = GamepadAction::ALL.into_iter().filter(|&a| {
        settings
            .map_or_else(|| Some(a.default_button()), |s| s.live_preview().controller.button_for(a))
            .map(settings_runtime::bindable_to_gamepad_button)
            == Some(button)
    });
    matches.next().is_some_and(|a| camera_button_action(a) && pad.consumed_action(a)) && matches.next().is_none()
}

pub(crate) fn drive_camera_between_ticks(world: &mut World) {
    if station_open(world) {
        return;
    }
    if world.get_resource::<bevy::ecs::message::Messages<MouseWheel>>().is_some_and(|e| !e.is_empty())
        || world.get_resource::<settings_runtime::GamepadWorldInput>().is_some_and(|p| p.zoom_delta != 0.0)
    {
        zoom_camera(world);
    }
    let Some(keys) = world.get_resource::<ButtonInput<KeyCode>>() else { return };
    if keys.get_just_pressed().next().is_none()
        && world.get_resource::<settings_runtime::GamepadWorldInput>().is_none_or(|p| p.just_pressed.is_empty())
    {
        return;
    }
    if world.contains_resource::<VoxelSelection>() && world.contains_resource::<CreatureFollow>() {
        world.run_system_cached(handle_camera_follow_input).expect("camera follow input");
    }
    if world.contains_resource::<VoxelScene>() {
        world.run_system_cached(handle_camera_mode_input).expect("camera mode input");
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn apply_zoom(
    mut wheel: bevy::prelude::MessageReader<MouseWheel>,
    mut travel: CameraTravel,
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<super::settings_runtime::GamepadWorldInput>>,
    time: Option<Res<Time>>,
    follow: Option<Res<CreatureFollow>>,
    ui: Query<&UiPointer>,
    #[cfg(feature = "production-voxel-frontend")] mut shaper: shaper::WheelInput,
    mut cameras: Query<(&mut Projection, Option<&Camera>, Option<&mut Transform>), With<VoxelCamera>>,
) {
    let Ok((window_entity, window)) = windows.single() else {
        wheel.clear();
        return;
    };
    let scale_factor = window.resolution.base_scale_factor();
    #[cfg(feature = "production-voxel-frontend")]
    let mut pixel = false;
    let wheel_delta: f32 = wheel
        .read()
        .filter(|e| e.window == window_entity && window.focused)
        .filter_map(|e| {
            let lines = scroll_lines(e, scale_factor)?;
            #[cfg(feature = "production-voxel-frontend")]
            if lines != 0. && e.unit == MouseScrollUnit::Pixel {
                pixel = true;
            }
            Some(lines)
        })
        .sum();
    let kbm_zoom = settings.as_deref().map_or(1.0, |s| {
        let k = &s.live_preview().kbm;
        f32::from(k.zoom_sensitivity) * if k.invert_zoom { -0.01 } else { 0.01 }
    });
    let dt = time.as_deref().map_or(0.016, Time::delta_secs).min(0.05);
    let pad_zoom = gamepad_world.as_deref().filter(|_| window.focused).map_or(0.0, |g| g.zoom_delta * 6.0 * dt);
    if wheel_delta == 0.0 && pad_zoom == 0.0 {
        return;
    }
    let over_ui = ui.iter().any(|i| *i != UiPointer::None);
    #[cfg(feature = "production-voxel-frontend")]
    let over_ui = over_ui
        || (wheel_delta != 0.
            && terrain.as_ref().is_some_and(|t| island::is_v2(&t.0))
            && shaper.capture(window, travel.dock.as_deref(), wheel_delta, pixel));
    for (mut projection, view, pose) in &mut cameras {
        let viewport = game_viewport(window, view);
        let wheel_inside =
            !over_ui && view.is_none_or(|c| c.viewport.is_none() || viewport_cursor(window, viewport).is_some());
        let delta = pad_zoom + if wheel_inside { wheel_delta * kbm_zoom } else { 0.0 };
        if delta == 0.0 || !delta.is_finite() {
            continue;
        }
        let anchor = view
            .and_then(|_| viewport_cursor(window, viewport))
            .filter(|_| pad_zoom == 0. && !follow.as_ref().is_some_and(|f| f.enabled))
            .zip(terrain.as_deref())
            .zip(pose);
        match &mut *projection {
            Projection::Perspective(camera) => {
                let old = camera.fov;
                camera.fov = (old * (-delta * 0.09).exp()).clamp(0.55, 1.36);
                if old == camera.fov {
                    continue;
                }
                if let Some(((cursor, terrain), mut pose)) = anchor {
                    let shift = field_zoom_shift(&pose, viewport, cursor, old, camera.fov, terrain.0.surface());
                    pose.translation += shift;
                }
            }
            Projection::Orthographic(camera) => {
                let height = terrain.is_some().then(|| ortho_viewport_height(camera, 32.0));
                let (min, max) =
                    height.map_or((0.35, PRODUCTION_CAMERA_MAX_ZOOM), |h| (ENCOUNTER_HEIGHT / h, 1600.0 / h));
                let old = camera.scale;
                camera.scale = (old * (-delta * 0.10).exp()).clamp(min, max);
                if old == camera.scale {
                    continue;
                }
                if let (Some(((cursor, _), mut pose)), ScalingMode::FixedVertical { viewport_height }) =
                    (anchor, &camera.scaling_mode)
                {
                    let (right, up) = (*pose.right(), *pose.up());
                    pose.translation += drag_pan_world_delta(
                        (cursor - viewport.center()) * (camera.scale - old),
                        viewport.height(),
                        *viewport_height,
                        1.,
                        right,
                        up,
                    );
                }
            }
            _ => continue,
        }
        travel.interrupt();
    }
}

fn field_zoom_shift(
    pose: &Transform,
    viewport: Rect,
    cursor: Vec2,
    old: f32,
    new: f32,
    terrain: &alife_world::TerrainSurface,
) -> Vec3 {
    let dir = god_hand::hover_ray(pose, old, viewport.size(), (cursor - viewport.min) / viewport.size()).normalize();
    let eye = pose.translation;
    let Some(hit) = terrain.ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 80.) else {
        return Vec3::ZERO;
    };
    let pixels = (cursor - viewport.center()) * (1. - (old * 0.5).tan() / (new * 0.5).tan());
    ground_plane_delta(pose, new, viewport, cursor, pixels, hit.y).filter(|d| d.length() <= 12.).unwrap_or(Vec3::ZERO)
}

fn camera_pan_axis(keys: Vec2, cursor: Option<Vec2>, size: Vec2, focused: bool, speed: f32, stick: Vec2) -> Vec2 {
    if !focused {
        return Vec2::ZERO;
    }
    let mut axis = keys;
    if let Some(c) = cursor.filter(|p| p.x >= 0.0 && p.y >= 0.0 && p.x < size.x && p.y < size.y) {
        axis.x += f32::from(c.x >= size.x - EDGE) - f32::from(c.x < EDGE);
        axis.y += f32::from(c.y < EDGE) - f32::from(c.y >= size.y - EDGE);
    }
    let kb = axis.clamp_length_max(1.0) * speed;
    if stick.length_squared() > 1e-6 {
        (kb + stick.clamp_length_max(2.0)).clamp_length_max(3.0)
    } else {
        kb
    }
}

fn drag_pan_world_delta(drag: Vec2, height: f32, extent: f32, scale: f32, right: Vec3, up: Vec3) -> Vec3 {
    let det = right.x * up.z - right.z * up.x;
    if !drag.is_finite()
        || !height.is_finite()
        || height <= 1.0
        || !extent.is_finite()
        || extent <= 0.0
        || !scale.is_finite()
        || scale <= 0.0
        || !right.is_finite()
        || !up.is_finite()
        || !det.is_finite()
        || det.abs() <= 1.0e-3
    {
        return Vec3::ZERO;
    }
    let s = Vec2::new(-drag.x, drag.y) * ((extent * scale) / height);
    let delta = Vec3::new((s.x * up.z - right.z * s.y) / det, 0.0, (right.x * s.y - s.x * up.x) / det);
    if delta.is_finite() {
        delta
    } else {
        Vec3::ZERO
    }
}

fn field_drag_delta(pose: &Transform, fov: f32, depth: f32, pixels: Vec2, height: f32) -> Vec3 {
    let extent = 2.0 * depth.clamp(1.0, 80.0) * (fov * 0.5).tan();
    if !pixels.is_finite() || !extent.is_finite() || !height.is_finite() || height <= 1.0 {
        return Vec3::ZERO;
    }
    let (right, forward) = horizontal_axes(pose.rotation);
    (forward * (pixels.y / pose.forward().y.abs().max(0.15)) - right * pixels.x) * (extent / height)
}

fn ground_plane_delta(
    camera: &Transform,
    fov: f32,
    viewport: Rect,
    cursor: Vec2,
    pixels: Vec2,
    ground_y: f32,
) -> Option<Vec3> {
    let intersect = |pos: Vec2| {
        let ray = god_hand::hover_ray(camera, fov, viewport.size(), (pos - viewport.min) / viewport.size());
        let depth = (ground_y - camera.translation.y) / ray.y;
        (ray.y < -0.05 && (0.0..=2600.0).contains(&depth)).then_some(ray * depth)
    };
    Some((intersect(cursor - pixels)? - intersect(cursor)?).with_y(0.0))
}

struct Orbit {
    button: MouseButton,
    cursor: Vec2,
    focus: Vec3,
}

fn revolve(camera: &mut Transform, pivot: Vec3, angles: Vec2) {
    let radius = camera.translation.distance(pivot);
    if !angles.is_finite() || !radius.is_finite() || radius < 0.01 {
        return;
    }
    let right = camera.rotation * Vec3::X;
    let yaw = (-right.z).atan2(right.x) - angles.x;
    let pitch = ((-camera.forward().y).clamp(-1., 1.).asin() + angles.y).clamp(9_f32.to_radians(), 83_f32.to_radians());
    camera.rotation = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch);
    camera.translation = pivot + camera.rotation * Vec3::Z * radius;
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct DragInput<'w, 's> {
    middle: Local<'s, Option<Vec2>>,
    orbit: Local<'s, Option<Orbit>>,
    edge_armed: Local<'s, bool>,
    selection: Option<Res<'w, VoxelSelection>>,
    ui: Query<'w, 's, &'static UiPointer>,
    frame: Local<'s, Option<u32>>,
    hand: Option<ResMut<'w, god_hand::HandInteraction>>,
    #[cfg(feature = "production-voxel-frontend")]
    tray: Option<ResMut<'w, shaper::Tray>>,
}

impl DragInput<'_, '_> {
    fn cancel(&mut self) {
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(tray) = self.tray.as_deref_mut() {
            tray.stop_turn();
        }
        *self.middle = None;
        *self.orbit = None;
        *self.edge_armed = false;
        if let Some(hand) = self.hand.as_deref_mut() {
            hand.drag_ground(None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pan_camera(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse: Option<Res<ButtonInput<MouseButton>>>,
    mut drag: DragInput,
    mut travel: CameraTravel,
    frame: Option<Res<bevy::diagnostic::FrameCount>>,
    time: Res<Time>,
    windows: Query<&Window, With<PrimaryWindow>>,
    scene: Res<VoxelScene>,
    mut follow: ResMut<CreatureFollow>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut cameras: Query<(&mut Transform, &Projection, Option<&Camera>), With<VoxelCamera>>,
    ux: Option<Res<PlayState>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<super::settings_runtime::GamepadWorldInput>>,
    conversation: Option<Res<crate::ConversationLineageUi>>,
) {
    use crate::player_settings::{GameAction as GA, GamepadAction as PA};
    if let Some(frame) = frame {
        if drag.frame.is_some_and(|p| p.wrapping_add(1) != frame.0)
            && !mouse.as_ref().is_some_and(|m| m.just_pressed(MouseButton::Left))
        {
            drag.cancel();
        }
        *drag.frame = Some(frame.0);
    }
    if conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts()) {
        drag.cancel();
        return;
    }
    let s_ref = settings.as_deref();
    let idle_keys = ButtonInput::default();
    let keys = ux_input::player_keys(&keyboard, &idle_keys);
    let snap = [
        GA::FindCreature,
        GA::FollowToggle,
        GA::PrevCreature,
        GA::NextCreature,
        GA::CameraReset,
        GA::CameraOrbit,
        GA::CameraIsometric,
    ]
    .into_iter()
    .any(|a| super::settings_runtime::is_action_just_pressed(s_ref, keys, a))
        || gamepad_world.as_deref().is_some_and(|p| {
            [PA::FollowToggle, PA::PrevCreature, PA::NextCreature, PA::ResetView, PA::UrgentCreature]
                .into_iter()
                .any(|a| p.consumed_action(a))
        })
        || (ux.as_ref().is_none_or(|s| !s.debug_mode)
            && super::settings_runtime::is_action_just_pressed(s_ref, keys, GA::UrgentCreature));
    let Ok(window) = windows.single() else {
        drag.cancel();
        return;
    };
    if snap || !window.focused || keyboard.just_pressed(KeyCode::Escape) {
        drag.cancel();
        return;
    }
    let viewport = game_viewport(window, cameras.iter().find_map(|(_, _, v)| v));
    let cursor = viewport_cursor(window, viewport).filter(|_| drag.ui.iter().all(|i| *i == UiPointer::None));
    if cursor.is_none() {
        drag.cancel();
    }
    let button = |b| mouse.as_ref().is_some_and(|m| m.just_pressed(b));
    if cursor.is_some() && (button(MouseButton::Left) || button(MouseButton::Right)) {
        travel.interrupt();
    }
    let alt = keyboard.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
    if button(MouseButton::Right) && drag.orbit.as_ref().is_some_and(|o| o.button == MouseButton::Right) {
        *drag.orbit = None;
    }
    let right_on_ground = button(MouseButton::Right)
        && !overlay_modifier_pressed(&keyboard)
        && drag.hand.as_ref().is_none_or(|h| !h.right_claimed)
        && drag.selection.as_ref().and_then(|s| s.hovered).is_none_or(|h| h.kind == StableVoxelRefKind::Tile);
    #[cfg(feature = "production-voxel-frontend")]
    let right_on_ground = right_on_ground && !drag.tray.as_deref().is_some_and(shaper::Tray::captured);
    #[cfg(feature = "production-voxel-frontend")]
    let shaping = drag.tray.as_deref_mut().filter(|t| t.captured()).and_then(|tray| {
        let sample = tray
            .turn_sample(window.cursor_position())
            .filter(|(origin, at)| cursor.is_some() && viewport.contains(*origin) && viewport.contains(*at));
        if sample.is_none() && drag.orbit.as_ref().is_some_and(|o| o.button == MouseButton::Right) {
            *drag.orbit = None;
        }
        sample
    });
    #[cfg(not(feature = "production-voxel-frontend"))]
    let shaping: Option<(Vec2, Vec2)> = None;
    let right_on_ground = right_on_ground || (shaping.is_some() && drag.orbit.is_none());
    if (right_on_ground || (alt && button(MouseButton::Middle)))
        && drag.hand.as_ref().is_none_or(|h| h.held.is_none() && h.leading.is_none())
        && !mouse.as_ref().is_some_and(|m| m.pressed(MouseButton::Left))
    {
        let start = shaping.filter(|_| right_on_ground).map(|(o, _)| o).or(cursor);
        if let (Some(cursor), Some((camera, _, _))) = (start, cameras.iter().next()) {
            let focus = terrain.as_ref().map_or_else(
                || camera.translation + *camera.forward() * (camera.translation.y / (-camera.forward().y).max(0.1)),
                |t| island::focus_on_surface(camera, t.0.surface()),
            );
            *drag.orbit = Some(Orbit {
                cursor,
                focus,
                button: if right_on_ground { MouseButton::Right } else { MouseButton::Middle },
            });
            *drag.middle = None;
            *drag.edge_armed = false;
        }
    }
    if let Some(turn) = drag.orbit.as_mut() {
        let shaping = shaping.filter(|_| turn.button == MouseButton::Right);
        let released = mouse
            .as_ref()
            .is_some_and(|m| (shaping.is_some() || m.just_released(turn.button)) && !m.pressed(turn.button));
        if !released && !mouse.as_ref().is_some_and(|m| m.pressed(turn.button)) {
            *drag.orbit = None;
        } else {
            if let Some(next) = shaping.map(|(_, at)| at).or(cursor) {
                let delta = next - turn.cursor;
                turn.cursor = next;
                if delta.length_squared() > 0. {
                    follow.enabled = false;
                    travel.interrupt();
                    let angles = delta * drag_sensitivity(s_ref) * Vec2::new(4.2, 2.25) / viewport.height().max(1.);
                    for (mut camera, _, _) in &mut cameras {
                        revolve(&mut camera, turn.focus, angles);
                    }
                }
            }
            if released {
                *drag.orbit = None;
            }
            return;
        }
    }
    let middle_dragging = cursor.is_some()
        && mouse.as_ref().is_some_and(|m| {
            (button(MouseButton::Middle) && !alt && !m.pressed(MouseButton::Left) && !m.pressed(MouseButton::Right))
                || (drag.middle.is_some() && (m.pressed(MouseButton::Middle) || m.just_released(MouseButton::Middle)))
        });
    let released = mouse.as_ref().is_some_and(|m| m.just_released(MouseButton::Left) && !m.pressed(MouseButton::Left));
    let left = !middle_dragging
        && !keyboard.just_pressed(KeyCode::Escape)
        && (released || mouse.as_ref().is_some_and(|m| m.pressed(MouseButton::Left)));
    #[cfg(feature = "production-voxel-frontend")]
    let left = left && !drag.tray.as_deref().is_some_and(shaper::Tray::captured);
    let ground = drag.hand.as_deref_mut().and_then(|h| h.drag_ground(cursor.filter(|_| left)));
    if released {
        drag.cancel();
    }
    let middle_delta = if !middle_dragging || button(MouseButton::Middle) {
        *drag.middle = cursor.filter(|p| middle_dragging && p.is_finite());
        Vec2::ZERO
    } else if let Some(c) = cursor.filter(|p| p.is_finite()) {
        let d = drag.middle.replace(c).map_or(Vec2::ZERO, |prev| c - prev);
        if d.is_finite() {
            d
        } else {
            Vec2::ZERO
        }
    } else {
        *drag.middle = None;
        Vec2::ZERO
    };
    if middle_dragging || ground.is_some() {
        *drag.edge_armed = false;
        let drag_delta = ground.map_or(middle_delta, |(d, _)| d);
        if drag_delta == Vec2::ZERO {
            return;
        }
        let scaled = drag_delta * drag_sensitivity(s_ref);
        let base_extent = production_camera_extent(scene.profile_id);
        for (mut camera, projection, _) in &mut cameras {
            let h = viewport.height();
            let delta = match projection {
                Projection::Perspective(p) => ground
                    .zip(cursor)
                    .and_then(|((_, y), pos)| ground_plane_delta(&camera, p.fov, viewport, pos, scaled, y))
                    .unwrap_or_else(|| {
                        field_drag_delta(&camera, p.fov, perspective_depth(&camera, terrain.as_deref()), scaled, h)
                    }),
                Projection::Orthographic(p) => drag_pan_world_delta(
                    scaled,
                    h,
                    ortho_viewport_height(p, base_extent),
                    p.scale,
                    camera.rotation * Vec3::X,
                    camera.rotation * Vec3::Y,
                ),
                _ => Vec3::ZERO,
            };
            if delta != Vec3::ZERO {
                travel.interrupt();
                follow.enabled = false;
                camera.translation += delta;
            }
        }
        return;
    }
    let pressed = |a| f32::from(super::settings_runtime::is_action_pressed(s_ref, keys, a));
    let keys = Vec2::new(pressed(GA::PanRight) - pressed(GA::PanLeft), pressed(GA::PanUp) - pressed(GA::PanDown));
    let pad_pan = gamepad_world.as_deref().map_or(Vec2::ZERO, |g| g.pan);
    let edge = s_ref.is_none_or(|s| s.live_preview().kbm.edge_scrolling)
        && !ux_input::system_chord(&keyboard)
        && !mouse.as_ref().is_some_and(|m| m.get_pressed().next().is_some())
        && keys == Vec2::ZERO
        && pad_pan == Vec2::ZERO;
    if !edge {
        *drag.edge_armed = false;
    } else if cursor.is_some_and(|p| (p - viewport.min).min(viewport.max - p).min_element() >= EDGE) {
        *drag.edge_armed = true;
    }
    let pan_mult = s_ref.map_or(1.0, |s| f32::from(s.live_preview().kbm.pan_sensitivity) / 100.0);
    let axis = camera_pan_axis(
        keys,
        cursor.filter(|_| *drag.edge_armed).map(|p| p - viewport.min),
        viewport.size(),
        window.focused,
        pan_mult,
        pad_pan,
    );
    if axis == Vec2::ZERO {
        return;
    }
    travel.interrupt();
    follow.enabled = false;
    let base_extent = production_camera_extent(scene.profile_id);
    let step = 0.55 * time.delta_secs().min(0.05);
    for (mut camera, projection, _) in &mut cameras {
        let height = match projection {
            Projection::Orthographic(p) => ortho_viewport_height(p, base_extent) * p.scale,
            Projection::Perspective(p) => {
                (2. * perspective_depth(&camera, terrain.as_deref()) * (0.5 * p.fov).tan()).clamp(ENCOUNTER_HEIGHT, 80.)
            }
            _ => base_extent,
        };
        let (right, forward) = horizontal_axes(camera.rotation);
        camera.translation += (right * axis.x + forward * axis.y) * (height * step);
    }
}
