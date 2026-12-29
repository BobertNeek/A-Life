//! Camera input in game-window coordinates, independent of monitor layout.

use super::*;
use crate::terrain_lighting::PRODUCTION_CAMERA_MAX_ZOOM;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::math::{Rect, Vec2};

pub(super) const ENCOUNTER_HEIGHT: f32 = 4.8;
pub(super) const FIELD_HEIGHT: f32 = 9.8;

// Continue can reopen a free camera. The static scene origin is on the coast,
// nowhere near most creatures. Frame the hand or the opening portrait once,
// without turning on follow or carrying the previous world's selection across.
pub(super) fn carried_position(save: &PortableSaveFile) -> Option<Vec3> {
    let held = save.world.player_hold.as_ref()?.object_id;
    let obj = save.world.objects.iter().find(|o| o.id == held && !o.consumed)?;
    Some(world_position_for_render(obj.position, save.world.terrain.is_some()))
}

// A held creature takes priority. A loose object in the hand can have a
// different recipient on the card. Use today's tile and chunk for either
// resident, never a stale location from the last session.
pub(super) fn returning_portrait(
    residents: impl Iterator<Item = StableVoxelObjectRef>,
    hand: Option<WorldEntityId>,
    remembered: Option<WorldEntityId>,
) -> Option<StableVoxelObjectRef> {
    let mut recipient = None;
    for resident in residents {
        if resident.kind != StableVoxelRefKind::Creature || resident.stable_id.is_none() {
            continue;
        }
        if resident.stable_id == hand {
            return Some(resident);
        }
        if resident.stable_id == remembered {
            recipient = Some(resident);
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

pub(super) fn arrival_target(prepared: &Fvr04PreparedRuntimeScene, held: Option<Vec3>) -> Option<Arrival> {
    let state = &prepared.candidate.runtime_state;
    let terrain = state.terrain.as_ref().filter(|t| island::is_v2(t))?;
    let (p, resident) = if let Some(hand) = held {
        (hand, None)
    } else {
        let selected = prepared.candidate.selected?;
        let creature = prepared.creatures.creatures.iter().find(|c| c.record.stable_ref == selected)?;
        (creature.root_transform.translation, selected.stable_id.zip(state.returning_village.clone()))
    };
    let floor = terrain.surface().height(p.x, p.z).unwrap_or(p.y);
    Some(Arrival { ground: Vec3::new(p.x, floor, p.z), resident })
}

// Save just the initial field relative to the resident. Follow can translate
// it and zoom into the usual portrait without re-solving the bearing per tick.
#[derive(Resource)]
pub(super) struct ReturnField {
    pub id: WorldEntityId,
    pub mode: Fvr03ProductionVoxelCameraMode,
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
        mode: Fvr03ProductionVoxelCameraMode,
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
        clear_foreground(pose, focus, village);
        let offset = Transform { translation: pose.translation - self.ground, ..*pose };
        Some(ReturnField { id: *id, mode, height: island::view_height(projection), offset })
    }
}

// Meshes may still be streaming. Use the pavilion GLB's local post centres
// and collars and the Kiln's footprint. Leave 60 cm either side of the
// resident, preferring the usual bearing and then the smallest turn.
fn clear_foreground(pose: &mut Transform, focus: Vec3, village: &alife_world::Village) {
    choose_bearing(pose, focus, Some(village), |_| 0);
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
            for x in [-3.48, 3.48] {
                for z in [-2.84, 2.84] {
                    obstacles.push((
                        center + turn * Vec3::new(x, 0., z) * piece.scale,
                        0.36 * piece.scale,
                        3.1 * piece.scale,
                    ));
                }
            }
        } else if piece.kind == Building::Kiln.asset() {
            obstacles.push((center, piece.radius(), 1.43 * piece.scale));
        }
    }
    let mut best = *pose;
    let mut fewest = usize::MAX;
    for step in [0., 1., -1., 2., -2., 3., -3., 4., -4., 5., -5., 6.] {
        let mut candidate = *pose;
        if step != 0. {
            revolve(&mut candidate, focus, Vec2::new(step * std::f32::consts::FRAC_PI_6, 0.));
        }
        let eye = candidate.translation - focus;
        let reach = eye.with_y(0.).length();
        let along = eye.with_y(0.) / reach;
        let slope = eye.y / reach;
        if obstacles.iter().all(|&(center, radius, height)| {
            let delta = center - focus;
            let depth = delta.dot(along);
            depth <= 0.
                || depth - radius > reach
                || (depth - radius) * slope > height
                || delta.dot(*candidate.right()).abs() > radius + 0.60
        }) {
            // Prefer the smallest turn on ties, even if no view is fully clear.
            let blocked = obstructions(&candidate);
            if blocked < fewest {
                best = candidate;
                fewest = blocked;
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
    mode: Fvr03ProductionVoxelCameraMode,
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

// Play steps in from the island overview to the group around the hearth.
// Keep the player's distance preset, and leave closer views and orbit alone.
#[cfg(feature = "gpu-runtime")]
pub(super) fn frame_nursery(projection: &mut Projection) {
    if let Projection::Orthographic(camera) = projection {
        if let ScalingMode::FixedVertical { viewport_height } = camera.scaling_mode {
            const NURSERY_HEIGHT: f32 = 14.;
            if viewport_height > NURSERY_HEIGHT {
                camera.scale *= NURSERY_HEIGHT / viewport_height;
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
    #[cfg(feature = "gpu-runtime")]
    pub(super) dock: Option<ResMut<'w, care_dock::State>>,
}

impl CameraTravel<'_> {
    pub(super) fn interrupt(&mut self) {
        if let Some(map) = self.map.as_deref_mut() {
            map.cancel();
        }
        #[cfg(feature = "gpu-runtime")]
        if let Some(dock) = self.dock.as_deref_mut() {
            dock.hand_focus = None;
            dock.framing = None;
        }
    }
}

pub(super) fn yield_map_to_focus(
    follow: Res<Fvr04ProductionCreatureFollowResource>,
    map: Option<ResMut<menu::island_map::Glide>>,
    #[cfg(feature = "gpu-runtime")] dock: Option<Res<care_dock::State>>,
) {
    let focus = follow.enabled;
    #[cfg(feature = "gpu-runtime")]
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

fn scroll_lines(event: &MouseWheel, scale_factor: f32) -> Option<f32> {
    if !event.y.is_finite() {
        return None;
    }
    let lines = match event.unit {
        MouseScrollUnit::Line => event.y,
        MouseScrollUnit::Pixel => {
            if !scale_factor.is_finite() || scale_factor <= 0.0 {
                return None;
            }
            event.y / scale_factor / 100.0
        }
    };
    lines.is_finite().then_some(lines)
}

fn zoom_scale(scale: f32, wheel: f32, terrain_viewport_height: Option<f32>) -> f32 {
    let max = terrain_viewport_height.map_or(PRODUCTION_CAMERA_MAX_ZOOM, |h| 1600.0 / h);
    let min = terrain_viewport_height.map_or(0.35, |h| ENCOUNTER_HEIGHT / h);
    (scale * (-wheel * 0.10).exp()).clamp(min, max)
}

pub(super) fn zoom_camera(world: &mut World) {
    world.run_system_cached(apply_zoom).expect("camera zoom system");
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn camera_navigation_only_between_ticks(world: &mut World) -> bool {
    if !ordinary_world_input(world) {
        return false;
    }
    use bevy::prelude::Query;
    #[allow(clippy::too_many_arguments, reason = "Bevy injects independent system parameters and query filters.")]
    fn camera_only(
        menu_state: Option<Res<menu::MenuState>>,
        dock: Option<Res<care_dock::State>>,
        ux: Option<Res<Fvr05ProductionUxStateResource>>,
        conversation: Option<Res<ProductionConversationLineageUiState>>,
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

#[cfg(feature = "gpu-runtime")]
pub(crate) fn is_camera_only_key(world: &World, key: KeyCode) -> bool {
    use crate::player_settings::GameAction;
    if world.get_resource::<ButtonInput<KeyCode>>().is_some_and(ux_input::system_chord) {
        return false;
    }
    if matches!(
        key,
        KeyCode::Escape
            | KeyCode::Enter
            | KeyCode::NumpadEnter
            | KeyCode::Backspace
            | KeyCode::Space
            | KeyCode::KeyM
            | KeyCode::KeyQ
            | KeyCode::Digit1
            | KeyCode::Digit2
            | KeyCode::Digit3
            | KeyCode::F1
            | KeyCode::F2
            | KeyCode::F3
            | KeyCode::F4
            | KeyCode::F5
            | KeyCode::F6
            | KeyCode::F7
            | KeyCode::F8
            | KeyCode::F9
            | KeyCode::F10
            | KeyCode::F11
            | KeyCode::F12
    ) {
        return false;
    }
    const CAMERA_ONLY: [GameAction; 12] = [
        GameAction::PanUp,
        GameAction::PanDown,
        GameAction::PanLeft,
        GameAction::PanRight,
        GameAction::CameraOrbit,
        GameAction::CameraIsometric,
        GameAction::CameraReset,
        GameAction::FindCreature,
        GameAction::FollowToggle,
        GameAction::PrevCreature,
        GameAction::NextCreature,
        GameAction::UrgentCreature,
    ];
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let uses = |action: GameAction| {
        let slot = settings.map_or_else(|| action.default_slot(), |s| s.live_preview().kbm.slot_for(action));
        [slot.primary, slot.secondary].into_iter().flatten().any(|b| settings_runtime::bindable_to_keycode(b) == key)
    };
    CAMERA_ONLY.into_iter().any(uses) && !GameAction::ALL.into_iter().any(|a| !CAMERA_ONLY.contains(&a) && uses(a))
}

#[cfg(feature = "gpu-runtime")]
fn camera_button_action(action: crate::player_settings::GamepadAction) -> bool {
    use crate::player_settings::GamepadAction::*;
    matches!(action, NextCreature | PrevCreature | UrgentCreature | FollowToggle | ResetView)
}

#[cfg(feature = "gpu-runtime")]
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

#[cfg(feature = "gpu-runtime")]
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
    if world.contains_resource::<Fvr03ProductionVoxelSelectionResource>()
        && world.contains_resource::<Fvr04ProductionCreatureFollowResource>()
    {
        world.run_system_cached(handle_fvr04_camera_follow_input).expect("camera follow input");
    }
    if world.contains_resource::<Fvr03ProductionVoxelSceneResource>() {
        world.run_system_cached(handle_fvr03_camera_mode_input).expect("camera mode input");
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn apply_zoom(
    mut wheel: bevy::prelude::MessageReader<MouseWheel>,
    mut travel: CameraTravel,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<super::settings_runtime::GamepadWorldInput>>,
    time: Option<Res<Time>>,
    follow: Option<Res<Fvr04ProductionCreatureFollowResource>>,
    ui: bevy::prelude::Query<&UiPointer>,
    #[cfg(feature = "production-voxel-frontend")] mut shaper: shaper::WheelInput,
    mut cameras: bevy::prelude::Query<
        (&mut Projection, Option<&Camera>, Option<&mut Transform>),
        With<Fvr03ProductionVoxelCamera>,
    >,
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
        let m = f32::from(k.zoom_sensitivity) / 100.0;
        if k.invert_zoom {
            -m
        } else {
            m
        }
    });
    let dt = time.as_deref().map_or(0.016, Time::delta_secs).min(0.05);
    let pad_zoom = gamepad_world.as_deref().filter(|_| window.focused).map_or(0.0, |g| g.zoom_delta * 6.0 * dt);
    if wheel_delta == 0.0 && pad_zoom == 0.0 {
        return;
    }
    let over_ui = ui.iter().any(|i| *i != UiPointer::None);
    // Shaper tiles use Pickable::IGNORE. Route the same normalized sample once,
    // including when only the camera runs between simulation ticks.
    #[cfg(feature = "production-voxel-frontend")]
    let over_ui = over_ui
        || (wheel_delta != 0.
            && terrain.as_ref().is_some_and(|t| island::is_v2(&t.0))
            && shaper.capture(window, travel.dock.as_deref(), wheel_delta, pixel));
    for (mut projection, view, pose) in &mut cameras {
        let wheel_inside = !over_ui
            && view.is_none_or(|c| {
                c.viewport.is_none() || viewport_cursor(window, game_viewport(window, Some(c))).is_some()
            });
        let delta = pad_zoom + if wheel_inside { wheel_delta * kbm_zoom } else { 0.0 };
        if delta == 0.0 || !delta.is_finite() {
            continue;
        }
        // Follow owns the centre of a portrait. A controller has no mouse
        // target, so a parked pointer must not steer its zoom either.
        let viewport = game_viewport(window, view);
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
                let height = terrain.is_some().then_some(match camera.scaling_mode {
                    ScalingMode::FixedVertical { viewport_height } => viewport_height,
                    _ => 32.0,
                });
                let old = camera.scale;
                camera.scale = zoom_scale(old, delta, height);
                if old == camera.scale {
                    continue;
                }
                if let (Some(((cursor, _), mut pose)), ScalingMode::FixedVertical { viewport_height }) =
                    (anchor, &camera.scaling_mode)
                {
                    let shift = drag_pan_world_delta(
                        (cursor - viewport.center()) * (camera.scale - old),
                        viewport.height(),
                        *viewport_height,
                        1.,
                        *pose.right(),
                        *pose.up(),
                    );
                    pose.translation += shift;
                }
            }
            _ => continue,
        }
        travel.interrupt();
    }
}

// Reproject the old ground hit at the new FOV, translating parallel to
// the ground. Never chase a sky ray or a horizon hundreds of metres away.
fn field_zoom_shift(
    pose: &Transform,
    viewport: Rect,
    cursor: Vec2,
    old: f32,
    new: f32,
    terrain: &alife_world::TerrainSurface,
) -> Vec3 {
    let ray = god_hand::hover_ray(pose, old, viewport.size(), (cursor - viewport.min) / viewport.size());
    let eye = pose.translation;
    let dir = ray.normalize();
    let Some(hit) = terrain.ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 80.) else {
        return Vec3::ZERO;
    };
    let pixels = (cursor - viewport.center()) * (1. - (old * 0.5).tan() / (new * 0.5).tan());
    ground_plane_delta(pose, new, viewport, cursor, pixels, hit.y)
        .filter(|delta| delta.length() <= 12.)
        .unwrap_or(Vec3::ZERO)
}

const EDGE: f32 = 16.0;

fn camera_pan_axis(
    keys: Vec2,
    cursor: Option<Vec2>,
    window_size: Vec2,
    focused: bool,
    keyboard_speed: f32,
    stick: Vec2,
) -> Vec2 {
    if !focused {
        return Vec2::ZERO;
    }
    let mut axis = keys;
    if let Some(c) = cursor.filter(|p| p.x >= 0.0 && p.y >= 0.0 && p.x < window_size.x && p.y < window_size.y) {
        axis.x += f32::from(c.x >= window_size.x - EDGE) - f32::from(c.x < EDGE);
        axis.y += f32::from(c.y < EDGE) - f32::from(c.y >= window_size.y - EDGE);
    }
    let kb = axis.clamp_length_max(1.0) * keyboard_speed;
    if stick.length_squared() > 1e-6 {
        (kb + stick.clamp_length_max(2.0)).clamp_length_max(3.0)
    } else {
        kb
    }
}

fn drag_pan_world_delta(drag_pixels: Vec2, window_height: f32, extent: f32, scale: f32, right: Vec3, up: Vec3) -> Vec3 {
    if !drag_pixels.is_finite()
        || !window_height.is_finite()
        || window_height <= 1.0
        || !extent.is_finite()
        || extent <= 0.0
        || !scale.is_finite()
        || scale <= 0.0
        || !right.is_finite()
        || !up.is_finite()
    {
        return Vec3::ZERO;
    }
    let det = right.x * up.z - right.z * up.x;
    if !det.is_finite() || det.abs() <= 1.0e-3 {
        return Vec3::ZERO;
    }
    let s = Vec2::new(-drag_pixels.x, drag_pixels.y) * ((extent * scale) / window_height);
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
    let right = (pose.rotation * Vec3::X).with_y(0.0).normalize_or_zero();
    let forward = (pose.rotation * Vec3::NEG_Z).with_y(0.0).normalize_or_zero();
    let slope = pose.forward().y.abs().max(0.15);
    (forward * (pixels.y / slope) - right * pixels.x) * (extent / height)
}

// Project both cursor positions onto the height we grabbed. Sampling new terrain
// heights while crossing a cliff would pull the camera toward the cliff.
fn ground_plane_delta(
    camera: &Transform,
    fov: f32,
    viewport: Rect,
    cursor: Vec2,
    pixels: Vec2,
    ground_y: f32,
) -> Option<Vec3> {
    let intersect = |pos: Vec2| {
        let uv = (pos - viewport.min) / viewport.size();
        let ray = god_hand::hover_ray(camera, fov, viewport.size(), uv);
        let depth = (ground_y - camera.translation.y) / ray.y;
        (ray.y < -0.05 && (0.0..=2600.0).contains(&depth)).then_some(ray * depth)
    };
    Some((intersect(cursor - pixels)? - intersect(cursor)?).with_y(0.0))
}

fn sample_drag_delta(anchor: &mut Option<Vec2>, cursor: Option<Vec2>, active: bool, fresh_press: bool) -> Vec2 {
    if !active || fresh_press {
        *anchor = None;
    }
    let Some(cursor) = cursor.filter(|p| active && p.is_finite()) else {
        *anchor = None;
        return Vec2::ZERO;
    };
    let delta = anchor.map_or(Vec2::ZERO, |prev| cursor - prev);
    *anchor = Some(cursor);
    if delta.is_finite() {
        delta
    } else {
        Vec2::ZERO
    }
}

struct Orbit {
    button: MouseButton,
    cursor: Vec2,
    focus: Vec3,
}

// A single fixed pivot prevents the view climbing a hill as the camera turns.
// Keep a level horizon and never flip over or look up from below the island.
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
    selection: Option<Res<'w, Fvr03ProductionVoxelSelectionResource>>,
    ui: bevy::prelude::Query<'w, 's, &'static UiPointer>,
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
    windows: bevy::prelude::Query<&bevy::window::Window, With<bevy::window::PrimaryWindow>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut cameras: bevy::prelude::Query<(&mut Transform, &Projection, Option<&Camera>), With<Fvr03ProductionVoxelCamera>>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<super::settings_runtime::GamepadWorldInput>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<crate::ProductionConversationLineageUiState>>,
) {
    use crate::player_settings::{GameAction, GamepadAction};
    if let Some(frame) = frame {
        if drag.frame.is_some_and(|p| p.wrapping_add(1) != frame.0)
            && !mouse.as_ref().is_some_and(|m| m.just_pressed(MouseButton::Left))
        {
            drag.cancel();
        }
        *drag.frame = Some(frame.0);
    }
    #[cfg(feature = "gpu-runtime")]
    if conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts()) {
        drag.cancel();
        return;
    }
    let s_ref = settings.as_deref();
    let player_mode = ux.as_ref().is_none_or(|s| !s.debug_mode);
    let idle_keys = ButtonInput::default();
    let keys = ux_input::player_keys(&keyboard, &idle_keys);
    let snap = [
        GameAction::FindCreature,
        GameAction::FollowToggle,
        GameAction::PrevCreature,
        GameAction::NextCreature,
        GameAction::CameraReset,
        GameAction::CameraOrbit,
        GameAction::CameraIsometric,
    ]
    .into_iter()
    .any(|a| super::settings_runtime::is_action_just_pressed(s_ref, keys, a))
        || gamepad_world.as_deref().is_some_and(|p| {
            [
                GamepadAction::FollowToggle,
                GamepadAction::PrevCreature,
                GamepadAction::NextCreature,
                GamepadAction::ResetView,
                GamepadAction::UrgentCreature,
            ]
            .into_iter()
            .any(|a| p.consumed_action(a))
        })
        || (player_mode && super::settings_runtime::is_action_just_pressed(s_ref, keys, GameAction::UrgentCreature));
    if snap {
        drag.cancel();
        return;
    }

    let Ok(window) = windows.single() else {
        drag.cancel();
        return;
    };
    if !window.focused || keyboard.just_pressed(KeyCode::Escape) {
        drag.cancel();
        return;
    }
    let viewport = game_viewport(window, cameras.iter().find_map(|(_, _, v)| v));
    let cursor = viewport_cursor(window, viewport).filter(|_| drag.ui.iter().all(|i| *i == UiPointer::None));
    if cursor.is_none() {
        // Never turn a trip across the HUD or another monitor into one
        // enormous drag sample on re-entry.
        drag.cancel();
    }
    let button = |b| mouse.as_ref().is_some_and(|m| m.just_pressed(b));
    if cursor.is_some() && (button(MouseButton::Left) || button(MouseButton::Right)) {
        // Stop a pending map or orchard glide at button-down. Waiting for
        // drag slop or the hold timer moves the target out from under us.
        travel.interrupt();
    }
    let alt = keyboard.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
    // A fresh press cannot inherit the last right drag's pivot, even
    // when the intervening release arrived in this same input batch.
    if button(MouseButton::Right) && drag.orbit.as_ref().is_some_and(|o| o.button == MouseButton::Right) {
        *drag.orbit = None;
    }
    let right_on_ground = button(MouseButton::Right)
        && !fvr05_overlay_modifier_pressed(&keyboard)
        && drag.hand.as_ref().is_none_or(|h| !h.right_claimed)
        && drag.selection.as_ref().and_then(|s| s.hovered).is_none_or(|h| h.kind == StableVoxelRefKind::Tile);
    #[cfg(feature = "production-voxel-frontend")]
    let right_on_ground = right_on_ground && !drag.tray.as_deref().is_some_and(shaper::Tray::captured);
    // Shaper consumes the button edges in Update, so a stale hover from
    // before editing cannot claim this turn for a creature or a toy.
    #[cfg(feature = "production-voxel-frontend")]
    let shaping = if let Some(tray) = drag.tray.as_deref_mut().filter(|t| t.captured()) {
        let sample = tray
            .turn_sample(window.cursor_position())
            .filter(|(origin, at)| cursor.is_some() && viewport.contains(*origin) && viewport.contains(*at));
        if sample.is_none() && drag.orbit.as_ref().is_some_and(|o| o.button == MouseButton::Right) {
            *drag.orbit = None;
        }
        sample
    } else {
        None
    };
    #[cfg(not(feature = "production-voxel-frontend"))]
    let shaping: Option<(Vec2, Vec2)> = None;
    let right_on_ground = right_on_ground || (shaping.is_some() && drag.orbit.is_none());
    // Decide who owns the gesture on the first frame. Crossing a creature
    // during a turn must not lead it, and walking off one must not turn.
    if (right_on_ground || (alt && button(MouseButton::Middle)))
        && drag.hand.as_ref().is_none_or(|h| h.held.is_none() && h.leading.is_none())
        && !mouse.as_ref().is_some_and(|m| m.pressed(MouseButton::Left))
    {
        let start = shaping.filter(|_| right_on_ground).map(|(origin, _)| origin).or(cursor);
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
                    let (sx, sy) = s_ref.map_or((1., 1.), |s| {
                        let k = &s.live_preview().kbm;
                        (
                            f32::from(k.drag_sensitivity_x) * if k.invert_drag_x { -0.01 } else { 0.01 },
                            f32::from(k.drag_sensitivity_y) * if k.invert_drag_y { -0.01 } else { 0.01 },
                        )
                    });
                    let angles = delta * Vec2::new(4.2 * sx, 2.25 * sy) / viewport.height().max(1.);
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
    let middle_delta = sample_drag_delta(
        &mut drag.middle,
        cursor,
        middle_dragging,
        mouse.as_ref().is_some_and(|m| m.just_pressed(MouseButton::Middle)),
    );
    if middle_dragging || ground.is_some() {
        *drag.edge_armed = false;
        let drag_delta = ground.map_or(middle_delta, |(d, _)| d);
        if drag_delta == Vec2::ZERO {
            return;
        }
        let scaled = s_ref.map_or(drag_delta, |s| {
            let k = &s.live_preview().kbm;
            let sx = f32::from(k.drag_sensitivity_x) / 100.0 * if k.invert_drag_x { -1.0 } else { 1.0 };
            let sy = f32::from(k.drag_sensitivity_y) / 100.0 * if k.invert_drag_y { -1.0 } else { 1.0 };
            Vec2::new(drag_delta.x * sx, drag_delta.y * sy)
        });
        let base_extent = production_camera_extent(scene.profile_id);
        for (mut camera, projection, _) in &mut cameras {
            let h = viewport.height();
            let delta = match projection {
                Projection::Perspective(p) => ground
                    .zip(cursor)
                    .and_then(|((_, y), pos)| ground_plane_delta(&camera, p.fov, viewport, pos, scaled, y))
                    .unwrap_or_else(|| {
                        let depth = terrain.as_ref().map_or(24.0, |t| {
                            camera.translation.distance(island::focus_on_surface(&camera, t.0.surface()))
                        });
                        field_drag_delta(&camera, p.fov, depth, scaled, h)
                    }),
                Projection::Orthographic(p) => {
                    let ext = match p.scaling_mode {
                        ScalingMode::FixedVertical { viewport_height } => viewport_height,
                        _ => base_extent,
                    };
                    drag_pan_world_delta(scaled, h, ext, p.scale, camera.rotation * Vec3::X, camera.rotation * Vec3::Y)
                }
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
    let keys = Vec2::new(
        pressed(GameAction::PanRight) - pressed(GameAction::PanLeft),
        pressed(GameAction::PanUp) - pressed(GameAction::PanDown),
    );
    let pad_pan = gamepad_world.as_deref().map_or(Vec2::ZERO, |g| g.pan);
    // Enter the edge from the game area. A parked cursor at launch, after
    // Home/Tab, or after returning from a panel must not steal the camera.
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
    for (mut camera, projection, _) in &mut cameras {
        let height = match projection {
            Projection::Orthographic(p) => match p.scaling_mode {
                ScalingMode::FixedVertical { viewport_height } => viewport_height * p.scale,
                _ => production_camera_extent(scene.profile_id) * p.scale,
            },
            Projection::Perspective(p) => {
                let depth = terrain
                    .as_ref()
                    .map_or(24., |t| camera.translation.distance(island::focus_on_surface(&camera, t.0.surface())));
                (2. * depth * (0.5 * p.fov).tan()).clamp(ENCOUNTER_HEIGHT, 80.)
            }
            _ => production_camera_extent(scene.profile_id),
        };
        let dist = height * 0.55 * time.delta_secs().min(0.05);
        let right = (camera.rotation * Vec3::X).with_y(0.0).normalize_or_zero();
        let forward = (camera.rotation * Vec3::NEG_Z).with_y(0.0).normalize_or_zero();
        camera.translation += (right * axis.x + forward * axis.y) * dist;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn return_from_the_kiln_clears_the_post_and_keeps_the_distance_preset() {
        use alife_world::{sanctuary::Building, Piece, Village};
        use Fvr03ProductionVoxelCameraMode::{Orbit, OrthographicIsometric};
        let origin = Vec3::new(23., 7., 51.);
        let piece = |kind: Building, at: Vec3| Piece {
            kind: kind.asset().into(),
            x: at.x,
            z: at.z,
            yaw: 0.,
            scale: 1.,
            born: 0,
        };
        let kiln = origin + Vec3::new(2.07, 0., -0.53);
        let ground = kiln + Vec3::Z * 1.65;
        let focus = ground + Vec3::Y * 0.70;
        let post = origin + Vec3::new(3.48, 0., 2.84);
        let mut village = Village::default();
        village.pieces.insert(1, piece(Building::Pavilion, origin));
        village.pieces.insert(2, piece(Building::Kiln, kiln));
        let arrival = Arrival { ground, resident: Some((WorldEntityId(7), village.into())) };
        let mut pose = production_follow_camera_transform(OrthographicIsometric, 30., ground);
        assert!((post - ground).dot(*pose.right()).abs() < 0.4);
        for scale in [0.70, 1., 1.45] {
            for (mode, mut lens) in [
                (OrthographicIsometric, Projection::Orthographic(OrthographicProjection::default_3d())),
                (Orbit, Projection::Perspective(default())),
            ] {
                let field = arrival.frame(&mut pose, &mut lens, mode, 30., scale).unwrap();
                assert!((post - ground).dot(*pose.right()).abs() > 1.);
                assert!((kiln - ground).dot(*pose.forward()) > 0.);
                assert!(pose.forward().dot((focus - pose.translation).normalize()) > 0.99999);
                let height = match &lens {
                    Projection::Perspective(p) => 2. * pose.translation.distance(focus) * (0.5 * p.fov).tan(),
                    _ => island::view_height(&lens),
                };
                assert!((height - FIELD_HEIGHT * scale).abs() < 1e-4);
                let moved = field.at(ground + Vec3::X);
                assert_eq!(moved.rotation, pose.rotation);
                assert!(moved.translation.distance(pose.translation + Vec3::X) < 1e-4);
            }
        }
    }

    #[test]
    fn a_relocated_kiln_in_front_requires_a_turn_but_one_behind_does_not() {
        use alife_world::{sanctuary::Building, Piece, Village};
        let ground = Vec3::new(70., 4., 32.);
        let focus = ground + Vec3::Y * 0.70;
        let original = island::field_view(ground);
        for sign in [-1., 1.] {
            let mut village = Village::default();
            let kiln = ground + Vec3::Z * (2. * sign);
            village.pieces.insert(
                1,
                Piece { kind: Building::Kiln.asset().into(), x: kiln.x, z: kiln.z, yaw: 1., scale: 1., born: 0 },
            );
            let mut pose = original;
            clear_foreground(&mut pose, focus, &village);
            if sign > 0. {
                assert!((kiln - ground).dot(*pose.right()).abs() > 1.25);
            } else {
                assert_eq!(pose, original);
            }
        }
    }

    #[test]
    fn orbit_keeps_pivot_level_and_pitch_bounded() {
        let focus = Vec3::new(90., 10., 183.);
        for radius in [24., 650.] {
            let mut cam =
                Transform::from_translation(focus + Vec3::new(0., 0.6, 0.8) * radius).looking_at(focus, Vec3::Y);
            revolve(&mut cam, focus, Vec2::new(std::f32::consts::FRAC_PI_2, -1.));
            assert!(cam.translation.x < focus.x - radius * 0.97);
            for pitch in [-5., 1., 5., -0.2] {
                revolve(&mut cam, focus, Vec2::new(0.83, pitch));
                assert!((cam.translation + *cam.forward() * radius).distance(focus) < 0.002);
                assert!((0.15..0.995).contains(&-cam.forward().y));
                assert!(cam.right().y.abs() < 0.0001);
            }
        }
    }
    use bevy::{camera::OrthographicProjection, math::UVec2, window::WindowResolution};

    fn zoom_app(scale_factor: f32) -> (App, Entity, Entity) {
        let mut app = App::new();
        app.add_message::<MouseWheel>().add_systems(Update, zoom_camera);
        let mut resolution = WindowResolution::new(1280, 720);
        resolution.set_scale_factor(scale_factor);
        let window = app.world_mut().spawn((Window { resolution, focused: true, ..default() }, PrimaryWindow)).id();
        let camera = app
            .world_mut()
            .spawn((
                Projection::Orthographic(OrthographicProjection {
                    scaling_mode: ScalingMode::FixedVertical { viewport_height: 30.0 },
                    ..OrthographicProjection::default_3d()
                }),
                Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric },
            ))
            .id();
        (app, window, camera)
    }

    fn scroll(app: &mut App, window: Entity, events: &[(MouseScrollUnit, f32)]) {
        for &(unit, y) in events {
            app.world_mut().write_message(MouseWheel {
                phase: bevy::input::touch::TouchPhase::Moved,
                unit,
                x: 0.0,
                y,
                window,
            });
        }
        app.update();
    }

    fn camera_scale(app: &App, camera: Entity) -> f32 {
        match app.world().get::<Projection>(camera).unwrap() {
            Projection::Orthographic(p) => p.scale,
            _ => panic!("expected orthographic camera"),
        }
    }

    #[test]
    fn viewport_bars_pan_speed_and_focus_gating() {
        let mut window = Window { focused: true, resolution: WindowResolution::new(1280, 720), ..default() };
        window.resolution.set_scale_factor(2.0);
        let camera = Camera {
            viewport: Some(bevy::camera::Viewport {
                physical_position: UVec2::new(160, 60),
                physical_size: UVec2::new(960, 600),
                ..default()
            }),
            ..default()
        };
        let vp = game_viewport(&window, Some(&camera));
        assert_eq!(vp.size(), Vec2::new(480.0, 300.0));
        let mut anchor = None;
        window.set_cursor_position(Some(Vec2::new(80.0, 180.0)));
        assert_eq!(sample_drag_delta(&mut anchor, viewport_cursor(&window, vp), true, false), Vec2::ZERO);
        window.set_cursor_position(Some(Vec2::new(84.0, 180.0)));
        assert_eq!(sample_drag_delta(&mut anchor, viewport_cursor(&window, vp), true, false), Vec2::new(4.0, 0.0));
        window.set_cursor_position(Some(Vec2::new(79.0, 180.0)));
        assert!(viewport_cursor(&window, vp).is_none());

        let size = Vec2::new(1280.0, 720.0);
        assert_eq!(camera_pan_axis(Vec2::X, None, size, true, 2.0, Vec2::ZERO), Vec2::X * 2.0);
        assert_eq!(camera_pan_axis(Vec2::ZERO, None, size, true, 0.2, Vec2::X * 2.0), Vec2::X * 2.0);
        assert_eq!(camera_pan_axis(Vec2::X, Some(Vec2::new(1279.0, 360.0)), size, false, 1.0, Vec2::X), Vec2::ZERO);
    }

    #[test]
    fn wheel_zoom_clamping_and_invalid_scroll_samples() {
        let (mut app, window, camera) = zoom_app(2.0);
        scroll(
            &mut app,
            window,
            &[
                (MouseScrollUnit::Line, f32::NAN),
                (MouseScrollUnit::Pixel, f32::INFINITY),
                (MouseScrollUnit::Pixel, 100.0),
            ],
        );
        assert_eq!(camera_scale(&app, camera), zoom_scale(1.0, 0.5, None));

        // Wheel inside letterbox bar ignored without blocking stick zoom
        app.world_mut().entity_mut(camera).insert(Camera {
            viewport: Some(bevy::camera::Viewport {
                physical_position: UVec2::new(160, 0),
                physical_size: UVec2::new(960, 720),
                ..default()
            }),
            ..default()
        });
        app.world_mut().get_mut::<Window>(window).unwrap().set_cursor_position(Some(Vec2::new(20.0, 180.0)));
        let before = camera_scale(&app, camera);
        scroll(&mut app, window, &[(MouseScrollUnit::Line, 2.0)]);
        assert_eq!(camera_scale(&app, camera), before);

        // Zoom roundtrip & bounds
        let wide = zoom_scale(1.0, -30.0, Some(30.0));
        assert!((zoom_scale(wide, 30.0, Some(30.0)) - 1.0).abs() < 1e-4);
        assert!((zoom_scale(1.0, 10_000.0, Some(30.0)) * 30.0 - ENCOUNTER_HEIGHT).abs() < 1e-5);
        assert_eq!(zoom_scale(1.0, -10_000.0, None), PRODUCTION_CAMERA_MAX_ZOOM);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn between_ticks_scroll_stick_focus_and_ui_capture() {
        let (mut app, window, camera) = zoom_app(1.0);
        app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
        assert!(!camera_navigation_only_between_ticks(app.world_mut()));
        app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
        assert!(camera_navigation_only_between_ticks(app.world_mut()));

        app.world_mut().write_message(MouseWheel {
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window,
        });
        zoom_camera(app.world_mut());
        let zoomed = zoom_scale(1.0, 1.0, None);
        assert_eq!(camera_scale(&app, camera), zoomed);
        app.update();
        assert_eq!(camera_scale(&app, camera), zoomed);

        app.insert_resource(settings_runtime::GamepadWorldInput { zoom_delta: 1.0, ..default() });
        drive_camera_between_ticks(app.world_mut());
        assert!(camera_scale(&app, camera) < zoomed);
        app.world_mut().spawn(UiPointer::Hovered);
        assert!(!camera_navigation_only_between_ticks(app.world_mut()));
    }

    #[test]
    fn field_zoom_preserves_off_center_hits_and_ignores_the_sky() {
        let terrain = alife_world::island_terrain();
        let surface = terrain.surface();
        let ground = Vec3::new(80., surface.height(80., 250.).unwrap(), 250.);
        let pose = Transform::from_translation(ground + Vec3::new(2., 7., 15.)).looking_at(ground, Vec3::Y);
        let viewport = Rect::new(120., 50., 1400., 770.);
        let cursor = viewport.center() + Vec2::new(125., 95.);
        let hit = |camera: &Transform, fov| {
            let dir = god_hand::hover_ray(camera, fov, viewport.size(), (cursor - viewport.min) / viewport.size())
                .normalize();
            let eye = camera.translation;
            let p = surface.ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 80.).unwrap();
            Vec3::new(p.x, p.y, p.z)
        };
        let before = hit(&pose, 1.1);
        let mut after = pose;
        after.translation += field_zoom_shift(&pose, viewport, cursor, 1.1, 0.99, surface);
        assert_ne!(after.translation, pose.translation);
        assert!(before.distance(hit(&after, 0.99)) < 0.002);
        assert_eq!(field_zoom_shift(&pose, viewport, viewport.min, 1.1, 0.99, surface), Vec3::ZERO);
    }

    #[test]
    fn perspective_ground_drag_keeps_the_grabbed_point_under_the_cursor() {
        let pose = Transform::from_xyz(40., 25., 80.).looking_at(Vec3::ZERO, Vec3::Y);
        let viewport = Rect::new(100., 30., 1380., 750.);
        let cursor = Vec2::new(845., 558.);
        let pixels = Vec2::new(92., 113.);
        let hit = |pos| {
            let ray = god_hand::hover_ray(&pose, 0.95, viewport.size(), (pos - viewport.min) / viewport.size());
            pose.translation + ray * ((4. - pose.translation.y) / ray.y)
        };
        let delta = ground_plane_delta(&pose, 0.95, viewport, cursor, pixels, 4.).unwrap();
        assert!((hit(cursor) + delta).distance(hit(cursor - pixels)) < 1e-4);
        assert!(ground_plane_delta(&pose, 0.95, viewport, viewport.min, pixels, 4.).is_none());
    }

    #[test]
    fn field_and_orthographic_drag_math_handles_roll_pitch_and_singularities() {
        let pose = Transform::from_xyz(0.0, 5.0, 24.0).looking_at(Vec3::ZERO, Vec3::Y);
        let p = Vec2::new(120.0, 40.0);
        let d = field_drag_delta(&pose, 0.8, 24.0, p, 900.0);
        assert!(d.x < 0.0 && d.z < 0.0 && d.y == 0.0 && -d == field_drag_delta(&pose, 0.8, 24.0, -p, 900.0));
        assert_eq!(field_drag_delta(&pose, 0.8, 24.0, p, 0.0), Vec3::ZERO);

        let delta = drag_pan_world_delta(Vec2::new(100.0, -50.0), 600.0, 30.0, 2.0, Vec3::X, Vec3::NEG_Z);
        assert!((delta - Vec3::new(-10.0, 0.0, 5.0)).length() < 1e-5);
        assert_eq!(drag_pan_world_delta(Vec2::NAN, 600.0, 30.0, 1.0, Vec3::X, Vec3::NEG_Z), Vec3::ZERO);
        assert_eq!(drag_pan_world_delta(Vec2::ONE, 600.0, 30.0, 1.0, Vec3::X, Vec3::X), Vec3::ZERO);

        for (pitch, yaw, roll) in
            [(0.002_f32, 0.0_f32, 0.0_f32), (0.75, 1.0, 0.6), (std::f32::consts::FRAC_PI_2, -2.0, 0.6)]
        {
            let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch) * Quat::from_rotation_z(roll);
            let (right, up) = (rot * Vec3::X, rot * Vec3::Y);
            let drag = Vec2::new(71.0, -93.0);
            let delta = drag_pan_world_delta(drag, 600.0, 30.0, 2.0, right, up);
            let observed = Vec2::new(-right.dot(delta), up.dot(delta)) * (600.0 / 60.0);
            assert!((observed - drag).length() < 0.002);
        }
    }
}
