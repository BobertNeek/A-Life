//! Camera input in game-window coordinates, independent of monitor layout.

use super::*;
use crate::terrain_lighting::PRODUCTION_CAMERA_MAX_ZOOM;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::math::Rect;

/// A manual camera command owns the view, including on render-only frames.
#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct CameraTravel<'w> {
    map: Option<ResMut<'w, menu::island_map::Glide>>,
    #[cfg(feature = "gpu-runtime")]
    dock: Option<ResMut<'w, care_dock::State>>,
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

/// Follow can start from the HUD, the hand, keyboard, or a gamepad. Check the
/// resulting state before a previous map trip can overwrite the camera pose.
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

// The camera can occupy only part of the primary window. Use the current
// physical viewport even before Bevy refreshes its target after a resize.
pub(super) fn game_viewport(window: &Window, camera: Option<&Camera>) -> Rect {
    let Some(view) = camera.and_then(|camera| camera.viewport.as_ref()) else {
        return Rect::from_corners(Vec2::ZERO, window.size());
    };
    let scale = window.resolution.scale_factor();
    Rect {
        min: view.physical_position.as_vec2() / scale,
        max: (view.physical_position + view.physical_size).as_vec2() / scale,
    }
}

pub(super) fn viewport_cursor(window: &Window, viewport: Rect) -> Option<Vec2> {
    window
        .cursor_position()
        .filter(|p| window.focused && p.cmpge(viewport.min).all() && p.cmplt(viewport.max).all())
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
            // Winit supplies physical pixels. Use logical pixels and Bevy's
            // approximate 100-pixel line equivalent; leave wheel lines unchanged.
            event.y / scale_factor / MouseScrollUnit::SCROLL_UNIT_CONVERSION_FACTOR
        }
    };
    lines.is_finite().then_some(lines)
}

pub(super) const ENCOUNTER_HEIGHT: f32 = 4.8;
pub(super) const FIELD_HEIGHT: f32 = 9.8;

fn zoom_scale(scale: f32, wheel: f32, terrain_viewport_height: Option<f32>) -> f32 {
    let maximum = terrain_viewport_height.map_or(PRODUCTION_CAMERA_MAX_ZOOM, |h| 1600.0 / h);
    // Profiles use different base extents. Clamp the actual terrain view in metres
    // so a low-end profile cannot zoom through the character-sized close view.
    let minimum = terrain_viewport_height.map_or(0.35, |h| ENCOUNTER_HEIGHT / h);
    (scale * (-wheel * 0.10).exp()).clamp(minimum, maximum)
}

// The ordinary Update and a render-only frame must share one MessageReader.
// Wheel events live for two frames, including across a tick publication.
pub(super) fn zoom_camera(world: &mut World) {
    world
        .run_system_cached(apply_zoom)
        .expect("camera zoom system");
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn camera_navigation_only_between_ticks(world: &mut World) -> bool {
    use bevy::prelude::{Interaction, Query};

    fn camera_only(
        menu_state: Option<Res<menu::MenuState>>,
        dock: Option<Res<care_dock::State>>,
        ux: Option<Res<Fvr05ProductionUxStateResource>>,
        conversation: Option<Res<ProductionConversationLineageUiState>>,
        pad: Option<Res<settings_runtime::GamepadWorldInput>>,
        hud: Option<Res<status_hud::HudInput>>,
        interactions: Query<&Interaction>,
        windows: Query<&Window, With<PrimaryWindow>>,
    ) -> bool {
        // UI capture is ordinarily refreshed in Update. Check this frame's
        // hover/press and modal states before letting camera-only controls
        // bypass waiting for the live tick worker.
        windows.iter().all(|w| w.focused)
            && !menu_state
                .as_ref()
                .is_some_and(|s| s.deferred_shortcut.is_some())
            && menu::world_input_allowed(menu_state)
            && !hud.is_some_and(|s| s.action.is_some() || s.deferred_panel.is_some() || s.held)
            && !dock.as_ref().is_some_and(|s| {
                s.hand_focus.is_some()
                    || s.framing.is_some()
                    || s.garden_armed
                    || s.garden_ground_click
            })
            && care_dock::world_input_allowed(dock)
            && !ux.as_ref().is_some_and(|s| s.debug_mode)
            && !conversation.is_some_and(|s| s.blocks_world_shortcuts())
            && !pad.is_some_and(|s| s.just_pressed.iter().any(|&a| !camera_button_action(a)))
            && interactions.iter().all(|i| *i == Interaction::None)
    }

    world.run_system_cached(camera_only).unwrap_or(false)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn is_camera_only_key(world: &World, key: KeyCode) -> bool {
    use crate::player_settings::GameAction;

    if let Some(keyboard) = world.get_resource::<ButtonInput<KeyCode>>() {
        if keyboard.any_pressed([
            KeyCode::ControlLeft,
            KeyCode::ControlRight,
            KeyCode::AltLeft,
            KeyCode::AltRight,
            KeyCode::SuperLeft,
            KeyCode::SuperRight,
        ]) {
            return false;
        }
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
    const CAMERA_ONLY_ACTIONS: [GameAction; 12] = [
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
    let action_uses_key = |action: GameAction| {
        let slot = settings.map_or_else(
            || action.default_slot(),
            |s| s.live_preview().kbm.slot_for(action),
        );
        [slot.primary, slot.secondary]
            .into_iter()
            .flatten()
            .any(|bound| settings_runtime::bindable_to_keycode(bound) == key)
    };
    CAMERA_ONLY_ACTIONS.into_iter().any(action_uses_key)
        && !GameAction::ALL
            .into_iter()
            .any(|action| !CAMERA_ONLY_ACTIONS.contains(&action) && action_uses_key(action))
}

#[cfg(feature = "gpu-runtime")]
fn camera_button_action(action: crate::player_settings::GamepadAction) -> bool {
    use crate::player_settings::GamepadAction::*;
    matches!(
        action,
        NextCreature | PrevCreature | UrgentCreature | FollowToggle | ResetView
    )
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn is_camera_only_button(
    world: &World,
    button: bevy::input::gamepad::GamepadButton,
) -> bool {
    use crate::player_settings::GamepadAction;
    let Some(pad) = world.get_resource::<settings_runtime::GamepadWorldInput>() else {
        return false;
    };
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let mut matches = GamepadAction::ALL.into_iter().filter(|&action| {
        settings
            .map_or_else(
                || Some(action.default_button()),
                |s| s.live_preview().controller.button_for(action),
            )
            .map(settings_runtime::bindable_to_gamepad_button)
            == Some(button)
    });
    // A press can be a menu binding even if it isn't in GamepadWorldInput.
    matches
        .next()
        .is_some_and(|a| camera_button_action(a) && pad.consumed_action(a))
        && matches.next().is_none()
}

#[cfg(all(test, feature = "gpu-runtime"))]
fn try_scroll_between_ticks(world: &mut World) -> bool {
    if !camera_navigation_only_between_ticks(world) {
        return false;
    }
    zoom_camera(world);
    true
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn drive_camera_between_ticks(world: &mut World) {
    if world
        .get_resource::<bevy::ecs::message::Messages<MouseWheel>>()
        .is_some_and(|events| !events.is_empty())
        || world
            .get_resource::<settings_runtime::GamepadWorldInput>()
            .is_some_and(|pad| pad.zoom_delta != 0.)
    {
        zoom_camera(world);
    }
    let Some(keys) = world.get_resource::<ButtonInput<KeyCode>>() else {
        return;
    };
    if keys.get_just_pressed().next().is_none()
        && world
            .get_resource::<settings_runtime::GamepadWorldInput>()
            .is_none_or(|pad| pad.just_pressed.is_empty())
    {
        return;
    }
    // Use the same readers and ordering as ordinary Update. Selection uses
    // published roots and needs only, never the worker's mutable simulation.
    if world.contains_resource::<Fvr03ProductionVoxelSelectionResource>()
        && world.contains_resource::<Fvr04ProductionCreatureFollowResource>()
    {
        world
            .run_system_cached(handle_fvr04_camera_follow_input)
            .expect("camera follow input");
    }
    if world.contains_resource::<Fvr03ProductionVoxelSceneResource>() {
        world
            .run_system_cached(handle_fvr03_camera_mode_input)
            .expect("camera mode input");
    }
}

fn apply_zoom(
    mut wheel: bevy::prelude::MessageReader<MouseWheel>,
    mut travel: CameraTravel,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<super::settings_runtime::GamepadWorldInput>>,
    time: Option<Res<Time>>,
    mut cameras: bevy::prelude::Query<
        (&mut Projection, Option<&Camera>),
        With<Fvr03ProductionVoxelCamera>,
    >,
) {
    let Ok((window_entity, window)) = windows.single() else {
        wheel.clear();
        return;
    };
    // Physical scroll deltas use the display scale, not an application UI override.
    let scale_factor = window.resolution.base_scale_factor();
    let wheel_delta: f32 = wheel
        .read()
        .filter(|event| event.window == window_entity && window.focused)
        .filter_map(|event| scroll_lines(event, scale_factor))
        .sum();
    let kbm_zoom = settings
        .as_deref()
        .map(|s| {
            let k = &s.live_preview().kbm;
            let mult = f32::from(k.zoom_sensitivity) / 100.0;
            if k.invert_zoom {
                -mult
            } else {
                mult
            }
        })
        .unwrap_or(1.0);
    let dt = time.as_deref().map_or(0.016, |t| t.delta_secs()).min(0.05);
    let pad_zoom = gamepad_world
        .as_deref()
        .filter(|_| window.focused)
        .map_or(0.0, |g| g.zoom_delta * 6.0 * dt);
    if wheel_delta == 0. && pad_zoom == 0. {
        return;
    }
    for (mut projection, view) in &mut cameras {
        // Consume wheel events in the bars without suppressing the stick.
        let wheel_inside = view.is_none_or(|camera| {
            camera.viewport.is_none()
                || viewport_cursor(window, game_viewport(window, Some(camera))).is_some()
        });
        let delta = pad_zoom
            + if wheel_inside {
                wheel_delta * kbm_zoom
            } else {
                0.
            };
        if delta == 0.0 || !delta.is_finite() {
            continue;
        }
        travel.interrupt();
        if let Projection::Perspective(camera) = &mut *projection {
            camera.fov = (camera.fov * (-delta * 0.09).exp()).clamp(0.55, 1.36);
        }
        if let Projection::Orthographic(camera) = &mut *projection {
            let height = if terrain.is_some() {
                match camera.scaling_mode {
                    bevy::camera::ScalingMode::FixedVertical { viewport_height } => {
                        Some(viewport_height)
                    }
                    _ => Some(32.0),
                }
            } else {
                None
            };
            camera.scale = zoom_scale(camera.scale, delta, height);
        }
    }
}

use bevy::math::Vec2;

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
    if let Some(cursor) =
        cursor.filter(|p| p.x >= 0.0 && p.y >= 0.0 && p.x < window_size.x && p.y < window_size.y)
    {
        const EDGE: f32 = 16.0;
        axis.x += f32::from(cursor.x >= window_size.x - EDGE) - f32::from(cursor.x < EDGE);
        axis.y += f32::from(cursor.y < EDGE) - f32::from(cursor.y >= window_size.y - EDGE);
    }
    // The stick has its own response curve and per-axis sensitivity. Only keys
    // and edge scrolling use the keyboard slider. Bound simultaneous inputs.
    let keyboard = axis.clamp_length_max(1.0) * keyboard_speed;
    if stick.length_squared() > 1e-6 {
        (keyboard + stick.clamp_length_max(2.0)).clamp_length_max(3.0)
    } else {
        keyboard
    }
}

/// Invert the orthographic screen projection restricted to the horizontal ground plane.
/// Camera translation is opposite screen-right drag and along screen-up for downward drag.
fn drag_pan_world_delta(
    drag_pixels: Vec2,
    window_height: f32,
    extent: f32,
    scale: f32,
    right: Vec3,
    up: Vec3,
) -> Vec3 {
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
    // A level camera has no finite vertical-drag solution on a horizontal plane.
    // Reject near-singular views rather than amplifying cursor noise without bound.
    let determinant = right.x * up.z - right.z * up.x;
    if !determinant.is_finite() || determinant.abs() <= 1.0e-3 {
        return Vec3::ZERO;
    }
    let world_per_pixel = (extent * scale) / window_height;
    let screen = Vec2::new(-drag_pixels.x, drag_pixels.y) * world_per_pixel;
    let delta = Vec3::new(
        (screen.x * up.z - right.z * screen.y) / determinant,
        0.0,
        (right.x * screen.y - screen.x * up.x) / determinant,
    );
    if delta.is_finite() {
        delta
    } else {
        Vec3::ZERO
    }
}

// Project screen motion onto the ground around the field camera's focus.
// Bound the depth and slope so a near-horizontal view can't fling the island away.
fn field_drag_delta(pose: &Transform, fov: f32, depth: f32, pixels: Vec2, height: f32) -> Vec3 {
    let extent = 2.0 * depth.clamp(1., 80.) * (fov * 0.5).tan();
    let right = (pose.rotation * Vec3::X).with_y(0.).normalize_or_zero();
    let forward = (pose.rotation * Vec3::NEG_Z).with_y(0.).normalize_or_zero();
    let slope = pose.forward().y.abs().max(0.15);
    if !pixels.is_finite() || !extent.is_finite() || !height.is_finite() || height <= 1.0 {
        return Vec3::ZERO;
    }
    (forward * (pixels.y / slope) - right * pixels.x) * (extent / height)
}

fn sample_drag_delta(
    anchor: &mut Option<Vec2>,
    cursor: Option<Vec2>,
    active: bool,
    fresh_press: bool,
) -> Vec2 {
    if !active || fresh_press {
        *anchor = None;
    }
    let Some(cursor) = cursor.filter(|p| active && p.is_finite()) else {
        *anchor = None;
        return Vec2::ZERO;
    };
    let delta = anchor.map_or(Vec2::ZERO, |previous| cursor - previous);
    *anchor = Some(cursor);
    if delta.is_finite() {
        delta
    } else {
        Vec2::ZERO
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(super) fn pan_camera(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse: Option<Res<ButtonInput<MouseButton>>>,
    (mut drag_anchor, mut drag_frame): (Local<Option<Vec2>>, Local<Option<u32>>),
    mut travel: CameraTravel,
    frame: Option<Res<bevy::diagnostic::FrameCount>>,
    time: Res<Time>,
    windows: bevy::prelude::Query<&bevy::window::Window, With<bevy::window::PrimaryWindow>>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut cameras: bevy::prelude::Query<
        (&mut Transform, &Projection, Option<&Camera>),
        With<Fvr03ProductionVoxelCamera>,
    >,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<super::settings_runtime::GamepadWorldInput>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<
        Res<crate::ProductionConversationLineageUiState>,
    >,
) {
    // Input run conditions can skip this system while a menu owns the pointer.
    // Never replay the cursor travel accumulated during that interruption.
    if let Some(frame) = frame {
        if drag_frame.is_none_or(|previous| previous.wrapping_add(1) != frame.0) {
            *drag_anchor = None;
        }
        *drag_frame = Some(frame.0);
    }
    #[cfg(feature = "gpu-runtime")]
    if conversation
        .as_ref()
        .is_some_and(|state| state.blocks_world_shortcuts())
    {
        *drag_anchor = None;
        return;
    }
    let settings_ref = settings.as_deref();
    let player_mode = ux.as_ref().is_none_or(|state| !state.debug_mode);
    // A snap wins over a cursor left resting at an edge for this frame.
    use crate::player_settings::GamepadAction;
    if [
        crate::player_settings::GameAction::FindCreature,
        crate::player_settings::GameAction::FollowToggle,
        crate::player_settings::GameAction::PrevCreature,
        crate::player_settings::GameAction::NextCreature,
        crate::player_settings::GameAction::CameraReset,
    ]
    .into_iter()
    .any(|action| super::settings_runtime::is_action_just_pressed(settings_ref, &keyboard, action))
        || gamepad_world.as_deref().is_some_and(|pad| {
            [
                GamepadAction::FollowToggle,
                GamepadAction::PrevCreature,
                GamepadAction::NextCreature,
                GamepadAction::ResetView,
                GamepadAction::UrgentCreature,
            ]
            .into_iter()
            .any(|action| pad.consumed_action(action))
        })
        || (player_mode
            && (super::settings_runtime::is_action_just_pressed(
                settings_ref,
                &keyboard,
                crate::player_settings::GameAction::UrgentCreature,
            )))
    {
        *drag_anchor = None;
        return;
    }
    let Ok(window) = windows.single() else {
        *drag_anchor = None;
        return;
    };
    let viewport = game_viewport(window, cameras.iter().find_map(|(_, _, view)| view));
    let cursor = viewport_cursor(window, viewport);
    let middle_dragging = window.focused
        && mouse
            .as_ref()
            .is_some_and(|m| m.pressed(MouseButton::Middle));
    let drag_delta = sample_drag_delta(
        &mut drag_anchor,
        cursor,
        middle_dragging,
        mouse
            .as_ref()
            .is_some_and(|m| m.just_pressed(MouseButton::Middle)),
    );
    if middle_dragging {
        if drag_delta == Vec2::ZERO {
            return;
        }
        let scaled_drag = settings_ref.map_or(drag_delta, |s| {
            let k = &s.live_preview().kbm;
            let sx =
                f32::from(k.drag_sensitivity_x) / 100.0 * if k.invert_drag_x { -1.0 } else { 1.0 };
            let sy =
                f32::from(k.drag_sensitivity_y) / 100.0 * if k.invert_drag_y { -1.0 } else { 1.0 };
            Vec2::new(drag_delta.x * sx, drag_delta.y * sy)
        });
        let extent = production_camera_extent(scene.profile_id);
        for (mut camera, projection, _) in &mut cameras {
            let window_height = viewport.height();
            if let Projection::Perspective(p) = projection {
                let depth = terrain.as_ref().map_or(24., |t| {
                    camera
                        .translation
                        .distance(island::focus_on_surface(&camera, t.0.surface()))
                });
                let delta = field_drag_delta(&camera, p.fov, depth, scaled_drag, window_height);
                if delta != Vec3::ZERO {
                    travel.interrupt();
                    follow.enabled = false;
                    camera.translation += delta;
                }
                continue;
            }
            let Projection::Orthographic(p) = projection else {
                continue;
            };
            let extent = match p.scaling_mode {
                ScalingMode::FixedVertical { viewport_height } => viewport_height,
                _ => extent,
            };
            let right = camera.rotation * Vec3::X;
            let up = camera.rotation * Vec3::Y;
            let delta =
                drag_pan_world_delta(scaled_drag, window_height, extent, p.scale, right, up);
            if delta != Vec3::ZERO {
                travel.interrupt();
                follow.enabled = false;
                camera.translation += delta;
            }
        }
        return;
    }
    let right_pressed = super::settings_runtime::is_action_pressed(
        settings_ref,
        &keyboard,
        crate::player_settings::GameAction::PanRight,
    );
    let left_pressed = super::settings_runtime::is_action_pressed(
        settings_ref,
        &keyboard,
        crate::player_settings::GameAction::PanLeft,
    );
    let up_pressed = super::settings_runtime::is_action_pressed(
        settings_ref,
        &keyboard,
        crate::player_settings::GameAction::PanUp,
    );
    let down_pressed = super::settings_runtime::is_action_pressed(
        settings_ref,
        &keyboard,
        crate::player_settings::GameAction::PanDown,
    );
    let keys = Vec2::new(
        f32::from(right_pressed) - f32::from(left_pressed),
        f32::from(up_pressed) - f32::from(down_pressed),
    );
    let edge_scrolling = settings_ref.is_none_or(|s| s.live_preview().kbm.edge_scrolling);
    let pad_pan = gamepad_world.as_deref().map_or(Vec2::ZERO, |g| g.pan);
    let pan_mult = settings_ref.map_or(1.0, |s| {
        f32::from(s.live_preview().kbm.pan_sensitivity) / 100.0
    });
    let axis = camera_pan_axis(
        keys,
        cursor
            .filter(|_| edge_scrolling)
            .map(|pos| pos - viewport.min),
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
        let scale = match projection {
            Projection::Orthographic(p) => p.scale,
            _ => 1.0,
        };
        let distance =
            production_camera_extent(scene.profile_id) * scale * 0.55 * time.delta_secs().min(0.05);
        let right = camera.rotation * Vec3::X;
        let forward = camera.rotation * Vec3::NEG_Z;
        let right = Vec3::new(right.x, 0.0, right.z).normalize_or_zero();
        let forward = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
        camera.translation += (right * axis.x + forward * axis.y) * distance;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{camera::OrthographicProjection, math::UVec2, window::WindowResolution};

    fn zoom_app(scale_factor: f32) -> (App, Entity, Entity) {
        let mut app = App::new();
        app.add_message::<MouseWheel>()
            .add_systems(Update, zoom_camera);
        let mut resolution = WindowResolution::new(1280, 720);
        resolution.set_scale_factor(scale_factor);
        let window = app
            .world_mut()
            .spawn((
                Window {
                    resolution,
                    focused: true,
                    ..default()
                },
                PrimaryWindow,
            ))
            .id();
        let camera = app
            .world_mut()
            .spawn((
                Projection::Orthographic(OrthographicProjection {
                    scaling_mode: ScalingMode::FixedVertical {
                        viewport_height: 30.0,
                    },
                    ..OrthographicProjection::default_3d()
                }),
                Fvr03ProductionVoxelCamera {
                    mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric,
                },
            ))
            .id();
        (app, window, camera)
    }

    fn scroll(app: &mut App, window: Entity, events: &[(MouseScrollUnit, f32)]) {
        for &(unit, y) in events {
            app.world_mut().write_message(MouseWheel {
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
            Projection::Orthographic(projection) => projection.scale,
            _ => panic!("expected orthographic camera"),
        }
    }

    #[test]
    fn scaled_viewport_excludes_bars_and_reanchors_middle_drag() {
        let mut window = Window {
            focused: true,
            resolution: WindowResolution::new(1280, 720),
            ..default()
        };
        window.resolution.set_scale_factor(2.);
        let camera = Camera {
            viewport: Some(bevy::camera::Viewport {
                physical_position: UVec2::new(160, 60),
                physical_size: UVec2::new(960, 600),
                ..default()
            }),
            ..default()
        };
        let viewport = game_viewport(&window, Some(&camera));
        assert_eq!(viewport.size(), Vec2::new(480., 300.));
        let mut anchor = None;
        for (x, y, edge, drag) in [
            (80., 180., Vec2::NEG_X, Vec2::ZERO),
            (84., 180., Vec2::NEG_X, Vec2::new(4., 0.)),
            (79., 180., Vec2::ZERO, Vec2::ZERO),
            (559., 180., Vec2::X, Vec2::ZERO),
            (560., 180., Vec2::ZERO, Vec2::ZERO),
            (160., 30., Vec2::Y, Vec2::ZERO),
            (160., 29., Vec2::ZERO, Vec2::ZERO),
            (160., 329., Vec2::NEG_Y, Vec2::ZERO),
            (160., 330., Vec2::ZERO, Vec2::ZERO),
        ] {
            window.set_cursor_position(Some(Vec2::new(x, y)));
            let cursor = viewport_cursor(&window, viewport);
            assert_eq!(sample_drag_delta(&mut anchor, cursor, true, false), drag);
            assert_eq!(
                camera_pan_axis(
                    Vec2::ZERO,
                    cursor.map(|p| p - viewport.min),
                    viewport.size(),
                    true,
                    1.,
                    Vec2::ZERO
                ),
                edge
            );
        }
    }

    #[test]
    fn wheel_in_a_bar_is_consumed_without_losing_stick_zoom_or_replaying_on_reentry() {
        let (mut app, window, camera) = zoom_app(2.);
        app.world_mut().entity_mut(camera).insert(Camera {
            viewport: Some(bevy::camera::Viewport {
                physical_position: UVec2::new(160, 0),
                physical_size: UVec2::new(960, 720),
                ..default()
            }),
            ..default()
        });
        let point = |app: &mut App, x| {
            app.world_mut()
                .get_mut::<Window>(window)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(x, 180.)))
        };
        point(&mut app, 20.);
        scroll(&mut app, window, &[(MouseScrollUnit::Line, 2.)]);
        assert_eq!(camera_scale(&app, camera), 1.);
        app.insert_resource(settings_runtime::GamepadWorldInput {
            zoom_delta: 1.,
            ..default()
        });
        scroll(&mut app, window, &[(MouseScrollUnit::Pixel, -200.)]);
        let stick = zoom_scale(1., 6. * 0.016, None);
        assert_eq!(camera_scale(&app, camera), stick);
        app.world_mut()
            .resource_mut::<settings_runtime::GamepadWorldInput>()
            .zoom_delta = 0.;
        point(&mut app, 80.);
        app.update();
        assert_eq!(camera_scale(&app, camera), stick);
        scroll(&mut app, window, &[(MouseScrollUnit::Line, 1.)]);
        assert_eq!(camera_scale(&app, camera), zoom_scale(stick, 1., None));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn focus_loss_blocks_camera_shortcuts_even_before_menu_capture_refreshes() {
        let (mut app, window, _) = zoom_app(1.);
        app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
        assert!(!camera_navigation_only_between_ticks(app.world_mut()));
        app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
        assert!(camera_navigation_only_between_ticks(app.world_mut()));
    }

    #[test]
    fn pan_speed_settings_are_independent_and_focus_gates_both_devices() {
        let size = Vec2::new(1280., 720.);
        let stick = Vec2::X * 2.;
        for speed in [0.2, 1., 3.] {
            assert_eq!(
                camera_pan_axis(Vec2::ZERO, None, size, true, speed, stick),
                stick
            );
            assert_eq!(
                camera_pan_axis(Vec2::X, None, size, true, speed, Vec2::ZERO),
                Vec2::X * speed
            );
            let edge = Some(Vec2::new(1279., 360.));
            assert_eq!(
                camera_pan_axis(Vec2::ZERO, edge, size, true, speed, Vec2::ZERO),
                Vec2::X * speed
            );
            assert_eq!(
                camera_pan_axis(Vec2::X, edge, size, false, speed, stick),
                Vec2::ZERO
            );
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn stick_zoom_runs_between_ticks_and_stops_as_soon_as_the_stick_centers() {
        let (mut app, _, camera) = zoom_app(1.);
        app.insert_resource(settings_runtime::GamepadWorldInput {
            zoom_delta: 1.,
            ..default()
        });
        assert!(camera_navigation_only_between_ticks(app.world_mut()));
        drive_camera_between_ticks(app.world_mut());
        let once = camera_scale(&app, camera);
        assert!(once < 1.);
        app.update();
        let twice = camera_scale(&app, camera);
        assert!((twice - once * once).abs() < 1e-6);
        app.world_mut()
            .resource_mut::<settings_runtime::GamepadWorldInput>()
            .zoom_delta = 0.;
        drive_camera_between_ticks(app.world_mut());
        assert_eq!(camera_scale(&app, camera), twice);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn wheel_crossing_a_tick_boundary_zooms_once_and_respects_ui_capture() {
        use bevy::prelude::Interaction;
        let (mut app, window, camera) = zoom_app(1.0);
        let event = || MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.,
            y: 1.,
            window,
        };
        app.world_mut().write_message(event());
        assert!(try_scroll_between_ticks(app.world_mut()));
        let zoomed = zoom_scale(1., 1., None);
        assert_eq!(camera_scale(&app, camera), zoomed);
        app.update();
        assert_eq!(camera_scale(&app, camera), zoomed);

        // The reverse transition also retains a previous frame's event.
        scroll(&mut app, window, &[(MouseScrollUnit::Line, -1.)]);
        let restored = camera_scale(&app, camera);
        assert!((restored - 1.).abs() < 1e-6);
        assert!(try_scroll_between_ticks(app.world_mut()));
        assert_eq!(camera_scale(&app, camera), restored);

        app.world_mut().spawn(Interaction::Hovered);
        app.world_mut().write_message(event());
        assert!(!try_scroll_between_ticks(app.world_mut()));
        assert_eq!(camera_scale(&app, camera), restored);
    }

    #[test]
    fn invalid_scroll_samples_do_not_poison_valid_input() {
        let (mut app, window, camera) = zoom_app(2.0);
        scroll(
            &mut app,
            window,
            &[
                (MouseScrollUnit::Line, f32::NAN),
                (MouseScrollUnit::Pixel, f32::INFINITY),
                (MouseScrollUnit::Line, f32::NEG_INFINITY),
                (MouseScrollUnit::Pixel, 100.0),
            ],
        );
        assert_eq!(camera_scale(&app, camera), zoom_scale(1.0, 0.5, None));
        for scale_factor in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::MIN_POSITIVE] {
            let (mut app, window, camera) = zoom_app(scale_factor);
            scroll(
                &mut app,
                window,
                &[
                    (MouseScrollUnit::Pixel, f32::MAX),
                    (MouseScrollUnit::Line, 1.0),
                ],
            );
            assert_eq!(camera_scale(&app, camera), zoom_scale(1.0, 1.0, None));
        }
    }

    #[test]
    fn zoom_roundtrip_and_extremes_keep_a_valid_projection() {
        let close = 1.0;
        let wide = zoom_scale(close, -30.0, Some(30.0));
        assert!(wide * 30.0 > 600.0);
        assert!((zoom_scale(wide, 30.0, Some(30.0)) - close).abs() < 0.0001);
        assert_eq!(zoom_scale(close, -10000.0, Some(30.0)) * 30.0, 1600.0);
        for height in [9.8, 17.2, 30.0, 34.0, 40.0] {
            assert!(
                (zoom_scale(close, 10000.0, Some(height)) * height - ENCOUNTER_HEIGHT).abs() < 1e-5
            );
            assert!((zoom_scale(close, -10000.0, Some(height)) * height - 1600.0).abs() < 1e-3);
        }
        assert_eq!(
            zoom_scale(close, -10000.0, None),
            PRODUCTION_CAMERA_MAX_ZOOM
        );
    }

    #[test]
    fn field_drag_tracks_zoom_inversion_and_viewport_scale() {
        let pose = Transform::from_xyz(0., 5., 24.).looking_at(Vec3::ZERO, Vec3::Y);
        let drag = |fov, pixels, h| field_drag_delta(&pose, fov, 24., pixels, h);
        let p = Vec2::new(120., 40.);
        let d = drag(0.8, p, 900.);
        assert!(d.x < 0. && d.z < 0. && d.y == 0.);
        assert_eq!(-d, drag(0.8, -p, 900.));
        assert_eq!(d, drag(0.8, p * 2., 1800.));
        assert!(drag(0.6, p, 900.).length() < d.length());
        assert_eq!(drag(0.8, p, 0.), Vec3::ZERO);
    }

    #[test]
    fn middle_mouse_drag_pan_scales_world_motion_to_viewport_and_ignores_non_finite_samples() {
        let delta = drag_pan_world_delta(
            Vec2::new(100.0, -50.0),
            600.0,
            30.0,
            2.0,
            Vec3::X,
            Vec3::NEG_Z,
        );
        // 60 world units across 600px => 0.1 world units per pixel.
        // Dragging right (+100x) pulls the world right by moving the camera left (-10x);
        // dragging up (-50y) moves the camera backward along -forward (+5z).
        assert!((delta - Vec3::new(-10.0, 0.0, 5.0)).length() < 1e-5);
        assert_eq!(
            drag_pan_world_delta(Vec2::NAN, 600.0, 30.0, 1.0, Vec3::X, Vec3::NEG_Z),
            Vec3::ZERO
        );
        assert_eq!(
            drag_pan_world_delta(Vec2::ONE, 0.0, 30.0, 1.0, Vec3::X, Vec3::NEG_Z),
            Vec3::ZERO
        );
    }
    fn assert_drag_roundtrip(rotation: Quat, drag: Vec2, extent: f32, scale: f32, height: f32) {
        let right = rotation * Vec3::X;
        let up = rotation * Vec3::Y;
        let delta = drag_pan_world_delta(drag, height, extent, scale, right, up);
        assert!(delta.is_finite());
        assert_eq!(delta.y, 0.0);
        let pixels_per_world = height / (extent * scale);
        // Moving the camera shifts a fixed world point in the opposite direction.
        let observed_pixels = Vec2::new(-right.dot(delta), up.dot(delta)) * pixels_per_world;
        assert!(
            (observed_pixels - drag).length() < 0.002,
            "{observed_pixels:?} != {drag:?}"
        );
    }

    #[test]
    fn ground_drag_handles_top_down_roll_and_pitch_limits_without_poisoning_camera() {
        for pitch in [0.002_f32, 0.25, 0.75, std::f32::consts::FRAC_PI_2] {
            for yaw in [0.0_f32, 1.0, -2.0] {
                for roll in [0.0_f32, 0.6] {
                    let rotation = Quat::from_rotation_y(yaw)
                        * Quat::from_rotation_x(-pitch)
                        * Quat::from_rotation_z(roll);
                    assert_drag_roundtrip(rotation, Vec2::new(71.0, -93.0), 30.0, 2.0, 600.0);
                }
            }
        }
        for pitch in [0.0_f32, 1.0e-5, -1.0e-5] {
            let rotation = Quat::from_rotation_x(-pitch);
            assert_eq!(
                drag_pan_world_delta(
                    Vec2::ONE,
                    600.0,
                    30.0,
                    1.0,
                    rotation * Vec3::X,
                    rotation * Vec3::Y
                ),
                Vec3::ZERO
            );
        }
        assert_eq!(
            drag_pan_world_delta(Vec2::ONE, 600.0, 30.0, 1.0, Vec3::X, Vec3::X),
            Vec3::ZERO
        );
    }
}
