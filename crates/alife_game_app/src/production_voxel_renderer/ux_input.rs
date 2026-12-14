//! Production keyboard and pointer input translation into runtime and presentation commands.

use super::*;
use bevy::input::{keyboard::KeyboardInput, ButtonState};

/// Read every event before any modal return. A repeated key can become an
/// aggregate edge after focus loss, but it is never a new playback request.
#[cfg(test)]
fn playback_toggle_requested<'a>(
    keyboard: &ButtonInput<KeyCode>,
    messages: impl Iterator<Item = &'a KeyboardInput>,
    focused_window: Option<Entity>,
) -> bool {
    let mut requested = false;
    for message in messages {
        requested |= Some(message.window) == focused_window
            && matches!(message.key_code, KeyCode::Space | KeyCode::KeyP)
            && keyboard.just_pressed(message.key_code)
            && message.state == ButtonState::Pressed
            && !message.repeat;
    }
    requested
}

fn playback_toggle_requested_with_settings<'a>(
    keyboard: &ButtonInput<KeyCode>,
    messages: impl Iterator<Item = &'a KeyboardInput>,
    focused_window: Option<Entity>,
    settings: Option<&super::settings_runtime::PlayerSettingsState>,
) -> bool {
    let slot = settings.map_or_else(
        || crate::player_settings::GameAction::PlayPause.default_slot(),
        |s| {
            s.live_preview()
                .kbm
                .slot_for(crate::player_settings::GameAction::PlayPause)
        },
    );
    let p_code = slot
        .primary
        .map(super::settings_runtime::bindable_to_keycode);
    let s_code = slot
        .secondary
        .map(super::settings_runtime::bindable_to_keycode);
    let mut requested = false;
    for message in messages {
        requested |= Some(message.window) == focused_window
            && (Some(message.key_code) == p_code || Some(message.key_code) == s_code)
            && keyboard.just_pressed(message.key_code)
            && message.state == ButtonState::Pressed
            && !message.repeat;
    }
    requested
}

fn requested_speed_with_settings(
    keyboard: &ButtonInput<KeyCode>,
    settings: Option<&super::settings_runtime::PlayerSettingsState>,
) -> Option<crate::ProductionRunMode> {
    if fvr05_overlay_modifier_pressed(keyboard) {
        return None;
    }
    use crate::{player_settings::GameAction, ProductionRunMode};
    [
        (GameAction::Speed1x, ProductionRunMode::OneX),
        (GameAction::Speed2x, ProductionRunMode::TwoX),
        (GameAction::Speed4x, ProductionRunMode::FourX),
        (GameAction::SpeedMax, ProductionRunMode::MaxSpeed),
    ]
    .into_iter()
    .find_map(|(action, mode)| {
        super::settings_runtime::is_action_just_pressed(settings, keyboard, action).then_some(mode)
    })
}

fn toggle_simulation(
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] schedule: Option<&mut ProductionGpuBrainTickScheduleResource>,
) {
    #[cfg(feature = "gpu-runtime")]
    if let Some(schedule) = schedule {
        schedule.toggle_playback();
        ux.settings.paused = schedule.is_paused();
    } else {
        ux.settings.paused = !ux.settings.paused;
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        ux.settings.paused = !ux.settings.paused;
    }
    ux.last_action = if ux.settings.paused {
        "Paused production simulation".into()
    } else {
        "Resumed production simulation".into()
    };
}

/// Apply playback now or retain a panel click for the next world update.
/// World clicks, modal input and mixed batches still need the ordinary Update.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn try_hud_input_between_ticks(world: &mut World) -> bool {
    world
        .run_system_cached(hud_input_during_tick)
        .unwrap_or(false)
}

#[cfg(feature = "gpu-runtime")]
#[allow(clippy::too_many_arguments)]
fn hud_input_during_tick(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut events: MessageReader<KeyboardInput>,
    pads: bevy::prelude::Query<&bevy::input::gamepad::Gamepad>,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    controls: bevy::prelude::Query<(
        &status_hud::Control,
        &bevy::prelude::Interaction,
        &bevy::prelude::InheritedVisibility,
    )>,
    mut hud: ResMut<status_hud::HudInput>,
    mut menu_state: ResMut<menu::MenuState>,
    dock: Option<Res<care_dock::State>>,
    conversation: Option<Res<ProductionConversationLineageUiState>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
    mut schedule: ResMut<ProductionGpuBrainTickScheduleResource>,
) -> bool {
    use crate::player_settings::GameAction;
    use status_hud::Control;
    let Ok((window_id, window)) = windows.single() else {
        return false;
    };
    if !window.focused
        || ux.debug_mode
        || menu::is_open(&menu_state)
        || menu::is_captured(&menu_state)
        || conversation.is_some_and(|c| c.blocks_world_shortcuts())
        || fvr05_overlay_modifier_pressed(&keyboard)
        || keyboard.any_pressed([
            KeyCode::ControlLeft,
            KeyCode::ControlRight,
            KeyCode::AltLeft,
            KeyCode::AltRight,
            KeyCode::SuperLeft,
            KeyCode::SuperRight,
        ])
    {
        return false;
    }
    // Single controller shortcuts have the same safe paths as keyboard
    // shortcuts. Keep mixed batches, ambiguous mappings and world commands
    // together for the ordinary input readers.
    let mut pad_edges = pads.iter().flat_map(|pad| pad.get_just_pressed());
    let mut shortcut = None;
    if let Some(&button) = pad_edges.next() {
        use crate::player_settings::GamepadAction;
        if pad_edges.next().is_some()
            || keyboard.get_just_pressed().next().is_some()
            || mouse.get_pressed().next().is_some()
            || mouse.get_just_pressed().next().is_some()
            || mouse.get_just_released().next().is_some()
            || hud.deferred_panel.is_some()
            || menu_state.deferred_shortcut.is_some()
        {
            return false;
        }
        let mut actions = GamepadAction::ALL.into_iter().filter(|&action| {
            let binding = settings.as_ref().map_or_else(
                || Some(action.default_button()),
                |s| s.live_preview().controller.button_for(action),
            );
            binding.map(settings_runtime::bindable_to_gamepad_button) == Some(button)
        });
        match (actions.next(), actions.next()) {
            (Some(GamepadAction::PlayPause), None) => {
                toggle_simulation(&mut ux, Some(&mut schedule));
                return true;
            }
            (Some(GamepadAction::OpenMenu), None) => shortcut = Some(menu::Action::Open),
            (Some(GamepadAction::OpenMap), None) => shortcut = Some(menu::Action::Map),
            _ => return false,
        }
    }
    let mut key_edge = false;
    for &code in keyboard.get_just_pressed() {
        if code == KeyCode::Escape {
            shortcut = Some(menu::Action::Open);
            continue;
        }
        let Some(key) = settings_runtime::keycode_to_bindable(code) else {
            return false;
        };
        let mut matched = false;
        for action in GameAction::ALL {
            let binding = settings.as_ref().map_or_else(
                || action.default_slot(),
                |s| s.live_preview().kbm.slot_for(action),
            );
            if binding.primary == Some(key) || binding.secondary == Some(key) {
                if matched {
                    return false;
                }
                matched = true;
                match action {
                    GameAction::PhotoShutter => shortcut = Some(menu::Action::Expose),
                    GameAction::OpenMap => shortcut = Some(menu::Action::Map),
                    GameAction::GardenSurvey => shortcut = Some(menu::Action::Garden),
                    GameAction::PlayPause
                    | GameAction::Speed1x
                    | GameAction::Speed2x
                    | GameAction::Speed4x
                    | GameAction::SpeedMax => {}
                    _ => return false,
                }
            }
        }
        if !matched {
            return false;
        }
        key_edge = true;
    }
    if let Some(action) = shortcut {
        if keyboard.get_just_pressed().count() > 1
            || mouse.get_pressed().next().is_some()
            || mouse.get_just_pressed().next().is_some()
            || mouse.get_just_released().next().is_some()
            || hud.deferred_panel.is_some()
            || menu_state.deferred_shortcut.is_some()
            || dock
                .as_ref()
                .is_some_and(|s| s.garden_armed || s.hand_focus.is_some())
            || !care_dock::world_input_allowed(dock)
        {
            return false;
        }
        menu_state.deferred_shortcut = Some(action);
        return true;
    }
    if mouse
        .get_just_pressed()
        .chain(mouse.get_just_released())
        .any(|&button| button != MouseButton::Left)
    {
        return false;
    }
    let down = mouse.just_pressed(MouseButton::Left);
    let up = mouse.just_released(MouseButton::Left);
    let mut clicked = None;
    if down {
        if hud.held || hud.deferred_panel.is_some() || menu_state.deferred_shortcut.is_some() {
            return false;
        }
        clicked = controls.iter().find_map(|(action, interaction, visible)| {
            (visible.get() && *interaction == bevy::prelude::Interaction::Pressed)
                .then_some(*action)
        });
        if matches!(
            clicked,
            Some(Control::Map | Control::Photos | Control::Garden | Control::Menu)
        ) {
            if key_edge {
                return false;
            }
            hud.deferred_panel = clicked;
        } else if !matches!(clicked, Some(Control::Pause | Control::Speed(_))) {
            return false;
        }
    } else if up {
        if !hud.held {
            return false;
        }
    } else if !key_edge {
        return false;
    }

    let toggle = playback_toggle_requested_with_settings(
        &keyboard,
        events.read(),
        Some(window_id),
        settings.as_deref(),
    ) || clicked == Some(Control::Pause);
    let speed = if let Some(Control::Speed(mode)) = clicked {
        Some(mode)
    } else {
        requested_speed_with_settings(&keyboard, settings.as_deref())
    };
    if down || up {
        hud.held = mouse.pressed(MouseButton::Left);
        hud.pointer = true;
        hud.action = None;
    }
    if toggle {
        toggle_simulation(&mut ux, Some(&mut schedule));
    }
    if let Some(mode) = speed {
        menu::speed(mode, &mut ux, Some(&mut schedule), false, false);
    }
    true
}

#[cfg(feature = "gpu-runtime")]
fn requested_fieldglass_with_settings(
    keyboard: &ButtonInput<KeyCode>,
    clicked: bool,
    settings: Option<&super::settings_runtime::PlayerSettingsState>,
) -> bool {
    clicked
        || super::settings_runtime::is_action_just_pressed(
            settings,
            keyboard,
            crate::player_settings::GameAction::Fieldglass,
        )
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct UxRuntimeExtras<'w> {
    hud: Option<Res<'w, status_hud::HudInput>>,
    settings: Option<ResMut<'w, super::settings_runtime::PlayerSettingsState>>,
    gamepad_world: Option<Res<'w, super::settings_runtime::GamepadWorldInput>>,
    audio: Option<ResMut<'w, super::sanctuary_audio::AudioEventQueue>>,
}
#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(super) fn handle_fvr05_production_ux_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut key_events: MessageReader<KeyboardInput>,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    frontend: Res<crate::bevy_shell::ProductionVoxelFrontendResource>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<
        Res<crate::ProductionConversationLineageUiState>,
    >,
    #[cfg(feature = "gpu-runtime")] mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    #[cfg(not(feature = "gpu-runtime"))] selection: Res<Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    #[cfg(feature = "gpu-runtime")] mut frame: ResMut<LiveBrainPresentationFrameResource>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
    mut menu_state: ResMut<menu::MenuState>,
    mut dock: ResMut<care_dock::State>,
    #[cfg(feature = "gpu-runtime")] hand: Option<Res<god_hand::HandInteraction>>,
    #[cfg(feature = "gpu-runtime")] mut gpu_runtime: Option<
        bevy::prelude::NonSendMut<crate::bevy_shell::ProductionGpuBrainRuntimeResource>,
    >,
    #[cfg(feature = "gpu-runtime")] mut schedule: Option<
        ResMut<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>,
    >,
    #[cfg(feature = "gpu-runtime")] mut load_request: ResMut<ProductionRuntimeLoadRequest>,
    extras: UxRuntimeExtras,
) {
    let UxRuntimeExtras {
        hud,
        mut settings,
        gamepad_world,
        mut audio,
    } = extras;
    let hud_action = hud.as_ref().and_then(|input| input.action);
    let toggle_playback = playback_toggle_requested_with_settings(
        &keyboard,
        key_events.read(),
        windows
            .single()
            .ok()
            .filter(|(_, window)| window.focused)
            .map(|(entity, _)| entity),
        settings.as_deref(),
    ) || gamepad_world
        .as_deref()
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::PlayPause))
        || hud_action == Some(status_hud::Control::Pause);
    let selected_stable_id = selection
        .selected
        .and_then(|selected| selected.stable_id.map(|stable_id| stable_id.raw()));
    if ux.settings.selected_stable_id != selected_stable_id
        || ux.settings.follow_selection != follow.enabled
    {
        ux.update_selection_snapshot(selection.selected, follow.enabled);
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(schedule) = schedule.as_deref() {
        let paused = schedule.is_paused();
        let mode = schedule.run_mode();
        ux.animation_speed = schedule.animation_speed();
        if ux.settings.paused != paused {
            ux.settings.paused = paused;
        }
        ux.settings.run_mode = Some(mode);
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(runtime) = gpu_runtime.as_ref() {
        let status = runtime.runtime.manual_checkpoint_status();
        if ux.last_manual_checkpoint_status.as_ref() != Some(status) {
            let status = status.clone();
            ux.observe_gpu_runtime_save_status(&status);
            ux.last_manual_checkpoint_status = Some(status);
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if ux.pending_food_move.is_some_and(|source| {
        !gpu_runtime.as_ref().is_some_and(|runtime| {
            runtime
                .runtime
                .world()
                .entity(source)
                .is_some_and(|object| {
                    object.kind == WorldObjectKind::Food
                        && !object.consumed
                        && object.carried_by.is_none()
                })
        })
    }) {
        ux.pending_food_move = None;
        ux.last_error = Some("food move source unavailable".to_string());
        ux.last_action = "Food move cancelled; source is no longer loose".to_string();
    }
    if let Some(action) = menu_state.pending.take() {
        match action {
            menu::Action::Save => {
                if menu::save(
                    &mut ux,
                    #[cfg(feature = "gpu-runtime")]
                    gpu_runtime
                        .as_deref_mut()
                        .map(|runtime| &mut runtime.runtime),
                ) {
                    if let Some(ref mut queue) = audio {
                        queue.push(super::sanctuary_audio::AudioCue::SaveChime);
                    }
                }
            }
            menu::Action::ConfirmLoad => {
                #[cfg(feature = "gpu-runtime")]
                menu::queue_load(
                    &mut menu_state,
                    &mut ux,
                    &mut load_request,
                    gpu_runtime.as_deref().map(|runtime| &runtime.runtime),
                );
                #[cfg(not(feature = "gpu-runtime"))]
                {
                    ux.last_error = Some("GPU runtime unavailable; load was not queued".into());
                    ux.last_action = "Load unavailable".into();
                }
            }
            menu::Action::OneX | menu::Action::TwoX | menu::Action::FourX | menu::Action::Max => {
                menu::speed(
                    match action {
                        menu::Action::OneX => crate::ProductionRunMode::OneX,
                        menu::Action::TwoX => crate::ProductionRunMode::TwoX,
                        menu::Action::FourX => crate::ProductionRunMode::FourX,
                        _ => crate::ProductionRunMode::MaxSpeed,
                    },
                    &mut ux,
                    #[cfg(feature = "gpu-runtime")]
                    schedule.as_deref_mut(),
                    frontend.summary.record_performance,
                    menu::is_open(&menu_state),
                )
            }
            menu::Action::Focus => {
                ux.settings.pause_on_focus_loss = !ux.settings.pause_on_focus_loss;
                if let Some(ref mut s) = settings {
                    s.draft.gameplay.pause_on_focus_loss = ux.settings.pause_on_focus_loss;
                    s.applied.gameplay.pause_on_focus_loss = ux.settings.pause_on_focus_loss;
                    let _ = s.applied.save_atomic(&s.path);
                }
                ux.persist_ui_settings();
            }
            menu::Action::Quit => {
                #[cfg(feature = "gpu-runtime")]
                menu::begin_quit(
                    &mut menu_state,
                    &mut ux,
                    gpu_runtime
                        .as_deref_mut()
                        .map(|runtime| &mut runtime.runtime),
                );
                #[cfg(not(feature = "gpu-runtime"))]
                {
                    ux.last_error =
                        Some("GPU runtime unavailable; quit save was not queued".into());
                    ux.last_action = "Quit unavailable".into();
                }
            }
            _ => {}
        }
    }
    if menu::is_open(&menu_state) || menu::is_captured(&menu_state) {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    if conversation
        .as_ref()
        .is_some_and(|conversation| conversation.blocks_world_shortcuts())
    {
        return;
    }
    if keyboard.just_pressed(KeyCode::Escape) && ux.pending_food_move.take().is_some() {
        ux.last_error = None;
        ux.last_action = "Food move cancelled".to_string();
    }
    if super::settings_runtime::is_action_just_pressed(
        settings.as_deref(),
        &keyboard,
        crate::player_settings::GameAction::ToggleHelp,
    ) {
        ux.show_help = !ux.show_help;
    }
    if frontend.summary.developer_overlay && keyboard.just_pressed(KeyCode::F3) {
        ux.debug_mode = !ux.debug_mode;
        ux.settings.show_menu = ux.debug_mode;
    }
    if toggle_playback {
        toggle_simulation(
            &mut ux,
            #[cfg(feature = "gpu-runtime")]
            schedule.as_deref_mut(),
        );
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::Tab) {
        ux.settings.active_inspector_tab = ux.settings.active_inspector_tab.next();
        ux.last_action = format!(
            "Inspector tab: {}",
            ux.settings.active_inspector_tab.label()
        );
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyM) {
        ux.settings.show_menu = !ux.settings.show_menu;
        ux.last_action = format!("Main menu visible: {}", ux.settings.show_menu);
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyG) {
        ux.settings.show_settings = !ux.settings.show_settings;
        ux.last_action = format!("Settings visible: {}", ux.settings.show_settings);
    }
    if !ux.debug_mode
        && super::settings_runtime::is_action_just_pressed(
            settings.as_deref(),
            &keyboard,
            crate::player_settings::GameAction::MoveFood,
        )
    {
        #[cfg(feature = "gpu-runtime")]
        if let Some(runtime) = gpu_runtime.as_mut() {
            choose_or_move_food(&selection, &mut runtime.runtime, &mut frame, &mut ux);
        } else {
            ux.last_error = Some("GPU runtime unavailable".to_string());
            ux.last_action = "Food move unavailable".to_string();
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            ux.last_error = Some("GPU runtime unavailable".to_string());
            ux.last_action = "Food move unavailable".to_string();
        }
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyH) {
        ux.settings.show_overlays = !ux.settings.show_overlays;
        ux.last_action = format!("Overlays visible: {}", ux.settings.show_overlays);
    }
    let player_speed = if let Some(status_hud::Control::Speed(mode)) = hud_action {
        Some(mode)
    } else if ux.debug_mode
        && !fvr05_overlay_modifier_pressed(&keyboard)
        && keyboard.just_pressed(KeyCode::Digit3)
    {
        Some(crate::ProductionRunMode::HeadlessMaxSpeed)
    } else {
        requested_speed_with_settings(&keyboard, settings.as_deref())
    };
    if let Some(mode) = player_speed {
        menu::speed(
            mode,
            &mut ux,
            #[cfg(feature = "gpu-runtime")]
            schedule.as_deref_mut(),
            frontend.summary.record_performance,
            false,
        );
    }
    #[cfg(feature = "gpu-runtime")]
    if !ux.debug_mode {
        if requested_fieldglass_with_settings(&keyboard, false, settings.as_deref()) {
            if let Some(runtime) = gpu_runtime.as_ref() {
                field_signs::glass::look(
                    runtime.runtime.world(),
                    selection.selected,
                    &mut dock,
                    &mut follow,
                );
            }
        }
        let garden_shortcut = super::settings_runtime::is_action_just_pressed(
            settings.as_deref(),
            &keyboard,
            crate::player_settings::GameAction::GardenTool,
        );
        orchard::drive_with_shortcut(
            orchard::DriveInput {
                keyboard: &keyboard,
                hand_ground: hand.as_ref().and_then(|hand| hand.ground),
            },
            garden_shortcut,
            &mut selection,
            &mut follow,
            &mut dock,
            gpu_runtime.as_deref_mut().map(|r| &mut r.runtime),
            &mut frame,
            &mut ux,
        );
    }
    dock.observe_selection(selection.selected);
    let pointer_action = dock.take_pending();
    let pad_pet = gamepad_world
        .as_deref()
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::QuickPet));
    let feed = dock.take_feed_choice();
    for action in care_dock::ACTIONS
        .into_iter()
        .filter(|a| *a != care_dock::Action::Speech)
    {
        let feed = feed.filter(|_| action == care_dock::Action::Food);
        let requested = care_dock::requested_with_settings(
            action,
            pointer_action,
            &keyboard,
            ux.debug_mode,
            settings.as_deref(),
        ) || (pad_pet && action == care_dock::Action::Pet);
        if requested {
            #[cfg(feature = "gpu-runtime")]
            let target = gpu_runtime.as_ref().and_then(|r| {
                care_dock::contextual_target(
                    action,
                    selection.selected,
                    if let Some((_, aim)) = feed {
                        aim
                    } else if pointer_action.is_some() {
                        None
                    } else {
                        selection.hovered
                    },
                    follow.enabled.then_some(follow.target_stable_id).flatten(),
                    r.runtime.world(),
                )
            });
            #[cfg(not(feature = "gpu-runtime"))]
            let target = selection.selected;
            let evidence = care_dock::dispatch_with_feed(
                action,
                target,
                feed.map(|(variety, _)| variety),
                &mut ux,
                #[cfg(feature = "gpu-runtime")]
                gpu_runtime.as_deref_mut().map(|r| &mut r.runtime),
                #[cfg(feature = "gpu-runtime")]
                &mut frame,
            );
            dock.record(action, evidence);
            if !matches!(evidence, care_dock::Evidence::Unavailable) {
                if let Some(ref mut queue) = audio {
                    let cue = match action {
                        care_dock::Action::Food => super::sanctuary_audio::AudioCue::CareFood,
                        care_dock::Action::Pet => super::sanctuary_audio::AudioCue::CarePet,
                        care_dock::Action::Toy => super::sanctuary_audio::AudioCue::CareToy,
                        care_dock::Action::Praise => super::sanctuary_audio::AudioCue::CarePraise,
                        care_dock::Action::Scold => super::sanctuary_audio::AudioCue::CareScold,
                        care_dock::Action::Slap => super::sanctuary_audio::AudioCue::CareSlap,
                        care_dock::Action::Speech => super::sanctuary_audio::AudioCue::UiClick,
                    };
                    queue.push(cue);
                }
            }
        }
    }
    if super::settings_runtime::is_action_just_pressed(
        settings.as_deref(),
        &keyboard,
        crate::player_settings::GameAction::QuickSave,
    ) {
        if menu::save(
            &mut ux,
            #[cfg(feature = "gpu-runtime")]
            gpu_runtime
                .as_deref_mut()
                .map(|runtime| &mut runtime.runtime),
        ) {
            if let Some(ref mut queue) = audio {
                queue.push(super::sanctuary_audio::AudioCue::SaveChime);
            }
        }
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyN) {
        #[cfg(feature = "gpu-runtime")]
        if let Some(schedule) = schedule.as_deref_mut() {
            schedule.queue_step();
            ux.settings.paused = schedule.is_paused();
            ux.settings.run_mode = Some(schedule.run_mode());
            ux.last_action = "Queued one production simulation step".to_string();
        } else if let Some(runtime) = gpu_runtime.as_mut() {
            ux.write_gpu_runtime_save(true, &mut runtime.runtime);
        } else {
            ux.write_runtime_save(true);
        }
        #[cfg(not(feature = "gpu-runtime"))]
        ux.write_runtime_save(true);
        #[cfg(feature = "gpu-runtime")]
        if schedule.is_none() && ux.last_error.is_none() {
            ux.persist_ui_settings();
        }
        #[cfg(not(feature = "gpu-runtime"))]
        if ux.last_error.is_none() {
            ux.persist_ui_settings();
        }
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyQ) {
        ux.settings.preferred_profile_for_next_launch =
            fvr05_next_profile(ux.settings.preferred_profile_for_next_launch);
        ux.last_action = format!(
            "Preferred next-launch profile: {}",
            ux.settings.preferred_profile_for_next_launch.label()
        );
    }
    let reset_requested = super::settings_runtime::is_action_just_pressed(
        settings.as_deref(),
        &keyboard,
        crate::player_settings::GameAction::CameraReset,
    ) || gamepad_world
        .as_deref()
        .is_some_and(|g| g.consumed_action(crate::player_settings::GamepadAction::ResetView));
    if reset_requested && dock.camera_keys_allowed() {
        follow.enabled = false;
        ux.debug_mode = false;
        ux.settings.show_menu = false;
        ux.settings.show_settings = false;
        ux.settings.show_overlays = false;
        ux.last_action = "Recovered the player view".to_string();
    }
    #[cfg(feature = "gpu-runtime")]
    let scheduler_speed_key = schedule.is_some()
        && !fvr05_overlay_modifier_pressed(&keyboard)
        && [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3]
            .into_iter()
            .any(|key| keyboard.just_pressed(key));
    #[cfg(not(feature = "gpu-runtime"))]
    let scheduler_speed_key = false;
    if ux.debug_mode && !scheduler_speed_key {
        if let Some(kind) = fvr05_overlay_key_pressed(&keyboard) {
            ux.toggle_overlay(kind);
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn choose_or_move_food(
    selection: &Fvr03ProductionVoxelSelectionResource,
    runtime: &mut crate::GpuLiveBrainRuntime,
    frame: &mut LiveBrainPresentationFrameResource,
    ux: &mut Fvr05ProductionUxStateResource,
) {
    let Some(source) = ux.pending_food_move else {
        let source = selection
            .selected
            .filter(|selected| selected.kind == StableVoxelRefKind::Resource)
            .and_then(|selected| selected.stable_id)
            .filter(|id| {
                runtime.world().entity(*id).is_some_and(|object| {
                    object.kind == WorldObjectKind::Food
                        && !object.consumed
                        && object.carried_by.is_none()
                })
            });
        if let Some(source) = source {
            ux.pending_food_move = Some(source);
            ux.last_error = None;
            ux.last_action = "Food chosen to move".to_string();
        } else {
            ux.last_error = Some("select loose food to move".to_string());
            ux.last_action = "Food move needs a source".to_string();
        }
        return;
    };
    let Some(tile) = selection
        .selected
        .filter(|selected| selected.kind == StableVoxelRefKind::Tile)
        .and_then(|selected| selected.tile)
    else {
        ux.last_error = Some("select ground for food move".to_string());
        ux.last_action = "Food move needs a destination".to_string();
        return;
    };
    let position = if runtime.world().terrain().is_some() {
        Vec3f::new(tile.x as f32 + 0.5, 0.0, tile.z as f32 + 0.5)
    } else {
        Vec3f::new(tile.x as f32 + 0.5, tile.z as f32 + 0.5, 0.0)
    };
    match runtime.move_player_food(source, position) {
        Ok(_) => {
            frame.refresh_world_objects(runtime.world());
            ux.pending_food_move = None;
            ux.last_error = None;
            ux.last_action = "Food moved".to_string();
        }
        Err(error) => {
            ux.last_error = Some(error.to_string());
            ux.last_action = "Food move rejected; world left unchanged".to_string();
        }
    }
}

#[cfg(test)]
mod tests;
