//! Production keyboard and pointer input translation into runtime and presentation commands.

use super::*;
use crate::player_settings::{GameAction, GamepadAction};
use crate::production_voxel_renderer::settings_runtime::{self, GamepadWorldInput, PlayerSettingsState};
use bevy::input::{keyboard::KeyboardInput, ButtonState};

// Ctrl+C / Ctrl+V and desktop shortcuts must not pet, scold or change
// playback. Shift remains available to the game's own modified gestures.
pub(crate) fn system_chord(keyboard: &ButtonInput<KeyCode>) -> bool {
    keyboard.any_pressed([
        KeyCode::ControlLeft,
        KeyCode::ControlRight,
        KeyCode::AltLeft,
        KeyCode::AltRight,
        KeyCode::SuperLeft,
        KeyCode::SuperRight,
    ])
}

pub(super) fn player_keys<'a>(
    keyboard: &'a ButtonInput<KeyCode>,
    idle: &'a ButtonInput<KeyCode>,
) -> &'a ButtonInput<KeyCode> {
    if system_chord(keyboard) {
        idle
    } else {
        keyboard
    }
}

fn playback_toggle_requested_with_settings<'a>(
    keyboard: &ButtonInput<KeyCode>,
    messages: impl Iterator<Item = &'a KeyboardInput>,
    focused_window: Option<Entity>,
    settings: Option<&PlayerSettingsState>,
) -> bool {
    let slot = settings
        .map_or_else(|| GameAction::PlayPause.default_slot(), |s| s.live_preview().kbm.slot_for(GameAction::PlayPause));
    let p_code = slot.primary.map(settings_runtime::bindable_to_keycode);
    let s_code = slot.secondary.map(settings_runtime::bindable_to_keycode);
    // Consume the full message reader, including events after a matching press.
    let mut requested = false;
    for m in messages {
        requested |= Some(m.window) == focused_window
            && (Some(m.key_code) == p_code || Some(m.key_code) == s_code)
            && keyboard.just_pressed(m.key_code)
            && m.state == ButtonState::Pressed
            && !m.repeat;
    }
    requested
}

fn requested_speed_with_settings(
    keyboard: &ButtonInput<KeyCode>,
    settings: Option<&PlayerSettingsState>,
) -> Option<crate::ProductionRunMode> {
    if fvr05_overlay_modifier_pressed(keyboard) {
        return None;
    }
    use crate::ProductionRunMode;
    [
        (GameAction::Speed1x, ProductionRunMode::OneX),
        (GameAction::Speed2x, ProductionRunMode::TwoX),
        (GameAction::Speed4x, ProductionRunMode::FourX),
        (GameAction::SpeedMax, ProductionRunMode::MaxSpeed),
    ]
    .into_iter()
    .find_map(|(a, m)| settings_runtime::is_action_just_pressed(settings, keyboard, a).then_some(m))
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
    ux.last_action =
        if ux.settings.paused { "Paused production simulation" } else { "Resumed production simulation" }.into();
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn try_hud_input_between_ticks(world: &mut World) -> bool {
    if !ordinary_world_input(world) {
        return false;
    }
    #[cfg(feature = "production-voxel-frontend")]
    if shaper::toggle_press_pending(world) {
        return false;
    }
    world.run_system_cached(hud_input_during_tick).unwrap_or(false)
}

#[cfg(feature = "gpu-runtime")]
#[allow(clippy::too_many_arguments)]
fn hud_input_during_tick(
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut events: MessageReader<KeyboardInput>,
    pads: bevy::prelude::Query<&bevy::input::gamepad::Gamepad>,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    controls: bevy::prelude::Query<(&status_hud::Control, &UiPointer, &bevy::prelude::InheritedVisibility)>,
    mut hud: ResMut<status_hud::HudInput>,
    mut menu_state: ResMut<menu::MenuState>,
    dock: Option<Res<care_dock::State>>,
    conversation: Option<Res<ProductionConversationLineageUiState>>,
    settings: Option<Res<PlayerSettingsState>>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
    mut schedule: ResMut<ProductionGpuBrainTickScheduleResource>,
) -> bool {
    use status_hud::Control;
    let Ok((window_id, window)) = windows.single() else { return false };
    if !window.focused
        || ux.debug_mode
        || menu::is_open(&menu_state)
        || menu::is_captured(&menu_state)
        || conversation.is_some_and(|c| c.blocks_world_shortcuts())
        || fvr05_overlay_modifier_pressed(&keyboard)
        || system_chord(&keyboard)
    {
        return false;
    }
    let mouse_busy = || {
        mouse.get_pressed().next().is_some()
            || mouse.get_just_pressed().next().is_some()
            || mouse.get_just_released().next().is_some()
    };
    let mut pad_edges = pads.iter().flat_map(|p| p.get_just_pressed());
    let mut shortcut = None;
    if let Some(&button) = pad_edges.next() {
        if pad_edges.next().is_some()
            || keyboard.get_just_pressed().next().is_some()
            || mouse_busy()
            || hud.deferred_panel.is_some()
            || menu_state.deferred_shortcut.is_some()
        {
            return false;
        }
        let mut actions = GamepadAction::ALL.into_iter().filter(|&a| {
            settings
                .as_ref()
                .map_or_else(|| Some(a.default_button()), |s| s.live_preview().controller.button_for(a))
                .map(settings_runtime::bindable_to_gamepad_button)
                == Some(button)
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
            if ux.show_help {
                return false;
            }
            shortcut = Some(menu::Action::Open);
            continue;
        }
        let Some(key) = settings_runtime::keycode_to_bindable(code) else { return false };
        let mut matched = false;
        for action in GameAction::ALL {
            let b = settings.as_ref().map_or_else(|| action.default_slot(), |s| s.live_preview().kbm.slot_for(action));
            if b.primary == Some(key) || b.secondary == Some(key) {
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
            || mouse_busy()
            || hud.deferred_panel.is_some()
            || menu_state.deferred_shortcut.is_some()
            || dock.is_some_and(|s| s.blocks_hud_shortcuts())
        {
            return false;
        }
        menu_state.deferred_shortcut = Some(action);
        return true;
    }
    if mouse.get_just_pressed().chain(mouse.get_just_released()).any(|&b| b != MouseButton::Left) {
        return false;
    }
    let (down, up) = (mouse.just_pressed(MouseButton::Left), mouse.just_released(MouseButton::Left));
    let mut clicked = None;
    if down {
        if hud.held || hud.deferred_panel.is_some() || menu_state.deferred_shortcut.is_some() {
            return false;
        }
        clicked = controls.iter().find_map(|(a, i, v)| (v.get() && *i == UiPointer::Pressed).then_some(*a));
        if matches!(clicked, Some(Control::Map | Control::Photos | Control::Garden | Control::Menu)) {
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

    let toggle =
        playback_toggle_requested_with_settings(&keyboard, events.read(), Some(window_id), settings.as_deref())
            || clicked == Some(Control::Pause);
    let speed = if let Some(Control::Speed(m)) = clicked {
        Some(m)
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

fn care_audio_cue(
    action: care_dock::Action,
    evidence: care_dock::Evidence,
) -> Option<super::sanctuary_audio::AudioCue> {
    if !matches!(
        evidence,
        care_dock::Evidence::Queued | care_dock::Evidence::Placed(_) | care_dock::Evidence::Rolled(_)
    ) {
        return None;
    }
    use super::sanctuary_audio::AudioCue;
    Some(match action {
        care_dock::Action::Food => AudioCue::CareFood,
        care_dock::Action::Pet => AudioCue::CarePet,
        care_dock::Action::Toy => AudioCue::CareToy,
        care_dock::Action::Praise => AudioCue::CarePraise,
        care_dock::Action::Scold => AudioCue::CareScold,
        care_dock::Action::Slap => AudioCue::CareSlap,
        care_dock::Action::Speech => AudioCue::UiClick,
    })
}

fn care_input_mode_flags(
    action: care_dock::Action,
    pointer_action: Option<care_dock::Action>,
    keyboard: &ButtonInput<KeyCode>,
    debug_mode: bool,
    window_focused: bool,
    pad_pet: bool,
    settings: Option<&PlayerSettingsState>,
) -> (bool, bool, bool) {
    let from_pointer = pointer_action == Some(action);
    let from_keyboard =
        window_focused && care_dock::requested_with_settings(action, None, keyboard, debug_mode, settings);
    let from_pad = window_focused && !debug_mode && pad_pet && action == care_dock::Action::Pet;
    (from_pointer, from_keyboard, from_pad)
}

fn apply_save_transition(
    transition: super::save_feedback::SaveStatusTransition,
    ux: &Fvr05ProductionUxStateResource,
    save_feedback: Option<&mut super::save_feedback::SaveFeedbackState>,
    audio: Option<&mut super::sanctuary_audio::AudioEventQueue>,
) {
    let cue = if let Some(feedback) = save_feedback {
        feedback.apply_transition(transition, &ux.last_action, ux.last_error.as_deref())
    } else {
        transition.audio_cue()
    };
    if let (Some(cue), Some(queue)) = (cue, audio) {
        queue.push(cue);
    }
}

fn record_save_submission(
    submitted: bool,
    ux: &Fvr05ProductionUxStateResource,
    save_feedback: Option<&mut super::save_feedback::SaveFeedbackState>,
    audio: Option<&mut super::sanctuary_audio::AudioEventQueue>,
) {
    #[cfg(feature = "gpu-runtime")]
    let transition = if submitted {
        super::save_feedback::SaveStatusTransition::Pending
    } else {
        super::save_feedback::SaveStatusTransition::Failed
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let transition = if submitted {
        super::save_feedback::SaveStatusTransition::Complete
    } else {
        super::save_feedback::SaveStatusTransition::Failed
    };
    apply_save_transition(transition, ux, save_feedback, audio);
}

fn submit_player_save(
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] runtime: Option<&mut crate::GpuLiveBrainRuntime>,
    save_feedback: Option<&mut super::save_feedback::SaveFeedbackState>,
    audio: Option<&mut super::sanctuary_audio::AudioEventQueue>,
) {
    let submitted = menu::save(
        ux,
        #[cfg(feature = "gpu-runtime")]
        runtime,
    );
    record_save_submission(submitted, ux, save_feedback, audio);
}

fn toggle_pause_on_focus_loss(
    ux: &mut Fvr05ProductionUxStateResource,
    mut settings: Option<&mut PlayerSettingsState>,
    save_feedback: Option<&mut super::save_feedback::SaveFeedbackState>,
) {
    let previous = ux.settings.pause_on_focus_loss;
    let next = !previous;
    if let Some(s) = settings.as_deref_mut() {
        let mut candidate = s.applied.clone();
        candidate.gameplay.pause_on_focus_loss = next;
        if let Err(error) = candidate.save_atomic(&s.path) {
            ux.last_error = Some(error.to_string());
            ux.last_action = "UX settings save failed".into();
            apply_save_transition(super::save_feedback::SaveStatusTransition::Failed, ux, save_feedback, None);
            return;
        }
    }
    ux.settings.pause_on_focus_loss = next;
    ux.persist_ui_settings();
    if ux.last_error.is_some() {
        ux.settings.pause_on_focus_loss = previous;
        if let Some(s) = settings.as_deref_mut() {
            let _ = s.applied.save_atomic(&s.path);
        }
        apply_save_transition(super::save_feedback::SaveStatusTransition::Failed, ux, save_feedback, None);
        return;
    }
    if let Some(s) = settings {
        s.draft.gameplay.pause_on_focus_loss = next;
        s.applied.gameplay.pause_on_focus_loss = next;
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct UxRuntimeExtras<'w> {
    hud: Option<Res<'w, status_hud::HudInput>>,
    settings: Option<ResMut<'w, PlayerSettingsState>>,
    gamepad_world: Option<Res<'w, GamepadWorldInput>>,
    audio: Option<ResMut<'w, super::sanctuary_audio::AudioEventQueue>>,
    save_feedback: Option<ResMut<'w, super::save_feedback::SaveFeedbackState>>,
    rumble: Option<ResMut<'w, bevy::ecs::message::Messages<bevy::input::gamepad::GamepadRumbleRequest>>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_fvr05_production_ux_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut key_events: MessageReader<KeyboardInput>,
    windows: bevy::prelude::Query<(Entity, &Window), With<PrimaryWindow>>,
    frontend: Res<crate::bevy_shell::ProductionVoxelFrontendResource>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<crate::ProductionConversationLineageUiState>>,
    #[cfg(feature = "gpu-runtime")] mut selection: ResMut<Fvr03ProductionVoxelSelectionResource>,
    #[cfg(not(feature = "gpu-runtime"))] selection: Res<Fvr03ProductionVoxelSelectionResource>,
    #[cfg(feature = "gpu-runtime")] mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    #[cfg(not(feature = "gpu-runtime"))] follow: Res<Fvr04ProductionCreatureFollowResource>,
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
    let UxRuntimeExtras { hud, mut settings, gamepad_world, mut audio, mut save_feedback, mut rumble } = extras;
    let hud_action = hud.as_ref().and_then(|i| i.action);
    let primary_win = windows.single().ok();
    let window_focused = primary_win.is_none_or(|(_, w)| w.focused);
    let idle_keys = ButtonInput::default();
    let keyboard = player_keys(&keyboard, &idle_keys);
    let focused_win = primary_win.filter(|(_, w)| w.focused).map(|(e, _)| e);
    let toggle_playback =
        playback_toggle_requested_with_settings(keyboard, key_events.read(), focused_win, settings.as_deref())
            || gamepad_world.as_deref().is_some_and(|g| g.consumed_action(GamepadAction::PlayPause))
            || hud_action == Some(status_hud::Control::Pause);

    let selected_id = selection.selected.and_then(|s| s.stable_id.map(WorldEntityId::raw));
    if ux.settings.selected_stable_id != selected_id || ux.settings.follow_selection != follow.enabled {
        ux.update_selection_snapshot(selection.selected, follow.enabled);
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(sched) = schedule.as_deref() {
        ux.animation_speed = sched.animation_speed();
        if ux.settings.paused != sched.is_paused() {
            ux.settings.paused = sched.is_paused();
        }
        ux.settings.run_mode = Some(sched.run_mode());
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(rt) = gpu_runtime.as_ref() {
        let status = rt.runtime.manual_checkpoint_status();
        if ux.last_manual_checkpoint_status.as_ref() != Some(status) {
            let s = status.clone();
            let transition = ux.poll_gpu_runtime_save_status(&s);
            apply_save_transition(transition, &ux, save_feedback.as_deref_mut(), audio.as_deref_mut());
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if ux.pending_food_move.is_some_and(|src| {
        !gpu_runtime.as_ref().is_some_and(|r| {
            r.runtime
                .world()
                .entity(src)
                .is_some_and(|o| o.kind == WorldObjectKind::Food && !o.consumed && o.carried_by.is_none())
        })
    }) {
        ux.pending_food_move = None;
        ux.last_error = Some("food move source unavailable".into());
        ux.last_action = "Food move cancelled; source is no longer loose".into();
    }

    if let Some(action) = menu_state.pending.take() {
        match action {
            menu::Action::Save => {
                submit_player_save(
                    &mut ux,
                    #[cfg(feature = "gpu-runtime")]
                    gpu_runtime.as_deref_mut().map(|r| &mut r.runtime),
                    save_feedback.as_deref_mut(),
                    audio.as_deref_mut(),
                );
            }
            menu::Action::ConfirmLoad => {
                #[cfg(feature = "gpu-runtime")]
                menu::queue_load(
                    &mut menu_state,
                    &mut ux,
                    &mut load_request,
                    gpu_runtime.as_deref().map(|r| &r.runtime),
                );
                #[cfg(not(feature = "gpu-runtime"))]
                {
                    ux.last_error = Some("GPU runtime unavailable; load was not queued".into());
                    ux.last_action = "Load unavailable".into();
                }
            }
            menu::Action::OneX | menu::Action::TwoX | menu::Action::FourX | menu::Action::Max => {
                let mode = match action {
                    menu::Action::OneX => crate::ProductionRunMode::OneX,
                    menu::Action::TwoX => crate::ProductionRunMode::TwoX,
                    menu::Action::FourX => crate::ProductionRunMode::FourX,
                    _ => crate::ProductionRunMode::MaxSpeed,
                };
                menu::speed(
                    mode,
                    &mut ux,
                    #[cfg(feature = "gpu-runtime")]
                    schedule.as_deref_mut(),
                    frontend.summary.record_performance,
                    menu::is_open(&menu_state),
                );
            }
            menu::Action::Focus => {
                toggle_pause_on_focus_loss(&mut ux, settings.as_deref_mut(), save_feedback.as_deref_mut());
            }
            menu::Action::Quit => {
                #[cfg(feature = "gpu-runtime")]
                {
                    menu::begin_quit(&mut menu_state, &mut ux, gpu_runtime.as_deref_mut().map(|r| &mut r.runtime));
                    let transition = if ux.last_error.is_some() {
                        super::save_feedback::SaveStatusTransition::Failed
                    } else if matches!(
                        ux.last_manual_checkpoint_status,
                        Some(crate::GpuManualCheckpointStatus::Queued { .. })
                    ) {
                        super::save_feedback::SaveStatusTransition::Pending
                    } else {
                        super::save_feedback::SaveStatusTransition::None
                    };
                    apply_save_transition(transition, &ux, save_feedback.as_deref_mut(), None);
                }
                #[cfg(not(feature = "gpu-runtime"))]
                {
                    ux.last_error = Some("GPU runtime unavailable; quit save was not queued".into());
                    ux.last_action = "Quit unavailable".into();
                    apply_save_transition(
                        super::save_feedback::SaveStatusTransition::Failed,
                        &ux,
                        save_feedback.as_deref_mut(),
                        None,
                    );
                }
            }
            _ => {}
        }
    }
    if !window_focused || menu::is_open(&menu_state) || menu::is_captured(&menu_state) {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    if conversation.as_ref().is_some_and(|c| c.blocks_world_shortcuts()) {
        return;
    }

    if keyboard.just_pressed(KeyCode::Escape) && ux.pending_food_move.take().is_some() {
        ux.last_error = None;
        ux.last_action = "Food move cancelled".into();
    }
    if !dock.tools_suspended
        && settings_runtime::is_action_just_pressed(settings.as_deref(), keyboard, GameAction::ToggleHelp)
    {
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
    if ux.debug_mode {
        if keyboard.just_pressed(KeyCode::Tab) {
            ux.settings.active_inspector_tab = ux.settings.active_inspector_tab.next();
            ux.last_action = format!("Inspector tab: {}", ux.settings.active_inspector_tab.label());
        }
        if keyboard.just_pressed(KeyCode::KeyM) {
            ux.settings.show_menu = !ux.settings.show_menu;
            ux.last_action = format!("Main menu visible: {}", ux.settings.show_menu);
        }
        if keyboard.just_pressed(KeyCode::KeyG) {
            ux.settings.show_settings = !ux.settings.show_settings;
            ux.last_action = format!("Settings visible: {}", ux.settings.show_settings);
        }
        if keyboard.just_pressed(KeyCode::KeyH) && !keyboard.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight])
        {
            ux.settings.show_overlays = !ux.settings.show_overlays;
            ux.last_action = format!("Overlays visible: {}", ux.settings.show_overlays);
        }
    } else if !dock.tools_suspended
        && settings_runtime::is_action_just_pressed(settings.as_deref(), keyboard, GameAction::MoveFood)
    {
        #[cfg(feature = "gpu-runtime")]
        if let Some(rt) = gpu_runtime.as_mut() {
            choose_or_move_food(&selection, &mut rt.runtime, &mut frame, &mut ux);
        } else {
            ux.last_error = Some("GPU runtime unavailable".into());
            ux.last_action = "Food move unavailable".into();
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            ux.last_error = Some("GPU runtime unavailable".into());
            ux.last_action = "Food move unavailable".into();
        }
    }

    let player_speed = if let Some(status_hud::Control::Speed(m)) = hud_action {
        Some(m)
    } else if ux.debug_mode && !fvr05_overlay_modifier_pressed(keyboard) && keyboard.just_pressed(KeyCode::Digit3) {
        Some(crate::ProductionRunMode::HeadlessMaxSpeed)
    } else {
        requested_speed_with_settings(keyboard, settings.as_deref())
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
    if !ux.debug_mode && !dock.tools_suspended {
        if hud_action == Some(status_hud::Control::FindGift)
            || settings_runtime::is_action_just_pressed(settings.as_deref(), keyboard, GameAction::Fieldglass)
        {
            ux.show_help = false;
            ux.pending_food_move = None;
            dock.put_away();
            if let Some(rt) = gpu_runtime.as_ref() {
                field_signs::glass::look(rt.runtime.world(), selection.selected, &mut dock, &mut follow);
            } else {
                dock.garden_note("Can’t look for gifts until the island is ready.");
            }
        }
        let garden_shortcut =
            settings_runtime::is_action_just_pressed(settings.as_deref(), keyboard, GameAction::GardenTool);
        orchard::drive_with_shortcut(
            orchard::DriveInput { keyboard, hand_ground: hand.as_ref().and_then(|h| h.ground) },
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
    let pad_pet = gamepad_world.as_deref().is_some_and(|g| g.consumed_action(GamepadAction::QuickPet));
    let feed = dock.take_feed_choice();
    let allow_care = !dock.tools_suspended;
    for action in care_dock::ACTIONS.into_iter().filter(|a| allow_care && *a != care_dock::Action::Speech) {
        let feed = feed.filter(|_| action == care_dock::Action::Food);
        let (from_pointer, from_keyboard, from_pad) = care_input_mode_flags(
            action,
            pointer_action,
            keyboard,
            ux.debug_mode,
            window_focused,
            pad_pet,
            settings.as_deref(),
        );
        if from_pointer || from_keyboard || from_pad {
            #[cfg(feature = "gpu-runtime")]
            let target = gpu_runtime.as_ref().and_then(|r| {
                let hover = if let Some((_, aim)) = feed {
                    aim
                } else if from_pointer || from_pad {
                    None
                } else {
                    selection.hovered
                };
                care_dock::contextual_target(
                    action,
                    selection.selected,
                    hover,
                    follow.enabled.then_some(follow.target_stable_id).flatten(),
                    r.runtime.world(),
                )
            });
            #[cfg(not(feature = "gpu-runtime"))]
            let target = selection.selected;
            #[cfg(feature = "gpu-runtime")]
            let source_override = {
                let using_gamepad =
                    settings.as_deref().is_some_and(|s| s.active_input == settings_runtime::ActiveInputKind::Gamepad);
                let hovered_target = target
                    .and_then(|t| t.stable_id)
                    .is_some_and(|id| selection.hovered.and_then(|h| h.stable_id) == Some(id));
                (matches!(action, care_dock::Action::Praise | care_dock::Action::Scold)
                    && !from_pointer
                    && !from_pad
                    && !using_gamepad
                    && !hovered_target)
                    .then(|| hand.as_deref().and_then(|h| h.ground).map(|p| Vec3f::new(p.x, p.y, p.z)))
                    .flatten()
            };
            let evidence = care_dock::dispatch_with_feed_and_source(
                action,
                target,
                feed.map(|(v, _)| v),
                #[cfg(feature = "gpu-runtime")]
                source_override,
                &mut ux,
                #[cfg(feature = "gpu-runtime")]
                gpu_runtime.as_deref_mut().map(|r| &mut r.runtime),
                #[cfg(feature = "gpu-runtime")]
                &mut frame,
            );
            #[cfg(feature = "gpu-runtime")]
            dock.record_targeted(action, evidence, target, &frame.current);
            #[cfg(not(feature = "gpu-runtime"))]
            dock.record(action, evidence);
            if let Some(cue) = care_audio_cue(action, evidence) {
                if let Some(ref mut q) = audio {
                    q.push(cue);
                }
                if from_pad && matches!(evidence, care_dock::Evidence::Queued) {
                    if let (Some(pad_entity), Some(s), Some(ref mut r)) = (
                        gamepad_world.as_deref().and_then(|g| g.quick_pet_gamepad),
                        settings.as_deref(),
                        rumble.as_deref_mut(),
                    ) {
                        let ctrl = &s.live_preview().controller;
                        if ctrl.vibration_enabled {
                            let strength = f32::from(ctrl.vibration_intensity.min(100)) / 100.0;
                            r.write(bevy::input::gamepad::GamepadRumbleRequest::Add {
                                gamepad: pad_entity,
                                duration: std::time::Duration::from_millis(90),
                                intensity: bevy::input::gamepad::GamepadRumbleIntensity::weak_motor(strength * 0.45),
                            });
                        }
                    }
                }
            }
        }
    }
    if settings_runtime::is_action_just_pressed(settings.as_deref(), keyboard, GameAction::QuickSave) {
        submit_player_save(
            &mut ux,
            #[cfg(feature = "gpu-runtime")]
            gpu_runtime.as_deref_mut().map(|r| &mut r.runtime),
            save_feedback.as_deref_mut(),
            audio.as_deref_mut(),
        );
    }

    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyN) {
        #[cfg(feature = "gpu-runtime")]
        if let Some(sched) = schedule.as_deref_mut() {
            sched.queue_step();
            ux.settings.paused = sched.is_paused();
            ux.settings.run_mode = Some(sched.run_mode());
            ux.last_action = "Queued one production simulation step".into();
        } else if let Some(rt) = gpu_runtime.as_mut() {
            ux.write_gpu_runtime_save(true, &mut rt.runtime);
        } else {
            ux.write_runtime_save(true);
        }
        #[cfg(not(feature = "gpu-runtime"))]
        ux.write_runtime_save(true);
        #[cfg(feature = "gpu-runtime")]
        let persist = schedule.is_none() && ux.last_error.is_none();
        #[cfg(not(feature = "gpu-runtime"))]
        let persist = ux.last_error.is_none();
        if persist {
            ux.persist_ui_settings();
        }
    }
    if ux.debug_mode && keyboard.just_pressed(KeyCode::KeyQ) {
        ux.settings.preferred_profile_for_next_launch =
            fvr05_next_profile(ux.settings.preferred_profile_for_next_launch);
        ux.last_action =
            format!("Preferred next-launch profile: {}", ux.settings.preferred_profile_for_next_launch.label());
    }
    #[cfg(feature = "gpu-runtime")]
    let sched_speed = schedule.is_some()
        && !fvr05_overlay_modifier_pressed(keyboard)
        && [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3].into_iter().any(|k| keyboard.just_pressed(k));
    #[cfg(not(feature = "gpu-runtime"))]
    let sched_speed = false;
    if ux.debug_mode && !sched_speed {
        if let Some(kind) = fvr05_overlay_key_pressed(keyboard) {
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
        let source =
            selection.selected.filter(|s| s.kind == StableVoxelRefKind::Resource).and_then(|s| s.stable_id).filter(
                |id| {
                    runtime
                        .world()
                        .entity(*id)
                        .is_some_and(|o| o.kind == WorldObjectKind::Food && !o.consumed && o.carried_by.is_none())
                },
            );
        if let Some(source) = source {
            ux.pending_food_move = Some(source);
            ux.last_error = None;
            ux.last_action = "Food chosen to move".into();
        } else {
            ux.last_error = Some("select loose food to move".into());
            ux.last_action = "Food move needs a source".into();
        }
        return;
    };
    let Some(tile) = selection.selected.filter(|s| s.kind == StableVoxelRefKind::Tile).and_then(|s| s.tile) else {
        ux.last_error = Some("select ground for food move".into());
        ux.last_action = "Food move needs a destination".into();
        return;
    };
    let pos = if runtime.world().terrain().is_some() {
        Vec3f::new(tile.x as f32 + 0.5, 0.0, tile.z as f32 + 0.5)
    } else {
        Vec3f::new(tile.x as f32 + 0.5, tile.z as f32 + 0.5, 0.0)
    };
    match runtime.move_player_food(source, pos) {
        Ok(_) => {
            frame.refresh_world_objects(runtime.world());
            ux.pending_food_move = None;
            ux.last_error = None;
            ux.last_action = "Food moved".into();
        }
        Err(error) => {
            ux.last_error = Some(error.to_string());
            ux.last_action = "Food move rejected; world left unchanged".into();
        }
    }
}

#[cfg(test)]
mod tests;
