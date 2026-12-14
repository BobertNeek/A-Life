//! Native CPU tests of the production modal/input transitions, without a GPU.
use super::*;
use bevy::ecs::message::Messages;
use bevy::input::keyboard::Key;
use serde_json::json;

fn keys(codes: &[KeyCode]) -> ButtonInput<KeyCode> {
    let mut keys = ButtonInput::default();
    for &code in codes {
        keys.press(code);
    }
    keys
}
fn key_frame(state: &mut MenuState, codes: &[KeyCode]) -> InputOutcome {
    state.input(
        &keys(codes),
        false,
        false,
        codes
            .iter()
            .any(|code| matches!(code, KeyCode::Enter | KeyCode::NumpadEnter)),
        None,
        false,
        &[],
        false,
        false,
        LoadAvailability::Ready,
    )
}
fn release(state: &mut MenuState) {
    key_frame(state, &[]);
}

#[test]
fn failed_quit_needs_a_new_decision_and_defaults_to_staying() {
    let mut state = MenuState::default();
    state.open(true);
    state.quit_failed("test failure");
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    assert_eq!(state.screen, Screen::QuitFailed);
    release(&mut state);
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    assert_eq!(state.screen, Screen::Main);

    state.quit_failed("test failure");
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowDown]);
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    assert_eq!(state.pending, Some(Action::Quit));

    state.quit_failed("test failure");
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowUp]);
    assert!(key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
}

#[test]
fn failed_quit_rejects_held_pointer_and_stale_clicks() {
    let mut state = MenuState::default();
    state.quit_failed("test failure");
    let mut frame = |down, pressed, hit| {
        state
            .input(
                &keys(&[]),
                down,
                pressed,
                false,
                None,
                hit,
                &[(Screen::QuitFailed, Action::DiscardAndQuit)],
                true,
                false,
                LoadAvailability::Unavailable,
            )
            .discard_and_quit
    };
    assert!(!frame(true, true, true));
    assert!(!frame(false, false, false));
    assert!(!frame(true, true, true));
    assert!(!frame(false, false, true));
    assert!(!frame(true, false, true));
    assert!(frame(true, true, true));
}

fn prompt(origin: Screen, paused: bool) -> MenuState {
    let mut state = MenuState::default();
    if origin != Screen::Closed {
        state.open(paused);
        state.screen = origin;
    }
    assert!(state.request_load(paused, LoadAvailability::Ready));
    state
}

#[test]
fn destructive_rows_need_separate_navigation_and_cannot_override_cancel() {
    for (screen, cancel, target, direction, origin) in [
        (
            Screen::ConfirmLoad,
            Action::CancelLoad,
            Action::ConfirmLoad,
            KeyCode::ArrowDown,
            Screen::Closed,
        ),
        (
            Screen::QuitFailed,
            Action::Back,
            Action::DiscardAndQuit,
            KeyCode::ArrowUp,
            Screen::Main,
        ),
        (
            Screen::ConfirmDelete,
            Action::Back,
            Action::Sanctuary(sanctuary::Control::Remove),
            KeyCode::ArrowUp,
            Screen::Worlds,
        ),
    ] {
        for via_accessibility in [false, true] {
            let mut state = MenuState::default();
            match screen {
                Screen::ConfirmLoad => state = prompt(origin, false),
                Screen::QuitFailed => state.quit_failed("test"),
                Screen::ConfirmDelete => {
                    state.screen = origin;
                    state.sanctuary_rows = vec![(target, "Delete"), (cancel, "Back")];
                    state.confirm_delete();
                }
                _ => unreachable!(),
            }
            release(&mut state);
            let outcome = key_frame(&mut state, &[direction, KeyCode::Enter]);
            assert!(!outcome.discard_and_quit);
            assert_eq!(state.pending, None);
            assert_eq!(state.rows()[state.selected].0, target);
            release(&mut state);
            let clicks = [(screen, cancel)];
            state.accessible_action = via_accessibility.then_some(cancel);
            let outcome = state.input_with_shortcuts(
                &keys(&[KeyCode::Enter]),
                !via_accessibility,
                !via_accessibility,
                true,
                None,
                false,
                if via_accessibility { &[] } else { &clicks },
                false,
                false,
                LoadAvailability::Ready,
                MenuShortcuts {
                    gp_confirm: true,
                    ..default()
                },
            );
            assert!(!outcome.discard_and_quit);
            assert_eq!(state.pending, None);
            assert_eq!(state.screen, origin);
        }
    }
}

#[test]
fn remapped_save_and_load_never_override_menu_navigation_or_activation() {
    for key in [
        KeyCode::Enter,
        KeyCode::NumpadEnter,
        KeyCode::Tab,
        KeyCode::ArrowRight,
        KeyCode::ArrowLeft,
        KeyCode::ArrowDown,
        KeyCode::ArrowUp,
        KeyCode::BracketLeft,
        KeyCode::BracketRight,
    ] {
        for quick_save in [true, false] {
            let garden = matches!(key, KeyCode::BracketLeft | KeyCode::BracketRight);
            let mut state = MenuState {
                screen: if garden { Screen::Garden } else { Screen::Main },
                selected: MAIN
                    .iter()
                    .position(|row| row.0 == Action::Settings)
                    .unwrap(),
                ..default()
            };
            state.input_with_shortcuts(
                &keys(&[key]),
                false,
                false,
                true,
                None,
                false,
                &[],
                true,
                false,
                LoadAvailability::Ready,
                MenuShortcuts {
                    quick_save,
                    quick_load: !quick_save,
                    ..default()
                },
            );
            assert_eq!(state.pending, None);
            assert_ne!(state.screen, Screen::ConfirmLoad);
            if matches!(key, KeyCode::Enter | KeyCode::NumpadEnter) {
                assert_eq!(state.screen, Screen::Settings);
            }
        }
    }
}

#[test]
fn closed_l_and_menu_load_open_same_cancel_default_without_queueing() {
    let mut state = MenuState::default();
    let outcome = key_frame(&mut state, &[KeyCode::KeyL, KeyCode::Enter]);
    assert!(outcome.opening);
    assert_eq!(state.screen, Screen::ConfirmLoad);
    assert_eq!(state.selected, 0);
    assert_eq!(state.pending, None);
    assert!(state.captured && state.release_gate);
    let mut state = MenuState::default();
    state.open(false);
    state.input(
        &keys(&[]),
        true,
        true,
        false,
        None,
        false,
        &[
            (Screen::Main, Action::Load),
            (Screen::ConfirmLoad, Action::ConfirmLoad),
        ],
        false,
        false,
        LoadAvailability::Ready,
    );
    assert_eq!(state.screen, Screen::ConfirmLoad);
    assert_eq!(state.pending, None);
}

#[test]
fn cancel_returns_to_invoking_page_and_restores_only_owned_pause() {
    for origin in [
        Screen::Closed,
        Screen::Main,
        Screen::Speed,
        Screen::Settings,
    ] {
        for paused in [false, true] {
            let mut state = prompt(origin, paused);
            let outcome = key_frame(&mut state, &[KeyCode::Escape]);
            assert_eq!(state.screen, origin);
            assert_eq!(
                outcome.resume,
                (origin == Screen::Closed).then_some(!paused)
            );
            assert!(state.captured && state.release_gate);
            assert_eq!(state.pending, None);
            assert_eq!(state.load_phase, LoadPhase::Idle);
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn acceptance_and_application_require_fresh_ready_consent_and_are_one_shot() {
    let mut state = prompt(Screen::Closed, false);
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready)); // Opening gate.
    release(&mut state);
    assert!(!state.queue_confirmed_load(LoadAvailability::Busy));
    assert_eq!(state.load_phase, LoadPhase::Confirming);
    assert_eq!(state.selected, 0);
    assert!(state.release_gate);
    assert!(!state.begin_load_application(true)); // Becoming idle never queues.
    release(&mut state);
    assert!(state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(state.begin_load_application(true));
    assert!(!state.begin_load_application(true));
    assert!(state.busy());
    state.finish_load();
    assert_eq!(state.screen, Screen::Main);
    assert_eq!(state.load_phase, LoadPhase::Idle);
    assert!(state.captured && state.release_gate);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn stale_or_newly_busy_queued_request_is_consumed_without_replacing_world() {
    for consent in [false, true] {
        let mut world = World::new();
        let old = world.spawn(Name::new("current unsaved world")).id();
        let mut state = prompt(Screen::Closed, false);
        release(&mut state);
        if consent {
            assert!(state.queue_confirmed_load(LoadAvailability::Ready));
        }
        world.insert_resource(state);
        let mut request = ProductionRuntimeLoadRequest::default();
        assert!(request.queue());
        world.insert_resource(request);
        apply_production_runtime_load(&mut world); // No runtime: application recheck fails.
        assert!(world.get::<Name>(old).is_some());
        assert!(!world.resource_mut::<ProductionRuntimeLoadRequest>().take());
        assert_ne!(
            world.resource::<MenuState>().load_phase,
            LoadPhase::Applying
        );
    }
}

#[derive(Resource, Default)]
struct ReaderRuns(usize);
fn ready_input(world: &mut World) {
    handle_input_with_availability(world, LoadAvailability::Ready);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn deferred_shortcuts_fire_once_on_publish_and_expire_on_focus_loss() {
    use crate::bevy_shell::ProductionGpuBrainTickScheduleResource as Schedule;
    use crate::production_voxel_renderer::try_hud_input_between_ticks;
    let mut app = input_app();
    let w = app.world_mut();
    w.init_resource::<HudInput>();
    w.insert_resource(Schedule::new(0));
    let window = w.spawn((Window::default(), PrimaryWindow)).id();
    let defer = |w: &mut World, code| {
        *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[code]);
        assert!(try_hud_input_between_ticks(w));
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    };
    defer(w, KeyCode::F5);
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().plate_action, Some(Action::Expose));
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().plate_action, None);
    defer(w, KeyCode::Escape);
    w.get_mut::<Window>(window).unwrap().focused = false;
    ready_input(w);
    w.get_mut::<Window>(window).unwrap().focused = true;
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().screen, Screen::Closed);
    defer(w, KeyCode::Escape);
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().screen, Screen::Main);
    assert!(w.resource::<Schedule>().is_paused());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn controller_playback_and_panels_do_not_block_or_steal_mixed_inputs() {
    use crate::bevy_shell::ProductionGpuBrainTickScheduleResource as Schedule;
    use crate::production_voxel_renderer::try_hud_input_between_ticks;
    use bevy::input::gamepad::{Gamepad, GamepadButton};
    let mut app = input_app();
    let w = app.world_mut();
    w.init_resource::<HudInput>();
    w.insert_resource(Schedule::new(0));
    let window = w.spawn((Window::default(), PrimaryWindow)).id();
    let pad = w.spawn(Gamepad::default()).id();
    let press = |w: &mut World, buttons: &[GamepadButton]| {
        let mut pad = w.get_mut::<Gamepad>(pad).unwrap();
        pad.digital_mut().reset_all();
        for &button in buttons {
            pad.digital_mut().press(button);
        }
        drop(pad);
        try_hud_input_between_ticks(w)
    };
    use GamepadButton::{DPadUp, Select, Start, West};
    assert!(!press(w, &[West, DPadUp]));
    assert!(!press(w, &[DPadUp]));
    assert!(!w.resource::<Schedule>().is_paused());
    w.resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Digit4);
    assert!(!press(w, &[West]));
    w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    assert!(press(w, &[West]));
    assert!(w.resource::<Schedule>().is_paused());
    assert!(press(w, &[West]));
    assert!(!w.resource::<Schedule>().is_paused());
    assert!(press(w, &[Select]));
    assert_eq!(
        w.resource::<MenuState>().deferred_shortcut,
        Some(Action::Map)
    );
    w.get_mut::<Window>(window).unwrap().focused = false;
    assert!(!press(w, &[West]));
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(w.resource::<MenuState>().deferred_shortcut, None);
    // The window focus event routes through normal Update before shortcuts
    // can resume. No stale map or pause request may cross that boundary.
    w.get_mut::<Window>(window).unwrap().focused = true;
    w.get_mut::<Gamepad>(pad).unwrap().digital_mut().reset_all();
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().screen, Screen::Closed);
    assert!(!w.resource::<Schedule>().is_paused());
    assert!(press(w, &[Start]));
    w.get_mut::<Gamepad>(pad).unwrap().digital_mut().reset_all();
    ready_input(w);
    assert_eq!(w.resource::<MenuState>().screen, Screen::Main);
    assert!(!press(w, &[West]));
    assert!(w.resource::<Schedule>().is_paused());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn in_flight_playback_handles_hud_and_keys_without_stealing_world_or_menu_input() {
    use crate::bevy_shell::ProductionGpuBrainTickScheduleResource as Schedule;
    use crate::production_voxel_renderer::try_hud_input_between_ticks;
    use crate::ProductionRunMode::{FourX, OneX, TwoX};
    let mut app = input_app();
    let w = app.world_mut();
    w.init_resource::<HudInput>();
    w.insert_resource(Schedule::new(0));
    let window = w.spawn((Window::default(), PrimaryWindow)).id();
    let mode = |w: &World| w.resource::<Schedule>().run_mode();
    let paused = |w: &World| w.resource::<Schedule>().is_paused();
    let press = |w: &mut World, codes: &[KeyCode]| {
        *w.resource_mut::<ButtonInput<KeyCode>>() = keys(codes);
        try_hud_input_between_ticks(w)
    };
    assert!(!press(w, &[KeyCode::Digit4, KeyCode::KeyS]));
    assert_eq!(mode(w), OneX);
    assert!(press(w, &[KeyCode::Digit4]));
    assert_eq!(mode(w), FourX);
    w.resource_mut::<MenuState>().open(false);
    assert!(!press(w, &[KeyCode::Digit2]));
    w.resource_mut::<MenuState>().close(false);
    assert!(!press(w, &[KeyCode::Digit2]));
    *w.resource_mut::<MenuState>() = MenuState::default();
    w.get_mut::<Window>(window).unwrap().focused = false;
    assert!(!press(w, &[KeyCode::Digit2]));
    assert_eq!(mode(w), FourX);
    w.get_mut::<Window>(window).unwrap().focused = true;
    assert!(press(w, &[KeyCode::Digit2]));
    assert_eq!(mode(w), TwoX);
    for repeat in [true, false] {
        w.write_message(KeyboardInput {
            key_code: KeyCode::Space,
            logical_key: Key::Space,
            state: ButtonState::Pressed,
            text: None,
            repeat,
            window,
        });
        assert!(press(w, &[KeyCode::Space]));
        assert_eq!(paused(w), !repeat);
    }
    w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.press(MouseButton::Left);
    assert!(
        !try_hud_input_between_ticks(w),
        "world click must reach the hand"
    );
    let control = w
        .spawn((
            Control::Pause,
            Interaction::Pressed,
            bevy::prelude::InheritedVisibility::VISIBLE,
        ))
        .id();
    assert!(try_hud_input_between_ticks(w));
    assert!(!paused(w));
    w.entity_mut(control).insert(Control::Speed(OneX));
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.clear();
    mouse.release(MouseButton::Left);
    assert!(try_hud_input_between_ticks(w));
    assert_eq!(
        mode(w),
        TwoX,
        "release over another button must not trigger it"
    );
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.clear();
    mouse.press(MouseButton::Left);
    assert!(try_hud_input_between_ticks(w));
    assert_eq!(mode(w), OneX);
    w.entity_mut(control).insert(Control::Map);
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.clear();
    mouse.release(MouseButton::Left);
    assert!(try_hud_input_between_ticks(w));
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.clear();
    mouse.press(MouseButton::Left);
    assert!(try_hud_input_between_ticks(w));
    let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
    mouse.clear();
    mouse.release(MouseButton::Left);
    assert!(try_hud_input_between_ticks(w));
    crate::production_voxel_renderer::status_hud::collect_input(w);
    assert_eq!(w.resource::<HudInput>().action, Some(Control::Map));
    crate::production_voxel_renderer::status_hud::collect_input(w);
    assert_eq!(w.resource::<HudInput>().action, None);
}

fn input_app() -> App {
    let mut app = App::new();
    app.insert_resource(ux())
        .init_resource::<MenuState>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<Messages<KeyboardInput>>()
        .init_resource::<Messages<bevy::input::mouse::MouseWheel>>()
        .init_resource::<ReaderRuns>();
    #[cfg(feature = "gpu-runtime")]
    app.insert_resource(
        LiveBrainPresentationFrameResource::from_authoritative_world(
            &alife_world::HeadlessScenarioBuilder::new(21)
                .build()
                .unwrap(),
        )
        .unwrap(),
    );
    spawn_ui(app.world_mut());
    app.add_systems(
        Update,
        (
            ready_input,
            (|mut runs: ResMut<ReaderRuns>| runs.0 += 1).run_if(world_input_allowed),
        )
            .chain(),
    );
    app
}
fn frame(app: &mut App, codes: &[KeyCode], repeat: bool) {
    let window = app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .iter(app.world())
        .next()
        .unwrap_or(Entity::PLACEHOLDER);
    frame_from_window(app, codes, repeat, window);
}
fn frame_from_window(app: &mut App, codes: &[KeyCode], repeat: bool, window: Entity) {
    *app.world_mut().resource_mut::<ButtonInput<KeyCode>>() = keys(codes);
    let mut messages = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
    messages.clear();
    for &code in codes {
        messages.write(KeyboardInput {
            key_code: code,
            logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
            state: ButtonState::Pressed,
            text: None,
            repeat,
            window,
        });
    }
    app.update();
}

#[test]
fn only_primary_window_can_confirm_a_load() {
    let mut app = input_app();
    app.world_mut().spawn((Window::default(), PrimaryWindow));
    let other = app.world_mut().spawn(Window::default()).id();
    frame(&mut app, &[KeyCode::KeyL], false);
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::ArrowDown], false);
    frame_from_window(&mut app, &[KeyCode::Enter], false, other);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::NumpadEnter], false);
    assert_eq!(
        app.world().resource::<MenuState>().pending,
        Some(Action::ConfirmLoad)
    );
}

#[test]
fn left_stick_navigates_without_dpad_and_rearms_only_after_neutral() {
    use bevy::input::gamepad::GamepadAxis;
    let mut app = input_app();
    let pad = app.world_mut().spawn(Gamepad::default()).id();
    frame(&mut app, &[KeyCode::Escape], false);
    let stick = |app: &mut App, y| {
        app.world_mut()
            .get_mut::<Gamepad>(pad)
            .unwrap()
            .analog_mut()
            .set(GamepadAxis::LeftStickY, y);
        frame(app, &[], false);
        app.world().resource::<MenuState>().selected
    };
    assert_eq!(stick(&mut app, 0.), 0);
    assert_eq!(stick(&mut app, -1.), 1);
    assert_eq!(stick(&mut app, -0.5), 1);
    assert_eq!(stick(&mut app, -1.), 1);
    assert_eq!(stick(&mut app, 0.), 1);
    assert_eq!(stick(&mut app, 1.), 0);
}

#[test]
fn unfocused_window_blocks_world_and_menu_then_accepts_fresh_input() {
    let mut app = input_app();
    let window = app
        .world_mut()
        .spawn((Window::default(), PrimaryWindow))
        .id();
    app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
    frame(&mut app, &[KeyCode::KeyL, KeyCode::Digit4], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 0);
    app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);
    frame(&mut app, &[KeyCode::KeyL], false);
    assert_eq!(
        app.world().resource::<MenuState>().screen,
        Screen::ConfirmLoad
    );
}

#[test]
fn actual_input_blocks_opening_and_dismissal_frames_and_requires_raw_fresh_enter() {
    let mut app = input_app();
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);
    app.world_mut()
        .resource_mut::<Fvr05ProductionUxStateResource>()
        .pending_food_move = Some(WorldEntityId(9));
    frame(&mut app, &[KeyCode::KeyL, KeyCode::Enter], false);
    assert_eq!(
        app.world().resource::<MenuState>().screen,
        Screen::ConfirmLoad
    );
    assert!(
        app.world()
            .resource::<Fvr05ProductionUxStateResource>()
            .settings
            .paused
    );
    assert!(app
        .world()
        .resource::<Fvr05ProductionUxStateResource>()
        .pending_food_move
        .is_none());
    frame(&mut app, &[KeyCode::Enter], true);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::ArrowDown], false);
    frame(&mut app, &[KeyCode::Enter], true);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[KeyCode::Enter], false);
    assert_eq!(
        app.world().resource::<MenuState>().pending,
        Some(Action::ConfirmLoad)
    );
    frame(&mut app, &[KeyCode::Escape, KeyCode::Enter], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);
    frame(&mut app, &[], false); // Normal world input resumes after complete release.
    assert_eq!(app.world().resource::<ReaderRuns>().0, 2);
}

// UI-only resource metadata; this does not construct or select a GPU runtime.
pub(super) fn ux() -> Fvr05ProductionUxStateResource {
    let profile = ProductionFrontendProfileId::MinimumSettings30x30;
    Fvr05ProductionUxStateResource{
        settings:Fvr05ProductionUxSettings{
            schema:"alife.fvr05.production_ux.v1".into(),schema_version:1,
            selected_profile:profile,preferred_profile_for_next_launch:profile,
            active_inspector_tab:Fvr05ProductionInspectorTab::Creature,enabled_overlays:vec![],
            camera_mode:"orbit".into(),paused:false,run_mode:None,simulation_speed:1.0,
            follow_selection:false,show_menu:false,show_settings:false,show_overlays:false,
            pause_on_focus_loss:true,
            preferences: Default::default(),selected_stable_id:None,source_save_path:String::new(),
            runtime_save_path:String::new(),created_world_save_path:String::new(),
            asset_manifest_path:String::new(),backend_descriptor:"UI-only fixture".into(),
            validation_receipt:String::new()},
        animation_speed:0.0,debug_mode:false,show_help:false,ui_settings_path:PathBuf::new(),
        source_save_path:PathBuf::new(),asset_root:PathBuf::new(),profile_id:profile,
        profile_budget:profile.budget(),population:0,resolution:(1280,720),
        save_metadata:ProductionSaveMetadata{
            save_id:"UI-only fixture".into(),deterministic_seed:21,selected_profile:profile.label().into(),
            profile_budget_version:1,save_schema:String::new(),save_schema_version:1,
            config_schema:String::new(),config_schema_version:1,object_count:0,creature_count:0,
            asset_count:0,voxel_backend_schema:None,voxel_visible_chunk_signatures:0,
            voxel_materialized_chunks:0,voxel_resource_hazard_refs:0,voxel_stable_selection_refs:0,
            voxel_dirty_region_count:0,gpu_runtime_schema:None,
            gpu_runtime_selected_backend:"Unavailable".into(),
            gpu_runtime_unavailable_reason:Some("CPU UI fixture".into()),
            gpu_runtime_no_active_bulk_readback:true,gpu_runtime_compact_action_readback_bytes:0,
            gpu_runtime_checkpoint_label:String::new()},
        selected_backend:"Unavailable".into(),adapter_name:String::new(),backend_api:String::new(),
        graphics_backend:String::new(),unavailable_reason:"CPU UI fixture".into(),
        renderer_profile:String::new(),state_trace:String::new(),
        gpu_runtime_state:serde_json::from_value(json!({
            "schema":"UI-only fixture","schema_version":1,"requested_backend_mode":"GpuAuthoritative",
            "selected_backend_mode":"Unavailable","adapter_identity":{"adapter_name":null,
                "backend_api":null,"adapter_type":null,"driver":null,"driver_info":null},
            "validation_profile":"UI-only fixture","brain_residency_slots":{"hot_slots":0,
                "warm_slots":0,"cold_slots":0},"class_bucket_allocations":[],
            "active_profile_caps":{"target_fps":0,"target_frame_ms":0.0,"renderer_reserve_ms":0.0,
                "gpu_neural_budget_ms":0.0,"neural_heap_mb":0,"staging_readback_budget_kib":0,
                "chunk_activation_radius":0,"active_chunk_cap":0,"vfx_budget":"none",
                "adaptive_throttling_order":[]},
            "shader_abi_versions":{"shader_manifest":[],"abi_manifest":[]},
            "authority":{"authoritative":false,"failure_stops_learned_actions":true,"finite_rejections":0},
            "last_safe_checkpoint":{"save_id":"UI-only fixture","world_tick":0,
                "sealed_patch_boundary":true,"checkpoint_label":"UI-only fixture"},
            "unavailable_reason":"CPU UI fixture","selected_scale_profile":"UI-only fixture",
            "compact_action_readback_bytes_per_creature":0,"no_active_bulk_readback":true})).unwrap(),
        last_action:String::new(),last_error:None,pending_food_move:None,
        #[cfg(feature="gpu-runtime")] last_manual_checkpoint_status:None,
    }
}

pub(super) mod accessible_input {
    use super::*;

    use bevy::a11y::ActionRequest;

    fn app() -> App {
        let mut app = input_app();
        app.add_plugins(bevy::app::TaskPoolPlugin::default())
            .init_resource::<sanctuary::Shelf>();
        app.init_resource::<Messages<ActionRequest>>().add_systems(
            Update,
            (
                status_hud::collect_input.before(ready_input),
                (sync_ui, adapt_layout).chain().after(ready_input),
            ),
        );
        status_hud::spawn(app.world_mut());
        if let Some(entry) = app
            .world_mut()
            .query::<(Entity, &Control)>()
            .iter(app.world())
            .find_map(|(entity, action)| (*action == Control::Menu).then_some(entity))
        {
            app.world_mut()
                .entity_mut(entry)
                .insert(InheritedVisibility::VISIBLE);
        }
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        frame(&mut app, &[], false);
        app
    }
    fn button(world: &mut World, screen: Screen, action: Action) -> Entity {
        if screen == Screen::Closed && action == Action::Open {
            return world
                .query::<(Entity, &Control)>()
                .iter(world)
                .find_map(|(entity, action)| (*action == Control::Menu).then_some(entity))
                .unwrap();
        }
        world
            .query::<(Entity, &MenuButton)>()
            .iter(world)
            .find_map(|(entity, button)| {
                (button.screen == screen && button.action == action).then_some(entity)
            })
            .unwrap()
    }
    #[test]
    fn accessible_cancel_wins_in_both_orders_and_ignores_stale_targets() {
        for reverse in [false, true] {
            let mut app = app();
            frame(&mut app, &[KeyCode::KeyL], false);
            frame(&mut app, &[], false);
            let mut targets = [Action::ConfirmLoad, Action::CancelLoad]
                .map(|action| button(app.world_mut(), Screen::ConfirmLoad, action).to_bits());
            if reverse {
                targets.reverse();
            }
            for target in [targets[0], u64::MAX, targets[1]] {
                app.world_mut()
                    .resource_mut::<Messages<ActionRequest>>()
                    .write(ActionRequest(accesskit::ActionRequest {
                        action: accesskit::Action::Click,
                        target: accesskit::NodeId(target),
                        data: None,
                    }));
            }
            frame(&mut app, &[], false);
            assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
            assert_eq!(app.world().resource::<MenuState>().pending, None);
        }
    }
    fn install_cpu_ui(app: &mut App) {
        app.add_plugins((
            bevy::asset::AssetPlugin::default(),
            bevy::text::TextPlugin,
            bevy::ui::UiPlugin,
        ))
        .init_resource::<Assets<bevy::image::TextureAtlasLayout>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<bevy::input::touch::Touches>()
        .init_resource::<bevy::picking::hover::HoverMap>()
        .init_resource::<bevy::picking::events::PointerState>()
        .init_resource::<Messages<bevy::picking::pointer::PointerInput>>()
        .init_resource::<Messages<bevy::picking::backend::PointerHits>>();
    }

    pub(in super::super) fn cpu_ui_app() -> App {
        let mut app = app();
        install_cpu_ui(&mut app);
        app.world_mut().spawn((
            Camera2d,
            Camera {
                computed: bevy::camera::ComputedCameraValues {
                    target_info: Some(bevy::camera::RenderTargetInfo {
                        physical_size: UVec2::new(1280, 720),
                        scale_factor: 1.0,
                    }),
                    ..default()
                },
                viewport: Some(bevy::camera::Viewport {
                    physical_size: UVec2::new(1280, 720),
                    ..default()
                }),
                ..default()
            },
            bevy::camera::RenderTarget::default(),
        ));
        // Renderer-free fixture: supply ancestor visibility and hierarchy stack;
        // geometry, cursor conversion and Interaction use actual Bevy systems.
        fn stack(world: &mut World) {
            fn walk(world: &World, entity: Entity, shown: bool, nodes: &mut Vec<(Entity, bool)>) {
                let shown = shown
                    && world
                        .get::<Node>(entity)
                        .is_none_or(|node| node.display != Display::None);
                nodes.push((entity, shown));
                if let Some(children) = world.get::<Children>(entity) {
                    for child in children.iter() {
                        walk(world, child, shown, nodes);
                    }
                }
            }
            let roots = world
                .query_filtered::<Entity, Or<(With<MenuRoot>, With<Control>)>>()
                .iter(world)
                .collect::<Vec<_>>();
            let mut nodes = vec![];
            for root in roots {
                walk(world, root, true, &mut nodes);
            }
            for &(entity, shown) in &nodes {
                world.entity_mut(entity).insert(if shown {
                    bevy::camera::visibility::InheritedVisibility::VISIBLE
                } else {
                    bevy::camera::visibility::InheritedVisibility::HIDDEN
                });
            }
            world.insert_resource(bevy::ui::UiStack {
                partition: std::iter::once(0..nodes.len()).collect(),
                uinodes: nodes.into_iter().map(|(entity, _)| entity).collect(),
            });
        }
        app.add_systems(
            Update,
            (stack, bevy::ui::ui_focus_system)
                .chain()
                .before(ready_input),
        );
        frame(&mut app, &[], false);
        frame(&mut app, &[], false);
        app
    }

    #[test]
    fn pointer_reaches_each_static_menu_button_at_its_rendered_center() {
        let mut app = cpu_ui_app();
        // Isolate navigation from asynchronous catalog availability. Stop
        // at dispatch so Save, Continue and Quit have no external effects.
        app.world_mut().remove_resource::<sanctuary::Shelf>();
        app.init_resource::<island_map::Atlas>();
        for (screen, rows) in [
            (Screen::Main, MAIN.as_slice()),
            (Screen::Speed, SPEED.as_slice()),
            (Screen::Photos, PHOTOS.as_slice()),
            (Screen::Garden, GARDEN.as_slice()),
            (Screen::Map, MAP.as_slice()),
            (Screen::ConfirmLoad, CONFIRM_LOAD.as_slice()),
            (Screen::QuitFailed, QUIT_FAILED.as_slice()),
        ] {
            for (index, &(action, label)) in rows.iter().enumerate() {
                let mut menu = MenuState::default();
                menu.open(false);
                if screen == Screen::ConfirmLoad {
                    assert!(menu.request_load(true, LoadAvailability::Ready));
                } else {
                    menu.screen = screen;
                }
                if screen == Screen::Map {
                    menu.selected = (index + 1) % rows.len();
                }
                app.insert_resource(menu);
                app.world_mut()
                    .resource_mut::<ButtonInput<MouseButton>>()
                    .clear();
                frame(&mut app, &[], false);
                frame(&mut app, &[], false);
                let world = app.world_mut();
                let entity = button(world, screen, action);
                let center = world
                    .get::<bevy::ui::UiGlobalTransform>(entity)
                    .unwrap()
                    .translation;
                world
                    .query_filtered::<&mut Window, With<PrimaryWindow>>()
                    .single_mut(world)
                    .unwrap()
                    .set_cursor_position(Some(center));
                frame(&mut app, &[], false);
                assert_eq!(
                    app.world().get::<Interaction>(entity),
                    Some(&Interaction::Hovered),
                    "{label}"
                );
                app.world_mut()
                    .resource_mut::<ButtonInput<MouseButton>>()
                    .press(MouseButton::Left);
                frame(&mut app, &[], false);
                assert_eq!(
                    app.world().get::<Interaction>(entity),
                    Some(&Interaction::Pressed),
                    "{label}"
                );
                let menu = app.world().resource::<MenuState>();
                let target = match action {
                    Action::Play => Screen::Closed,
                    Action::Worlds => Screen::Worlds,
                    Action::NewWorld => Screen::NewWorld,
                    Action::Load => Screen::ConfirmLoad,
                    Action::Speed => Screen::Speed,
                    Action::Settings => Screen::Settings,
                    Action::Photos => Screen::Photos,
                    Action::Garden => Screen::Garden,
                    Action::Back if screen == Screen::Map => Screen::Closed,
                    Action::Back | Action::CancelLoad => Screen::Main,
                    Action::MapFilter(_) => {
                        assert_eq!(menu.selected, index, "{label}");
                        screen
                    }
                    Action::Older | Action::Newer | Action::Expose => {
                        assert_eq!(menu.plate_action, Some(action), "{label}");
                        screen
                    }
                    // No live beds in this fixture. A destination which does
                    // not exist must leave the player on the garden page.
                    Action::NextBed | Action::PreviousBed | Action::VisitBed | Action::FindSoil => {
                        screen
                    }
                    Action::DiscardAndQuit => {
                        assert!(!app.world().resource::<Messages<AppExit>>().is_empty());
                        screen
                    }
                    _ => {
                        assert_eq!(menu.pending, Some(action), "{label}");
                        screen
                    }
                };
                assert_eq!(menu.screen, target, "{label}");
                let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
                mouse.clear();
                mouse.release(MouseButton::Left);
                frame(&mut app, &[], false);
            }
        }
    }

    #[test]
    fn actual_ui_focus_keeps_pointer_menu_open_and_save_functional() {
        let mut app = cpu_ui_app();
        for (screen, action) in [(Screen::Closed, Action::Open), (Screen::Main, Action::Save)] {
            let entity = button(app.world_mut(), screen, action);
            let point = app
                .world()
                .get::<bevy::ui::UiGlobalTransform>(entity)
                .unwrap()
                .translation;
            assert!(app.world().get::<ComputedNode>(entity).unwrap().size.x > 0.0);
            app.world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(app.world_mut())
                .unwrap()
                .set_cursor_position(Some(point));
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .reset_all();
            frame(&mut app, &[], false);
            assert_eq!(
                app.world().get::<Interaction>(entity),
                Some(&Interaction::Hovered)
            );
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            frame(&mut app, &[], false);
            assert_eq!(
                app.world().get::<Interaction>(entity),
                Some(&Interaction::Pressed)
            );
            assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
            if action == Action::Save {
                assert_eq!(
                    app.world_mut().resource_mut::<MenuState>().pending.take(),
                    Some(Action::Save)
                );
                frame(&mut app, &[], false);
                assert_eq!(app.world().resource::<MenuState>().pending, None);
            }
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            frame(&mut app, &[], false);
        }
    }

    #[test]
    fn f5_exposes_without_modal_lock_and_confirm_arms_without_wiggle() {
        let mut state = MenuState::default();
        let outcome = key_frame(&mut state, &[KeyCode::F5]);
        assert!(!outcome.opening);
        assert_eq!(state.screen, Screen::Closed);
        assert_eq!(state.plate_action, Some(Action::Expose));
        assert!(!state.captured);

        // ConfirmLoad arms pointer confirmation while cursor rests stationary on Confirm button.
        let mut load_state = prompt(Screen::Closed, false);
        release(&mut load_state);
        load_state.input(
            &keys(&[]),
            false,
            false,
            false,
            Some(Vec2::new(100.0, 100.0)),
            true,
            &[],
            false,
            false,
            LoadAvailability::Ready,
        );
        assert!(load_state.pointer_confirm_armed);

        let shelf = sanctuary::Shelf::default();
        assert!(!shelf.available(Action::Continue));

        let mut app = app();
        app.world_mut().resource_mut::<MenuState>().open(false);
        app.world_mut().resource_mut::<MenuState>().release_gate = false;
        let load_btn = button(app.world_mut(), Screen::Main, Action::Load);
        let expected_index = MAIN.iter().position(|(a, _)| *a == Action::Load).unwrap();
        app.world_mut()
            .resource_mut::<Messages<ActionRequest>>()
            .write(ActionRequest(accesskit::ActionRequest {
                action: accesskit::Action::Focus,
                target: accesskit::NodeId(load_btn.to_bits()),
                data: None,
            }));
        frame(&mut app, &[], false);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        assert_eq!(app.world().resource::<MenuState>().selected, expected_index);
    }
}
