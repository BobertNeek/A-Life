//! Native CPU tests of production menu modal/input/load/quit transitions.
use super::*;
use crate::production_voxel_renderer::care_dock::tests::ux;
use bevy::ecs::message::Messages;
use bevy::input::keyboard::Key;

fn keys(codes: &[KeyCode]) -> ButtonInput<KeyCode> {
    let mut k = ButtonInput::default();
    for &c in codes {
        k.press(c);
    }
    k
}
fn key_frame(state: &mut MenuState, codes: &[KeyCode]) -> InputOutcome {
    let enter = codes.iter().any(|c| matches!(c, KeyCode::Enter | KeyCode::NumpadEnter));
    state.input(&keys(codes), false, false, enter, None, false, &[], false, false, LoadAvailability::Ready)
}
fn release(state: &mut MenuState) {
    key_frame(state, &[]);
}
fn prompt(origin: Screen, paused: bool) -> MenuState {
    let mut s = MenuState::default();
    if origin != Screen::Closed {
        s.open(paused);
        s.screen = origin;
    }
    assert!(s.request_load(paused, LoadAvailability::Ready));
    s
}

#[derive(Resource, Default)]
struct ReaderRuns(usize);
fn ready_input(world: &mut World) {
    handle_input_with_availability(world, LoadAvailability::Ready);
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
            &alife_world::HeadlessScenarioBuilder::new(21).build().unwrap(),
        )
        .unwrap(),
    );
    spawn_ui(app.world_mut());
    app.add_systems(Update, (ready_input, (|mut r: ResMut<ReaderRuns>| r.0 += 1).run_if(world_input_allowed)).chain());
    app
}

fn frame(app: &mut App, codes: &[KeyCode], repeat: bool) {
    let window = app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .iter(app.world())
        .next()
        .unwrap_or(Entity::PLACEHOLDER);
    *app.world_mut().resource_mut::<ButtonInput<KeyCode>>() = keys(codes);
    let mut msgs = app.world_mut().resource_mut::<Messages<KeyboardInput>>();
    msgs.clear();
    for &key_code in codes {
        msgs.write(KeyboardInput {
            key_code,
            logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
            state: ButtonState::Pressed,
            text: None,
            repeat,
            window,
        });
    }
    app.update();
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn native_close_allows_staying_while_a_save_is_pending_without_queuing_more_work() {
    for cancel in [KeyCode::Escape, KeyCode::Enter] {
        let mut state = MenuState::default();
        state.open(false);
        state.wait_for_quit(PathBuf::from("checkpoint.json"), alife_core::Tick(5));
        assert!(state.busy());
        assert_eq!(state.rows(), &QUIT_SAVING);
        assert!(!state.menu_input_blocked());
        // An Enter press which opened this screen cannot also cancel the exit.
        key_frame(&mut state, &[KeyCode::Enter]);
        assert!(state.quit.is_some());
        release(&mut state);
        for shortcut in [KeyCode::F5, KeyCode::F9] {
            let out = key_frame(&mut state, &[shortcut]);
            assert!(!out.discard_and_quit);
            assert_eq!(state.screen, Screen::QuitSaving);
            assert!(state.quit.is_some() && state.pending.is_none());
            release(&mut state);
        }
        let out = key_frame(&mut state, &[cancel]);
        assert!(!out.discard_and_quit && out.resume.is_none());
        assert_eq!(state.screen, Screen::Main);
        assert!(state.quit.is_none() && state.pending.is_none());
        assert!(state.release_gate && state.captured);
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn native_close_pauses_the_primary_window_and_retries_safely_even_without_focus() {
    use bevy::window::{ClosingWindow, WindowCloseRequested};
    let mut app = input_app();
    app.add_plugins(crate::bevy_shell::production_window_plugin(Window { focused: false, ..default() }))
        .add_systems(PreUpdate, native_close::collect_requests);
    let window = app.world_mut().query_filtered::<Entity, With<PrimaryWindow>>().single(app.world()).unwrap();
    let auxiliary = app.world_mut().spawn(Window::default()).id();
    app.world_mut().write_message(WindowCloseRequested { window: auxiliary });
    frame(&mut app, &[], false);
    assert!(app.world().get::<ClosingWindow>(auxiliary).is_some());
    assert_eq!(app.world().resource::<MenuState>().pending, None);

    for _ in 0..2 {
        app.world_mut().write_message(WindowCloseRequested { window });
    }
    frame(&mut app, &[], false);
    assert!(app.world().get_entity(auxiliary).is_err());
    assert!(app.world().get::<ClosingWindow>(window).is_none());
    assert!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused);
    assert_eq!(app.world_mut().resource_mut::<MenuState>().pending.take(), Some(Action::Quit));
    let mut ui = ux();
    begin_quit(&mut app.world_mut().resource_mut::<MenuState>(), &mut ui, None);
    frame(&mut app, &[KeyCode::Enter], true);
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.screen, Screen::QuitFailed);
    assert_eq!(state.rows()[state.selected].0, Action::Back);
    assert!(state.pending.is_none());
    assert!(app.should_exit().is_none());
    app.world_mut().write_message(WindowCloseRequested { window });
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<MenuState>().pending, Some(Action::Quit));
    assert!(app.world().get::<Window>(window).is_some());
    assert!(app.should_exit().is_none());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn native_close_waits_for_load_and_never_confirms_a_destructive_prompt() {
    let mut state = prompt(Screen::Main, false);
    release(&mut state);
    assert!(state.queue_confirmed_load(LoadAvailability::Ready));
    state.native_close_requested = true;
    key_frame(&mut state, &[]);
    assert!(state.native_close_requested);
    assert_ne!(state.pending, Some(Action::Quit));
    state.finish_load();
    assert!(key_frame(&mut state, &[]).opening);
    assert_eq!(state.pending.take(), Some(Action::Quit));
    assert!(!state.native_close_requested);
    state.quit_failed("storage unavailable");
    state.selected = 2;
    state.native_close_requested = true;
    let outcome = key_frame(&mut state, &[KeyCode::Enter]);
    assert!(!outcome.discard_and_quit);
    assert_eq!(state.pending, Some(Action::Quit));
}

#[test]
fn destructive_prompts_default_to_cancel_and_require_fresh_consent() {
    // QuitFailed defaults to staying, requires arrow up + fresh Enter to discard
    let mut state = MenuState::default();
    state.open(true);
    state.quit_failed("test failure");
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowUp]);
    assert!(key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);

    // ConfirmLoad rejects held pointer and Escape cancels back to origin with owned pause
    for origin in [Screen::Closed, Screen::Main, Screen::Speed] {
        let mut s = prompt(origin, false);
        let out = key_frame(&mut s, &[KeyCode::Escape]);
        assert_eq!(s.screen, origin);
        assert_eq!(out.resume, (origin == Screen::Closed).then_some(true));
        assert_eq!(s.load_phase, LoadPhase::Idle);
    }

    // Same-frame navigation + Enter never triggers destructive action
    let mut s = prompt(Screen::Closed, false);
    release(&mut s);
    let _ = key_frame(&mut s, &[KeyCode::ArrowDown, KeyCode::Enter]);
    assert_eq!(s.pending, None);
    assert_eq!(s.rows()[s.selected].0, Action::ConfirmLoad);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn load_queue_and_application_are_one_shot_and_fail_closed_when_unavailable() {
    let mut state = prompt(Screen::Closed, false);
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready)); // release gate
    release(&mut state);
    assert!(!state.queue_confirmed_load(LoadAvailability::Busy));
    release(&mut state);
    assert!(state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(state.begin_load_application(true));
    assert!(state.busy());
    state.finish_load();
    assert_eq!(state.screen, Screen::Main);
    assert_eq!(state.load_phase, LoadPhase::Idle);

    // No runtime: queued request is consumed without mutating world
    let mut world = World::new();
    let old = world.spawn(Name::new("unsaved world")).id();
    let mut s = prompt(Screen::Closed, false);
    release(&mut s);
    assert!(s.queue_confirmed_load(LoadAvailability::Ready));
    world.insert_resource(s);
    let mut req = ProductionRuntimeLoadRequest::default();
    assert!(req.queue());
    world.insert_resource(req);
    apply_production_runtime_load(&mut world);
    assert!(world.get::<Name>(old).is_some());
    assert!(!world.resource_mut::<ProductionRuntimeLoadRequest>().take());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn between_ticks_shortcuts_fire_once_and_respect_window_focus() {
    use crate::bevy_shell::ProductionGpuBrainTickScheduleResource as Schedule;
    use crate::production_voxel_renderer::try_hud_input_between_ticks;
    use crate::ProductionRunMode::{FourX, OneX, TwoX};
    let mut app = input_app();
    let w = app.world_mut();
    w.init_resource::<HudInput>();
    w.insert_resource(Schedule::new(0));
    let window = w.spawn((Window::default(), PrimaryWindow)).id();
    *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Digit4]);
    assert!(try_hud_input_between_ticks(w));
    assert_eq!(w.resource::<Schedule>().run_mode(), FourX);

    w.get_mut::<Window>(window).unwrap().focused = false;
    *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Digit2]);
    assert!(!try_hud_input_between_ticks(w));
    assert_eq!(w.resource::<Schedule>().run_mode(), FourX);

    w.get_mut::<Window>(window).unwrap().focused = true;
    *w.resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Digit2]);
    assert!(try_hud_input_between_ticks(w));
    assert_eq!(w.resource::<Schedule>().run_mode(), TwoX);
    let _ = OneX;
}

#[test]
fn input_blocks_unfocused_window_opening_and_repeat_enter() {
    let mut app = input_app();
    let window = app.world_mut().spawn((Window::default(), PrimaryWindow)).id();
    app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
    frame(&mut app, &[KeyCode::KeyL], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 0);

    app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 1);

    frame(&mut app, &[KeyCode::KeyL, KeyCode::Enter], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmLoad);
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::ArrowDown], false);
    frame(&mut app, &[KeyCode::Enter], true); // OS repeat ignored
    assert_eq!(app.world().resource::<MenuState>().pending, None);
    frame(&mut app, &[KeyCode::Enter], false);
    assert_eq!(app.world().resource::<MenuState>().pending, Some(Action::ConfirmLoad));
    frame(&mut app, &[KeyCode::Escape], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<ReaderRuns>().0, 2);
}

#[test]
fn accessible_cancel_wins_over_confirm_and_f5_exposes_without_locking() {
    let mut state = MenuState::default();
    let out = key_frame(&mut state, &[KeyCode::F5]);
    assert!(
        !out.opening && state.screen == Screen::Closed && state.plate_action == Some(Action::Expose) && !state.captured
    );

    let mut app = input_app();
    app.init_resource::<Messages<ActionRequest>>();
    app.world_mut().spawn((Window::default(), PrimaryWindow));
    frame(&mut app, &[KeyCode::KeyL], false);
    frame(&mut app, &[], false);
    let find_btn = |w: &mut World, act: Action| {
        w.query::<(Entity, &MenuButton)>()
            .iter(w)
            .find_map(|(e, b)| (b.screen == Screen::ConfirmLoad && b.action == act).then_some(e.to_bits()))
            .unwrap()
    };
    let confirm = find_btn(app.world_mut(), Action::ConfirmLoad);
    let cancel = find_btn(app.world_mut(), Action::CancelLoad);
    for t in [confirm, u64::MAX, cancel] {
        app.world_mut().resource_mut::<Messages<ActionRequest>>().write(ActionRequest(accesskit::ActionRequest {
            action: accesskit::Action::Click,
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(t),
            data: None,
        }));
    }
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert_eq!(app.world().resource::<MenuState>().pending, None);
}
