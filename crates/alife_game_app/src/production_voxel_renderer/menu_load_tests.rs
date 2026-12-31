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

pub(super) fn input_fixture() -> App {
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
    app
}

pub(super) fn input_app() -> App {
    let mut app = input_fixture();
    app.add_systems(Update, (ready_input, (|mut r: ResMut<ReaderRuns>| r.0 += 1).run_if(world_input_allowed)).chain());
    app
}

#[test]
fn quit_failure_explains_the_next_step_inside_the_dialog_and_keeps_the_loss_warning() {
    let mut app = input_fixture();
    app.add_systems(Update, adapt_layout);
    let code = if cfg!(windows) { 112 } else { 28 };
    let full = format!("GPU runtime error: io error: {}", std::io::Error::from_raw_os_error(code));
    let source = std::io::Error::from_raw_os_error(code);
    let refused = format!("Disk full. The previous save is unchanged. Free space and retry saving. ({source})");
    for (why, prompt) in [
        (full.as_str(), "Free disk space"),
        (refused.as_str(), "Free disk space"),
        (
            "invalid production voxel frontend launch: Another session is saving this profile. Retry Save.",
            "Save file busy",
        ),
        ("The save lock is busy. The previous save is unchanged.", "Save file busy"),
        ("Unexpected fault in disk full.island", "Couldn’t save your world"),
    ] {
        app.world_mut().resource_scope(|world, mut state: Mut<MenuState>| {
            let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
            state.quit_failed(&mut ux, QuitPersistence::Idle, why.to_owned());
        });
        app.update();
        let world = app.world_mut();
        let (panel, accessible) = world
            .query::<(Entity, &MenuPanel, &AccessibilityNode)>()
            .iter(world)
            .find_map(|(e, s, n)| (s.0 == Screen::QuitFailed).then(|| (e, n.label().unwrap().to_owned())))
            .unwrap();
        assert!(accessible.starts_with(prompt) && accessible.contains("Quitting"), "{accessible}");
        assert!(world.query::<(&ChildOf, &Text)>().iter(world).any(|(p, t)| p.parent() == panel && t.0 == accessible));
        assert_eq!(world.resource::<MenuState>().rows(), &QUIT_FAILED);
        assert!(app.should_exit().is_none());
    }
    app.world_mut().resource_scope(|world, mut state: Mut<MenuState>| {
        state.quit_failed(&mut world.resource_mut(), QuitPersistence::Stopped, full);
    });
    app.update();
    assert_eq!(app.world().resource::<MenuState>().rows(), &QUIT_STOPPED);
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn confirmed_startup_load_releases_input_and_respects_pause() {
    for (paused, external) in [(false, false), (true, false), (false, true)] {
        let mut app = input_fixture();
        let world = app.world_mut();
        let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
        schedule.pause_for_menu();
        world.insert_resource(schedule);
        let mut state = world.resource_mut::<MenuState>();
        state.open(paused);
        if external {
            state.note_external_pause();
        }
        finish_cold_load(world);
        let state = world.resource::<MenuState>();
        assert_eq!(state.screen, Screen::Closed);
        assert!(state.captured && state.release_gate && state.pending.is_none());
        assert_eq!(world.resource::<ProductionGpuBrainTickScheduleResource>().is_paused(), paused || external);
        assert_eq!(world.resource::<Fvr05ProductionUxStateResource>().settings.paused, paused || external);
    }
}

pub(super) fn frame(app: &mut App, codes: &[KeyCode], repeat: bool) {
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
mod quit_with_composer {
    use super::*;
    use crate::production_conversation_lineage_ui as speech;
    use bevy::{input_focus::InputFocus, window::WindowCloseRequested};

    fn button(world: &mut World, screen: Screen, action: Action) -> Entity {
        world
            .query::<(Entity, &MenuButton)>()
            .iter(world)
            .find_map(|(e, b)| (b.screen == screen && b.action == action).then_some(e))
            .unwrap()
    }

    fn check_draft(world: &mut World, suspended: bool) {
        let state = world.resource::<speech::ProductionConversationLineageUiState>();
        assert!(state.captures_menu_input());
        assert_eq!(speech::speech_entry_text(state), "hello|");
        let (node, a) = world
            .query_filtered::<(&Node, &AccessibilityNode), With<speech::ProductionSpeechComposerBounds>>()
            .single(world)
            .unwrap();
        assert_eq!(node.display == Display::None, suspended);
        assert_eq!(a.is_hidden(), suspended);
        assert_eq!(world.resource::<ReaderRuns>().0, 0);
    }

    // Exercise the real PreUpdate close collector, speech collector, menu input
    // and focus systems. Only the GPU submission and worker outcome are synthetic.
    fn close_while_typing(paused: bool) -> (App, Entity, Entity) {
        let mut app = input_app();
        app.add_plugins(crate::bevy_shell::production_window_plugin(Window { focused: true, ..default() }))
            .init_resource::<Messages<ActionRequest>>()
            .init_resource::<speech::ProductionConversationLineageUiState>()
            .add_systems(PreUpdate, native_close::collect_requests)
            .add_systems(Update, speech::collect_speech_input_for_test.before(ready_input))
            .add_systems(Update, (sync_ui, sync_menu_focus, speech::adapt_speech_composer).chain().after(ready_input));
        let world = app.world_mut();
        world.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = paused;
        world.resource_mut::<speech::ProductionConversationLineageUiState>().prepare_typed_speech_fixture("hello");
        speech::spawn_speech_entry(world);
        let entry = world.query_filtered::<Entity, With<speech::ProductionSpeechEntryPanel>>().single(world).unwrap();
        let window = world.query_filtered::<Entity, With<PrimaryWindow>>().single(world).unwrap();
        frame(&mut app, &[], false);
        assert_eq!(app.world().resource::<InputFocus>().get(), Some(entry));
        app.world_mut().write_message(WindowCloseRequested { window });
        app.world_mut().write_message(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::SetValue,
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(entry.to_bits()),
            data: Some(accesskit::ActionData::Value("stray edit".into())),
        }));
        frame(&mut app, &[KeyCode::Enter, KeyCode::Escape], false);
        check_draft(app.world_mut(), true);
        let mut state = app.world_mut().resource_mut::<MenuState>();
        assert_eq!(state.screen, Screen::ConfirmQuit);
        assert!(state.pending.is_none());
        release(&mut state);
        state.accessible_action = Some(Action::Quit);
        key_frame(&mut state, &[]);
        assert_eq!(state.pending.take(), Some(Action::Quit));
        state.wait_for_quit("checkpoint.json".into(), alife_core::Tick(7));
        (app, window, entry)
    }

    #[test]
    fn slow_quit_can_be_cancelled_back_to_the_draft_with_the_original_pause() {
        for (paused, cancel) in [(false, KeyCode::Escape), (true, KeyCode::Enter)] {
            let (mut app, window, entry) = close_while_typing(paused);
            app.world_mut().write_message(WindowCloseRequested { window });
            frame(&mut app, &[cancel], true);
            assert!(app.world().resource::<MenuState>().quit.is_some());
            frame(&mut app, &[], false);
            let stay = button(app.world_mut(), Screen::QuitSaving, Action::Back);
            assert_eq!(app.world().resource::<InputFocus>().get(), Some(stay));
            assert!(!app.world().get::<AccessibilityNode>(stay).unwrap().is_disabled());
            check_draft(app.world_mut(), true);
            frame(&mut app, &[cancel], false);
            let state = app.world().resource::<MenuState>();
            assert_eq!(state.screen, Screen::Closed);
            assert!(state.quit.is_none() && state.pending.is_none() && captures_input_state(state));
            assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused, paused);
            assert_eq!(app.world().resource::<InputFocus>().get(), Some(entry));
            frame(&mut app, &[cancel], true);
            assert!(captures_input_state(app.world().resource::<MenuState>()));
            frame(&mut app, &[], false);
            assert!(!captures_input_state(app.world().resource::<MenuState>()));
            check_draft(app.world_mut(), false);
            assert!(app.should_exit().is_none());
        }
    }

    #[test]
    fn recoverable_error_allows_accessible_retry_and_stay_without_sending_speech() {
        let (mut app, _, entry) = close_while_typing(false);
        for action in [Action::Quit, Action::Back] {
            app.world_mut().resource_scope(|world, mut state: Mut<MenuState>| {
                let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
                state.quit_failed(&mut ux, QuitPersistence::Idle, "settings write failed".into());
            });
            frame(&mut app, &[], false);
            check_draft(app.world_mut(), true);
            let target = button(app.world_mut(), Screen::QuitFailed, action);
            app.world_mut().write_message(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Click,
                target_tree: accesskit::TreeId::ROOT,
                target_node: accesskit::NodeId(target.to_bits()),
                data: None,
            }));
            frame(&mut app, &[], false);
            let mut state = app.world_mut().resource_mut::<MenuState>();
            assert_eq!(state.pending.take(), (action == Action::Quit).then_some(Action::Quit));
        }
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
        assert_eq!(app.world().resource::<InputFocus>().get(), Some(entry));
        check_draft(app.world_mut(), false);
        assert!(app.should_exit().is_none());
    }

    #[test]
    fn stopped_quit_never_resumes_retries_or_exits_without_fresh_consent() {
        let (mut app, window, _) = close_while_typing(false);
        app.world_mut().resource_scope(|world, mut state: Mut<MenuState>| {
            let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
            state.quit_failed(&mut ux, QuitPersistence::Stopped, "checkpoint worker failed".into());
        });
        frame(&mut app, &[KeyCode::ArrowUp, KeyCode::Enter], false);
        frame(&mut app, &[], false);
        let state = app.world().resource::<MenuState>();
        assert_eq!(state.rows(), &QUIT_STOPPED);
        assert_eq!(state.selected, 0);
        assert!(state.quit.is_none() && state.pending.is_none());
        frame(&mut app, &[KeyCode::Escape], false);
        assert_eq!(app.world().resource::<MenuState>().rows(), &STOPPED);
        frame(&mut app, &[], false);
        frame(&mut app, &[KeyCode::Enter], false);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::QuitStopped);
        frame(&mut app, &[], false);
        frame(&mut app, &[KeyCode::ArrowUp], false);
        app.world_mut().write_message(WindowCloseRequested { window });
        frame(&mut app, &[KeyCode::Enter], false);
        assert_eq!(app.world().resource::<MenuState>().selected, 0);
        assert!(app.world().resource::<MenuState>().pending.is_none());
        assert!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused);
        assert!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error.is_some());
        check_draft(app.world_mut(), true);
        frame(&mut app, &[], false);
        frame(&mut app, &[KeyCode::ArrowUp, KeyCode::Enter], false);
        assert!(app.should_exit().is_none());
        frame(&mut app, &[], false);
        frame(&mut app, &[KeyCode::Enter], false);
        assert_eq!(app.should_exit(), Some(AppExit::Success));
    }

    #[test]
    fn discard_requires_a_fresh_pointer_press_after_release_over_the_button() {
        for persistence in [QuitPersistence::Stopped, QuitPersistence::Idle] {
            let mut state = MenuState::default();
            state.quit_failed(&mut ux(), persistence, "synthetic failure".into());
            let screen = state.screen;
            let mut pointer = |down: bool, pressed: bool, hit: bool| {
                state.input(
                    &keys(&[]),
                    down,
                    pressed,
                    false,
                    None,
                    hit,
                    &[(screen, Action::DiscardAndQuit)],
                    true,
                    true,
                    LoadAvailability::Ready,
                )
            };
            assert!(!pointer(true, true, true).discard_and_quit);
            assert!(!pointer(false, false, false).discard_and_quit);
            assert!(!pointer(true, true, true).discard_and_quit);
            assert!(!pointer(false, false, true).discard_and_quit);
            assert!(pointer(true, true, true).discard_and_quit);
        }
    }

    #[test]
    fn missing_runtime_at_submission_or_during_quit_cannot_silently_succeed() {
        let mut menu = MenuState::default();
        let mut ui = ux();
        begin_quit(&mut menu, &mut ui, None);
        assert_eq!(menu.rows(), &QUIT_STOPPED);
        assert!(ui.last_error.is_some());

        let mut disconnected = input_app();
        disconnected.world_mut().resource_mut::<MenuState>().native_close_requested = true;
        handle_input(disconnected.world_mut());
        assert_eq!(disconnected.world().resource::<MenuState>().screen, Screen::ConfirmQuit);
        handle_input(disconnected.world_mut());
        disconnected.world_mut().resource_mut::<MenuState>().pending = Some(Action::Quit);
        handle_input(disconnected.world_mut());
        let state = disconnected.world().resource::<MenuState>();
        assert_eq!(state.rows(), &QUIT_STOPPED);
        assert!(state.pending.is_none());
        assert!(disconnected.should_exit().is_none());

        let (mut app, _, _) = close_while_typing(false);
        poll_quit(app.world_mut());
        assert_eq!(app.world().resource::<MenuState>().rows(), &QUIT_STOPPED);
        assert!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error.is_some());
        assert!(app.should_exit().is_none());

        // A worker can also disappear between Update frames, just as Stay is pressed.
        let (mut app, _, _) = close_while_typing(false);
        frame(&mut app, &[], false);
        *app.world_mut().resource_mut::<ButtonInput<KeyCode>>() = keys(&[KeyCode::Escape]);
        handle_input(app.world_mut());
        assert_eq!(app.world().resource::<MenuState>().rows(), &QUIT_STOPPED);
        assert!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused);
        assert!(app.should_exit().is_none());
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn earlier_completion_cannot_acknowledge_a_rejected_save() {
    use crate::GpuManualCheckpointStatus as Status;
    use save_feedback::{SaveBannerKind, SaveFeedbackState, SaveStatusTransition};

    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let mut ui = ux();
    ui.ui_settings_path = scratch.path().join("player.json");
    let destination = scratch.path().join("island.json");
    let checkpoint_tick = alife_core::Tick(7);
    let queued = Status::Queued { destination: destination.clone(), checkpoint_tick: alife_core::Tick(6) };
    let resumed = Status::Queued { destination: destination.clone(), checkpoint_tick };
    let complete = Status::Complete { destination, checkpoint_tick };
    assert_eq!(ui.poll_gpu_runtime_save_status(&queued), SaveStatusTransition::Pending);

    // Invalid profile settings fail before dispatch, leaving the first request in flight.
    ui.settings.validation_receipt.clear();
    assert!(!save(&mut ui, None));
    assert_eq!(ui.last_action, "UX settings save failed");
    let error = ui.last_error.clone().unwrap();
    let mut feedback = SaveFeedbackState::default();
    feedback.mark_failed(&ui.last_action, Some(&error));
    // Finishing a pending sleep journal can start the original checkpoint at a later tick.
    let transition = ui.poll_gpu_runtime_save_status(&resumed);
    assert_eq!(feedback.apply_transition(transition, &ui.last_action, ui.last_error.as_deref()), None);
    assert_eq!(feedback.kind, SaveBannerKind::Failed);
    let transition = ui.poll_gpu_runtime_save_status(&complete);
    assert_eq!(feedback.apply_transition(transition, &ui.last_action, ui.last_error.as_deref()), None);
    assert_eq!(feedback.kind, SaveBannerKind::Failed);
    assert_eq!(ui.last_error, Some(error));
    assert_eq!(ui.gpu_runtime_state.last_safe_checkpoint.world_tick, checkpoint_tick);
    assert_eq!(ui.last_manual_checkpoint_status.as_ref(), Some(&complete));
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
fn native_close_pauses_the_primary_window_and_asks_again_even_without_focus() {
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
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmQuit);
    assert!(app.world().resource::<MenuState>().pending.is_none());
    app.world_mut().resource_mut::<MenuState>().quit_failed(
        &mut ux(),
        QuitPersistence::Active,
        "another save is in progress".into(),
    );
    frame(&mut app, &[KeyCode::Enter], true);
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.screen, Screen::QuitFailed);
    assert_eq!(state.rows()[state.selected].0, Action::Back);
    assert!(state.pending.is_none());
    assert!(app.should_exit().is_none());
    app.world_mut().write_message(WindowCloseRequested { window });
    frame(&mut app, &[], false);
    assert!(app.world().resource::<MenuState>().pending.is_none());
    assert!(app.world().get::<Window>(window).is_some());
    assert!(app.should_exit().is_none());
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn native_close_clears_an_orphan_ui_hold_when_no_world_exists() {
    use bevy::window::WindowCloseRequested;
    for focused in [true, false] {
        let mut app = input_app();
        app.add_plugins(crate::bevy_shell::production_window_plugin(Window { focused, ..default() }))
            .add_systems(PreUpdate, native_close::collect_requests);
        app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        let mut hand = god_hand::HandInteraction::default();
        hand.pin(alife_core::WorldEntityId(9));
        hand.placement_valid = Some(false);
        app.world_mut().insert_resource(hand);
        let window = app.world_mut().query_filtered::<Entity, With<PrimaryWindow>>().single(app.world()).unwrap();
        app.world_mut().write_message(WindowCloseRequested { window });
        frame(&mut app, &[], false);
        let hand = app.world().resource::<god_hand::HandInteraction>();
        assert_eq!(hand.held, None);
        assert_eq!(hand.placement_valid, None);
        assert_eq!(hand.carry_hint(), None);
        assert_eq!(app.world().resource::<ReaderRuns>().0, 0);
        assert!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused);
        let state = app.world().resource::<MenuState>();
        assert_eq!(state.screen, Screen::ConfirmQuit);
        assert!(state.pending.is_none());
        assert!(app.should_exit().is_none());
    }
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
    assert_eq!(state.screen, Screen::ConfirmQuit);
    assert!(state.pending.is_none());
    assert!(!state.native_close_requested);
    state.quit_failed(&mut ux(), QuitPersistence::Idle, "storage unavailable".into());
    state.selected = 2;
    state.native_close_requested = true;
    let outcome = key_frame(&mut state, &[KeyCode::Enter]);
    assert!(!outcome.discard_and_quit);
    assert!(state.pending.is_none());
}

#[test]
fn destructive_prompts_default_to_cancel_and_require_fresh_consent() {
    // QuitFailed defaults to staying, requires arrow up + fresh Enter to discard
    let mut state = MenuState::default();
    state.open(true);
    state.quit_failed(&mut ux(), QuitPersistence::Idle, "test failure".into());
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

#[cfg(feature = "gpu-runtime")]
#[test]
fn focus_pause_respects_manual_pause_preferences_and_quit_dialog() {
    use bevy::window::WindowFocused;
    for manual in [true, false] {
        for auto in [true, false] {
            for modal in [true, false] {
                let mut app = input_fixture();
                let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
                settings.draft.gameplay.pause_on_focus_loss = true;
                settings.draft.gameplay.resume_on_focus_gain = auto;
                let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
                if manual {
                    schedule.pause();
                }
                app.insert_resource(schedule).insert_resource(settings).add_message::<WindowFocused>();
                app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = manual;
                crate::production_voxel_renderer::install_focus_pause(&mut app);
                let window = app.world_mut().spawn(PrimaryWindow).id();
                if modal {
                    app.world_mut().resource_mut::<MenuState>().open(manual);
                    apply_menu_pause(app.world_mut(), None);
                }
                for focused in [false, false, true] {
                    app.world_mut().write_message(WindowFocused { window, focused });
                    app.update();
                    let expected = modal || manual || !auto || !focused;
                    assert_eq!(app.world().resource::<ProductionGpuBrainTickScheduleResource>().is_paused(), expected);
                    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused, expected);
                }
                if modal {
                    let resume = app.world_mut().resource_mut::<MenuState>().close(false);
                    apply_menu_pause(app.world_mut(), Some(resume));
                    assert_eq!(
                        app.world().resource::<ProductionGpuBrainTickScheduleResource>().is_paused(),
                        manual || !auto
                    );
                }
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[test]
fn menu_writes_the_prior_playback_state_without_unpausing_the_window() {
    for paused in [true, false] {
        let mut app = input_fixture();
        let w = app.world_mut();
        w.resource_mut::<MenuState>().open(paused);
        apply_menu_pause(w, None);
        let mut ux = w.resource_mut::<Fvr05ProductionUxStateResource>();
        let path = std::env::temp_dir().join(format!("qualia-menu-pause-{}-{paused}.json", std::process::id()));
        ux.ui_settings_path = path.clone();
        ux.settings.source_save_path = "world.json".into();
        ux.settings.runtime_save_path = "world.json".into();
        ux.settings.created_world_save_path = "world.json".into();
        ux.settings.asset_manifest_path = "manifest.json".into();
        ux.settings.validation_receipt = "menu test".into();
        ux.write_profile(None).unwrap();
        assert!(ux.settings.paused);
        let profile: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(profile["paused"], paused);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn settings_lists_scroll_to_the_last_binding_and_reset_on_tab_change() {
    use crate::player_settings::SettingsTab;
    use crate::production_voxel_renderer::{care_dock, settings_runtime};
    use settings_ui::SettingsUiState;

    for size in [Vec2::new(640., 360.), Vec2::new(1280., 720.), Vec2::new(1920., 1080.)] {
        let mut app = care_dock::tests::layout_app(size);
        let mut menu = MenuState::default();
        menu.open_for_settings_test();
        app.insert_resource(menu)
            .insert_resource(settings_runtime::tests::test_state(std::path::Path::new(".")))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>();
        spawn_ui(app.world_mut());
        let refresh = |app: &mut App| {
            let w = app.world_mut();
            settings_ui::handle_input(w);
            apply_layout(w, size);
            settings_ui::sync_and_adapt(w, size);
            app.update();
        };
        let thumb = |w: &mut World| {
            w.query::<(Entity, &Name, &ComputedNode, &bevy::ui::UiGlobalTransform)>()
                .iter(w)
                .find_map(|(e, name, n, t)| {
                    (name.as_str() == "Settings scrollbar").then_some((e, n.size(), t.translation))
                })
                .unwrap()
        };
        app.world_mut().resource_mut::<SettingsUiState>().select_tab(SettingsTab::Keyboard);
        for _ in 0..4 {
            refresh(&mut app);
        }
        let (entity, dims, start) = thumb(app.world_mut());
        assert!(dims.min_element() > 0., "{size}: {dims}");
        let w = app.world_mut();
        let window = w.query_filtered::<Entity, With<bevy::window::PrimaryWindow>>().single(w).unwrap();
        w.get_mut::<Window>(window).unwrap().focused = true;
        w.get_mut::<Window>(window).unwrap().set_cursor_position(Some(start));
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        w.entity_mut(entity).insert(UiPointer::Pressed);
        refresh(&mut app);
        let w = app.world_mut();
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        w.get_mut::<Window>(window).unwrap().set_cursor_position(Some(Vec2::new(start.x, size.y - 2.)));
        refresh(&mut app);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
        refresh(&mut app);
        let (_, _, end) = thumb(app.world_mut());
        assert!(end.y > start.y && end.y < size.y, "{size}: {start} -> {end}");
        let w = app.world_mut();
        let mut bounds = w.query::<(&Name, &ComputedNode, &bevy::ui::UiGlobalTransform)>();
        let (_, list, center) = bounds.iter(w).find(|(n, _, _)| n.as_str() == "Settings Scroll List").unwrap();
        let bottom = center.translation.y + list.size().y * 0.5;
        let extent = list.content_size().y - list.size().y;
        assert!(extent > 0. && (w.resource::<SettingsUiState>().scroll_y - extent).abs() < 1.);
        let (_, last, pos) = bounds
            .iter(w)
            .filter(|(n, node, _)| n.as_str().starts_with("Settings Row ") && node.size().y > 0.)
            .max_by_key(|(n, _, _)| n.as_str()["Settings Row ".len()..].parse::<usize>().unwrap())
            .unwrap();
        assert!(pos.translation.y + last.size().y * 0.5 <= bottom + 1., "{size}: last binding clipped");
        assert!(pos.translation.y > bottom - list.size().y, "{size}: last binding above viewport");
        w.resource_mut::<SettingsUiState>().select_tab(SettingsTab::Display);
        refresh(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().scroll_y, 0.);
    }
}
