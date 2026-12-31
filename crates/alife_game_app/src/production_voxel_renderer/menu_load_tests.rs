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
