//! Native CPU tests of production menu modal/input/load/quit transitions.
use super::*;
use crate::production_voxel_renderer::care_dock::tests::ux;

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

#[test]
fn destructive_prompts_default_to_cancel_and_require_fresh_consent() {
    let mut state = MenuState::default();
    state.open(true);
    state.quit_failed(&mut ux(), QuitPersistence::Idle, "test failure".into());
    assert!(!key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);
    release(&mut state);
    key_frame(&mut state, &[KeyCode::ArrowUp]);
    assert!(key_frame(&mut state, &[KeyCode::Enter]).discard_and_quit);

    for origin in [Screen::Closed, Screen::Main, Screen::Speed] {
        let mut s = prompt(origin, false);
        let out = key_frame(&mut s, &[KeyCode::Escape]);
        assert_eq!(s.screen, origin);
        assert_eq!(out.resume, (origin == Screen::Closed).then_some(true));
        assert_eq!(s.load_phase, LoadPhase::Idle);
    }

    let mut s = prompt(Screen::Closed, false);
    release(&mut s);
    let _ = key_frame(&mut s, &[KeyCode::ArrowDown, KeyCode::Enter]);
    assert_eq!((s.pending, s.rows()[s.selected].0), (None, Action::ConfirmLoad));
}

#[test]
fn load_queue_and_application_are_one_shot_and_fail_closed_when_unavailable() {
    let mut state = prompt(Screen::Closed, false);
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready)); // release gate
    release(&mut state);
    assert!(!state.queue_confirmed_load(LoadAvailability::Busy));
    release(&mut state);
    assert!(state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(!state.queue_confirmed_load(LoadAvailability::Ready));
    assert!(state.begin_load_application(true) && state.busy());
    state.finish_load();
    assert_eq!((state.screen, state.load_phase), (Screen::Main, LoadPhase::Idle));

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
    assert!(world.get::<Name>(old).is_some() && !world.resource_mut::<ProductionRuntimeLoadRequest>().take());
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
