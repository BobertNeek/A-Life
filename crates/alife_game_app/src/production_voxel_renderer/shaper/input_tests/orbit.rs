use super::*;
use bevy::{
    input::{mouse::MouseButtonInput, ButtonState},
    window::{CursorMoved, WindowEvent},
};

fn at(app: &mut App, p: Vec2) {
    let w = app.world_mut();
    w.query::<&mut Window>().single_mut(w).unwrap().set_cursor_position(Some(p));
}

fn click(app: &mut App) {
    let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
    mouse.press(MouseButton::Right);
    mouse.release(MouseButton::Right);
    app.update();
    let w = app.world();
    let mouse = w.resource::<ButtonInput<MouseButton>>();
    assert!(!mouse.just_pressed(MouseButton::Right) && !mouse.just_released(MouseButton::Right));
    assert!(!ordinary_world_input(w));
    assert!(w.resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.is_none());
}

#[test]
fn batched_drag_preserves_move_and_ramp_then_click_cancels_only_one_step() {
    for ramp in [false, true] {
        let mut app = path_app(92., true);
        let w = app.world_mut();
        let mut t = w.resource_mut::<Tray>();
        if ramp {
            t.act(Action::Tab(Tab::Sculpt));
            t.act(Action::Tool(Tool::Brush(Brush::Ramp)));
            t.ramp = Some(Vec3::new(92., 1., 195.));
        } else {
            t.act(Action::Tab(Tab::Build));
            t.picked = Some(42);
            t.yaw = 1.25;
        }
        let original = (t.tool, t.picked, t.yaw, t.ramp);
        let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
        let start = Vec2::new(640., 360.);
        let end = start + Vec2::X * 80.;
        let button =
            |state| WindowEvent::MouseButtonInput(MouseButtonInput { button: MouseButton::Right, state, window });
        w.write_message(button(ButtonState::Pressed));
        w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position: end, delta: Some(end - start) }));
        w.write_message(button(ButtonState::Released));
        at(&mut app, end);
        click(&mut app);
        let mut t = app.world_mut().resource_mut::<Tray>();
        assert_eq!(t.turn_sample(Some(end)), Some((start, end)));
        assert!(t.right.is_none() && t.open && !t.down && t.queued.is_none() && t.pending.is_none());
        assert_eq!((t.tool, t.picked, t.yaw, t.ramp), original);
        let undo = tray::layout(&t, Vec2::new(1280., 720.))
            .into_iter()
            .find(|b| b.action == Some(Action::Undo))
            .unwrap()
            .rect
            .center();
        at(&mut app, undo);
        click(&mut app);
        let t = app.world().resource::<Tray>();
        assert!(t.open && t.picked.is_none() && t.ramp.is_none() && t.history.is_empty());
        assert_eq!(t.tool, if ramp { Tool::Brush(Brush::Ramp) } else { Tool::Move });
        click(&mut app);
        assert!(!app.world().resource::<Tray>().open);
    }
}

#[test]
fn path_release_then_orbit_keeps_the_strip_but_an_overlap_still_cancels() {
    let world = island_world();
    for overlap in [true, false] {
        let mut app = path_app(86., true);
        left_edge(app.world_mut(), true);
        app.update();
        let w = app.world_mut();
        let from = w.resource::<Tray>().queued.unwrap().0;
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        let (window, mut win) = w.query::<(Entity, &mut Window)>().single_mut(w).unwrap();
        let start = win.cursor_position().unwrap();
        let lift = start + Vec2::X * 85.;
        let end = lift + Vec2::X * 100.;
        win.set_cursor_position(Some(end));
        let moved =
            |from, position| WindowEvent::CursorMoved(CursorMoved { window, position, delta: Some(position - from) });
        let right =
            |state| WindowEvent::MouseButtonInput(MouseButtonInput { window, button: MouseButton::Right, state });
        w.write_message(moved(start, lift));
        if !overlap {
            left_edge(w, false);
        }
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        w.write_message(right(ButtonState::Pressed));
        if overlap {
            left_edge(w, false);
        }
        w.write_message(moved(lift, end));
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        w.write_message(right(ButtonState::Released));
        app.update();

        let mut t = app.world_mut().resource_mut::<Tray>();
        assert_eq!(t.open, !overlap);
        assert!(!t.down && t.right.is_none());
        assert_eq!(t.turn_sample(Some(end)), (!overlap).then_some((lift, end)));
        let batch = t.actions(&world);
        if overlap {
            assert!(batch.is_empty());
            continue;
        }
        let [Shape::Path { tool: Brush::Soil, start, end, .. }] = batch.as_slice() else {
            panic!("expected one path, got {batch:?}");
        };
        assert_eq!(*start, from.xz().to_array());
        assert!(end[0] > 91. && end[0] < 95., "orbit extended the strip to {end:?}");
        assert!(t.actions(&world).is_empty());
    }
}

#[test]
fn a_drag_started_on_the_tray_or_with_shift_cannot_turn_or_cancel() {
    for shift in [false, true] {
        let mut app = path_app(92., true);
        if shift {
            app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
        } else {
            at(&mut app, Vec2::new(640., 600.));
        }
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        app.update();
        let end = Vec2::new(740., 360.);
        at(&mut app, end);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        app.update();
        let mut t = app.world_mut().resource_mut::<Tray>();
        assert!(t.turn_sample(Some(end)).is_none());
        assert!(t.open && t.right.is_none() && t.history.is_empty() && t.queued.is_none());
    }
}

#[test]
fn right_press_waits_for_release_and_interrupted_drags_never_commit() {
    for stop in ["click", "escape", "focus", "chord"] {
        let mut app = path_app(92., true);
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        app.update();
        let t = app.world().resource::<Tray>();
        assert!(t.active() && t.right.is_some() && t.queued.is_none());
        at(&mut app, Vec2::new(643., 360.));
        let w = app.world_mut();
        match stop {
            "escape" => w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape),
            "focus" => w.query::<&mut Window>().single_mut(w).unwrap().focused = false,
            "chord" => w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left),
            _ => w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right),
        }
        app.update();
        let w = app.world_mut();
        let t = w.resource::<Tray>();
        assert_eq!(t.active(), stop == "focus");
        assert!(t.captured() && t.right.is_none() && !t.down && t.queued.is_none() && t.history.is_empty());
        w.query::<&mut Window>().single_mut(w).unwrap().focused = true;
        let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
        mouse.clear();
        mouse.release(MouseButton::Right);
        mouse.release(MouseButton::Left);
        app.update();
        let w = app.world();
        assert_eq!(w.resource::<Tray>().active(), stop == "focus");
        assert!(w.resource::<hearthling::ferracotta::kiln::Kiln>().pending_pick.is_none());
    }
}
