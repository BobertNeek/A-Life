//! Window::cursor_position() has already advanced to the end of the frame.
//! Keep the logical position of each button edge so a fast drag still starts
//! on the tile or handle that was pressed. Never rewrite the host's input.
use super::*;
use bevy::{input::ButtonState, window::WindowEvent};
use std::collections::VecDeque;

#[derive(Clone, Copy)]
pub(super) struct Edge {
    position: Option<Vec2>,
    down: bool,
}

pub(super) struct Left {
    pub press: bool,
    pub held: bool,
    pub released: bool,
}

impl StudioState {
    /// Alt-Tab mid-drag must not turn a tray drag into click-to-place.
    pub(super) fn lose_focus(&mut self) {
        if self.tools.palette_start.is_some() {
            self.placing_part_id = None;
        }
        self.tools.category_open = false;
        self.cancel_gesture();
    }

    pub(super) fn left(&self, buttons: &ButtonInput<MouseButton>) -> Left {
        if let Some(edge) = self.pointer_edge {
            return Left { press: edge.down, held: edge.down, released: !edge.down };
        }
        Left {
            press: buttons.just_pressed(MouseButton::Left),
            held: buttons.pressed(MouseButton::Left),
            released: buttons.just_released(MouseButton::Left),
        }
    }

    pub(super) fn cursor(&self, window: &Window) -> Option<Vec2> {
        self.virtual_pointer.or_else(|| self.pointer_edge.map_or_else(|| window.cursor_position(), |e| e.position))
    }
}

#[derive(Default)]
pub(super) struct Stream {
    last: Option<Vec2>,
    queue: VecDeque<Edge>,
}

pub(super) fn capture(
    mut events: MessageReader<WindowEvent>,
    mut stream: Local<Stream>,
    mut state: ResMut<StudioState>,
    windows: Query<(Entity, &Window)>,
) {
    state.pointer_edge = None;
    let Ok((id, window)) = windows.single() else {
        events.clear();
        *stream = Stream::default();
        return;
    };
    if state.virtual_pointer.is_some() {
        events.clear();
        *stream = Stream::default();
        return;
    }
    for event in events.read() {
        match event {
            WindowEvent::CursorMoved(e) if e.window == id => stream.last = Some(e.position),
            WindowEvent::CursorLeft(e) if e.window == id => stream.last = None,
            WindowEvent::WindowFocused(e) if e.window == id && !e.focused => {
                *stream = Stream::default();
                state.lose_focus();
            }
            WindowEvent::MouseButtonInput(e) if e.window == id && e.button == MouseButton::Left => {
                let down = e.state == ButtonState::Pressed;
                let position = stream.last.or_else(|| window.cursor_position());
                stream.queue.push_back(Edge { position, down });
            }
            _ => {}
        }
    }
    stream.last = window.cursor_position();
    // Use one edge per update, even when both arrived before a single redraw.
    // This also keeps the release bound to the gesture started by that press.
    state.pointer_edge = stream.queue.pop_front();
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{input::mouse::MouseButtonInput, window::CursorMoved};

    #[test]
    fn collapsed_drag_selects_the_joint_and_moves_it_before_the_next_hover() {
        let (mut app, window, actor, joint) = crate::editor::tests::pointer_fixture();
        let w = app.world_mut();
        w.resource_mut::<StudioState>().select_tool(Tool::Body);
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
        let input = w.register_system(capture.pipe(handle_viewport_sculpt_and_snap));
        let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        let end = Vec2::new(673., 379.);
        let hover = Vec2::splat(20.);
        w.get_mut::<Window>(window).unwrap().set_cursor_position(Some(hover));
        let moved = |position| WindowEvent::CursorMoved(CursorMoved { window, position, delta: None });
        let button =
            |state| WindowEvent::MouseButtonInput(MouseButtonInput { window, state, button: MouseButton::Left });
        w.write_message_batch([
            moved(joint),
            button(ButtonState::Pressed),
            moved(end),
            button(ButtonState::Released),
            moved(hover),
        ]);
        w.run_system(input).unwrap();
        assert_eq!(w.resource::<StudioState>().dragging_attachment, Some(4));
        assert!(!w.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left));
        w.run_system(input).unwrap();
        let edited = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        assert_ne!(edited.attachments, original.attachments);
        assert_eq!(w.resource_mut::<StudioHistory>().undo(edited).unwrap(), original);
        w.run_system(input).unwrap();
        let state = w.resource::<StudioState>();
        assert!(state.dragging_attachment.is_none());
        assert_eq!(state.cursor(w.get::<Window>(window).unwrap()), Some(hover));
    }

    #[test]
    fn focus_loss_drops_an_in_flight_tray_drag_and_closes_the_flyout() {
        let (mut app, window, _, _) = crate::editor::tests::pointer_fixture();
        let w = app.world_mut();
        let input = w.register_system(capture);
        {
            let mut state = w.resource_mut::<StudioState>();
            state.placing_part_id = Some("leg-stout".into());
            state.tools.palette_start = Some(Vec2::splat(40.));
            state.tools.category_open = true;
        }
        w.write_message(WindowEvent::WindowFocused(bevy::window::WindowFocused { window, focused: false }));
        w.run_system(input).unwrap();
        let state = w.resource::<StudioState>();
        assert!(state.placing_part_id.is_none());
        assert!(state.tools.palette_start.is_none());
        assert!(!state.tools.category_open);
        // A click-to-place pick (no press in flight) survives Alt-Tab.
        let mut state = w.resource_mut::<StudioState>();
        state.placing_part_id = Some("leg-stout".into());
        state.lose_focus();
        assert!(state.placing_part_id.is_some());
    }
}
