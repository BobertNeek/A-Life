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

