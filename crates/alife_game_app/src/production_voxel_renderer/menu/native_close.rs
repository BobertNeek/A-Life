//! Give native close requests the same save guarantees as Quit in the menu.
use super::MenuState;
use bevy::prelude::*;
use bevy::window::{ClosingWindow, PrimaryWindow, WindowCloseRequested};

pub(super) fn collect_requests(
    mut commands: Commands,
    mut requests: MessageReader<WindowCloseRequested>,
    primary: Query<(), With<PrimaryWindow>>,
    closing: Query<Entity, (With<ClosingWindow>, Without<PrimaryWindow>)>,
    mut state: ResMut<MenuState>,
) {
    // Preserve Bevy's two-frame close lifecycle for auxiliary windows.
    for entity in &closing {
        commands.entity(entity).despawn();
    }
    for request in requests.read() {
        if primary.contains(request.window) {
            // Do not turn a second click during a slow save into an automatic retry or discard.
            if state.quit.is_none() {
                state.native_close_requested = true;
                // Suspend the composer before its early pointer and accessibility pass.
                state.captured = true;
            }
        } else {
            commands.entity(request.window).try_insert(ClosingWindow);
        }
    }
}
