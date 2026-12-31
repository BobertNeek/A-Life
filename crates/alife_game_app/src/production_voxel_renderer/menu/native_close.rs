//! The primary window always leads to explicit quit choices.
use super::MenuState;
#[cfg(feature = "production-voxel-frontend")]
use crate::production_voxel_renderer::hearthling::ferracotta::kiln::Kiln;
use bevy::prelude::*;
use bevy::window::{ClosingWindow, PrimaryWindow, WindowCloseRequested};
#[cfg(feature = "production-voxel-frontend")]
use bevy_ferracotta::StudioSession;

pub(in crate::production_voxel_renderer) fn collect_requests(
    mut commands: Commands,
    mut requests: MessageReader<WindowCloseRequested>,
    primary: Query<(), With<PrimaryWindow>>,
    closing: Query<Entity, (With<ClosingWindow>, Without<PrimaryWindow>)>,
    mut state: ResMut<MenuState>,
    #[cfg(feature = "production-voxel-frontend")] mut studio: Option<ResMut<StudioSession>>,
    #[cfg(feature = "production-voxel-frontend")] mut kiln: Option<ResMut<Kiln>>,
) {
    // Preserve Bevy's two-frame close lifecycle for auxiliary windows.
    for entity in &closing {
        commands.entity(entity).despawn();
    }
    for request in requests.read() {
        if !primary.contains(request.window) {
            commands.entity(request.window).try_insert(ClosingWindow);
            continue;
        }
        // Do not turn a second click during a slow save into an automatic retry or discard.
        if state.quit.is_some() {
            continue;
        }
        // Studio needs a validated draft before leaving the editor.
        #[cfg(feature = "production-voxel-frontend")]
        {
            if let Some(session) = studio.as_deref_mut().filter(|s| s.is_open()) {
                session.request_exit_draft();
                continue;
            }
            if let Some(kiln) = kiln.as_deref_mut() {
                kiln.request_close();
            }
        }
        state.native_close_requested = true;
        // Suspend the composer before its early pointer and accessibility pass.
        state.captured = true;
    }
}
