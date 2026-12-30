//! Dismiss the active station first. Only a fresh close on the island requests Quit.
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
        // Station input gates the menu. Never leave a quit waiting behind it.
        #[cfg(feature = "production-voxel-frontend")]
        {
            if let Some(session) = studio.as_deref_mut().filter(|s| s.is_open()) {
                session.keep_open_with_notice(
                    "Export a card (Ctrl+Shift+S) to keep a copy. Use the checkmark to finish or the Studio X \
                     to discard edits. Then close again to quit.",
                );
                continue;
            }
            if kiln.as_deref_mut().is_some_and(Kiln::request_close) {
                continue;
            }
        }
        state.native_close_requested = true;
        // Suspend the composer before its early pointer and accessibility pass.
        state.captured = true;
    }
}

#[cfg(all(test, feature = "production-voxel-frontend"))]
#[test]
fn native_close_in_studio_never_defers_quit_until_return() {
    use super::{load_tests, Screen};
    use bevy_ferracotta::{StudioSession, StudioTemplate};

    // Use a real pending session, before the first Studio PreUpdate.
    let mut editor = App::new();
    editor
        .add_plugins((bevy::app::TaskPoolPlugin::default(), bevy::asset::AssetPlugin::default()))
        .init_asset::<Shader>();
    StudioTemplate::default().install_with_cards(&mut editor).unwrap();
    let mut session = editor.world_mut().remove_resource::<StudioSession>().unwrap();
    session.open().unwrap();
    let mut app = load_tests::input_fixture();
    app.insert_resource(session).add_message::<WindowCloseRequested>().add_systems(PreUpdate, collect_requests);
    let window = app.world_mut().spawn(PrimaryWindow).id();
    for _ in 0..2 {
        app.world_mut().write_message(WindowCloseRequested { window });
        app.update();
        let state = app.world().resource::<MenuState>();
        assert!(!state.native_close_requested && !state.captured);
        let mut session = app.world_mut().resource_mut::<StudioSession>();
        assert!(session.is_open() && session.take_result().is_none());
    }
    // Re-enable menu input as it would be after the editor returns.
    app.world_mut().remove_resource::<StudioSession>();
    app.add_systems(Update, super::handle_input);
    app.update();
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    // A fresh request asks before attempting any write, even without a runtime.
    app.world_mut().write_message(WindowCloseRequested { window });
    app.update();
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmQuit);
    assert!(app.world().resource::<MenuState>().pending.is_none());
    assert!(app.should_exit().is_none());
}
