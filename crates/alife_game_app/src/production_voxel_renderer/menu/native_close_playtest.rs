//! Exercise a real WindowCloseRequested with the continuous worker and a fresh-process reload.
use super::*;
use crate::bevy_shell::{build_production_voxel_frontend_app_shell, LiveBrainPresentationFrameResource};
use bevy::window::WindowCloseRequested;
use std::path::Path;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

const SESSION: &str = "ALIFE_NATIVE_CLOSE_TEST_SESSION";
const SEED: u64 = 26122604;

#[derive(Resource, Clone, Default)]
struct ClosingTick(Arc<AtomicU64>);

fn request_close(
    view: Res<LiveBrainPresentationFrameResource>,
    primary: Single<Entity, With<PrimaryWindow>>,
    mut messages: MessageWriter<WindowCloseRequested>,
    mut sent: Local<bool>,
) {
    if !*sent && view.current.authoritative_world_tick.raw() >= 4 {
        *sent = true;
        messages.write(WindowCloseRequested { window: *primary });
    }
}

fn observe_close(menu: Res<MenuState>, tick: Res<ClosingTick>, mut exit: MessageWriter<AppExit>) {
    if let Some(QuitRequest::Checkpoint { tick: requested, .. }) = &menu.quit {
        tick.0.store(requested.raw(), Ordering::Relaxed);
    } else if matches!(menu.screen, Screen::QuitFailed | Screen::QuitStopped) {
        exit.write(AppExit::error());
    }
}

fn exercise(session: &Path, reload: bool) {
    let mut launch =
        crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path()).unwrap();
    launch.app_launch.start_paused = false;
    launch.world_source = crate::ProductionWorldSource::NewGame { seed: SEED };
    launch.require_gpu = true;
    launch.ui_settings_path = Some(session.join("ui.json"));
    launch.smoke_seconds = Some(600);
    let path = launch.canonical_new_game_save_path().unwrap();
    let assets = session.join("assets");
    if reload {
        launch.world_source = crate::ProductionWorldSource::LoadExisting;
        launch.app_launch.save_path = path.clone();
    } else {
        let manifest = alife_world::AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path).unwrap();
        manifest.validate_with_root(&launch.app_launch.asset_root).unwrap();
        for entry in manifest.entries {
            let source = launch.app_launch.asset_root.join(&entry.relative_path);
            if source.is_file() {
                let dest = assets.join(&entry.relative_path);
                std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
                std::fs::copy(source, dest).unwrap();
            }
        }
    }
    launch.app_launch.asset_root = assets;
    let (mut app, _) = build_production_voxel_frontend_app_shell(&launch).unwrap();
    let world = app.world_mut();
    let tick = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world().tick().raw();
    if reload {
        let expected: u64 = std::fs::read_to_string(session.join("closing-tick")).unwrap().parse().unwrap();
        assert_eq!(tick, expected);
        let (_, save) = crate::production_voxel_frontend::preflight_with_save(&launch).unwrap();
        assert_eq!(save.world.tick.raw(), expected);
        assert_eq!(save.creatures.len(), 4);
        assert_eq!(save.config.brain_class, alife_core::BrainScaleTier::Standard2048);
        assert!(save.creatures.iter().all(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some())));
        eprintln!("Restored all four Standard2048 founders at native close tick {expected}.");
        return;
    }
    assert_eq!(tick, 0);
    let mut win = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
    win.visible = false;
    win.focused = false;
    win.mode = bevy::window::WindowMode::Windowed;
    let closing = ClosingTick::default();
    app.insert_resource(closing.clone())
        .insert_resource(MenuState::default())
        .add_systems(PreUpdate, request_close.before(native_close::collect_requests))
        .add_systems(Update, observe_close.after(handle_fvr05_production_ux_input).before(poll_quit));
    assert!(app.run().is_success());
    let expected = closing.0.load(Ordering::Relaxed);
    assert!(expected >= 4, "the window exited without queueing a live checkpoint");
    std::fs::write(session.join("closing-tick"), expected.to_string()).unwrap();
}

#[test]
#[ignore = "Requires Vulkan and a desktop. Runs two separate, silent game processes."]
fn native_close_saves_and_reopens_live_gpu_world() {
    if let Some(session) = std::env::var_os(SESSION) {
        let session = std::path::PathBuf::from(session);
        exercise(&session, session.join("closing-tick").exists());
        return;
    }
    let session = crate::ca12_workspace_root().join("target/artifacts/native-close").join(format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    std::fs::create_dir_all(session.join("config")).unwrap();
    std::fs::write(session.join("config/player_settings.json"), r#"{"gameplay":{"pause_on_focus_loss":false}}"#)
        .unwrap();
    for _ in 0..2 {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["native_close_saves_and_reopens_live_gpu_world", "--ignored", "--nocapture", "--test-threads=1"])
            .env(SESSION, &session)
            .env("LOCALAPPDATA", session.join("local"))
            .env("APPDATA", session.join("roaming"))
            .env("ALIFE_SLM_PRIOR", "off")
            .env_remove("ALIFE_GRAPHICS_CAPTURE_DIR")
            .env_remove("ALIFE_RENDER_BENCHMARK_PATH")
            .env_remove("ALIFE_ACTION_TRACE_PATH")
            .status()
            .unwrap();
        assert!(status.success(), "native close test failed at {}", session.display());
        assert!(session.join("closing-tick").is_file());
    }
}
