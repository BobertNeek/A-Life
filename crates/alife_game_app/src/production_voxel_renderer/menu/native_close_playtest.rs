//! Exercise a real WindowCloseRequested with the continuous worker and a fresh-process reload.
use super::*;
use crate::bevy_shell::build_production_voxel_frontend_app_shell;
use std::path::Path;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

const SESSION: &str = "ALIFE_NATIVE_CLOSE_TEST_SESSION";
const SEED: u64 = 26122604;

#[derive(Resource, Clone, Default)]
struct ClosingTick(Arc<AtomicU64>);

type Finish = std::collections::BTreeMap<u32, u8>;

#[derive(Resource, Clone, Default)]
struct ClosingPath(Arc<std::sync::OnceLock<Finish>>);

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
        // The close dialog persists a paused UI. Use fresh presentation settings
        // so this run can advance beyond the saved tick before choosing Discard.
        launch.ui_settings_path = Some(session.join("reopened-ui.json"));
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
        let expected_path: Finish = serde_json::from_slice(&std::fs::read(session.join("path.json")).unwrap()).unwrap();
        let dressing = save.world.island_life.as_ref().unwrap().dressing.as_ref().unwrap();
        assert_eq!(dressing.village.as_ref().unwrap().terrain.finish, expected_path);
        let restored = world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world().village_snapshot();
        assert_eq!(restored.terrain.finish, expected_path);
        eprintln!("Restored all four Standard2048 founders at native close tick {expected}.");
    } else {
        assert_eq!(tick, 0);
    }
    let mut win = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
    win.visible = false;
    win.focused = false;
    win.mode = bevy::window::WindowMode::Windowed;
    if reload {
        // Advance the restored world, then decline to save. The last explicit
        // checkpoint must remain byte-identical after the window has closed.
        let saved = std::fs::read(&path).unwrap();
        let discarded = held_recovery::install_discard(&mut app, tick);
        assert!(app.run().is_success());
        assert!(discarded.load(Ordering::Relaxed));
        assert!(std::fs::read(&path).unwrap() == saved, "discard replaced the explicit save");
        eprintln!("Quit without saving preserved the original checkpoint.");
        return;
    }
    let closing = ClosingTick::default();
    let path_at_press = ClosingPath::default();
    held_recovery::install_shaper_close(&mut app);
    app.insert_resource(closing.clone())
        .insert_resource(path_at_press.clone())
        .insert_resource(MenuState::default())
        .add_systems(Update, observe_close.after(handle_fvr05_production_ux_input).before(poll_quit));
    assert!(app.run().is_success());
    let expected = closing.0.load(Ordering::Relaxed);
    assert!(expected >= 4, "the window exited without queueing a live checkpoint");
    let finish = path_at_press.0.get().expect("no committed path before close");
    std::fs::write(session.join("path.json"), serde_json::to_vec(finish).unwrap()).unwrap();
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

#[test]
#[ignore = "Requires Vulkan and a desktop. Runs three separate, silent game processes."]
fn paused_quicksave_held_newborn_recovers_in_fresh_gpu_process_without_opening_drop() {
    held_recovery::run();
}

mod held_recovery {
    use super::super::{
        captures_input_state, handle_fvr05_production_ux_input, is_open, island_map, native_close, poll_quit,
        sanctuary::Shelf, MenuState, QuitRequest, Screen,
    };
    use crate::bevy_shell::{
        build_production_voxel_frontend_app_shell, LiveBrainPresentationFrameResource,
        ProductionGpuBrainAuthorityResource, ProductionGpuBrainRuntimeResource, ProductionGpuBrainTickScheduleResource,
    };
    use crate::production_voxel_renderer::{
        care_dock, god_hand, island, Fvr03ProductionVoxelCamera, Fvr03ProductionVoxelCameraMode,
        Fvr03ProductionVoxelSelectionResource, Fvr04ProductionCreatureFollowResource, Fvr05ProductionUxStateResource,
        ProductionVoxelPresentationSet,
    };
    use alife_core::{Blake3Digest, BrainScaleTier, OrganismId, Tick, Vec3f, WorldEntityId};
    use alife_world::{HeadlessWorld, HeadlessWorldSignatureDigest, PortableSaveFile, TrackedObjectRegistrySaveState};
    use bevy::{
        app::{App, AppExit, First, Last},
        ecs::schedule::IntoScheduleConfigs,
        input::{
            keyboard::{Key, KeyboardInput, NativeKey},
            mouse::MouseButtonInput,
            ButtonState,
        },
        picking::PickingSystems,
        prelude::{
            default, Camera, DetectChangesMut, Entity, GlobalTransform, ImageNode, KeyCode, Local, MessageWriter,
            MouseButton, Mut, Name, PerspectiveProjection, PreUpdate, Projection, Query, ResMut, Resource, Single,
            Transform, Update, Vec2, Vec3, Window, With, World,
        },
        window::{CursorMoved, PrimaryWindow, WindowCloseRequested, WindowEvent, WindowMode},
    };
    use bevy_ferracotta::ferracotta_core::CreatureBlueprint;
    use serde::{Deserialize, Serialize};
    use std::{
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Mutex,
        },
        time::{Duration, Instant},
    };

    const HELD_SESSION: &str = "ALIFE_HELD_NEWBORN_TEST_SESSION";
    const HELD_SEED: u64 = 26_122_804;
    const NEWBORN_NAME: &str = "Pebble";
    const DROP_CAMERA_OFFSET: Vec3 = Vec3::new(0.3, 4.0, 3.0);
    const OFF_VIEWPORT: Vec2 = Vec2::new(-10.0, -10.0);
    const TIMEOUT: Duration = Duration::from_secs(180);

    #[derive(Resource, Default, Clone)]
    struct Finished(Arc<AtomicBool>);

    #[derive(Resource, Default)]
    struct Controls {
        focused: bool,
        at: Vec2,
        button: Option<MouseButton>,
        keys: Vec<KeyCode>,
        request_native_close: bool,
        discard: Option<Arc<AtomicBool>>,
    }

    impl Controls {
        fn tap(&mut self, code: KeyCode) {
            self.keys.push(code);
        }

        fn click(&mut self, at: Vec2) {
            self.at = at;
            self.button = Some(MouseButton::Left);
        }
    }

    #[derive(Clone, Copy)]
    struct NewbornMeta {
        org: OrganismId,
        entity: WorldEntityId,
        birth_tick: Tick,
        birth_digest: Blake3Digest,
        care_queued_tick: u64,
    }

    #[derive(Serialize, Deserialize)]
    struct HeldReceipt {
        organism_id: OrganismId,
        entity_id: WorldEntityId,
        birth_manifest_digest: Blake3Digest,
        saved_tick: Tick,
        saved_ground_bits: [u32; 3],
        raised_position_bits: [u32; 3],
        canonical_digest: HeadlessWorldSignatureDigest,
        world_digest: String,
        creature_digests: Vec<(OrganismId, String)>,
        assets_digest: String,
    }

    #[derive(Serialize, Deserialize)]
    struct NativeCloseReceipt {
        checkpoint: HeldReceipt,
        save_content_digest: String,
        pre_close_quicksave_generation: u64,
        final_authority_generation: u64,
        expected_learning_tx: u64,
    }

    #[derive(Default)]
    struct NativeCloseOutcome {
        pre_close_tick: Option<Tick>,
        pre_close_quicksave_gen: Option<u64>,
        pre_close_learning_tx: Option<u64>,
        expected_ground_bits: Option<[u32; 3]>,
        pre_close_raised_bits: Option<[u32; 3]>,
        saw_quit_checkpoint: bool,
        post_release_canonical_digest: Option<HeadlessWorldSignatureDigest>,
        quit_completed_cleanly: bool,
    }

    #[derive(Resource, Clone, Default)]
    struct NativeCloseTracker(Arc<Mutex<NativeCloseOutcome>>);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SaveStage {
        Unpause,
        HatchAndLearn,
        WaitPause,
        WaitSave,
    }

    #[derive(Resource)]
    struct SaveDriver {
        session: PathBuf,
        save_path: PathBuf,
        asset_root: PathBuf,
        ball: WorldEntityId,
        design: Arc<CreatureBlueprint>,
        newborn: Option<NewbornMeta>,
        learned: bool,
        care_retried: bool,
        hold_tick: Option<Tick>,
        stage: SaveStage,
        frames: u32,
        started: Instant,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ReloadStage {
        OpeningMenu,
        EnterGameplay,
        AimDrop,
        MoveToDrop,
        Release,
        UnpauseAfterRelease,
        TickAfterRelease,
        WaitPauseForMenuTest,
        OpenMenuInterrupt,
        CloseMenuForNativeClose,
        WaitPreCloseQuickSave,
        WaitNativeClose,
    }

    #[derive(Resource)]
    struct ReloadDriver {
        session: PathBuf,
        save_path: PathBuf,
        asset_root: PathBuf,
        receipt: HeldReceipt,
        initial_cursor: Vec2,
        opening_frames: u32,
        gameplay_frames: u32,
        drop_target: Option<Vec3>,
        drop_cursor: Option<Vec2>,
        native_close_tick: Option<Tick>,
        native_close_raised_bits: Option<[u32; 3]>,
        native_close_ground_bits: Option<[u32; 3]>,
        stage: ReloadStage,
        frames: u32,
        started: Instant,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ReopenStage {
        OpeningMenu,
        EnterGameplay,
        TickAfterReopen,
    }

    #[derive(Resource)]
    struct NativeCloseReopenDriver {
        session: PathBuf,
        receipt: NativeCloseReceipt,
        save_path: PathBuf,
        admitted_digest: crate::GpuSaveManifestDigest,
        opening_frames: u32,
        gameplay_frames: u32,
        stage: ReopenStage,
        started: Instant,
    }

    fn digest(value: &impl Serialize) -> String {
        blake3::hash(&serde_json::to_vec(value).unwrap()).to_hex().to_string()
    }

    fn same_path(a: &Path, b: &Path) -> bool {
        a == b || std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(x, y)| x == y)
    }

    fn is_within(path: &Path, root: &Path) -> bool {
        let norm = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let root = norm(root);
        norm(path).starts_with(&root) || path.parent().is_some_and(|p| norm(p).starts_with(&root))
    }

    fn vec3f_bits(v: Vec3f) -> [u32; 3] {
        [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
    }

    fn vec3f_from_bits(bits: [u32; 3]) -> Vec3f {
        Vec3f::new(f32::from_bits(bits[0]), f32::from_bits(bits[1]), f32::from_bits(bits[2]))
    }

    fn restore_world_with_tracked_objects(
        saved: &PortableSaveFile,
        tracked_objects: impl IntoIterator<Item = TrackedObjectRegistrySaveState>,
    ) -> (HeadlessWorldSignatureDigest, HeadlessWorld) {
        // WorldSaveState owns the scene; each resident's tracked-object registry lives on
        // its GPU brain checkpoint and is installed on admission just like live GPU restore.
        let mut restored = saved.restore_headless_world().unwrap();
        let scene_only = restored.canonical_signature_digest().unwrap();
        restored.restore_tracked_object_states(tracked_objects).unwrap();
        (scene_only, restored)
    }

    fn restore_gpu_checkpoint_world(saved: &PortableSaveFile) -> HeadlessWorld {
        let mut tracked_records = 0;
        let tracked_objects: Vec<_> = saved
            .creatures
            .iter()
            .map(|c| {
                let brain =
                    c.gpu_brain.as_ref().expect("exact GPU checkpoint must include gpu_brain for every resident");
                assert_eq!(brain.organism_id, c.organism_id);
                assert_eq!(brain.checkpoint_tick, saved.world.tick);
                assert!(brain.exact_cognitive_state.is_some());
                assert_eq!(brain.tracked_objects.organism_id, c.organism_id);
                tracked_records += brain.tracked_objects.records.len();
                brain.tracked_objects.clone()
            })
            .collect();
        assert!(tracked_records > 0, "persisted GPU checkpoint must retain grounded tracked-object records");
        let (scene_only, restored) = restore_world_with_tracked_objects(saved, tracked_objects);
        assert_eq!(restored.organism_registry().len(), saved.creatures.len());
        assert_ne!(
            restored.canonical_signature_digest().unwrap(),
            scene_only,
            "restored per-resident tracked-object registries must contribute to canonical world signature"
        );
        restored
    }

    fn runtime(w: &World) -> &crate::GpuLiveBrainRuntime {
        &w.non_send::<ProductionGpuBrainRuntimeResource>().runtime
    }

    fn paused(w: &World) -> bool {
        w.resource::<ProductionGpuBrainTickScheduleResource>().is_paused()
    }

    fn assert_gpu_authority(w: &World) {
        let live = runtime(w).authority_telemetry();
        assert!(live.authoritative && live.unavailable_reason.is_none(), "GPU authority lost: {live:?}");
        assert_eq!(live.capacity_class, "N2048");
        assert_eq!(live.finite_rejections, 0);
        let shell = &w.resource::<ProductionGpuBrainAuthorityResource>().telemetry;
        assert!(shell.authoritative && shell.unavailable_reason.is_none(), "shell authority lost: {shell:?}");
        assert!(runtime(w).last_post_seal_learning_failures().is_empty());
    }

    fn send_input(
        mut controls: ResMut<Controls>,
        mut windows: Query<(Entity, &mut Window), With<PrimaryWindow>>,
        mut last: Local<(Option<MouseButton>, Vec<KeyCode>, Option<Vec2>)>,
        mut events: MessageWriter<WindowEvent>,
        mut mouse: MessageWriter<MouseButtonInput>,
        mut keys: MessageWriter<KeyboardInput>,
    ) {
        let (window, mut primary) = windows.single_mut().unwrap();
        let w = primary.bypass_change_detection();
        assert!(!w.visible);
        if !controls.focused {
            w.focused = false;
            w.set_cursor_position(None);
            last.2 = None;
            return;
        }
        w.focused = true;
        w.set_cursor_position(Some(controls.at));
        if last.2 != Some(controls.at) {
            let delta = last.2.replace(controls.at).map(|p| controls.at - p);
            events.write(WindowEvent::CursorMoved(CursorMoved { window, position: controls.at, delta }));
        }
        if last.0 != controls.button {
            for (button, state) in [(last.0, ButtonState::Released), (controls.button, ButtonState::Pressed)] {
                if let Some(button) = button {
                    let msg = MouseButtonInput { button, state, window };
                    events.write(WindowEvent::MouseButtonInput(msg));
                    mouse.write(msg);
                }
            }
            last.0 = controls.button;
        }
        let mut send = |key_code, state| {
            let msg = KeyboardInput {
                key_code,
                state,
                window,
                repeat: false,
                logical_key: Key::Unidentified(NativeKey::Unidentified),
                text: None,
            };
            events.write(WindowEvent::KeyboardInput(msg.clone()));
            keys.write(msg);
        };
        for code in last.1.drain(..) {
            send(code, ButtonState::Released);
        }
        for code in controls.keys.drain(..) {
            send(code, ButtonState::Pressed);
            last.1.push(code);
        }
    }

    fn send_held_native_close(
        mut controls: ResMut<Controls>,
        primary: Single<Entity, With<PrimaryWindow>>,
        mut messages: MessageWriter<WindowCloseRequested>,
        menu: bevy::prelude::Res<MenuState>,
        buttons: Query<(Entity, &super::super::MenuButton)>,
        mut requests: MessageWriter<bevy::a11y::ActionRequest>,
    ) {
        // Only the second, restored session chooses to discard.
        if menu.screen == Screen::ConfirmQuit && !menu.release_gate {
            assert!(menu.pending.is_none() && menu.quit.is_none());
            let choice = if let Some(done) = &controls.discard {
                done.store(true, Ordering::Relaxed);
                super::super::Action::DiscardAndQuit
            } else {
                super::super::Action::Quit
            };
            let (target, _) = buttons
                .iter()
                .find(|(_, btn)| btn.screen == Screen::ConfirmQuit && btn.action == choice)
                .expect("explicit quit choice");
            requests.write(bevy::a11y::ActionRequest(accesskit::ActionRequest {
                action: accesskit::Action::Click,
                target_tree: accesskit::TreeId::ROOT,
                target_node: accesskit::NodeId(target.to_bits()),
                data: None,
            }));
        }
        if controls.request_native_close {
            controls.request_native_close = false;
            messages.write(WindowCloseRequested { window: *primary });
        }
    }

    fn clear_virtual_focus(mut windows: Query<&mut Window, With<PrimaryWindow>>) {
        let mut primary = windows.single_mut().unwrap();
        let w = primary.bypass_change_detection();
        assert!(!w.visible);
        w.focused = false;
        w.set_cursor_position(None);
    }

    pub(super) fn install_discard(app: &mut App, tick: u64) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        app.insert_resource(MenuState::default())
            .insert_resource(Controls { focused: true, discard: Some(done.clone()), ..default() })
            .add_systems(First, send_input.before(PickingSystems::Input))
            .add_systems(PreUpdate, send_held_native_close.before(native_close::collect_requests))
            .add_systems(
                Update,
                (move |w: &mut World, mut sent: Local<bool>| {
                    assert!(w.resource::<MenuState>().quit.is_none(), "discard queued a save");
                    if !*sent && runtime(w).world().tick().raw() >= tick + 4 {
                        w.resource_mut::<Controls>().request_native_close = true;
                        *sent = true;
                    }
                })
                .after(ProductionVoxelPresentationSet::Input)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
            )
            .add_systems(Last, clear_virtual_focus);
        done
    }

    // Share the hidden-window input and camera helpers with the held-newborn test.
    pub(super) fn install_shaper_close(app: &mut App) {
        app.init_resource::<Controls>()
            .add_systems(First, send_input.before(PickingSystems::Input))
            .add_systems(PreUpdate, send_held_native_close.before(native_close::collect_requests))
            .add_systems(
                Update,
                drive_shaper_close
                    .after(ProductionVoxelPresentationSet::Input)
                    .before(ProductionVoxelPresentationSet::LiveGpuTick),
            )
            .add_systems(Last, clear_virtual_focus);
    }

    #[derive(Default)]
    enum Stroke {
        #[default]
        Ready,
        Open,
        Layout,
        Paths,
        Lift,
        Press,
        Release,
        Closing,
    }

    fn drive_shaper_close(w: &mut World, mut stage: Local<Stroke>) {
        use crate::production_voxel_renderer::shaper::Tray;
        use alife_world::shaping::at;
        use bevy::prelude::{ButtonInput, ChildOf, InheritedVisibility, Text};
        use Stroke::*;

        let ground =
            |w: &World, x| Vec3::new(x, runtime(w).world().terrain().unwrap().surface().height(x, 195.).unwrap(), 195.);
        let cursor = |w: &mut World, x| {
            let (cam, tf) =
                w.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
            let pos = cam.world_to_viewport(tf, ground(w, x)).unwrap();
            assert!(cam.logical_viewport_rect().unwrap().contains(pos));
            pos
        };
        *stage = match *stage {
            Ready => {
                if w.resource::<LiveBrainPresentationFrameResource>().current.authoritative_world_tick.raw() < 4
                    || w.contains_resource::<island::Opening>()
                {
                    return;
                }
                let mut controls = w.resource_mut::<Controls>();
                controls.focused = true;
                controls.at = OFF_VIEWPORT;
                Open
            }
            Open => {
                assert!(!captures_input_state(w.resource::<MenuState>()));
                let center = ground(w, 89.);
                aim(w, center, Vec3::new(0., 25., 4.));
                w.resource_mut::<Controls>().tap(KeyCode::F9);
                Layout
            }
            Layout => {
                assert!(w.resource::<Tray>().active());
                Paths // PostUpdate draws and lays out the tray.
            }
            Paths => {
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (_, parent, _) = w
                    .query::<(&Text, &ChildOf, &InheritedVisibility)>()
                    .iter(w)
                    .find(|(text, _, v)| v.get() && text.0 == "Paths")
                    .expect("visible Paths tab");
                let pose = w.get::<bevy::ui::UiGlobalTransform>(parent.parent()).unwrap();
                let pos = pose.affine().transform_point2(Vec2::ZERO) / scale;
                w.resource_mut::<Controls>().click(pos);
                Lift
            }
            Lift => {
                w.resource_mut::<Controls>().button = None;
                Press
            }
            Press => {
                assert!(!runtime(w).world().village_snapshot().terrain.finish.contains_key(&at(86., 195.)));
                let pos = cursor(w, 86.);
                w.resource_mut::<Controls>().click(pos);
                Release
            }
            Release => {
                let village = runtime(w).world().village_snapshot();
                let finish = &village.terrain.finish;
                assert!(w.resource::<Tray>().active());
                assert!(w.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left));
                assert_eq!(finish.get(&at(86., 195.)), Some(&1));
                assert!(!finish.contains_key(&at(92., 195.)));
                w.resource::<super::ClosingPath>().0.set(finish.clone()).unwrap();
                // First delivers the far release. PreUpdate must capture it before Shaper can sweep the gap.
                let pos = cursor(w, 92.);
                let mut controls = w.resource_mut::<Controls>();
                controls.at = pos;
                controls.button = None;
                controls.request_native_close = true;
                Closing
            }
            Closing => {
                let expected = w.resource::<super::ClosingPath>().0.get().unwrap();
                assert_eq!(
                    &runtime(w).world().village_snapshot().terrain.finish,
                    expected,
                    "path extended during quit"
                );
                Closing
            }
        };
    }

    fn lift_resident(w: &mut World, entity: WorldEntityId) -> (Vec3f, Tick) {
        let out = w.resource_scope(|w, mut frame: Mut<LiveBrainPresentationFrameResource>| {
            let mut owner = w.non_send_mut::<ProductionGpuBrainRuntimeResource>();
            let raised = owner.runtime.begin_player_hold(entity).unwrap();
            let tick = owner.runtime.world().tick();
            frame.refresh_world_objects(owner.runtime.world());
            (raised, tick)
        });
        w.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
        w.resource_mut::<god_hand::HandInteraction>().pin(entity);
        out
    }

    fn aim(world: &mut World, at: Vec3, offset: Vec3) {
        world.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
        if let Some(mut dock) = world.get_resource_mut::<care_dock::State>() {
            dock.hand_focus = None;
            dock.framing = None;
        }
        if let Some(mut glide) = world.get_resource_mut::<island_map::Glide>() {
            glide.cancel();
        }
        let (mut tf, mut projection, mut view) = world
            .query::<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>()
            .single_mut(world)
            .unwrap();
        *tf = Transform::from_translation(at + offset).looking_at(at, Vec3::Y);
        *projection =
            Projection::Perspective(PerspectiveProjection { fov: 0.68, near: 0.08, far: 2600.0, ..default() });
        view.mode = Fvr03ProductionVoxelCameraMode::Orbit;
    }

    fn find_drop_target(world: &HeadlessWorld, saved_ground: Vec3f) -> Vec3 {
        let terrain = world.terrain().expect("island terrain");
        let surface = terrain.surface();
        let valid_site = |x: f32, z: f32| -> Option<Vec3f> {
            if !terrain.walkable(x, z) || world.island_water_at(x, z).is_some() {
                return None;
            }
            let cand = Vec3f::new(x, surface.height(x, z)?, z);
            world.clone().move_player_hold(cand).is_ok().then_some(cand)
        };
        for radius in [1.5_f32, 2.2, 3.0, 4.0, 5.5] {
            for step in 0..24 {
                let angle = step as f32 * std::f32::consts::TAU / 24.0;
                let (x, z) = (saved_ground.x + radius * angle.cos(), saved_ground.z + radius * angle.sin());
                let Some(center) = valid_site(x, z) else { continue };
                if ![(0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)]
                    .into_iter()
                    .all(|(dx, dz)| valid_site(x + dx, z + dz).is_some())
                {
                    continue;
                }
                let dest = Vec3::new(center.x, center.y, center.z);
                let eye = dest + DROP_CAMERA_OFFSET;
                let dir = (dest - eye).normalize();
                if surface
                    .ray_hit(Vec3f::new(eye.x, eye.y, eye.z), Vec3f::new(dir.x, dir.y, dir.z), 100.0)
                    .is_some_and(|h| Vec3::new(h.x, h.y, h.z).distance(dest) <= 0.05)
                {
                    return dest;
                }
            }
        }
        panic!("no unobstructed walkable landing spot near {saved_ground:?}");
    }

    fn open_hidden_app(session: &Path, reload: bool) -> (App, crate::ProductionVoxelLaunchSummary, PathBuf) {
        let mut launch =
            crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path())
                .unwrap();
        launch.app_launch.start_paused = !reload;
        launch.world_source = crate::ProductionWorldSource::NewGame { seed: HELD_SEED };
        launch.require_gpu = true;
        launch.ui_settings_path = Some(session.join("ui.json"));
        launch.smoke_seconds = Some(600);
        launch.run_mode = Some(crate::ProductionRunMode::OneX);
        let save_path = launch.canonical_new_game_save_path().unwrap();
        let assets = session.join("assets");
        if reload {
            launch.world_source = crate::ProductionWorldSource::LoadExisting;
            launch.resume_island(HELD_SEED).unwrap();
            assert_eq!(launch.world_source, crate::ProductionWorldSource::Resume { seed: HELD_SEED });
            assert!(same_path(&launch.app_launch.save_path, &save_path));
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
        let (mut app, summary) = build_production_voxel_frontend_app_shell(&launch).unwrap();
        assert!(same_path(&summary.save_path, &save_path));
        assert!(is_within(&summary.save_path, session) && is_within(&summary.asset_root, session));
        assert!(is_within(&summary.ui_settings_path, session) && is_within(&summary.player_settings_path, session));
        {
            let world = app.world_mut();
            let mut win = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
            win.visible = false;
            win.focused = false;
            win.mode = WindowMode::Windowed;
        }
        (app, summary, save_path)
    }

    fn assert_preserved_restored_hold(w: &World, receipt: &HeldReceipt, phase: &str) {
        assert!(paused(w), "{phase}: restored paused save should stay paused");
        let live = runtime(w).world();
        assert_eq!(live.tick(), receipt.saved_tick, "{phase}: tick advanced unexpectedly");
        assert_eq!(live.player_held_object(), Some(receipt.entity_id), "{phase}: hidden drop of held newborn");
        let hand = w.resource::<god_hand::HandInteraction>();
        assert_eq!(hand.held, Some(receipt.entity_id), "{phase}: hand lost restored hold");
        assert_eq!(hand.placement_valid, None, "{phase}: restored hold should stay stationary");
        assert_eq!(hand.carry_hint(), Some("Click clear ground to set down."));
        assert_eq!(
            vec3f_bits(live.entity(receipt.entity_id).unwrap().position),
            receipt.raised_position_bits,
            "{phase}: restored hold position shifted before drag"
        );
    }

    fn assert_released_native_close_state(w: &World, receipt: &HeldReceipt, phase: &str) {
        assert!(paused(w), "{phase}: reopened native-close save should stay paused");
        let live = runtime(w).world();
        assert_eq!(live.tick(), receipt.saved_tick, "{phase}: tick advanced unexpectedly");
        assert_eq!(live.player_held_object(), None, "{phase}: native-close save retained a stuck hold");
        let hand = w.resource::<god_hand::HandInteraction>();
        assert_eq!(hand.held, None, "{phase}: hand retained ghost hold after native close");
        assert_eq!(hand.placement_valid, None, "{phase}: placement ring should be clear after native close");
        assert_eq!(hand.carry_hint(), None, "{phase}: carry hint should be clear after native close");
        let pos = live.entity(receipt.entity_id).expect("reopened newborn entity").position;
        assert_eq!(
            vec3f_bits(pos),
            receipt.saved_ground_bits,
            "{phase}: reopened newborn placement diverged from native-close ground"
        );
        assert_ne!(
            vec3f_bits(pos),
            receipt.raised_position_bits,
            "{phase}: reopened newborn stayed airborne after native close"
        );
        let terrain = live.terrain().expect("island terrain");
        let ground_y = terrain.surface().height(pos.x, pos.z).expect("reopened ground height");
        assert!(
            terrain.walkable(pos.x, pos.z) && (pos.y - ground_y).abs() <= 0.001,
            "{phase}: reopened newborn is not grounded on walkable terrain"
        );
    }

    fn verify_restored_checkpoint(w: &mut World, receipt: &HeldReceipt) -> u64 {
        let restored =
            w.non_send_mut::<ProductionGpuBrainRuntimeResource>().runtime.capture_portable_checkpoint().unwrap();
        assert_eq!(restored.world.tick, receipt.saved_tick);
        assert_eq!(digest(&restored.world), receipt.world_digest, "restored world diverged from QuickSave");
        assert_eq!(restored.creatures.len(), receipt.creature_digests.len());
        for ((expected_id, expected_digest), actual) in receipt.creature_digests.iter().zip(&restored.creatures) {
            assert_eq!(actual.organism_id, *expected_id);
            assert_eq!(digest(actual), *expected_digest, "restored GPU creature {expected_id:?} diverged");
        }
        assert_eq!(digest(&restored.assets), receipt.assets_digest, "restored GPU checkpoint assets diverged");

        let rt = runtime(w);
        let live = rt.world();
        let record = live.organism_registry().get(receipt.organism_id).expect("restored newborn");
        assert!(record.lifecycle().is_alive() && record.birth_tick() > Tick::ZERO);
        assert_eq!(record.world_entity_id(), receipt.entity_id);
        assert_eq!(record.archive().birth_manifest_digest(), Some(receipt.birth_manifest_digest));
        assert_eq!(rt.archive_birth_manifest(receipt.organism_id), Some(receipt.birth_manifest_digest));
        assert_eq!(live.entity(receipt.entity_id).unwrap().label, NEWBORN_NAME);
        assert!(live.last_player_care(receipt.organism_id).is_some());
        assert!(live.last_player_familiarity(receipt.organism_id).is_some());
        assert!(live.island_dressing_state().unwrap().clay_forms.contains_key(&receipt.organism_id.raw()));
        let nb_brain = restored
            .creatures
            .iter()
            .find(|c| c.organism_id == receipt.organism_id)
            .unwrap()
            .gpu_brain
            .as_ref()
            .unwrap();
        assert!(nb_brain.learning_transaction_generation > 0 && nb_brain.exact_cognitive_state.is_some());
        nb_brain.learning_transaction_generation
    }

    fn drive_save(w: &mut World) {
        assert_gpu_authority(w);
        w.resource_scope(|w, mut state: Mut<SaveDriver>| {
            state.frames += 1;
            assert!(
                state.started.elapsed() < TIMEOUT,
                "held save stuck in {:?} at tick {} (action={}, error={:?})",
                state.stage,
                runtime(w).world().tick().raw(),
                w.resource::<Fvr05ProductionUxStateResource>().last_action,
                w.resource::<Fvr05ProductionUxStateResource>().last_error,
            );
            let next = match state.stage {
                SaveStage::Unpause => {
                    if state.frames < 2 {
                        return;
                    }
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    SaveStage::HatchAndLearn
                }
                SaveStage::HatchAndLearn => {
                    if state.newborn.is_none() {
                        let born =
                            runtime(w).world().organism_registry().iter().find(|r| r.birth_tick() > Tick::ZERO).map(
                                |r| {
                                    (
                                        r.organism_id(),
                                        r.world_entity_id(),
                                        r.birth_tick(),
                                        r.archive().birth_manifest_digest().expect("newborn birth manifest"),
                                    )
                                },
                            );
                        let Some((org, entity, birth_tick, birth_digest)) = born else { return };
                        assert_eq!(runtime(w).archive_birth_manifest(org), Some(birth_digest));
                        assert_eq!(runtime(w).residency_summary().resident_count, 5);
                        let dressing = runtime(w).world().island_dressing_state().unwrap();
                        assert!(!dressing.eggs.contains_key(&state.ball.raw()));
                        assert_eq!(dressing.clay_forms.get(&org.raw()), Some(&state.design));
                        let (pos, now_tick) =
                            (runtime(w).world().entity(entity).unwrap().position, runtime(w).world().tick().raw());
                        let mut owner = w.non_send_mut::<ProductionGpuBrainRuntimeResource>();
                        owner.runtime.rename_player_creature(entity, NEWBORN_NAME).unwrap();
                        owner.runtime.provide_player_care(org, pos, true).unwrap();
                        state.newborn =
                            Some(NewbornMeta { org, entity, birth_tick, birth_digest, care_queued_tick: now_tick });
                    }
                    let nb = state.newborn.unwrap();
                    let rt = runtime(w);
                    state.learned |= rt.last_learning_receipts().iter().any(|r| r.handle.organism_id() == nb.org);
                    let tick = rt.world().tick().raw();
                    let has_care = rt.world().last_player_care(nb.org).is_some()
                        && rt.world().last_player_familiarity(nb.org).is_some();
                    if !has_care && tick >= nb.care_queued_tick + 2 && !state.care_retried {
                        let pos = rt.world().entity(nb.entity).unwrap().position;
                        w.non_send_mut::<ProductionGpuBrainRuntimeResource>()
                            .runtime
                            .provide_player_care(nb.org, pos, false)
                            .unwrap();
                        state.care_retried = true;
                    }
                    if tick < nb.birth_tick.raw() + 3 || tick < nb.care_queued_tick + 2 || !state.learned || !has_care {
                        return;
                    }
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    SaveStage::WaitPause
                }
                SaveStage::WaitPause => {
                    if !paused(w) {
                        return;
                    }
                    assert!(!is_open(w.resource::<MenuState>()));
                    let nb = state.newborn.unwrap();
                    let (raised, hold_tick) = lift_resident(w, nb.entity);
                    assert_eq!(runtime(w).world().player_held_object(), Some(nb.entity));
                    assert_eq!(runtime(w).world().entity(nb.entity).unwrap().position, raised);
                    state.hold_tick = Some(hold_tick);
                    // Trigger real QuickSave (KeyS) while paused and holding without opening the menu.
                    w.resource_mut::<Controls>().tap(KeyCode::KeyS);
                    SaveStage::WaitSave
                }
                SaveStage::WaitSave => {
                    use crate::GpuManualCheckpointStatus::*;
                    let (nb, hold_tick) = (state.newborn.unwrap(), state.hold_tick.unwrap());
                    assert!(paused(w) && runtime(w).world().tick() == hold_tick && !is_open(w.resource::<MenuState>()));
                    assert_eq!(runtime(w).world().player_held_object(), Some(nb.entity));
                    assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(nb.entity));
                    assert!(
                        w.resource::<Fvr05ProductionUxStateResource>().last_error.is_none(),
                        "paused held QuickSave reported UX error: {:?}",
                        w.resource::<Fvr05ProductionUxStateResource>().last_error
                    );
                    let (destination, checkpoint_tick) = match runtime(w).manual_checkpoint_status() {
                        Idle | Queued { .. } => return,
                        Failed { message, .. } => panic!("paused held QuickSave failed: {message}"),
                        Complete { destination, checkpoint_tick } => {
                            if !runtime(w).persistence_idle_for_shutdown() {
                                return;
                            }
                            (destination.clone(), *checkpoint_tick)
                        }
                    };
                    assert!(same_path(&destination, &state.save_path));
                    assert_eq!(checkpoint_tick, hold_tick);
                    let (_, verified) =
                        crate::GpuDurableSaveManifest::open_loaded(&destination, &state.asset_root).unwrap();
                    assert!(verified.authority_generation().is_some());
                    let saved = &verified.save;
                    assert_eq!(saved.world.tick, hold_tick);
                    assert_eq!(saved.creatures.len(), 5);
                    assert_eq!(saved.config.brain_class, BrainScaleTier::Standard2048);
                    let hold = saved.world.player_hold.as_ref().expect("saved player_hold for newborn");
                    assert_eq!(hold.object_id, nb.entity);
                    assert!(saved.creatures.iter().all(|c| {
                        c.gpu_brain
                            .as_ref()
                            .is_some_and(|b| b.exact_cognitive_state.is_some() && b.checkpoint_tick == hold_tick)
                    }));
                    let nb_brain =
                        saved.creatures.iter().find(|c| c.organism_id == nb.org).unwrap().gpu_brain.as_ref().unwrap();
                    assert!(nb_brain.learning_transaction_generation > 0 && nb_brain.life_statistics.is_some());
                    let live = runtime(w).world();
                    let receipt = HeldReceipt {
                        organism_id: nb.org,
                        entity_id: nb.entity,
                        birth_manifest_digest: nb.birth_digest,
                        saved_tick: saved.world.tick,
                        saved_ground_bits: vec3f_bits(hold.last_ground),
                        raised_position_bits: vec3f_bits(live.entity(nb.entity).unwrap().position),
                        canonical_digest: live.canonical_signature_digest().unwrap(),
                        world_digest: digest(&saved.world),
                        creature_digests: saved.creatures.iter().map(|c| (c.organism_id, digest(c))).collect(),
                        assets_digest: digest(&saved.assets),
                    };
                    std::fs::write(
                        state.session.join("held-receipt.json"),
                        serde_json::to_vec_pretty(&receipt).unwrap(),
                    )
                    .unwrap();
                    eprintln!(
                        "Saved paused GPU QuickSave holding newborn {:?} ({:?}) at tick {} (learning_tx={}).",
                        nb.org,
                        nb.entity,
                        hold_tick.raw(),
                        nb_brain.learning_transaction_generation
                    );
                    w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                    w.write_message(AppExit::Success);
                    return;
                }
            };
            state.stage = next;
        });
    }

    fn observe_held_native_close(w: &mut World) {
        let (stage, save_path, entity_id, close_tick, expected_ground_bits) = {
            let state = w.resource::<ReloadDriver>();
            (
                state.stage,
                state.save_path.clone(),
                state.receipt.entity_id,
                state.native_close_tick,
                state.native_close_ground_bits,
            )
        };
        if stage != ReloadStage::WaitNativeClose {
            return;
        }
        let menu = w.resource::<MenuState>();
        if matches!(menu.screen, Screen::QuitFailed | Screen::QuitStopped) {
            let ux = w.resource::<Fvr05ProductionUxStateResource>();
            panic!(
                "held newborn native close entered {:?} (action={}, error={:?})",
                menu.screen, ux.last_action, ux.last_error
            );
        }
        let Some(QuitRequest::Checkpoint { destination, tick }) = &menu.quit else {
            return;
        };
        let close_tick = close_tick.expect("pre-close tick");
        let expected_ground_bits = expected_ground_bits.expect("pre-close ground");
        assert_eq!(menu.screen, Screen::QuitSaving, "native close must enter QuitSaving while checkpoint runs");
        assert!(same_path(destination, &save_path), "native close targeted unexpected save path");
        assert_eq!(*tick, close_tick, "native close queued checkpoint at unexpected tick");
        assert!(
            w.resource::<Fvr05ProductionUxStateResource>().last_error.is_none(),
            "native close reported UX error: {:?}",
            w.resource::<Fvr05ProductionUxStateResource>().last_error
        );
        let live = runtime(w).world();
        assert_eq!(live.player_held_object(), None, "native close must release active held newborn before saving");
        let hand = w.resource::<god_hand::HandInteraction>();
        assert_eq!(hand.held, None, "hand must clear released newborn hold on native close");
        assert_eq!(hand.carry_hint(), None, "carry hint must clear after native close release");
        assert_eq!(
            vec3f_bits(live.entity(entity_id).unwrap().position),
            expected_ground_bits,
            "native close must place released newborn at hold.last_ground"
        );
        let canonical = live.canonical_signature_digest().unwrap();
        let tracker = w.resource::<NativeCloseTracker>().clone();
        let mut out = tracker.0.lock().unwrap();
        if let Some(previous) = out.post_release_canonical_digest {
            assert_eq!(canonical, previous, "post-release canonical signature drifted while QuitSaving was active");
        } else {
            out.post_release_canonical_digest = Some(canonical);
        }
        out.saw_quit_checkpoint = true;
    }

    fn drive_reload(w: &mut World) {
        assert_gpu_authority(w);
        w.resource_scope(|w, mut state: Mut<ReloadDriver>| {
            state.frames += 1;
            assert!(
                state.started.elapsed() < TIMEOUT,
                "held reload stuck in {:?} at tick {} (action={}, error={:?})",
                state.stage,
                runtime(w).world().tick().raw(),
                w.resource::<Fvr05ProductionUxStateResource>().last_action,
                w.resource::<Fvr05ProductionUxStateResource>().last_error,
            );
            let saved_tick = state.receipt.saved_tick;
            let next = match state.stage {
                ReloadStage::OpeningMenu => {
                    assert!(is_open(w.resource::<MenuState>()), "opening menu must remain open until dismissed");
                    assert_preserved_restored_hold(w, &state.receipt, "unfocused opening menu");
                    assert_eq!(runtime(w).world().canonical_signature_digest().unwrap(), state.receipt.canonical_digest);
                    let island_ready = w.get_resource::<island::IslandAssets>().is_some_and(|a| a.spawned);
                    let first_light =
                        w.query_filtered::<&Name, With<ImageNode>>().iter(w).any(|n| n.as_str() == "First light");
                    if !island_ready || first_light || !runtime(w).persistence_idle_for_shutdown() {
                        return;
                    }
                    state.opening_frames += 1;
                    if state.opening_frames < 3 {
                        return;
                    }
                    verify_restored_checkpoint(w, &state.receipt);
                    let mut controls = w.resource_mut::<Controls>();
                    controls.focused = true;
                    controls.at = state.initial_cursor;
                    controls.tap(KeyCode::Escape);
                    ReloadStage::EnterGameplay
                }
                ReloadStage::EnterGameplay => {
                    assert_preserved_restored_hold(w, &state.receipt, "entering focused gameplay");
                    if captures_input_state(w.resource::<MenuState>()) {
                        return;
                    }
                    state.gameplay_frames += 1;
                    if state.gameplay_frames < 2 {
                        return;
                    }
                    let target = find_drop_target(runtime(w).world(), vec3f_from_bits(state.receipt.saved_ground_bits));
                    aim(w, target, DROP_CAMERA_OFFSET);
                    state.drop_target = Some(target);
                    ReloadStage::AimDrop
                }
                ReloadStage::AimDrop => {
                    assert_preserved_restored_hold(w, &state.receipt, "settling camera before drag");
                    if state.frames < 3 {
                        return;
                    }
                    let (cam, tf) = w
                        .query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>()
                        .single(w)
                        .unwrap();
                    let drop_cursor = cam.world_to_viewport(tf, state.drop_target.unwrap()).unwrap();
                    assert!(drop_cursor.distance(state.initial_cursor) >= 12.0);
                    state.drop_cursor = Some(drop_cursor);
                    w.resource_mut::<Controls>().at = drop_cursor;
                    ReloadStage::MoveToDrop
                }
                ReloadStage::MoveToDrop => {
                    assert!(paused(w) && runtime(w).world().player_held_object() == Some(state.receipt.entity_id));
                    let hand = w.resource::<god_hand::HandInteraction>();
                    assert_eq!(hand.held, Some(state.receipt.entity_id));
                    if hand.placement_valid != Some(true) {
                        return;
                    }
                    let live = runtime(w).world();
                    let (pos, drop) =
                        (live.entity(state.receipt.entity_id).unwrap().position, state.drop_target.unwrap());
                    let ground_y = live.terrain().unwrap().surface().height(pos.x, pos.z).unwrap();
                    assert!(
                        Vec2::new(pos.x - drop.x, pos.z - drop.z).length() < 0.25
                            && (pos.y - (ground_y + 1.3)).abs() < 0.02
                            && (pos.y - (drop.y + 1.3)).abs() < 0.15
                    );
                    w.resource_mut::<Controls>().click(state.drop_cursor.unwrap());
                    ReloadStage::Release
                }
                ReloadStage::Release => {
                    if runtime(w).world().player_held_object().is_some() {
                        return;
                    }
                    w.resource_mut::<Controls>().button = None;
                    assert_eq!(w.resource::<god_hand::HandInteraction>().held, None);
                    let live = runtime(w).world();
                    let (pos, drop) =
                        (live.entity(state.receipt.entity_id).unwrap().position, state.drop_target.unwrap());
                    let ground_y = live.terrain().unwrap().surface().height(pos.x, pos.z).unwrap();
                    assert!(Vec2::new(pos.x - drop.x, pos.z - drop.z).length() < 0.25 && (pos.y - ground_y).abs() < 0.02);
                    assert_eq!(
                        w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id),
                        Some(state.receipt.entity_id)
                    );
                    let record = live.organism_registry().get(state.receipt.organism_id).unwrap();
                    assert!(record.lifecycle().is_alive());
                    assert_eq!(record.archive().birth_manifest_digest(), Some(state.receipt.birth_manifest_digest));
                    ReloadStage::UnpauseAfterRelease
                }
                ReloadStage::UnpauseAfterRelease => {
                    if state.frames < 2 {
                        return;
                    }
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    ReloadStage::TickAfterRelease
                }
                ReloadStage::TickAfterRelease => {
                    if paused(w) || runtime(w).world().tick().raw() < saved_tick.raw() + 2 {
                        return;
                    }
                    let patch = runtime(w)
                        .last_sealed_patches()
                        .iter()
                        .find(|p| p.header().organism_id == state.receipt.organism_id)
                        .expect("sealed GPU patch for released newborn");
                    assert!(patch.header().world_tick > saved_tick && patch.decision().neural_evidence().is_ok());
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    ReloadStage::WaitPauseForMenuTest
                }
                ReloadStage::WaitPauseForMenuTest => {
                    if !paused(w) {
                        return;
                    }
                    assert!(!is_open(w.resource::<MenuState>()));
                    lift_resident(w, state.receipt.entity_id);
                    w.resource_mut::<Controls>().at = OFF_VIEWPORT;
                    ReloadStage::OpenMenuInterrupt
                }
                ReloadStage::OpenMenuInterrupt => {
                    if state.frames == 1 {
                        assert!(!is_open(w.resource::<MenuState>()));
                        assert_eq!(runtime(w).world().player_held_object(), Some(state.receipt.entity_id));
                        assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(state.receipt.entity_id));
                        // Menu interruption after entering gameplay intentionally releases an active hold.
                        w.resource_mut::<Controls>().tap(KeyCode::Escape);
                        return;
                    }
                    if !is_open(w.resource::<MenuState>()) {
                        return;
                    }
                    assert_eq!(runtime(w).world().player_held_object(), None);
                    assert_eq!(w.resource::<god_hand::HandInteraction>().held, None);
                    eprintln!(
                        "Verified fresh-process GPU held newborn {:?} ({:?}) recovery, no opening drop, valid release, post-release GPU ticks, and post-gameplay menu release.",
                        state.receipt.organism_id, state.receipt.entity_id
                    );
                    std::fs::write(state.session.join("reload-passed"), b"passed").unwrap();
                    ReloadStage::CloseMenuForNativeClose
                }
                ReloadStage::CloseMenuForNativeClose => {
                    assert!(paused(w), "menu reopen before native close should stay paused");
                    if state.frames == 1 {
                        return;
                    }
                    if state.frames == 2 {
                        assert!(is_open(w.resource::<MenuState>()), "menu should stay open before closing");
                        w.resource_mut::<Controls>().tap(KeyCode::Escape);
                        return;
                    }
                    if captures_input_state(w.resource::<MenuState>()) {
                        return;
                    }
                    assert!(!is_open(w.resource::<MenuState>()));
                    let (raised, close_tick) = lift_resident(w, state.receipt.entity_id);
                    assert_eq!(runtime(w).world().player_held_object(), Some(state.receipt.entity_id));
                    assert_eq!(runtime(w).world().entity(state.receipt.entity_id).unwrap().position, raised);
                    assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(state.receipt.entity_id));
                    state.native_close_tick = Some(close_tick);
                    state.native_close_raised_bits = Some(vec3f_bits(raised));
                    let mut controls = w.resource_mut::<Controls>();
                    controls.at = OFF_VIEWPORT;
                    controls.tap(KeyCode::KeyS);
                    ReloadStage::WaitPreCloseQuickSave
                }
                ReloadStage::WaitPreCloseQuickSave => {
                    use crate::GpuManualCheckpointStatus::*;
                    let close_tick = state.native_close_tick.unwrap();
                    let raised_bits = state.native_close_raised_bits.unwrap();
                    assert!(paused(w) && runtime(w).world().tick() == close_tick && !is_open(w.resource::<MenuState>()));
                    assert_eq!(runtime(w).world().player_held_object(), Some(state.receipt.entity_id));
                    assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(state.receipt.entity_id));
                    assert_eq!(
                        vec3f_bits(runtime(w).world().entity(state.receipt.entity_id).unwrap().position),
                        raised_bits
                    );
                    assert!(
                        w.resource::<Fvr05ProductionUxStateResource>().last_error.is_none(),
                        "pre-close held QuickSave reported UX error: {:?}",
                        w.resource::<Fvr05ProductionUxStateResource>().last_error
                    );
                    let (destination, checkpoint_tick) = match runtime(w).manual_checkpoint_status() {
                        Idle | Queued { .. } => return,
                        Failed { message, .. } => panic!("pre-close held QuickSave failed: {message}"),
                        Complete { destination, checkpoint_tick } => {
                            if !runtime(w).persistence_idle_for_shutdown() {
                                return;
                            }
                            (destination.clone(), *checkpoint_tick)
                        }
                    };
                    assert!(same_path(&destination, &state.save_path));
                    assert_eq!(checkpoint_tick, close_tick);
                    let (_, verified) =
                        crate::GpuDurableSaveManifest::open_loaded(&destination, &state.asset_root).unwrap();
                    let pre_close_gen = verified.authority_generation().expect("pre-close quicksave generation");
                    let saved = &verified.save;
                    assert_eq!(saved.world.tick, close_tick);
                    assert_eq!(saved.creatures.len(), 5);
                    assert_eq!(saved.config.brain_class, BrainScaleTier::Standard2048);
                    let hold = saved.world.player_hold.as_ref().expect("pre-close QuickSave must persist held newborn");
                    assert_eq!(hold.object_id, state.receipt.entity_id);
                    let ground_bits = vec3f_bits(hold.last_ground);
                    assert_ne!(ground_bits, raised_bits);
                    let nb_brain = saved
                        .creatures
                        .iter()
                        .find(|c| c.organism_id == state.receipt.organism_id)
                        .unwrap()
                        .gpu_brain
                        .as_ref()
                        .unwrap();
                    assert!(nb_brain.learning_transaction_generation > 0 && nb_brain.exact_cognitive_state.is_some());
                    state.native_close_ground_bits = Some(ground_bits);
                    {
                        let tracker = w.resource::<NativeCloseTracker>().clone();
                        let mut out = tracker.0.lock().unwrap();
                        out.pre_close_tick = Some(close_tick);
                        out.pre_close_quicksave_gen = Some(pre_close_gen);
                        out.pre_close_learning_tx = Some(nb_brain.learning_transaction_generation);
                        out.expected_ground_bits = Some(ground_bits);
                        out.pre_close_raised_bits = Some(raised_bits);
                    }
                    // Trigger the real WindowCloseRequested flow while the newborn is still held.
                    w.resource_mut::<Controls>().request_native_close = true;
                    ReloadStage::WaitNativeClose
                }
                ReloadStage::WaitNativeClose => {
                    let close_tick = state.native_close_tick.unwrap();
                    let ground_bits = state.native_close_ground_bits.unwrap();
                    assert!(paused(w) && runtime(w).world().tick() == close_tick);
                    let menu = w.resource::<MenuState>();
                    assert!(
                        !matches!(menu.screen, Screen::QuitFailed | Screen::QuitStopped),
                        "held newborn native close failed on {:?}",
                        menu.screen
                    );
                    assert!(
                        w.resource::<Fvr05ProductionUxStateResource>().last_error.is_none(),
                        "held newborn native close reported UX error: {:?}",
                        w.resource::<Fvr05ProductionUxStateResource>().last_error
                    );
                    let saw_checkpoint = w.resource::<NativeCloseTracker>().0.lock().unwrap().saw_quit_checkpoint;
                    if saw_checkpoint {
                        assert_eq!(menu.screen, Screen::QuitSaving);
                        assert_eq!(runtime(w).world().player_held_object(), None);
                        assert_eq!(w.resource::<god_hand::HandInteraction>().held, None);
                        assert_eq!(
                            vec3f_bits(runtime(w).world().entity(state.receipt.entity_id).unwrap().position),
                            ground_bits
                        );
                        if runtime(w).persistence_idle_for_shutdown()
                            && matches!(
                                runtime(w).manual_checkpoint_status(),
                                crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick }
                                    if same_path(destination, &state.save_path) && *checkpoint_tick == close_tick
                            )
                        {
                            w.resource::<NativeCloseTracker>().0.lock().unwrap().quit_completed_cleanly = true;
                            w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                        }
                    }
                    return;
                }
            };
            state.stage = next;
            state.frames = 0;
        });
    }

    fn drive_native_close_reopen(w: &mut World) {
        assert_gpu_authority(w);
        w.resource_scope(|w, mut state: Mut<NativeCloseReopenDriver>| {
            assert!(
                state.started.elapsed() < TIMEOUT,
                "held native-close reopen stuck in {:?} at tick {} (action={}, error={:?})",
                state.stage,
                runtime(w).world().tick().raw(),
                w.resource::<Fvr05ProductionUxStateResource>().last_action,
                w.resource::<Fvr05ProductionUxStateResource>().last_error,
            );
            let saved_tick = state.receipt.checkpoint.saved_tick;
            let next = match state.stage {
                ReopenStage::OpeningMenu => {
                    assert!(is_open(w.resource::<MenuState>()), "opening menu must remain open until dismissed");
                    assert_released_native_close_state(w, &state.receipt.checkpoint, "unfocused opening menu");
                    assert_eq!(
                        runtime(w).world().canonical_signature_digest().unwrap(),
                        state.receipt.checkpoint.canonical_digest
                    );
                    let island_ready = w.get_resource::<island::IslandAssets>().is_some_and(|a| a.spawned);
                    let first_light =
                        w.query_filtered::<&Name, With<ImageNode>>().iter(w).any(|n| n.as_str() == "First light");
                    if !island_ready || first_light || !runtime(w).persistence_idle_for_shutdown() {
                        return;
                    }
                    state.opening_frames += 1;
                    if state.opening_frames < 3 {
                        return;
                    }
                    let Some(card) = w.resource::<Shelf>().first_main_card(state.receipt.checkpoint.organism_id) else {
                        return;
                    };
                    assert!(same_path(&card.path, &state.save_path));
                    assert_eq!(card.digest, state.admitted_digest);
                    let restored_tx = verify_restored_checkpoint(w, &state.receipt.checkpoint);
                    assert!(
                        restored_tx >= state.receipt.expected_learning_tx,
                        "reopened newborn learning_tx regressed: {restored_tx} < {}",
                        state.receipt.expected_learning_tx
                    );
                    let mut controls = w.resource_mut::<Controls>();
                    controls.focused = true;
                    controls.at = OFF_VIEWPORT;
                    controls.tap(KeyCode::Escape);
                    ReopenStage::EnterGameplay
                }
                ReopenStage::EnterGameplay => {
                    assert_released_native_close_state(w, &state.receipt.checkpoint, "entering focused gameplay");
                    if captures_input_state(w.resource::<MenuState>()) {
                        return;
                    }
                    state.gameplay_frames += 1;
                    if state.gameplay_frames < 2 {
                        return;
                    }
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    ReopenStage::TickAfterReopen
                }
                ReopenStage::TickAfterReopen => {
                    if paused(w) || runtime(w).world().tick().raw() < saved_tick.raw() + 2 {
                        return;
                    }
                    let rt = runtime(w);
                    let live = rt.world();
                    assert_eq!(live.player_held_object(), None);
                    assert_eq!(w.resource::<god_hand::HandInteraction>().held, None);
                    assert!(
                        w.resource::<Fvr05ProductionUxStateResource>().last_error.is_none(),
                        "reopen after native close reported UX error: {:?}",
                        w.resource::<Fvr05ProductionUxStateResource>().last_error
                    );
                    let record = live
                        .organism_registry()
                        .get(state.receipt.checkpoint.organism_id)
                        .expect("reopened newborn record");
                    assert!(record.lifecycle().is_alive());
                    assert_eq!(
                        record.archive().birth_manifest_digest(),
                        Some(state.receipt.checkpoint.birth_manifest_digest)
                    );
                    assert_eq!(
                        rt.archive_birth_manifest(state.receipt.checkpoint.organism_id),
                        Some(state.receipt.checkpoint.birth_manifest_digest)
                    );
                    assert_eq!(live.entity(state.receipt.checkpoint.entity_id).unwrap().label, NEWBORN_NAME);
                    assert!(live.last_player_care(state.receipt.checkpoint.organism_id).is_some());
                    assert!(live.last_player_familiarity(state.receipt.checkpoint.organism_id).is_some());
                    assert!(live
                        .island_dressing_state()
                        .unwrap()
                        .clay_forms
                        .contains_key(&state.receipt.checkpoint.organism_id.raw()));
                    let patch = rt
                        .last_sealed_patches()
                        .iter()
                        .find(|p| p.header().organism_id == state.receipt.checkpoint.organism_id)
                        .expect("sealed GPU patch for reopened newborn after native close");
                    assert!(patch.header().world_tick > saved_tick && patch.decision().neural_evidence().is_ok());
                    let post_reopen_tick = live.tick().raw();
                    eprintln!(
                        "Verified fresh-process GPU reopen after held newborn native close {:?} ({:?}) at tick {} (final_gen={}, grounded_release=true, post_reopen_tick={}).",
                        state.receipt.checkpoint.organism_id,
                        state.receipt.checkpoint.entity_id,
                        saved_tick.raw(),
                        state.receipt.final_authority_generation,
                        post_reopen_tick
                    );
                    std::fs::write(state.session.join("native-close-reopen-passed"), b"passed").unwrap();
                    w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                    w.write_message(AppExit::Success);
                    return;
                }
            };
            state.stage = next;
        });
    }

    fn run_save_process(session: &Path) {
        let (mut app, summary, save_path) = open_hidden_app(session, false);
        let (ball, design) =
            app.world_mut().resource_scope(|world, mut frame: Mut<LiveBrainPresentationFrameResource>| {
                let mut owner = world.non_send_mut::<ProductionGpuBrainRuntimeResource>();
                let runtime = &mut owner.runtime;
                assert_eq!(runtime.world().tick(), Tick::ZERO);
                let village = runtime.world().village_snapshot();
                let studio = village.pieces.iter().find_map(|(&id, p)| (p.kind == "studio").then_some(id)).unwrap();
                let kiln = village
                    .pieces
                    .iter()
                    .find_map(|(&id, p)| (p.kind == "egg_incubator_cradle").then_some(id))
                    .unwrap();
                let mut design = CreatureBlueprint::preset_biped();
                design.auto_generate_variants();
                let design = Arc::new(design);
                let ball = runtime.create_studio_ball(studio, design.clone()).unwrap();
                assert!(runtime.load_station_ball(ball, kiln));
                assert!(runtime.fire_clay_ball(ball).unwrap());
                assert!(runtime.reserve_clay_ball(None));
                frame.refresh_world_objects(runtime.world());
                (ball, design)
            });
        let done = Finished::default();
        app.insert_resource(done.clone())
            .insert_resource(MenuState::default())
            .insert_resource(Controls { focused: true, at: OFF_VIEWPORT, ..default() })
            .insert_resource(SaveDriver {
                session: session.to_path_buf(),
                save_path,
                asset_root: summary.asset_root,
                ball,
                design,
                newborn: None,
                learned: false,
                care_retried: false,
                hold_tick: None,
                stage: SaveStage::Unpause,
                frames: 0,
                started: Instant::now(),
            })
            .add_systems(First, send_input.before(PickingSystems::Input))
            .add_systems(
                Update,
                drive_save
                    .after(ProductionVoxelPresentationSet::Input)
                    .before(ProductionVoxelPresentationSet::LiveGpuTick),
            )
            .add_systems(Last, clear_virtual_focus);
        assert!(app.run().is_success());
        assert!(done.0.load(Ordering::Relaxed), "held newborn save process exited before completing checkpoint");
    }

    fn run_reload_process(session: &Path) {
        let receipt: HeldReceipt =
            serde_json::from_slice(&std::fs::read(session.join("held-receipt.json")).unwrap()).unwrap();
        let (organism_id, entity_id, birth_manifest_digest) =
            (receipt.organism_id, receipt.entity_id, receipt.birth_manifest_digest);
        let (mut app, summary, save_path) = open_hidden_app(session, true);
        assert!(summary.diagnostics.authoritative && summary.real_save_loaded && !summary.mock_data_source);
        assert!(summary.ui_settings.paused, "paused QuickSave must persist paused launch settings");
        let asset_root = summary.asset_root.clone();
        let world = app.world_mut();
        assert!(is_open(world.resource::<MenuState>()), "fresh launch must keep the normal opening menu");
        assert_preserved_restored_hold(world, &receipt, "post-load before first frame");
        assert_eq!(runtime(world).world().canonical_signature_digest().unwrap(), receipt.canonical_digest);
        let initial_cursor = world.query_filtered::<&Window, With<PrimaryWindow>>().single(world).unwrap().size() * 0.5
            + Vec2::new(80.0, 0.0);
        let done = Finished::default();
        let tracker = NativeCloseTracker::default();
        app.insert_resource(done.clone())
            .insert_resource(tracker.clone())
            .insert_resource(Controls { focused: false, at: initial_cursor, ..default() })
            .insert_resource(ReloadDriver {
                session: session.to_path_buf(),
                save_path: save_path.clone(),
                asset_root: asset_root.clone(),
                receipt,
                initial_cursor,
                opening_frames: 0,
                gameplay_frames: 0,
                drop_target: None,
                drop_cursor: None,
                native_close_tick: None,
                native_close_raised_bits: None,
                native_close_ground_bits: None,
                stage: ReloadStage::OpeningMenu,
                frames: 0,
                started: Instant::now(),
            })
            .add_systems(First, send_input.before(PickingSystems::Input))
            .add_systems(PreUpdate, send_held_native_close.before(native_close::collect_requests))
            .add_systems(
                Update,
                observe_held_native_close
                    .in_set(ProductionVoxelPresentationSet::Input)
                    .after(handle_fvr05_production_ux_input)
                    .before(poll_quit),
            )
            .add_systems(
                Update,
                drive_reload
                    .after(ProductionVoxelPresentationSet::Input)
                    .before(ProductionVoxelPresentationSet::LiveGpuTick),
            )
            .add_systems(Last, clear_virtual_focus);
        assert!(app.run().is_success());
        assert!(done.0.load(Ordering::Relaxed), "held newborn reload process exited before finishing verification");

        let (
            close_tick,
            pre_close_gen,
            pre_close_tx,
            expected_ground_bits,
            pre_close_raised_bits,
            post_release_canonical,
        ) = {
            let outcome = tracker.0.lock().unwrap();
            assert!(
                outcome.saw_quit_checkpoint && outcome.quit_completed_cleanly,
                "native close exited without completing held-newborn quit checkpoint"
            );
            (
                outcome.pre_close_tick.unwrap(),
                outcome.pre_close_quicksave_gen.unwrap(),
                outcome.pre_close_learning_tx.unwrap(),
                outcome.expected_ground_bits.unwrap(),
                outcome.pre_close_raised_bits.unwrap(),
                outcome.post_release_canonical_digest.unwrap(),
            )
        };
        let (_, verified) = crate::GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
        let final_gen = verified.authority_generation().expect("native close final authority generation");
        assert!(
            final_gen > pre_close_gen,
            "native close did not publish a newer durable generation ({final_gen} <= {pre_close_gen})"
        );
        let saved = &verified.save;
        assert_eq!(saved.world.tick, close_tick);
        assert_eq!(saved.creatures.len(), 5);
        assert_eq!(saved.config.brain_class, BrainScaleTier::Standard2048);
        assert!(
            saved.world.player_hold.is_none(),
            "native close must persist safely released newborn, not an active hold"
        );
        let saved_obj =
            saved.world.objects.iter().find(|o| o.id == entity_id).expect("newborn object in native-close save");
        assert_eq!(
            vec3f_bits(saved_obj.position),
            expected_ground_bits,
            "native-close save newborn position diverged from released ground"
        );
        assert_ne!(vec3f_bits(saved_obj.position), pre_close_raised_bits);
        let restored_world = restore_gpu_checkpoint_world(saved);
        assert_eq!(restored_world.player_held_object(), None);
        assert_eq!(vec3f_bits(restored_world.entity(entity_id).unwrap().position), expected_ground_bits);
        assert_eq!(
            restored_world.canonical_signature_digest().unwrap(),
            post_release_canonical,
            "native-close checkpoint canonical signature diverged from post-release live world"
        );
        let nb_brain =
            saved.creatures.iter().find(|c| c.organism_id == organism_id).unwrap().gpu_brain.as_ref().unwrap();
        assert!(nb_brain.learning_transaction_generation >= pre_close_tx && nb_brain.life_statistics.is_some());
        let close_receipt = NativeCloseReceipt {
            checkpoint: HeldReceipt {
                organism_id,
                entity_id,
                birth_manifest_digest,
                saved_tick: saved.world.tick,
                saved_ground_bits: expected_ground_bits,
                raised_position_bits: pre_close_raised_bits,
                canonical_digest: post_release_canonical,
                world_digest: digest(&saved.world),
                creature_digests: saved.creatures.iter().map(|c| (c.organism_id, digest(c))).collect(),
                assets_digest: digest(&saved.assets),
            },
            save_content_digest: verified.digest.as_str().to_owned(),
            pre_close_quicksave_generation: pre_close_gen,
            final_authority_generation: final_gen,
            expected_learning_tx: nb_brain.learning_transaction_generation,
        };
        std::fs::write(session.join("native-close-receipt.json"), serde_json::to_vec_pretty(&close_receipt).unwrap())
            .unwrap();
        eprintln!(
            "Closed held newborn {:?} ({:?}) via native close at tick {} (pre_close_quicksave_gen={}, final_gen={}, learning_tx={}, released_to_ground=true).",
            organism_id,
            entity_id,
            close_tick.raw(),
            pre_close_gen,
            final_gen,
            nb_brain.learning_transaction_generation
        );
    }

    fn run_native_close_reopen_process(session: &Path) {
        let receipt: NativeCloseReceipt =
            serde_json::from_slice(&std::fs::read(session.join("native-close-receipt.json")).unwrap()).unwrap();
        assert!(receipt.final_authority_generation > receipt.pre_close_quicksave_generation);
        assert_ne!(receipt.checkpoint.saved_ground_bits, receipt.checkpoint.raised_position_bits);
        let (mut app, summary, save_path) = open_hidden_app(session, true);
        assert!(summary.diagnostics.authoritative && summary.real_save_loaded && !summary.mock_data_source);
        assert!(summary.ui_settings.paused, "native close must persist paused launch settings");
        let world = app.world_mut();
        assert!(
            is_open(world.resource::<MenuState>()),
            "fresh launch after native close must keep the normal opening menu"
        );
        // Read the actual shell handoff before any menu update. The prior process already verified this save.
        let admitted_digest =
            world.resource::<Shelf>().admitted_resume_digest(HELD_SEED, receipt.checkpoint.saved_tick);
        assert_eq!(admitted_digest.as_str(), receipt.save_content_digest);
        assert_released_native_close_state(world, &receipt.checkpoint, "post-load before first frame");
        assert_eq!(runtime(world).world().canonical_signature_digest().unwrap(), receipt.checkpoint.canonical_digest);
        let done = Finished::default();
        app.insert_resource(done.clone())
            .insert_resource(Controls { focused: false, at: OFF_VIEWPORT, ..default() })
            .insert_resource(NativeCloseReopenDriver {
                session: session.to_path_buf(),
                receipt,
                save_path,
                admitted_digest,
                opening_frames: 0,
                gameplay_frames: 0,
                stage: ReopenStage::OpeningMenu,
                started: Instant::now(),
            })
            .add_systems(First, send_input.before(PickingSystems::Input))
            .add_systems(
                Update,
                drive_native_close_reopen
                    .after(ProductionVoxelPresentationSet::Input)
                    .before(ProductionVoxelPresentationSet::LiveGpuTick),
            )
            .add_systems(Last, clear_virtual_focus);
        assert!(app.run().is_success());
        assert!(
            done.0.load(Ordering::Relaxed),
            "held newborn native-close reopen process exited before finishing verification"
        );
    }

    pub(super) fn run() {
        if let Some(session) = std::env::var_os(HELD_SESSION) {
            let session = PathBuf::from(session);
            if session.join("native-close-receipt.json").exists() {
                run_native_close_reopen_process(&session);
            } else if session.join("held-receipt.json").exists() {
                run_reload_process(&session);
            } else {
                run_save_process(&session);
            }
            return;
        }
        let scratch = private_session();
        let session = scratch.path();
        for phase in ["save", "reload", "native-close-reopen"] {
            run_child(
                session,
                HELD_SESSION,
                "paused_quicksave_held_newborn_recovers_in_fresh_gpu_process_without_opening_drop",
                phase,
            );
            assert!(session.join("held-receipt.json").is_file(), "missing held receipt after {phase}");
            if phase == "reload" {
                assert!(session.join("reload-passed").is_file(), "reload process exited without completion marker");
                assert!(
                    session.join("native-close-receipt.json").is_file(),
                    "missing native-close receipt after {phase}"
                );
            }
            if phase == "native-close-reopen" {
                assert!(
                    session.join("native-close-reopen-passed").is_file(),
                    "native-close reopen process exited without completion marker"
                );
            }
        }
    }

    fn private_session() -> alife_storage::TemporaryDirectory {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let session = scratch.path();
        std::fs::create_dir_all(session.join("config")).unwrap();
        std::fs::write(session.join("config/player_settings.json"), r#"{"gameplay":{"pause_on_focus_loss":false}}"#)
            .unwrap();
        scratch
    }

    fn run_child(session: &Path, variable: &str, selector: &str, phase: &str) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([selector, "--ignored", "--nocapture", "--test-threads=1"])
            .env(variable, session)
            .env("LOCALAPPDATA", session.join("local"))
            .env("APPDATA", session.join("roaming"))
            .env("ALIFE_SLM_PRIOR", "off")
            .env("ALIFE_NO_AUDIO", "1")
            .env_remove("ALIFE_GRAPHICS_CAPTURE_DIR")
            .env_remove("ALIFE_RENDER_BENCHMARK_PATH")
            .env_remove("ALIFE_ACTION_TRACE_PATH")
            .status()
            .unwrap();
        assert!(status.success(), "{selector} {phase} process failed at {}", session.display());
    }

    #[cfg(all(feature = "gpu-tests", any(windows, target_os = "linux")))]
    #[test]
    #[ignore = "Requires Vulkan and a desktop or Xvfb. Runs two hidden, silent game processes."]
    fn native_close_disk_full_stay_retry_and_continue() {
        use crate::production_voxel_renderer::menu::{Action, MenuButton, MenuPanel};
        use crate::{
            GpuDurableSaveManifest,
            GpuManualCheckpointStatus::{Complete, Failed},
        };
        use bevy::{
            a11y::{AccessibilityNode, ActionRequest},
            prelude::{ChildOf, ComputedNode, InheritedVisibility, Text},
            window::ClosingWindow,
        };
        use std::fs;

        const SESSION: &str = "ALIFE_QUIT_SPACE_TEST_SESSION";
        const SELECTOR: &str = "native_close_disk_full_stay_retry_and_continue";
        const RECEIPT: &str = "retry.json";
        const NAME: &str = "Willow";

        let Some(session) = std::env::var_os(SESSION) else {
            let scratch = private_session();
            run_child(scratch.path(), SESSION, SELECTOR, "refuse and retry");
            assert!(scratch.path().join(RECEIPT).is_file());
            run_child(scratch.path(), SESSION, SELECTOR, "Continue");
            assert!(scratch.path().join("continued").is_file());
            return;
        };

        fn click(w: &mut World, action: Action) {
            let screen = w.resource::<MenuState>().screen;
            let target = w
                .query::<(Entity, &MenuButton)>()
                .iter(w)
                .find_map(|(e, b)| (b.screen == screen && b.action == action).then_some(e))
                .unwrap();
            w.write_message(ActionRequest(accesskit::ActionRequest {
                action: accesskit::Action::Click,
                target_tree: accesskit::TreeId::ROOT,
                target_node: accesskit::NodeId(target.to_bits()),
                data: None,
            }));
        }

        fn assert_prompt(w: &mut World) {
            let (panel, _, node) = w
                .query::<(Entity, &MenuPanel, &AccessibilityNode)>()
                .iter(w)
                .find(|(_, p, _)| p.0 == Screen::QuitFailed)
                .unwrap();
            let label = node.label().unwrap().to_owned();
            assert!(!node.is_hidden() && label.starts_with("Free disk space") && label.contains("Quitting"), "{label}");
            assert!(
                w.query::<(&ChildOf, &Text, &InheritedVisibility, &ComputedNode)>().iter(w).any(
                    |(parent, text, visible, layout)| parent.parent() == panel
                        && text.0 == label
                        && visible.get()
                        && layout.size().min_element() > 0.0
                ),
                "missing visible quit warning: {label}"
            );
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        struct Point {
            tick: Tick,
            signature: HeadlessWorldSignatureDigest,
            organism: OrganismId,
            entity: WorldEntityId,
        }
        fn point(world: &HeadlessWorld) -> Point {
            // Each reopened registry has its own hash order. Compare the same
            // resident across the live world, the prior save and fresh Continue.
            let founder = world.organism_registry().iter().min_by_key(|r| r.organism_id().raw()).unwrap();
            Point {
                tick: world.tick(),
                signature: world.canonical_signature_digest().unwrap(),
                organism: founder.organism_id(),
                entity: founder.world_entity_id(),
            }
        }

        #[derive(Clone, Copy, Debug)]
        enum Stage {
            Start,
            Warm,
            Save,
            Saving,
            Advance,
            Arm,
            Refusal,
            Stay,
            Play,
            Retry,
            Closing,
            Continue,
            Confirm,
            Loaded,
        }
        use Stage::*;

        let session = PathBuf::from(session);
        let receipt = session.join(RECEIPT);
        let reload = receipt.is_file();
        let (mut app, summary, save_path) = open_hidden_app(&session, reload);
        let w = app.world_mut();
        let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
        let mut expected = point(runtime(w).world());
        let (mut stage, admitted) = if reload {
            assert!(summary.real_save_loaded && !summary.mock_data_source);
            let (saved, digest): (Point, String) = serde_json::from_slice(&fs::read(&receipt).unwrap()).unwrap();
            assert_eq!(expected, saved);
            let admitted = w.resource::<Shelf>().admitted_resume_digest(HELD_SEED, saved.tick);
            assert_eq!(admitted.as_str(), digest);
            (Continue, Some(admitted))
        } else {
            w.insert_resource(MenuState::default());
            (Start, None)
        };
        let mut prior = None;
        let mut fault = None;
        let started = Instant::now();
        let drive = move |w: &mut World| {
            assert_gpu_authority(w);
            let rt = runtime(w);
            assert_eq!(rt.hardware_receipt().backend_api, "vulkan");
            let tick = rt.world().tick();
            let menu = w.resource::<MenuState>();
            assert!(
                started.elapsed() < TIMEOUT,
                "stuck in {stage:?} at {tick:?}, screen={:?}, save={:?}",
                menu.screen,
                rt.manual_checkpoint_status()
            );
            assert_ne!(menu.screen, Screen::QuitStopped);
            assert!(w.get::<PrimaryWindow>(window).is_some() && w.get::<ClosingWindow>(window).is_none());
            stage = match stage {
                Start => {
                    assert!(paused(w));
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    Warm
                }
                Warm | Advance | Play => {
                    if captures_input_state(menu)
                        || paused(w)
                        || tick <= expected.tick
                        || tick.raw() < 4
                        || w.contains_resource::<island::Opening>()
                    {
                        return;
                    }
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    match stage {
                        Warm => Save,
                        Advance => Arm,
                        _ => Retry,
                    }
                }
                Save => {
                    if !paused(w) {
                        return;
                    }
                    expected = point(rt.world());
                    w.resource_mut::<Controls>().tap(KeyCode::KeyS);
                    Saving
                }
                Saving | Closing => {
                    assert!(paused(w) && tick == expected.tick);
                    if matches!(stage, Closing) {
                        assert!(matches!(&menu.quit, Some(QuitRequest::Checkpoint { destination, tick })
                            if same_path(destination, &save_path) && *tick == expected.tick));
                    }
                    let status = rt.manual_checkpoint_status();
                    assert!(!matches!(status, Failed { .. }), "{status:?}");
                    let Complete { destination, checkpoint_tick } = status else { return };
                    if !rt.persistence_idle_for_shutdown() {
                        return;
                    }
                    assert!(same_path(destination, &save_path));
                    assert_eq!(*checkpoint_tick, expected.tick);
                    let (_, saved) = GpuDurableSaveManifest::open_loaded(&save_path, &summary.asset_root).unwrap();
                    assert_eq!(saved.save.world.tick, expected.tick);
                    if matches!(stage, Closing) {
                        assert_eq!(rt.world().entity(expected.entity).unwrap().label, NAME);
                        fs::write(&receipt, serde_json::to_vec(&(expected, saved.digest.as_str())).unwrap()).unwrap();
                        eprintln!("QUIT_SPACE_SAVED tick={} edited=true", tick.raw());
                        w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                        return; // Only poll_quit may exit this process.
                    }
                    prior = Some((expected, saved.digest.clone(), fs::read(&save_path).unwrap()));
                    w.resource_mut::<Controls>().tap(KeyCode::Space);
                    Advance
                }
                Arm => {
                    if !paused(w) || !rt.persistence_idle_for_shutdown() {
                        return;
                    }
                    expected = point(rt.world());
                    let store = w
                        .non_send_mut::<ProductionGpuBrainRuntimeResource>()
                        .runtime
                        .fail_next_private_write_for_quit_test();
                    assert!(store.private_asset_stage_fault_pending_for_test());
                    fault = Some(store);
                    w.resource_mut::<Controls>().request_native_close = true;
                    Refusal
                }
                Refusal => {
                    assert!(paused(w) && tick == expected.tick);
                    if matches!(menu.screen, Screen::ConfirmQuit | Screen::QuitSaving) || menu.release_gate {
                        return;
                    }
                    assert_eq!(menu.screen, Screen::QuitFailed);
                    assert_eq!(menu.rows()[menu.selected], (Action::Back, "Stay in game"));
                    assert!(menu.quit.is_none() && rt.persistence_idle_for_shutdown());
                    assert!(!fault.take().unwrap().private_asset_stage_fault_pending_for_test());
                    assert!(matches!(rt.manual_checkpoint_status(), Failed { destination, message }
                        if same_path(destination, &save_path) && message.contains("Disk full")));
                    assert_eq!(point(rt.world()), expected);
                    // Reopen the disk generation on a separate GPU owner while the newer island stays live.
                    let (base, digest, bytes) = prior.take().unwrap();
                    assert!(base.tick < tick);
                    assert_eq!((base.organism, base.entity), (expected.organism, expected.entity));
                    assert!(fs::read(&save_path).unwrap() == bytes, "refusal replaced the last good save");
                    let mut launch = crate::AppShellLaunchConfig::from_p34_fixture_root(&session)
                        .with_brain_policy(alife_core::PolicyBackend::NeuralClosedLoopGpu);
                    launch.asset_manifest_path = summary.asset_manifest_path.clone();
                    launch.asset_root = summary.asset_root.clone();
                    launch.save_path = save_path.clone();
                    let config = &rt.published_save_for_path(&save_path).unwrap().config;
                    let old = crate::GpuLiveBrainRuntime::from_validated_launch_config_at(
                        rt.new_staging_like_live().unwrap(),
                        &launch,
                        config,
                        Some(&digest),
                    )
                    .unwrap();
                    assert_eq!(point(old.world()), base);
                    drop(old);
                    assert_prompt(w);
                    eprintln!(
                        "QUIT_SPACE_REFUSED prior={} pending={} prompt=visible prior_reopened=true",
                        base.tick.raw(),
                        tick.raw()
                    );
                    click(w, Action::Back);
                    Stay
                }
                Stay => {
                    assert_eq!(menu.screen, Screen::Main);
                    if menu.release_gate {
                        return;
                    }
                    assert_eq!(point(rt.world()), expected);
                    click(w, Action::Play);
                    Play
                }
                Retry => {
                    if !paused(w) || !rt.persistence_idle_for_shutdown() {
                        return;
                    }
                    assert!(tick > expected.tick);
                    assert_ne!(rt.world().entity(expected.entity).unwrap().label, NAME);
                    w.non_send_mut::<ProductionGpuBrainRuntimeResource>()
                        .runtime
                        .rename_player_creature(expected.entity, NAME)
                        .unwrap();
                    let edited = point(runtime(w).world());
                    assert_eq!((edited.organism, edited.entity), (expected.organism, expected.entity));
                    expected = edited;
                    w.resource_mut::<Controls>().request_native_close = true;
                    Closing
                }
                Continue => {
                    assert_eq!(menu.screen, Screen::Main);
                    if menu.release_gate
                        || !rt.persistence_idle_for_shutdown()
                        || !w.resource::<Shelf>().available(Action::Continue)
                        || w.contains_resource::<island::Opening>()
                    {
                        return;
                    }
                    click(w, Action::Continue);
                    Confirm
                }
                Confirm => {
                    if menu.screen == Screen::Main || menu.release_gate {
                        return;
                    }
                    assert_eq!(menu.screen, Screen::ConfirmLoad);
                    let selected = menu.slot_to_load.as_ref().unwrap();
                    assert!(same_path(&selected.path, &save_path));
                    assert_eq!(Some(&selected.digest), admitted.as_ref());
                    click(w, Action::ConfirmLoad);
                    Loaded
                }
                Loaded => {
                    if menu.screen != Screen::Main {
                        return;
                    }
                    let ux = w.resource::<Fvr05ProductionUxStateResource>();
                    assert!(
                        ux.last_error.is_none()
                            && ux.last_action.starts_with("Loaded authoritative production runtime"),
                        "{:?}",
                        ux.last_error
                    );
                    assert_eq!(point(rt.world()), expected);
                    assert_eq!(rt.world().entity(expected.entity).unwrap().label, NAME);
                    fs::write(session.join("continued"), b"passed").unwrap();
                    eprintln!("QUIT_SPACE_CONTINUED tick={} edited=true", tick.raw());
                    w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                    w.write_message(AppExit::Success);
                    return;
                }
            };
        };
        let done = Finished::default();
        app.insert_resource(done.clone())
            .insert_resource(Controls { focused: true, at: OFF_VIEWPORT, ..default() })
            .add_systems(First, send_input.before(PickingSystems::Input))
            .add_systems(PreUpdate, send_held_native_close.before(native_close::collect_requests))
            .add_systems(
                Update,
                drive.after(ProductionVoxelPresentationSet::Input).before(ProductionVoxelPresentationSet::LiveGpuTick),
            )
            .add_systems(Last, clear_virtual_focus);
        assert!(app.run().is_success());
        assert!(done.0.load(Ordering::Relaxed), "premature exit (reload={reload})");
    }

    #[test]
    fn native_close_post_release_signature_requires_restored_tracked_objects() {
        use alife_core::{HomeostaticSnapshot, SensorProfile};
        use alife_world::{AssetManifest, HeadlessScenarioBuilder, RuntimeConfig};

        let observers = [OrganismId(1), OrganismId(5)];
        let mut world = HeadlessScenarioBuilder::new(HELD_SEED)
            .agent("founder", observers[0], Vec3f::ZERO)
            .food("near founder", Vec3f::new(0.5, 0.0, 0.0), 0.5)
            .agent(NEWBORN_NAME, observers[1], Vec3f::new(4.0, 0.0, 0.0))
            .food("near newborn", Vec3f::new(4.5, 0.0, 0.0), 0.5)
            .build()
            .unwrap();
        let newborn_entity = world.entity_id(NEWBORN_NAME).unwrap();
        let ground_bits = vec3f_bits(world.entity(newborn_entity).unwrap().position);
        for id in observers {
            world
                .perception_frame_draft(
                    id,
                    Tick::ZERO,
                    SensorProfile::GroundedTerrainVisionV1,
                    HomeostaticSnapshot::baseline(Tick::ZERO),
                )
                .unwrap();
        }
        let raised = world.begin_player_hold(newborn_entity).unwrap();
        assert_ne!(vec3f_bits(raised), ground_bits);
        let held_save = PortableSaveFile::from_headless_world(
            "pre-close-held",
            &world,
            RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Standard2048),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(world.release_player_hold().unwrap(), Some(newborn_entity));
        assert_eq!(world.player_held_object(), None);
        assert_eq!(vec3f_bits(world.entity(newborn_entity).unwrap().position), ground_bits);

        let post_release_canonical = world.canonical_signature_digest().unwrap();
        let rows = observers.map(|id| {
            let row = world.tracked_objects().save_state(id).unwrap();
            assert!(!row.records.is_empty());
            row
        });
        let released_save = PortableSaveFile::from_headless_world(
            "native-close-released",
            &world,
            RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Standard2048),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        let bytes = serde_json::to_vec(&(held_save, released_save, rows)).unwrap();
        let (held_save, released_save, rows): (
            PortableSaveFile,
            PortableSaveFile,
            [TrackedObjectRegistrySaveState; 2],
        ) = serde_json::from_slice(&bytes).unwrap();

        // Reproducing the reload-child failure: scene-only restore drops per-resident tracked
        // objects, so its canonical digest disagrees with the live post-release world.
        let (scene_only, restored_complete) = restore_world_with_tracked_objects(&released_save, rows.clone());
        assert_ne!(scene_only, post_release_canonical);
        assert_eq!(restored_complete.player_held_object(), None);
        assert_eq!(vec3f_bits(restored_complete.entity(newborn_entity).unwrap().position), ground_bits);
        assert_eq!(restored_complete.canonical_signature_digest().unwrap(), post_release_canonical);

        // Omitting or mutating any resident's tracked-object state, or failing to release the
        // hold before saving, must still fail canonical verification.
        let (_, partial) = restore_world_with_tracked_objects(&released_save, [rows[0].clone()]);
        assert_ne!(partial.canonical_signature_digest().unwrap(), post_release_canonical);
        let mut mutated_rows = rows.clone();
        mutated_rows[1].next_id += 1;
        let (_, mutated) = restore_world_with_tracked_objects(&released_save, mutated_rows);
        assert_ne!(mutated.canonical_signature_digest().unwrap(), post_release_canonical);
        let (_, still_held) = restore_world_with_tracked_objects(&held_save, rows);
        assert_eq!(still_held.player_held_object(), Some(newborn_entity));
        assert_ne!(still_held.canonical_signature_digest().unwrap(), post_release_canonical);
    }
}
