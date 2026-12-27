//! The real GPU owner, checkpoint and menu in a silent, windowless Bevy app.
use super::*;
use crate::production_voxel_renderer::{menu, ProductionVoxelPresentationSet};
use bevy::{a11y::AccessibilityNode, prelude::Name};

fn paused_app() -> (alife_storage::TemporaryDirectory, App, PathBuf) {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let mut launch = crate::ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        crate::ProductionFrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    let assets = root.join("inputs");
    std::fs::create_dir_all(assets.join("assets")).unwrap();
    let reference = "assets/tiny_generated_weights_ref.json";
    std::fs::copy(launch.app_launch.asset_root.join(reference), assets.join(reference)).unwrap();
    launch.app_launch.asset_root = assets;
    launch.app_launch.start_paused = true;
    launch.world_source = crate::ProductionWorldSource::NewGame { seed: 261227 };
    launch.ui_settings_path = Some(root.join("player-ui.json"));
    launch.require_gpu = true;
    launch.dry_run = true;
    let (mut app, summary) = build_production_voxel_frontend_app_shell(&launch).unwrap();
    let destination = PathBuf::from(summary.ui_settings.runtime_save_path);
    assert!(destination.starts_with(root));
    app.init_resource::<Messages<ActionRequest>>();
    app.update();
    install(&mut app);
    (scratch, app, destination)
}

fn click(world: &mut World, label: &str) {
    let target = world
        .query::<(Entity, &Name, &AccessibilityNode)>()
        .iter(world)
        .find(|(_, name, node)| name.as_str() == label && !node.is_hidden() && !node.is_disabled())
        .unwrap_or_else(|| panic!("no enabled {label} button"))
        .0;
    lifecycle_tests::click_accessible(world, target);
}

fn disconnect_idle_worker(world: &mut World) {
    let mut worker = world.non_send_mut::<LiveTickWorker>();
    assert!(!worker.busy);
    if let Some(thread) = worker.thread.take() {
        worker.send.send(WorkerMessage::Shutdown).unwrap();
        thread.join().unwrap();
    }
}

fn verify_retained_save(app: &mut App, path: &std::path::Path) {
    assert!(app.world().non_send::<LiveTickWorker>().drain_after_disconnect);
    let runtime = &app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime;
    let tick = runtime.world().tick();
    assert!(matches!(runtime.manual_checkpoint_status(), crate::GpuManualCheckpointStatus::Queued { .. }));
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        app.world_mut().run_schedule(DesktopUpdate);
        assert!(app.should_exit().is_none());
        let world = app.world();
        let schedule = world.resource::<ProductionGpuBrainTickScheduleResource>();
        assert!(schedule.failed && schedule.scheduler_attempts == 0);
        assert!(!world.non_send::<LiveTickWorker>().busy);
        let runtime = &world.non_send::<ProductionGpuBrainRuntimeResource>().runtime;
        assert_eq!(runtime.world().tick(), tick);
        assert!(!runtime.persistence_failed_for_shutdown());
        if runtime.persistence_idle_for_shutdown() {
            assert!(matches!(
                runtime.manual_checkpoint_status(),
                crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick }
                    if destination == path && *checkpoint_tick == tick
            ));
            break;
        }
        assert!(Instant::now() < deadline, "{}", runtime.persistence_shutdown_diagnostics());
        std::thread::sleep(Duration::from_millis(1));
    }
    let save = PortableSaveFile::from_json_file(path).unwrap();
    assert_eq!(save.world.tick, tick);
    assert!(!save.creatures.is_empty());
    assert!(save.creatures.iter().all(|c| c.gpu_brain.as_ref().is_some_and(|b| b.exact_cognitive_state.is_some())));
}

#[test]
#[ignore = "Requires Vulkan and production new-game assets. No desktop or audio."]
fn rejected_command_keeps_an_ordinary_save_moving() {
    let (_scratch, mut app, destination) = paused_app();
    let world = app.world_mut();
    click(world, "Save");
    world.run_schedule(Update);
    disconnect_idle_worker(world);
    assert!(run_command(world, |_| Ok(())).is_err());
    verify_retained_save(&mut app, &destination);
}

#[test]
#[ignore = "Requires Vulkan and production new-game assets. No desktop or audio."]
fn accessible_stay_reclaims_a_busy_worker_and_rejected_dispatch_finishes_only_the_save() {
    let (_scratch, mut app, destination) = paused_app();
    let world = app.world_mut();
    // An edit on the opening menu must still queue a quit save, even
    // without a single simulation tick or an intervening manual Save.
    let (id, tick) = run_command(world, |runtime| {
        let id = runtime.world().organism_entity_ids()[0].1;
        let tick = runtime.world().tick();
        runtime.rename_player_creature(id, "Elm").unwrap();
        assert_eq!(runtime.world().tick(), tick);
        Ok((id, tick))
    })
    .unwrap();
    click(world, "Quit");
    world.run_schedule(Update);
    assert!(menu::quit_captures_input(world.resource::<menu::MenuState>()));

    // Hold the real persistence job in the queue until Stay demands Update.
    let worker = world.non_send::<LiveTickWorker>();
    worker.send.send(WorkerMessage::Simulate(Box::new(lifecycle_tests::wait_for_yield))).unwrap();
    world.run_schedule(DesktopUpdate);
    assert!(world.non_send::<LiveTickWorker>().busy);
    assert!(world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none());
    click(world, "Stay in game");

    // Disconnect after reclaim and menu input, before the next persistence dispatch.
    app.add_systems(
        Update,
        disconnect_idle_worker.after(ProductionVoxelPresentationSet::Input).before(tick_production_gpu_brain),
    );
    app.world_mut().run_schedule(DesktopUpdate);
    assert!(!menu::quit_captures_input(app.world().resource::<menu::MenuState>()));
    verify_retained_save(&mut app, &destination);
    let save = PortableSaveFile::from_json_file(&destination).unwrap();
    assert_eq!(save.world.tick, tick);
    assert_eq!(save.world.objects.iter().find(|o| o.id == id).unwrap().label, "Elm");
}
