//! Drive the real menu buttons and asynchronous shelf with isolated save files.
use super::*;
use crate::{GpuDurableSaveManifest, GpuLiveBrainRuntime, GpuManualCheckpointStatus};
use alife_core::Tick;

fn modified(path: &Path, order: u64) {
    let file = fs::File::options().write(true).open(path).unwrap();
    file.set_modified(UNIX_EPOCH + Duration::from_secs(1_700_000_000 + order)).unwrap();
}

fn fixture_save(label: &str) -> PortableSaveFile {
    let world = alife_world::HeadlessScenarioBuilder::new(21).food(label, Vec3f::ZERO, 0.25).build().unwrap();
    PortableSaveFile::from_headless_world(
        "island",
        &world,
        alife_world::RuntimeConfig::deterministic_default(world.seed(), alife_core::BrainScaleTier::Nano512),
        alife_world::AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap()
}

fn publish(root: &Path, path: &Path, label: &str, order: u64) -> crate::GpuSaveManifestDigest {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let loaded = GpuDurableSaveManifest::publish_snapshot(path, root, &fixture_save(label)).unwrap();
    modified(path, order);
    loaded.digest
}

fn settle(app: &mut App) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        app.update();
        let shelf = app.world().resource::<Shelf>();
        if shelf.scan.is_none() && !shelf.continue_pending {
            break;
        }
        assert!(Instant::now() < deadline, "shelf scan never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn opened_menu(root: &Path, current: &Path) -> App {
    let mut app = super::super::load_tests::input_app();
    app.add_plugins(MinimalPlugins).init_resource::<Messages<ActionRequest>>().init_resource::<Shelf>();
    let mut ux = app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>();
    ux.ui_settings_path = root.join("settings.json");
    ux.asset_root = root.to_owned();
    ux.source_save_path = current.to_owned();
    ux.settings.runtime_save_path = current.display().to_string();
    app.world_mut().resource_mut::<MenuState>().open(true);
    settle(&mut app);
    app
}

fn click(app: &mut App, action: Action) {
    let world = app.world_mut();
    let screen = world.resource::<MenuState>().screen;
    let target = world
        .query::<(Entity, &MenuButton)>()
        .iter(world)
        .find_map(|(id, button)| (button.screen == screen && button.action == action).then_some(id))
        .unwrap();
    world.write_message(ActionRequest(accesskit::ActionRequest {
        action: AccessibleAction::Click,
        target_tree: accesskit::TreeId::ROOT,
        target_node: accesskit::NodeId(target.to_bits()),
        data: None,
    }));
    settle(app);
}

fn observe(app: &mut App, status: GpuManualCheckpointStatus) {
    let mut ux = app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>();
    ux.observe_gpu_runtime_save_status(&status);
    ux.last_manual_checkpoint_status = Some(status);
}

fn assert_heading(app: &mut App, screen: Screen, expected: &str) {
    let world = app.world_mut();
    assert_eq!(world.resource::<MenuState>().screen, screen);
    let text = world
        .query::<(&SaveHeading, &Text)>()
        .iter(world)
        .find_map(|(marker, text)| (marker.0 == screen).then_some(text.0.clone()))
        .unwrap();
    assert!(text.contains(expected), "{text:?} did not identify {expected}");
    assert!(world
        .query::<(&MenuPanel, &AccessibilityNode)>()
        .iter(world)
        .any(|(panel, node)| { panel.0 == screen && node.label() == Some(text.as_str()) }));
}

fn assert_recovery_menu(app: &mut App, name: &str) {
    app.update(); // Release the input gate before choosing a recovery slot.
    let world = app.world_mut();
    let state = world.resource::<MenuState>();
    assert_eq!(state.screen, Screen::Worlds);
    assert_eq!(state.load_phase, LoadPhase::Idle);
    assert!(state.slot_to_load.is_none());
    assert_eq!(state.rows()[state.selected].0, Action::Back);
    let warning = format!("Couldn’t open {name}.");
    assert!(world.query::<&Text>().iter(world).any(|text| text.0.starts_with(&warning)));
    assert!(world
        .query::<&AccessibilityNode>()
        .iter(world)
        .any(|node| { node.role() == Role::Alert && node.label().is_some_and(|label| label.starts_with(&warning)) }));
}

#[test]
fn continue_after_save_in_main_includes_the_unmanaged_island_beside_six_owned_slots() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("phase3-new-game-21.json");
    let slots = root.join("world-slots");
    publish(root, &current, "before", 0);
    let mut originals = Vec::new();
    for index in 0..SLOT_COUNT {
        let path = slot_dir(&slots, index).join("sanctuary.json");
        publish(root, &path, "managed", index as u64 + 1);
        originals.push((path.clone(), fs::read(path).unwrap()));
    }
    let mut app = opened_menu(root, &current);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, originals[5].0);
    let digest = publish(root, &current, "after", 10);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination: current.clone(), checkpoint_tick: Tick(0) });
    click(&mut app, Action::Continue);
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.screen, Screen::ConfirmLoad);
    let selection = state.slot_to_load.as_ref().unwrap();
    assert_eq!(selection.path, current);
    assert_eq!(selection.digest, digest);
    assert_heading(&mut app, Screen::ConfirmLoad, "Load Current Island?\nSeed 21\nTick 0");
    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    click(&mut app, Action::Worlds);
    let cards = &app.world().resource::<Shelf>().catalog.slots;
    assert_eq!(cards.len(), SLOT_COUNT);
    for (path, bytes) in originals {
        assert!(cards.iter().any(|s| s.managed && s.target.path == path));
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
}

#[test]
fn failed_save_preserves_the_error_and_continue_uses_the_newest_durable_slot() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("world-slots/world-1/sanctuary.json");
    let other = root.join("world-slots/world-2/sanctuary.json");
    publish(root, &current, "first", 1);
    publish(root, &other, "second", 2);
    let mut app = opened_menu(root, &current);
    observe(&mut app, GpuManualCheckpointStatus::Failed { destination: current.clone(), message: "disk full".into() });
    click(&mut app, Action::Continue);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    assert_eq!(ux.last_error.as_deref(), Some("disk full"));
    assert_eq!(Path::new(&ux.settings.runtime_save_path), current);
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.slot_to_load.as_ref().unwrap().path, other);

    app.update();
    click(&mut app, Action::CancelLoad);
    settle(&mut app);
    let retry = publish(root, &current, "retry", 3);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination: current.clone(), checkpoint_tick: Tick(0) });
    settle(&mut app);
    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error, None);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.digest, retry);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, current);
}

#[test]
fn continue_does_not_offer_an_unverifiable_cached_selection() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    publish(root, &current, "first", 1);
    let mut app = opened_menu(root, &current);
    assert!(app.world().resource::<Shelf>().available(Action::Continue));
    fs::write(&current, b"invalid checkpoint").unwrap();
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "Current Island");
    assert!(app.world().resource::<Shelf>().catalog.slots.is_empty());
    assert!(app.world_mut().query::<&Text>().iter(app.world()).any(|t| t.0 == "No verified saves"));
}

#[test]
fn missing_checkpoint_asset_on_a_full_shelf_requires_an_explicit_alternative() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    let slots = root.join("world-slots");
    for i in 0..SLOT_COUNT {
        publish(root, &slot_dir(&slots, i).join("sanctuary.json"), "managed", i as u64 + 1);
    }
    let mut save = fixture_save("current");
    let asset = root.join("checkpoint.bin");
    let bytes = b"test lifetime state";
    fs::write(&asset, bytes).unwrap();
    save.assets.entries.push(alife_world::AssetManifestEntry {
        asset_id: "lifetime".into(),
        kind: alife_world::AssetKind::LifetimeState,
        relative_path: "checkpoint.bin".into(),
        digest: alife_world::PortableAssetDigest::for_bytes(bytes),
        presence: alife_world::AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(bytes.len() as u64),
        provenance: None,
    });
    GpuDurableSaveManifest::publish_snapshot(&current, root, &save).unwrap();
    modified(&current, 10);
    let pointer = fs::read(&current).unwrap();
    let mut app = opened_menu(root, &current);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, current);
    fs::remove_file(asset).unwrap();
    assert!(GpuDurableSaveManifest::open_loaded(&current, root).is_err());
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "Current Island");
    let cards = &app.world().resource::<Shelf>().catalog.slots;
    assert_eq!(cards.len(), SLOT_COUNT);
    assert!(cards.iter().all(|s| s.managed));
    let chosen = slot_dir(&slots, 2).join("sanctuary.json");
    let index = cards.iter().position(|s| s.target.path == chosen).unwrap();
    click(&mut app, Action::Sanctuary(Control::Load(index)));
    assert_heading(&mut app, Screen::ConfirmLoad, "Load World 3?\nSeed 21\nTick 0");
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, chosen);
    assert_eq!(fs::read(current).unwrap(), pointer);
}

#[test]
fn invalid_newest_other_world_is_identified_and_does_not_block_a_later_good_save() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("world-slots/world-1/sanctuary.json");
    let other = root.join("world-slots/world-2/sanctuary.json");
    publish(root, &current, "first", 1);
    publish(root, &other, "second", 2);
    let mut app = opened_menu(root, &current);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, other);
    fs::write(&other, b"invalid pointer").unwrap();
    modified(&other, 2);
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    click(&mut app, Action::Back);
    assert_heading(&mut app, Screen::Main, "World 2 save unavailable");
    observe(&mut app, GpuManualCheckpointStatus::Failed { destination: current.clone(), message: "disk full".into() });
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error.as_deref(), Some("disk full"));
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, current);
    click(&mut app, Action::Back);
    let digest = publish(root, &current, "recovered", 3);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination: current.clone(), checkpoint_tick: Tick(0) });
    settle(&mut app);
    assert_heading(&mut app, Screen::Main, "Sanctuary");
    click(&mut app, Action::Continue);
    assert_heading(&mut app, Screen::ConfirmLoad, "Load World 1?\nSeed 21\nTick 0");
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().digest, digest);
    assert_eq!(fs::read(other).unwrap(), b"invalid pointer");
}

#[test]
fn removing_the_offered_pointer_cannot_retarget_continue_to_an_older_slot() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("world-slots/world-1/sanctuary.json");
    let other = root.join("world-slots/world-2/sanctuary.json");
    publish(root, &current, "first", 1);
    publish(root, &other, "second", 2);
    let mut app = opened_menu(root, &current);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, other);
    fs::remove_file(other).unwrap();
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, current);
}

#[test]
fn repeat_save_at_the_same_tick_refreshes_continue_and_changed_authority_is_rejected() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("world-slots/world-1/sanctuary.json");
    let other = root.join("world-slots/world-2/sanctuary.json");
    publish(root, &current, "before", 1);
    publish(root, &other, "second", 2);
    let mut app = opened_menu(root, &current);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination: current.clone(), checkpoint_tick: Tick(0) });
    settle(&mut app);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, other);
    let second = publish(root, &current, "after", 3);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination: current.clone(), checkpoint_tick: Tick(0) });
    settle(&mut app);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, other);
    click(&mut app, Action::Continue);
    let selection = app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap();
    assert_eq!(selection.path, current);
    assert_eq!(selection.digest, second);
    let (durable, prepared) = GpuDurableSaveManifest::open_loaded(&current, root).unwrap();
    GpuLiveBrainRuntime::verify_load_generation(&prepared, Some(&selection.digest)).unwrap();
    // Same save bytes, seed and tick, but the manifest now points at a new generation.
    GpuDurableSaveManifest::publish_snapshot(&current, root, &prepared.save).unwrap();
    let changed = durable.load().unwrap();
    assert_eq!(changed.digest.as_str(), prepared.digest.as_str());
    assert!(GpuLiveBrainRuntime::verify_load_generation(&changed, Some(&prepared.digest)).is_err());
    assert!(GpuLiveBrainRuntime::verify_load_generation(&changed, Some(&selection.digest)).is_err());
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn live_menu_save_continue_and_confirm_restore_the_edit_and_reject_a_changed_selection() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let mut launch = crate::ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        crate::ProductionFrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    let assets = root.join("inputs");
    fs::create_dir_all(assets.join("assets")).unwrap();
    let reference = "assets/tiny_generated_weights_ref.json";
    fs::copy(launch.app_launch.asset_root.join(reference), assets.join(reference)).unwrap();
    launch.app_launch.asset_root = assets.clone();
    launch.app_launch.start_paused = true;
    launch.world_source = crate::ProductionWorldSource::NewGame { seed: 261227 };
    launch.ui_settings_path = Some(root.join("player-ui.json"));
    launch.require_gpu = true;
    launch.dry_run = true;
    let (mut app, summary) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.init_resource::<Messages<ActionRequest>>();
    let current = PathBuf::from(summary.ui_settings.runtime_save_path);
    assert!(current.starts_with(root));
    let other = root.join("world-slots/world-2/sanctuary.json");
    fs::create_dir_all(other.parent().unwrap()).unwrap();
    let (_, original) = GpuDurableSaveManifest::open_loaded(&current, &assets).unwrap();
    GpuDurableSaveManifest::publish_snapshot(&other, &assets, &original.save).unwrap();
    modified(&current, 1);
    modified(&other, 2);
    settle(&mut app);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, other);

    #[cfg(feature = "gpu-tests")]
    crate::bevy_shell::enable_authoritative_worker_for_test(&mut app);
    let id = crate::bevy_shell::run_authoritative_command(app.world_mut(), |runtime| {
        #[cfg(feature = "gpu-tests")]
        assert_eq!(std::thread::current().name(), Some("alife-authoritative-tick"));
        Ok(runtime.world().organism_entity_ids()[0].1)
    })
    .unwrap();
    for name in ["Cedar", "Linden"] {
        crate::bevy_shell::run_authoritative_command(app.world_mut(), move |runtime| {
            runtime.rename_player_creature(id, name).unwrap();
            Ok(())
        })
        .unwrap();
        click(&mut app, Action::Save);
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            app.update();
            if let Some(owner) = app.world().get_non_send::<ProductionGpuBrainRuntimeResource>() {
                let runtime = &owner.runtime;
                assert!(!runtime.persistence_failed_for_shutdown(), "{}", runtime.persistence_shutdown_diagnostics());
                if runtime.persistence_idle_for_shutdown() {
                    assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Complete {
                        destination, checkpoint_tick
                    } if destination == &current && *checkpoint_tick == original.save.world.tick));
                    break;
                }
            }
            assert!(Instant::now() < deadline, "paused checkpoint did not finish");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (_, saved) = GpuDurableSaveManifest::open_loaded(&current, &assets).unwrap();
        assert_eq!(saved.save.world.objects.iter().find(|o| o.id == id).unwrap().label, name);
        // A no-op load must not pass the final restore check.
        crate::bevy_shell::run_authoritative_command(app.world_mut(), move |runtime| {
            runtime.rename_player_creature(id, "Maple").unwrap();
            Ok(())
        })
        .unwrap();
        click(&mut app, Action::Continue);
        let selected = app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap();
        assert_eq!(selected.path, current);
        assert_eq!(selected.digest, saved.digest);
        app.update(); // Release the confirmation input gate.
        if name == "Cedar" {
            click(&mut app, Action::CancelLoad);
            app.update();
        }
    }
    click(&mut app, Action::ConfirmLoad);
    settle(&mut app);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    assert_eq!(ux.last_error, None);
    assert_eq!(ux.source_save_path, current);
    let live = app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
    let frame = &app.world().resource::<LiveBrainPresentationFrameResource>().current;
    assert_eq!(live.entity(id).unwrap().label, "Linden");
    assert_eq!(frame.authoritative_world_tick, live.tick());
    assert_eq!(frame.organisms().find(|o| o.world_entity_id == id).unwrap().object.label, "Linden");

    modified(&current, 3);
    modified(&other, 4);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, other);
    app.update();
    GpuDurableSaveManifest::publish_snapshot(&other, &assets, &original.save).unwrap();
    click(&mut app, Action::ConfirmLoad);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    assert!(ux.last_error.as_deref().unwrap().contains("changed during load"));
    assert_eq!(ux.source_save_path, current);
    let live = app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
    assert_eq!(live.entity(id).unwrap().label, "Linden");
}
