//! Drive the real menu buttons and asynchronous shelf with isolated save files.
use super::super::load_tests::frame;
use super::*;
use crate::{GpuDurableSaveManifest, GpuLiveBrainRuntime, GpuManualCheckpointStatus};
use alife_core::Tick;

fn modified(path: &Path, order: u64) {
    let file = fs::File::options().write(true).open(path).unwrap();
    file.set_modified(UNIX_EPOCH + Duration::from_secs(1_700_000_000 + order)).unwrap();
}

fn fixture_save(label: &str) -> PortableSaveFile {
    fixture_with_identity(label, 21, "island")
}

fn fixture_with_identity(label: &str, seed: u64, id: &str) -> PortableSaveFile {
    let world = alife_world::HeadlessScenarioBuilder::new(seed).food(label, Vec3f::ZERO, 0.25).build().unwrap();
    PortableSaveFile::from_headless_world(
        id,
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
        if app.should_exit().is_some() || (shelf.scan.is_none() && !shelf.continue_pending) {
            break;
        }
        assert!(Instant::now() < deadline, "shelf scan never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn opened_menu(root: &Path, current: &Path) -> App {
    menu_with_shelf(super::super::load_tests::input_app(), root, current)
}

fn menu_with_shelf(mut app: App, root: &Path, current: &Path) -> App {
    configure_shelf(&mut app, root, current);
    settle(&mut app);
    app
}

fn configure_shelf(app: &mut App, root: &Path, current: &Path) {
    app.add_plugins(MinimalPlugins).init_resource::<Messages<ActionRequest>>().init_resource::<Shelf>();
    let mut ux = app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>();
    ux.ui_settings_path = root.join("settings.json");
    ux.asset_root = root.to_owned();
    ux.source_save_path = current.to_owned();
    ux.settings.runtime_save_path = current.display().to_string();
    app.world_mut().resource_mut::<MenuState>().open(true);
}

fn click(app: &mut App, action: Action) {
    queue_click(app, action);
    settle(app);
}

fn save_and_quit(app: &mut App) {
    if app.world().resource::<MenuState>().screen == Screen::QuitFailed {
        click(app, Action::Quit);
        return;
    }
    click(app, Action::Quit);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmQuit);
    assert!(app.world().resource::<MenuState>().pending.is_none());
    settle(app);
    click(app, Action::Quit);
}

fn queue_click(app: &mut App, action: Action) {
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

fn assert_main_hint(app: &mut App, action: Action, label: &str, hint: &str) {
    let world = app.world_mut();
    let (button, access, children) = world
        .query::<(&MenuButton, &AccessibilityNode, &Children)>()
        .iter(world)
        .find(|(b, _, _)| b.screen == Screen::Main && b.action == action)
        .unwrap();
    assert_eq!(MAIN[button.index], (action, label));
    assert_eq!(access.label(), Some(label));
    assert_eq!(access.description(), Some(hint));
    assert!(children.iter().any(|e| world.get::<Text>(e).is_some_and(|t| t.0 == label)));
    assert_eq!(
        matches!(action, Action::Play | Action::Continue),
        children.iter().any(|e| {
            world.get::<MainHint>(e).is_some_and(|h| h.0 == action) && world.get::<Text>(e).is_some_and(|t| t.0 == hint)
        })
    );
}

#[test]
fn first_session_explains_the_live_island_and_empty_shelf_without_renaming_actions() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let mut app = opened_menu(scratch.path(), &scratch.path().join("island.json"));
    assert_eq!(app.world().resource::<MenuState>().selected, 0);
    assert!(!app.world().resource::<Shelf>().available(Action::Continue));
    assert_main_hint(&mut app, Action::Play, "Play", "Enter this island");
    assert_main_hint(&mut app, Action::Continue, "Continue", "No saves yet");
    assert_main_hint(&mut app, Action::Worlds, "Worlds", "Browse saves");
    assert_main_hint(&mut app, Action::NewWorld, "New", "Set up an island");
    assert_main_hint(&mut app, Action::Save, "Save", "Save this island");
    assert_main_hint(&mut app, Action::Load, "Load", "Reload this island");
}

#[test]
fn disabled_continue_keeps_focus_without_offering_a_load() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let mut app = opened_menu(scratch.path(), &scratch.path().join("island.json"));
    app.add_systems(PostUpdate, sync_ui);
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Tab);
    app.update();
    let world = app.world_mut();
    let (button, border, fill, access) = world
        .query::<(&MenuButton, &BorderColor, &BackgroundColor, &AccessibilityNode)>()
        .iter(world)
        .find(|(b, _, _, _)| b.screen == Screen::Main && b.action == Action::Continue)
        .unwrap();
    assert_eq!(button.index, world.resource::<MenuState>().selected);
    assert_eq!(*border, BorderColor::all(paper::INK));
    assert_ne!(fill.0, FOCUSED_FILL);
    assert!(access.is_disabled());
    world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
    assert_eq!(app.world().resource::<MenuState>().load_phase, LoadPhase::Idle);
}

fn assert_opening_tip(app: &mut App, expected: Option<&str>) {
    let world = app.world_mut();
    let (node, text) = world.query_filtered::<(&Node, &Text), With<OpeningTip>>().single(world).unwrap();
    assert_eq!(node.display, if expected.is_some() { Display::Flex } else { Display::None });
    assert_eq!(text.0, expected.unwrap_or_default());
    assert!(world
        .query::<(&MenuPanel, &AccessibilityNode)>()
        .iter(world)
        .any(|(panel, node)| { panel.0 == Screen::Main && node.description() == expected }));
}

#[test]
fn play_describes_the_live_world_even_with_a_launcher_save_on_disk() {
    use crate::production_voxel_renderer::settings_runtime::{tests::test_state, PlayerSettingsState};
    use alife_core::{FoundationWeightAsset, SensorProfile};
    use alife_world::{create_canonical_new_game, CanonicalNewGameConfig};
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    publish(root, &current, "launcher", 1);
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    for (count, hint) in [(1, "Meet 1 creature"), (4, "Meet 4 creatures")] {
        let mut game = create_canonical_new_game(&CanonicalNewGameConfig::phase3(240_824, count).unwrap(), &foundation)
            .unwrap()
            .world;
        let mut base = super::super::load_tests::input_app();
        base.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&game).unwrap());
        base.world_mut().resource_mut::<MenuState>().nursery_intro = true;
        let mut app = menu_with_shelf(base, root, &current);
        assert_opening_tip(&mut app, Some("Select a creature. Use the apple to feed it."));
        assert_main_hint(&mut app, Action::Play, "Play", hint);
        assert_main_hint(&mut app, Action::Continue, "Continue", "Reload last save");
        let mut settings = test_state(root);
        settings.draft.interface.show_care_dock = false;
        app.insert_resource(settings);
        set_save_heading(app.world_mut(), Screen::Main, "Sanctuary");
        assert_opening_tip(&mut app, Some("Click a creature to see its needs."));
        set_save_heading(app.world_mut(), Screen::Main, "World 2 save unavailable.\nChoose a save in Worlds.");
        assert_opening_tip(&mut app, None);
        app.world_mut().resource_mut::<PlayerSettingsState>().draft.gameplay.contextual_hints = false;
        set_save_heading(app.world_mut(), Screen::Main, "Sanctuary");
        assert_opening_tip(&mut app, None);
        app.world_mut().remove_resource::<PlayerSettingsState>();
        app.world_mut().resource_mut::<MenuState>().nursery_intro = false;
        set_save_heading(app.world_mut(), Screen::Main, "Sanctuary");
        assert_opening_tip(&mut app, None);
        app.world_mut().resource_mut::<MenuState>().nursery_intro = true;
        game.try_advance_tick().unwrap();
        app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&game).unwrap());
        app.world_mut().resource_mut::<Shelf>().dirty = true;
        settle(&mut app);
        assert_main_hint(&mut app, Action::Play, "Play", "Resume this island");
        assert_opening_tip(&mut app, None);
    }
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
    assert_heading(&mut app, Screen::ConfirmLoad, "Load Current Island?\nDay 1 · 0 creatures\nSeed 21\nTick 0");
    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    click(&mut app, Action::Worlds);
    let cards = &app.world().resource::<Shelf>().catalog.slots;
    assert_eq!(cards.len(), SLOT_COUNT + 1);
    assert!(cards.iter().any(|s| !s.managed && s.target.path == current && s.target.digest == digest));
    for (path, bytes) in originals {
        assert!(cards.iter().any(|s| s.managed && s.target.path == path));
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
}

// Drive the real Continue and Worlds scans. Only the GPU runtime swap is simulated.
fn switch_from_launcher(root: &Path, count: usize) -> (App, PathBuf, PathBuf) {
    let original = root.join("phase3-new-game-21.json");
    let snapshot = fixture_with_identity("original", 21, "phase3-new-game-21");
    GpuDurableSaveManifest::publish_snapshot(&original, root, &snapshot).unwrap();
    modified(&original, 1);
    for n in 1..=count {
        publish(root, &root.join(format!("world-slots/world-{n}/sanctuary.json")), "managed", n as u64 + 1);
    }
    let active = root.join(format!("world-slots/world-{count}/sanctuary.json"));
    let mut app = super::super::load_tests::input_app();
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().save_metadata.save_id = snapshot.save_id;
    let mut app = menu_with_shelf(app, root, &original);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, active);
    {
        let mut ux = app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>();
        ux.source_save_path = active.clone();
        ux.settings.runtime_save_path = active.display().to_string();
        ux.settings.source_save_path = active.display().to_string();
        ux.save_metadata.save_id = "island".into();
    }
    {
        let mut state = app.world_mut().resource_mut::<MenuState>();
        state.note_loaded_pause(true);
        state.finish_load();
    }
    settle(&mut app);
    app.update();
    (app, original, active)
}

#[test]
fn worlds_keeps_only_the_launched_island_beside_numbered_worlds() {
    for count in [1, SLOT_COUNT] {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        // Explicit ResumeSeed can select an older Island in the same profile.
        let other = root.join("phase3-new-game-22.json");
        let neighbor = fixture_with_identity("neighbor", 22, "phase3-new-game-22");
        GpuDurableSaveManifest::publish_snapshot(&other, root, &neighbor).unwrap();
        modified(&other, 99);
        let (mut app, original, active) = switch_from_launcher(root, count);
        let digest = GpuDurableSaveManifest::open_loaded(&original, root).unwrap().1.digest;
        click(&mut app, Action::Worlds);
        let cards = &app.world().resource::<Shelf>().catalog.slots;
        assert_eq!(cards.len(), count + 1);
        assert_eq!(cards.iter().filter(|s| s.managed).count(), count);
        let idx = cards.iter().position(|s| !s.managed && s.target.path == original).unwrap();
        let rows = app.world().resource::<MenuState>().rows();
        assert!(!rows.iter().any(|r| r.0 == Action::Sanctuary(Control::Delete(idx))));
        click(&mut app, Action::Sanctuary(Control::Load(idx)));
        assert_heading(&mut app, Screen::ConfirmLoad, "Load Launcher Island?");
        let target = app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap();
        assert_eq!(target.path, original);
        assert_eq!(target.digest, digest);

        // A cold recovery directly into a numbered World has no validated launcher.
        let recovered = opened_menu(root, &active);
        assert_eq!(recovered.world().resource::<Shelf>().catalog.slots[0].target.path, active);
    }
}

#[test]
fn continue_rechecks_the_launched_island_without_retargeting_a_bad_or_missing_pointer() {
    for replacement in [Some((22, "phase3-new-game-21")), Some((21, "foreign")), None] {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let (mut app, original, active) = switch_from_launcher(root, 1);
        modified(&original, 2); // A tie still favors the active numbered World.
        click(&mut app, Action::Worlds);
        assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, active);
        modified(&original, 3);
        click(&mut app, Action::Back);
        assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, original);
        if let Some((seed, id)) = replacement {
            let impostor = fixture_with_identity("replacement", seed, id);
            GpuDurableSaveManifest::publish_snapshot(&original, root, &impostor).unwrap();
            modified(&original, 3);
            assert!(verified_manifest(&original, root).is_ok());
        } else {
            fs::remove_file(&original).unwrap();
        }
        click(&mut app, Action::Continue);
        assert_recovery_menu(&mut app, "Launcher Island");
        let cards = &app.world().resource::<Shelf>().catalog.slots;
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].target.path, active);
    }
}

#[cfg(windows)]
#[test]
fn locked_launcher_cannot_fall_back_to_a_numbered_world_or_reuse_a_cached_proof() {
    use std::os::windows::fs::OpenOptionsExt;
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, original, active) = switch_from_launcher(scratch.path(), 1);
    modified(&original, 3);
    click(&mut app, Action::Worlds);
    click(&mut app, Action::Back);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, original);
    let _lock = fs::File::options().read(true).share_mode(0).open(&original).unwrap();
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "Launcher Island");
    let cards = &app.world().resource::<Shelf>().catalog.slots;
    assert_eq!(cards.len(), 1);
    assert_eq!(cards[0].target.path, active);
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
fn corrupt_legacy_journal_removes_the_card_without_retargeting_continue() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    let legacy = root.join("world-slots/world-2/sanctuary.json");
    publish(root, &current, "older", 1);
    fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    fixture_save("legacy").to_json_file(&legacy).unwrap();
    modified(&legacy, 2);
    let original = fs::read(&legacy).unwrap();
    let mut app = opened_menu(root, &current);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, legacy);

    let journal = legacy.with_file_name(".sanctuary.json.sleep-journal-v2.json");
    fs::write(&journal, b"invalid journal").unwrap();
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(&legacy, root).unwrap();
    assert!(manifest.published_journal_len(&loaded).is_err());
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    let cards = &app.world().resource::<Shelf>().catalog.slots;
    assert_eq!(cards.len(), 1);
    assert_eq!(cards[0].target.path, current);
    assert_eq!(fs::read(legacy).unwrap(), original);
    assert_eq!(fs::read(journal).unwrap(), b"invalid journal");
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
    assert_heading(&mut app, Screen::ConfirmLoad, "Load World 3?\nDay 1 · 0 creatures\nSeed 21\nTick 0");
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
    assert_heading(&mut app, Screen::Main, "Sanctuary · World 1");
    assert_main_hint(&mut app, Action::Continue, "Continue", "Latest · World 2");
    fs::write(&other, b"invalid pointer").unwrap();
    modified(&other, 2);
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    click(&mut app, Action::Back);
    assert_heading(&mut app, Screen::Main, "World 2 save unavailable");
    assert_main_hint(&mut app, Action::Continue, "Continue", "Retry latest save");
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
    assert_main_hint(&mut app, Action::Continue, "Continue", "Reload · World 1");
    click(&mut app, Action::Continue);
    assert_heading(&mut app, Screen::ConfirmLoad, "Load World 1?\nDay 1 · 0 creatures\nSeed 21\nTick 0");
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
    click(&mut app, Action::Back);
    assert_heading(&mut app, Screen::Main, "World 2 save unavailable");
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    click(&mut app, Action::Sanctuary(Control::Load(0)));
    assert_heading(&mut app, Screen::ConfirmLoad, "Load World 1?");
    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    click(&mut app, Action::Back);
    assert_heading(&mut app, Screen::Main, "World 2 save unavailable");
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "World 2");
    click(&mut app, Action::Back);
    let digest = publish(root, &current, "new edit", 3);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination: current, checkpoint_tick: Tick(0) });
    settle(&mut app);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().digest, digest);
}

#[test]
fn startup_recovery_uses_only_numbered_plain_shelf_directories() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path().join("world-slots");
    for number in [2, 6, 7] {
        fs::create_dir_all(root.join(format!("world-{number}"))).unwrap();
    }
    fs::write(root.join("world-3"), b"not a directory").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(root.join("world-2"), root.join("world-4")).unwrap();
    #[cfg(windows)]
    if let Err(err) = std::os::windows::fs::symlink_dir(root.join("world-2"), root.join("world-4")) {
        assert_eq!(err.raw_os_error(), Some(1314)); // Symlink privilege unavailable.
    }
    assert_eq!(
        super::super::recovery_world_paths(&root),
        vec![(2, root.join("world-2/sanctuary.json")), (6, root.join("world-6/sanctuary.json"))]
    );
}

#[test]
fn keep_window_open_shows_verified_alternatives_without_a_live_owner() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    let other = root.join("world-slots/world-1/sanctuary.json");
    publish(root, &other, "rescued", 1);
    let original = fs::read(&other).unwrap();
    fs::write(&current, b"broken pointer").unwrap();
    let mut app = super::super::load_tests::input_fixture();
    app.add_systems(Update, handle_input);
    let mut app = menu_with_shelf(app, root, &current);
    assert_eq!(load_availability(app.world()), LoadAvailability::Unavailable);
    save_and_quit(&mut app);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::QuitStopped);
    app.update();
    click(&mut app, Action::Back);
    app.update();
    click(&mut app, Action::Worlds);
    assert_heading(&mut app, Screen::Recovery, "Verified saves\nWorld 1");
    assert_heading(&mut app, Screen::Recovery, "Unavailable\nCurrent Island");
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.rows(), &RECOVERY);
    assert!(state.slot_to_load.is_none() && state.screen.owns_quit_input());
    app.update();
    click(&mut app, Action::Back);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Stopped);
    assert!(app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused);
    assert!(app.should_exit().is_none());
    assert_eq!(fs::read(&other).unwrap(), original);
    assert_eq!(fs::read(&current).unwrap(), b"broken pointer");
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
fn live_menu(root: &Path) -> (App, crate::ProductionVoxelLaunchConfig, PathBuf, PathBuf) {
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
    (app, launch, current, other)
}

#[cfg(feature = "production-voxel-frontend")]
fn wait_for_menu(app: &mut App, ready: impl Fn(&App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(120);
    while !ready(app) {
        let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
        assert!(
            app.should_exit().is_none() && Instant::now() < deadline,
            "unexpected exit or timeout: {} {:?}",
            ux.last_action,
            ux.last_error
        );
        std::thread::sleep(Duration::from_millis(1));
        app.update();
    }
}

#[cfg(feature = "production-voxel-frontend")]
fn wait_for_save(app: &mut App, path: &Path, tick: Tick) {
    wait_for_menu(app, |app| {
        let Some(owner) = app.world().get_non_send::<ProductionGpuBrainRuntimeResource>() else { return false };
        let runtime = &owner.runtime;
        assert!(!runtime.persistence_failed_for_shutdown(), "{}", runtime.persistence_shutdown_diagnostics());
        if !runtime.persistence_idle_for_shutdown() {
            return false;
        }
        assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Complete {
            destination, checkpoint_tick
        } if destination == path && *checkpoint_tick == tick));
        true
    });
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn cold_quit_and_resume_after_cancel_and_back_do_not_promote_the_launcher_world() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (app, mut launch, current, other) = live_menu(scratch.path());
    let original = fs::read(&current).unwrap();
    let stamp = fs::metadata(&current).unwrap().modified().unwrap();
    let untouched = |mut app: App| {
        assert_eq!(load_availability(app.world()), LoadAvailability::Ready);
        save_and_quit(&mut app);
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        assert!(app.world().resource::<MenuState>().quit.is_none());
        drop(app);
        assert_eq!(fs::read(&current).unwrap(), original);
        assert_eq!(fs::metadata(&current).unwrap().modified().unwrap(), stamp);
    };
    untouched(app);

    launch.world_source = crate::ProductionWorldSource::LoadExisting;
    launch.app_launch.start_paused = false;
    launch.resume_island(261227).unwrap();
    let (mut app, _) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.init_resource::<Messages<ActionRequest>>();
    settle(&mut app);
    #[cfg(feature = "gpu-tests")]
    crate::bevy_shell::enable_authoritative_worker_for_test(&mut app);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, other);
    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    fs::remove_file(&other).unwrap();
    for _ in 0..2 {
        click(&mut app, Action::Continue);
        assert_recovery_menu(&mut app, "World 2");
        click(&mut app, Action::Back);
        assert_heading(&mut app, Screen::Main, "World 2 save unavailable");
    }
    untouched(app);
}

#[cfg(all(feature = "production-voxel-frontend", feature = "gpu-tests"))]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn cold_quit_waits_for_restored_sleep_and_preserves_the_journal_unless_edited() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, mut launch, current, other) = live_menu(scratch.path());
    // Leave a real Completed checkpoint with its promotion in the journal.
    let entity = crate::bevy_shell::run_authoritative_command(app.world_mut(), |runtime| {
        let (id, entity) = runtime.world().organism_entity_ids()[0];
        for _ in 0..8 {
            runtime.tick()?;
        }
        runtime.request_recovery_sleep(id)?;
        for _ in 0..128 {
            runtime.tick()?;
            runtime.finish_checkpoint_publication(Duration::from_secs(60))?;
            if matches!(
                runtime.sleep_state_for_test(id)?.consolidation,
                alife_core::ConsolidationState::Completed { .. }
            ) {
                runtime.tick()?;
                runtime.finish_checkpoint_publication(Duration::from_secs(60))?;
                return Ok(entity);
            }
        }
        panic!("sleeper did not reach Completed");
    })
    .unwrap();
    drop(app);
    let assets = &launch.app_launch.asset_root;
    let (manifest, head) = GpuDurableSaveManifest::open_loaded(&current, assets).unwrap();
    assert!(manifest.published_journal_len(&head).unwrap() > 0);
    let tick = head.save.world.tick;
    modified(&current, 1);
    modified(&other, 2);
    let stamp = fs::metadata(&current).unwrap().modified().unwrap();
    launch.world_source = crate::ProductionWorldSource::LoadExisting;
    launch.resume_island(261227).unwrap();
    let resume = || {
        let (mut app, _) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
        app.init_resource::<Messages<ActionRequest>>();
        crate::bevy_shell::enable_authoritative_worker_for_test(&mut app);
        let runtime = &app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime;
        assert_eq!(runtime.exact_checkpoint_state_for_test().1, "AwaitingJournal");
        assert_eq!(load_availability(app.world()), LoadAvailability::Busy);
        app
    };
    let quit = |mut app: App| {
        save_and_quit(&mut app);
        wait_for_menu(&mut app, |app| app.should_exit().is_some());
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        let runtime = &app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime;
        assert!(runtime.persistence_idle_for_shutdown());
        assert_eq!(runtime.world().tick(), tick);
        runtime.manual_checkpoint_status().clone()
    };

    for immediate in [true, false] {
        let mut app = resume();
        if !immediate {
            wait_for_menu(&mut app, |app| load_availability(app.world()) == LoadAvailability::Ready);
            settle(&mut app);
            click(&mut app, Action::Continue);
            assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, other);
            app.update();
            click(&mut app, Action::CancelLoad);
            app.update();
        }
        assert_eq!(quit(app), GpuManualCheckpointStatus::Idle);
        assert_eq!(manifest.load().unwrap(), head);
        assert_eq!(fs::metadata(&current).unwrap().modified().unwrap(), stamp);
    }

    // An edit arriving after the opening observation but before the paused
    // worker drains must still reach the ordinary exact quit checkpoint.
    let mut app = resume();
    let mut edited = false;
    app.add_systems(
        Update,
        (move |world: &mut World| {
            if edited {
                return;
            }
            assert!(matches!(world.resource::<MenuState>().quit, Some(QuitRequest::DrainOpening)));
            assert_eq!(load_availability(world), LoadAvailability::Busy);
            crate::bevy_shell::run_authoritative_command(world, move |runtime| {
                runtime.rename_player_creature(entity, "Hazel").unwrap();
                Ok(())
            })
            .unwrap();
            edited = true;
        })
        .after(handle_input)
        .before(ProductionVoxelPresentationSet::LiveGpuTick),
    );
    assert_eq!(quit(app), GpuManualCheckpointStatus::Complete { destination: current, checkpoint_tick: tick });
    let saved = manifest.load().unwrap();
    assert_eq!(saved.save.world.tick, tick);
    assert_eq!(saved.save.world.objects.iter().find(|o| o.id == entity).unwrap().label, "Hazel");
}

#[cfg(all(windows, feature = "production-voxel-frontend"))]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn cold_quit_rechecks_a_locked_launcher_after_back_and_leaves_another_writer_alone() {
    use std::os::windows::fs::OpenOptionsExt;

    for locked_on_quit in [false, true] {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (mut app, launch, current, other) = live_menu(scratch.path());
        let newer = fs::read(&other).unwrap();
        let guard = fs::OpenOptions::new().read(true).share_mode(0).open(&current).unwrap();
        click(&mut app, Action::Worlds);
        assert_recovery_menu(&mut app, "Current Island");
        if locked_on_quit {
            click(&mut app, Action::Back);
            save_and_quit(&mut app);
            wait_for_menu(&mut app, |app| app.world().resource::<MenuState>().screen == Screen::QuitFailed);
            assert_eq!(load_availability(app.world()), LoadAvailability::Ready);
            drop(guard);
            // Another session published at the same tick before the player retried.
            let assets = &launch.app_launch.asset_root;
            let (_, before) = GpuDurableSaveManifest::open_loaded(&current, assets).unwrap();
            let replacement = GpuDurableSaveManifest::publish_snapshot(&current, assets, &before.save).unwrap();
            assert_ne!(replacement.digest, before.digest);
            app.update();
        } else {
            drop(guard);
            click(&mut app, Action::Back);
            assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.path, other);
        }
        let pointer = fs::read(&current).unwrap();
        let stamp = fs::metadata(&current).unwrap().modified().unwrap();
        save_and_quit(&mut app);
        wait_for_menu(&mut app, |app| app.should_exit().is_some());
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        let runtime = &app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime;
        assert_eq!(runtime.manual_checkpoint_status(), &GpuManualCheckpointStatus::Idle);
        drop(app);
        assert_eq!(fs::read(&current).unwrap(), pointer);
        assert_eq!(fs::metadata(&current).unwrap().modified().unwrap(), stamp);
        assert_eq!(fs::read(&other).unwrap(), newer);
    }
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn damaged_active_save_on_back_and_quit_keeps_the_live_copy_and_shows_recovery() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, _launch, current, other) = live_menu(scratch.path());
    let good = fs::read(&other).unwrap();
    fs::write(&current, b"broken pointer").unwrap();
    modified(&current, 3);
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "Current Island");
    click(&mut app, Action::Back);
    save_and_quit(&mut app);
    wait_for_menu(&mut app, |app| app.world().resource::<MenuState>().screen == Screen::QuitStopped);
    assert_eq!(load_availability(app.world()), LoadAvailability::Unavailable);
    app.update();
    click(&mut app, Action::Back);
    app.update();
    click(&mut app, Action::Worlds);
    assert_heading(&mut app, Screen::Recovery, "Verified saves\nWorld 2");
    assert_heading(&mut app, Screen::Recovery, "Unavailable\nCurrent Island");
    assert!(app.should_exit().is_none());
    assert!(app.world().resource::<ProductionGpuBrainTickScheduleResource>().is_paused());
    assert!(app.world().get_non_send::<ProductionGpuBrainRuntimeResource>().is_some());
    assert_eq!(fs::read(&other).unwrap(), good);
    assert_eq!(fs::read(&current).unwrap(), b"broken pointer");
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn confirmed_switch_to_a_same_tick_world_still_saves_that_world_on_quit() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, launch, current, other) = live_menu(scratch.path());
    let original = fs::read(&current).unwrap();
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, other);
    app.update();
    click(&mut app, Action::ConfirmLoad);
    settle(&mut app);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    assert_eq!(ux.last_error, None);
    assert_eq!(Path::new(&ux.settings.runtime_save_path), other);
    let stamp = fs::metadata(&other).unwrap().modified().unwrap();
    save_and_quit(&mut app);
    wait_for_menu(&mut app, |app| app.should_exit().is_some());
    assert_eq!(app.should_exit(), Some(AppExit::Success));
    let Some(QuitRequest::Checkpoint { destination, tick }) = &app.world().resource::<MenuState>().quit else {
        panic!("switching worlds must request a checkpoint");
    };
    assert_eq!(destination, &other);
    let (_, saved) = GpuDurableSaveManifest::open_loaded(&other, &launch.app_launch.asset_root).unwrap();
    assert_eq!(saved.save.world.tick, *tick);
    assert_ne!(fs::metadata(&other).unwrap().modified().unwrap(), stamp);
    assert_eq!(fs::read(&current).unwrap(), original);
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn rejected_close_retains_retry_after_an_older_save_finishes_at_the_same_tick() {
    use save_feedback::{SaveBannerKind, SaveFeedbackState};

    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, launch, current, _) = live_menu(scratch.path());
    // Dismiss the opening menu while paused, just as before an in-game quick save.
    app.world_mut().resource_mut::<MenuState>().close(false);
    // Freeze the first request and make a later edit before any persistence poll.
    let (id, tick, lock) = app.world_mut().resource_scope(|world, mut ux: Mut<Fvr05ProductionUxStateResource>| {
        let mut owner = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>().unwrap();
        let rt = &mut owner.runtime;
        let id = rt.world().organism_entity_ids()[0].1;
        rt.rename_player_creature(id, "Cedar").unwrap();
        assert!(save(&mut ux, Some(&mut *rt)));
        rt.rename_player_creature(id, "Linden").unwrap();
        let lock =
            fs::File::options().read(true).write(true).open(ux.ui_settings_path.with_added_extension("lock")).unwrap();
        lock.try_lock().unwrap();
        (id, rt.world().tick(), lock)
    });
    app.world_mut().resource_mut::<MenuState>().native_close_requested = true;
    settle(&mut app);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmQuit);
    settle(&mut app);
    click(&mut app, Action::Quit);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::QuitFailed);
    let error = app.world().resource::<Fvr05ProductionUxStateResource>().last_error.clone().unwrap();
    assert!(error.contains("Another session is saving this profile"));
    drop(lock);
    wait_for_save(&mut app, &current, tick);
    let observed_complete = |app: &App| {
        matches!(
            app.world().resource::<Fvr05ProductionUxStateResource>().last_manual_checkpoint_status,
            Some(GpuManualCheckpointStatus::Complete { .. })
        )
    };
    wait_for_menu(&mut app, observed_complete);
    let saved_name = || {
        let (_, saved) = GpuDurableSaveManifest::open_loaded(&current, &launch.app_launch.asset_root).unwrap();
        assert_eq!(saved.save.world.tick, tick);
        saved.save.world.objects.iter().find(|o| o.id == id).unwrap().label.clone()
    };
    assert_eq!(saved_name(), "Cedar");
    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error, Some(error));
    assert_heading(&mut app, Screen::QuitFailed, "Save file busy");
    click(&mut app, Action::Back);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
    assert_eq!(app.world().resource::<SaveFeedbackState>().kind, SaveBannerKind::Failed);
    assert!(app.should_exit().is_none());
    settle(&mut app); // Release Stay and refresh the Main shelf before retrying.

    click(&mut app, Action::Save);
    wait_for_save(&mut app, &current, tick);
    wait_for_menu(&mut app, observed_complete);
    assert_eq!(app.world().resource::<SaveFeedbackState>().kind, SaveBannerKind::Saved);
    assert_eq!(saved_name(), "Linden");
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, current);
}

#[cfg(all(windows, feature = "production-voxel-frontend"))]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn failed_publication_keeps_the_live_edit_and_allows_continue_and_retry() {
    use std::os::windows::fs::OpenOptionsExt;

    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, launch, current, other) = live_menu(scratch.path());
    let original = fs::read(&current).unwrap();
    let (id, tick) = crate::bevy_shell::run_authoritative_command(app.world_mut(), |runtime| {
        let id = runtime.world().organism_entity_ids()[0].1;
        runtime.rename_player_creature(id, "Willow").unwrap();
        Ok((id, runtime.world().tick()))
    })
    .unwrap();
    let lock = current.parent().unwrap().join(".gpu-checkpoint-publish.lock");
    let guard = fs::OpenOptions::new().read(true).share_mode(0).open(lock).unwrap();
    click(&mut app, Action::Save);
    wait_for_menu(&mut app, |app| {
        app.world().get_non_send::<ProductionGpuBrainRuntimeResource>().is_some_and(|owner| {
            matches!(owner.runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { destination, .. }
                if destination == &current)
        })
    });
    drop(guard);
    wait_for_menu(&mut app, |app| {
        load_availability(app.world()) == LoadAvailability::Ready
            && app.world().resource::<Fvr05ProductionUxStateResource>().last_error.is_some()
    });
    assert_eq!(fs::read(&current).unwrap(), original);
    let live = app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
    assert_eq!(live.entity(id).unwrap().label, "Willow");
    assert_eq!(live.tick(), tick);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, other);
    assert!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error.is_some());
    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    click(&mut app, Action::Save);
    wait_for_save(&mut app, &current, tick);
    let (_, saved) = GpuDurableSaveManifest::open_loaded(&current, &launch.app_launch.asset_root).unwrap();
    assert_eq!(saved.save.world.objects.iter().find(|o| o.id == id).unwrap().label, "Willow");
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<Fvr05ProductionUxStateResource>().last_error, None);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, current);
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
#[ignore = "Requires Vulkan and production new-game assets. Silent windowless app."]
fn live_menu_save_continue_and_confirm_restore_the_edit_and_reject_a_changed_selection() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, launch, current, other) = live_menu(scratch.path());
    let assets = launch.app_launch.asset_root;
    let (_, original) = GpuDurableSaveManifest::open_loaded(&current, &assets).unwrap();
    let held = other.with_file_name("unavailable.json");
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
        wait_for_save(&mut app, &current, original.save.world.tick);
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
            // Lose an offered pointer between the two manual saves. Only
            // acceptance of the second save at the same tick may supersede it.
            modified(&current, 1);
            modified(&other, 2);
            click(&mut app, Action::Continue);
            assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().path, other);
            app.update();
            click(&mut app, Action::CancelLoad);
            app.update();
            fs::rename(&other, &held).unwrap();
            click(&mut app, Action::Continue);
            assert_recovery_menu(&mut app, "World 2");
            click(&mut app, Action::Back);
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

    fs::rename(&held, &other).unwrap();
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

#[test]
fn active_slot_path_aliases_block_deletion_and_prevent_duplicate_cards() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let slots = root.join("world-slots");
    let world1 = slot_dir(&slots, 0).join("sanctuary.json");
    let world2 = slot_dir(&slots, 1).join("sanctuary.json");
    publish(root, &world1, "one", 1);
    publish(root, &world2, "two", 2);

    let dotted = root.join(".").join("world-slots").join("world-1").join("sanctuary.json");
    #[cfg(not(windows))]
    let aliases = [dotted];
    #[cfg(windows)]
    let aliases = {
        let canonical = fs::canonicalize(&world1).unwrap();
        let text = canonical.to_str().unwrap();
        let upper = PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text).to_ascii_uppercase());
        [dotted, canonical, upper]
    };

    for alias in aliases {
        let cat = catalog(&slots, &alias, root, Screen::Worlds, None);
        assert_eq!(cat.slots.len(), 2, "alias {} must not duplicate active slot", alias.display());
        assert!(cat.slots.iter().all(|s| s.managed));
        assert!(!cat.active_unavailable);

        let mut app = opened_menu(root, &alias);
        assert_heading(&mut app, Screen::Main, "Sanctuary · World 1");
        click(&mut app, Action::Worlds);
        let cards = &app.world().resource::<Shelf>().catalog.slots;
        let idx1 = cards.iter().position(|s| same_path_identity(&s.target.path, &world1)).unwrap();
        let idx2 = cards.iter().position(|s| same_path_identity(&s.target.path, &world2)).unwrap();
        let rows = app.world().resource::<MenuState>().rows();
        assert!(!rows.iter().any(|(action, _)| *action == Action::Sanctuary(Control::Delete(idx1))));
        assert!(rows.iter().any(|(action, _)| *action == Action::Sanctuary(Control::Delete(idx2))));

        // Direct removal of the active slot must also be refused even if the
        // runtime save path was recorded with a different case or prefix alias.
        let mut shelf = app.world_mut().remove_resource::<Shelf>().unwrap();
        remove(app.world_mut(), &mut shelf, world1.clone());
        assert!(shelf.operation.is_none());
        remove(app.world_mut(), &mut shelf, alias.clone());
        assert!(shelf.operation.is_none());
        app.world_mut().insert_resource(shelf);
        assert!(world1.is_file());
    }
}

#[test]
fn verified_manifest_rejects_directories_and_reparse_links() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let slots = root.join("world-slots");
    let real = root.join("island.json");
    publish(root, &real, "real", 1);
    assert!(verified_manifest(&real, root).is_ok());

    let dir_slot = slot_dir(&slots, 0).join("sanctuary.json");
    fs::create_dir_all(&dir_slot).unwrap();
    assert!(matches!(
        verified_manifest(&dir_slot, root),
        Err(crate::GpuRuntimeError::InvalidProductionFrontend { .. })
    ));

    let cat = catalog(&slots, &real, root, Screen::Worlds, None);
    assert_eq!(cat.slots.len(), 1);
    assert_eq!(cat.slots[0].target.path, real);
    assert!(cat.unavailable.iter().any(|name| name == "World 1"), "{:?}", cat.unavailable);

    let link_slot = slot_dir(&slots, 1).join("sanctuary.json");
    fs::create_dir_all(link_slot.parent().unwrap()).unwrap();
    #[cfg(unix)]
    let linked = {
        std::os::unix::fs::symlink(&real, &link_slot).unwrap();
        true
    };
    #[cfg(windows)]
    let linked = match std::os::windows::fs::symlink_file(&real, &link_slot) {
        Ok(()) => true,
        Err(err) => {
            assert_eq!(err.raw_os_error(), Some(1314));
            false
        }
    };
    #[cfg(not(any(unix, windows)))]
    let linked = false;
    if linked {
        assert!(matches!(
            verified_manifest(&link_slot, root),
            Err(crate::GpuRuntimeError::InvalidProductionFrontend { .. })
        ));
        let cat = catalog(&slots, &real, root, Screen::Worlds, None);
        assert_eq!(cat.slots.len(), 1);
        assert!(cat.unavailable.iter().any(|name| name == "World 2"), "{:?}", cat.unavailable);
    }
}

// Read-only observations for the fresh-process GPU playtest. Let the menu start and poll its own scan.
#[cfg(feature = "production-voxel-frontend")]
impl Shelf {
    pub(in crate::production_voxel_renderer::menu) fn admitted_resume_digest(
        &self,
        seed: u64,
        tick: Tick,
    ) -> crate::GpuSaveManifestDigest {
        assert_eq!(self.scans_started, 0);
        assert!(self.catalog.slots.is_empty());
        let [entry] = self.verified.entries.as_slice() else {
            panic!("Resume admission must seed exactly one launcher proof before the first frame");
        };
        assert_eq!(entry.launcher_seed, Some(seed));
        assert_eq!((entry.summary.seed, entry.summary.tick), (seed, tick.raw()));
        entry.summary.digest.clone()
    }

    pub(in crate::production_voxel_renderer::menu) fn first_main_card(
        &self,
        newborn: alife_core::OrganismId,
    ) -> Option<&SelectedSave> {
        if self.scans_started == 0 || self.scan.is_some() {
            return None;
        }
        assert_eq!(self.screen, Screen::Main);
        assert_eq!(self.scans_started, 1);
        assert_eq!((self.verified.cold_verifications, self.verified.fast_hits), (0, 1));
        assert!(self.available(Action::Continue));
        let [card] = self.catalog.slots.as_slice() else {
            panic!("first Main scan must offer the reopened Island");
        };
        assert!(!card.managed);
        assert!(card.residents.iter().any(|(id, _)| *id == newborn));
        Some(&card.target)
    }
}

// Exercise the launcher admission and real first Main scan without starting a GPU runtime.
fn admitted_menu(root: &Path, current: &Path, save: &PortableSaveFile) -> App {
    let mut launch =
        crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path()).unwrap();
    launch.ui_settings_path = Some(root.join("settings.json"));
    launch.app_launch.asset_root = root.to_owned();
    launch.resume_island(save.deterministic_seed).unwrap();
    assert_eq!(launch.app_launch.save_path, current);
    let mut app = super::super::load_tests::input_app();
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().save_metadata.save_id.clone_from(&save.save_id);
    configure_shelf(&mut app, root, current);
    let mut resume = crate::production_voxel_frontend::open_verified_resume(&launch, root).unwrap();
    VerifiedEntry::take_from_resume(&mut resume)
        .expect("ordinary launcher save should produce a proof")
        .install(&mut app);
    app
}

#[test]
fn first_main_scan_revalidates_the_admitted_island_without_cold_redecode() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("phase3-new-game-21.json");
    let save = fixture_with_identity("original", 21, "phase3-new-game-21");
    let digest = GpuDurableSaveManifest::publish_snapshot(&current, root, &save).unwrap().digest;
    let mut app = admitted_menu(root, &current, &save);
    settle(&mut app);
    let shelf = app.world().resource::<Shelf>();
    assert_eq!(shelf.catalog.slots[0].target.digest, digest);
    assert_eq!((shelf.verified.cold_verifications, shelf.verified.fast_hits), (0, 1));
    click(&mut app, Action::Continue);
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.screen, Screen::ConfirmLoad);
    assert_eq!(state.slot_to_load.as_ref().unwrap().digest, digest);
    let verified = &app.world().resource::<Shelf>().verified;
    assert_eq!((verified.cold_verifications, verified.fast_hits), (0, 2));
}

#[test]
fn first_main_scan_cold_opens_a_replaced_or_damaged_launcher_after_admission() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("phase3-new-game-21.json");
    let save = fixture_with_identity("original", 21, "phase3-new-game-21");
    let original = GpuDurableSaveManifest::publish_snapshot(&current, root, &save).unwrap().digest;
    modified(&current, 1);
    let mut app = admitted_menu(root, &current, &save);
    let replacement = GpuDurableSaveManifest::publish_snapshot(&current, root, &save).unwrap().digest;
    assert_ne!(original, replacement);
    modified(&current, 1);
    settle(&mut app);
    let shelf = app.world().resource::<Shelf>();
    assert_eq!((shelf.verified.cold_verifications, shelf.verified.fast_hits), (1, 0));
    assert_eq!(shelf.catalog.slots[0].target.digest, replacement);
    drop(app);

    let mut app = admitted_menu(root, &current, &save);
    // Keep the pointer unchanged and preserve both journal length and mtime.
    let header: serde_json::Value = serde_json::from_slice(&fs::read(&current).unwrap()).unwrap();
    let journal = root.join(header["gpu_checkpoint_authority"]["journal"]["file_name"].as_str().unwrap());
    let stamp = fs::metadata(&journal).unwrap().modified().unwrap();
    let mut bytes = fs::read(&journal).unwrap();
    bytes[0] ^= 1;
    fs::write(&journal, bytes).unwrap();
    fs::File::options().write(true).open(&journal).unwrap().set_modified(stamp).unwrap();
    settle(&mut app);
    let shelf = app.world().resource::<Shelf>();
    assert_eq!((shelf.verified.cold_verifications, shelf.verified.fast_hits), (1, 0));
    assert!(shelf.catalog.slots.is_empty());
    assert!(shelf.catalog.active_unavailable);
}

#[test]
fn reopen_continue_and_shelf_browsing_revalidate_unchanged_saves_without_cold_redecode() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    let other = root.join("world-slots/world-2/sanctuary.json");
    publish(root, &current, "current", 1);
    let other_digest = publish(root, &other, "other", 2);

    let mut app = opened_menu(root, &current);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 0)
    );
    assert_main_hint(&mut app, Action::Continue, "Continue", "Latest · World 2");

    click(&mut app, Action::Continue);
    let state = app.world().resource::<MenuState>();
    assert_eq!(state.screen, Screen::ConfirmLoad);
    assert_eq!(state.slot_to_load.as_ref().unwrap().path, other);
    assert_eq!(state.slot_to_load.as_ref().unwrap().digest, other_digest);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 1)
    );

    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 2)
    );

    app.world_mut().resource_mut::<MenuState>().close(false);
    settle(&mut app);
    app.world_mut().resource_mut::<MenuState>().open(true);
    settle(&mut app);
    assert_main_hint(&mut app, Action::Continue, "Continue", "Latest · World 2");
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 3)
    );

    click(&mut app, Action::Worlds);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots.len(), 2);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (2, 4)
    );

    click(&mut app, Action::NewWorld);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots.len(), 2);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (2, 6)
    );

    click(&mut app, Action::Back);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (2, 7)
    );
}

#[test]
fn tampers_new_generations_legacy_journals_and_reparse_links_bypass_revalidation() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    let asset = root.join("checkpoint.bin");
    let asset_bytes = b"test lifetime state";
    fs::write(&asset, asset_bytes).unwrap();
    let mut save = fixture_save("current");
    save.assets.entries.push(alife_world::AssetManifestEntry {
        asset_id: "lifetime".into(),
        kind: alife_world::AssetKind::LifetimeState,
        relative_path: "checkpoint.bin".into(),
        digest: alife_world::PortableAssetDigest::for_bytes(asset_bytes),
        presence: alife_world::AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(asset_bytes.len() as u64),
        provenance: None,
    });
    let gen1 = GpuDurableSaveManifest::publish_snapshot(&current, root, &save).unwrap();
    modified(&current, 1);

    let mut app = opened_menu(root, &current);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 0)
    );

    let gen2 = GpuDurableSaveManifest::publish_snapshot(&current, root, &gen1.save).unwrap();
    modified(&current, 1);
    assert_ne!(gen2.digest, gen1.digest);
    click(&mut app, Action::Continue);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::ConfirmLoad);
    assert_eq!(app.world().resource::<MenuState>().slot_to_load.as_ref().unwrap().digest, gen2.digest);
    assert_eq!(
        (
            app.world().resource::<Shelf>().verified.cold_verifications,
            app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (2, 0)
    );
    app.update();
    click(&mut app, Action::CancelLoad);
    app.update();
    assert_eq!(app.world().resource::<Shelf>().verified.fast_hits, 1);

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let guard = fs::OpenOptions::new().read(true).share_mode(0).open(&current).unwrap();
        let fast_before = app.world().resource::<Shelf>().verified.fast_hits;
        click(&mut app, Action::Continue);
        assert_recovery_menu(&mut app, "Current Island");
        assert_eq!(app.world().resource::<Shelf>().verified.fast_hits, fast_before);
        drop(guard);
        click(&mut app, Action::Back);
        assert_eq!(app.world().resource::<Shelf>().catalog.slots.len(), 1);
    }

    let asset_stamp = fs::metadata(&asset).unwrap().modified().unwrap();
    fs::write(&asset, b"Xest lifetime state").unwrap();
    fs::File::options().write(true).open(&asset).unwrap().set_modified(asset_stamp).unwrap();
    let fast_before = app.world().resource::<Shelf>().verified.fast_hits;
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "Current Island");
    assert_eq!(app.world().resource::<Shelf>().verified.fast_hits, fast_before);
    fs::write(&asset, asset_bytes).unwrap();
    click(&mut app, Action::Back);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots.len(), 1);

    for prefix in [".island.json.save-g00000000000000000002-", ".island.json.sleep-journal-v2-g00000000000000000002-"] {
        let artifact = fs::read_dir(root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix)))
            .unwrap();
        let original = fs::read(&artifact).unwrap();
        let stamp = fs::metadata(&artifact).unwrap().modified().unwrap();
        let mut tampered = original.clone();
        tampered[0] = b'[';
        fs::write(&artifact, &tampered).unwrap();
        fs::File::options().write(true).open(&artifact).unwrap().set_modified(stamp).unwrap();
        let fast_before = app.world().resource::<Shelf>().verified.fast_hits;
        click(&mut app, Action::Continue);
        assert_recovery_menu(&mut app, "Current Island");
        assert_eq!(app.world().resource::<Shelf>().verified.fast_hits, fast_before);
        fs::write(&artifact, &original).unwrap();
        fs::File::options().write(true).open(&artifact).unwrap().set_modified(stamp).unwrap();
        click(&mut app, Action::Back);
        assert_eq!(app.world().resource::<Shelf>().catalog.slots.len(), 1);
    }

    let pointer_original = fs::read(&current).unwrap();
    let pointer_stamp = fs::metadata(&current).unwrap().modified().unwrap();
    let mut pointer_tampered = pointer_original;
    pointer_tampered[0] = b'[';
    fs::write(&current, &pointer_tampered).unwrap();
    fs::File::options().write(true).open(&current).unwrap().set_modified(pointer_stamp).unwrap();
    let fast_before = app.world().resource::<Shelf>().verified.fast_hits;
    click(&mut app, Action::Continue);
    assert_recovery_menu(&mut app, "Current Island");
    assert_eq!(app.world().resource::<Shelf>().verified.fast_hits, fast_before);

    let legacy_scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let legacy_root = legacy_scratch.path();
    let legacy = legacy_root.join("island.json");
    fixture_save("legacy").to_json_file(&legacy).unwrap();
    modified(&legacy, 1);
    let mut legacy_app = opened_menu(legacy_root, &legacy);
    assert_eq!(
        (
            legacy_app.world().resource::<Shelf>().verified.cold_verifications,
            legacy_app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 0)
    );
    click(&mut legacy_app, Action::Continue);
    assert_eq!(legacy_app.world().resource::<MenuState>().screen, Screen::ConfirmLoad);
    assert_eq!(legacy_app.world().resource::<Shelf>().verified.fast_hits, 1);
    legacy_app.update();
    click(&mut legacy_app, Action::CancelLoad);
    legacy_app.update();
    assert_eq!(legacy_app.world().resource::<Shelf>().verified.fast_hits, 2);
    fs::write(legacy.with_file_name(".island.json.sleep-journal-v2.json"), b"invalid journal").unwrap();
    click(&mut legacy_app, Action::Continue);
    assert_recovery_menu(&mut legacy_app, "Current Island");
    assert_eq!(legacy_app.world().resource::<Shelf>().verified.fast_hits, 2);

    let link_scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let link_root = link_scratch.path();
    let real = link_root.join("island.json");
    let link_slot = link_root.join("world-slots/world-2/sanctuary.json");
    publish(link_root, &real, "real", 1);
    let mut link_app = opened_menu(link_root, &real);
    assert_eq!(
        (
            link_app.world().resource::<Shelf>().verified.cold_verifications,
            link_app.world().resource::<Shelf>().verified.fast_hits,
        ),
        (1, 0)
    );
    fs::create_dir_all(link_slot.parent().unwrap()).unwrap();
    #[cfg(unix)]
    let linked = {
        std::os::unix::fs::symlink(&real, &link_slot).unwrap();
        true
    };
    #[cfg(windows)]
    let linked = match std::os::windows::fs::symlink_file(&real, &link_slot) {
        Ok(()) => true,
        Err(err) => {
            assert_eq!(err.raw_os_error(), Some(1314));
            false
        }
    };
    #[cfg(not(any(unix, windows)))]
    let linked = false;
    if linked {
        // A symlink pointing to an already-cached canonical save must still be
        // rejected on Worlds without fast-hitting, while the real save reuses
        // its proof.
        click(&mut link_app, Action::Worlds);
        let cat = &link_app.world().resource::<Shelf>().catalog;
        assert_eq!(cat.slots.len(), 1);
        assert_eq!(cat.slots[0].target.path, real);
        assert!(cat.unavailable.iter().any(|name| name == "World 2"), "{:?}", cat.unavailable);
        assert_eq!(
            (
                link_app.world().resource::<Shelf>().verified.cold_verifications,
                link_app.world().resource::<Shelf>().verified.fast_hits,
            ),
            (1, 1)
        );
    }
}

#[test]
fn created_world_transition_to_confirm_load_skips_dead_new_world_scan() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let current = root.join("island.json");
    let created = root.join("world-slots/world-1/sanctuary.json");
    publish(root, &current, "current", 1);
    let created_digest = publish(root, &created, "created", 2);

    let mut app = opened_menu(root, &current);
    click(&mut app, Action::NewWorld);
    let scans_before = app.world().resource::<Shelf>().scans_started;
    let target = verified_save(&created, true, root).unwrap();
    app.world_mut().resource_mut::<MenuState>().sanctuary_busy = true;
    app.world_mut().resource_mut::<Shelf>().operation =
        Some(IoTaskPool::get().spawn(async move { Ok(ShelfChange::Created(target)) }));

    let deadline = Instant::now() + Duration::from_secs(10);
    while app.world().resource::<Shelf>().operation.is_some() {
        app.update();
        assert!(Instant::now() < deadline, "shelf operation never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
    settle(&mut app);

    let state = app.world().resource::<MenuState>();
    assert_eq!(state.screen, Screen::ConfirmLoad);
    let selection = state.slot_to_load.as_ref().unwrap();
    assert_eq!(selection.path, created);
    assert_eq!(selection.digest, created_digest);
    assert_eq!(app.world().resource::<Shelf>().scans_started, scans_before);
}

// Model the instant before a scan returns without blocking an I/O worker.
fn scanning(root: &Path, screen: Screen) -> (App, ScanResult) {
    let current = root.join("island.json");
    publish(root, &current, "current", 1);
    let mut app = super::super::load_tests::input_app();
    configure_shelf(&mut app, root, &current);
    let mut menu = app.world_mut().resource_mut::<MenuState>();
    menu.screen = screen;
    if screen == Screen::Main {
        menu.selected = MAIN.iter().position(|r| r.0 == Action::Continue).unwrap();
    }
    app.insert_resource(Shelf {
        screen,
        scan: Some(IoTaskPool::get().spawn(std::future::pending())),
        continue_pending: screen == Screen::Main,
        ..default()
    });
    app.update();
    let catalog = catalog(&root.join("world-slots"), &current, root, screen, None);
    assert_eq!(catalog.slots.len(), 1);
    (app, ScanResult { catalog, verified: default() })
}

// Wait for just this task, without advancing the app past the input under test.
fn ready(app: &App) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.world().resource::<Shelf>().scan.as_ref().is_some_and(|task| !task.is_finished()) {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

fn complete_on_next_frame(app: &mut App, result: ScanResult) {
    app.world_mut().resource_mut::<Shelf>().scan = Some(IoTaskPool::get().spawn(async move { result }));
    ready(app);
}

#[test]
fn scan_completion_preserves_visible_new_and_navigation_from_back() {
    for navigate in [false, true] {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (mut app, result) = scanning(scratch.path(), Screen::Worlds);
        if navigate {
            frame(&mut app, &[KeyCode::ArrowDown], false);
            frame(&mut app, &[], false);
        }
        let menu = app.world().resource::<MenuState>();
        assert_eq!(menu.rows()[menu.selected].0, if navigate { Action::Back } else { Action::NewWorld });
        complete_on_next_frame(&mut app, result);
        if navigate {
            frame(&mut app, &[KeyCode::ArrowDown, KeyCode::Enter], false);
        } else {
            frame(&mut app, &[], false);
            let menu = app.world().resource::<MenuState>();
            assert_eq!(menu.rows()[menu.selected].0, Action::NewWorld);
            assert_eq!(app.world().resource::<Shelf>().catalog.slots.len(), 1);
            frame(&mut app, &[KeyCode::Enter], false);
        }
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::NewWorld);
        ready(&app);
    }
}

#[test]
fn scan_completion_respects_pressed_back_before_enter() {
    for pointer in [true, false] {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (mut app, result) = scanning(scratch.path(), Screen::Worlds);
        if pointer {
            let world = app.world_mut();
            let mut buttons = world.query::<(&MenuButton, &mut UiPointer)>();
            let (_, mut press) =
                buttons.iter_mut(world).find(|(b, _)| b.screen == Screen::Worlds && b.action == Action::Back).unwrap();
            *press = UiPointer::Pressed;
            world.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        } else {
            queue_click(&mut app, Action::Back);
        }
        complete_on_next_frame(&mut app, result);
        frame(&mut app, &[KeyCode::Enter], false);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        assert!(app.world().resource::<MenuState>().slot_to_load.is_none());
        ready(&app);
    }
}

#[test]
fn scan_completion_cannot_follow_redirected_continue() {
    for simultaneous in [true, false] {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let (mut app, result) = scanning(scratch.path(), Screen::Main);
        if !simultaneous {
            frame(&mut app, &[KeyCode::Tab], false);
        }
        complete_on_next_frame(&mut app, result);
        frame(&mut app, if simultaneous { &[KeyCode::Tab] } else { &[] }, false);
        let menu = app.world().resource::<MenuState>();
        assert_eq!(menu.screen, Screen::Main);
        assert_eq!(menu.rows()[menu.selected].0, Action::Worlds);
        assert!(menu.slot_to_load.is_none());
        assert_main_hint(&mut app, Action::Continue, "Continue", "Reload last save");
    }
}

#[test]
fn scan_completion_after_escape_requires_fresh_continue() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, _) = scanning(scratch.path(), Screen::Main);
    frame(&mut app, &[], false);
    assert!(app.world().resource::<Shelf>().continue_pending);
    frame(&mut app, &[KeyCode::Escape], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Closed);
    assert!(app.world().resource::<Shelf>().scan.is_none());
    frame(&mut app, &[], false);
    frame(&mut app, &[KeyCode::Escape], false);
    ready(&app);
    frame(&mut app, &[], false);
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
    queue_click(&mut app, Action::Continue);
    app.update();
    assert_main_hint(&mut app, Action::Continue, "Continue", "Checking saves…");
    ready(&app);
    app.update();
    let menu = app.world().resource::<MenuState>();
    assert_eq!(menu.screen, Screen::ConfirmLoad);
    assert_eq!(menu.load_phase, LoadPhase::Confirming);
    assert_eq!(menu.slot_to_load.as_ref().unwrap().path, scratch.path().join("island.json"));
}

#[test]
fn scan_completion_cannot_transfer_continue_to_new_checkpoint() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let (mut app, _) = scanning(scratch.path(), Screen::Main);
    let destination = scratch.path().join("world-slots/world-1/sanctuary.json");
    let digest = publish(scratch.path(), &destination, "newer", 2);
    observe(&mut app, GpuManualCheckpointStatus::Complete { destination, checkpoint_tick: Tick(1) });
    app.update();
    ready(&app);
    app.update();
    assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
    assert_eq!(app.world().resource::<Shelf>().catalog.slots[0].target.digest, digest);
}
