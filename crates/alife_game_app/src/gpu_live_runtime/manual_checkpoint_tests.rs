//! Deliver Finalize to the real worker after publishing a paused edit.
use super::*;
use alife_world::{persistence::AssetManifest, HeadlessScenarioBuilder};
use std::fs;

fn committed_edit(label: &str) -> (PathBuf, GpuLiveCheckpointDurability) {
    let root = std::env::temp_dir().join(format!(
        "alife-manual-checkpoint-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let world = HeadlessScenarioBuilder::new(73_129).food("food", Vec3f::ZERO, 0.25).build().unwrap();
    let mut save = PortableSaveFile::from_headless_world(
        "initial",
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let (durable_manifest, initial) =
        GpuDurableSaveManifest::publish_snapshot_loaded(root.join("live.json"), &root, &save).unwrap();
    save.save_id = "paused-edit".to_owned();
    let (_, published) =
        durable_manifest.compare_and_swap_loaded_for_checkpoint(&initial.digest, &save).unwrap().unwrap();
    assert_ne!(initial.digest, published.digest);
    assert_eq!(initial.save.world.tick, published.save.world.tick);
    let store = GpuCheckpointAssetStore::new(root.clone()).unwrap();
    (
        root,
        GpuLiveCheckpointDurability {
            store,
            durable_manifest,
            published,
            sleep_journal_entry_count: 0,
            pending_restore: Default::default(),
            legacy_journal_source: None,
        },
    )
}

fn finalize(durability: GpuLiveCheckpointDurability, destination: PathBuf) -> ExactPopulationCheckpointWorkerFinalV1 {
    let request = ManualCheckpointRequestV1 {
        earliest_transaction: 1,
        checkpoint_tick: durability.published.save.world.tick,
        destination,
    };
    let (command, commands) = mpsc::sync_channel(1);
    let (events, event) = mpsc::sync_channel(1);
    assert!(command
        .send(ExactPopulationCheckpointWorkerCommandV1::Finalize { promotions: Vec::new(), manual: Some(request) })
        .is_ok());
    run_exact_population_checkpoint_finalize_worker(durability, commands, events);
    let ExactPopulationCheckpointWorkerEventV1::Final(report) = event.recv().unwrap() else {
        panic!("expected the final publication report");
    };
    report
}

#[test]
fn independent_copy_error_and_live_conflict_are_not_recency_warnings() {
    let (root, durability) = committed_edit("conflict");
    let copy = root.join("copy.json");
    fs::write(&copy, b"broken").unwrap();
    let report = finalize(durability, copy.clone());
    report.result.unwrap();
    let completion = report.manual_completion.unwrap();
    assert_eq!(completion.destination, copy);
    assert!(completion.copy_error.is_some());
    assert_eq!(fs::read(copy).unwrap(), b"broken");
    let durability = report.durability;
    let path = durability.durable_manifest.save_path().to_owned();
    let newer = GpuDurableSaveManifest::publish_snapshot(&path, &root, &durability.published.save).unwrap();
    assert_ne!(newer.digest, durability.published.digest);
    let report = finalize(durability, path);
    assert!(matches!(
        report.result,
        Err(GameAppShellError::GpuRuntime(alife_runtime::GpuRuntimeError::GpuCheckpointManifestConflict { .. }))
    ));
    assert!(report.manual_completion.is_none());
    assert_eq!(report.durability.durable_manifest.load().unwrap(), newer);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn lock_denied_between_exact_publication_and_finalize_preserves_success_and_next_cas() {
    use std::os::windows::fs::OpenOptionsExt;
    let (root, durability) = committed_edit("lock");
    let path = root.join("live.json");
    let published = durability.published.clone();
    let held = fs::OpenOptions::new().read(true).share_mode(0).open(root.join(".gpu-checkpoint-publish.lock")).unwrap();
    let report = finalize(durability, path.clone());
    drop(held);
    report.result.unwrap();
    let completion = report.manual_completion.unwrap();
    assert_eq!(completion.destination, path);
    assert_eq!(completion.checkpoint_tick, published.save.world.tick);
    assert_eq!(completion.copy_error, None);
    assert_eq!(report.durability.published, published);
    let manifest = report.durability.durable_manifest;
    assert_eq!(manifest.load().unwrap(), published);
    let mut next = published.save.clone();
    next.save_id = "next-paused-edit".to_owned();
    let (_, committed) = manifest.compare_and_swap_loaded_for_checkpoint(&published.digest, &next).unwrap().unwrap();
    assert_eq!(manifest.load().unwrap(), committed);
    assert_eq!(committed.save, next);
    fs::remove_dir_all(root).unwrap();
}
