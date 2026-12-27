//! Match the 24-resident, 312-entry inventory in the seed-21419 tick 72000
//! accounting record. Only the payloads are small synthetic values. Exercise
//! the real immutable store pattern, authority publications, and reader leases.
use super::*;

const SHARED: [&str; 10] = [
    "activation",
    "compiler-inputs",
    "eligibility",
    "homeostasis",
    "live-structural-topology",
    "memory-active",
    "phenotype",
    "replay-journal",
    "throttle-sequence",
    "topology-sidecar",
];
const CHANGING: [&str; 3] = ["fast", "lifetime", "v11-exact-cognitive"];

fn banks(root: &Path, kinds: &[&str], capture: usize) -> Result<Vec<AssetManifestEntry>> {
    let mut entries = Vec::new();
    for resident in 1..=24 {
        for kind in kinds {
            let payload = format!(r#"{{"resident":{resident},"kind":"{kind}","capture":{capture}}}"#);
            entries.push(asset_bytes(root, kind, payload.as_bytes())?);
        }
    }
    Ok(entries)
}

fn repeated_publications() -> Result<()> {
    let (temp, mut scratch) = fixture()?;
    let root = &scratch.root.clone();
    let head = root.join(HEAD);
    let (durable, initial) = GpuDurableSaveManifest::open_loaded(&head, root)?;
    let standalone = temp.path().join("published");
    fs::create_dir_all(standalone.join(GPU))?;
    let shared = banks(root, &SHARED, 0)?;
    let mut oldest = None;
    let mut controls = Vec::new();
    let mut changed = Vec::new();
    let mut journals = Vec::new();
    let mut removed = 0;
    let mut bytes = 0;
    for capture in 0..15 {
        let mut save = initial.save.clone();
        let fresh = banks(root, &CHANGING, capture)?;
        assert_eq!(fresh.len(), 72);
        changed.extend(fresh.iter().map(|entry| (root.join(&entry.relative_path), entry.size_bytes.unwrap())));
        save.assets.entries = shared.iter().cloned().chain(fresh).collect();
        save.assets.entries.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));
        assert_eq!(save.assets.entries.len(), 312);
        let reader = GpuDurableSaveManifest::publish_snapshot(&head, root, &save)?;
        let pointer = serde_json::from_slice::<Header>(&fs::read(&head)?)?.gpu_checkpoint_authority;
        let control = root.join(pointer.save.file_name);
        controls.push((control.clone(), fs::metadata(control)?.len()));
        journals.push(root.join(pointer.journal.file_name));
        if capture == 0 {
            oldest = Some(reader.clone());
            for entry in &save.assets.entries {
                fs::copy(root.join(&entry.relative_path), standalone.join(&entry.relative_path))?;
            }
            GpuDurableSaveManifest::publish_snapshot(standalone.join("save.json"), &standalone, &save)?;
        }
        // Three distinct captures per pass exceed the former 128-bank cap
        // even without the stable banks, previous milestone or older reader.
        if capture % 3 != 2 {
            continue;
        }
        durable.publish_sleep_transaction_journal(&reader, &GpuSleepTransactionJournalV2::empty(&reader)?)?;
        let pointer = serde_json::from_slice::<Header>(&fs::read(&head)?)?.gpu_checkpoint_authority;
        journals.push(root.join(pointer.journal.file_name));
        let mut report = Report::default();
        scratch.reclaim(true, &save.assets, &mut report)?;
        assert_eq!(report.skipped, None);
        let usage = report.ownership_before_retirement;
        assert!(usage.watched >= 312);
        assert_eq!(usage.open_file_pins, 0);
        assert_eq!(usage.bank_writes_without_proof_total, 0);
        assert_eq!(usage.retained_unpinned_saves, 0);
        removed += report.files_removed;
        bytes += report.bytes_removed;
        let latest = durable.load()?;
        latest.save.validate_with_asset_root(root)?;
        durable.load_sleep_transaction_journal(&latest)?;
        if capture >= 3 {
            let previous = PortableSaveFile::from_json_file(&controls[capture - 3].0)?;
            previous.validate_with_asset_root(root)?;
        }
        if let Some(old) = &oldest {
            old.save.validate_with_asset_root(root)?;
            durable.load_sleep_transaction_journal(old)?;
        }
        if capture == 8 {
            oldest = None;
        }
    }
    // Only superseded private control files and their unattached banks count.
    assert_eq!(removed, 13 * (72 + 1));
    assert_eq!(bytes, changed.iter().chain(&controls).filter(|(p, _)| !p.exists()).map(|(_, n)| n).sum::<u64>());
    assert_eq!(changed.iter().filter(|(p, _)| p.exists()).count(), 2 * 72);
    assert_eq!(controls.iter().filter(|(p, _)| p.exists()).count(), 2);
    assert!(journals.iter().all(|p| p.is_file()));
    let (separate, loaded) = GpuDurableSaveManifest::open_loaded(standalone.join("save.json"), &standalone)?;
    separate.load_sleep_transaction_journal(&loaded)?;
    loaded.save.validate_with_asset_root(&standalone)?;
    Ok(())
}

fn exhausted_watches_preserve_dependencies() -> Result<()> {
    let (_temp, mut scratch) = fixture()?;
    let root = &scratch.root.clone();
    let head = root.join(HEAD);
    let (_, initial) = GpuDurableSaveManifest::open_loaded(&head, root)?;
    let mut save = initial.save.clone();
    save.assets.entries.push(asset(root, "retained")?);
    let unrelated = root.join(asset(root, "obsolete")?.relative_path);
    scratch.writes.lock().unwrap().pins.set_watch_limit(0);
    let unpinned = root.join(asset(root, "unproven")?.relative_path);
    GpuDurableSaveManifest::publish_snapshot(&head, root, &save)?;
    let retained =
        root.join(serde_json::from_slice::<Header>(&fs::read(&head)?)?.gpu_checkpoint_authority.save.file_name);
    scratch.writes.lock().unwrap().pins.set_watch_limit(16);
    GpuDurableSaveManifest::publish_snapshot(&head, root, &initial.save)?;
    for _ in 0..2 {
        let mut report = Report::default();
        scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
        assert_eq!(report.ownership_before_retirement.retained_unpinned_saves, 1);
        assert_eq!(report.ownership_before_retirement.bank_writes_without_proof_total, 1);
        assert!(!unrelated.try_exists()?);
        assert_eq!(fs::read(&unpinned)?, b"unproven");
        PortableSaveFile::from_json_file(&retained)?.validate_with_asset_root(root)?;
    }
    Ok(())
}

#[test]
fn real_inventory_under_64_descriptors() -> Result<()> {
    const CHILD: &str = "QUALIA_EPOCH_SCRATCH_FD_TEST";
    const CASE: &str = "world_epoch::scratch::tests::scale::real_inventory_under_64_descriptors";
    if std::env::var_os(CHILD).is_none() {
        // Limit this subprocess only, never the shared test process.
        let result = std::process::Command::new("/bin/sh")
            .args(["-c", "ulimit -n 64 && exec \"$@\"", "epoch-scratch-fd-test"])
            .arg(std::env::current_exe()?)
            .args(["--exact", CASE, "--test-threads=1"])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
        return Ok(());
    }
    let limits = fs::read_to_string("/proc/self/limits")?;
    let soft = limits.lines().find_map(|line| line.strip_prefix("Max open files")).unwrap();
    assert_eq!(soft.split_whitespace().next(), Some("64"));
    repeated_publications()?;
    exhausted_watches_preserve_dependencies()
}
