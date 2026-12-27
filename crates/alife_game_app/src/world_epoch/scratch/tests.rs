use super::*;
use alife_core::{BrainScaleTier, Vec3f};
use alife_runtime::GpuSleepTransactionJournalV2;
use alife_storage::TemporaryDirectory;
use alife_world::{
    AssetKind, AssetManifestEntry, AssetPresence, HeadlessScenarioBuilder, PortableAssetDigest, PortableSaveFile,
    RuntimeConfig, GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
};

static SERIAL: Mutex<()> = Mutex::new(());

fn fixture() -> Result<(TemporaryDirectory, Scratch)> {
    let temp = TemporaryDirectory::new()?;
    let work = temp.path().join("work");
    let fresh = Fresh::before_launch(&work)?;
    fs::create_dir(&work)?;
    fs::create_dir(work.join(GPU))?;
    fs::create_dir(work.join(".active.lineage"))?;
    fs::write(work.join(".active.lineage/keep"), b"lineage")?;
    fs::write(work.join("gpu-brain/bootstrap-0123456789abcdef.json"), b"resume copy")?;
    let world = HeadlessScenarioBuilder::new(73_128).food("fixture", Vec3f::ZERO, 0.25).build()?;
    let save = PortableSaveFile::from_headless_world(
        "epoch-fixture",
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )?;
    GpuDurableSaveManifest::publish_snapshot(work.join(HEAD), &work, &save)?;
    Ok((temp, fresh.start()?))
}

// Follow the production store's create-new -> hard-link -> unlink pattern.
fn asset(root: &Path, kind: &str) -> Result<AssetManifestEntry> {
    let bytes = kind.as_bytes();
    let digest = PortableAssetDigest::for_bytes(bytes);
    let suffix = digest.0.strip_prefix("fnv1a64:").unwrap();
    let name = format!("{kind}-{suffix}.json");
    let temp = root.join(GPU).join(format!(".{name}.{}.1.tmp", std::process::id()));
    let relative_path = format!("{GPU}/{name}");
    alife_storage::write_all(&temp, &mut File::create_new(&temp)?, bytes)?;
    alife_storage::hard_link(&temp, root.join(&relative_path))?;
    alife_storage::remove_file(temp)?;
    Ok(AssetManifestEntry {
        asset_id: format!("gpu-brain.{kind}.{suffix}"),
        relative_path,
        kind: AssetKind::Other,
        digest,
        presence: AssetPresence::Required,
        schema_version: GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
        size_bytes: Some(bytes.len() as u64),
        provenance: Some(format!("gpu-checkpoint:{kind}")),
    })
}

#[test]
fn keeps_real_journal_reused_save_and_both_asset_sets_across_publications() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let (temp, mut scratch) = fixture()?;
    let root = &scratch.root.clone();
    let lock = root.join(".gpu-checkpoint-publish.lock");
    if !lock.exists() {
        File::create_new(&lock)?;
    }
    assert!(destination(Path::new(".gpu-checkpoint-publish.lock")).is_none());
    let path = root.join(HEAD);
    let (durable, initial) = GpuDurableSaveManifest::open_loaded(&path, root)?;
    let mut replacement = initial.save.clone();
    let stale = asset(root, "old")?;
    replacement.assets.entries.push(stale.clone());
    GpuDurableSaveManifest::publish_snapshot(&path, root, &replacement)?;
    let active = asset(root, "active")?;
    replacement.assets.entries = vec![active.clone()];
    let loaded = GpuDurableSaveManifest::publish_snapshot(&path, root, &replacement)?;
    durable.publish_sleep_transaction_journal(&loaded, &GpuSleepTransactionJournalV2::empty(&loaded)?)?;
    let before = durable.load()?;
    assert!(before.authority_generation() > loaded.authority_generation());
    let portable = asset(root, "portable")?;
    let mut exact = AssetManifest::empty();
    exact.entries.push(portable.clone());
    let foreign = root.join(GPU).join("user-0000000000000000.json");
    fs::write(&foreign, b"foreign")?;
    let published = temp.path().join("00003000");
    fs::create_dir(&published)?;
    fs::copy(root.join(&stale.relative_path), published.join("separate-copy"))?;
    let mut report = Report::default();
    scratch.reclaim(true, &exact, &mut report)?;
    assert!(report.files_removed > 1 && report.bytes_removed > 3);
    assert!(!root.join(stale.relative_path).exists());
    assert_eq!(durable.load()?, before);
    durable.load_sleep_transaction_journal(&before)?;
    exact.validate_with_root(root)?;
    assert_eq!(fs::read(foreign)?, b"foreign");
    assert_eq!(fs::read(published.join("separate-copy"))?, b"old");
    assert_eq!(fs::read(root.join(".active.lineage/keep"))?, b"lineage");
    assert_eq!(fs::read(root.join("gpu-brain/bootstrap-0123456789abcdef.json"))?, b"resume copy");
    let next = GpuDurableSaveManifest::publish_snapshot(&path, root, &initial.save)?;
    scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
    assert!(root.join(&active.relative_path).exists());
    scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
    assert_eq!(durable.load()?, next);
    assert_eq!(fs::metadata(lock)?.len(), 0);
    assert!(!root.join(&active.relative_path).exists());
    assert!(!root.join(&portable.relative_path).exists());
    Ok(())
}

#[test]
fn refuses_busy_existing_shared_changed_or_linked_work() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let (temp, mut scratch) = fixture()?;
    let root = scratch.root.clone();
    assert!(Fresh::before_launch(&root).is_err());
    assert!(Fresh::before_launch(&root.join("../elsewhere")).is_err());
    let stale = root.join(asset(&root, "obsolete")?.relative_path);
    let mut report = Report::default();
    let empty = AssetManifest::empty();
    assert!(scratch.reclaim(false, &empty, &mut report).is_err());
    let unexpected = root.join("someone-elses-save.json");
    fs::write(&unexpected, b"private")?;
    assert!(scratch.reclaim(true, &empty, &mut report).is_err());
    assert_eq!(fs::read(&unexpected)?, b"private");
    fs::remove_file(unexpected)?;
    let outside = temp.path().join("outside");
    fs::hard_link(&stale, &outside)?;
    assert!(scratch.reclaim(true, &empty, &mut report).is_err());
    assert_eq!(fs::read(&outside)?, b"obsolete");
    fs::remove_file(&outside)?;
    fs::write(&stale, b"changed!")?;
    assert!(scratch.reclaim(true, &empty, &mut report).is_err());
    fs::rename(&stale, &outside)?;
    fs::write(&stale, b"obsolete")?;
    assert!(scratch.reclaim(true, &empty, &mut report).is_err());
    assert_eq!(fs::read(&stale)?, b"obsolete");
    assert_eq!(report.files_removed, 0);
    Ok(())
}

#[test]
fn rejects_changed_head_and_noncanonical_write_names() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    for invalid in [
        "../gpu-brain/old.json",
        "gpu-brain/user-0000000000000000.json",
        "active.json",
        "other/.active.json.save-g00000000000000000004-0123456789abcdef.json",
        ".active.json.save-g1-bad.json",
    ] {
        assert!(destination(Path::new(invalid)).is_none());
    }
    let old = scratch.root.join(asset(&scratch.root, "old")?.relative_path);
    let mut foreign = AssetManifest::empty();
    let mut leaf = asset(&scratch.root, "new")?;
    leaf.relative_path = "gpu-brain/../someone-elses-save.json".into();
    foreign.entries.push(leaf);
    assert!(scratch.reclaim(true, &foreign, &mut Report::default()).is_err());
    assert_eq!(fs::read(&old)?, b"old");
    fs::write(scratch.root.join(HEAD), b"untrusted")?;
    assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
    assert_eq!(fs::read(old)?, b"old");
    Ok(())
}

#[test]
fn incomplete_future_authority_retains_its_inputs() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    let path = scratch.root.join(".active.json.save-g00000000000000000002-0123456789abcdef.json");
    alife_storage::write_all(&path, &mut File::create_new(&path)?, b"uncommitted")?;
    let old = scratch.root.join(asset(&scratch.root, "old")?.relative_path);
    assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
    assert_eq!(fs::read(path)?, b"uncommitted");
    assert_eq!(fs::read(old)?, b"old");
    Ok(())
}

#[cfg(unix)]
#[test]
fn refuses_directory_substitution() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let (temp, mut scratch) = fixture()?;
    let old = asset(&scratch.root, "old")?;
    let gpu = scratch.root.join(GPU);
    let moved = temp.path().join("moved");
    fs::rename(&gpu, &moved)?;
    std::os::unix::fs::symlink(&moved, &gpu)?;
    assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
    assert_eq!(fs::read(scratch.root.join(old.relative_path))?, b"old");
    Ok(())
}
