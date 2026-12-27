use super::*;
use alife_core::{BrainScaleTier, Vec3f};
use alife_runtime::GpuSleepTransactionJournalV2;
use alife_storage::TemporaryDirectory;
use alife_world::{
    AssetKind, AssetManifestEntry, AssetPresence, HeadlessScenarioBuilder, PortableAssetDigest, PortableSaveFile,
    RuntimeConfig, GPU_BRAIN_PORTABLE_ASSET_SCHEMA_VERSION,
};

static SERIAL: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
mod scale;

fn launch() -> Result<(TemporaryDirectory, Fresh)> {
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
    // Also exercise the reclaimer against pre-lock versions of the fixture publisher.
    if !work.join(files::PUBLISH_LOCK).exists() {
        File::create_new(work.join(files::PUBLISH_LOCK))?;
    }
    Ok((temp, fresh))
}

fn fixture() -> Result<(TemporaryDirectory, Scratch)> {
    let (temp, fresh) = launch()?;
    Ok((temp, fresh.start()?))
}

// Follow the production store's create-new -> hard-link -> unlink pattern.
fn asset(root: &Path, kind: &str) -> Result<AssetManifestEntry> {
    asset_bytes(root, kind, kind.as_bytes())
}

fn asset_bytes(root: &Path, kind: &str, bytes: &[u8]) -> Result<AssetManifestEntry> {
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
    let lock = root.join(files::PUBLISH_LOCK);
    assert!(destination(Path::new(files::PUBLISH_LOCK)).is_none());
    let path = root.join(HEAD);
    let (durable, initial) = GpuDurableSaveManifest::open_loaded(&path, root)?;
    let mut replacement = initial.save.clone();
    let stale = asset(root, "old")?;
    replacement.assets.entries.push(stale.clone());
    GpuDurableSaveManifest::publish_snapshot(&path, root, &replacement)?;
    let active = asset(root, "active")?;
    replacement.assets.entries = vec![active.clone()];
    let loaded = GpuDurableSaveManifest::publish_snapshot(&path, root, &replacement)?;
    let journal_reader = durable
        .publish_sleep_transaction_journal_profiled(&loaded, &GpuSleepTransactionJournalV2::empty(&loaded)?, false)?
        .published;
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
    durable.load_sleep_transaction_journal(&loaded)?;
    loaded.save.validate_with_asset_root(root)?;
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
    durable.load_sleep_transaction_journal(&loaded)?;
    durable.load_sleep_transaction_journal(&before)?;
    assert_eq!(fs::metadata(lock)?.len(), 0);
    loaded.save.validate_with_asset_root(root)?;
    before.save.validate_with_asset_root(root)?;
    journal_reader.save.validate_with_asset_root(root)?;
    assert!(!root.join(&portable.relative_path).exists());
    let last = before.clone();
    drop((before, loaded));
    scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
    journal_reader.save.validate_with_asset_root(root)?;
    drop(journal_reader);
    scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
    last.save.validate_with_asset_root(root)?;
    durable.load_sleep_transaction_journal(&last)?;
    drop(last);
    scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
    assert!(!root.join(&active.relative_path).exists());
    assert_eq!(durable.load()?, next);
    Ok(())
}

#[test]
fn each_publication_result_keeps_its_earlier_assets_live() -> Result<()> {
    let _serial = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    let root = scratch.root.clone();
    let path = root.join(HEAD);
    let (durable, initial) = GpuDurableSaveManifest::open_loaded(&path, &root)?;
    for kind in ["exact-reader", "journal-reader"] {
        let mut old = initial.save.clone();
        let bank = asset(&root, kind)?;
        old.assets.entries.push(bank.clone());
        let mut reader = GpuDurableSaveManifest::publish_snapshot(&path, &root, &old)?;
        if kind == "journal-reader" {
            let journal = GpuSleepTransactionJournalV2::empty(&reader)?;
            reader = durable.publish_sleep_transaction_journal_profiled(&reader, &journal, false)?.published;
        }
        GpuDurableSaveManifest::publish_snapshot(&path, &root, &initial.save)?;
        for _ in 0..2 {
            scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default())?;
            reader.save.validate_with_asset_root(&root)?;
            durable.load_sleep_transaction_journal(&reader)?;
        }
        drop(reader);
        scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default())?;
        assert!(!root.join(bank.relative_path).try_exists()?);
    }
    Ok(())
}

#[test]
fn a_busy_publisher_keeps_every_file_until_a_later_idle_pass() -> Result<()> {
    let _serial = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    let root = scratch.root.clone();
    let obsolete = root.join(asset(&root, "obsolete")?.relative_path);
    let path = root.join(files::PUBLISH_LOCK);
    let publisher = File::options().read(true).write(true).open(&path)?;
    let identity = files::id(&publisher)?;
    publisher.lock()?;
    let mut report = Report::default();
    scratch.reclaim(true, &AssetManifest::empty(), &mut report)?;
    assert_eq!(report.skipped.as_deref(), Some("checkpoint publisher busy"));
    assert_eq!(report.files_removed, 0);
    assert_eq!(fs::read(&obsolete)?, b"obsolete");
    drop(publisher);
    scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default())?;
    assert!(!obsolete.try_exists()?);
    assert_eq!(files::id(&files::publisher(&root)?)?, identity);
    assert_eq!(fs::metadata(path)?.len(), 0);
    Ok(())
}

#[test]
fn missing_populated_and_linked_locks_are_never_created_or_repaired() -> Result<()> {
    let temp = TemporaryDirectory::new()?;
    let root = temp.path();
    let path = root.join(files::PUBLISH_LOCK);
    assert!(files::publisher(root).is_err());
    assert!(!path.try_exists()?);
    fs::write(&path, b"unexpected")?;
    assert!(files::publisher(root).is_err());
    assert_eq!(fs::read(&path)?, b"unexpected");
    let other = root.join("other");
    fs::create_dir(&other)?;
    let shared = root.join("shared");
    File::create_new(&shared)?;
    fs::hard_link(&shared, other.join(files::PUBLISH_LOCK))?;
    assert!(files::publisher(&other).is_err());
    Ok(())
}

#[test]
fn refuses_registered_budgets_and_foreign_processes() -> Result<()> {
    let _serial = SERIAL.lock().unwrap();
    {
        let (_temp, fresh) = launch()?;
        let _budget = alife_storage::OutputBudget::register(&fresh.path, u64::MAX)?;
        assert!(fresh.start().is_err());
    }
    let (_temp, mut scratch) = fixture()?;
    let obsolete = scratch.root.join(asset(&scratch.root, "obsolete")?.relative_path);
    for path in [scratch.root.clone(), scratch.root.join(GPU)] {
        let _budget = alife_storage::OutputBudget::register(path, u64::MAX)?;
        assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
        assert_eq!(fs::read(&obsolete)?, b"obsolete");
    }
    scratch.owner = 0;
    assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
    assert_eq!(fs::read(&obsolete)?, b"obsolete");
    Ok(())
}

#[cfg(windows)]
#[test]
fn exact_keeps_a_receipted_asset_through_a_case_alias() -> Result<()> {
    let _serial = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    let mut entry = asset(&scratch.root, "alias")?;
    let original = scratch.root.join(&entry.relative_path);
    let suffix = entry.digest.0.strip_prefix("fnv1a64:").unwrap();
    entry.relative_path = format!("{GPU}/alias-{}.json", suffix.to_ascii_uppercase());
    let alias = scratch.root.join(&entry.relative_path);
    assert_ne!(alias, original);
    let mut exact = AssetManifest::empty();
    exact.entries.push(entry);
    let result = scratch.reclaim(true, &exact, &mut Report::default());
    if alias.try_exists()? {
        result?;
    } else {
        // Windows can also opt into case sensitivity per directory.
        assert!(result.is_err());
    }
    assert_eq!(fs::read(original)?, b"alias");
    Ok(())
}

#[test]
#[ignore = "requires a production Vulkan GPU and the locking checkpoint publisher"]
fn seeded_and_resumed_runs_reclaim_and_reopen() -> Result<()> {
    use super::super::{run_with_options, verify_snapshot, Protocol, Start};
    let _serial = SERIAL.lock().unwrap();
    let temp = TemporaryDirectory::new()?;
    let seeded = temp.path().join("seeded");
    let resumed = temp.path().join("resumed");
    run_with_options(Start::New(21419), &seeded, 4, 1, Protocol::Ordinary, true)?;
    let cut = seeded.join("00000004");
    let receipt = verify_snapshot(&cut)?;
    run_with_options(Start::Resume(cut.clone()), &resumed, 8, 1, Protocol::Ordinary, true)?;
    assert_eq!(verify_snapshot(&cut)?, receipt);
    for (run, first) in [(&seeded, 1), (&resumed, 5)] {
        let work = run.join("work");
        let (durable, loaded) = GpuDurableSaveManifest::open_loaded(work.join(HEAD), &work)?;
        durable.load_sleep_transaction_journal(&loaded)?;
        for tick in first..=first + 3 {
            verify_snapshot(&run.join(format!("{tick:08}")))?;
        }
        // The first post-launch exact snapshot has changing banks. At least
        // one must have left work while its independent copy still validates.
        let banks = run.join(format!("{first:08}")).join("assets").join(GPU);
        let mut retired = false;
        for entry in fs::read_dir(banks)? {
            let entry = entry?;
            if entry.file_type()?.is_file() && !work.join(GPU).join(entry.file_name()).try_exists()? {
                retired = true;
            }
        }
        assert!(retired, "no obsolete asset reclaimed in {}", run.display());
    }
    verify_snapshot(&seeded.join("00000000"))?;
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

#[cfg(target_os = "linux")]
#[test]
fn identical_recreation_survives_even_if_the_inode_number_matches() -> Result<()> {
    let _serial = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    let relative = PathBuf::from(asset(&scratch.root, "recycled")?.relative_path);
    let path = scratch.root.join(&relative);
    fs::remove_file(&path)?;
    fs::write(&path, b"recycled")?;
    // Simulate inode reuse deterministically even on a filesystem that did
    // not immediately recycle it. The kernel identity must still disagree.
    let id = files::id(&files::open(&path, false)?)?;
    scratch.writes.lock().unwrap().writes.get_mut(&relative).unwrap().id = id;
    assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
    assert_eq!(fs::read(path)?, b"recycled");
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn another_marked_file_cannot_inherit_a_receipt() -> Result<()> {
    let _serial = SERIAL.lock().unwrap();
    let (_temp, mut scratch) = fixture()?;
    let first = PathBuf::from(asset_bytes(&scratch.root, "first", b"same")?.relative_path);
    let second = asset_bytes(&scratch.root, "second", b"same")?;
    let path = scratch.root.join(&first);
    fs::rename(scratch.root.join(second.relative_path), &path)?;
    let id = files::id(&files::open(&path, false)?)?;
    scratch.writes.lock().unwrap().writes.get_mut(&first).unwrap().id = id;
    assert!(scratch.reclaim(true, &AssetManifest::empty(), &mut Report::default()).is_err());
    assert_eq!(fs::read(path)?, b"same");
    Ok(())
}
