//! Flatten the latest admitted private save, not prior generations or episodes.
use super::*;
use alife_training::CurrentLifeCheckpointV1;
use std::{
    collections::{BTreeSet, VecDeque},
    io::Read,
    path::Component,
    sync::{Mutex, OnceLock},
};

thread_local! {
    static VALIDATION_ROOT: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}
pub(crate) struct ValidationScope {
    previous: Option<PathBuf>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Drop for ValidationScope {
    fn drop(&mut self) {
        VALIDATION_ROOT.with(|root| *root.borrow_mut() = self.previous.take());
    }
}
pub(crate) fn validation_scope(root: &Path) -> Result<ValidationScope> {
    let root = root.canonicalize()?;
    check!(
        alife_storage::budget_for(&root)?.is_some(),
        "resident validation scratch requires its registered output budget"
    );
    Ok(ValidationScope { previous: VALIDATION_ROOT.with(|v| v.replace(Some(root))), _thread: std::marker::PhantomData })
}

fn relative(name: &str) -> Result<()> {
    check!(
        !name.is_empty()
            && !name.contains(['\\', ':'])
            && Path::new(name).components().all(|c| matches!(c, Component::Normal(_)))
            && !name.split('/').any(|p| matches!(p, "" | "." | "..")),
        "private checkpoint asset path must be canonical and relative"
    );
    Ok(())
}
fn read_asset(root: &Path, name: &str) -> Result<Vec<u8>> {
    relative(name)?;
    let mut path = root.to_path_buf();
    for part in Path::new(name).components() {
        path.push(part);
        check!(!fs::symlink_metadata(&path)?.file_type().is_symlink(), "private checkpoint asset symlink refused");
    }
    check!(
        path.canonicalize()?.starts_with(root)
            && fs::symlink_metadata(&path)?.is_file()
            && fs::metadata(&path)?.len() <= alife_training::MAX_CURRENT_CHECKPOINT_BYTES,
        "private checkpoint asset is outside its bounded closure"
    );
    Ok(fs::read(path)?)
}

pub(crate) fn capture(source: &Path) -> Result<CurrentLifeCheckpointV1> {
    let root = source.join("world-assets").canonicalize()?;
    let save_path = source.join("world.json");
    let pointer = fs::read(&save_path)?;
    let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &root)?;
    let journal = durable.load_sleep_transaction_journal(&loaded)?;
    let mut snap = CurrentLifeCheckpointV1 {
        world_json: serde_json::to_string(&loaded.save)?,
        sleep_journal_json: serde_json::to_string(&journal)?,
        assets_base64: Default::default(),
    };
    for entry in &loaded.save.assets.entries {
        snap.insert_asset(entry.relative_path.clone(), &read_asset(&root, &entry.relative_path)?);
    }
    for name in snap.assets_base64.keys() {
        check!(read_asset(&root, name)? == snap.asset_bytes(name)?, "private checkpoint changed during capture");
    }
    check!(
        fs::read(&save_path)? == pointer && durable.load_sleep_transaction_journal(&loaded)? == journal,
        "private save authority changed during capture"
    );
    validate(&snap)?;
    Ok(snap)
}

pub(crate) fn materialize(snapshot: &CurrentLifeCheckpointV1, root: &Path) -> Result<()> {
    let save = alife_world::PortableSaveFile::from_json_str(&snapshot.world_json)?;
    let expected: BTreeSet<_> = save.assets.entries.iter().map(|e| e.relative_path.as_str()).collect();
    check!(
        expected == snapshot.assets_base64.keys().map(String::as_str).collect(),
        "private checkpoint asset closure is missing or has unreferenced files"
    );
    let assets = root.join("world-assets");
    fs::create_dir(&assets)?;
    for name in snapshot.assets_base64.keys() {
        relative(name)?;
        let path = assets.join(name);
        fs::create_dir_all(path.parent().ok_or("private asset has no parent")?)?;
        alife_storage::write(path, snapshot.asset_bytes(name)?)?;
    }
    alife_storage::write(root.join("world.json"), &snapshot.world_json)?;
    alife_storage::write(root.join(".world.json.sleep-journal-v2.json"), &snapshot.sleep_journal_json)?;
    let (durable, loaded) = GpuDurableSaveManifest::open_loaded(root.join("world.json"), &assets)?;
    check!(
        loaded.save == save
            && serde_json::to_string(&durable.load_sleep_transaction_journal(&loaded)?)? == snapshot.sleep_journal_json,
        "private recovery changed the exact save or sleep journal"
    );
    loaded.save.validate_with_asset_root(&assets)?;
    loaded.save.restore_headless_world()?;
    Ok(())
}

pub(super) struct Temporary {
    path: PathBuf,
    _lease: fs::File,
}
impl AsRef<Path> for Temporary {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = alife_storage::remove_dir_all(&self.path);
    }
}
fn real_directory(path: &Path) -> Result<bool> {
    let m = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if m.file_attributes() & 0x400 != 0 {
            return Ok(false);
        }
    }
    Ok(m.is_dir() && !m.file_type().is_symlink())
}
pub(super) fn workspace_at(root: &Path) -> Result<Temporary> {
    #[cfg(unix)]
    let created = {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(root)
    };
    #[cfg(not(unix))]
    let created = fs::create_dir(root);
    match created {
        Ok(()) => (),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
        Err(e) => return Err(e.into()),
    }
    check!(real_directory(root)?, "invalid private validation workspace");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        check!(
            fs::metadata(root)?.permissions().mode() & 0o077 == 0,
            "private validation workspace permissions are not private"
        );
    }
    let lock = root.join("lease");
    match fs::symlink_metadata(&lock) {
        Ok(m) if !m.is_file() || m.file_type().is_symlink() || m.len() > 128 => {
            return Err("invalid private validation lease".into());
        }
        Ok(_) => (),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    let mut lease = fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&lock)?;
    lease.lock()?;
    let mut marker = String::new();
    lease.read_to_string(&mut marker)?;
    let expected = "alife-current-private-validation-v1\n";
    let entries = fs::read_dir(root)?.map(|e| e.map(|e| e.file_name())).collect::<std::io::Result<BTreeSet<_>>>()?;
    if marker.is_empty() && entries == BTreeSet::from([std::ffi::OsString::from("lease")]) {
        alife_storage::write_all(&lock, &mut lease, expected.as_bytes())?;
        lease.sync_all()?;
    } else if marker != expected || entries.iter().any(|n| n != "lease" && n != "work") {
        return Err("unknown private validation workspace contents; refusing cleanup".into());
    }
    let path = root.join("work");
    if path.exists() || path.is_symlink() {
        check!(real_directory(&path)?, "private validation scratch must be a real directory");
        alife_storage::remove_dir_all(&path)?;
    }
    fs::create_dir(&path)?;
    Ok(Temporary { path, _lease: lease })
}
fn snapshot_digest_and_bytes(snap: &CurrentLifeCheckpointV1) -> ([u8; 32], Option<u64>) {
    let mut h = blake3::Hasher::new();
    fn hash_str(h: &mut blake3::Hasher, s: &str) {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    hash_str(&mut h, &snap.world_json);
    hash_str(&mut h, &snap.sleep_journal_json);
    h.update(&(snap.assets_base64.len() as u64).to_le_bytes());
    let mut total = (snap.world_json.len() as u64).checked_add(snap.sleep_journal_json.len() as u64);
    for (name, enc) in &snap.assets_base64 {
        hash_str(&mut h, name);
        hash_str(&mut h, enc);
        total = total.and_then(|s| s.checked_add(snap.asset_bytes(name).ok()?.len() as u64));
    }
    (*h.finalize().as_bytes(), total)
}
pub(super) fn validate(snapshot: &CurrentLifeCheckpointV1) -> Result<()> {
    static CACHE: OnceLock<Mutex<VecDeque<[u8; 32]>>> = OnceLock::new();
    let root = VALIDATION_ROOT
        .with(|v| v.borrow().clone())
        .unwrap_or_else(std::env::temp_dir)
        .join("alife-current-private-validation-v1");
    let temporary = workspace_at(&root)?;
    let (digest, mat_bytes) = snapshot_digest_and_bytes(snapshot);
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(8)));
    if let Some(bytes) = mat_bytes.filter(|_| cache.lock().ok().is_some_and(|g| g.contains(&digest))) {
        match alife_storage::budget_for(&temporary.path)? {
            None => return Ok(()),
            Some(b) => {
                let _r = b.reserve(bytes)?;
                let u = b.usage()?;
                if u.used.saturating_add(bytes) <= u.high_water {
                    return Ok(());
                }
            }
        }
    }
    materialize(snapshot, &temporary.path)?;
    if let Ok(mut g) = cache.lock() {
        if !g.contains(&digest) {
            if g.len() >= 8 {
                g.pop_front();
            }
            g.push_back(digest);
        }
    }
    Ok(())
}

/// Restore a portable private world/organism bundle into a fresh directory.
pub fn materialize_current_training_life(checkpoint: &CurrentTrainingCheckpointV1, output: &Path) -> Result<()> {
    checkpoint.validate()?;
    checkpoint.require_living_continuation()?;
    let output = alife_training::resolve_isolated_training_output(output, std::iter::empty::<&Path>())?;
    let snap = checkpoint.life.as_ref().ok_or("current checkpoint has no private life snapshot")?;
    fs::create_dir(&output)?;
    materialize(snap, &output)
}
pub fn extract_current_training_life(checkpoint: &Path, output: &Path) -> Result<()> {
    let checkpoint = checkpoint.canonicalize()?;
    let output = alife_training::resolve_isolated_training_output(output, [checkpoint.as_path()])?;
    let cur = read_current_training_checkpoint(&checkpoint)?;
    cur.require_living_continuation()?;
    let snap = cur.life.ok_or("current checkpoint has no private life snapshot")?;
    fs::create_dir(&output)?;
    materialize(&snap, &output)
}
