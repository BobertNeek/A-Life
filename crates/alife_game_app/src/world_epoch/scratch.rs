//! Private World Epoch scratch only. No ownership is inferred from a directory
//! listing, a manifest, or a previous run. The in-memory receipts die with us.
mod files;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use alife_storage::write_receipts::{self, Subscription};
use alife_world::AssetManifest;
use serde::Deserialize;
use serde_json::json;

use super::{check, GpuLiveBrainRuntime, Result};
use crate::GpuDurableSaveManifest;

const HEAD: &str = "active.json";
const GPU: &str = "gpu-brain";

#[derive(PartialEq, Eq)]
struct Stamp {
    id: files::Id,
    bytes: u64,
    hash: blake3::Hash,
}

impl Stamp {
    fn written(file: &File, bytes: &[u8]) -> Result<Self> {
        Ok(Self { id: files::id(file)?, bytes: bytes.len() as u64, hash: blake3::hash(bytes) })
    }

    fn verify(&self, file: &mut File) -> Result<()> {
        check(self.id == files::id(file)? && self.bytes == file.metadata()?.len(), "scratch file replaced")?;
        let mut hash = blake3::Hasher::new();
        std::io::copy(file, &mut hash)?;
        check(hash.finalize() == self.hash, "scratch contents changed")
    }
}

fn digest_name(name: &str) -> Option<&str> {
    let (prefix, hex) = name.strip_suffix(".json")?.rsplit_once('-')?;
    (hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then_some(prefix)
}

fn gpu_name(name: &str) -> bool {
    digest_name(name).is_some_and(|kind| {
        !kind.is_empty()
            && kind.len() <= 48
            && kind.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    })
}

fn generation(name: &str) -> Option<u64> {
    let prefix = digest_name(name)?;
    let digits = prefix
        .strip_prefix(".active.json.save-g")
        .or_else(|| prefix.strip_prefix(".active.json.sleep-journal-v2-g"))?;
    if digits.len() != 20 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

// Only write_all on a create-new handle counts. GPU files are first written
// under a process-specific temporary name, then hard-linked by the store.
// A lost publication race cannot transfer the writer's identity to the winner.
fn destination(relative: &Path) -> Option<PathBuf> {
    let name = relative.file_name()?.to_str()?;
    let parent = relative.parent()?;
    if parent == Path::new(GPU) {
        let (leaf_pid, seq) = name.strip_prefix('.')?.strip_suffix(".tmp")?.rsplit_once('.')?;
        let (leaf, pid) = leaf_pid.rsplit_once('.')?;
        seq.parse::<u64>().ok()?;
        return (pid.parse::<u32>().ok()? == std::process::id() && gpu_name(leaf)).then(|| parent.join(leaf));
    }
    if !parent.as_os_str().is_empty() {
        return None;
    }
    if let Some(temp) = name.strip_prefix(".active.json.gpu-cas-") {
        let (pid, seq) = temp.strip_suffix(".tmp")?.split_once('-')?;
        seq.parse::<u64>().ok()?;
        return (pid.parse::<u32>().ok()? == std::process::id()).then(|| HEAD.into());
    }
    generation(name).map(|_| name.into())
}

#[derive(Deserialize)]
struct Artifact {
    file_name: String,
}

#[derive(Deserialize)]
struct Pointer {
    save: Artifact,
    journal: Artifact,
    generation: u64,
}

#[derive(Deserialize)]
struct Header {
    assets: AssetManifest,
    gpu_checkpoint_authority: Pointer,
}

type Paths = BTreeSet<PathBuf>;
type Writes = Arc<Mutex<BTreeMap<PathBuf, Stamp>>>;

pub(super) struct Fresh {
    path: PathBuf,
    parent: File,
}

impl Fresh {
    pub(super) fn before_launch(work: &Path) -> Result<Self> {
        check(!work.components().any(|c| c == std::path::Component::ParentDir), "parent traversal")?;
        let absolute = std::path::absolute(work)?;
        let parent = files::directory(absolute.parent().ok_or("missing run directory")?)?;
        check(
            matches!(fs::symlink_metadata(&absolute), Err(e) if e.kind() == std::io::ErrorKind::NotFound),
            "work already exists",
        )?;
        Ok(Self { path: absolute, parent })
    }

    // Both launch paths exclusively create work. Subscribe only after launch,
    // so initial assets, copied resume inputs and lineage are never candidates.
    pub(super) fn start(self) -> Result<Scratch> {
        let work = files::directory(&self.path)?;
        let root = self.path.canonicalize()?;
        let parent = files::directory(root.parent().ok_or("missing run directory")?)?;
        check(files::id(&parent)? == files::id(&self.parent)?, "run directory changed during launch")?;
        check(alife_storage::budget_for(&root)?.is_none(), "work is budgeted elsewhere")?;
        let gpu = files::directory(&root.join(GPU))?;
        let mut initial = names(&root)?;
        // A publisher can install its permanent coordination file lazily.
        // Never open it or treat it as a generation, even when newly present.
        initial.insert(".gpu-checkpoint-publish.lock".into());
        let mut head = files::open(&root.join(HEAD), false)?;
        let mut hash = blake3::Hasher::new();
        let bytes = std::io::copy(&mut head, &mut hash)?;
        let stamp = Stamp { id: files::id(&head)?, bytes, hash: hash.finalize() };
        let writes = Arc::new(Mutex::new(BTreeMap::from([(PathBuf::from(HEAD), stamp)])));
        let receipts = writes.clone();
        let subscription = write_receipts::subscribe(root.clone(), move |path, file, data| {
            if let Some(target) = destination(path) {
                if let (Ok(stamp), Ok(mut map)) = (Stamp::written(file, data), receipts.lock()) {
                    map.insert(target, stamp);
                }
            }
        })
        .ok_or("write receipts unavailable")?;
        Ok(Scratch { root, work, gpu, initial, writes, _subscription: subscription, previous: Paths::new() })
    }
}

fn names(root: &Path) -> Result<Paths> {
    fs::read_dir(root)?.map(|entry| Ok(PathBuf::from(entry?.file_name()))).collect()
}

pub(super) struct Scratch {
    root: PathBuf,
    work: File,
    gpu: File,
    initial: Paths,
    writes: Writes,
    _subscription: Arc<Subscription>,
    previous: Paths,
}

#[derive(Default, serde::Serialize)]
struct Report {
    files_removed: u64,
    bytes_removed: u64,
    skipped: Option<String>,
}

impl Scratch {
    fn reclaim(&mut self, idle: bool, exact: &AssetManifest, report: &mut Report) -> Result<()> {
        check(idle, "persistence busy or failed")?;
        let root = &self.root;
        check(
            files::id(&self.work)? == files::id(&files::directory(root)?)?
                && files::id(&self.gpu)? == files::id(&files::directory(&root.join(GPU))?)?,
            "scratch directory changed",
        )?;
        let mut writes = self.writes.lock().map_err(|_| "lost write receipts")?;
        check(names(root)?.difference(&self.initial).all(|p| writes.contains_key(p)), "unknown work artifact")?;

        // A journal-only publication can reuse an older save. Keep the actual
        // pair named by the verified head, never the two highest generations.
        let path = root.join(HEAD);
        let mut head = files::open(&path, false)?;
        let Header { assets, gpu_checkpoint_authority: pointer } = {
            let mut bytes = Vec::new();
            head.read_to_end(&mut bytes)?;
            check(writes.get(Path::new(HEAD)) == Some(&Stamp::written(&head, &bytes)?), "working head changed")?;
            serde_json::from_slice(&bytes)?
        };
        let mut keep = Paths::from([PathBuf::from(HEAD)]);
        for artifact in [&pointer.save, &pointer.journal] {
            let name = &artifact.file_name;
            check(
                name.bytes().all(|b| b.is_ascii_alphanumeric() || b".-".contains(&b)) && digest_name(name).is_some(),
                "unsafe authority artifact",
            )?;
            files::open(&root.join(name), false)?;
            keep.insert(name.into());
        }
        for entry in assets.entries.iter().chain(&exact.entries) {
            check(entry.relative_path.strip_prefix("gpu-brain/").is_some_and(gpu_name), "unfamiliar asset root")?;
            if keep.insert(PathBuf::from(&entry.relative_path)) {
                files::open(&root.join(&entry.relative_path), false)?;
            }
        }
        let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&path, root)?;
        check(
            loaded.authority_generation() == Some(pointer.generation) && loaded.save.assets == assets,
            "active head moved",
        )?;
        durable.load_sleep_transaction_journal(&loaded)?;

        // Retain the last verified milestone's working head as well. Retire
        // superseded control files first. Any uncertainty stops the pass before
        // it can discard assets of an unaccounted save.
        let mut stale: Vec<_> =
            writes.keys().filter(|p| !keep.contains(*p) && !self.previous.contains(*p)).cloned().collect();
        check(
            stale
                .iter()
                .all(|p| p.starts_with(GPU) || p.to_str().and_then(generation).is_some_and(|g| g < pointer.generation)),
            "uncommitted authority artifact",
        )?;
        stale.sort_by_key(|p| p.starts_with(GPU));
        for relative in stale {
            let path = root.join(&relative);
            let mut file = files::open(&path, true)?;
            let stamp = &writes[&relative];
            stamp.verify(&mut file)?;
            let dir = if relative.starts_with(GPU) { &self.gpu } else { &self.work };
            files::unlink(&file, dir, &path)?;
            report.files_removed += 1;
            report.bytes_removed += stamp.bytes;
            writes.remove(&relative);
        }
        self.previous = keep;
        Ok(())
    }
}

pub(super) fn after_publication(
    state: &mut Result<Scratch>,
    runtime: &GpuLiveBrainRuntime,
    tick: u64,
    exact: &AssetManifest,
) {
    let idle = runtime.persistence_idle_for_shutdown() && !runtime.persistence_failed_for_shutdown();
    let mut report = Report::default();
    if let Ok(scratch) = state {
        if let Err(error) = scratch.reclaim(idle, exact, &mut report) {
            *state = Err(error);
        }
    }
    report.skipped = state.as_ref().err().map(ToString::to_string);
    println!("{}", json!({"reclaim_work":report, "milestone_tick":tick}));
}

#[cfg(test)]
mod tests;
