//! Private World Epoch scratch only. No ownership is inferred from a directory
//! listing, a manifest, or a previous run. The in-memory receipts die with us.
mod files;
#[cfg(target_os = "linux")]
mod ownership;
#[cfg(target_os = "linux")]
mod quarantine;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Seek},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use alife_runtime::epoch_readers::Readers;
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
        file.rewind()?;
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

#[derive(Default)]
struct Receipts {
    writes: BTreeMap<PathBuf, Stamp>,
    #[cfg(target_os = "linux")]
    pins: ownership::Pins,
}

impl Receipts {
    fn record(&mut self, target: PathBuf, file: &File, data: &[u8]) {
        self.writes.remove(&target);
        #[cfg(target_os = "linux")]
        self.pins.remove(&target);
        let Ok(stamp) = Stamp::written(file, data) else { return };
        #[cfg(target_os = "linux")]
        if (target.starts_with(GPU) || target.to_str().is_some_and(|name| name.starts_with(".active.json.save-g")))
            && !self.pins.insert(&target, file)
        {
            return;
        }
        self.writes.insert(target, stamp);
    }
}

pub(super) struct Fresh {
    path: PathBuf,
    parent: File,
    owner: u32,
    readers: Arc<Readers>,
}

impl Fresh {
    pub(super) fn before_launch(work: &Path) -> Result<Self> {
        // Linux open flags are architecture-specific. Only use known ABIs.
        check(
            cfg!(any(
                windows,
                all(
                    target_os = "linux",
                    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm")
                )
            )),
            "unsupported scratch platform",
        )?;
        check(!work.components().any(|c| c == std::path::Component::ParentDir), "parent traversal")?;
        let absolute = std::path::absolute(work)?;
        let run = absolute.parent().ok_or("missing run directory")?;
        let parent = files::directory(run)?;
        check(
            matches!(fs::symlink_metadata(&absolute), Err(e) if e.kind() == std::io::ErrorKind::NotFound),
            "work already exists",
        )?;
        // Reserve before New Game or resume opens its first manifest. Only
        // observe writes later, after all preexisting inputs have been copied.
        let root = run.canonicalize()?.join(absolute.file_name().ok_or("missing work directory")?);
        let readers = Readers::subscribe(root).ok_or("private reader tracking unavailable")?;
        Ok(Self { path: absolute, parent, owner: std::process::id(), readers })
    }

    // Both launch paths exclusively create work. Subscribe only after launch,
    // so initial assets, copied resume inputs and lineage are never candidates.
    pub(super) fn start(self) -> Result<Scratch> {
        let owner = self.owner;
        check(owner == std::process::id(), "scratch launch changed process")?;
        let work = files::directory(&self.path)?;
        let root = self.path.canonicalize()?;
        check(root == self.readers.root(), "reader root changed during launch")?;
        let parent = files::directory(root.parent().ok_or("missing run directory")?)?;
        check(files::id(&parent)? == files::id(&self.parent)?, "run directory changed during launch")?;
        unbudgeted(&root)?;
        let gpu = files::directory(&root.join(GPU))?;
        let publisher = files::publisher(&root)?;
        let _guard = files::try_publication(&root, &publisher)?.ok_or("publisher busy at launch")?;
        let initial = names(&root)?;
        let mut head = files::open(&root.join(HEAD), false)?;
        let mut hash = blake3::Hasher::new();
        let bytes = std::io::copy(&mut head, &mut hash)?;
        let stamp = Stamp { id: files::id(&head)?, bytes, hash: hash.finalize() };
        let mut initial_receipts = Receipts::default();
        initial_receipts.writes.insert(HEAD.into(), stamp);
        let writes = Arc::new(Mutex::new(initial_receipts));
        let receipts = writes.clone();
        let subscription = write_receipts::subscribe(root.clone(), move |path, file, data| {
            if std::process::id() != owner {
                return;
            }
            if let Some(target) = destination(path) {
                if let Ok(mut receipts) = receipts.lock() {
                    receipts.record(target, file, data);
                }
            }
        })
        .ok_or("write receipts unavailable")?;
        Ok(Scratch {
            root,
            work,
            gpu,
            initial,
            writes,
            owner,
            publisher,
            readers: self.readers,
            _subscription: subscription,
            previous: BTreeSet::new(),
            #[cfg(target_os = "linux")]
            quarantine: None,
        })
    }
}

fn unbudgeted(root: &Path) -> Result<()> {
    check(
        alife_storage::budget_for(root)?.is_none() && alife_storage::budget_for(root.join(GPU))?.is_none(),
        "work is budgeted elsewhere",
    )
}

fn names(root: &Path) -> Result<Paths> {
    fs::read_dir(root)?.map(|entry| Ok(PathBuf::from(entry?.file_name()))).collect()
}

pub(super) struct Scratch {
    root: PathBuf,
    work: File,
    gpu: File,
    owner: u32,
    publisher: File,
    readers: Arc<Readers>,
    initial: Paths,
    writes: Arc<Mutex<Receipts>>,
    _subscription: Arc<Subscription>,
    previous: BTreeSet<files::Id>,
    #[cfg(target_os = "linux")]
    quarantine: Option<quarantine::Quarantine>,
}

#[derive(Default, serde::Serialize)]
struct Report {
    files_removed: u64,
    bytes_removed: u64,
    skipped: Option<String>,
    #[cfg(target_os = "linux")]
    ownership_before_retirement: ownership::Usage,
}

impl Scratch {
    fn reclaim(&mut self, idle: bool, exact: &AssetManifest, report: &mut Report) -> Result<()> {
        check(idle, "persistence busy or failed")?;
        check(self.owner == std::process::id(), "scratch owner changed process")?;
        let root = &self.root;
        check(
            files::id(&self.work)? == files::id(&files::directory(root)?)?
                && files::id(&self.gpu)? == files::id(&files::directory(&root.join(GPU))?)?,
            "scratch directory changed",
        )?;
        // Publishers can report writes under this lock. Take it first and
        // keep it across inspection, verification and the last retirement.
        let Some(_guard) = files::try_publication(root, &self.publisher)? else {
            report.skipped = Some("checkpoint publisher busy".into());
            return Ok(());
        };
        unbudgeted(root)?;
        let mut receipts = self.writes.lock().map_err(|_| "lost write receipts")?;
        let Receipts {
            writes,
            #[cfg(target_os = "linux")]
            pins,
        } = &mut *receipts;
        #[cfg(target_os = "linux")]
        {
            report.ownership_before_retirement = pins.usage();
        }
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
        // File identities cover equivalent Windows path spellings.
        let mut keep = BTreeSet::new();
        for artifact in [&pointer.save, &pointer.journal] {
            let name = &artifact.file_name;
            check(
                name.bytes().all(|b| b.is_ascii_alphanumeric() || b".-".contains(&b)) && digest_name(name).is_some(),
                "unsafe authority artifact",
            )?;
            keep.insert(files::id(&files::open(&root.join(name), false)?)?);
        }
        for entry in assets.entries.iter().chain(&exact.entries) {
            check(entry.relative_path.strip_prefix("gpu-brain/").is_some_and(gpu_name), "unfamiliar asset root")?;
            keep.insert(files::id(&files::open(&root.join(&entry.relative_path), false)?)?);
        }
        let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&path, root)?;
        check(
            loaded.authority_generation() == Some(pointer.generation) && loaded.save.assets == assets,
            "active head moved",
        )?;
        durable.load_sleep_transaction_journal(&loaded)?;

        // Acquire last, after all cold loads. Hold across the last retirement
        // so a concurrent load cannot read a generation between these steps.
        let Some(readers) = self.readers.try_protect() else {
            report.skipped = Some("checkpoint reader busy".into());
            return Ok(());
        };
        // The immutable pair and banks survive the next pass. The mutable
        // pointer is replaced in place, so its inode can be recycled before
        // then. Only protect that identity in this pass.
        let milestone = keep.clone();
        keep.insert(files::id(&head)?);
        let known: BTreeSet<_> =
            assets.entries.iter().chain(&exact.entries).map(|e| e.relative_path.as_str()).collect();
        for name in readers.paths().collect::<BTreeSet<_>>().difference(&known) {
            check(name.strip_prefix("gpu-brain/").is_some_and(gpu_name), "unfamiliar reader asset")?;
            keep.insert(files::id(&files::open(&root.join(name), false)?)?);
        }

        // A future save or journal can still reference a candidate.
        check(
            writes.keys().filter_map(|p| p.to_str().and_then(generation)).all(|g| g <= pointer.generation),
            "uncommitted authority artifact",
        )?;
        #[cfg(target_os = "linux")]
        for relative in &pins.retained {
            // Without a lifetime witness the save is never eligible for
            // deletion. Verify its actual contents before trusting its list
            // of dependencies, independent of the current working head.
            #[derive(Deserialize)]
            struct SavedAssets {
                assets: AssetManifest,
            }
            let mut file = files::open(&root.join(relative), false)?;
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            let stamp = Stamp::written(&file, &bytes)?;
            check(writes.get(relative) == Some(&stamp), "retained save changed")?;
            keep.insert(stamp.id);
            for entry in serde_json::from_slice::<SavedAssets>(&bytes)?.assets.entries {
                check(
                    entry.relative_path.strip_prefix("gpu-brain/").is_some_and(gpu_name),
                    "unfamiliar retained bank",
                )?;
                keep.insert(files::id(&files::open(&root.join(entry.relative_path), false)?)?);
            }
        }
        // Keep the previous milestone too. Retire superseded saves before
        // their assets so an unaccounted save stops the pass.
        // A loaded reader holds its decoded save but may still need its own
        // journal after a journal-only publication. Never retire journals.
        let mut stale: Vec<_> = writes
            .iter()
            .filter(|(path, stamp)| {
                !keep.contains(&stamp.id)
                    && !self.previous.contains(&stamp.id)
                    && !path.to_str().is_some_and(|name| name.starts_with(".active.json.sleep-journal-v2-g"))
            })
            .map(|(path, _)| path.clone())
            .collect();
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
            #[cfg(target_os = "linux")]
            {
                pins.verify(&relative, &file)?;
                let private = match &mut self.quarantine {
                    Some(existing) => existing,
                    slot => slot.insert(quarantine::Quarantine::create(&self.gpu, &root.join(GPU))?),
                };
                private.retire(&mut file, stamp, dir, &path)?;
                pins.remove(&relative);
            }
            #[cfg(not(target_os = "linux"))]
            files::unlink(&file, dir, &path)?;
            report.files_removed += 1;
            report.bytes_removed += stamp.bytes;
            writes.remove(&relative);
        }
        drop(readers);
        self.previous = milestone;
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
    if let Err(error) = state {
        report.skipped = Some(error.to_string());
    }
    super::progress(json!({"reclaim_work":report, "milestone_tick":tick}));
}

#[cfg(test)]
mod tests;
