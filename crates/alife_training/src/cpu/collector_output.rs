//! Durable collect-only output.
use super::CpuCollectorShardV1;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    error::Error,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
};

pub const CPU_COLLECTOR_SHARD_FILE: &str = "collector-shard.json";
pub const CPU_COLLECTOR_COMMIT_FILE: &str = "collector-commit.json";
const SHARD_PENDING: &str = "collector-shard.pending";
const COMMIT_PENDING: &str = "collector-commit.pending";
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SHARD_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_ARTIFACTS: usize = 65_536;
const REQUIRED: [&str; 4] = [
    "collection-policy.alife-foundation",
    "collection-compiler-inputs.json",
    "collection-actor-checkpoint.json",
    "initial-value-checkpoint.json",
];
const TRAINED_SOURCE_MARKERS: [&str; 5] =
    ["cpu-cycle.json", "cycle.json", "group50.json", "trained.alife-foundation", "training-handoff.json"];
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCollectorArtifact {
    pub encoded_bytes: u64,
    pub sha256: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCollectorOutputCommit {
    pub schema_version: u16,
    pub mode: String,
    pub shard_payload_sha256: [u8; 32],
    pub artifacts: BTreeMap<String, CpuCollectorArtifact>,
    pub payload_sha256: [u8; 32],
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

impl CpuCollectorOutputCommit {
    fn digest(&self) -> Result<[u8; 32]> {
        let mut d = Sha256::new();
        d.update(b"ALIFE-CPU-COLLECTOR-OUTPUT-V1");
        serde_json::to_writer(&mut d, &(self.schema_version, &self.mode, self.shard_payload_sha256, &self.artifacts))?;
        Ok(d.finalize().into())
    }

    fn validate(&self) -> Result<()> {
        if self.schema_version != 1 || self.mode != "native_cpu_collect_only" || self.payload_sha256 != self.digest()? {
            return Err(invalid("invalid collect-only commit seal").into());
        }
        validate_inventory(&self.artifacts)?;
        if !self.artifacts.contains_key(CPU_COLLECTOR_SHARD_FILE) {
            return Err(invalid("collect-only commit lacks its shard").into());
        }
        Ok(())
    }
}

pub(super) fn owned_root(root: &Path) -> Result<PathBuf> {
    let m = fs::symlink_metadata(root)?;
    if !m.is_dir() || m.file_type().is_symlink() {
        return Err(invalid("collector output root must be a real directory").into());
    }
    Ok(root.canonicalize()?)
}

fn relative_key(root: &Path, path: &Path) -> Result<String> {
    let mut parts = Vec::new();
    for c in path.strip_prefix(root)?.components() {
        let Component::Normal(p) = c else {
            return Err(invalid("collector artifact path escapes its root").into());
        };
        let s = p
            .to_str()
            .filter(|s| !s.contains(['\\', ':']))
            .ok_or_else(|| invalid("collector artifact path is not portable UTF-8"))?;
        parts.push(s);
    }
    if parts.is_empty() {
        return Err(invalid("collector artifact path is empty").into());
    }
    Ok(parts.join("/"))
}

fn excluded(key: &str) -> bool {
    matches!(key, "phase.txt" | CPU_COLLECTOR_COMMIT_FILE | SHARD_PENDING | COMMIT_PENDING)
}

pub(super) fn fingerprint(path: &Path, sync: bool) -> Result<CpuCollectorArtifact> {
    let before = fs::symlink_metadata(path)?;
    if !before.is_file() || before.file_type().is_symlink() {
        return Err(invalid("collector artifacts must be regular files").into());
    }
    #[cfg(windows)]
    let mut file = OpenOptions::new().read(true).write(sync).open(path)?;
    #[cfg(not(windows))]
    let mut file = File::open(path)?;
    let mut d = Sha256::new();
    let bytes = io::copy(&mut file, &mut d)?;
    let after = fs::symlink_metadata(path)?;
    if !after.is_file()
        || after.file_type().is_symlink()
        || bytes != before.len()
        || bytes != after.len()
        || bytes != file.metadata()?.len()
    {
        return Err(invalid("collector artifact changed while reading").into());
    }
    if sync {
        file.sync_all()?;
    }
    Ok(CpuCollectorArtifact { encoded_bytes: bytes, sha256: d.finalize().into() })
}

fn inventory(root: &Path, sync: bool) -> Result<BTreeMap<String, CpuCollectorArtifact>> {
    fn visit(
        root: &Path,
        dir: &Path,
        sync: bool,
        out: &mut BTreeMap<String, CpuCollectorArtifact>,
        depth: usize,
    ) -> Result<()> {
        if depth > 128 {
            return Err(invalid("collector artifact directory depth exceeds limit").into());
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let (path, kind) = (entry.path(), entry.file_type()?);
            if kind.is_symlink() {
                return Err(invalid("collector output cannot contain symlinks").into());
            }
            if kind.is_dir() {
                if !path.canonicalize()?.starts_with(root) {
                    return Err(invalid("collector directory escapes its owned root").into());
                }
                visit(root, &path, sync, out, depth + 1)?;
            } else if kind.is_file() {
                let key = relative_key(root, &path)?;
                if !excluded(&key) {
                    if out.len() >= MAX_ARTIFACTS || !path.canonicalize()?.starts_with(root) {
                        return Err(invalid("collector inventory exceeds its root or limit").into());
                    }
                    out.insert(key, fingerprint(&path, sync)?);
                }
            } else {
                return Err(invalid("collector output contains a nonregular artifact").into());
            }
        }
        if sync {
            sync_directory(dir)?;
        }
        Ok(())
    }
    let root = owned_root(root)?;
    let mut out = BTreeMap::new();
    visit(&root, &root, sync, &mut out, 0)?;
    Ok(out)
}

fn validate_inventory(artifacts: &BTreeMap<String, CpuCollectorArtifact>) -> Result<()> {
    if artifacts.len() > MAX_ARTIFACTS
        || REQUIRED.iter().any(|n| artifacts.get(*n).is_none_or(|f| f.encoded_bytes == 0))
    {
        return Err(invalid("collect-only output lacks required recovery artifacts").into());
    }
    let priv_files: Vec<_> = [super::CPU_LEGACY_PRIVATE_CHECKPOINT_FILE, super::CPU_PRIVATE_CHECKPOINT_FILE]
        .iter()
        .filter_map(|n| artifacts.get(*n))
        .collect();
    if priv_files.len() != 1
        || priv_files[0].encoded_bytes == 0
        || artifacts.contains_key(super::CPU_PRIVATE_CHECKPOINT_PENDING)
    {
        return Err(invalid("collect-only output requires one private checkpoint representation").into());
    }
    for key in artifacts.keys() {
        if key.is_empty()
            || excluded(key)
            || key.contains(['\\', ':'])
            || key.split('/').any(|p| matches!(p, "" | "." | ".."))
            || !Path::new(key).components().all(|p| matches!(p, Component::Normal(_)))
        {
            return Err(invalid("invalid path in collector manifest").into());
        }
    }
    Ok(())
}

pub(super) fn write_pending(path: &Path, value: &impl Serialize, max_bytes: u64) -> Result<()> {
    let mut w = io::BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    serde_json::to_writer(&mut w, value)?;
    w.flush()?;
    if w.get_ref().metadata()?.len() > max_bytes {
        return Err(invalid("collector JSON exceeds its byte limit").into());
    }
    w.get_ref().sync_all()?;
    Ok(())
}

pub fn write_cpu_collector_output(root: &Path, shard: &CpuCollectorShardV1) -> Result<CpuCollectorOutputCommit> {
    shard.validate_seal()?;
    let root = owned_root(root)?;
    for name in TRAINED_SOURCE_MARKERS {
        match fs::symlink_metadata(root.join(name)) {
            Ok(_) => return Err(invalid("collector output cannot attach to a trained source root").into()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    for name in [CPU_COLLECTOR_SHARD_FILE, CPU_COLLECTOR_COMMIT_FILE, SHARD_PENDING, COMMIT_PENDING] {
        match fs::symlink_metadata(root.join(name)) {
            Ok(_) => return Err(io::Error::from(io::ErrorKind::AlreadyExists).into()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    let before = inventory(&root, true)?;
    validate_inventory(&before)?;
    sync_directory_ancestry(&root)?;
    write_pending(&root.join(SHARD_PENDING), shard, MAX_SHARD_BYTES)?;
    publish_new(&root.join(SHARD_PENDING), &root.join(CPU_COLLECTOR_SHARD_FILE))?;
    let mut artifacts = inventory(&root, true)?;
    let shard_art =
        artifacts.remove(CPU_COLLECTOR_SHARD_FILE).ok_or_else(|| invalid("published collector shard is missing"))?;
    if artifacts != before {
        return Err(invalid("recovery artifacts changed while sealing collection").into());
    }
    artifacts.insert(CPU_COLLECTOR_SHARD_FILE.into(), shard_art);
    let mut commit = CpuCollectorOutputCommit {
        schema_version: 1,
        mode: "native_cpu_collect_only".into(),
        shard_payload_sha256: shard.payload_sha256,
        artifacts,
        payload_sha256: [0; 32],
    };
    commit.payload_sha256 = commit.digest()?;
    commit.validate()?;
    write_pending(&root.join(COMMIT_PENDING), &commit, MAX_MANIFEST_BYTES)?;
    publish_new(&root.join(COMMIT_PENDING), &root.join(CPU_COLLECTOR_COMMIT_FILE))?;
    Ok(commit)
}

pub(super) fn read_json<T: serde::de::DeserializeOwned>(path: &Path, max_bytes: u64) -> Result<T> {
    let m = fs::symlink_metadata(path)?;
    if !m.is_file() || m.file_type().is_symlink() || m.len() > max_bytes {
        return Err(invalid("invalid collector JSON file or byte length").into());
    }
    let reader = io::BufReader::new(File::open(path)?.take(max_bytes + 1));
    Ok(serde_json::from_reader(reader)?)
}

pub fn read_cpu_collector_output(root: &Path) -> Result<CpuCollectorShardV1> {
    let root = owned_root(root)?;
    let commit: CpuCollectorOutputCommit = read_json(&root.join(CPU_COLLECTOR_COMMIT_FILE), MAX_MANIFEST_BYTES)?;
    commit.validate()?;
    if inventory(&root, false)? != commit.artifacts {
        return Err(invalid("collector artifact inventory or bytes changed").into());
    }
    let shard: CpuCollectorShardV1 = read_json(&root.join(CPU_COLLECTOR_SHARD_FILE), MAX_SHARD_BYTES)?;
    shard.validate_seal()?;
    if shard.payload_sha256 != commit.shard_payload_sha256 {
        return Err(invalid("collector commit binds a different shard").into());
    }
    Ok(shard)
}

#[cfg(unix)]
fn sync_directory(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}
#[cfg(not(unix))]
fn sync_directory(_: &Path) -> io::Result<()> {
    Ok(())
}
pub(super) fn sync_directory_ancestry(root: &Path) -> io::Result<()> {
    for d in root.ancestors() {
        sync_directory(d)?;
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn publish_new(pending: &Path, sealed: &Path) -> io::Result<()> {
    fs::hard_link(pending, sealed)?;
    fs::remove_file(pending)?;
    sync_directory(sealed.parent().ok_or_else(|| invalid("collector parent missing"))?)
}

#[cfg(windows)]
pub(super) fn publish_new(pending: &Path, sealed: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let wide = |p: &Path| p.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<_>>();
    let (p, s) = (wide(pending), wide(sealed));
    if unsafe { MoveFileExW(p.as_ptr(), s.as_ptr(), 0x8) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(any(unix, windows)))]
pub(super) fn publish_new(_: &Path, _: &Path) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "durable collector publication unsupported"))
}
