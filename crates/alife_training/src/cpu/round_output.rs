//! One self-contained central-learner receipt, published without replacement.
use super::{
    collector_output::{fingerprint, owned_root, publish_new, read_json, sync_directory_ancestry, write_pending},
    cooperative_round::{CpuCooperativeRoundPlanV1, CpuCooperativeRoundResultV1},
    CpuCollectorArtifact,
};
use std::{
    collections::BTreeMap,
    error::Error,
    fs, io,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

pub const CPU_COOPERATIVE_ROUND_RESULT_FILE: &str = "cooperative-round.json";
const MAX_ROUND_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ROUND_FILES: usize = 256;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Inventory = BTreeMap<String, CpuCollectorArtifact>;

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn stage_prefix(plan_digest: &[u8; 32]) -> String {
    let mut prefix = String::with_capacity(71);
    prefix.push_str("round-");
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in plan_digest {
        prefix.push(HEX[usize::from(b >> 4)] as char);
        prefix.push(HEX[usize::from(b & 0x0f)] as char);
    }
    prefix.push('-');
    prefix
}

fn valid_stage_suffix(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

pub(super) fn round_stage_name(plan: &CpuCooperativeRoundPlanV1, suffix: &str) -> Result<String> {
    if !valid_stage_suffix(suffix) {
        return Err(invalid("invalid cooperative round stage suffix").into());
    }
    Ok(format!("{}{suffix}.pending", stage_prefix(&plan.payload_sha256)))
}

fn inventory(root: &Path, plan_digest: &[u8; 32]) -> Result<Inventory> {
    let prefix = stage_prefix(plan_digest);
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let (path, kind) = (entry.path(), entry.file_type()?);
        let name = entry.file_name().into_string().map_err(|_| invalid("cooperative round file name must be UTF-8"))?;
        let is_stage =
            name.strip_prefix(&prefix).and_then(|n| n.strip_suffix(".pending")).is_some_and(valid_stage_suffix);
        if (name != CPU_COOPERATIVE_ROUND_RESULT_FILE && !is_stage)
            || !kind.is_file()
            || kind.is_symlink()
            || !path.canonicalize()?.starts_with(root)
            || files.len() >= MAX_ROUND_FILES
        {
            return Err(invalid("foreign or nonregular file in cooperative round output").into());
        }
        if fs::symlink_metadata(&path)?.len() > MAX_ROUND_BYTES {
            return Err(invalid("cooperative round receipt exceeds its byte limit").into());
        }
        let art = fingerprint(&path, false)?;
        if art.encoded_bytes > MAX_ROUND_BYTES {
            return Err(invalid("cooperative round receipt exceeds its byte limit").into());
        }
        files.insert(name, art);
    }
    Ok(files)
}

fn read_stage(path: &Path) -> Result<Option<CpuCooperativeRoundResultV1>> {
    match read_json::<CpuCooperativeRoundResultV1>(path, MAX_ROUND_BYTES) {
        Ok(res) => {
            res.validate()?;
            Ok(Some(res))
        }
        Err(e) if e.downcast_ref::<serde_json::Error>().is_some_and(serde_json::Error::is_eof) => Ok(None),
        Err(e) => Err(e),
    }
}

struct Candidate {
    name: String,
    result: CpuCooperativeRoundResultV1,
}

fn inspect(root: &Path, plan: &CpuCooperativeRoundPlanV1) -> Result<(Inventory, Option<Candidate>)> {
    let before = inventory(root, &plan.payload_sha256)?;
    let mut candidate: Option<Candidate> = None;
    for name in before.keys() {
        let result = if name == CPU_COOPERATIVE_ROUND_RESULT_FILE {
            let r: CpuCooperativeRoundResultV1 = read_json(&root.join(name), MAX_ROUND_BYTES)?;
            r.validate()?;
            Some(r)
        } else {
            read_stage(&root.join(name))?
        };
        let Some(result) = result else { continue };
        if &result.plan != plan {
            return Err(invalid("cooperative round receipt binds a different plan").into());
        }
        if let Some(prev) = &candidate {
            if prev.result.payload_sha256 != result.payload_sha256 {
                return Err(invalid("ambiguous cooperative round recovery results").into());
            }
        } else {
            candidate = Some(Candidate { name: name.clone(), result });
        }
    }
    if inventory(root, &plan.payload_sha256)? != before {
        return Err(invalid("cooperative round output changed during recovery").into());
    }
    if candidate.is_none() && before.len() >= MAX_ROUND_FILES {
        return Err(invalid("cooperative round output has no free result stage slot").into());
    }
    Ok((before, candidate))
}

fn finish(root: &Path, mut files: Inventory, cand: Candidate) -> Result<CpuCooperativeRoundResultV1> {
    let pd = cand.result.plan.payload_sha256;
    let path = root.join(&cand.name);
    let synced = fingerprint(&path, true)?;
    if files.get(&cand.name) != Some(&synced) {
        return Err(invalid("cooperative round candidate changed before publication").into());
    }
    sync_directory_ancestry(root)?;
    if inventory(root, &pd)? != files {
        return Err(invalid("cooperative round inventory changed before publication").into());
    }
    if cand.name != CPU_COOPERATIVE_ROUND_RESULT_FILE {
        publish_new(&path, &root.join(CPU_COOPERATIVE_ROUND_RESULT_FILE))?;
        files.remove(&cand.name);
        files.insert(CPU_COOPERATIVE_ROUND_RESULT_FILE.into(), synced);
        if inventory(root, &pd)? != files {
            return Err(invalid("cooperative round inventory changed after publication").into());
        }
    }
    Ok(cand.result)
}

pub(super) fn recover_round_result(
    root: &Path,
    plan: &CpuCooperativeRoundPlanV1,
) -> Result<Option<CpuCooperativeRoundResultV1>> {
    plan.validate()?;
    let root = owned_root(root)?;
    let (files, cand) = inspect(&root, plan)?;
    cand.map(|c| finish(&root, files, c)).transpose()
}

pub(super) fn publish_round_result(
    root: &Path,
    result: &CpuCooperativeRoundResultV1,
) -> Result<CpuCooperativeRoundResultV1> {
    result.validate()?;
    let root = owned_root(root)?;
    let (mut files, cand) = inspect(&root, &result.plan)?;
    if let Some(c) = cand {
        if c.result.payload_sha256 != result.payload_sha256 {
            return Err(invalid("cooperative round output already contains a different result").into());
        }
        return finish(&root, files, c);
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let suffix = format!(
        "{}-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let name = round_stage_name(&result.plan, &suffix)?;
    let path = root.join(&name);
    write_pending(&path, result, MAX_ROUND_BYTES)?;
    let staged = read_stage(&path)?.ok_or_else(|| invalid("cooperative round result write was incomplete"))?;
    if staged.plan != result.plan || staged.payload_sha256 != result.payload_sha256 {
        return Err(invalid("cooperative round staged result changed").into());
    }
    files.insert(name.clone(), fingerprint(&path, false)?);
    finish(&root, files, Candidate { name, result: staged })
}

pub fn read_cpu_cooperative_round(root: &Path) -> Result<CpuCooperativeRoundResultV1> {
    let root = owned_root(root)?;
    let canonical = root.join(CPU_COOPERATIVE_ROUND_RESULT_FILE);
    if fs::symlink_metadata(&canonical)?.len() > MAX_ROUND_BYTES {
        return Err(invalid("cooperative round receipt exceeds its byte limit").into());
    }
    let original = fingerprint(&canonical, false)?;
    let result: CpuCooperativeRoundResultV1 = read_json(&canonical, MAX_ROUND_BYTES)?;
    result.validate()?;
    let before = inventory(&root, &result.plan.payload_sha256)?;
    if before.get(CPU_COOPERATIVE_ROUND_RESULT_FILE) != Some(&original)
        || inventory(&root, &result.plan.payload_sha256)? != before
    {
        return Err(invalid("cooperative round output changed while reading").into());
    }
    Ok(result)
}
