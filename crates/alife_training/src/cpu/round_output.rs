//! One self-contained central-learner receipt, published without replacement.
//! The coordinator exclusively owns this directory. Stages retain recoverable
//! local results; they never authorize a second optimizer update or promotion.
use super::{
    collector_output::{
        fingerprint, owned_root, publish_new, read_json, sync_directory_ancestry, write_pending,
    },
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

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn stage_prefix(plan_digest: &[u8; 32]) -> String {
    let mut prefix = String::with_capacity(71);
    prefix.push_str("round-");
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in plan_digest {
        prefix.push(HEX[usize::from(byte >> 4)] as char);
        prefix.push(HEX[usize::from(byte & 0x0f)] as char);
    }
    prefix.push('-');
    prefix
}

fn valid_stage_suffix(suffix: &str) -> bool {
    !suffix.is_empty()
        && suffix
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

pub(super) fn round_stage_name(plan: &CpuCooperativeRoundPlanV1, suffix: &str) -> Result<String> {
    if !valid_stage_suffix(suffix) {
        return Err(invalid("invalid cooperative round stage suffix").into());
    }
    Ok(format!(
        "{}{suffix}.pending",
        stage_prefix(&plan.payload_sha256)
    ))
}

/// This directory contains only this plan's flat, regular receipt files. A
/// pending file from another plan is foreign even when its JSON is incomplete.
fn inventory(root: &Path, plan_digest: &[u8; 32]) -> Result<Inventory> {
    let prefix = stage_prefix(plan_digest);
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| invalid("cooperative round file name must be UTF-8"))?;
        let is_stage = name
            .strip_prefix(&prefix)
            .and_then(|name| name.strip_suffix(".pending"))
            .is_some_and(valid_stage_suffix);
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
        let artifact = fingerprint(&path, false)?;
        if artifact.encoded_bytes > MAX_ROUND_BYTES {
            return Err(invalid("cooperative round receipt exceeds its byte limit").into());
        }
        files.insert(name, artifact);
    }
    Ok(files)
}

fn read_stage(path: &Path) -> Result<Option<CpuCooperativeRoundResultV1>> {
    match read_json::<CpuCooperativeRoundResultV1>(path, MAX_ROUND_BYTES) {
        Ok(result) => {
            result.validate()?;
            Ok(Some(result))
        }
        Err(error)
            if error
                .downcast_ref::<serde_json::Error>()
                .is_some_and(serde_json::Error::is_eof) =>
        {
            // Only an incomplete JSON stream is recoverably torn. A complete
            // invalid receipt must not silently trigger another local update.
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

struct Candidate {
    name: String,
    result: CpuCooperativeRoundResultV1,
}

fn inspect(
    root: &Path,
    plan: &CpuCooperativeRoundPlanV1,
) -> Result<(Inventory, Option<Candidate>)> {
    let before = inventory(root, &plan.payload_sha256)?;
    let mut candidate: Option<Candidate> = None;
    for name in before.keys() {
        let result = if name == CPU_COOPERATIVE_ROUND_RESULT_FILE {
            let result: CpuCooperativeRoundResultV1 = read_json(&root.join(name), MAX_ROUND_BYTES)?;
            result.validate()?;
            Some(result)
        } else {
            read_stage(&root.join(name))?
        };
        let Some(result) = result else { continue };
        if &result.plan != plan {
            return Err(invalid("cooperative round receipt binds a different plan").into());
        }
        if let Some(previous) = &candidate {
            if previous.result.payload_sha256 != result.payload_sha256 {
                return Err(invalid("ambiguous cooperative round recovery results").into());
            }
        } else {
            // BTreeMap places the canonical name before any stage, so a valid
            // canonical receipt always remains the authoritative candidate.
            candidate = Some(Candidate {
                name: name.clone(),
                result,
            });
        }
    }
    if inventory(root, &plan.payload_sha256)? != before {
        return Err(invalid("cooperative round output changed during recovery").into());
    }
    // Returning no result permits the coordinator to learn locally. Reserve
    // space for its new durable stage before authorizing that work; an existing
    // complete candidate needs no additional slot and remains recoverable.
    if candidate.is_none() && before.len() >= MAX_ROUND_FILES {
        return Err(invalid("cooperative round output has no free result stage slot").into());
    }
    Ok((before, candidate))
}

fn finish(
    root: &Path,
    mut files: Inventory,
    candidate: Candidate,
) -> Result<CpuCooperativeRoundResultV1> {
    let plan_digest = candidate.result.plan.payload_sha256;
    let path = root.join(&candidate.name);
    // Prior write/sync failure does not prove durable staging. Re-sync even a
    // canonical receipt before acknowledging recovery, and persist new parents.
    let synced = fingerprint(&path, true)?;
    if files.get(&candidate.name) != Some(&synced) {
        return Err(invalid("cooperative round candidate changed before publication").into());
    }
    sync_directory_ancestry(root)?;
    if inventory(root, &plan_digest)? != files {
        return Err(invalid("cooperative round inventory changed before publication").into());
    }
    if candidate.name != CPU_COOPERATIVE_ROUND_RESULT_FILE {
        publish_new(&path, &root.join(CPU_COOPERATIVE_ROUND_RESULT_FILE))?;
        files.remove(&candidate.name);
        files.insert(CPU_COOPERATIVE_ROUND_RESULT_FILE.into(), synced);
        if inventory(root, &plan_digest)? != files {
            return Err(invalid("cooperative round inventory changed after publication").into());
        }
    }
    Ok(candidate.result)
}

/// Reuse a complete result for exactly this plan without running learning.
/// EOF-torn own stages are preserved. Foreign files and contradictory complete
/// receipts fail before publication; a prior ambiguous I/O outcome is reconciled
/// only after re-synchronizing the chosen valid receipt and directory ancestry.
pub(super) fn recover_round_result(
    root: &Path,
    plan: &CpuCooperativeRoundPlanV1,
) -> Result<Option<CpuCooperativeRoundResultV1>> {
    plan.validate()?;
    let root = owned_root(root)?;
    let (files, candidate) = inspect(&root, plan)?;
    candidate
        .map(|candidate| finish(&root, files, candidate))
        .transpose()
}

/// Persist a self-contained local result. Failed writes leave their unique
/// stages intact; another attempt must inspect and reconcile them first.
pub(super) fn publish_round_result(
    root: &Path,
    result: &CpuCooperativeRoundResultV1,
) -> Result<CpuCooperativeRoundResultV1> {
    result.validate()?;
    let root = owned_root(root)?;
    let (mut files, candidate) = inspect(&root, &result.plan)?;
    if let Some(candidate) = candidate {
        if candidate.result.payload_sha256 != result.payload_sha256 {
            return Err(
                invalid("cooperative round output already contains a different result").into(),
            );
        }
        return finish(&root, files, candidate);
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
    let staged = read_stage(&path)?
        .ok_or_else(|| invalid("cooperative round result write was incomplete"))?;
    if staged.plan != result.plan || staged.payload_sha256 != result.payload_sha256 {
        return Err(invalid("cooperative round staged result changed").into());
    }
    files.insert(name.clone(), fingerprint(&path, false)?);
    finish(
        &root,
        files,
        Candidate {
            name,
            result: staged,
        },
    )
}

/// Read the committed, self-contained receipt. Pending stages alone never
/// authorize a result; unrelated files cannot be adopted as round output.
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
