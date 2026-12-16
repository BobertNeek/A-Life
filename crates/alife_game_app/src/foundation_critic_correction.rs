//! Validate critic-correction files and preservation of the source checkpoint.
use crate::foundation_training_cycle::{validate_cycle_optimizer_handoff, FoundationCycleReceipt};
use alife_core::FoundationWeightAsset;
use alife_training::{FoundationTrainerCheckpoint, PpoTrainingState, PpoValueHeadCheckpoint};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::Read,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Map = BTreeMap<String, String>;
const MARKER: &str = "critic-correction.json";
pub(crate) const RESIDUAL_UPDATE: &str = "critic-residual-update.json";
const CORE: [&str; 4] = ["cycle.json", "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"];
const MAX_FILE: u64 = 128 * 1024 * 1024;
const MAX_TOTAL: u64 = 512 * 1024 * 1024;
const MAX_FILES: usize = 4096;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Correction {
    schema_version: u16,
    purpose: String,
    created_utc: String,
    source_directory: PathBuf,
    source_file_sha256: Map,
    target_value_checkpoint_sha256: String,
    source_policy_version: u64,
    actor_optimizer_step: u32,
    source_value_optimizer_step: u32,
    value_optimizer_step: u32,
    critic_only_updates: u32,
    optimizer_reset: bool,
    value_state_reset: bool,
    biological_objective_version: u16,
    cycle_receipt_unchanged: bool,
    #[serde(rename = "no_PPO_cycles_claimed")]
    no_ppo_cycles_claimed: bool,
    live_qualified: bool,
    qualification_evidence_sha256: BTreeMap<PathBuf, String>,
    correction_objective: String,
    source_recovery_manifest_sha256: String,
}

fn chk(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn valid_sha(v: &str) -> bool {
    v.len() == 64 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let m = std::fs::symlink_metadata(path)?;
    if !m.is_file() || m.file_type().is_symlink() || m.len() > limit {
        return Err(format!("correction input is not a bounded regular file: {}", path.display()).into());
    }
    let mut b = Vec::new();
    std::fs::File::open(path)?.take(limit + 1).read_to_end(&mut b)?;
    let n = b.len() as u64;
    chk(n == m.len() && n <= limit, "correction input changed size while reading")?;
    Ok(b)
}

fn normalize_map(map: &Map) -> Result<Map> {
    chk(!map.is_empty() && map.len() <= MAX_FILES, "invalid correction file count")?;
    let mut out = Map::new();
    for (k, d) in map {
        let k = k.replace('\\', "/");
        let bad = k.contains(':')
            || k.split('/').any(|p| p.is_empty() || p == "." || p == "..")
            || !valid_sha(d)
            || out.insert(k, d.clone()).is_some();
        chk(!bad, "unsafe, duplicate or malformed correction file reference")?;
    }
    Ok(out)
}

fn snapshot(root: &Path) -> Result<Map> {
    let (mut map, mut stack, mut entries, mut total) = (Map::new(), vec![(root.to_path_buf(), 0usize)], 0usize, 0u64);
    while let Some((dir, depth)) = stack.pop() {
        chk(depth <= 32 && map.len() < MAX_FILES, "correction file tree exceeds bounds")?;
        for e in std::fs::read_dir(&dir)? {
            let e = e?;
            entries += 1;
            chk(entries <= MAX_FILES * 2, "correction file tree exceeds bounds")?;
            chk(
                !e.file_name().to_str().is_some_and(|n| n.contains('\\')),
                "correction file tree contains a literal backslash name",
            )?;
            let k = e.file_type()?;
            chk(!k.is_symlink(), "correction file tree contains a symlink")?;
            let p = e.path();
            if k.is_dir() {
                stack.push((p, depth + 1));
            } else if k.is_file() {
                let b = read_bounded(&p, MAX_FILE)?;
                total = total.checked_add(b.len() as u64).ok_or("correction file size overflow")?;
                chk(total <= MAX_TOTAL && map.len() < MAX_FILES, "correction file tree exceeds bounds")?;
                let n = p.strip_prefix(root)?.to_str().ok_or("non-UTF8 correction path")?.replace('\\', "/");
                chk(map.insert(n, sha(&b)).is_none(), "duplicate normalized correction file reference")?;
            } else {
                return Err("correction file tree contains a special file".into());
            }
        }
    }
    normalize_map(&map)
}

fn pinned_read(root: &Path, name: &str, exp: &Map) -> Result<Vec<u8>> {
    let b = read_bounded(&root.join(name), MAX_FILE)?;
    chk(exp.get(name) == Some(&sha(&b)), "correction checkpoint changed during validation")?;
    Ok(b)
}
fn pinned_json<T: serde::de::DeserializeOwned>(root: &Path, name: &str, exp: &Map) -> Result<T> {
    Ok(serde_json::from_slice(&pinned_read(root, name, exp)?)?)
}
fn ser_eq<T: serde::Serialize>(a: &T, b: &T) -> Result<bool> {
    Ok(serde_json::to_vec(a)? == serde_json::to_vec(b)?)
}
fn validate_residual(dir: &Path, r: &FoundationCycleReceipt) -> Result<()> {
    if let Some(exp) = &r.critic_residual_update_sha256 {
        chk(valid_sha(exp), "invalid critic residual update SHA256")?;
        let b = read_bounded(&dir.join(RESIDUAL_UPDATE), MAX_FILE)?;
        chk(sha(&b) == *exp, "critic residual update SHA256 mismatch")?;
    }
    Ok(())
}

pub(crate) fn validate_cycle_optimizer_handoff_at(
    dir: &Path,
    r: &FoundationCycleReceipt,
    asset: &FoundationWeightAsset,
    actor: &FoundationTrainerCheckpoint,
    val: &PpoValueHeadCheckpoint,
) -> Result<()> {
    validate_residual(dir, r)?;
    let marker = dir.join(MARKER);
    match std::fs::symlink_metadata(&marker) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return validate_cycle_optimizer_handoff(r, asset, actor, val)
        }
        Err(e) => return Err(e.into()),
        Ok(_) => {}
    }
    let mb = read_bounded(&marker, 1024 * 1024)?;
    let c: Correction = serde_json::from_slice(&mb)?;
    let claims_ok = c.schema_version == 1
        && c.purpose == "critic_only_correction_candidate_clone_validation"
        && !c.created_utc.is_empty()
        && !c.correction_objective.is_empty()
        && !c.optimizer_reset
        && !c.value_state_reset
        && !c.live_qualified
        && c.cycle_receipt_unchanged
        && c.no_ppo_cycles_claimed
        && (1..=5000).contains(&c.critic_only_updates)
        && c.biological_objective_version == 2
        && r.biological_objective_version == 2
        && !r.objective_state_reset
        && r.founder_seed_base != 0
        && c.source_directory.is_absolute();
    chk(claims_ok, "invalid critic correction continuity claims")?;
    let src = c.source_directory.canonicalize()?;
    let distinct = src != dir.canonicalize()? && !src.join(MARKER).try_exists()?;
    chk(distinct, "critic correction requires a distinct original sealed source")?;
    let sf = normalize_map(&c.source_file_sha256)?;
    let src_ok = CORE.iter().all(|n| sf.contains_key(*n)) && !sf.contains_key(MARKER) && snapshot(&src)? == sf;
    chk(src_ok, "critic correction source preservation hash mismatch")?;
    let changed = valid_sha(&c.target_value_checkpoint_sha256)
        && sf.get("value-checkpoint.json") != Some(&c.target_value_checkpoint_sha256);
    chk(changed, "critic correction must change the value checkpoint")?;
    let mut df = sf.clone();
    df.insert("value-checkpoint.json".into(), c.target_value_checkpoint_sha256.clone());
    df.insert(MARKER.into(), sha(&mb));
    chk(snapshot(dir)? == df, "critic correction changed state outside its value checkpoint")?;

    let sr: FoundationCycleReceipt = pinned_json(&src, "cycle.json", &sf)?;
    let sa = FoundationWeightAsset::decode_canonical(&pinned_read(&src, "trained.alife-foundation", &sf)?)?;
    let sact: FoundationTrainerCheckpoint = pinned_json(&src, "actor-checkpoint.json", &sf)?;
    let sval: PpoValueHeadCheckpoint = pinned_json(&src, "value-checkpoint.json", &sf)?;
    validate_residual(&src, &sr)?;
    validate_cycle_optimizer_handoff(&sr, &sa, &sact, &sval)?;
    let sdig: String = sa.digest().bytes().iter().map(|b| format!("{b:02x}")).collect();
    let ph = crate::foundation_archived_success_replay::compile_source(sa.clone(), sr.seed, sr.founder_seed_base)?;
    sact.validate_for(&ph, sa.digest())?;
    PpoTrainingState::from_checkpoint(sval.clone())?;
    PpoTrainingState::from_checkpoint(val.clone())?;
    let pval: PpoValueHeadCheckpoint = pinned_json(dir, "value-checkpoint.json", &df)?;
    let id_ok = ser_eq(&sr, r)?
        && sa.digest() == asset.digest()
        && sdig == r.new_asset_digest
        && ser_eq(&sact, actor)?
        && ser_eq(&pval, val)?
        && sval.feature_count == ph.neuron_count()
        && val.feature_count == sval.feature_count
        && val.last_updated_policy_version == sval.last_updated_policy_version
        && val.last_updated_policy_version == Some(r.policy_version)
        && c.source_policy_version == r.policy_version
        && c.actor_optimizer_step == actor.optimizer_step
        && c.source_value_optimizer_step == sval.optimizer_step
        && c.value_optimizer_step == val.optimizer_step
        && sval.optimizer_step.checked_add(c.critic_only_updates) == Some(val.optimizer_step);
    chk(id_ok, "critic correction checkpoint identity, optimizer age or feature mismatch")?;

    let mp = src.parent().ok_or("correction source has no parent")?.join("RECOVERY-PRESERVED.json");
    let mbytes = read_bounded(&mp, 1024 * 1024)?;
    let m_ok = valid_sha(&c.source_recovery_manifest_sha256) && sha(&mbytes) == c.source_recovery_manifest_sha256;
    chk(m_ok, "critic correction recovery manifest hash mismatch")?;
    let man: serde_json::Value = serde_json::from_slice(&mbytes)?;
    let msrc = PathBuf::from(man["latest_clone"].as_str().ok_or("missing preserved source directory")?);
    let mf: Map = serde_json::from_value(man["latest_all_file_sha256"].clone())?;
    chk(
        msrc.canonicalize()? == src && normalize_map(&mf)? == sf,
        "critic correction recovery manifest identifies another source",
    )?;
    let ev_n = c.qualification_evidence_sha256.len();
    chk((1..=64).contains(&ev_n), "critic correction requires bounded, hashed evidence")?;
    for (p, d) in &c.qualification_evidence_sha256 {
        let ok = p.is_absolute() && valid_sha(d) && sha(&read_bounded(p, 16 * 1024 * 1024)?) == *d;
        chk(ok, "critic correction evidence hash mismatch")?;
    }
    let stable = snapshot(&src)? == sf && snapshot(dir)? == df && read_bounded(&mp, 1024 * 1024)? == mbytes;
    chk(stable, "critic correction inputs changed during validation")
}
