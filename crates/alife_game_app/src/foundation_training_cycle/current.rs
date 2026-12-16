//! Admission/migration for the one durable fresh-cohort checkpoint.
use super::*;
pub use alife_training::SameIndividualProgressV1;
use alife_training::{CheckpointSeedsV1, CurrentTrainingCheckpointV1};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Write, path::PathBuf};

macro_rules! check {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err($m.into());
        }
    };
}
mod actor_export;
pub(crate) mod life;
mod new_life;
pub use actor_export::export_current_actor_asset;
pub(super) use life::validation_scope;
pub use life::{extract_current_training_life, materialize_current_training_life};
pub use new_life::{
    begin_new_individual_training_life, begin_new_individual_training_life_with_retained_neural,
    check_new_individual_retained_neural, check_new_individual_training_life,
};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

pub fn resolve_current_training_destination(source: &Path, output: &Path) -> Result<PathBuf> {
    let mut roots = portable_handoff::protected_sources(source)?;
    let assets: Vec<_> = roots
        .iter()
        .map(|r| r.join("world-assets"))
        .filter(|p| p.exists())
        .map(|p| p.canonicalize())
        .collect::<std::io::Result<_>>()?;
    roots.extend(assets);
    Ok(alife_training::resolve_isolated_training_output(output, roots.iter().map(PathBuf::as_path))?)
}

/// Device-free validation, including the ordinary cohort's compiler coordinates.
pub fn read_current_training_checkpoint(path: &Path) -> Result<CurrentTrainingCheckpointV1> {
    admit_current_training_checkpoint(CurrentTrainingCheckpointV1::read(path)?)
}

fn admit_current_training_checkpoint(c: CurrentTrainingCheckpointV1) -> Result<CurrentTrainingCheckpointV1> {
    life::validate(c.life.as_ref().ok_or("native current checkpoint lacks private/lifetime recovery")?)?;
    if c.same_individual.is_some() {
        return Ok(c);
    }
    let h = c.handoff.clone().admit()?;
    let p =
        crate::foundation_archived_success_replay::compile_source(h.foundation.clone(), c.seed, c.founder_seed_base)?;
    h.actor.validate_for(&p, h.foundation.digest())?;
    if p.phenotype_hash() != h.phenotype.phenotype_hash() {
        return Err("current checkpoint compiler differs from the native cohort".into());
    }
    Ok(c)
}

/// Migrate only through the existing full legacy continuity verifier.
pub fn migrate_current_training_checkpoint(
    source: &Path,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    read_native_current(source, seeds).map(|(c, _)| c)
}

struct VerifiedFrontier {
    checkpoint: CurrentTrainingCheckpointV1,
    final_tick: u64,
    private_assets: BTreeMap<String, Value>,
    deps: Vec<PathBuf>,
}

fn load_frontier(source: &Path, expected_policy: u64, seeds: CheckpointSeedsV1) -> Result<VerifiedFrontier> {
    let meta = fs::symlink_metadata(source.join("cycle.json"))?;
    if !meta.is_file() || meta.len() > 64 * 1024 * 1024 {
        return Err("native frontier receipt must be a bounded regular file".into());
    }
    let (checkpoint, receipt) = read_native_current(source, seeds)?;
    if checkpoint.handoff.policy_version != expected_policy {
        return Err("native frontier policy differs from the expected version".into());
    }
    let private = checkpoint.life.as_ref().ok_or("native frontier lacks private life")?;
    let world = alife_world::PortableSaveFile::from_json_str(&private.world_json)?;
    let final_tick = world.restore_headless_world()?.tick().raw();
    if final_tick != receipt.world_ticks_elapsed {
        return Err("native frontier private save is not at the final collection boundary".into());
    }
    checkpoint.handoff.compiler_inputs.n2048_candidate_asset().ok_or("native frontier asset missing")?;
    let mut private_assets = BTreeMap::new();
    for name in private.assets_base64.keys() {
        let b = private.asset_bytes(name)?;
        private_assets.insert(name.clone(), json!({"sha256": sha(&b), "bytes": b.len()}));
    }
    let canon = source.canonicalize()?;
    let deps = portable_handoff::protected_sources(&canon)?.into_iter().filter(|p| p != &canon).collect();
    Ok(VerifiedFrontier { checkpoint, final_tick, private_assets, deps })
}

pub(super) fn migrate_verified_native_frontier(
    source: &Path,
    expected_policy: u64,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    Ok(load_frontier(source, expected_policy, seeds)?.checkpoint)
}

fn read_native_current(
    source: &Path,
    seeds: CheckpointSeedsV1,
) -> Result<(CurrentTrainingCheckpointV1, FoundationCycleReceipt)> {
    let portable_handoff::VerifiedSerialHandoff { handoff, receipt, .. } =
        portable_handoff::verified_serial_handoff(source)?;
    let ckpt = CurrentTrainingCheckpointV1 {
        schema_version: 1,
        seed: receipt.seed,
        founder_seed_base: if receipt.founder_seed_base == 0 { receipt.seed } else { receipt.founder_seed_base },
        seeds,
        handoff,
        life: Some(life::capture(source)?),
        same_individual: None,
        terminal_disposition: None,
        training_attempt_origin: None,
        new_life_origin: None,
    };
    ckpt.validate()?;
    Ok((ckpt, receipt))
}

/// Check a completed prospective episode against the exact accepted predecessor.
pub fn advance_current_training_checkpoint(
    previous: &CurrentTrainingCheckpointV1,
    source: &Path,
) -> Result<CurrentTrainingCheckpointV1> {
    previous.validate()?;
    previous.require_fresh_cohort_continuation()?;
    if previous.same_individual.is_some() {
        return Err("same-individual Current cannot enter a fresh-cohort episode".into());
    }
    let (next, r) = read_native_current(source, previous.seeds.clone())?;
    let asset = previous.handoff.compiler_inputs.n2048_candidate_asset().ok_or("current asset missing")?;
    let next_pv = previous.handoff.policy_version.checked_add(1).ok_or("policy overflow")?;
    if next.seed == previous.seed
        || next.founder_seed_base != previous.founder_seed_base
        || next.handoff.policy_version != next_pv
        || next.handoff.actor.optimizer_step.checked_sub(previous.handoff.actor.optimizer_step)
            != Some(r.actor_optimizer_updates)
        || next.handoff.value.optimizer_step.checked_sub(previous.handoff.value.optimizer_step)
            != Some(r.value_optimizer_updates)
        || fs::read(source.join("initial.alife-foundation"))? != asset.encode_canonical()?
    {
        return Err("episode does not continue the exact current brain and optimizer ages".into());
    }
    Ok(next)
}

/// Seal exact private live state and full matching actor/value Adam heads.
pub fn seal_same_individual_training_checkpoint(
    baseline: &CurrentTrainingCheckpointV1,
    baseline_bytes: &[u8],
    handoff: alife_training::FoundationTrainingHandoffV1,
    life_directory: &Path,
    progress: SameIndividualProgressV1,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    baseline.same_individual_successor(baseline_bytes, handoff, life::capture(life_directory)?, progress, seeds)
}

/// Seal explicit manual-weight calibration without counting an optimizer update.
pub fn seal_same_individual_direct_weight_checkpoint(
    baseline: &CurrentTrainingCheckpointV1,
    baseline_bytes: &[u8],
    handoff: alife_training::FoundationTrainingHandoffV1,
    life_directory: &Path,
    progress: SameIndividualProgressV1,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    baseline.same_individual_direct_weight_successor(
        baseline_bytes,
        handoff,
        life::capture(life_directory)?,
        progress,
        seeds,
    )
}

pub fn inspect_current_training_checkpoint(path: &Path) -> Result<Value> {
    let c = read_current_training_checkpoint(path)?;
    let asset = c.handoff.compiler_inputs.n2048_candidate_asset().ok_or("current asset missing")?;
    let mut rep = json!({
        "schema":1,"kind":"single-current-training-checkpoint","seed":c.seed,
        "founder_seed_base":c.founder_seed_base,"policy_version":c.handoff.policy_version,
        "actor_optimizer_step":c.handoff.actor.optimizer_step,"value_optimizer_step":c.handoff.value.optimizer_step,
        "new_asset_digest":digest(asset),"asset_sha256":sha(&asset.encode_canonical()?),
        "seeds":{"historical_freshness":c.seeds.historical_freshness,"pending_range":c.seeds.pending_range,
            "excluded_range_count":c.seeds.excluded_ranges.len(),"excluded_ranges":c.seeds.excluded_ranges},
        "neural_execution":false,"weights_modified":false,"external_dependencies":[]
    });
    if let Some(v) = &c.same_individual {
        rep["same_individual"] = serde_json::to_value(v)?;
    }
    if let Some(v) = &c.terminal_disposition {
        rep["terminal_disposition"] = serde_json::to_value(v)?;
    }
    if let Some(v) = &c.training_attempt_origin {
        rep["training_attempt_origin"] = serde_json::to_value(v)?;
    }
    if let Some(v) = &c.new_life_origin {
        rep["new_life_origin"] = serde_json::to_value(v)?;
    }
    Ok(rep)
}

/// Admit an exact final portable frontier without serializing a current file.
pub fn inspect_native_training_frontier(source: &Path, expected_policy: u64) -> Result<Value> {
    let p = source.join("cycle.json");
    let m = fs::symlink_metadata(&p)?;
    if !m.is_file() || m.len() > 64 * 1024 * 1024 {
        return Err("native frontier receipt must be a bounded regular file".into());
    }
    let r: FoundationCycleReceipt = serde_json::from_slice(&fs::read(p)?)?;
    let seeds = CheckpointSeedsV1 {
        historical_freshness: "unknown".into(),
        excluded_ranges: vec![[r.seed, r.seed]],
        pending_range: None,
    };
    let f = load_frontier(source, expected_policy, seeds)?;
    let c = &f.checkpoint;
    let priv_life = c.life.as_ref().ok_or("native frontier lacks private life")?;
    let asset = c.handoff.compiler_inputs.n2048_candidate_asset().ok_or("native frontier asset missing")?;
    Ok(json!({
        "schema":1,"kind":"native-training-frontier-v1","expected_policy_version":expected_policy,
        "policy_version":c.handoff.policy_version,"seed":c.seed,"founder_seed_base":c.founder_seed_base,
        "actor_optimizer_step":c.handoff.actor.optimizer_step,"value_optimizer_step":c.handoff.value.optimizer_step,
        "asset_sha256":sha(&asset.encode_canonical()?),
        "canonical_compiler_inputs_sha256":sha(&serde_json::to_vec(&c.handoff.compiler_inputs)?),
        "canonical_actor_checkpoint_sha256":sha(&serde_json::to_vec(&c.handoff.actor)?),
        "canonical_value_checkpoint_sha256":sha(&serde_json::to_vec(&c.handoff.value)?),
        "canonical_private_world_sha256":sha(priv_life.world_json.as_bytes()),
        "canonical_sleep_journal_sha256":sha(priv_life.sleep_journal_json.as_bytes()),
        "private_assets":f.private_assets,"final_private_world_tick":f.final_tick,
        "source_dependencies":f.deps,"native_serial_continuity_validated":true,
        "neural_execution":false,"weights_modified":false,"current_file_encoded":false
    }))
}
