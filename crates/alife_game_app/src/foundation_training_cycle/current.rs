//! Admission/migration for the one durable fresh-cohort checkpoint.
use super::*;
pub use alife_training::SameIndividualProgressV1;
use alife_training::{CheckpointSeedsV1, CurrentTrainingCheckpointV1};
use sha2::{Digest, Sha256};
mod actor_export;
mod new_life;
pub use new_life::{
    begin_new_individual_training_life, begin_new_individual_training_life_with_retained_neural,
    check_new_individual_retained_neural, check_new_individual_training_life,
};
pub(crate) mod life;
pub use actor_export::export_current_actor_asset;
#[cfg(test)]
mod throughput_tests;
pub(super) use life::validation_scope;
pub use life::{extract_current_training_life, materialize_current_training_life};
#[cfg(test)]
pub(super) fn validation_workspace_for_test(root: &Path) -> Result<impl AsRef<Path>> {
    life::workspace_at(root)
}

pub fn resolve_current_training_destination(
    source: &Path,
    output: &Path,
) -> Result<std::path::PathBuf> {
    let mut roots = portable_handoff::protected_sources(source)?;
    let assets = roots
        .iter()
        .map(|root| root.join("world-assets"))
        .filter(|p| p.exists())
        .map(|p| p.canonicalize())
        .collect::<std::io::Result<Vec<_>>>()?;
    roots.extend(assets);
    Ok(alife_training::resolve_isolated_training_output(
        output,
        roots.iter().map(std::path::PathBuf::as_path),
    )?)
}

/// Device-free validation, including the ordinary cohort's compiler coordinates.
pub fn read_current_training_checkpoint(path: &Path) -> Result<CurrentTrainingCheckpointV1> {
    let checkpoint = CurrentTrainingCheckpointV1::read(path)?;
    admit_current_training_checkpoint(checkpoint)
}

fn admit_current_training_checkpoint(
    checkpoint: CurrentTrainingCheckpointV1,
) -> Result<CurrentTrainingCheckpointV1> {
    life::validate(
        checkpoint
            .life
            .as_ref()
            .ok_or("native current checkpoint lacks private/lifetime recovery")?,
    )?;
    if checkpoint.same_individual.is_some() {
        // The typed Current validates its exact saved compiler/heads/private
        // closure. A fresh-cohort recompilation would replace this individual.
        return Ok(checkpoint);
    }
    let handoff = checkpoint.handoff.clone().admit()?;
    let phenotype = crate::foundation_archived_success_replay::compile_source(
        handoff.foundation.clone(),
        checkpoint.seed,
        checkpoint.founder_seed_base,
    )?;
    handoff
        .actor
        .validate_for(&phenotype, handoff.foundation.digest())?;
    if phenotype.phenotype_hash() != handoff.phenotype.phenotype_hash() {
        return Err("current checkpoint compiler differs from the native cohort".into());
    }
    Ok(checkpoint)
}

/// Migrate only through the existing full legacy continuity verifier, including
/// terrain/corrected-critic proof. The resulting checkpoint has no source paths.
pub fn migrate_current_training_checkpoint(
    source: &Path,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    read_native_current(source, seeds).map(|(checkpoint, _)| checkpoint)
}

pub(super) fn migrate_verified_native_frontier(
    source: &Path,
    expected_policy: u64,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    let path = source.join("cycle.json");
    let metadata = std::fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.len() > 64 * 1024 * 1024 {
        return Err("native frontier receipt must be a bounded regular file".into());
    }
    let (checkpoint, receipt) = read_native_current(source, seeds)?;
    if checkpoint.handoff.policy_version != expected_policy {
        return Err("native frontier policy differs from the expected version".into());
    }
    let private = checkpoint
        .life
        .as_ref()
        .ok_or("native frontier lacks private life")?;
    let world = alife_world::PortableSaveFile::from_json_str(&private.world_json)?;
    let final_tick = world.restore_headless_world()?.tick().raw();
    if final_tick != receipt.world_ticks_elapsed {
        return Err("native frontier private save is not at the final collection boundary".into());
    }
    let _ = checkpoint
        .handoff
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or("native frontier asset missing")?;
    for name in private.assets_base64.keys() {
        private.asset_bytes(name)?;
    }
    let source = source.canonicalize()?;
    let _ = portable_handoff::protected_sources(&source)?;
    Ok(checkpoint)
}
fn read_native_current(
    source: &Path,
    seeds: CheckpointSeedsV1,
) -> Result<(CurrentTrainingCheckpointV1, FoundationCycleReceipt)> {
    let portable_handoff::VerifiedSerialHandoff {
        handoff, receipt, ..
    } = portable_handoff::verified_serial_handoff(source)?;
    let checkpoint = CurrentTrainingCheckpointV1 {
        schema_version: 1,
        seed: receipt.seed,
        founder_seed_base: if receipt.founder_seed_base == 0 {
            receipt.seed
        } else {
            receipt.founder_seed_base
        },
        seeds,
        handoff,
        life: Some(life::capture(source)?),
        same_individual: None,
        terminal_disposition: None,
        training_attempt_origin: None,
        new_life_origin: None,
    };
    checkpoint.validate()?;
    Ok((checkpoint, receipt))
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
    let (next, receipt) = read_native_current(source, previous.seeds.clone())?;
    let asset = previous
        .handoff
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or("current asset missing")?;
    if next.seed == previous.seed
        || next.founder_seed_base != previous.founder_seed_base
        || next.handoff.policy_version
            != previous
                .handoff
                .policy_version
                .checked_add(1)
                .ok_or("policy overflow")?
        || next
            .handoff
            .actor
            .optimizer_step
            .checked_sub(previous.handoff.actor.optimizer_step)
            != Some(receipt.actor_optimizer_updates)
        || next
            .handoff
            .value
            .optimizer_step
            .checked_sub(previous.handoff.value.optimizer_step)
            != Some(receipt.value_optimizer_updates)
        || std::fs::read(source.join("initial.alife-foundation"))? != asset.encode_canonical()?
    {
        return Err("episode does not continue the exact current brain and optimizer ages".into());
    }
    Ok(next)
}

/// Seal exact private live state and full matching actor/value Adam heads.
/// The producer supplies actual retained-row/update counters; policy ages are
/// checked against these counters rather than used to invent them.
pub fn seal_same_individual_training_checkpoint(
    baseline: &CurrentTrainingCheckpointV1,
    baseline_bytes: &[u8],
    handoff: alife_training::FoundationTrainingHandoffV1,
    life_directory: &Path,
    progress: SameIndividualProgressV1,
    seeds: CheckpointSeedsV1,
) -> Result<CurrentTrainingCheckpointV1> {
    baseline.same_individual_successor(
        baseline_bytes,
        handoff,
        life::capture(life_directory)?,
        progress,
        seeds,
    )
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

pub fn inspect_current_training_checkpoint(path: &Path) -> Result<serde_json::Value> {
    let checkpoint = read_current_training_checkpoint(path)?;
    let asset = checkpoint
        .handoff
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or("current asset missing")?;
    let mut report = serde_json::json!({
        "schema":1, "kind":"single-current-training-checkpoint", "seed":checkpoint.seed,
        "founder_seed_base":checkpoint.founder_seed_base,
        "policy_version":checkpoint.handoff.policy_version,
        "actor_optimizer_step":checkpoint.handoff.actor.optimizer_step,
        "value_optimizer_step":checkpoint.handoff.value.optimizer_step,
        "new_asset_digest":digest(asset),
        "asset_sha256":format!("{:x}", Sha256::digest(asset.encode_canonical()?)),
        "seeds":{"historical_freshness":checkpoint.seeds.historical_freshness,
            "pending_range":checkpoint.seeds.pending_range,
            "excluded_range_count":checkpoint.seeds.excluded_ranges.len(),
            "excluded_ranges":checkpoint.seeds.excluded_ranges},
        "neural_execution":false, "weights_modified":false,
        "external_dependencies":[]
    });
    if let Some(tag) = &checkpoint.same_individual {
        report["same_individual"] = serde_json::to_value(tag)?;
    }
    if let Some(disposition) = &checkpoint.terminal_disposition {
        report["terminal_disposition"] = serde_json::to_value(disposition)?;
    }
    if let Some(origin) = &checkpoint.training_attempt_origin {
        report["training_attempt_origin"] = serde_json::to_value(origin)?;
    }
    if let Some(origin) = &checkpoint.new_life_origin {
        report["new_life_origin"] = serde_json::to_value(origin)?;
    }
    Ok(report)
}

/// Admit an exact final portable frontier without serializing a current file.
/// Seed allocation remains the host journal's separate authority; this report
/// deliberately supplies no synthetic pending cursor or freshness assertion.
pub fn inspect_native_training_frontier(
    source: &Path,
    expected_policy: u64,
) -> Result<serde_json::Value> {
    let path = source.join("cycle.json");
    let metadata = std::fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.len() > 64 * 1024 * 1024 {
        return Err("native frontier receipt must be a bounded regular file".into());
    }
    let receipt: FoundationCycleReceipt = serde_json::from_slice(&std::fs::read(path)?)?;
    let seeds = CheckpointSeedsV1 {
        historical_freshness: "unknown".into(),
        excluded_ranges: vec![[receipt.seed, receipt.seed]],
        pending_range: None,
    };
    let (checkpoint, receipt) = read_native_current(source, seeds)?;
    if checkpoint.handoff.policy_version != expected_policy {
        return Err("native frontier policy differs from the expected version".into());
    }
    let private = checkpoint
        .life
        .as_ref()
        .ok_or("native frontier lacks private life")?;
    let world = alife_world::PortableSaveFile::from_json_str(&private.world_json)?;
    let final_tick = world.restore_headless_world()?.tick().raw();
    if final_tick != receipt.world_ticks_elapsed {
        return Err("native frontier private save is not at the final collection boundary".into());
    }
    let asset = checkpoint
        .handoff
        .compiler_inputs
        .n2048_candidate_asset()
        .ok_or("native frontier asset missing")?;
    let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let mut private_assets = std::collections::BTreeMap::new();
    for name in private.assets_base64.keys() {
        let bytes = private.asset_bytes(name)?;
        private_assets.insert(
            name.clone(),
            serde_json::json!({
                "sha256":hash(&bytes),"bytes":bytes.len(),
            }),
        );
    }
    let source = source.canonicalize()?;
    let dependencies = portable_handoff::protected_sources(&source)?
        .into_iter()
        .filter(|path| path != &source)
        .collect::<Vec<_>>();
    Ok(serde_json::json!({
        "schema":1,"kind":"native-training-frontier-v1",
        "expected_policy_version":expected_policy,"policy_version":checkpoint.handoff.policy_version,
        "seed":checkpoint.seed,"founder_seed_base":checkpoint.founder_seed_base,
        "actor_optimizer_step":checkpoint.handoff.actor.optimizer_step,
        "value_optimizer_step":checkpoint.handoff.value.optimizer_step,
        "asset_sha256":hash(&asset.encode_canonical()?),
        "canonical_compiler_inputs_sha256":hash(&serde_json::to_vec(&checkpoint.handoff.compiler_inputs)?),
        "canonical_actor_checkpoint_sha256":hash(&serde_json::to_vec(&checkpoint.handoff.actor)?),
        "canonical_value_checkpoint_sha256":hash(&serde_json::to_vec(&checkpoint.handoff.value)?),
        "canonical_private_world_sha256":hash(private.world_json.as_bytes()),
        "canonical_sleep_journal_sha256":hash(private.sleep_journal_json.as_bytes()),
        "private_assets":private_assets,"final_private_world_tick":final_tick,
        "source_dependencies":dependencies,"native_serial_continuity_validated":true,
        "neural_execution":false,"weights_modified":false,"current_file_encoded":false,
    }))
}
