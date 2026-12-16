//! Device-free export after the existing serial/correction continuity verifier.
use super::*;
use alife_training::{
    resolve_isolated_training_output, FoundationSerialHandoffBindingV1, FoundationTrainerCheckpoint,
    FoundationTrainingBackendV1, FoundationTrainingHandoffV1, PpoValueHeadCheckpoint, SERIAL_HANDOFF_BINDING_FILE,
    SERIAL_HANDOFF_FILE, SERIAL_HANDOFF_SOURCE_FILES,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn verify_unchanged(dir: &Path, map: &BTreeMap<&'static str, Vec<u8>>, msg: &str) -> Result<()> {
    for (name, bytes) in map {
        if fs::read(dir.join(name))? != *bytes {
            return Err(msg.into());
        }
    }
    Ok(())
}

pub(super) fn protected_sources(previous: &Path) -> Result<BTreeSet<PathBuf>> {
    let (mut roots, mut pending) = (BTreeSet::new(), vec![previous.canonicalize()?]);
    while let Some(root) = pending.pop() {
        if !roots.insert(root.clone()) {
            continue;
        }
        if roots.len() > 64 {
            return Err("native source dependency limit exceeded".into());
        }
        for name in ["critic-correction.json", "terrain-continuation.json"] {
            let path = root.join(name);
            if path.is_file() {
                if fs::metadata(&path)?.len() > 1024 * 1024 {
                    return Err("native continuity marker exceeds byte limit".into());
                }
                let m: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
                let src = m["source_directory"].as_str().ok_or("native continuity marker lacks source directory")?;
                pending.push(Path::new(src).canonicalize()?);
            }
        }
    }
    Ok(roots)
}

pub(super) struct VerifiedSerialHandoff {
    pub handoff: FoundationTrainingHandoffV1,
    pub receipt: FoundationCycleReceipt,
    pub source_bytes: BTreeMap<&'static str, Vec<u8>>,
}

pub(super) fn verified_serial_handoff(previous: &Path) -> Result<VerifiedSerialHandoff> {
    let source_bytes: BTreeMap<_, _> = SERIAL_HANDOFF_SOURCE_FILES
        .into_iter()
        .map(|name| {
            let p = previous.join(name);
            let m = fs::symlink_metadata(&p)?;
            if !m.is_file() || m.len() > 64 * 1024 * 1024 {
                return Err("native handoff input is not a bounded regular file".into());
            }
            Ok((name, fs::read(p)?))
        })
        .collect::<Result<_>>()?;
    let admitted = load_cycle_continuation(previous, None)?;
    let receipt: FoundationCycleReceipt = serde_json::from_slice(&source_bytes["cycle.json"])?;
    if receipt.biological_objective_version != 2
        || receipt.critic_objective_version != 1
        || receipt.objective_state_reset
    {
        return Err(
            "portable handoff requires biological objective2 and residual critic objective1 without reset".into()
        );
    }
    let (pheno, inputs) = crate::foundation_archived_success_replay::compile_source_with_inputs(
        admitted.asset.clone(),
        receipt.seed,
        admitted.founder_seed_base,
    )?;
    admitted.actor.validate_for(&pheno, admitted.asset.digest())?;
    let handoff = FoundationTrainingHandoffV1::new(
        FoundationTrainingBackendV1::NativeGpu,
        receipt.policy_version,
        inputs,
        admitted.actor,
        admitted.value,
    )?;
    let asset = handoff.compiler_inputs.n2048_candidate_asset().ok_or("missing handoff asset")?;
    if asset.encode_canonical()? != source_bytes["trained.alife-foundation"]
        || serde_json::from_slice::<FoundationTrainerCheckpoint>(&source_bytes["actor-checkpoint.json"])?
            != handoff.actor
        || serde_json::from_slice::<PpoValueHeadCheckpoint>(&source_bytes["value-checkpoint.json"])? != handoff.value
    {
        return Err("native source changed during continuity admission".into());
    }
    verify_unchanged(previous, &source_bytes, "native source changed during continuity admission")?;
    Ok(VerifiedSerialHandoff { handoff, receipt, source_bytes })
}

/// Export a portable founder/optimizer boundary without running a world or GPU.
pub fn export_native_training_handoff(previous: &Path, output: &Path) -> Result<FoundationSerialHandoffBindingV1> {
    let previous = previous.canonicalize()?;
    let sources = protected_sources(&previous)?;
    let output = resolve_isolated_training_output(output, sources.iter().map(PathBuf::as_path))?;
    if output.exists() {
        return Err("handoff output must be a new directory".into());
    }
    let VerifiedSerialHandoff { handoff, source_bytes, .. } = verified_serial_handoff(&previous)?;
    let handoff_bytes = serde_json::to_vec_pretty(&handoff)?;
    let handoff_sha = sha(&handoff_bytes);
    let binding = FoundationSerialHandoffBindingV1 {
        schema_version: 1,
        native_serial_continuity_validated: true,
        source_sha256: source_bytes.iter().map(|(k, v)| ((*k).to_owned(), sha(v))).collect(),
        training_handoff_sha256: handoff_sha.clone(),
    };
    binding.validate(&binding.source_sha256, &handoff_sha)?;
    verify_unchanged(&previous, &source_bytes, "native source changed during portable export")?;
    fs::create_dir_all(output.parent().unwrap_or(Path::new(".")))?;
    fs::create_dir(&output)?;
    for (name, bytes) in source_bytes {
        alife_storage::write(output.join(name), bytes)?;
    }
    alife_storage::write(output.join(SERIAL_HANDOFF_FILE), handoff_bytes)?;
    alife_storage::write(output.join("phase.txt"), "next-cohort-admitted")?;
    alife_storage::write(output.join(SERIAL_HANDOFF_BINDING_FILE), serde_json::to_vec_pretty(&binding)?)?;
    Ok(binding)
}

#[cfg(test)]
pub(crate) mod tests;
