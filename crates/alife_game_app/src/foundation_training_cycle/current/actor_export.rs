//! Read-only extraction of the exact admitted global actor, never a life restore.
use super::*;

fn exact_actor_asset(handoff: &alife_training::FoundationTrainingHandoffV1) -> Result<Vec<u8>> {
    handoff.validate()?;
    let asset = handoff.compiler_inputs.n2048_candidate_asset().ok_or("current actor has no N2048 foundation asset")?;
    let bits_eq = |w: &[f32]| {
        w.len() == handoff.actor.weights.len()
            && w.iter().zip(&handoff.actor.weights).all(|(a, b)| a.to_bits() == b.to_bits())
    };
    check!(bits_eq(asset.weights()), "current actor weights differ from its foundation asset");
    let bytes = asset.encode_canonical()?;
    let dec = FoundationWeightAsset::decode_canonical(&bytes)?;
    check!(
        dec.digest() == asset.digest() && dec.encode_canonical()? == bytes && bits_eq(dec.weights()),
        "exported actor asset does not preserve exact identity and weight bits"
    );
    Ok(bytes)
}

/// Extract only a canonical actor asset and binding receipt to a new directory.
pub fn export_current_actor_asset(source: &Path, output: &Path) -> Result<Value> {
    let meta = fs::symlink_metadata(source)?;
    check!(
        meta.is_file() && meta.len() <= alife_training::MAX_CURRENT_CHECKPOINT_BYTES,
        "actor export requires a bounded regular Current file"
    );
    let source = source.canonicalize()?;
    let output = alife_training::resolve_isolated_training_output(output, [source.as_path()])?;
    check!(!output.exists(), "actor export output must be a new directory");
    let original = fs::read(&source)?;
    let ckpt = admit_current_training_checkpoint(CurrentTrainingCheckpointV1::decode(&original)?)?;
    let bytes = exact_actor_asset(&ckpt.handoff)?;
    let asset = FoundationWeightAsset::decode_canonical(&bytes)?;
    let mut wb = Sha256::new();
    for w in &ckpt.handoff.actor.weights {
        wb.update(w.to_bits().to_le_bytes());
    }
    let receipt = json!({
        "schema":1,"kind":"current-actor-asset-export-v1","source_current_sha256":sha(&original),
        "source_actor_sha256":sha(&serde_json::to_vec(&ckpt.handoff.actor)?),
        "source_compiler_inputs_sha256":sha(&serde_json::to_vec(&ckpt.handoff.compiler_inputs)?),
        "source_continuation":ckpt.handoff.continuation,"source_phenotype_hash":ckpt.handoff.actor.phenotype_hash,
        "policy_version":ckpt.handoff.policy_version,"seed":ckpt.seed,"founder_seed_base":ckpt.founder_seed_base,
        "sensor_profile":asset.manifest().sensor_profile(),"asset_file":"actor.alife-foundation",
        "asset_sha256":sha(&bytes),"asset_digest":asset.digest(),"asset_bytes":bytes.len(),
        "weight_count":ckpt.handoff.actor.weights.len(),"weight_bits_sha256":format!("{:x}",wb.finalize()),
        "weight_bits_encoding":"canonical actor order; f32 bits as little-endian u32",
        "all_actor_weight_bits_verified":true,"source_unchanged":true,"neural_execution":false,
        "promotion":"none","scope":"exact global actor only; fresh-founder probe, not same-individual continuation",
        "private_state_exported":false,"optimizer_state_exported":false
    });
    check!(fs::read(&source)? == original, "Current changed during actor export admission");
    fs::create_dir_all(output.parent().ok_or("actor export output has no parent")?)?;
    fs::create_dir(&output)?;
    let asset_path = output.join("actor.alife-foundation");
    write_new(&asset_path, &bytes)?;
    check!(
        fs::read(asset_path)? == bytes && fs::read(&source)? == original,
        "actor export/source changed; output remains unsealed"
    );
    write_new(&output.join("actor-export.json"), &serde_json::to_vec_pretty(&receipt)?)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests;
