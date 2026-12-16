//! Native full-life direct weight calibration. No optimizer reset, birth or fabricated PPO update.
use super::*;
use alife_core::{CompiledSynapseKind, DecoderHeadKind, N2048LivePolicyTransition, OrganismId};
use alife_training::{CurrentTrainingCheckpointV1, FoundationTrainingHandoffV1, SameIndividualProgressV1};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectWeightEditRequest {
    pub schema: u16,
    pub source_current_sha256: String,
    pub generator_id: String,
    pub edits: Vec<(usize, u32)>,
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn validate_direct_weights(
    base: &CurrentTrainingCheckpointV1,
    bytes: &[u8],
    req: &DirectWeightEditRequest,
) -> Result<(Vec<f32>, alife_core::BrainPhenotype)> {
    ensure(
        req.schema == 1
            && req.source_current_sha256 == sha(bytes)
            && !req.generator_id.is_empty()
            && req.generator_id.len() <= 256
            && req.edits.len() <= 8192,
        "invalid direct-weight request/source/generator/bound",
    )?;
    base.validate()?;
    let pheno = alife_training::compile_validated_n2048_cached(&base.handoff.compiler_inputs, &n2048())?;
    let (mut weights, mut seen) = (base.handoff.actor.weights.clone(), std::collections::BTreeSet::new());
    for &(i, bits) in &req.edits {
        let syn = pheno.synapses().get(i).ok_or("direct-weight coordinate out of bounds")?;
        let ok = seen.insert(i)
            && base.handoff.actor.stage_mask.is_trainable(i)
            && matches!(syn.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::ActionCandidate)
            && f32::from_bits(bits).is_finite();
        ensure(ok, "direct-weight edit is not a unique finite admitted ActionCandidate coordinate")?;
        weights[i] = f32::from_bits(bits);
    }
    Ok((weights, pheno))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn install_and_seal_direct_weights(
    rt: &mut GpuLiveBrainRuntime,
    base: &CurrentTrainingCheckpointV1,
    src_bytes: &[u8],
    life: &Path,
    save_path: &Path,
    assets: &Path,
    output: &Path,
    id: OrganismId,
    req: &DirectWeightEditRequest,
    deadline: u64,
) -> Result<(CurrentTrainingCheckpointV1, Vec<u8>, Value)> {
    let (weights, pheno) = validate_direct_weights(base, src_bytes, req)?;
    if req.edits.is_empty() {
        return Ok((
            base.clone(),
            src_bytes.to_vec(),
            json!({"kind":"direct-weight-control-v1","changed_weights":0,"optimizer_updates":0}),
        ));
    }
    let changed = weights.iter().zip(&base.handoff.actor.weights).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    ensure(changed != 0, "nonempty direct-weight request changes no actual bits")?;
    let (tick, samp_before) = (rt.world().tick().raw(), rt.foundation_training_sampling_state());
    rt.quiesce_live_foundation_policy_boundary(id, deadline)?;
    let old = base.handoff.compiler_inputs.n2048_candidate_asset().ok_or("direct-weight source lacks asset")?;
    let asset = FoundationWeightAsset::from_trained_weights(&pheno, weights.clone(), old.manifest().training_stage())?;
    let tr = N2048LivePolicyTransition::calibrate_existing_policy(
        &base.handoff.compiler_inputs,
        base.handoff.policy_version,
        asset.clone(),
    )?;
    let mut actor = base.handoff.actor.clone();
    actor.weights = weights;
    actor.phenotype_hash = tr.next_phenotype().phenotype_hash();
    actor.source_foundation_digest = asset.digest();
    let handoff = FoundationTrainingHandoffV1::new_same_individual(
        base.handoff.origin,
        base.handoff.policy_version,
        tr.next_inputs().clone(),
        actor,
        base.handoff.value.clone(),
    )?;
    let ins = rt.install_live_foundation_policy(id, &tr)?;
    ensure(
        ins.mutable_words_written == 0
            && ins.submission_completed
            && rt.world().tick().raw() == tick
            && rt.foundation_training_sampling_state() == samp_before,
        "direct-weight installation modified mutable/time/sampling authority",
    )?;
    rt.quiesce_live_foundation_checkpoint(deadline)?;
    publish_live_snapshot(rt, save_path, assets, true)?;
    let samp = base.saved_training_sampling()?.ok_or("direct-weight parent sampler absent")?;
    let nonce = base
        .same_individual
        .as_ref()
        .ok_or("direct-weight parent is not an admitted individual")?
        .progress
        .session_nonce;
    let prog = SameIndividualProgressV1 {
        session_nonce: nonce,
        organism_id: id.raw(),
        session_start_world_tick: tick,
        world_tick: tick,
        trained_rows: 0,
        completed_updates: 0,
        sampling_temperature: samp.temperature,
    };
    let next = seal_same_individual_direct_weight_checkpoint(base, src_bytes, handoff, life, prog, base.seeds.clone())?;
    let bytes = next.encode()?;
    let path = output.join("CALIBRATED-PARENT.alife-checkpoint");
    ensure(!path.exists(), "direct-weight calibration parent output already exists")?;
    alife_storage::write(&path, &bytes)?;
    ensure(read_current_training_checkpoint(&path)? == next, "direct-weight fullCurrent readback differs")?;
    let receipt = json!({"kind":"same-individual-direct-weights-v1","generator_id":req.generator_id,
        "source_current_sha256":sha(src_bytes),"calibrated_current_sha256":sha(&bytes),"request_sha256":sha(&serde_json::to_vec(req)?),
        "changed_weights":changed,"requested_coordinates":req.edits.len(),"optimizer_updates":0,"PPO_policy_counter_unchanged":true,
        "policy_version":next.handoff.policy_version,"actor_optimizer_step":next.handoff.actor.optimizer_step,"value_optimizer_step":next.handoff.value.optimizer_step,
        "Adam_moments_ages_retained":true,"critic_retained":true,"mutable_words_written":ins.mutable_words_written,
        "world_tick":tick,"same_individual":true,"sampler_retained":true,"new_foundation_digest":asset.digest(),"new_phenotype_hash":tr.next_phenotype().phenotype_hash()});
    write_json_pretty(output.join("DIRECT-WEIGHT-CALIBRATION.json"), &receipt)?;
    Ok((next, bytes, receipt))
}
