//! Read-only import of explicitly CPU-produced founder/optimizer state.
use super::*;
use alife_training::FoundationTrainingHandoffV1;
#[cfg(not(feature = "cpu-training"))]
use alife_training::{FoundationTrainerCheckpoint, FoundationTrainingBackendV1, PpoValueHeadCheckpoint};

fn finish(h: FoundationTrainingHandoffV1, seed: u64, founder: u64) -> Result<SealedCycleContinuation> {
    let a = h.admit()?;
    let canon = compile_source(a.foundation.clone(), seed, founder)?;
    a.actor.validate_for(&canon, a.foundation.digest())?;
    check!(
        canon.phenotype_hash() == a.phenotype.phenotype_hash(),
        "CPU handoff compiler differs from the canonical group founder"
    );
    Ok(SealedCycleContinuation {
        asset: a.foundation,
        actor: a.actor,
        value: a.value,
        policy_version: a.policy_version.checked_add(1).ok_or("policy overflow")?,
        founder_seed_base: founder,
        objective_transition_from: None,
    })
}

#[cfg(not(feature = "cpu-training"))]
pub(super) fn source(prev: &Path) -> Result<SealedCycleContinuation> {
    let (_, r) = admission::read(&prev.join("cpu-cycle.json"))?;
    alife_training::native_receipt::Lineage::load(&r, prev)?;
    let (hb, _) = admission::read(&prev.join("training-handoff.json"))?;
    let h: FoundationTrainingHandoffV1 = serde_json::from_slice(&hb)?;
    h.validate()?;
    let shas = &r["native_output_sha256"];
    check!(
        fs::read_to_string(prev.join("phase.txt"))?.trim() == "complete-fresh-cohort-cpu"
            && r["schema_version"] == 1
            && r["complete"] == true
            && r["mode"] == "native_cpu_fresh_cohort"
            && r["backend"] == "native-cpu"
            && r["receipt_filename"] == "cpu-cycle.json"
            && r["handoff_filename"] == "training-handoff.json"
            && r["objective_state_reset"] == false
            && r["biological_objective_version"] == 2
            && r["critic_objective_version"] == 1
            && h.origin == FoundationTrainingBackendV1::NativeCpu
            && r["policy_version"].as_u64() == Some(h.policy_version)
            && shas["training-handoff.json"] == admission::hash(&hb),
        "CPU source is not a complete native typed handoff"
    );
    let (ab, _) = admission::read(&prev.join("actor-checkpoint.json"))?;
    let (vb, _) = admission::read(&prev.join("value-checkpoint.json"))?;
    check!(
        serde_json::from_slice::<FoundationTrainerCheckpoint>(&ab)? == h.actor
            && serde_json::from_slice::<PpoValueHeadCheckpoint>(&vb)? == h.value
            && shas["actor-checkpoint.json"] == admission::hash(&ab)
            && shas["value-checkpoint.json"] == admission::hash(&vb),
        "CPU checkpoint differs from its exact typed handoff"
    );
    let asset = h.compiler_inputs.n2048_candidate_asset().ok_or("CPU handoff missing asset")?;
    let fb = fs::read(prev.join("trained.alife-foundation"))?;
    check!(
        fb == asset.encode_canonical()?
            && shas["trained.alife-foundation"] == admission::hash(&fb)
            && r["new_asset_digest"] == digest(asset)
            && r["actor_optimizer_step"].as_u64() == Some(u64::from(h.actor.optimizer_step))
            && r["value_optimizer_step"].as_u64() == Some(u64::from(h.value.optimizer_step)),
        "CPU native founder or optimizer receipt differs"
    );
    let seed = r["seed"].as_u64().filter(|s| *s > 0).ok_or("missing CPU source seed")?;
    let f = r["founder_seed_base"].as_u64().filter(|s| *s > 0).ok_or("missing CPU founder seed")?;
    finish(h, seed, f)
}

#[cfg(feature = "cpu-training")]
pub(super) fn source(prev: &Path) -> Result<SealedCycleContinuation> {
    let s = alife_training::cpu::read_cpu_founder_source(prev)?;
    let seed = s.receipt["seed"].as_u64().ok_or("CPU source seed missing")?;
    let f = s.receipt["founder_seed_base"].as_u64().ok_or("CPU founder seed missing")?;
    finish(s.handoff, seed, f)
}
