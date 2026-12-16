//! Optional copies of prepared offline PPO targets for diagnostics.
use std::path::Path;

use super::ensure;
use alife_training::{PpoBatch, PpoBoundary, PpoConfig};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::FoundationReplayRecordRef;

pub(super) const MAX_ROWS: usize = 64;

pub(super) fn write_if_enabled(
    enabled: bool,
    output: &Path,
    batch: &PpoBatch,
    cfg: PpoConfig,
    refs: &[FoundationReplayRecordRef],
    context: impl FnOnce() -> Value,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if !enabled {
        return Ok(None);
    }
    ensure(refs.len() >= batch.len(), "PPO diagnostic replay rows are incomplete")?;
    let rows: Vec<_> = batch
        .transitions()
        .iter()
        .enumerate()
        .take(MAX_ROWS)
        .map(|(i, t)| {
            let dec = |hl: f32| (-std::f64::consts::LN_2 * f64::from(t.elapsed_seconds) / f64::from(hl)).exp();
            let bnd = match t.boundary {
                PpoBoundary::Continuing => "continuing",
                PpoBoundary::Terminated => "terminated",
                PpoBoundary::Truncated => "truncated",
            };
            let mut v = json!({"row":i,"trajectory_id":t.trajectory_id,"step":t.step,"decision_tick":refs[i].tick,
            "reward":t.reward,"old_value":t.old_value,"next_value":t.next_value,"elapsed_seconds":t.elapsed_seconds,
            "gamma":dec(cfg.discount_half_life_seconds),"lambda":dec(cfg.gae_half_life_seconds),"boundary":bnd,
            "advantage":batch.advantages()[i],"return":batch.returns()[i]});
            if batch.actor_advantage_centering_mean().is_some() {
                v["actor_advantage"] = json!(batch.actor_advantage(i));
            }
            v
        })
        .collect();
    let mut diag = context();
    let obj = diag.as_object_mut().ok_or("PPO diagnostic context must be an object")?;
    let extra = json!({"schema_version":1,"phase":"prepared_before_optimizer_update",
        "training_commit_requires_cycle_receipt":true,"policy_version":batch.policy_version(),
        "sampling_temperature":cfg.temperature,"discount_half_life_seconds":cfg.discount_half_life_seconds,
        "gae_half_life_seconds":cfg.gae_half_life_seconds,"total_rows":batch.len(),
        "emitted_rows":rows.len(),"rows_truncated":rows.len()!=batch.len(),"rows":rows});
    obj.extend(extra.as_object().expect("json object").clone());
    if let Some(mean) = batch.actor_advantage_centering_mean() {
        obj.insert("actor_advantage_centering_mean".into(), json!(mean));
    }
    let bytes = serde_json::to_vec_pretty(&diag)?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    alife_storage::write(output.join("ppo-rollout-diagnostics.json"), bytes)?;
    Ok(Some(digest))
}
