//! Optional copies of prepared offline PPO targets for diagnostics.
use std::path::Path;

use alife_training::{PpoBatch, PpoBoundary, PpoConfig};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::FoundationReplayRecordRef;

pub(super) const MAX_ROWS: usize = 64;

pub(super) fn write_if_enabled(
    enabled: bool,
    output: &Path,
    batch: &PpoBatch,
    config: PpoConfig,
    references: &[FoundationReplayRecordRef],
    context: impl FnOnce() -> Value,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if !enabled {
        return Ok(None);
    }
    if references.len() < batch.len() {
        return Err("PPO diagnostic replay rows are incomplete".into());
    }
    let rows = batch
        .transitions()
        .iter()
        .enumerate()
        .take(MAX_ROWS)
        .map(|(row, transition)| {
            let elapsed = f64::from(transition.elapsed_seconds);
            let mut value = json!({
                "row": row,
                "trajectory_id": transition.trajectory_id,
                "step": transition.step,
                "decision_tick": references[row].tick,
                "reward": transition.reward,
                "old_value": transition.old_value,
                "next_value": transition.next_value,
                "elapsed_seconds": transition.elapsed_seconds,
                "gamma": (-std::f64::consts::LN_2 * elapsed
                    / f64::from(config.discount_half_life_seconds)).exp(),
                "lambda": (-std::f64::consts::LN_2 * elapsed
                    / f64::from(config.gae_half_life_seconds)).exp(),
                "boundary": match transition.boundary {
                    PpoBoundary::Continuing => "continuing",
                    PpoBoundary::Terminated => "terminated",
                    PpoBoundary::Truncated => "truncated",
                },
                "advantage": batch.advantages()[row],
                "return": batch.returns()[row],
            });
            if batch.actor_advantage_centering_mean().is_some() {
                value["actor_advantage"] = json!(batch.actor_advantage(row));
            }
            value
        })
        .collect::<Vec<_>>();
    let mut diagnostic = context();
    if !diagnostic.is_object() {
        return Err("PPO diagnostic context must be an object".into());
    }
    diagnostic["schema_version"] = json!(1);
    diagnostic["phase"] = json!("prepared_before_optimizer_update");
    diagnostic["training_commit_requires_cycle_receipt"] = json!(true);
    diagnostic["policy_version"] = json!(batch.policy_version());
    diagnostic["sampling_temperature"] = json!(config.temperature);
    diagnostic["discount_half_life_seconds"] = json!(config.discount_half_life_seconds);
    diagnostic["gae_half_life_seconds"] = json!(config.gae_half_life_seconds);
    diagnostic["total_rows"] = json!(batch.len());
    diagnostic["emitted_rows"] = json!(rows.len());
    diagnostic["rows_truncated"] = json!(rows.len() != batch.len());
    diagnostic["rows"] = json!(rows);
    if let Some(mean) = batch.actor_advantage_centering_mean() {
        diagnostic["actor_advantage_centering_mean"] = json!(mean);
    }
    // One bounded write per rollout, after target preparation and before updates.
    // A prepared sidecar alone is never proof of committed optimizer updates.
    let bytes = serde_json::to_vec_pretty(&diagnostic)?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    alife_storage::write(output.join("ppo-rollout-diagnostics.json"), bytes)?;
    Ok(Some(digest))
}
