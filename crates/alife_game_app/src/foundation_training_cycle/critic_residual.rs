//! Continued critic fitting uses the same residual as the qualified repair.
//! Features are captured production GPU activations, including the actual next
//! decision across sleep gaps; no replay reset state substitutes for a bootstrap.
use alife_runtime::GpuAuthoritativeSession;
use alife_training::{
    CriticResidualRow, FrozenCriticResidualExperiment, PpoBoundary, PpoConfig, PpoTransition,
    PpoValueHeadCheckpoint,
};

pub(super) const OBJECTIVE_VERSION: u16 = 1;
const BATCH_ROWS: usize = 8 * 256;

fn residual_rows(
    transitions: &[PpoTransition],
    feature_states: usize,
    half_life: f32,
) -> super::Result<Vec<CriticResidualRow>> {
    if transitions.is_empty() || !half_life.is_finite() || half_life <= 0.0 {
        return Err("invalid residual transitions or discount half-life".into());
    }
    transitions
        .iter()
        .enumerate()
        .map(|(index, t)| {
            let terminal = t.boundary == PpoBoundary::Terminated;
            let next = if terminal { index } else { index + 1 };
            if index >= feature_states
                || next >= feature_states
                || !t.reward.is_finite()
                || !t.elapsed_seconds.is_finite()
                || t.elapsed_seconds <= 0.0
            {
                return Err(
                    "residual update requires a finite real current/next feature pair".into(),
                );
            }
            Ok(CriticResidualRow {
                current: index as u32,
                next: next as u32,
                reward: t.reward,
                discount: if terminal {
                    0.0
                } else {
                    (-std::f64::consts::LN_2 * f64::from(t.elapsed_seconds) / f64::from(half_life))
                        .exp() as f32
                },
            })
        })
        .collect()
}

fn metrics(values: &[[f32; 4]]) -> serde_json::Value {
    let slice = |rows: &[[f32; 4]]| {
        serde_json::json!({"rows":rows.len(),
        "residual_mse":rows.iter().map(|r|f64::from(r[2]).powi(2)).sum::<f64>()/rows.len() as f64})
    };
    let n = values.len();
    let k = n.min(16);
    serde_json::json!({"initial16":slice(&values[..k]),"whole":slice(values),"last16":slice(&values[n-k..])})
}

fn residual_batch(
    rows: &[CriticResidualRow],
    update: u32,
) -> (std::ops::Range<usize>, usize, Vec<CriticResidualRow>) {
    let batches = rows.len().div_ceil(BATCH_ROWS);
    let start = update as usize % batches * BATCH_ROWS;
    let end = (start + BATCH_ROWS).min(rows.len());
    let feature_end = rows[start..end]
        .iter()
        .map(|r| r.next as usize + 1)
        .max()
        .unwrap()
        .max(end);
    let local = rows[start..end]
        .iter()
        .map(|r| CriticResidualRow {
            current: r.current - start as u32,
            next: r.next - start as u32,
            reward: r.reward,
            discount: r.discount,
        })
        .collect();
    (start..end, feature_end, local)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn train(
    session: &GpuAuthoritativeSession,
    mut checkpoint: PpoValueHeadCheckpoint,
    features: &[Vec<f32>],
    transitions: &[PpoTransition],
    config: PpoConfig,
    updates: u32,
    policy: u64,
) -> super::Result<(PpoValueHeadCheckpoint, serde_json::Value)> {
    config.validate()?;
    if updates == 0 || config.value_coefficient <= 0.0 || features.len() > 36_001 {
        return Err(
            "continued residual critic needs accepted actor updates and bounded real features"
                .into(),
        );
    }
    let rows = residual_rows(
        transitions,
        features.len(),
        config.discount_half_life_seconds,
    )?;
    let initial_age = checkpoint.optimizer_step;
    let feature_sha256 = {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for row in features {
            #[cfg(target_endian = "little")]
            hash.update(bytemuck::cast_slice(row));
            #[cfg(not(target_endian = "little"))]
            for value in row {
                hash.update(value.to_le_bytes());
            }
        }
        format!("{:x}", hash.finalize())
    };
    // One private GPU head owns the entire fit. A failed update/evaluation drops
    // it without publishing a partially fitted checkpoint to the PPO caller.
    let mut residual: Option<FrozenCriticResidualExperiment> = None;
    let mut last_batch_range: Option<(usize, usize, usize)> = None;
    let mut last_after_evaluation: Option<Vec<[f32; 4]>> = None;
    let mut records = Vec::new();
    for update in 0..updates {
        let (range, feature_end, local) = residual_batch(&rows, update);
        let (start, end) = (range.start, range.end);
        let batch_range = (start, end, feature_end);
        let same_batch = last_batch_range == Some(batch_range);
        let residual = match &mut residual {
            Some(residual) => {
                if !same_batch {
                    residual.replace_batch(
                        session,
                        &features[start..feature_end],
                        &local,
                        local.len(),
                    )?;
                }
                residual
            }
            slot @ None => slot.insert(FrozenCriticResidualExperiment::new(
                session,
                &checkpoint,
                &features[start..feature_end],
                &local,
                local.len(),
            )?),
        };
        let before = match (same_batch, last_after_evaluation.take()) {
            (true, Some(previous_after)) => previous_after,
            _ => residual.evaluate(session)?,
        };
        residual.step_with_coefficient(
            session,
            config.value_optimizer,
            config.value_coefficient,
        )?;
        let after = residual.evaluate(session)?;
        let before_metrics = metrics(&before);
        let after_metrics = metrics(&after);
        last_batch_range = Some(batch_range);
        last_after_evaluation = Some(after);
        records.push(
            serde_json::json!({"update":update+1,"loss_row_start":start,"loss_row_end":end,
            "before":before_metrics,"after":after_metrics,"finite_preflight_passed":true}),
        );
    }
    // Retain the logical PPO-window checkpoint boundary and existing restart
    // codec. Only per-residual-update head transfers/reconstruction are removed.
    checkpoint = residual
        .ok_or("missing residual fit")?
        .checkpoint(session)?;
    checkpoint.last_updated_policy_version = Some(policy);
    let receipt = serde_json::json!({"objective_version":OBJECTIVE_VERSION,
        "objective":"full_sampled_one_step_bellman_residual","feature_authority":"captured_production_GPU_after_inference",
        "features_frozen_before_actor_updates":true,"feature_states":features.len(),"loss_rows":rows.len(),
        "captured_GPU_feature_sha256":feature_sha256,
        "initial_critic_age":initial_age,"final_critic_age":checkpoint.optimizer_step,"optimizer_updates":updates,
        "value_coefficient":config.value_coefficient,"optimizer":config.value_optimizer,
        "actor_GAE_unchanged":true,"bootstrap_is_loss_row":false,"Adam_reset":false,"updates":records});
    Ok((checkpoint, receipt))
}
