//! Continued critic fitting using one-step Bellman residuals on captured GPU features.
use super::{ensure, Result};
use alife_runtime::GpuAuthoritativeSession;
use alife_training::{
    CriticResidualRow, FrozenCriticResidualExperiment, PpoBoundary, PpoConfig, PpoTransition, PpoValueHeadCheckpoint,
};
use serde_json::{json, Value};

pub(super) const OBJECTIVE_VERSION: u16 = 1;
const BATCH_ROWS: usize = 8 * 256;

fn residual_rows(transitions: &[PpoTransition], states: usize, hl: f32) -> Result<Vec<CriticResidualRow>> {
    ensure(
        !transitions.is_empty() && hl.is_finite() && hl > 0.0,
        "invalid residual transitions or discount half-life",
    )?;
    transitions
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let term = t.boundary == PpoBoundary::Terminated;
            let next = if term { i } else { i + 1 };
            ensure(
                i < states
                    && next < states
                    && t.reward.is_finite()
                    && t.elapsed_seconds.is_finite()
                    && t.elapsed_seconds > 0.0,
                "residual update requires a finite real current/next feature pair",
            )?;
            let discount = if term {
                0.0
            } else {
                (-std::f64::consts::LN_2 * f64::from(t.elapsed_seconds) / f64::from(hl)).exp() as f32
            };
            Ok(CriticResidualRow { current: i as u32, next: next as u32, reward: t.reward, discount })
        })
        .collect()
}

fn metrics(v: &[[f32; 4]]) -> Value {
    let s = |r: &[[f32; 4]]| json!({"rows":r.len(),"residual_mse":r.iter().map(|x| f64::from(x[2]).powi(2)).sum::<f64>()/r.len() as f64});
    let (n, k) = (v.len(), v.len().min(16));
    json!({"initial16":s(&v[..k]),"whole":s(v),"last16":s(&v[n-k..])})
}

#[allow(clippy::too_many_arguments)]
pub(super) fn train(
    session: &GpuAuthoritativeSession,
    mut cp: PpoValueHeadCheckpoint,
    features: &[Vec<f32>],
    transitions: &[PpoTransition],
    cfg: PpoConfig,
    updates: u32,
    policy: u64,
) -> Result<(PpoValueHeadCheckpoint, Value)> {
    cfg.validate()?;
    ensure(
        updates != 0 && cfg.value_coefficient > 0.0 && features.len() <= 36_001,
        "continued residual critic needs accepted actor updates and bounded real features",
    )?;
    let rows = residual_rows(transitions, features.len(), cfg.discount_half_life_seconds)?;
    let initial_age = cp.optimizer_step;
    let feature_sha256 = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for row in features {
            #[cfg(target_endian = "little")]
            h.update(bytemuck::cast_slice(row));
            #[cfg(not(target_endian = "little"))]
            for v in row {
                h.update(v.to_le_bytes());
            }
        }
        format!("{:x}", h.finalize())
    };
    let (mut exp, mut last_range, mut last_after, mut records) =
        (None::<FrozenCriticResidualExperiment>, None, None::<Vec<[f32; 4]>>, Vec::new());
    for u in 0..updates {
        let start = u as usize % rows.len().div_ceil(BATCH_ROWS) * BATCH_ROWS;
        let end = (start + BATCH_ROWS).min(rows.len());
        let fend = rows[start..end].iter().map(|r| r.next as usize + 1).max().unwrap().max(end);
        let local: Vec<_> = rows[start..end]
            .iter()
            .map(|r| CriticResidualRow {
                current: r.current - start as u32,
                next: r.next - start as u32,
                reward: r.reward,
                discount: r.discount,
            })
            .collect();
        let range = (start, end, fend);
        let same = last_range == Some(range);
        let r = match &mut exp {
            Some(r) => {
                if !same {
                    r.replace_batch(session, &features[start..fend], &local, local.len())?;
                }
                r
            }
            slot @ None => slot.insert(FrozenCriticResidualExperiment::new(
                session,
                &cp,
                &features[start..fend],
                &local,
                local.len(),
            )?),
        };
        let before = match (same, last_after.take()) {
            (true, Some(prev)) => prev,
            _ => r.evaluate(session)?,
        };
        r.step_with_coefficient(session, cfg.value_optimizer, cfg.value_coefficient)?;
        let after = r.evaluate(session)?;
        records.push(json!({"update":u+1,"loss_row_start":start,"loss_row_end":end,"before":metrics(&before),"after":metrics(&after),"finite_preflight_passed":true}));
        (last_range, last_after) = (Some(range), Some(after));
    }
    cp = exp.ok_or("missing residual fit")?.checkpoint(session)?;
    cp.last_updated_policy_version = Some(policy);
    let receipt = json!({"objective_version":OBJECTIVE_VERSION,"objective":"full_sampled_one_step_bellman_residual",
        "feature_authority":"captured_production_GPU_after_inference","features_frozen_before_actor_updates":true,
        "feature_states":features.len(),"loss_rows":rows.len(),"captured_GPU_feature_sha256":feature_sha256,
        "initial_critic_age":initial_age,"final_critic_age":cp.optimizer_step,"optimizer_updates":updates,
        "value_coefficient":cfg.value_coefficient,"optimizer":cfg.value_optimizer,
        "actor_GAE_unchanged":true,"bootstrap_is_loss_row":false,"Adam_reset":false,"updates":records});
    Ok((cp, receipt))
}
