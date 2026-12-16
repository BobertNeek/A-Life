use super::{adam_coordinate, finite, invalid, CpuFoundationTrainer};
use crate::{
    AdamWConfig, CriticResidualRow, ImitationExample, PpoConfig, PpoJointAction, PpoTrainingWindow, PpoUpdateReceipt,
    PpoValueHeadCheckpoint, TrainingError,
};

#[derive(Debug, Clone)]
pub struct CpuPpoObjective {
    pub joint_log_probability: f32,
    pub entropy: f32,
    pub policy_loss: f32,
    pub approximate_kl: f32,
    pub ratio: f32,
    pub clipped: bool,
    pub logit_gradients: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct Distribution {
    p: [f32; 32],
    lp: [f32; 32],
    entropy: f32,
}

fn shifted_logit(v: f32, max: f32, temp: f32) -> f32 {
    if temp > 1. && v < 0. && max > 0. {
        v / temp - max / temp
    } else {
        (v - max) / temp
    }
}

fn categorical(logits: &[f32], mask: u32, temperature: f32) -> Result<Distribution, TrainingError> {
    let mut d = Distribution::default();
    if mask == 0 {
        return Ok(d);
    }
    let max = logits
        .iter()
        .enumerate()
        .filter(|(i, _)| mask & (1u32 << i) != 0)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0.;
    for (i, &v) in logits.iter().enumerate() {
        if mask & (1u32 << i) != 0 {
            d.lp[i] = shifted_logit(v, max, temperature);
            d.p[i] = d.lp[i].exp();
            z += d.p[i];
        }
    }
    if !z.is_finite() || z <= 0. {
        return Err(invalid());
    }
    let ln_z = z.ln();
    for i in 0..logits.len() {
        if mask & (1u32 << i) != 0 {
            d.lp[i] -= ln_z;
            d.p[i] /= z;
            if d.p[i] > 0. {
                d.entropy -= d.p[i] * d.lp[i];
            }
        }
    }
    Ok(d)
}

fn action_distributions(
    logits: &[f32],
    representative: u32,
    motors: [u32; 6],
    temperature: f32,
) -> Result<[Distribution; 7], TrainingError> {
    let mut result = [Distribution::default(); 7];
    for (out, mask) in result.iter_mut().zip(std::iter::once(representative).chain(motors)) {
        *out = categorical(logits, mask, temperature)?;
    }
    Ok(result)
}

#[derive(Debug, Clone)]
pub struct CpuImitationObjective {
    pub loss: f32,
    pub logit_gradients: Vec<f32>,
}

pub fn cpu_imitation_objective(
    logits: &[f32],
    example: &ImitationExample,
    temperature: f32,
    coefficient: f32,
) -> Result<CpuImitationObjective, TrainingError> {
    example.validate()?;
    finite(logits)?;
    if logits.len() != example.candidate_count as usize
        || !temperature.is_finite()
        || temperature <= 0.
        || !coefficient.is_finite()
        || coefficient < 0.
    {
        return Err(invalid());
    }
    let d = action_distributions(logits, example.representative_mask, example.motor_masks, temperature)?;
    let (mut accepted, mut log_mass) = ([Distribution::default(); 6], [0.; 6]);
    for s in 0..6 {
        let mask = example.target.motors[s].map_or(0, |m| m & example.motor_masks[s]);
        let a = categorical(logits, mask, temperature)?;
        if mask != 0 {
            let pivot = (0..logits.len()).find(|i| mask & (1u32 << i) != 0).ok_or_else(invalid)?;
            log_mass[s] = d[s + 1].lp[pivot] - a.lp[pivot];
        }
        accepted[s] = a;
    }
    let rep_mask = example.target.representative.unwrap_or(example.representative_mask);
    let mut storage = [f32::NEG_INFINITY; 32];
    let terms = &mut storage[..logits.len()];
    for (r, term) in terms.iter_mut().enumerate() {
        if rep_mask & (1 << r) == 0 {
            continue;
        }
        let (mut val, mut ok) = (d[0].lp[r], true);
        for (s, &mass) in log_mass.iter().enumerate() {
            if let Some(mask) = example.target.motors[s] {
                if example.forced_slots[r] == Some(s as u8) {
                    ok &= mask & (1 << r) != 0;
                } else {
                    ok &= mask & example.motor_masks[s] != 0;
                    val += mass;
                }
            }
        }
        if ok {
            *term = val;
        }
    }
    let max = terms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0.;
    for term in terms.iter_mut() {
        *term = (*term - max).exp();
        z += *term;
    }
    if !z.is_finite() || z <= 0. {
        return Err(invalid());
    }
    let logp = max + z.ln();
    let posterior = terms;
    for probability in posterior.iter_mut() {
        *probability /= z;
    }
    let mut forced = [0.; 6];
    for (r, &mass) in posterior.iter().enumerate() {
        if let Some(s) = example.forced_slots[r] {
            forced[s as usize] += mass;
        }
    }
    let logit_gradients: Vec<f32> = (0..logits.len())
        .map(|i| {
            let mut g = d[0].p[i] - posterior[i];
            for s in 0..6 {
                if example.target.motors[s].is_some() {
                    g += (1. - forced[s]) * (d[s + 1].p[i] - accepted[s].p[i]);
                }
            }
            coefficient * g / temperature
        })
        .collect();
    finite(&logit_gradients)?;
    let loss = -coefficient * logp;
    finite(&[logp, loss])?;
    Ok(CpuImitationObjective { loss, logit_gradients })
}

pub fn cpu_ppo_objective(
    logits: &[f32],
    action: &PpoJointAction,
    advantage: f32,
    config: PpoConfig,
) -> Result<CpuPpoObjective, TrainingError> {
    config.validate()?;
    action.validate(config.temperature)?;
    finite(logits)?;
    if logits.len() != usize::from(action.candidate_count) || !advantage.is_finite() {
        return Err(invalid());
    }
    let d = action_distributions(logits, action.representative_mask, action.motor_masks, config.temperature)?;
    let rep = action.representative as usize;
    let forced = action.forced_slots[rep];
    let mut logp = d[0].lp[rep];
    for s in 0..6 {
        if forced != Some(s as u8) && action.motor_masks[s] != 0 {
            logp += d[s + 1].lp[action.motor_candidates[s].ok_or_else(invalid)? as usize];
        }
    }
    let mut forced_mass = [0.; 6];
    for (i, slot) in action.forced_slots.iter().enumerate() {
        if let Some(s) = slot {
            forced_mass[*s as usize] += d[0].p[i];
        }
    }
    let entropy = d[0].entropy + (0..6).map(|s| (1. - forced_mass[s]) * d[s + 1].entropy).sum::<f32>();
    let exp_forced: f32 = (0..6).map(|s| forced_mass[s] * d[s + 1].entropy).sum();
    let log_ratio = logp - action.old_joint_log_probability;
    let ratio = log_ratio.exp();
    let clipped_ratio = ratio.clamp(1. - config.clip_ratio, 1. + config.clip_ratio);
    let policy_loss = -(ratio * advantage).min(clipped_ratio * advantage);
    let clipped =
        (advantage >= 0. && ratio > 1. + config.clip_ratio) || (advantage < 0. && ratio < 1. - config.clip_ratio);
    let logp_grad = if clipped { 0. } else { -advantage * ratio };
    let mut logit_gradients = vec![0.; logits.len()];
    for (i, g) in logit_gradients.iter_mut().enumerate() {
        let p = d[0].p[i];
        let mut lp = f32::from((i == rep) as u8) - p;
        let mut ent = if p > 0. {
            -p * (d[0].lp[i] + d[0].entropy + action.forced_slots[i].map_or(0., |s| d[s as usize + 1].entropy)
                - exp_forced)
        } else {
            0.
        };
        for s in 0..6 {
            if action.motor_masks[s] != 0 {
                let pm = d[s + 1].p[i];
                if forced != Some(s as u8) {
                    lp += f32::from((action.motor_candidates[s] == Some(i as u16)) as u8) - pm;
                }
                if pm > 0. {
                    ent -= (1. - forced_mass[s]) * pm * (d[s + 1].lp[i] + d[s + 1].entropy);
                }
            }
        }
        *g = (logp_grad * lp - config.entropy_coefficient * ent) / config.temperature;
    }
    let approximate_kl = ((ratio - 1.) - log_ratio).max(0.);
    finite(&[logp, entropy, policy_loss, ratio, approximate_kl])?;
    finite(&logit_gradients)?;
    Ok(CpuPpoObjective {
        joint_log_probability: logp,
        entropy,
        policy_loss,
        approximate_kl,
        ratio,
        clipped,
        logit_gradients,
    })
}

#[derive(Debug, Clone)]
pub struct CpuValueHead {
    pub(super) checkpoint: PpoValueHeadCheckpoint,
}

impl CpuValueHead {
    pub fn from_checkpoint(cp: PpoValueHeadCheckpoint) -> Result<Self, TrainingError> {
        let w = cp.feature_count as usize + 1;
        if cp.feature_count == 0 || cp.parameters.len() != w * 3 || cp.parameters[2 * w..].iter().any(|&v| v < 0.) {
            return Err(invalid());
        }
        finite(&cp.parameters)?;
        Ok(Self { checkpoint: cp })
    }

    pub fn checkpoint(&self) -> PpoValueHeadCheckpoint {
        self.checkpoint.clone()
    }

    pub fn predict(&self, features: &[f32]) -> Result<f32, TrainingError> {
        let n = self.checkpoint.feature_count as usize;
        if features.len() != n {
            return Err(invalid());
        }
        finite(features)?;
        let val = self.checkpoint.parameters[..n]
            .iter()
            .zip(features)
            .fold(self.checkpoint.parameters[n], |v, (w, x)| v + w * x);
        finite(&[val])?;
        Ok(val)
    }

    pub(super) fn proposal(&self, gradients: &[f32], config: AdamWConfig, policy: u64) -> Result<Self, TrainingError> {
        config.validate()?;
        finite(gradients)?;
        let w = self.checkpoint.feature_count as usize + 1;
        if gradients.len() != w {
            return Err(invalid());
        }
        let mut next = self.clone();
        let age = next.checkpoint.optimizer_step.checked_add(1).ok_or_else(invalid)?;
        let norm = gradients.iter().map(|g| g * g).sum::<f32>().sqrt();
        if !norm.is_finite() {
            return Err(invalid());
        }
        let scale = (config.gradient_clip / norm.max(1e-12)).min(1.);
        for (i, g) in gradients.iter().enumerate() {
            let (pw, m, v) = adam_coordinate(
                self.checkpoint.parameters[i],
                self.checkpoint.parameters[w + i],
                self.checkpoint.parameters[2 * w + i],
                g * scale,
                age,
                config,
            )?;
            next.checkpoint.parameters[i] = pw;
            next.checkpoint.parameters[w + i] = m;
            next.checkpoint.parameters[2 * w + i] = v;
        }
        next.checkpoint.optimizer_step = age;
        next.checkpoint.last_updated_policy_version = Some(policy);
        Ok(next)
    }

    pub fn residual_step(
        &mut self,
        features: &[Vec<f32>],
        rows: &[CriticResidualRow],
        config: AdamWConfig,
        coefficient: f32,
        policy: u64,
    ) -> Result<f32, TrainingError> {
        let (loss, grads) = self.residual_gradients(features, rows, coefficient)?;
        *self = self.proposal(&grads, config, policy)?;
        Ok(loss)
    }

    pub(super) fn residual_gradients(
        &self,
        features: &[Vec<f32>],
        rows: &[CriticResidualRow],
        coefficient: f32,
    ) -> Result<(f32, Vec<f32>), TrainingError> {
        if rows.is_empty() || !coefficient.is_finite() || coefficient <= 0. {
            return Err(invalid());
        }
        let values: Vec<f32> = features.iter().map(|f| self.predict(f)).collect::<Result<_, _>>()?;
        let width = self.checkpoint.feature_count as usize + 1;
        let (mut grads, mut loss) = (vec![0.; width], 0.);
        for r in rows {
            if r.current as usize >= features.len()
                || r.next as usize >= features.len()
                || !r.reward.is_finite()
                || !r.discount.is_finite()
                || !(0.0..=1.0).contains(&r.discount)
            {
                return Err(invalid());
            }
            let (cur, nxt) = (r.current as usize, r.next as usize);
            let res = values[cur] - r.reward - r.discount * values[nxt];
            loss += 0.5 * res * res / rows.len() as f32;
            for (i, g) in grads.iter_mut().enumerate() {
                let d = if i + 1 == width { 1. - r.discount } else { features[cur][i] - r.discount * features[nxt][i] };
                *g += coefficient * res * d / rows.len() as f32;
            }
        }
        finite(&[loss])?;
        finite(&grads)?;
        Ok((loss, grads))
    }
}

struct WindowEvaluation {
    adjoints: Vec<Vec<f32>>,
    objective: Vec<(f32, f32)>,
    tape: super::replay::Tape,
}

fn evaluate_window_scaled(
    trainer: &CpuFoundationTrainer,
    window: &PpoTrainingWindow,
    config: PpoConfig,
    version: u64,
    aux_scale: f32,
) -> Result<WindowEvaluation, TrainingError> {
    super::cohort::validate_ordinary_training_sequence(&window.sequence)?;
    window.batch.validate_policy_version(version)?;
    window.sequence.validate_for(trainer.phenotype())?;
    if window.sequence.ticks.len() - window.sequence.burn_in_ticks != window.batch.len()
        || window.speech_targets.len() != window.sequence.ticks.len()
        || window.auxiliary.as_ref().is_some_and(|(t, c)| t.len() != window.batch.len() || !c.is_finite() || *c < 0.)
    {
        return Err(invalid());
    }
    for (tick, target) in window.speech_targets.iter().enumerate() {
        if let Some(t) = target {
            t.validate()?;
            if tick < window.sequence.burn_in_ticks {
                return Err(invalid());
            }
        }
    }
    let tape = trainer.graph.forward(trainer.phenotype(), trainer.weights(), &window.sequence)?;
    let replay = &tape.evaluation;
    let mut adjoints = Vec::with_capacity(window.batch.len());
    let mut objective = Vec::with_capacity(window.batch.len());
    let labeled = crate::ppo::auxiliary_label_count(window);
    for (i, t) in window.batch.transitions().iter().enumerate() {
        let tick = i + window.sequence.burn_in_ticks;
        let obj = cpu_ppo_objective(
            &replay.candidate_logits[tick],
            &t.action,
            window.batch.actor_advantage(i).ok_or_else(invalid)?,
            config,
        )?;
        let mut gradient = obj.logit_gradients;
        for g in &mut gradient {
            *g /= window.batch.len() as f32;
        }
        if let Some((targets, coeff)) = &window.auxiliary {
            if targets[i].is_labeled() {
                let ex = ImitationExample {
                    candidate_count: t.action.candidate_count,
                    representative_mask: t.action.representative_mask,
                    motor_masks: t.action.motor_masks,
                    forced_slots: t.action.forced_slots.clone(),
                    target: targets[i].clone(),
                };
                let im = cpu_imitation_objective(
                    &replay.candidate_logits[tick],
                    &ex,
                    config.temperature,
                    *coeff * aux_scale,
                )?;
                for (g, extra) in gradient.iter_mut().zip(im.logit_gradients) {
                    *g += extra / labeled as f32;
                }
            }
        }
        adjoints.push(gradient);
        objective.push((obj.joint_log_probability, obj.approximate_kl));
    }
    Ok(WindowEvaluation { adjoints, objective, tape })
}

use super::CpuResidualTrainingWindow;

pub(super) trait CpuWindow {
    fn parts(&self) -> (&PpoTrainingWindow, Option<&CpuResidualTrainingWindow>);
}
impl CpuWindow for PpoTrainingWindow {
    fn parts(&self) -> (&PpoTrainingWindow, Option<&CpuResidualTrainingWindow>) {
        (self, None)
    }
}
impl CpuWindow for CpuResidualTrainingWindow {
    fn parts(&self) -> (&PpoTrainingWindow, Option<&CpuResidualTrainingWindow>) {
        (&self.actor, Some(self))
    }
}
impl CpuWindow for &CpuResidualTrainingWindow {
    fn parts(&self) -> (&PpoTrainingWindow, Option<&CpuResidualTrainingWindow>) {
        (&self.actor, Some(self))
    }
}

pub(super) fn validate_frozen_window(
    trainer: &CpuFoundationTrainer,
    value: &CpuValueHead,
    window: &impl CpuWindow,
    config: PpoConfig,
    version: u64,
) -> Result<(), TrainingError> {
    let (w, residual) = window.parts();
    let eval = evaluate_window_scaled(trainer, w, config, version, 1.)?;
    let features = &eval.tape.evaluation.final_activations[w.sequence.burn_in_ticks..];
    if let Some(r) = residual {
        super::cohort::validate_residual_window(r, Some(features), config)?;
        value.residual_gradients(&r.critic_features, &r.critic_rows, config.value_coefficient)?;
    } else {
        for (f, ret) in features.iter().zip(w.batch.returns()) {
            let err = value.predict(f)? - ret;
            finite(&[err, 0.5 * config.value_coefficient * err * err])?;
        }
    }
    if eval
        .objective
        .iter()
        .zip(w.batch.transitions())
        .any(|((p, _), t)| (p - t.action.old_joint_log_probability).abs() > 1e-2)
    {
        return Err(invalid());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn train_cpu_ppo_cohort<F>(
    trainer: &mut CpuFoundationTrainer,
    value: &mut CpuValueHead,
    window_count: usize,
    effective_batch_size: usize,
    load_window: F,
    config: PpoConfig,
    version: u64,
) -> Result<PpoUpdateReceipt, TrainingError>
where
    F: FnMut(usize) -> Result<PpoTrainingWindow, TrainingError>,
{
    train_windows(trainer, value, window_count, effective_batch_size, load_window, config, version)
}

pub(super) fn train_windows<W: CpuWindow>(
    trainer: &mut CpuFoundationTrainer,
    value: &mut CpuValueHead,
    window_count: usize,
    effective_batch_size: usize,
    mut load_window: impl FnMut(usize) -> Result<W, TrainingError>,
    config: PpoConfig,
    version: u64,
) -> Result<PpoUpdateReceipt, TrainingError> {
    config.validate()?;
    if window_count == 0
        || effective_batch_size == 0
        || value.checkpoint.feature_count != trainer.phenotype().neuron_count()
        || value.checkpoint.last_updated_policy_version.is_some_and(|p| version <= p)
    {
        return Err(invalid());
    }
    let (mut counts, mut label_counts) = (Vec::with_capacity(window_count), Vec::with_capacity(window_count));
    for i in 0..window_count {
        let window = load_window(i)?;
        validate_frozen_window(trainer, value, &window, config, version)?;
        let (w, _) = window.parts();
        counts.push(w.batch.len());
        label_counts.push(crate::ppo::auxiliary_label_count(w));
    }
    let mut receipt = PpoUpdateReceipt {
        collection_policy_version: version,
        completed_epochs: 0,
        stopped_for_kl: false,
        mean_kl_before_updates: Vec::new(),
        actor_optimizer_step: trainer.optimizer_step(),
        value_optimizer_step: value.checkpoint.optimizer_step,
    };
    for _ in 0..config.epochs {
        for start in (0..window_count).step_by(effective_batch_size) {
            let end = (start + effective_batch_size).min(window_count);
            let (total, labels): (usize, usize) =
                (counts[start..end].iter().sum(), label_counts[start..end].iter().sum());
            let mut gradients = vec![0.; trainer.weights().len()];
            let mut vg = vec![0.; value.checkpoint.feature_count as usize + 1];
            let mut kl = 0.;
            for (i, &count) in counts.iter().enumerate().take(end).skip(start) {
                let window = load_window(i)?;
                let (w, residual) = window.parts();
                if w.batch.len() != count || crate::ppo::auxiliary_label_count(w) != label_counts[i] {
                    return Err(invalid());
                }
                let WindowEvaluation { adjoints, objective, tape } = evaluate_window_scaled(
                    trainer,
                    w,
                    config,
                    version,
                    crate::ppo::auxiliary_batch_scale(count, total, label_counts[i], labels),
                )?;
                if let Some(r) = residual {
                    super::cohort::validate_residual_window(r, None, config)?;
                }
                let probe = trainer.replay_gradients_from_tape(&w.sequence, &adjoints, &w.speech_targets, &tape)?;
                let scale = count as f32 / total as f32;
                for (g, part) in gradients.iter_mut().zip(probe.gradients) {
                    *g += part * scale;
                }
                for (_, divergence) in objective {
                    kl += divergence / total as f32;
                }
                if let Some(r) = residual {
                    let (_, parts) =
                        value.residual_gradients(&r.critic_features, &r.critic_rows, config.value_coefficient)?;
                    for (g, part) in vg.iter_mut().zip(parts) {
                        *g += part * scale;
                    }
                } else {
                    let features = &tape.evaluation.final_activations[w.sequence.burn_in_ticks..];
                    for (f, ret) in features.iter().zip(w.batch.returns()) {
                        let err = value.predict(f)? - ret;
                        finite(&[err, 0.5 * config.value_coefficient * err * err])?;
                        for (j, g) in vg.iter_mut().enumerate() {
                            *g += config.value_coefficient * err * if j < f.len() { f[j] } else { 1. } / total as f32;
                        }
                    }
                }
            }
            finite(&gradients)?;
            finite(&vg)?;
            finite(&[kl])?;
            receipt.mean_kl_before_updates.push(kl);
            if kl > config.target_kl {
                receipt.stopped_for_kl = true;
                return Ok(receipt);
            }
            let next_value = (config.value_coefficient > 0.)
                .then(|| value.proposal(&vg, config.value_optimizer, version))
                .transpose()?;
            trainer.apply_gradients(&gradients)?;
            if let Some(next) = next_value {
                *value = next;
            } else {
                value.checkpoint.last_updated_policy_version = Some(version);
            }
            receipt.actor_optimizer_step = trainer.optimizer_step();
            receipt.value_optimizer_step = value.checkpoint.optimizer_step;
        }
        receipt.completed_epochs += 1;
    }
    Ok(receipt)
}

#[cfg(test)]
mod distribution_tests {
    use super::*;
    #[test]
    fn equal_finite_logits_do_not_overflow_when_temperature_scaled() {
        let d = categorical(&[f32::MAX, f32::MAX], 3, 0.5).unwrap();
        assert_eq!(&d.p[..2], &[0.5, 0.5]);
        assert!(d.entropy.is_finite());
    }
}
