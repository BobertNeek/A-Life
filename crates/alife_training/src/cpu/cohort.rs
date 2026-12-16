//! Canonical rollout bookkeeping with full Bellman residual critic updates.
use super::*;
use crate::{
    CriticResidualRow, PpoBatch, PpoBoundary, PpoConfig, PpoTrainingWindow, PpoTransition, PpoUpdateReceipt,
    TrainingError, TrainingSequence,
};
use alife_core::{CreaturePhenotype, MeasuredPhysiologyTransition, NeuromodulatorSample};

#[derive(Clone)]
pub struct CpuResidualTrainingWindow {
    pub actor: PpoTrainingWindow,
    pub critic_features: Vec<Vec<f32>>,
    pub critic_rows: Vec<CriticResidualRow>,
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_training_windows(
    decisions: &[CpuCollectedDecision],
    terminal_record: Option<&alife_world::WorldOrganismRecord>,
    founder: &CpuFoundationTrainer,
    value: &CpuValueHead,
    phenotype: &CreaturePhenotype,
    version: u64,
    config: PpoConfig,
    window_ticks: usize,
    burn_in: usize,
) -> Result<Vec<CpuResidualTrainingWindow>, TrainingError> {
    config.validate()?;
    for row in decisions {
        row.validate_memory_plan2242(founder.phenotype())?;
    }
    if let Some(rec) = terminal_record {
        rec.validate_contract()?;
        if rec.lifecycle().is_alive()
            || rec.organism_id() != decisions.first().ok_or_else(super::invalid)?.organism_id
            || rec.phenotype() != phenotype
        {
            return Err(super::invalid());
        }
    }
    let terminal = terminal_record.map(|r| *r.biochemistry());
    if decisions.is_empty()
        || (terminal.is_none() && decisions.len() < 2)
        || window_ticks == 0
        || window_ticks.checked_add(burn_in).is_none_or(|t| t > crate::MAX_TRAINING_SEQUENCE_TICKS)
        || decisions.iter().any(|d| has_research_memory_readout(&d.replay_tick))
    {
        return Err(super::invalid());
    }
    let organism = decisions[0].organism_id;
    let values: Vec<_> = decisions.iter().map(|d| value.predict(&d.final_features)).collect::<Result<_, _>>()?;
    let params = phenotype.brain_genome.plasticity_parameters();
    let prof =
        params.action_candidate_credit_profile().map_or_else(|| params.receptor_profile(), |p| p.receptor_profile());
    let train_len = decisions.len() - usize::from(terminal.is_none());
    let (mut transitions, mut residual) = (Vec::with_capacity(train_len), Vec::with_capacity(train_len));
    for i in 0..train_len {
        let (cur, nxt) = (&decisions[i], decisions.get(i + 1));
        let is_term = nxt.is_none();
        if cur.organism_id != organism
            || cur.patch.decision().policy_backend() != alife_core::PolicyBackend::NeuralClosedLoopCpu
            || nxt.is_some_and(|n| {
                n.organism_id != organism
                    || cur.patch.header().sequence_id.raw().checked_add(1) != Some(n.patch.header().sequence_id.raw())
            })
        {
            return Err(super::invalid());
        }
        let end_tick = nxt
            .map_or_else(|| terminal.as_ref().map(|t| t.tick), |n| Some(n.patch.pre_action().tick))
            .ok_or_else(super::invalid)?;
        let dt = end_tick
            .raw()
            .checked_sub(cur.patch.pre_action().tick.raw())
            .filter(|&t| t > 0)
            .ok_or_else(super::invalid)? as f32
            / 20.;
        let mut reward = cur.biological_reward;
        let after = &cur.patch.outcome().measured_physiology.as_ref().ok_or_else(super::invalid)?.after;
        let before = match nxt {
            Some(n) => &n.patch.outcome().measured_physiology.as_ref().ok_or_else(super::invalid)?.before,
            None => terminal.as_ref().ok_or_else(super::invalid)?,
        };
        if before.tick.raw() > after.tick.raw() {
            let gap = MeasuredPhysiologyTransition::new(*after, *before)?;
            let sample =
                NeuromodulatorSample::from_components(0., gap.aversive_value(), gap.homeostatic_improvement(), 0., 0.)?
                    .with_biochemical_receptors(&gap.before.neural_receptor_frame(phenotype)?)?;
            let elapsed = (before.tick.raw() - after.tick.raw()) as f32 / 20.;
            reward = (reward
                + prof.project(&sample.frame())?
                    * (-std::f32::consts::LN_2 * elapsed / config.discount_half_life_seconds).exp())
            .clamp(-1., 1.);
        }
        let discount =
            if is_term { 0. } else { (-std::f32::consts::LN_2 * dt / config.discount_half_life_seconds).exp() };
        transitions.push(PpoTransition {
            policy_version: version,
            trajectory_id: organism.raw(),
            step: i as u64,
            action: cur.action.clone(),
            reward,
            old_value: values[i],
            next_value: if is_term { 0. } else { values[i + 1] },
            elapsed_seconds: dt,
            boundary: if is_term {
                PpoBoundary::Terminated
            } else if i + 1 == train_len {
                PpoBoundary::Truncated
            } else {
                PpoBoundary::Continuing
            },
        });
        residual.push(CriticResidualRow { current: i as u32, next: i as u32 + 1, reward, discount });
    }
    let batch = PpoBatch::from_rollout(version, transitions, config)?;
    let mem_gain = founder.phenotype().candidate_decoder().memory_channel().map_or(0., |m| m.max_candidate_gain());
    let mut windows = Vec::new();
    for start in (0..batch.len()).step_by(window_ticks) {
        let end = (start + window_ticks).min(batch.len());
        let prefix = start.saturating_sub(burn_in);
        let sequence = TrainingSequence {
            phenotype_hash: founder.phenotype().phenotype_hash(),
            initial: decisions[prefix].initial.clone(),
            ticks: decisions[prefix..end].iter().map(|d| d.replay_tick.clone()).collect(),
            burn_in_ticks: start - prefix,
            memory_candidate_gain: mem_gain,
        };
        let critic_rows = residual[start..end]
            .iter()
            .enumerate()
            .map(|(i, r)| CriticResidualRow {
                current: i as u32,
                next: i as u32 + 1,
                reward: r.reward,
                discount: r.discount,
            })
            .collect();
        windows.push(CpuResidualTrainingWindow {
            actor: PpoTrainingWindow {
                speech_targets: vec![None; sequence.ticks.len()],
                sequence,
                batch: batch.window(start..end)?,
                auxiliary: None,
            },
            // Terminal rows carry zero discount but still require a valid next feature.
            critic_features: (start..=end)
                .map(|i| decisions[i.min(decisions.len() - 1)].final_features.clone())
                .collect(),
            critic_rows,
        });
    }
    Ok(windows)
}

fn has_research_memory_readout(tick: &crate::TrainingReplayTick) -> bool {
    tick.candidates.iter().any(|c| c.memory_readout.is_some())
}

pub(super) fn validate_ordinary_training_sequence(seq: &TrainingSequence) -> Result<(), TrainingError> {
    if seq.ticks.iter().any(has_research_memory_readout) {
        return Err(super::invalid());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn train_cpu_residual_cohort<F>(
    trainer: &mut CpuFoundationTrainer,
    value: &mut CpuValueHead,
    window_count: usize,
    effective_batch_size: usize,
    load: F,
    config: PpoConfig,
    version: u64,
) -> Result<PpoUpdateReceipt, TrainingError>
where
    F: FnMut(usize) -> Result<CpuResidualTrainingWindow, TrainingError>,
{
    if config.value_coefficient <= 0. {
        return Err(super::invalid());
    }
    super::objective::train_windows(trainer, value, window_count, effective_batch_size, load, config, version)
}

pub(super) fn validate_residual_window(
    w: &CpuResidualTrainingWindow,
    replayed: Option<&[Vec<f32>]>,
    config: PpoConfig,
) -> Result<(), TrainingError> {
    if w.critic_rows.len() != w.actor.batch.len() || w.critic_features.len() != w.actor.batch.len() + 1 {
        return Err(super::invalid());
    }
    for (actual, rep) in w.critic_features.iter().zip(replayed.unwrap_or(&[])) {
        if actual.len() != rep.len()
            || actual
                .iter()
                .zip(rep)
                .any(|(a, b)| !a.is_finite() || (*a - *b).abs() > 2e-5 + 2e-4 * a.abs().max(b.abs()))
        {
            return Err(super::invalid());
        }
    }
    for (i, (row, t)) in w.critic_rows.iter().zip(w.actor.batch.transitions()).enumerate() {
        let discount = if t.boundary == PpoBoundary::Terminated {
            0.
        } else {
            (-std::f32::consts::LN_2 * t.elapsed_seconds / config.discount_half_life_seconds).exp()
        };
        if row.current != i as u32
            || row.next != i as u32 + 1
            || row.reward.to_bits() != t.reward.to_bits()
            || (row.discount - discount).abs() > 1e-6
        {
            return Err(super::invalid());
        }
    }
    Ok(())
}
