//! Opt-in offline rehearsal of a sealed, successful learner acquisition.
use std::path::Path;

use alife_core::{BrainPhenotype, MotorChannel, PhysicalContactKind, ScaffoldContractError};
use alife_gpu_backend::GpuTrainingRolloutReceipt;
use alife_training::{
    train_recurrent_imitation, FoundationTrainer, ImitationExample, ImitationTarget, ImitationTrainingWindow,
    PpoTrainingState, TrainingError,
};
use alife_world::HeadlessActionIds as Id;

use crate::{FoundationGrabAcquisition, FoundationReplayBudget, FoundationReplayRecordRef, FoundationReplaySource};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAX_REHEARSAL_EPOCHS: u32 = 512;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationAcquisitionRehearsalReceipt {
    pub requested_epochs: u32,
    pub completed_epochs: u32,
    pub acquisition_row: Option<usize>,
    pub burn_in_rows: usize,
    pub loss_rows_per_epoch: usize,
    pub imitation_temperature: f32,
    pub action_losses: Vec<f32>,
    pub actor_optimizer_step_before: u32,
    pub actor_optimizer_step_after: u32,
    pub value_checkpoint_unchanged: bool,
}

pub(crate) fn validate_rehearsal_epochs(epochs: u32) -> Result<()> {
    if !(1..=MAX_REHEARSAL_EPOCHS).contains(&epochs) {
        return Err(format!("acquisition rehearsal requires 1..={MAX_REHEARSAL_EPOCHS} offline epochs").into());
    }
    Ok(())
}

pub(crate) fn acquisition_target(
    b: &GpuTrainingRolloutReceipt,
    ev: &FoundationGrabAcquisition,
) -> Result<ImitationExample> {
    b.on_policy_log_probability()?;
    let idx = usize::from(b.motor_indices[2]);
    let cmd = &ev.selected_command;
    if ev.organism.raw() != b.organism_id
        || ev.decision_tick != b.tick
        || ev.owner_before.is_some()
        || ev.owner_after != Some(ev.organism)
        || ev.consumed_after
        || ev.physical.contact != PhysicalContactKind::Touch
        || ev.physical.target_entity != Some(ev.target)
        || cmd.channel != MotorChannel::Manipulation
        || cmd.primitive != Id::GRAB
        || cmd.target.and_then(|t| t.entity) != Some(ev.target)
        || idx >= 32
        || b.forced_motor_slots.get(idx) != Some(&2)
    {
        return Err("acquisition rehearsal requires the exact sampled successful learner Grab".into());
    }
    let mut motors = [None; 6];
    motors[2] = Some(1u32 << idx);
    let example = ImitationExample {
        candidate_count: u16::try_from(b.forced_motor_slots.len())?,
        representative_mask: b.representative_mask,
        motor_masks: b.motor_masks,
        forced_slots: b.forced_motor_slots.iter().copied().map(Some).collect(),
        target: ImitationTarget { representative: None, motors },
    };
    example.validate()?;
    Ok(example)
}

pub(crate) struct AcquisitionRehearsalContext<'a> {
    pub directory: &'a Path,
    pub references: &'a [FoundationReplayRecordRef],
    pub train_rows: usize,
    pub source: &'a FoundationReplaySource,
    pub phenotype: &'a BrainPhenotype,
    pub budget: FoundationReplayBudget,
}

pub(crate) fn rehearsal_window(
    references: &[FoundationReplayRecordRef],
    train_rows: usize,
    row: usize,
) -> Result<(usize, usize)> {
    if row >= train_rows {
        return Err("bootstrap rows cannot become acquisition rehearsal losses".into());
    }
    let cur = references.get(row).ok_or("acquisition row is outside replay")?;
    let seg_start = references[..row].iter().rposition(|p| p.segment != cur.segment).map_or(0, |p| p + 1);
    Ok((row.saturating_sub(128).max(seg_start), row + 1))
}

pub(crate) fn rehearse_acquisition(
    trainer: &mut FoundationTrainer,
    value: &mut PpoTrainingState,
    epochs: u32,
    event: Option<&FoundationGrabAcquisition>,
    ctx: AcquisitionRehearsalContext<'_>,
) -> Result<FoundationAcquisitionRehearsalReceipt> {
    validate_rehearsal_epochs(epochs)?;
    let before = trainer.optimizer_step();
    let mut receipt = FoundationAcquisitionRehearsalReceipt {
        requested_epochs: epochs,
        completed_epochs: 0,
        acquisition_row: None,
        burn_in_rows: 0,
        loss_rows_per_epoch: 0,
        imitation_temperature: 1.0,
        action_losses: Vec::new(),
        actor_optimizer_step_before: before,
        actor_optimizer_step_after: before,
        value_checkpoint_unchanged: true,
    };
    let Some(ev) = event else { return Ok(receipt) };
    let (burn_start, end) = rehearsal_window(ctx.references, ctx.train_rows, ev.row)?;
    let value_before = serde_json::to_vec(&value.checkpoint(trainer.session())?)?;
    let bad = || TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence);
    let losses = train_recurrent_imitation(trainer, value, 1, 1, epochs, 1.0, 1.0, |_| {
        let replay = crate::load_foundation_replay_window(
            ctx.directory,
            &ctx.references[burn_start..end],
            ev.row - burn_start,
            ctx.source,
            ctx.phenotype,
            ctx.budget,
        )
        .map_err(|_| bad())?;
        let p = replay.patches.last().ok_or_else(bad)?;
        let has_cmd = p.selected_bundle().is_some_and(|b| b.channels.iter().any(|c| c == &ev.selected_command));
        let has_phys = p.outcome().joint.as_ref().is_some_and(|j| {
            j.channel_outcomes.iter().any(|o| o.channel == MotorChannel::Manipulation && o.physical == ev.physical)
        });
        if p.header().sequence_id.raw() != ev.sequence_id
            || p.header().organism_id != ev.organism
            || p.outcome().outcome_tick.raw() != ev.outcome_tick
            || !has_cmd
            || !has_phys
        {
            return Err(bad());
        }
        let ex = acquisition_target(replay.behavior.last().ok_or_else(bad)?, ev).map_err(|_| bad())?;
        Ok(ImitationTrainingWindow {
            speech_targets: vec![None; replay.behavior.len()],
            sequence: replay.sequence,
            examples: vec![ex],
            episode_weight: 1.0,
        })
    })?;
    let after = trainer.optimizer_step();
    if after.checked_sub(before) != Some(epochs)
        || losses.len() != epochs as usize
        || losses.iter().any(|l| !l.is_finite())
        || serde_json::to_vec(&value.checkpoint(trainer.session())?)? != value_before
    {
        return Err("acquisition rehearsal did not preserve value state or complete its actor updates".into());
    }
    receipt.completed_epochs = epochs;
    receipt.acquisition_row = Some(ev.row);
    receipt.burn_in_rows = ev.row - burn_start;
    receipt.loss_rows_per_epoch = 1;
    receipt.action_losses = losses;
    receipt.actor_optimizer_step_after = after;
    Ok(receipt)
}
