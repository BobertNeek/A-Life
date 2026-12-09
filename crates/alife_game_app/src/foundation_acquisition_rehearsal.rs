//! Opt-in offline rehearsal of a sealed, successful learner acquisition.
//! This adds no policy, action label, or reward to ordinary organism execution.
use std::path::Path;

use alife_core::{MotorChannel, PhysicalContactKind, ScaffoldContractError};
use alife_training::{
    train_recurrent_imitation, FoundationTrainer, ImitationExample, ImitationTarget,
    ImitationTrainingWindow, PpoTrainingState,
};

use crate::{
    FoundationGrabAcquisition, FoundationReplayBudget, FoundationReplayRecordRef,
    FoundationReplaySource,
};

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
        return Err(format!(
            "acquisition rehearsal requires 1..={MAX_REHEARSAL_EPOCHS} offline epochs"
        )
        .into());
    }
    Ok(())
}

pub(crate) fn acquisition_target(
    behavior: &alife_gpu_backend::GpuTrainingRolloutReceipt,
    event: &FoundationGrabAcquisition,
) -> Result<ImitationExample> {
    behavior.on_policy_log_probability()?;
    let index = usize::from(behavior.motor_indices[2]);
    if event.organism.raw() != behavior.organism_id
        || event.decision_tick != behavior.tick
        || event.owner_before.is_some()
        || event.owner_after != Some(event.organism)
        || event.consumed_after
        || event.physical.contact != PhysicalContactKind::Touch
        || event.physical.target_entity != Some(event.target)
        || event.selected_command.channel != MotorChannel::Manipulation
        || event.selected_command.primitive != alife_world::HeadlessActionIds::GRAB
        || event
            .selected_command
            .target
            .and_then(|target| target.entity)
            != Some(event.target)
        || index >= behavior.forced_motor_slots.len()
        || index >= 32
        || behavior.forced_motor_slots[index] != 2
    {
        return Err(
            "acquisition rehearsal requires the exact sampled successful learner Grab".into(),
        );
    }
    let mut motors = [None; 6];
    motors[2] = Some(1u32 << index);
    let example = ImitationExample {
        candidate_count: u16::try_from(behavior.forced_motor_slots.len())?,
        representative_mask: behavior.representative_mask,
        motor_masks: behavior.motor_masks,
        forced_slots: behavior
            .forced_motor_slots
            .iter()
            .copied()
            .map(Some)
            .collect(),
        target: ImitationTarget {
            representative: None,
            motors,
        },
    };
    example.validate()?;
    Ok(example)
}

pub(crate) struct AcquisitionRehearsalContext<'a> {
    pub directory: &'a Path,
    pub references: &'a [FoundationReplayRecordRef],
    pub train_rows: usize,
    pub source: &'a FoundationReplaySource,
    pub phenotype: &'a alife_core::BrainPhenotype,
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
    let reference = references
        .get(row)
        .ok_or("acquisition row is outside replay")?;
    let segment_start = references[..row]
        .iter()
        .rposition(|previous| previous.segment != reference.segment)
        .map_or(0, |previous| previous + 1);
    Ok((row.saturating_sub(128).max(segment_start), row + 1))
}

pub(crate) fn rehearse_acquisition(
    trainer: &mut FoundationTrainer,
    value: &mut PpoTrainingState,
    epochs: u32,
    event: Option<&FoundationGrabAcquisition>,
    context: AcquisitionRehearsalContext<'_>,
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
    let Some(event) = event else {
        return Ok(receipt);
    };
    let (burn_start, end) = rehearsal_window(context.references, context.train_rows, event.row)?;
    let value_before = serde_json::to_vec(&value.checkpoint(trainer.session())?)?;
    let losses = train_recurrent_imitation(trainer, value, 1, 1, epochs, 1.0, 1.0, |_| {
        let replay = crate::load_foundation_replay_window(
            context.directory,
            &context.references[burn_start..end],
            event.row - burn_start,
            context.source,
            context.phenotype,
            context.budget,
        )
        .map_err(|_| {
            alife_training::TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
        })?;
        let patch = replay
            .patches
            .last()
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if patch.header().sequence_id.raw() != event.sequence_id
            || patch.header().organism_id != event.organism
            || patch.outcome().outcome_tick.raw() != event.outcome_tick
            || !patch.selected_bundle().is_some_and(|bundle| {
                bundle
                    .channels
                    .iter()
                    .any(|command| command == &event.selected_command)
            })
            || !patch.outcome().joint.as_ref().is_some_and(|joint| {
                joint.channel_outcomes.iter().any(|outcome| {
                    outcome.channel == MotorChannel::Manipulation
                        && outcome.physical == event.physical
                })
            })
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let example = acquisition_target(
            replay
                .behavior
                .last()
                .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?,
            event,
        )
        .map_err(|_| {
            alife_training::TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
        })?;
        Ok(ImitationTrainingWindow {
            speech_targets: vec![None; replay.behavior.len()],
            sequence: replay.sequence,
            examples: vec![example],
            episode_weight: 1.0,
        })
    })?;
    let after = trainer.optimizer_step();
    if after.checked_sub(before) != Some(epochs)
        || losses.len() != epochs as usize
        || losses.iter().any(|loss| !loss.is_finite())
        || serde_json::to_vec(&value.checkpoint(trainer.session())?)? != value_before
    {
        return Err(
            "acquisition rehearsal did not preserve value state or complete its actor updates"
                .into(),
        );
    }
    receipt.completed_epochs = epochs;
    receipt.acquisition_row = Some(event.row);
    receipt.burn_in_rows = event.row - burn_start;
    receipt.loss_rows_per_epoch = 1;
    receipt.action_losses = losses;
    receipt.actor_optimizer_step_after = after;
    Ok(receipt)
}
