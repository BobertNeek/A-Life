//! Offline training and evaluation through the game runtime and shared trainer.

use std::{ops::Range, path::Path, time::Instant};

use alife_core::{
    BrainCapacityClass, BrainGenome, BrainScaleTier, CompiledSynapseKind, DecoderHeadKind,
    DevelopmentState, FoundationWeightAsset, NormalizedScalar, PhenotypeCompiler,
    ScaffoldContractError, SensorProfile, Tick, Validate,
};
use alife_gpu_backend::{
    training_rollout::GpuTrainingStateSnapshot, GpuClosedLoopBackend, GpuRuntimeProfile,
    GpuTrainingSamplingConfig,
};
use alife_training::{
    AdamWConfig, FoundationTrainer, StageTrainableMask, TrainingFrozenSynapse,
    TrainingInitialState, TrainingReplayCandidate, TrainingReplayTick, TrainingSequence,
};

use crate::{FoundationTrainingStep, GpuLiveBrainRuntime};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
mod cohort_replay;
pub(crate) use cohort_replay::CohortReplayWriter;
mod replay_worker;
pub use cohort_replay::{
    inspect_foundation_cohort_replay, FoundationCohortReplayCommit, FoundationCohortReplayLocation,
    FoundationCohortReplayRecovery,
};
pub(crate) use replay_worker::FoundationReplayWorker;
mod comparison_identity;
pub(crate) mod diagnostics;
pub use comparison_identity::{
    FoundationCheckpointAssessmentIdentityV1, FoundationProbeComparisonIdentityV1,
};
mod evaluation_observation;
pub(crate) mod food_outcome;
pub use evaluation_observation::{
    FoundationEvaluationObservation, FoundationEvaluationOutcome, FoundationEvaluationStopReason,
};
mod food_need;
mod initial_asset;
pub use food_need::{FoodNeedState, FoundationFoodNeedCondition, FoundationFoodNeedInitialization};
mod lesson_trace;
mod play_assessment;
mod recovery;
pub(crate) mod relocated_food;
pub use food_outcome::{
    FoodOwnershipSnapshot, FoundationFeedingFoodReceipt, FoundationFoodOutcome,
};
pub use play_assessment::{
    assess_foundation_play, FoundationPlayAssessment, FoundationPlayBoredomObservation,
};
pub use relocated_food::{
    FoundationFoodRelocationAssessment, FoundationFoodRelocationEvent,
    FoundationFoodRelocationReceipt,
};
mod maze;
pub use diagnostics::{FoundationLessonBudget, FoundationSpeechBehaviorDiagnostics};

fn invalid() -> ScaffoldContractError {
    ScaffoldContractError::InvalidDecisionEvidence
}

pub(crate) fn prime_foundation_lesson_prior(
    runtime: &mut GpuLiveBrainRuntime,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<()> {
    if matches!(
        lesson,
        Some(
            FoundationTeacherLesson::EatHeldFood
                | FoundationTeacherLesson::EatReachableFood
                | FoundationTeacherLesson::GrabFood
        )
    ) {
        runtime.require_foundation_rich_information()?;
    }
    runtime.prime_foundation_semantic_prior()?;
    Ok(())
}

pub(crate) fn validate_foundation_lesson_prior(
    runtime: &GpuLiveBrainRuntime,
    output: &Path,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<()> {
    write_foundation_lesson_prior_readiness(runtime.semantic_prior_metrics(), output, lesson)
}

pub(crate) fn write_foundation_lesson_prior_readiness(
    metrics: Option<&crate::gpu_live_runtime::SemanticPriorMetrics>,
    output: &Path,
    lesson: Option<FoundationTeacherLesson>,
) -> Result<()> {
    if !matches!(
        lesson,
        Some(
            FoundationTeacherLesson::EatHeldFood
                | FoundationTeacherLesson::EatReachableFood
                | FoundationTeacherLesson::GrabFood
        )
    ) {
        return Ok(());
    }
    let complete = metrics.is_some_and(|metrics| {
        metrics.decision_frames > 0
            && metrics.decision_frames_without_prior == 0
            && metrics.decision_frames_with_prior == metrics.decision_frames
    });
    alife_storage::write(
        output.join("semantic-prior-readiness.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "lesson": lesson,
            "rich_information_complete": complete,
            "failure_policy": "log_and_continue_without_prior",
            "semantic_prior": metrics,
        }))?,
    )?;
    if !complete {
        eprintln!(
            "warning: lesson continued with unaided decisions; see semantic-prior-readiness.json"
        );
    }
    Ok(())
}

fn snapshot_words(snapshot: &GpuTrainingStateSnapshot, range: Range<u32>) -> Result<&[u32]> {
    let start = range
        .start
        .checked_sub(snapshot.mutable_word_base)
        .ok_or_else(invalid)? as usize;
    let end = range
        .end
        .checked_sub(snapshot.mutable_word_base)
        .ok_or_else(invalid)? as usize;
    snapshot
        .mutable_words
        .get(start..end)
        .ok_or_else(|| invalid().into())
}

fn snapshot_values(snapshot: &GpuTrainingStateSnapshot, range: Range<u32>) -> Result<Vec<f32>> {
    let values: Vec<f32> = snapshot_words(snapshot, range)?
        .iter()
        .map(|w| f32::from_bits(*w))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid().into());
    }
    Ok(values)
}

fn activation_range(snapshot: &GpuTrainingStateSnapshot) -> Result<Range<u32>> {
    let ranges = snapshot.brain_slot.word_ranges();
    match snapshot.active_activation_side {
        0 => Ok(ranges.activation_a_words.clone()),
        1 => Ok(ranges.activation_b_words.clone()),
        _ => Err(invalid().into()),
    }
}

pub(crate) fn snapshot_activation(snapshot: &GpuTrainingStateSnapshot) -> Result<Vec<f32>> {
    snapshot_values(snapshot, activation_range(snapshot)?)
}

fn active_weight_ranges(snapshot: &GpuTrainingStateSnapshot) -> Result<(Range<u32>, Range<u32>)> {
    let ranges = snapshot.brain_slot.word_ranges();
    let (lifetime, fast) = match snapshot.active_weight_bank {
        0 => (
            ranges.lifetime_weight_words.clone(),
            ranges.fast_weight_words.clone(),
        ),
        1 => (
            ranges.lifetime_weight_bank_1_words.clone(),
            ranges.fast_weight_bank_1_words.clone(),
        ),
        _ => return Err(invalid().into()),
    };
    let active = snapshot.brain_slot.record().synapse_count;
    if active > lifetime.end - lifetime.start || active > fast.end - fast.start {
        return Err(invalid().into());
    }
    Ok((
        lifetime.start..lifetime.start + active,
        fast.start..fast.start + active,
    ))
}

fn recurrent_synapse_count(phenotype: &alife_core::BrainPhenotype) -> usize {
    phenotype
        .synapses()
        .iter()
        .filter(|s| s.kind() == CompiledSynapseKind::Recurrent)
        .count()
}

fn max_non_speech_decoder_lane(phenotype: &alife_core::BrainPhenotype) -> Option<usize> {
    phenotype
        .synapses()
        .iter()
        .filter_map(|s| match s.kind() {
            CompiledSynapseKind::Decoder(c) if c.head() != DecoderHeadKind::SpeechPayload => {
                Some(usize::from(c.input_lane()))
            }
            _ => None,
        })
        .max()
}

fn validate_snapshot_topology_with_recurrent(
    snapshot: &GpuTrainingStateSnapshot,
    recurrent: usize,
) -> Result<()> {
    let phenotype = &snapshot.phenotype;
    if snapshot.v11.pending_lifetime_synapse.is_some() {
        return Err("replay cannot capture an uncommitted structural synapse".into());
    }
    let record = snapshot.brain_slot.record();
    let counts = snapshot.brain_slot.typed_counts();
    let neurons = phenotype.neuron_count();
    let added = snapshot.structural_synapses.len();
    if added > alife_core::MAX_STRUCTURAL_EDGES
        || record.synapse_count as usize != phenotype.synapses().len() + added
        || record.recurrent_synapse_count as usize != recurrent + added
        || snapshot
            .structural_synapses
            .iter()
            .enumerate()
            .any(|(i, edge)| {
                edge.slot_index >= record.recurrent_synapse_count
                    || edge.source >= neurons
                    || edge.target >= neurons
                    || edge.route as usize >= phenotype.projections().len()
                    || !edge.genetic_weight.is_finite()
                    || edge.alpha.to_bits() != (-0.0_f32).to_bits()
                    || (i > 0 && snapshot.structural_synapses[i - 1].slot_index >= edge.slot_index)
            })
    {
        return Err("captured structural synapses do not match the live GPU slot".into());
    }
    if snapshot.handle.phenotype_hash() != phenotype.phenotype_hash()
        || snapshot.handle.class_id() != phenotype.brain_class_id()
        || record.class_id != u32::from(phenotype.brain_class_id().raw())
        || record.slot != snapshot.handle.slot()
        || record.slot_generation != snapshot.handle.generation()
        || record.neuron_count != neurons
        || record.microstep_count != u32::from(phenotype.microstep_count())
        || counts.source_indices != recurrent + added
        || counts.route_indices != recurrent + added
        || counts.target_offsets != neurons as usize + 1
        || counts.neuron_dynamics != neurons as usize
        || counts.projections != phenotype.projections().len()
        || counts.route_metadata != phenotype.projections().len()
        || snapshot.v11.neuron_count != neurons
        || snapshot.brain_slot.decoder_input_stride()
            != u32::from(phenotype.candidate_decoder().flattened_input_lane_count())
    {
        return Err("captured GPU topology does not match the compiled replay phenotype".into());
    }
    snapshot
        .v11
        .dendritic_branches
        .validate_for_neuron_count(neurons)?;
    let ranges = snapshot.brain_slot.word_ranges();
    let activation_words = snapshot_words(snapshot, activation_range(snapshot)?)?;
    if activation_words.len() != neurons as usize
        || activation_words
            .iter()
            .any(|w| !f32::from_bits(*w).is_finite())
    {
        return Err(invalid().into());
    }
    let homeostasis_words = snapshot_words(snapshot, ranges.homeostasis_words.clone())?;
    if homeostasis_words.len() != neurons as usize * 2
        || homeostasis_words
            .iter()
            .any(|w| !(0.0..=1.0).contains(&f32::from_bits(*w)))
    {
        return Err(invalid().into());
    }
    Ok(())
}

fn validate_recurrent_continuity(
    previous: &GpuTrainingStateSnapshot,
    next: &GpuTrainingStateSnapshot,
) -> Result<()> {
    if previous.handle != next.handle
        || previous.brain_slot != next.brain_slot
        || previous.logical_dispatch_generation != next.logical_dispatch_generation
        || previous.active_activation_side != next.active_activation_side
        || previous.v11.dendritic_branches != next.v11.dendritic_branches
        || next.active_weight_generation < previous.active_weight_generation
        || snapshot_words(previous, activation_range(previous)?)?
            != snapshot_words(next, activation_range(next)?)?
        || snapshot_words(
            previous,
            previous.brain_slot.word_ranges().homeostasis_words.clone(),
        )? != snapshot_words(
            next,
            next.brain_slot.word_ranges().homeostasis_words.clone(),
        )?
    {
        return Err("replay must split at sleep, reset, topology, or recurrent/homeostasis state discontinuity".into());
    }
    // Ordinary post-action learning can advance the active weight generation.
    // The next row supplies that detached context. A bank/value change without
    // a generation change is inconsistent capture evidence, not learning.
    if previous.active_weight_generation == next.active_weight_generation {
        let (pl, pf) = active_weight_ranges(previous)?;
        let (nl, nf) = active_weight_ranges(next)?;
        if previous.active_weight_bank != next.active_weight_bank
            || snapshot_words(previous, pl)? != snapshot_words(next, nl)?
            || snapshot_words(previous, pf)? != snapshot_words(next, nf)?
        {
            return Err("replay weight state changed without a recorded generation".into());
        }
    }
    Ok(())
}

/// Converts validated ordinary-runtime captures into detached recurrent replay.
/// Requires one contiguous, unchanged-topology waking segment from one organism.
pub fn foundation_replay_sequence(
    steps: &[FoundationTrainingStep],
    burn_in_ticks: usize,
) -> Result<TrainingSequence> {
    let first = steps.first().ok_or_else(invalid)?;
    let upload = alife_gpu_backend::closed_loop_buffers::GpuPhenotypeUpload::try_from(
        first.before.phenotype.as_ref(),
    )?;
    foundation_replay_sequence_with_upload(steps, burn_in_ticks, &upload)
}

fn foundation_replay_sequence_with_upload(
    steps: &[FoundationTrainingStep],
    burn_in_ticks: usize,
    upload: &alife_gpu_backend::closed_loop_buffers::GpuPhenotypeUpload,
) -> Result<TrainingSequence> {
    let first = steps.first().ok_or_else(invalid)?;
    let phenotype = &first.before.phenotype;
    foundation_replay_sequence_with_invariants(
        steps,
        burn_in_ticks,
        upload,
        recurrent_synapse_count(phenotype),
        max_non_speech_decoder_lane(phenotype),
    )
}

fn foundation_replay_sequence_with_invariants(
    steps: &[FoundationTrainingStep],
    burn_in_ticks: usize,
    upload: &alife_gpu_backend::closed_loop_buffers::GpuPhenotypeUpload,
    recurrent: usize,
    max_non_speech_lane: Option<usize>,
) -> Result<TrainingSequence> {
    let first = steps.first().ok_or_else(invalid)?;
    let phenotype = &first.before.phenotype;
    let homeostasis = snapshot_values(
        &first.before,
        first
            .before
            .brain_slot
            .word_ranges()
            .homeostasis_words
            .clone(),
    )?;
    let (homeostasis, _) = homeostasis.as_chunks::<2>();
    let initial = TrainingInitialState {
        activations: snapshot_activation(&first.before)?,
        activity_ema: homeostasis.iter().map(|r| r[0]).collect(),
        metabolic_load: homeostasis.iter().map(|r| r[1]).collect(),
        dendrites: first.before.v11.dendritic_branches.clone(),
    };
    let mut ticks = Vec::with_capacity(steps.len());
    for (index, step) in steps.iter().enumerate() {
        step.patch.validate_contract()?;
        validate_snapshot_topology_with_recurrent(&step.before, recurrent)?;
        validate_snapshot_topology_with_recurrent(&step.after_inference, recurrent)?;
        if index > 0 {
            validate_recurrent_continuity(&steps[index - 1].after_inference, &step.before)?;
        }
        if (!std::sync::Arc::ptr_eq(&step.before.phenotype, phenotype)
            && step.before.phenotype != *phenotype)
            || (!std::sync::Arc::ptr_eq(&step.after_inference.phenotype, phenotype)
                && step.after_inference.phenotype != *phenotype)
            || step.frame.organism_id() != first.frame.organism_id()
            || Some(step.frame.tick().raw()) != first.frame.tick().raw().checked_add(index as u64)
            || step.before.handle != first.before.handle
            || step.after_inference.handle != step.before.handle
            || step.before.brain_slot != step.after_inference.brain_slot
            || step.before.structural_synapses != step.after_inference.structural_synapses
            || step.before.handle.organism_id() != step.frame.organism_id()
            || step.before.tick != step.frame.tick().raw()
            || step.after_inference.tick != step.frame.tick().raw()
            || step.behavior.tick != step.frame.tick().raw()
            || step.behavior.organism_id != step.frame.organism_id().raw()
            || step.after_inference.logical_dispatch_generation != step.behavior.dispatch_generation
            || step.before.logical_dispatch_generation
                > step.after_inference.logical_dispatch_generation
            || step.before.active_weight_generation != step.behavior.active_weight_generation
            || step.after_inference.active_weight_generation != step.before.active_weight_generation
            || step.after_inference.active_weight_bank != step.before.active_weight_bank
            || step.after_inference.active_activation_side
                != (step.before.active_activation_side ^ (step.throttle.microsteps & 1))
            || step.behavior.frame_digest != step.frame.frame_digest()
            || step.patch.pre_action().perception().frame_digest() != step.frame.frame_digest()
            || step.behavior.dispatch_generation != step.work.dispatch_generation
            || step.before.v11.dendritic_branches != initial.dendrites
            || step.after_inference.v11.dendritic_branches != initial.dendrites
            || step.behavior.decoder_input_stride
                != usize::from(phenotype.candidate_decoder().flattened_input_lane_count())
            || step.behavior.decoder_input_stride > 54
            || step.behavior.decoder_input_stride < 24
            || step.behavior.decoder_inputs.len()
                != step.frame.candidates().len() * step.behavior.decoder_input_stride
            || step.behavior.logits.len() != step.frame.candidates().len()
        {
            return Err(format!("capture identity mismatch at row {index}: tick/frame/before/after/behavior={}/{}/{}/{}, dispatch(before/after/receipt)={}/{}/{}, weights(before/after/receipt)={}/{}/{}, activation(before/after)/microsteps={}/{}/{}, stride/expected={},{}; logits/candidates={}/{}",
                step.frame.tick().raw(), step.before.tick, step.after_inference.tick, step.behavior.tick,
                step.before.logical_dispatch_generation, step.after_inference.logical_dispatch_generation, step.behavior.dispatch_generation,
                step.before.active_weight_generation, step.after_inference.active_weight_generation, step.behavior.active_weight_generation,
                step.before.active_activation_side, step.after_inference.active_activation_side, step.throttle.microsteps,
                step.behavior.decoder_input_stride, phenotype.candidate_decoder().flattened_input_lane_count(),
                step.behavior.logits.len(), step.frame.candidates().len()).into());
        }
        let (lifetime, fast) = active_weight_ranges(&step.before)?;
        let (after_lifetime, after_fast) = active_weight_ranges(&step.after_inference)?;
        let lifetime_words = snapshot_words(&step.before, lifetime)?;
        let fast_words = snapshot_words(&step.before, fast)?;
        if lifetime_words != snapshot_words(&step.after_inference, after_lifetime)?
            || fast_words != snapshot_words(&step.after_inference, after_fast)?
        {
            return Err("weights changed inside the captured forward dispatch".into());
        }
        if lifetime_words.len()
            != phenotype.synapses().len() + step.before.structural_synapses.len()
            || fast_words.len() != lifetime_words.len()
            || lifetime_words
                .iter()
                .any(|w| !f32::from_bits(*w).is_finite())
            || fast_words.iter().any(|w| !f32::from_bits(*w).is_finite())
        {
            return Err(invalid().into());
        }
        let genetic_slot_indices = if step.before.structural_synapses.is_empty() {
            None
        } else {
            let mut indices = Vec::with_capacity(phenotype.synapses().len());
            let mut added = step.before.structural_synapses.iter().peekable();
            for slot in 0..lifetime_words.len() {
                if added
                    .peek()
                    .is_some_and(|edge| edge.slot_index as usize == slot)
                {
                    added.next();
                } else {
                    indices.push(slot);
                }
            }
            if indices.len() != phenotype.synapses().len() || added.next().is_some() {
                return Err("live structural slot mapping is incomplete".into());
            }
            Some(indices)
        };
        let effects = step
            .memory_upload
            .neural_receptor_effects()
            .ok_or_else(invalid)?;
        effects.validate_contract()?;
        if effects.source_tick != step.frame.tick() {
            return Err(invalid().into());
        }
        let mut enabled_routes = vec![false; phenotype.projections().len()];
        for route in &step.throttle.enabled_route_ids {
            let enabled = enabled_routes
                .get_mut(usize::from(*route))
                .ok_or_else(invalid)?;
            if *enabled {
                return Err(invalid().into());
            }
            *enabled = true;
        }
        if max_non_speech_lane.is_some_and(|lane| lane >= step.behavior.decoder_input_stride) {
            return Err("captured decoder lanes omit a compiled head".into());
        }
        let mut candidates = Vec::with_capacity(step.frame.candidates().len());
        for (candidate_index, candidate) in step.frame.candidates().iter().enumerate() {
            let start = candidate_index * step.behavior.decoder_input_stride;
            let inputs = step
                .behavior
                .decoder_inputs
                .get(start..start + step.behavior.decoder_input_stride)
                .ok_or_else(invalid)?;
            let mut decoder_inputs = [0.0; 54];
            decoder_inputs[..inputs.len()].copy_from_slice(inputs);
            candidates.push(TrainingReplayCandidate {
                memory_readout: None,
                family: candidate.family,
                decoder_inputs,
                innate_bias: phenotype
                    .candidate_decoder()
                    .families()
                    .iter()
                    .find(|family| family.family() == candidate.family)
                    .ok_or_else(invalid)?
                    .innate_contribution(step.frame.homeostasis().drives, candidate.features),
            });
        }
        let effective_weight_offsets = match &genetic_slot_indices {
            None => phenotype
                .synapses()
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let slot = upload.canonical_to_local_synapse[i] as usize;
                    f32::from_bits(lifetime_words[slot])
                        + s.alpha() * f32::from_bits(fast_words[slot])
                })
                .collect(),
            Some(indices) => phenotype
                .synapses()
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let local = upload.canonical_to_local_synapse[i] as usize;
                    let slot = indices[local];
                    f32::from_bits(lifetime_words[slot])
                        + s.alpha() * f32::from_bits(fast_words[slot])
                })
                .collect(),
        };
        ticks.push(TrainingReplayTick {
            encoded_inputs: snapshot_values(
                &step.after_inference,
                step.after_inference
                    .brain_slot
                    .word_ranges()
                    .encoded_input_words
                    .clone(),
            )?,
            projection_gain: effects.projection_gain,
            local_threshold_shift: effects.local_threshold_shift,
            microstep_count: u32::from(step.throttle.microsteps),
            enabled_routes,
            effective_weight_offsets,
            structural_synapses: step
                .before
                .structural_synapses
                .iter()
                .map(|edge| {
                    let projection = &phenotype.projections()[edge.route as usize];
                    let slot = edge.slot_index as usize;
                    TrainingFrozenSynapse {
                        source: edge.source,
                        target: edge.target,
                        route: edge.route,
                        cadence: u32::from(projection.update_cadence().raw()),
                        effective_weight: edge.genetic_weight
                            + f32::from_bits(lifetime_words[slot])
                            + edge.alpha * f32::from_bits(fast_words[slot]),
                    }
                })
                .collect(),
            candidates,
        });
    }
    let sequence = TrainingSequence {
        phenotype_hash: phenotype.phenotype_hash(),
        initial,
        ticks,
        burn_in_ticks,
        memory_candidate_gain: phenotype
            .candidate_decoder()
            .memory_channel()
            .map_or(0.0, |p| p.max_candidate_gain()),
    };
    sequence.validate_for(phenotype)?;
    Ok(sequence)
}

/// Native canonical N2048 coordinates and the expressed newborn's inherited ABI.
/// Existing admitted checkpoints never pass through this bootstrap factory.
pub fn initial_n2048_care_asset(seed: u64) -> Result<FoundationWeightAsset> {
    initial_asset::for_canonical_founder(seed)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FoundationPilotReceipt {
    pub seed: u64,
    pub founder_seed_base: u64,
    pub ticks: usize,
    pub collection_seconds: f64,
    pub replay_seconds: f64,
    pub maximum_logit_error: f32,
    pub maximum_activation_error: f32,
    pub maximum_activity_ema_error: f32,
    pub maximum_metabolic_error: f32,
    pub source_asset_digest: String,
    pub teacher_mode: bool,
    /// Initial admitted sampler, not a claim that lifetime learning is disabled.
    /// Missing in historical receipts; per-decision sampling is retained in the trace.
    #[serde(default)]
    pub initial_sampling: Option<GpuTrainingSamplingConfig>,
    pub consumed_events: u64,
    #[serde(default)]
    pub blocked_actions: usize,
    pub demonstration_replay_records: usize,
    pub food_position: Option<[f32; 2]>,
    pub initial_food_distance: Option<f32>,
    /// Uses the admitted learner only; null after death or removal.
    pub final_food_distance: Option<f32>,
    pub lesson: Option<FoundationTeacherLesson>,
    pub lesson_completed: Option<bool>,
    /// Missing in historical receipts; never infer a stop reason from `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_observation: Option<FoundationEvaluationObservation>,
    #[serde(default)]
    pub vocabulary_token: Option<u16>,
    #[serde(default)]
    pub initial_world_signature: String,
    /// Absent in historical artifacts; qualification must not infer a match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_comparison_identity: Option<FoundationProbeComparisonIdentityV1>,
    /// Only fresh-body, fresh-private-state foundation replay; absent historically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_checkpoint_assessment_identity: Option<FoundationCheckpointAssessmentIdentityV1>,
    /// Prospective scene condition; absent historical receipts remain unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_need_initialization: Option<FoundationFoodNeedInitialization>,
    #[serde(default)]
    pub silent_request: bool,
    #[serde(default)]
    pub request_target: Option<alife_core::WorldEntityId>,
    #[serde(default)]
    pub request_responses: Vec<FoundationRequestResponse>,
    #[serde(default)]
    pub semantic_prior: Option<crate::gpu_live_runtime::SemanticPriorMetrics>,
    #[serde(default)]
    pub heard_word_frames: usize,
    /// Exposure to any configured Teacher token, independent of speech supervision.
    /// Does not prove full command delivery or comprehension.
    #[serde(default)]
    pub teacher_cue_frames: usize,
    #[serde(default)]
    pub teacher_cue_tokens: Vec<u16>,
    #[serde(default)]
    pub held_food_setup: Option<FoundationHeldFoodSetup>,
    #[serde(default)]
    pub grab_food_setup: Option<crate::FoundationGrabFoodSetup>,
    #[serde(default)]
    pub reachable_food_setup: Option<crate::FoundationGrabFoodSetup>,
    #[serde(default)]
    pub grab_food_acquisitions: Vec<crate::FoundationGrabAcquisition>,
    /// Output-only exact-target observations, separate from explicit Grab credit.
    #[serde(default)]
    pub food_outcome: Option<FoundationFoodOutcome>,
    /// Measured relocation and exact-target outcomes; absent in historical probes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food_relocation: Option<FoundationFoodRelocationReceipt>,
    #[serde(default)]
    pub held_food_consumption_events: usize,
    /// Assessment-only possession snapshots taken before each learner tick.
    #[serde(default)]
    pub held_food_possession_frames: Vec<u64>,
    /// Terminal lifecycle/archive evidence for the admitted held-food learner.
    #[serde(default)]
    pub held_food_terminal_death_tick: Option<u64>,
    /// One-shot terminal biology retained from the successful retirement tick.
    #[serde(default)]
    pub held_food_terminal_biology: Option<alife_core::BiochemistryState>,
    /// Word/action selection diagnostic, not completed care or need relief.
    #[serde(default)]
    pub vocabulary_target_actions: usize,
    #[serde(default)]
    pub literal_word_matches: usize,
    #[serde(default)]
    pub correct_utterances: usize,
    #[serde(default)]
    pub unprompted_correct_utterances: usize,
    #[serde(default)]
    pub speech_opportunities: usize,
    #[serde(default)]
    pub speech_behavior: Option<FoundationSpeechBehaviorDiagnostics>,
    #[serde(default)]
    pub maze_nodes_reached: usize,
    #[serde(default)]
    pub maze_route_nodes: usize,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FoundationTeacherLesson {
    Feeding,
    HazardAvoidance,
    ObstacleNavigation,
    Recovery,
    VisionSearch,
    MazeNavigation,
    VocabularyReception,
    VocabularyProduction,
    EatHeldFood,
    EatReachableFood,
    GrabFood,
    RelocatedFood,
}

/// Legal possession established before learner capture, not a learner action.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationHeldFoodSetup {
    pub target: alife_core::WorldEntityId,
    pub organism: alife_core::OrganismId,
    pub setup_tick: u64,
    pub grab_command: alife_core::ActionCommand,
    pub grab_physical: alife_core::PhysicalActionOutcome,
    pub initial_energy: f32,
    pub initial_hunger: f32,
    pub initial_health: f32,
    pub initial_sleeping: bool,
    #[serde(default)]
    pub sampling_seed: u64,
    #[serde(default)]
    pub sampling_attempts: u32,
    #[serde(default)]
    pub realized_body_position: Option<alife_core::Vec3f>,
    #[serde(default)]
    pub realized_body_yaw: Option<f32>,
    #[serde(default)]
    pub realized_grip_position: Option<alife_core::Vec3f>,
}

/// Prerequisite fidelity check, not behavioral acceptance or a training campaign.
pub fn run_foundation_training_pilot(
    output: &Path,
    seed: u64,
    tick_count: usize,
) -> Result<FoundationPilotReceipt> {
    run_foundation_training_pilot_inner(
        output,
        seed,
        seed,
        tick_count,
        FoundationPilotOptions {
            teacher_mode: false,
            food_position: None,
            lesson: None,
            asset_override: None,
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
        },
    )
}

/// Diagnostic of the existing legal teacher path against actual ingestion.
pub fn run_foundation_teacher_pilot(
    output: &Path,
    seed: u64,
    tick_count: usize,
) -> Result<FoundationPilotReceipt> {
    run_foundation_training_pilot_inner(
        output,
        seed,
        seed,
        tick_count,
        FoundationPilotOptions {
            teacher_mode: true,
            food_position: None,
            lesson: None,
            asset_override: None,
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
        },
    )
}

pub fn run_foundation_teacher_pilot_with_scenario(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    food_position: Option<[f32; 2]>,
) -> Result<FoundationPilotReceipt> {
    run_foundation_training_pilot_inner(
        output,
        world_seed,
        founder_seed_base,
        tick_count,
        FoundationPilotOptions {
            teacher_mode: true,
            food_position,
            lesson: None,
            asset_override: None,
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
        },
    )
}

pub fn run_foundation_teacher_pilot_with_lesson(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    lesson: FoundationTeacherLesson,
    food_position: Option<[f32; 2]>,
) -> Result<FoundationPilotReceipt> {
    run_foundation_training_pilot_inner(
        output,
        world_seed,
        founder_seed_base,
        tick_count,
        FoundationPilotOptions {
            teacher_mode: true,
            food_position,
            lesson: Some(lesson),
            asset_override: None,
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
        },
    )
}

pub fn run_adapted_foundation_teacher_pilot(
    source: &Path,
    output: &Path,
    seed: u64,
    ticks: usize,
    lesson: FoundationTeacherLesson,
) -> Result<FoundationPilotReceipt> {
    let receipt: crate::FoundationAdaptationReceipt =
        serde_json::from_slice(&std::fs::read(source.join("adaptation.json"))?)?;
    let asset = FoundationWeightAsset::decode_canonical(&std::fs::read(
        source.join("trained.alife-foundation"),
    )?)?;
    let digest: String = asset
        .digest()
        .bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if digest != receipt.adapted_asset_digest
        || asset.manifest().sensor_profile() != SensorProfile::GroundedTerrainVisionV1
    {
        return Err("teacher source is not the sealed terrain adaptation".into());
    }
    run_foundation_training_pilot_inner(
        output,
        seed,
        receipt.founder_seed_base,
        ticks,
        FoundationPilotOptions {
            teacher_mode: true,
            food_position: None,
            lesson: Some(lesson),
            asset_override: Some(asset),
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
        },
    )
}

/// Offline evaluation controls change only the audible request, after the scene
/// has been constructed. They are not learner inputs or executable teacher policy.
#[derive(Debug, Clone, Copy)]
pub struct FoundationEvaluationRequest {
    pub token: u16,
    pub silent: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationRequestResponse {
    pub tick: u64,
    pub action: u32,
    pub target: Option<alife_core::WorldEntityId>,
}

pub fn run_foundation_request_evaluation(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    asset: FoundationWeightAsset,
    request: FoundationEvaluationRequest,
) -> Result<FoundationPilotReceipt> {
    if !matches!(request.token, 1 | 2 | 9 | 13 | 15 | 16) {
        return Err("controlled request supports food/toy, get/play, and root/fruit pairs".into());
    }
    run_foundation_training_pilot_with_request(
        output,
        world_seed,
        founder_seed_base,
        tick_count,
        FoundationPilotOptions {
            teacher_mode: false,
            food_position: None,
            lesson: Some(FoundationTeacherLesson::VocabularyReception),
            asset_override: Some(asset),
            silent_request: false,
            food_need_condition: FoundationFoodNeedCondition::default(),
        },
        Some(request),
        1.0,
    )
}

/// Explicit evaluation-only controls. Ordinary in-world lifetime learning remains active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoundationEvaluationConfig {
    pub food_need_condition: FoundationFoodNeedCondition,
    pub food_position: Option<[f32; 2]>,
    pub sampling_temperature: f32,
    pub silent_request: bool,
}

impl Default for FoundationEvaluationConfig {
    fn default() -> Self {
        Self {
            food_need_condition: FoundationFoodNeedCondition::default(),
            food_position: None,
            sampling_temperature: 1.0,
            silent_request: false,
        }
    }
}

impl FoundationEvaluationConfig {
    pub fn validate(self) -> Result<()> {
        foundation_pilot_sampling(0, self.sampling_temperature).map(|_| ())
    }
}

fn foundation_pilot_sampling(seed: u64, temperature: f32) -> Result<GpuTrainingSamplingConfig> {
    // Match both the existing host floor and WGSL request-span ceiling; never clamp.
    // The WGSL literal is slightly below f32::MAX, so host finiteness alone is insufficient.
    if !temperature.is_finite() || !(1.0e-4..=3.402823e38_f32).contains(&temperature) {
        return Err(
            "evaluation sampling temperature must be finite within GPU bounds 0.0001..=3.402823e38"
                .into(),
        );
    }
    let sampling = GpuTrainingSamplingConfig {
        seed: seed as u32,
        counter: 0,
        temperature,
        demonstrator: None,
    };
    sampling.validate()?;
    Ok(sampling)
}

/// A fixed founder asset acts without a demonstrator or offline optimizer updates.
/// In-world lifetime learning, biology, sleep, and cognition remain active.
pub fn run_foundation_evaluation_pilot(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    lesson: FoundationTeacherLesson,
    food_position: Option<[f32; 2]>,
    asset: FoundationWeightAsset,
) -> Result<FoundationPilotReceipt> {
    run_foundation_evaluation_pilot_with_config(
        output,
        world_seed,
        founder_seed_base,
        tick_count,
        lesson,
        FoundationEvaluationConfig {
            food_position,
            ..FoundationEvaluationConfig::default()
        },
        asset,
    )
}

/// Opt-in evaluation temperature; the legacy wrapper keeps temperature 1.
pub fn run_foundation_evaluation_pilot_with_config(
    output: &Path,
    world_seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    lesson: FoundationTeacherLesson,
    evaluation: FoundationEvaluationConfig,
    asset: FoundationWeightAsset,
) -> Result<FoundationPilotReceipt> {
    evaluation.validate()?;
    evaluation
        .food_need_condition
        .validate_lesson(Some(lesson))?;
    if evaluation.silent_request
        && !matches!(
            lesson,
            FoundationTeacherLesson::EatHeldFood
                | FoundationTeacherLesson::EatReachableFood
                | FoundationTeacherLesson::Feeding
        )
    {
        return Err("silent care evaluation requires a care lesson".into());
    }
    run_foundation_training_pilot_with_request(
        output,
        world_seed,
        founder_seed_base,
        tick_count,
        FoundationPilotOptions {
            teacher_mode: false,
            food_position: evaluation.food_position,
            lesson: Some(lesson),
            asset_override: Some(asset),
            silent_request: evaluation.silent_request,
            food_need_condition: evaluation.food_need_condition,
        },
        None,
        evaluation.sampling_temperature,
    )
}

#[derive(Clone)]
struct TeacherActionReceipt {
    patch: alife_core::ExperiencePatch,
    activity: Option<crate::gpu_live_runtime::FoundationActivityEvidence>,
}

#[derive(Default)]
struct GroundedNavigationTeacher {
    maze: maze::MazeTeacher,
    vocabulary_target: Option<alife_core::WorldEntityId>,
    vocabulary_position: Option<alife_core::Vec3f>,
    vocabulary_word: Option<u32>,
    vocabulary_noun: Option<u16>,
    last_speech_tick: Option<u64>,
    previous_receipt: std::sync::Arc<std::sync::Mutex<Option<TeacherActionReceipt>>>,
    remembered_food: Option<alife_core::Vec3f>,
    search_phase: u8,
    detour_side: f32,
    clear_steps: u8,
}

impl GroundedNavigationTeacher {
    fn choose<'a>(
        &mut self,
        frame: &'a alife_core::PerceptionFrame,
        food: alife_core::WorldEntityId,
    ) -> Option<&'a alife_core::ActionCandidate> {
        use alife_core::CandidateActionFamily as Family;
        use alife_world::HeadlessActionIds as Id;
        let action = |id| frame.candidates().iter().find(|c| c.action_id == id);
        let food_candidate = frame
            .candidates()
            .iter()
            .find(|c| c.target.entity == Some(food) && c.family == Family::Approach);
        let slot = food_candidate.and_then(|c| match c.observation {
            alife_core::CandidateObservationRef::ObjectSlot(index) => frame
                .grounded_object_slots()
                .iter()
                .find(|s| s.slot_index == index),
            _ => None,
        });
        let gaze = 2.0
            * frame
                .body()
                .pose
                .rotation
                .y
                .atan2(frame.body().pose.rotation.w);
        if let Some(offset) = &mut self.remembered_food {
            // Proprioception reports the last interval's actual displacement,
            // including zero movement when blocked. No absolute GPS is used.
            offset.x -= frame.body().velocity.linear.x;
            offset.z -= frame.body().velocity.linear.z;
        }
        if let Some(slot) = slot {
            let heading = gaze + slot.bearing[0].atan2(slot.bearing[1]);
            let range = slot.distance * alife_world::HEADLESS_VISION_RADIUS;
            self.remembered_food = Some(alife_core::Vec3f::new(
                range * heading.cos(),
                0.0,
                range * heading.sin(),
            ));
            if slot.contact >= 0.5 {
                return frame
                    .candidates()
                    .iter()
                    .find(|c| c.target.entity == Some(food) && c.family == Family::Ingest);
            }
        }
        if self.remembered_food.is_none() {
            let id = match self.search_phase % 7 {
                0 | 1 => Id::LOOK_LEFT,
                2..=4 => Id::LOOK_RIGHT,
                5 => Id::LOOK_CENTER,
                _ => Id::TURN_LEFT,
            };
            self.search_phase = self.search_phase.wrapping_add(1);
            return action(id);
        }
        // Recentering is an actual motor choice. Heading is sensed orientation,
        // never a lookup of a hidden food's world position.
        if self.search_phase != 0 {
            self.search_phase = 0;
            return action(Id::LOOK_CENTER);
        }
        let fan = &frame.sensory().channels.visual_affordance;
        let forward_clearance = fan[7].min(fan[8]);
        if forward_clearance < 0.14 {
            if self.detour_side == 0.0 {
                self.detour_side =
                    if fan[10..13].iter().sum::<f32>() >= fan[3..6].iter().sum::<f32>() {
                        1.0
                    } else {
                        -1.0
                    };
            }
            self.clear_steps = 0;
            return action(if self.detour_side > 0.0 {
                Id::TURN_LEFT
            } else {
                Id::TURN_RIGHT
            });
        }
        if self.detour_side != 0.0 && self.clear_steps < 3 {
            self.clear_steps += 1;
            return action(Id::STEP_FORWARD);
        }
        let remembered = self.remembered_food?;
        let heading = remembered.z.atan2(remembered.x);
        let error = (heading - gaze + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        if slot.is_some() {
            self.detour_side = 0.0;
        }
        if error.abs() > 0.22 {
            return action(if error > 0.0 {
                Id::TURN_LEFT
            } else {
                Id::TURN_RIGHT
            });
        }
        if slot.is_some() {
            food_candidate
        } else {
            action(Id::STEP_FORWARD)
        }
    }
}

struct GroundedLessonTargets {
    food: alife_core::WorldEntityId,
    hazard: alife_core::WorldEntityId,
    waypoint: alife_core::WorldEntityId,
}

fn grounded_lesson_teacher(
    frame: &alife_core::PerceptionFrame,
    enabled_channels: u32,
    lesson: FoundationTeacherLesson,
    waypoint_passed: &mut bool,
    targets: GroundedLessonTargets,
    navigation: &mut GroundedNavigationTeacher,
) -> std::result::Result<alife_gpu_backend::GpuTrainingDemonstratorAction, ScaffoldContractError> {
    let GroundedLessonTargets {
        food,
        hazard,
        waypoint,
    } = targets;
    use alife_core::CandidateActionFamily as Family;
    if lesson == FoundationTeacherLesson::GrabFood {
        let chosen = frame
            .candidates()
            .iter()
            .find(|candidate| {
                candidate.action_id == alife_world::HeadlessActionIds::GRAB
                    && candidate.target.entity == Some(food)
            })
            .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        return assemble_grounded_teacher(frame, enabled_channels, chosen);
    }
    if matches!(
        lesson,
        FoundationTeacherLesson::EatHeldFood | FoundationTeacherLesson::EatReachableFood
    ) {
        // Eat prepares its own grip when needed, then consumes on a later
        // selected Eat. Deliberate Grab is not a care prerequisite.
        let chosen = frame
            .candidates()
            .iter()
            .find(|candidate| {
                candidate.action_id == alife_world::HeadlessActionIds::EAT
                    && candidate.target.entity == Some(food)
            })
            .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        return assemble_grounded_teacher(frame, enabled_channels, chosen);
    }
    if lesson == FoundationTeacherLesson::MazeNavigation {
        let chosen = navigation
            .maze
            .choose(frame, food)
            .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        return assemble_grounded_teacher(frame, enabled_channels, chosen);
    }
    if matches!(
        lesson,
        FoundationTeacherLesson::VocabularyReception
            | FoundationTeacherLesson::VocabularyProduction
    ) {
        let heard = &frame.sensory().language_context.heard_tokens;
        let teacher_words = heard
            .iter()
            .flatten()
            .filter(|h| h.source_kind == alife_core::UtteranceSourceKind::Teacher)
            .collect::<Vec<_>>();
        let word = teacher_words
            .iter()
            .find(|h| (5..=10).contains(&h.token_id) || h.token_id == 13)
            .or_else(|| teacher_words.last())
            .map(|h| h.token_id);
        if let Some(word) = word {
            navigation.vocabulary_word = Some(word);
        }
        let action = if lesson == FoundationTeacherLesson::VocabularyProduction
            && !teacher_words.is_empty()
        {
            frame.candidates().iter().find(|c| c.family == Family::Idle)
        } else {
            vocabulary_reception_choice(
                frame,
                navigation.vocabulary_word,
                navigation.vocabulary_target,
                navigation.vocabulary_position,
            )
        }
        .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        // Ordinary past action/physical receipts, never future outcomes or route inputs.
        let previous_receipt = navigation.previous_receipt.lock().unwrap();
        let speak = grounded_speech_label(
            frame,
            navigation.vocabulary_word.map(|w| w as u16),
            navigation.vocabulary_noun,
            navigation.vocabulary_target,
            previous_receipt.as_ref().map(|receipt| &receipt.patch),
            previous_receipt
                .as_ref()
                .and_then(|receipt| receipt.activity.as_ref()),
            lesson == FoundationTeacherLesson::VocabularyProduction,
        )
        .is_some_and(|label| label.token.is_some());
        drop(previous_receipt);
        if speak
            && navigation.last_speech_tick.is_none_or(|at| {
                frame.tick().raw().saturating_sub(at)
                    >= alife_world::SPONTANEOUS_SPEECH_COOLDOWN_TICKS
            })
        {
            if let Some(vocal) = frame
                .candidates()
                .iter()
                .find(|c| c.kind == alife_core::ActionKind::Vocalize)
            {
                navigation.last_speech_tick = Some(frame.tick().raw());
                let mut demonstration = assemble_grounded_teacher(frame, enabled_channels, vocal)?;
                let slot = match action.kind {
                    alife_core::ActionKind::Move => 0,
                    alife_core::ActionKind::Look => 1,
                    alife_core::ActionKind::Interact => 2,
                    _ => 4,
                };
                if enabled_channels & (1 << slot) != 0
                    && action.kind != alife_core::ActionKind::Idle
                {
                    demonstration.motor_indices[slot] = action.candidate_index;
                }
                return Ok(demonstration);
            }
        }
        return assemble_grounded_teacher(frame, enabled_channels, action);
    }
    if frame.sensor_profile() == SensorProfile::GroundedTerrainVisionV1
        && matches!(
            lesson,
            FoundationTeacherLesson::Feeding
                | FoundationTeacherLesson::ObstacleNavigation
                | FoundationTeacherLesson::VisionSearch
                | FoundationTeacherLesson::Recovery
        )
    {
        let chosen = if lesson == FoundationTeacherLesson::Recovery
            && frame.homeostasis().drives.fatigue >= 0.12
        {
            frame.candidates().iter().find(|c| c.family == Family::Rest)
        } else {
            navigation.choose(frame, food)
        }
        .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        return assemble_grounded_teacher(frame, enabled_channels, chosen);
    }
    let target = |entity, family| {
        frame
            .candidates()
            .iter()
            .find(|candidate| candidate.target.entity == Some(entity) && candidate.family == family)
    };
    let food_contact = frame.candidates().iter().any(|candidate| {
        candidate.target.entity == Some(food)
            && matches!(candidate.observation, alife_core::CandidateObservationRef::ObjectSlot(index)
                if frame.grounded_object_slots().iter().any(|slot| slot.slot_index == index && slot.contact >= 0.5))
    });
    let waypoint_near = target(waypoint, Family::Approach)
        .and_then(|candidate| match candidate.observation {
            alife_core::CandidateObservationRef::ObjectSlot(index) => frame
                .grounded_object_slots()
                .iter()
                .find(|slot| slot.slot_index == index),
            alife_core::CandidateObservationRef::None => None,
        })
        .is_some_and(|slot| slot.contact >= 0.5 || slot.distance <= 0.25);
    if waypoint_near {
        *waypoint_passed = true;
    }
    let hazard_near = target(hazard, Family::Avoid)
        .and_then(|candidate| match candidate.observation {
            alife_core::CandidateObservationRef::ObjectSlot(index) => frame
                .grounded_object_slots()
                .iter()
                .find(|slot| slot.slot_index == index),
            alife_core::CandidateObservationRef::None => None,
        })
        .is_some_and(|slot| slot.distance < 0.75);
    if frame.sensor_profile() == SensorProfile::GroundedTerrainVisionV1
        && lesson == FoundationTeacherLesson::HazardAvoidance
    {
        let chosen = if hazard_near {
            target(hazard, Family::Avoid)
        } else {
            navigation.choose(frame, food)
        }
        .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        return assemble_grounded_teacher(frame, enabled_channels, chosen);
    }
    let chosen = match lesson {
        FoundationTeacherLesson::Feeding => target(
            food,
            if food_contact {
                Family::Ingest
            } else {
                Family::Approach
            },
        ),
        FoundationTeacherLesson::HazardAvoidance if hazard_near => target(hazard, Family::Avoid),
        FoundationTeacherLesson::ObstacleNavigation if !*waypoint_passed => {
            target(waypoint, Family::Approach)
        }
        FoundationTeacherLesson::ObstacleNavigation => target(
            food,
            if food_contact {
                Family::Ingest
            } else {
                Family::Approach
            },
        ),
        FoundationTeacherLesson::HazardAvoidance => target(
            food,
            if food_contact {
                Family::Ingest
            } else {
                Family::Approach
            },
        ),
        FoundationTeacherLesson::Recovery if frame.homeostasis().drives.fatigue >= 0.12 => frame
            .candidates()
            .iter()
            .find(|candidate| candidate.family == Family::Rest),
        FoundationTeacherLesson::Recovery => target(
            food,
            if food_contact {
                Family::Ingest
            } else {
                Family::Approach
            },
        ),
        _ => navigation.choose(frame, food),
    }
    .ok_or(ScaffoldContractError::InvalidActionDecision)?;
    assemble_grounded_teacher(frame, enabled_channels, chosen)
}

fn assemble_grounded_teacher(
    frame: &alife_core::PerceptionFrame,
    enabled_channels: u32,
    chosen: &alife_core::ActionCandidate,
) -> std::result::Result<alife_gpu_backend::GpuTrainingDemonstratorAction, ScaffoldContractError> {
    let forced = match chosen.kind {
        alife_core::ActionKind::Move => 0,
        alife_core::ActionKind::Look => 1,
        alife_core::ActionKind::Interact | alife_core::ActionKind::Write => 2,
        alife_core::ActionKind::Vocalize => 3,
        _ => 4,
    };
    let mut motor_indices = [u16::MAX; 6];
    for candidate in frame.candidates() {
        let slot = match candidate.kind {
            alife_core::ActionKind::Move => Some(0),
            alife_core::ActionKind::Look => Some(1),
            alife_core::ActionKind::Interact | alife_core::ActionKind::Write => Some(2),
            alife_core::ActionKind::Vocalize => Some(3),
            alife_core::ActionKind::Hold
            | alife_core::ActionKind::Rest
            | alife_core::ActionKind::Inspect => Some(4),
            alife_core::ActionKind::Idle | alife_core::ActionKind::Gesture => None,
        };
        if let Some(slot) = slot {
            if enabled_channels & (1 << slot) != 0
                && (motor_indices[slot] == u16::MAX
                    || (slot == 0
                        && candidate.action_id == alife_world::HeadlessActionIds::NO_LOCOMOTION)
                    || (slot == 1
                        && candidate.action_id == alife_world::HeadlessActionIds::HOLD_GAZE)
                    || (slot == 2
                        && candidate.action_id == alife_world::HeadlessActionIds::NO_MANIPULATION)
                    || (slot == 4
                        && candidate.action_id == alife_world::HeadlessActionIds::NO_POSTURE))
            {
                motor_indices[slot] = candidate.candidate_index;
            }
        }
    }
    motor_indices[forced] = chosen.candidate_index;
    if std::env::var_os("ALIFE_FOUNDATION_TEACHER_TRACE").is_some() {
        eprintln!(
            "teacher tick={} enabled={enabled_channels:#08b} representative={} kind={:?} family={:?} motors={motor_indices:?} slots={:?} candidates={:?}",
            frame.tick().raw(),
            chosen.candidate_index,
            chosen.kind,
            chosen.family,
            frame
                .grounded_object_slots()
                .iter()
                .map(|slot| (slot.slot_index, slot.distance, slot.contact))
                .collect::<Vec<_>>(),
            frame
                .candidates()
                .iter()
                .map(|candidate| (candidate.candidate_index, candidate.kind, candidate.family))
                .collect::<Vec<_>>()
        );
    }
    Ok(alife_gpu_backend::GpuTrainingDemonstratorAction {
        representative_index: chosen.candidate_index,
        motor_indices,
    })
}

fn vocabulary_reception_choice(
    frame: &alife_core::PerceptionFrame,
    word: Option<u32>,
    target: Option<alife_core::WorldEntityId>,
    known_position: Option<alife_core::Vec3f>,
) -> Option<&alife_core::ActionCandidate> {
    use alife_core::{ActionKind as Kind, CandidateActionFamily as Family};
    let family = match word {
        Some(1..=5 | 14..=18) => Family::Inspect,
        Some(7) => Family::Avoid,
        Some(8) => Family::Ingest,
        Some(9) => Family::Contact,
        Some(13) => Family::Other,
        Some(10 | 12) => Family::Rest,
        Some(11) => Family::Ingest,
        Some(6) => Family::Approach,
        _ => Family::Idle,
    };
    let range = frame
        .candidates()
        .iter()
        .find(|c| c.target.entity == target)
        .and_then(|c| match c.observation {
            alife_core::CandidateObservationRef::ObjectSlot(i) => frame
                .grounded_object_slots()
                .iter()
                .find(|s| s.slot_index == i)
                .map(|s| s.distance * alife_world::HEADLESS_VISION_RADIUS),
            _ => None,
        });
    if range.is_none() && !matches!(family, Family::Rest | Family::Idle | Family::Avoid) {
        if let Some(position) = known_position {
            let body = frame.body().pose;
            let heading = (position.z - body.translation.z).atan2(position.x - body.translation.x);
            let gaze = 2.0 * body.rotation.y.atan2(body.rotation.w);
            let error = (heading - gaze + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            let primitive = if error.abs() > 0.18 {
                if error > 0.0 {
                    alife_world::HeadlessActionIds::TURN_LEFT
                } else {
                    alife_world::HeadlessActionIds::TURN_RIGHT
                }
            } else {
                alife_world::HeadlessActionIds::STEP_FORWARD
            };
            return frame.candidates().iter().find(|c| c.action_id == primitive);
        }
    }
    let at_contact = frame
        .candidates()
        .iter()
        .find(|c| c.target.entity == target)
        .and_then(|c| match c.observation {
            alife_core::CandidateObservationRef::ObjectSlot(i) => frame
                .grounded_object_slots()
                .iter()
                .find(|s| s.slot_index == i)
                .map(|s| s.contact >= 0.5),
            _ => None,
        })
        .unwrap_or(false);
    // Picking up is complete once something is held. Repeating `get` must not
    // immediately release the object through Grab's reversible physical toggle.
    if word == Some(9) && frame.sensory().channels.tactile_contact[2] > 0.5 {
        return frame.candidates().iter().find(|c| c.family == Family::Idle);
    }
    if matches!(word, Some(8 | 9 | 11 | 13)) && !at_contact {
        return frame
            .candidates()
            .iter()
            .find(|c| c.target.entity == target && c.family == Family::Approach);
    }
    let retreat_range = range.or_else(|| {
        known_position.map(|p| {
            (p.x - frame.body().pose.translation.x).hypot(p.z - frame.body().pose.translation.z)
        })
    });
    if (family == Family::Avoid && retreat_range.is_some_and(|r| r > 4.0))
        || (family == Family::Approach && range.is_some_and(|r| r <= 1.5))
    {
        return frame.candidates().iter().find(|c| c.family == Family::Idle);
    }
    if family == Family::Avoid && range.is_none() && retreat_range.is_some_and(|r| r <= 4.0) {
        // Retreat toward the away heading even if crowding or occlusion hid
        // the first Flee candidate. A blind forward step can approach instead.
        // The planner's remembered position remains teacher-private.
        if let Some(position) = known_position {
            let body = frame.body().pose;
            let heading = (body.translation.z - position.z).atan2(body.translation.x - position.x);
            let facing = 2.0 * body.rotation.y.atan2(body.rotation.w);
            let error = (heading - facing + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            if error.abs() > 0.18 {
                let primitive = if error > 0.0 {
                    alife_world::HeadlessActionIds::TURN_LEFT
                } else {
                    alife_world::HeadlessActionIds::TURN_RIGHT
                };
                return frame.candidates().iter().find(|c| c.action_id == primitive);
            }
        }
        return frame
            .candidates()
            .iter()
            .find(|c| c.action_id == alife_world::HeadlessActionIds::STEP_FORWARD);
    }
    frame
        .candidates()
        .iter()
        .filter(|c| {
            c.family == family
                && c.kind != Kind::Vocalize
                && (word != Some(9) || c.action_id == alife_world::HeadlessActionIds::GRAB)
                && (word != Some(13) || c.action_id == alife_world::HeadlessActionIds::PLAY)
                && (matches!(family, Family::Idle | Family::Rest) || c.target.entity == target)
        })
        .min_by(|a, b| a.features.0[2].total_cmp(&b.features.0[2]))
        .or_else(|| {
            frame
                .candidates()
                .iter()
                .find(|c| c.target.entity == target && c.family == Family::Approach)
        })
        .or_else(|| frame.candidates().iter().find(|c| c.family == Family::Idle))
}

pub(crate) fn care_meal_completed(
    summary: Option<&FoundationFoodOutcome>,
    organism: alife_core::OrganismId,
    target: alife_core::WorldEntityId,
) -> bool {
    summary.is_some_and(|summary| {
        summary.organism == organism
            && summary.target == target
            && summary.nourished_meal_events > 0
    })
}

// A selected hands-on activity is not completed merely because preparation
// succeeded. Both spoken labels and physical praise use this same guard.
fn completed_language_activity(
    patch: &alife_core::ExperiencePatch,
    evidence: Option<&crate::gpu_live_runtime::FoundationActivityEvidence>,
    word: u16,
    target: Option<alife_core::WorldEntityId>,
) -> bool {
    match word {
        8 | 11 => target.is_some_and(|target| {
            selected_eat_consumed(
                &patch.decision().selected_action,
                patch.selected_bundle(),
                patch.outcome(),
                target,
            )
        }),
        13 => evidence.is_some_and(|evidence| evidence.completed_play(patch, target)),
        _ => true,
    }
}

pub(crate) fn grounded_speech_label(
    frame: &alife_core::PerceptionFrame,
    word: Option<u16>,
    noun: Option<u16>,
    target: Option<alife_core::WorldEntityId>,
    previous: Option<&alife_core::ExperiencePatch>,
    activity_evidence: Option<&crate::gpu_live_runtime::FoundationActivityEvidence>,
    production: bool,
) -> Option<alife_training::ReplaySpeechTarget> {
    let word = word?;
    let ready = production
        && frame
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .all(Option::is_none);
    let mut label = alife_training::ReplaySpeechTarget {
        token: if ready { Some(word) } else { None },
        continuation: [0; 5],
        act: alife_core::SpeechActKind::Declare,
        weight: if ready { 1.0 } else { 0.25 },
    };
    if !ready {
        return Some(label);
    }
    let needs = frame.homeostasis().drives;
    let need = match word {
        11 if needs.hunger >= 0.12 => Some((11, 1)),
        12 if needs.fatigue >= 0.12 => Some((12, 10)),
        _ => None,
    };
    let acted = previous.is_some_and(|patch| {
        // Eat may first acquire reachable food. Completed eating narration
        // requires actual ingestion, even when another motor channel failed.
        if matches!(word, 8 | 13) {
            return completed_language_activity(patch, activity_evidence, word, target);
        }
        patch.outcome().success
            && !matches!(
                patch.outcome().physical.contact,
                alife_core::PhysicalContactKind::Blocked
                    | alife_core::PhysicalContactKind::Collision
            )
            && patch
                .pre_action()
                .perception()
                .candidates()
                .iter()
                .any(|candidate| {
                    let expected = match word {
                        1..=5 | 14..=18 => {
                            candidate.family == alife_core::CandidateActionFamily::Inspect
                        }
                        6 => candidate.family == alife_core::CandidateActionFamily::Approach,
                        7 => candidate.family == alife_core::CandidateActionFamily::Avoid,
                        9 => {
                            candidate.action_id == alife_world::HeadlessActionIds::GRAB
                                && frame.sensory().channels.tactile_contact[2] > 0.5
                        }
                        13 => candidate.action_id == alife_world::HeadlessActionIds::PLAY,
                        10 => candidate.family == alife_core::CandidateActionFamily::Rest,
                        _ => false,
                    };
                    expected
                        && (word == 10 || candidate.target.entity == target)
                        && patch
                            .decision()
                            .selected_bundle
                            .as_ref()
                            .is_some_and(|bundle| {
                                bundle.channels.iter().any(|channel| {
                                    channel.primitive == candidate.action_id
                                        && (word == 10
                                            || channel.target.and_then(|t| t.entity) == target)
                                })
                            })
                })
    });
    if let Some((first, second)) = need {
        label.token = Some(first);
        label.continuation[0] = second;
    } else if acted {
        if matches!(word, 5..=9 | 13) {
            label.continuation[0] = noun.unwrap_or(1);
        }
    } else {
        label.token = None;
        label.weight = 0.25;
    }
    Some(label)
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct DemonstrationSpeechLabels {
    pub source: FoundationReplaySource,
    pub record_digests: Vec<[u8; 32]>,
    pub targets: Vec<Option<alife_training::ReplaySpeechTarget>>,
}

// Private launch controls shared by the public pilot wrappers.
struct FoundationPilotOptions {
    teacher_mode: bool,
    food_position: Option<[f32; 2]>,
    lesson: Option<FoundationTeacherLesson>,
    asset_override: Option<FoundationWeightAsset>,
    silent_request: bool,
    food_need_condition: FoundationFoodNeedCondition,
}

fn run_foundation_training_pilot_inner(
    output: &Path,
    seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    options: FoundationPilotOptions,
) -> Result<FoundationPilotReceipt> {
    run_foundation_training_pilot_with_request(
        output,
        seed,
        founder_seed_base,
        tick_count,
        options,
        None,
        1.0,
    )
}

fn run_foundation_training_pilot_with_request(
    output: &Path,
    seed: u64,
    founder_seed_base: u64,
    tick_count: usize,
    options: FoundationPilotOptions,
    request: Option<FoundationEvaluationRequest>,
    sampling_temperature: f32,
) -> Result<FoundationPilotReceipt> {
    let FoundationPilotOptions {
        teacher_mode,
        food_position,
        lesson,
        asset_override,
        silent_request,
        food_need_condition,
    } = options;
    let initial_sampling = foundation_pilot_sampling(seed, sampling_temperature)?;
    if !(1..=2048).contains(&tick_count) || seed == 0 || founder_seed_base == 0 {
        return Err(invalid().into());
    }
    if teacher_mode && lesson == Some(FoundationTeacherLesson::RelocatedFood) {
        return Err(
            "relocated-food collection requires on-policy actions without a demonstrator".into(),
        );
    }
    std::fs::create_dir(output)?; // A fresh run never overwrites an earlier receipt.
    let asset = if let Some(asset) = asset_override {
        asset
    } else {
        initial_n2048_care_asset(founder_seed_base)?
    };
    alife_storage::write(
        output.join("initial.alife-foundation"),
        asset.encode_canonical()?,
    )?;
    let mut config = alife_world::CanonicalNewGameConfig::phase3(seed, 1)?;
    config.brain_class = BrainScaleTier::Standard2048;
    config.founder_seed_base = founder_seed_base;
    config.sensor_profile = asset.manifest().sensor_profile();
    let mut game = alife_world::create_canonical_new_game_with_n2048_candidate(&config, &asset)?;
    game.world.set_age_death_disabled_for_new_game(true)?;
    let scenario_lesson =
        lesson.or_else(|| teacher_mode.then_some(FoundationTeacherLesson::Feeding));
    let mut scenario = configure_foundation_scenario_with_food_need(
        &mut game.world,
        seed,
        scenario_lesson,
        food_position,
        true,
        food_need_condition,
    )?;
    let mut relocation_collector = (scenario_lesson
        == Some(FoundationTeacherLesson::RelocatedFood))
    .then(|| relocated_food::RelocatedFoodCollector::new(&game.world, &scenario, seed))
    .transpose()?;
    if !teacher_mode {
        configure_care_evaluation_condition(&mut scenario, scenario_lesson, silent_request);
    }
    scenario.repeat_vocabulary =
        teacher_mode && scenario_lesson != Some(FoundationTeacherLesson::VocabularyProduction);
    scenario.training_language_feedback = teacher_mode
        && !matches!(
            scenario_lesson,
            Some(
                FoundationTeacherLesson::EatHeldFood
                    | FoundationTeacherLesson::EatReachableFood
                    | FoundationTeacherLesson::GrabFood
            )
        );
    if let Some(request) = request {
        // Construct once from the same seed; never relocate objects, change needs,
        // or change a toy's mobility to match the counterfactual request.
        let target = match request.token {
            1 => Some(scenario.food),
            2 | 9 | 13 => game.world.entity_id("vocabulary-toy"),
            15 | 16 => game
                .world
                .object_snapshots()
                .iter()
                .find(|object| {
                    object.kind == alife_world::WorldObjectKind::Food
                        && (object.nutrition
                            - alife_world::FoodVariety::from_seed(u64::from(request.token - 15))
                                .nutrition())
                        .abs()
                            < 0.0001
                })
                .map(|object| object.id),
            _ => None,
        }
        .ok_or("controlled request has no physical referent in this scene")?;
        if matches!(request.token, 9 | 13)
            && game
                .world
                .entity(target)
                .is_none_or(|object| object.kind != alife_world::WorldObjectKind::Ball)
        {
            return Err("get/play comparison needs the same movable ball scene".into());
        }
        scenario.vocabulary_token = Some(request.token);
        scenario.vocabulary_target = Some(target);
        scenario.vocabulary_noun = Some(if matches!(request.token, 2 | 9 | 13) {
            14
        } else {
            request.token
        });
        scenario.silent_request = request.silent;
        let origin = game
            .world
            .entity(game.world.organism_entity_ids()[0].1)
            .ok_or("comparison subject missing")?
            .position;
        let position = alife_core::Vec3f::new(origin.x - 2.0, origin.y, origin.z + 0.5);
        let raw = game
            .world
            .organism_entity_ids()
            .iter()
            .map(|(id, _)| id.raw())
            .max()
            .unwrap_or(0)
            + 2;
        if let Some(teacher) = game.world.entity_id("nursery-teacher") {
            game.world.editor_move_object(teacher, position)?;
        } else {
            game.world.spawn_social_agent(
                "nursery-teacher",
                alife_core::OrganismId(raw),
                position,
                0.75,
            )?;
        }
        scenario.fixed_speaker_position = Some(position);
    }
    let initial_world_signature = format!("{:?}", game.world.canonical_signature_digest()?);
    // This pilot builds a new world/body and admits fresh private state below.
    // Do not emit this scope from a learned-founder or exact-resume path.
    let (bound_policy, assessment) = comparison_identity::initial_identities(&game.world, &asset)?;
    let initial_comparison_identity = Some(bound_policy);
    let initial_checkpoint_assessment_identity = Some(assessment);
    let food = scenario.food;
    let food_position = scenario_lesson.map(|_| {
        let position = game
            .world
            .entity(food)
            .expect("scenario food exists")
            .position;
        [position.x, position.z]
    });
    let hazard = scenario.hazard;
    let waypoint = scenario.waypoint;
    let initial_hazard_distance = scenario.initial_hazard_distance;
    let learner = game.world.organism_entity_ids()[0].0;
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
    let mut runtime = GpuLiveBrainRuntime::new_profiled_foundation_training(
        backend,
        game.world,
        seed,
        BrainScaleTier::Standard2048,
        config.sensor_profile,
        alife_archive::LineageLibraryConfig::profile_default(output.join("lineage")),
        format!("n2048-training-pilot-{seed}"),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
        initial_sampling,
    )
    .map_err(|error| format!("pilot runtime admission: {error}"))?;
    let teacher_previous = std::sync::Arc::new(std::sync::Mutex::new(None));
    if teacher_mode {
        let mut navigation = GroundedNavigationTeacher::default();
        navigation.maze.route = scenario.demonstration_route.clone();
        navigation.vocabulary_target = scenario.vocabulary_target;
        navigation.previous_receipt = teacher_previous.clone();
        navigation.vocabulary_noun = scenario.vocabulary_noun;
        navigation.vocabulary_position = scenario
            .vocabulary_target
            .and_then(|id| runtime.world().entity(id))
            .map(|o| o.position);
        let lesson = scenario_lesson.ok_or("teacher lesson is missing")?;
        let mut waypoint_passed = false;
        runtime.set_foundation_demonstrator(move |frame, channels| {
            grounded_lesson_teacher(
                frame,
                channels,
                lesson,
                &mut waypoint_passed,
                GroundedLessonTargets {
                    food,
                    hazard,
                    waypoint,
                },
                &mut navigation,
            )
        })?;
    }
    let initial_food_distance = if let Some(setup) = scenario
        .grab_food_setup
        .as_ref()
        .or(scenario.reachable_food_setup.as_ref())
    {
        held_food_learner_distance(runtime.world(), food, setup.organism)
    } else if scenario_lesson == Some(FoundationTeacherLesson::EatHeldFood) {
        scenario
            .held_food_setup
            .as_ref()
            .and_then(|setup| held_food_learner_distance(runtime.world(), food, setup.organism))
    } else {
        scenario_lesson
            .is_some()
            .then(|| teacher_food_distance(&runtime))
            .transpose()?
    };
    close_foundation_navigation_gate(&mut runtime, &scenario)?;
    prime_foundation_lesson_prior(&mut runtime, scenario_lesson)?;
    let started = Instant::now();
    let mut steps = Vec::with_capacity(tick_count);
    let mut held_food_possession_frames = Vec::new();
    let care_food_subject = scenario.care_food_subject();
    let mut grab_food_acquisitions = Vec::new();
    let food_subject = scenario
        .grab_food_setup
        .as_ref()
        .or(scenario.reachable_food_setup.as_ref())
        .map(|setup| (setup.organism, setup.target))
        .or_else(|| {
            scenario
                .held_food_setup
                .as_ref()
                .map(|setup| (setup.organism, setup.target))
        })
        .or_else(|| {
            matches!(
                scenario_lesson,
                Some(FoundationTeacherLesson::Feeding | FoundationTeacherLesson::RelocatedFood)
            )
            .then(|| (runtime.world().organism_entity_ids()[0].0, food))
        });
    let mut food_outcome =
        food_subject.map(|(organism, target)| FoundationFoodOutcome::new(organism, target));
    let mut food_observations = Vec::with_capacity(if food_subject.is_some() {
        tick_count
    } else {
        0
    });
    let mut held_food_terminal_biology = None;
    let mut correct_utterances = 0;
    let mut unprompted_correct_utterances = 0;
    let mut speech_opportunities = 0;
    let mut speech_behavior = FoundationSpeechBehaviorDiagnostics::default();
    let mut evaluation_observation = FoundationEvaluationObservation::new(tick_count, learner);
    for tick in 0..tick_count {
        if tick != 0 {
            close_foundation_navigation_gate(&mut runtime, &scenario)?;
            if matches!(
                scenario_lesson,
                Some(
                    FoundationTeacherLesson::EatHeldFood
                        | FoundationTeacherLesson::EatReachableFood
                        | FoundationTeacherLesson::GrabFood
                )
            ) {
                prime_foundation_lesson_prior(&mut runtime, scenario_lesson)?;
            }
        }
        let relocation_before = relocation_collector
            .as_mut()
            .map(|collector| collector.before_step(runtime.world_mut()))
            .transpose()?;
        let held_food_before =
            care_food_subject.is_some_and(|subject| subject.is_held(runtime.world()));
        if held_food_before {
            held_food_possession_frames.push(runtime.world().tick().raw());
        }
        let grab_before = scenario.grab_food_setup.as_ref().and_then(|setup| {
            crate::foundation_grab_food::food_ownership(runtime.world(), setup.target)
        });
        let food_before = food_subject.map(|(_, target)| {
            (
                runtime.world().tick(),
                food_outcome::ownership(runtime.world(), target),
            )
        });
        evaluation_observation.before_tick(runtime.world());
        let tick_summaries = runtime
            .tick()
            .map_err(|error| format!("pilot production tick {tick}: {error}"))?;
        let food_observation =
            food_subject
                .zip(food_before)
                .map(|((organism, target), (decision_tick, before))| {
                    food_outcome::FoodOutcomeObservation {
                        organism,
                        target,
                        decision_tick,
                        outcome_tick: runtime.world().tick(),
                        before,
                        after: food_outcome::ownership(runtime.world(), target),
                    }
                });
        if let Some(terminal) = scenario
            .held_food_setup
            .as_ref()
            .and_then(|setup| runtime.take_foundation_terminal_biology(setup.organism))
        {
            held_food_terminal_biology = Some(terminal);
        }
        let mut collected = runtime.take_foundation_training_steps();
        if collected.is_empty() && !teacher_mode {
            // A sleeping or terminal learner has no waking decision to replay.
            // Seal the contiguous segment already observed; failing the whole
            // evaluation would hide the behavioral outcome.
            evaluation_observation.stop_reason =
                FoundationEvaluationStopReason::MissingWakingCapture;
            break;
        }
        if collected.len() != 1 {
            return Err(format!(
                "pilot tick {tick}: expected one waking capture, got {}",
                collected.len()
            )
            .into());
        }
        if let (Some(collector), Some(before)) = (relocation_collector.as_mut(), relocation_before)
        {
            collector.observe_step(runtime.world(), before, &collected[0], &tick_summaries)?;
        }
        drop(tick_summaries);
        if let Some(observation) = food_observation {
            if observation.matches_step(&collected[0]) {
                if let Some(summary) = food_outcome.as_mut() {
                    summary.observe(observation, &collected[0].patch);
                }
            }
            food_observations.push(observation);
        }
        if let Some(setup) = scenario.grab_food_setup.as_ref() {
            if let Some(acquisition) = crate::foundation_grab_food::observe_grab_acquisition(
                setup,
                grab_before,
                runtime.world(),
                &collected[0],
                steps.len(),
            )? {
                grab_food_acquisitions.push(acquisition);
            }
        }
        let speech_label = grounded_speech_label(
            &collected[0].frame,
            scenario.vocabulary_token,
            scenario.vocabulary_noun,
            scenario.vocabulary_target,
            steps.last().map(|s: &FoundationTrainingStep| &s.patch),
            steps.last().and_then(|s| s.activity_evidence.as_ref()),
            scenario_lesson == Some(FoundationTeacherLesson::VocabularyProduction),
        );
        let behavior = &collected[0].behavior;
        let (available, selected) = diagnostics::vocalize_action_evidence(
            &behavior.forced_motor_slots,
            behavior.representative_index,
            &behavior.motor_indices,
            behavior.representative_mask | behavior.motor_masks[3],
        );
        let (valid, matched) = diagnostics::speech_output_evidence(
            &runtime.world().audible_utterances(),
            collected[0].frame.organism_id(),
            collected[0].frame.tick(),
            speech_label,
        );
        speech_behavior.observe(
            available,
            selected,
            speech_label.is_some_and(|l| l.token.is_some()),
            valid,
            matched,
        );
        if let Some(label) = speech_label {
            if label.token.is_some() {
                speech_opportunities += 1;
                if matched {
                    correct_utterances += 1;
                    if collected[0]
                        .frame
                        .tick()
                        .raw()
                        .saturating_sub(scenario.start_tick)
                        >= 16
                    {
                        unprompted_correct_utterances += 1;
                    }
                }
            }
        }
        let consumed_lesson = scenario_lesson.is_some_and(|lesson| {
            (matches!(
                lesson,
                FoundationTeacherLesson::EatHeldFood
                    | FoundationTeacherLesson::EatReachableFood
                    | FoundationTeacherLesson::Feeding
            ) && food_subject.is_some_and(|(organism, target)| {
                care_meal_completed(food_outcome.as_ref(), organism, target)
            })) || matches!(
                lesson,
                FoundationTeacherLesson::ObstacleNavigation
                    | FoundationTeacherLesson::VisionSearch
                    | FoundationTeacherLesson::MazeNavigation
                    | FoundationTeacherLesson::Recovery
            ) && teacher_step_consumed(&collected[0])
                || (teacher_mode
                    && matches!(scenario.vocabulary_token, Some(8 | 11))
                    && teacher_step_consumed(&collected[0])
                    && teacher_step_targets(&collected[0], food))
        });
        *teacher_previous.lock().unwrap() = Some(TeacherActionReceipt {
            patch: collected[0].patch.clone(),
            activity: collected[0].activity_evidence.clone(),
        });
        let production_consumed_previous = teacher_mode
            && scenario_lesson == Some(FoundationTeacherLesson::VocabularyProduction)
            && steps.last().is_some_and(teacher_step_consumed);
        steps.append(&mut collected);
        let hazard_settled = teacher_mode
            && scenario_lesson == Some(FoundationTeacherLesson::HazardAvoidance)
            && steps.last().is_some_and(|step| {
                teacher_step_consumed(step) && teacher_step_targets(step, food)
            });
        if (consumed_lesson
            && scenario_lesson != Some(FoundationTeacherLesson::VocabularyProduction))
            || production_consumed_previous
            || hazard_settled
            || !grab_food_acquisitions.is_empty()
        {
            evaluation_observation.stop_reason = FoundationEvaluationStopReason::LessonBoundary;
            break;
        }
    }
    let collection_seconds = started.elapsed().as_secs_f64();
    let final_food_distance = if let Some(setup) = scenario
        .grab_food_setup
        .as_ref()
        .or(scenario.reachable_food_setup.as_ref())
    {
        held_food_learner_distance(runtime.world(), food, setup.organism)
    } else if scenario_lesson == Some(FoundationTeacherLesson::EatHeldFood) {
        scenario
            .held_food_setup
            .as_ref()
            .and_then(|setup| held_food_learner_distance(runtime.world(), food, setup.organism))
    } else {
        scenario_lesson.and_then(|_| held_food_learner_distance(runtime.world(), food, learner))
    };
    let held_food_terminal_death_tick = scenario.held_food_setup.as_ref().and_then(|setup| {
        runtime
            .world()
            .organism_registry()
            .get(setup.organism)
            .and_then(|record| record.lifecycle().death_tick())
            .or_else(|| {
                runtime
                    .archive_retirement_receipt(setup.organism)
                    .map(|receipt| receipt.death_tick)
            })
            .map(Tick::raw)
    });
    let consumed_events = steps
        .iter()
        .filter(|step| teacher_step_consumed(step))
        .count() as u64;
    let food_consumed = steps
        .iter()
        .any(|step| teacher_step_consumed(step) && teacher_step_targets(step, food));
    let heard_word_frames = steps
        .iter()
        .filter(|s| {
            s.frame
                .sensory()
                .language_context
                .heard_tokens
                .iter()
                .flatten()
                .any(|h| Some(h.token_id) == scenario.vocabulary_token.map(u32::from))
        })
        .count();
    let teacher_cue_frames = steps
        .iter()
        .filter(|step| heard_foundation_teacher_cue(&step.frame, &scenario.teacher_cue_tokens))
        .count();
    let held_food_consumption_events = steps
        .iter()
        .filter(|step| {
            care_food_subject.is_some_and(|subject| {
                subject.step_consumed(
                    step,
                    held_food_possession_frames.contains(&step.frame.tick().raw()),
                )
            })
        })
        .count();
    let vocabulary_target_actions = steps
        .iter()
        .filter(|s| {
            let expected = match scenario.vocabulary_token {
                Some(1..=5 | 14..=18) => alife_core::CandidateActionFamily::Inspect,
                Some(6) => alife_core::CandidateActionFamily::Approach,
                Some(7) => alife_core::CandidateActionFamily::Avoid,
                Some(8 | 11) => alife_core::CandidateActionFamily::Ingest,
                Some(9) => alife_core::CandidateActionFamily::Contact,
                Some(13) => alife_core::CandidateActionFamily::Other,
                Some(10 | 12) => alife_core::CandidateActionFamily::Rest,
                _ => alife_core::CandidateActionFamily::Idle,
            };
            let matches = |c: &alife_core::ActionCandidate| {
                c.family == expected
                    && (scenario.vocabulary_token != Some(9)
                        || c.action_id == alife_world::HeadlessActionIds::GRAB)
                    && (scenario.vocabulary_token != Some(13)
                        || c.action_id == alife_world::HeadlessActionIds::PLAY)
                    && (matches!(scenario.vocabulary_token, Some(10 | 12))
                        || (c.target.entity == scenario.vocabulary_target
                            && c.target.entity.is_some()))
            };
            !teacher_step_blocked(s)
                && (s
                    .frame
                    .candidates()
                    .get(s.behavior.representative_index as usize)
                    .is_some_and(matches)
                    || s.behavior
                        .motor_indices
                        .iter()
                        .filter_map(|i| s.frame.candidates().get(*i as usize))
                        .any(matches))
        })
        .count();
    let request_responses = if request.is_some() {
        steps
            .iter()
            .filter(|step| !teacher_step_blocked(step))
            .flat_map(|step| {
                step.behavior
                    .motor_indices
                    .iter()
                    .chain(std::iter::once(&step.behavior.representative_index))
                    .filter_map(|index| step.frame.candidates().get(*index as usize))
                    .filter(|candidate| match scenario.vocabulary_token {
                        Some(9 | 13) => matches!(
                            candidate.action_id,
                            alife_world::HeadlessActionIds::GRAB
                                | alife_world::HeadlessActionIds::PLAY
                        ),
                        _ => candidate.family == alife_core::CandidateActionFamily::Inspect,
                    })
                    .map(|candidate| FoundationRequestResponse {
                        tick: step.frame.tick().raw(),
                        action: candidate.action_id.raw(),
                        target: candidate.target.entity,
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    } else {
        Vec::new()
    };
    let literal_word_matches = steps
        .iter()
        .filter(|s| {
            s.frame
                .sensory()
                .language_context
                .vocalized_token
                .is_some_and(|v| Some(v.token_id) == scenario.vocabulary_token.map(u32::from))
        })
        .count();
    let mut maze_nodes_reached = 0;
    for step in &steps {
        while let Some(target) = scenario.demonstration_route.get(maze_nodes_reached) {
            let position = step.frame.body().pose.translation;
            if (position.x - target.x).hypot(position.z - target.z) > 0.24 {
                break;
            }
            maze_nodes_reached += 1;
        }
    }
    let food_relocation = relocation_collector
        .map(|collector| collector.finish_assessment(steps.len()))
        .transpose()?;
    let lesson_completed = scenario_lesson.map(|lesson| match lesson {
        FoundationTeacherLesson::GrabFood => !grab_food_acquisitions.is_empty(),
        FoundationTeacherLesson::EatHeldFood
        | FoundationTeacherLesson::EatReachableFood
        | FoundationTeacherLesson::Feeding => food_subject.is_some_and(|(organism, target)| {
            care_meal_completed(food_outcome.as_ref(), organism, target)
        }),
        FoundationTeacherLesson::RelocatedFood => food_relocation
            .as_ref()
            .and_then(|evidence| evidence.assessment.as_ref())
            .is_some_and(|assessment| assessment.completed),
        FoundationTeacherLesson::VisionSearch => food_consumed,
        FoundationTeacherLesson::MazeNavigation => {
            food_consumed
                && (!teacher_mode || maze_nodes_reached == scenario.demonstration_route.len())
                && steps.iter().any(|s| {
                    !s.frame
                        .candidates()
                        .iter()
                        .any(|c| c.target.entity == Some(food))
                })
                && steps.iter().all(|s| !teacher_step_blocked(s))
        }
        FoundationTeacherLesson::VocabularyReception
        | FoundationTeacherLesson::VocabularyProduction => {
            heard_word_frames > 0
                && if teacher_mode {
                    (vocabulary_target_actions > 0)
                        && (scenario.vocabulary_token != Some(9)
                            || scenario
                                .vocabulary_target
                                .and_then(|id| runtime.world().entity(id))
                                .is_some_and(|object| {
                                    object.carried_by == Some(steps[0].frame.organism_id())
                                }))
                        && steps.iter().all(|s| !teacher_step_blocked(s))
                } else if lesson == FoundationTeacherLesson::VocabularyProduction {
                    correct_utterances > 0 && unprompted_correct_utterances > 0
                } else {
                    vocabulary_target_actions > 0
                        && (scenario.vocabulary_token != Some(9)
                            || scenario
                                .vocabulary_target
                                .and_then(|id| runtime.world().entity(id))
                                .is_some_and(|object| {
                                    object.carried_by == Some(steps[0].frame.organism_id())
                                }))
                }
        }
        FoundationTeacherLesson::ObstacleNavigation => {
            if config.sensor_profile == SensorProfile::GroundedTerrainVisionV1 {
                grounded_navigation_completed(
                    food_consumed,
                    steps.iter().map(|step| {
                        (
                            step.frame
                                .candidates()
                                .iter()
                                .any(|c| c.target.entity == Some(food)),
                            teacher_step_blocked(step),
                            teacher_outcome_moved(step.patch.outcome()),
                        )
                    }),
                )
            } else {
                let food_start = steps
                    .iter()
                    .position(|step| teacher_step_targets(step, food));
                food_consumed
                    && steps.iter().all(|step| !teacher_step_blocked(step))
                    && food_start.is_some_and(|index| {
                        index > 0
                            && steps[..index]
                                .iter()
                                .all(|step| teacher_step_targets(step, waypoint))
                            && steps[index..]
                                .iter()
                                .all(|step| teacher_step_targets(step, food))
                    })
            }
        }
        FoundationTeacherLesson::HazardAvoidance => {
            let initial = initial_hazard_distance.unwrap_or(f32::INFINITY);
            let world = runtime.world();
            let subject = world.organism_entity_ids()[0].1;
            let from = world.entity(subject).map(|object| object.position);
            let to = world.entity(hazard).map(|object| object.position);
            from.zip(to).is_some_and(|(from, to)| {
                ((from.x - to.x).powi(2) + (from.z - to.z).powi(2)).sqrt() > initial + 0.5
            }) && food_consumed
                && steps.iter().any(|step| teacher_step_targets(step, hazard))
                && steps.iter().all(|step| !teacher_step_blocked(step))
                && steps.iter().all(|step| {
                    step.patch.outcome().physical.contact
                        != alife_core::PhysicalContactKind::Collision
                })
        }
        FoundationTeacherLesson::Recovery => {
            recovery::lesson_completed(food, steps.iter().map(|step| &step.patch))
        }
    });
    evaluation_observation.finish(
        runtime.world(),
        runtime
            .archive_retirement_receipt(learner)
            .map(|receipt| receipt.death_tick.raw()),
        steps.len(),
        lesson_completed,
    );
    if let Some(summary) = food_outcome.as_mut() {
        summary.explicit_grab_acquisition_events = grab_food_acquisitions.len();
    }
    if scenario_lesson.is_some() || steps.is_empty() {
        let trace = steps
            .iter()
            .enumerate()
            .map(|(row, step)| {
                let observation = food_observations
                    .get(row)
                    .copied()
                    .filter(|observation| observation.matches_step(step));
                let mut trace = lesson_trace::serialize_step(
                    &step.frame,
                    &step.behavior,
                    step.patch.decision(),
                    step.patch.selected_bundle(),
                    step.patch.outcome(),
                    observation.and_then(|observation| observation.held_before()),
                );
                if let Some(observation) = observation {
                    observation.decorate_trace(&mut trace);
                }
                if let Some(assessment) = scenario.vocabulary_target.and_then(|target| {
                    let organism = runtime
                        .world()
                        .organism_registry()
                        .get(step.patch.header().organism_id)?;
                    assess_foundation_play(
                        organism.phenotype(),
                        &step.patch,
                        step.activity_evidence.as_ref(),
                        target,
                    )
                }) {
                    trace["play_assessment"] = serde_json::to_value(assessment)
                        .expect("Play assessment contains only finite measured values");
                }
                trace
            })
            .collect::<Vec<_>>();
        evaluation_observation::write_lesson_receipt(
            output,
            &evaluation_observation,
            serde_json::json!({
                "lesson": scenario_lesson,
                "lesson_completed": lesson_completed,
                "food_outcome": food_outcome,
                "food_relocation": food_relocation,
                "initial_sampling": initial_sampling,
                "consumed_events": consumed_events,
                "blocked_actions": steps.iter().filter(|step| teacher_step_blocked(step)).count(),
                "silent_request": scenario.silent_request,
                "initial_food_distance": initial_food_distance,
                "final_food_distance": final_food_distance,
                "steps": trace,
                "maze_demonstration_route": scenario.demonstration_route,
                "maze_nodes_reached": maze_nodes_reached,
                "vocabulary_token": scenario.vocabulary_token,
                "teacher_cue_tokens": scenario.teacher_cue_tokens,
                "teacher_cue_frames": teacher_cue_frames,
                "teacher_cue_kind": "contextual_request_not_completed_action_narration",
                "grab_food_setup": scenario.grab_food_setup,
                "reachable_food_setup": scenario.reachable_food_setup,
                "grab_food_acquisitions": grab_food_acquisitions,
                "held_food_setup": scenario.held_food_setup,
                "held_food_consumption_events": held_food_consumption_events,
                "held_food_possession_frames": held_food_possession_frames,
                "held_food_terminal_death_tick": held_food_terminal_death_tick,
                "held_food_terminal_biology": held_food_terminal_biology,
                "semantic_prior": runtime.semantic_prior_metrics(),
                "vocabulary_target": scenario.vocabulary_target,
                "language_praises": scenario.language_praise_count.get(),
                "heard_language_encoder_lanes": steps.first().map(|step| step.before.phenotype.sensor_encoder().assignments().iter().filter(|a|a.source_group()==alife_core::SensorEncoderSourceGroup::HeardLanguage).count()),
                "semantic_prior_encoder_lanes": steps.first().map(|step| step.before.phenotype.sensor_encoder().assignments().iter().filter(|a|a.source_group()==alife_core::SensorEncoderSourceGroup::SemanticPrior).count()),
            }),
        )?;
    }
    validate_foundation_lesson_prior(&runtime, output, scenario_lesson)?;
    if lesson_completed == Some(false) && teacher_mode {
        return Err("teacher lesson did not complete its measured world outcome".into());
    }
    if steps.is_empty() {
        return Err(format!(
            "pilot captured no waking decisions: {:?}; see lesson-diagnostic.json",
            evaluation_observation.stop_reason
        )
        .into());
    }
    let phenotype = steps[0].before.phenotype.as_ref().clone();
    let ids: Vec<u32> = (0..phenotype.synapses().len() as u32).collect();
    let mask = StageTrainableMask::from_synapse_indices(&phenotype, &ids)?;
    // Reuse the same physical adapter/device context, with a Training consumer.
    let trainer_backend = runtime.new_staging_like_live()?;
    let mut trainer = FoundationTrainer::from_session(
        alife_runtime::GpuAuthoritativeSession::new(
            trainer_backend,
            alife_runtime::GpuSessionConsumerKind::Training,
        ),
        phenotype,
        asset.clone(),
        mask,
        AdamWConfig::default(),
    )
    .map_err(|error| format!("pilot trainer admission: {error}"))?;
    if teacher_mode {
        let checkpoint = serde_json::to_vec(&trainer.checkpoint()?)?;
        let source = foundation_replay_source(&steps[0].before.phenotype, &asset, 0, &checkpoint)?;
        alife_storage::write(
            output.join("replay-source.json"),
            serde_json::to_vec_pretty(&source)?,
        )?;
        let mut writer = FoundationReplayWriter::new(
            &output.join("replay"),
            source.clone(),
            steps[0].before.phenotype.as_ref().clone(),
            &asset,
            FoundationReplayBudget::default(),
        )?;
        let references = steps
            .iter()
            .map(|step| writer.append(step))
            .collect::<Result<Vec<_>>>()?;
        alife_storage::write(
            output.join("replay-manifest.json"),
            serde_json::to_vec(&references)?,
        )?;
        alife_storage::write(output.join("actor-checkpoint.json"), checkpoint)?;
        let labels = DemonstrationSpeechLabels {
            source,
            record_digests: references.iter().map(|r| r.digest).collect(),
            targets: steps
                .iter()
                .enumerate()
                .map(|(index, s)| {
                    grounded_speech_label(
                        &s.frame,
                        scenario.vocabulary_token,
                        scenario.vocabulary_noun,
                        scenario.vocabulary_target,
                        index.checked_sub(1).map(|i| &steps[i].patch),
                        index
                            .checked_sub(1)
                            .and_then(|i| steps[i].activity_evidence.as_ref()),
                        scenario_lesson == Some(FoundationTeacherLesson::VocabularyProduction),
                    )
                })
                .collect(),
        };
        alife_storage::write(
            output.join("speech-labels.json"),
            serde_json::to_vec(&labels)?,
        )?;
    }
    let started = Instant::now();
    let mut replay = alife_training::TrainingReplayEvaluation {
        candidate_logits: Vec::new(),
        final_activations: Vec::new(),
        final_activity_ema: Vec::new(),
        final_metabolic_load: Vec::new(),
    };
    for chunk in steps.chunks(256) {
        let sequence = foundation_replay_sequence(chunk, 0)
            .map_err(|e| format!("pilot replay conversion: {e}"))?;
        let mut window = trainer
            .evaluate_replay(&sequence)
            .map_err(|e| format!("pilot trainer replay: {e}"))?;
        replay.candidate_logits.append(&mut window.candidate_logits);
        replay
            .final_activations
            .append(&mut window.final_activations);
        replay
            .final_activity_ema
            .append(&mut window.final_activity_ema);
        replay
            .final_metabolic_load
            .append(&mut window.final_metabolic_load);
    }
    let replay_seconds = started.elapsed().as_secs_f64();
    let mut maximum_logit_error = 0.0_f32;
    let mut maximum_activation_error = 0.0_f32;
    let mut maximum_activity_ema_error = 0.0_f32;
    let mut maximum_metabolic_error = 0.0_f32;
    if [
        replay.candidate_logits.len(),
        replay.final_activations.len(),
        replay.final_activity_ema.len(),
        replay.final_metabolic_load.len(),
    ]
    .into_iter()
    .any(|len| len != steps.len())
    {
        return Err(invalid().into());
    }
    for (i, step) in steps.iter().enumerate() {
        maximum_activation_error = maximum_activation_error.max(compare_replay_values(
            i,
            "activation",
            &replay.final_activations[i],
            &snapshot_activation(&step.after_inference)?,
        )?);
        let observed = &step.behavior.logits;
        if replay.candidate_logits[i].len() != observed.len() {
            return Err(invalid().into());
        }
        let support = step
            .behavior
            .motor_masks
            .iter()
            .fold(step.behavior.representative_mask, |mask, channel| {
                mask | channel
            });
        for (candidate, (actual, expected)) in
            replay.candidate_logits[i].iter().zip(observed).enumerate()
        {
            if !expected.is_finite() {
                if support & (1u32 << candidate) != 0 {
                    return Err("nonfinite production logit is in sampled policy support".into());
                }
                continue;
            } // Masked candidates are not policy support.
            let error = (actual - expected).abs();
            maximum_logit_error = maximum_logit_error.max(error);
            if !actual.is_finite() || error > 1e-4 + 1e-4 * expected.abs() {
                let activation_error = replay.final_activations[i]
                    .iter()
                    .zip(snapshot_activation(&step.after_inference)?)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                return Err(format!("tick {i} candidate {candidate} {:?}: logit mismatch {actual} vs {expected}; max activation error={activation_error}, bank={}, generation={}",
                    step.frame.candidates()[candidate].family, step.before.active_weight_bank, step.before.active_weight_generation).into());
            }
        }
        let homeostasis = snapshot_values(
            &step.after_inference,
            step.after_inference
                .brain_slot
                .word_ranges()
                .homeostasis_words
                .clone(),
        )?;
        let (homeostasis, _) = homeostasis.as_chunks::<2>();
        let ema: Vec<f32> = homeostasis.iter().map(|row| row[0]).collect();
        let metabolic: Vec<f32> = homeostasis.iter().map(|row| row[1]).collect();
        maximum_activity_ema_error = maximum_activity_ema_error.max(compare_replay_values(
            i,
            "activity EMA",
            &replay.final_activity_ema[i],
            &ema,
        )?);
        maximum_metabolic_error = maximum_metabolic_error.max(compare_replay_values(
            i,
            "metabolic load",
            &replay.final_metabolic_load[i],
            &metabolic,
        )?);
    }
    let receipt = FoundationPilotReceipt {
        seed,
        founder_seed_base,
        ticks: steps.len(),
        collection_seconds,
        replay_seconds,
        maximum_logit_error,
        maximum_activation_error,
        maximum_activity_ema_error,
        maximum_metabolic_error,
        source_asset_digest: asset
            .digest()
            .bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
        teacher_mode,
        initial_sampling: Some(initial_sampling),
        consumed_events,
        blocked_actions: steps
            .iter()
            .filter(|step| teacher_step_blocked(step))
            .count(),
        demonstration_replay_records: if teacher_mode { steps.len() } else { 0 },
        food_position,
        initial_food_distance,
        final_food_distance,
        lesson: scenario_lesson,
        lesson_completed,
        evaluation_observation: Some(evaluation_observation),
        vocabulary_token: scenario.vocabulary_token,
        initial_world_signature,
        initial_comparison_identity,
        initial_checkpoint_assessment_identity,
        food_need_initialization: scenario.food_need_initialization.clone(),
        silent_request: scenario.silent_request,
        request_target: scenario.vocabulary_target,
        request_responses,
        semantic_prior: runtime.semantic_prior_metrics().cloned(),
        heard_word_frames,
        teacher_cue_frames,
        teacher_cue_tokens: scenario.teacher_cue_tokens.clone(),
        held_food_setup: scenario.held_food_setup.clone(),
        grab_food_setup: scenario.grab_food_setup.clone(),
        reachable_food_setup: scenario.reachable_food_setup.clone(),
        grab_food_acquisitions,
        food_outcome,
        food_relocation,
        held_food_consumption_events,
        held_food_possession_frames,
        held_food_terminal_death_tick,
        held_food_terminal_biology,
        vocabulary_target_actions,
        literal_word_matches,
        correct_utterances,
        unprompted_correct_utterances,
        speech_opportunities,
        speech_behavior: Some(speech_behavior),
        maze_nodes_reached,
        maze_route_nodes: scenario.demonstration_route.len(),
    };
    alife_storage::write(
        output.join("pilot.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok(receipt)
}

pub(crate) fn teacher_step_consumed(step: &crate::FoundationTrainingStep) -> bool {
    outcome_consumed(step.patch.outcome())
}

pub(crate) fn outcome_consumed(outcome: &alife_core::PostActionOutcome) -> bool {
    outcome.physical.contact == alife_core::PhysicalContactKind::Consumed
        || outcome.joint.as_ref().is_some_and(|joint| {
            joint.channel_outcomes.iter().any(|channel| {
                channel.physical.contact == alife_core::PhysicalContactKind::Consumed
            })
        })
}

fn held_food_action_consumed(
    action: &alife_core::ActionCommand,
    bundle: Option<&alife_core::MotorCommandBundle>,
    outcome: &alife_core::PostActionOutcome,
    target: alife_core::WorldEntityId,
    held_before: bool,
) -> bool {
    held_before
        && selected_eat_consumed(action, bundle, outcome, target)
        && outcome
            .measured_physiology
            .is_some_and(held_food_body_benefit)
}

fn selected_eat_consumed(
    action: &alife_core::ActionCommand,
    bundle: Option<&alife_core::MotorCommandBundle>,
    outcome: &alife_core::PostActionOutcome,
    target: alife_core::WorldEntityId,
) -> bool {
    let consumed = |physical: &alife_core::PhysicalActionOutcome| {
        physical.contact == alife_core::PhysicalContactKind::Consumed
            && physical.target_entity == Some(target)
    };
    if let Some(bundle) = bundle {
        bundle.channels.iter().any(|command| {
            command.channel == alife_core::MotorChannel::Manipulation
                && command.primitive == alife_world::HeadlessActionIds::EAT
                && command.target.and_then(|t| t.entity) == Some(target)
                && outcome.joint.as_ref().is_some_and(|joint| {
                    joint.channel_outcomes.iter().any(|channel| {
                        channel.channel == command.channel && consumed(&channel.physical)
                    })
                })
        })
    } else {
        action.action_id == alife_world::HeadlessActionIds::EAT
            && action.target_entity == Some(target)
            && consumed(&outcome.physical)
    }
}

fn held_food_body_benefit(transition: alife_core::MeasuredPhysiologyTransition) -> bool {
    // A physical consumption receipt alone does not establish nourishment.
    // Use ordinary organism-owned energy/hunger change and reject fresh harm.
    (transition.after.body.energy > transition.before.body.energy
        || transition.after.homeostasis.drives.hunger < transition.before.homeostasis.drives.hunger)
        && transition.after.body.health >= transition.before.body.health
        && transition.after.body.injury <= transition.before.body.injury
        && transition.after.homeostasis.drives.pain <= transition.before.homeostasis.drives.pain
}

/// Any-token exposure used by `teacher_cue_frames`, including noun-only speech.
/// Full command delivery requires ordered tokens from the same Teacher utterance.
pub(crate) fn heard_foundation_teacher_cue(
    frame: &alife_core::PerceptionFrame,
    tokens: &[u16],
) -> bool {
    frame
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|heard| {
            heard.source_kind == alife_core::UtteranceSourceKind::Teacher
                && tokens
                    .iter()
                    .any(|token| u32::from(*token) == heard.token_id)
        })
}

fn teacher_step_targets(
    step: &crate::FoundationTrainingStep,
    target: alife_core::WorldEntityId,
) -> bool {
    step.frame
        .candidates()
        .get(step.behavior.representative_index as usize)
        .is_some_and(|candidate| candidate.target.entity == Some(target))
}

fn teacher_step_blocked(step: &crate::FoundationTrainingStep) -> bool {
    teacher_outcome_blocked(step.patch.outcome())
}

pub(crate) fn teacher_outcome_moved(outcome: &alife_core::PostActionOutcome) -> bool {
    outcome.physical.contact == alife_core::PhysicalContactKind::Moved
        || outcome.joint.as_ref().is_some_and(|joint| {
            joint.channel_outcomes.iter().any(|channel| {
                channel.channel == alife_core::MotorChannel::Locomotion
                    && channel.physical.contact == alife_core::PhysicalContactKind::Moved
            })
        })
}

pub(crate) fn teacher_outcome_blocked(outcome: &alife_core::PostActionOutcome) -> bool {
    outcome.physical.contact == alife_core::PhysicalContactKind::Blocked
        || outcome.joint.as_ref().is_some_and(|joint| {
            joint
                .channel_outcomes
                .iter()
                .any(|channel| channel.physical.contact == alife_core::PhysicalContactKind::Blocked)
        })
}

/// Grounded navigation requires food, an initially visible target that becomes
/// hidden, actual movement, and no blocked action. Callers select the evidence window.
pub(crate) fn grounded_navigation_completed(
    food_consumed: bool,
    observations: impl IntoIterator<Item = (bool, bool, bool)>,
) -> bool {
    let mut observations = observations.into_iter();
    let Some((first_visible, mut blocked, mut moved)) = observations.next() else {
        return false;
    };
    let mut hidden = !first_visible;
    for (visible, was_blocked, did_move) in observations {
        hidden |= !visible;
        blocked |= was_blocked;
        moved |= did_move;
    }
    food_consumed && first_visible && hidden && moved && !blocked
}

fn move_scenario_object(
    world: &mut alife_world::HeadlessWorld,
    entity: alife_core::WorldEntityId,
    position: alife_core::Vec3f,
) -> Result<()> {
    let mut physical = world
        .entity(entity)
        .ok_or("scenario object is missing")?
        .grounded_physical;
    world.editor_move_object(entity, position)?;
    // A scenario placement is static scenery, not an observed moving object.
    physical.velocity = alife_core::Vec3f::ZERO;
    world.set_grounded_physical_properties(entity, physical)?;
    Ok(())
}

pub(crate) fn relocate_unheld_foundation_food(
    world: &mut alife_world::HeadlessWorld,
    target: alife_core::WorldEntityId,
    position: alife_core::Vec3f,
) -> Result<bool> {
    let food = world.entity(target).ok_or("food missing")?;
    if food.consumed || food.carried_by.is_some() || world.player_held_object() == Some(target) {
        return Ok(false);
    }
    move_scenario_object(world, target, position)?;
    Ok(true)
}

#[derive(Debug, Clone)]
pub(crate) struct FoundationScenarioSetup {
    pub(crate) food: alife_core::WorldEntityId,
    pub(crate) food_need_initialization: Option<FoundationFoodNeedInitialization>,
    pub(crate) hazard: alife_core::WorldEntityId,
    pub(crate) waypoint: alife_core::WorldEntityId,
    pub(crate) initial_hazard_distance: Option<f32>,
    pub(crate) closing_gate: Option<(alife_core::WorldEntityId, alife_core::Vec3f)>,
    pub(crate) maze_walls: Vec<(alife_core::WorldEntityId, alife_core::Vec3f)>,
    pub(crate) demonstration_route: Vec<alife_core::Vec3f>,
    pub(crate) vocabulary_token: Option<u16>,
    pub(crate) teacher_cue_tokens: Vec<u16>,
    pub(crate) held_food_setup: Option<FoundationHeldFoodSetup>,
    pub(crate) grab_food_setup: Option<crate::FoundationGrabFoodSetup>,
    pub(crate) reachable_food_setup: Option<crate::FoundationGrabFoodSetup>,
    pub(crate) vocabulary_target: Option<alife_core::WorldEntityId>,
    pub(crate) vocabulary_noun: Option<u16>,
    pub(crate) repeat_vocabulary: bool,
    pub(crate) silent_request: bool,
    pub(crate) fixed_speaker_position: Option<alife_core::Vec3f>,
    pub(crate) training_language_feedback: bool,
    pub(crate) start_tick: u64,
    last_language_praise_tick: std::cell::Cell<Option<u64>>,
    language_praise_count: std::cell::Cell<u8>,
}

/// Exact care identity shared by pilot and cycle accounting, never Grab credit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FoundationCareFoodSubject {
    organism: alife_core::OrganismId,
    target: alife_core::WorldEntityId,
}

impl FoundationScenarioSetup {
    pub(crate) fn care_food_subject(&self) -> Option<FoundationCareFoodSubject> {
        self.held_food_setup
            .as_ref()
            .map(|setup| FoundationCareFoodSubject {
                organism: setup.organism,
                target: setup.target,
            })
            .or_else(|| {
                self.reachable_food_setup
                    .as_ref()
                    .map(|setup| FoundationCareFoodSubject {
                        organism: setup.organism,
                        target: setup.target,
                    })
            })
    }
}

impl FoundationCareFoodSubject {
    pub(crate) fn is_held(self, world: &alife_world::HeadlessWorld) -> bool {
        world
            .entity(self.target)
            .is_some_and(|food| food.carried_by == Some(self.organism) && !food.consumed)
    }

    pub(crate) fn step_consumed(
        self,
        step: &crate::FoundationTrainingStep,
        held_before: bool,
    ) -> bool {
        step.frame.organism_id() == self.organism
            && self.action_consumed(
                &step.patch.decision().selected_action,
                step.patch.selected_bundle(),
                step.patch.outcome(),
                held_before,
            )
    }

    fn action_consumed(
        self,
        action: &alife_core::ActionCommand,
        bundle: Option<&alife_core::MotorCommandBundle>,
        outcome: &alife_core::PostActionOutcome,
        held_before: bool,
    ) -> bool {
        action.organism_id == self.organism
            && outcome.organism_id == self.organism
            && bundle.is_none_or(|bundle| bundle.organism_id == self.organism)
            && held_food_action_consumed(action, bundle, outcome, self.target, held_before)
    }
}

pub(crate) fn close_foundation_navigation_gate(
    runtime: &mut GpuLiveBrainRuntime,
    scenario: &FoundationScenarioSetup,
) -> Result<()> {
    expose_foundation_teacher_cue(runtime.world_mut(), scenario)?;
    if runtime.world().tick().raw() >= 2 {
        for (wall, position) in &scenario.maze_walls {
            if runtime
                .world()
                .entity(*wall)
                .is_some_and(|object| object.position != *position)
            {
                move_scenario_object(runtime.world_mut(), *wall, *position)?;
            }
        }
    }
    if let Some(token) = scenario.vocabulary_token {
        if scenario.training_language_feedback
            && scenario.language_praise_count.get() < 2
            && scenario
                .last_language_praise_tick
                .get()
                .is_none_or(|at| runtime.world().tick().raw().saturating_sub(at) >= 24)
        {
            let (subject, _) = runtime.world().organism_entity_ids()[0];
            let patches = runtime.sealed_patches();
            let expected = patches.last().and_then(|patch| {
                grounded_speech_label(
                    patch.pre_action().perception(),
                    Some(token),
                    scenario.vocabulary_noun,
                    scenario.vocabulary_target,
                    patches.iter().rev().nth(1),
                    patches
                        .iter()
                        .rev()
                        .nth(1)
                        .and_then(|previous| runtime.foundation_activity_evidence(previous)),
                    true,
                )
            });
            let spoken = expected
                .and_then(|label| {
                    label.token.map(|first| {
                        let mut words = vec![first];
                        words.extend(label.continuation.into_iter().take_while(|v| *v != 0));
                        words
                    })
                })
                .is_some_and(|words| {
                    runtime
                        .world()
                        .audible_utterances()
                        .iter()
                        .any(|utterance| {
                            utterance.speaker_id == Some(subject)
                                && utterance.source_kind
                                    == alife_core::UtteranceSourceKind::Creature
                                && utterance.emitted_tick.raw() + 1 >= runtime.world().tick().raw()
                                && utterance
                                    .tokens
                                    .iter()
                                    .map(|word| word.raw())
                                    .eq(words.iter().copied())
                        })
                });
            let acted = runtime.sealed_patches().last().is_some_and(|patch| {
                let expected = match token {
                    1..=5 | 14..=18 => alife_core::CandidateActionFamily::Inspect,
                    6 => alife_core::CandidateActionFamily::Approach,
                    7 => alife_core::CandidateActionFamily::Avoid,
                    8 | 11 => alife_core::CandidateActionFamily::Ingest,
                    9 => alife_core::CandidateActionFamily::Contact,
                    13 => alife_core::CandidateActionFamily::Other,
                    _ => alife_core::CandidateActionFamily::Rest,
                };
                patch.decision().neural_evidence().ok().is_some_and(|e| {
                    e.action_family == expected
                        && patch
                            .pre_action()
                            .perception()
                            .candidates()
                            .get(e.candidate_index as usize)
                            .is_some_and(|c| {
                                (token != 9 || c.action_id == alife_world::HeadlessActionIds::GRAB)
                                    && (token != 13
                                        || c.action_id == alife_world::HeadlessActionIds::PLAY)
                                    && (matches!(token, 10 | 12)
                                        || c.target.entity == scenario.vocabulary_target)
                            })
                }) && completed_language_activity(
                    patch,
                    runtime.foundation_activity_evidence(patch),
                    token,
                    scenario.vocabulary_target,
                ) && (token != 9
                    || scenario
                        .vocabulary_target
                        .and_then(|id| runtime.world().entity(id))
                        .is_some_and(|object| object.carried_by == Some(subject)))
                    && !matches!(
                        patch.outcome().physical.contact,
                        alife_core::PhysicalContactKind::Blocked
                            | alife_core::PhysicalContactKind::Collision
                    )
            });
            if spoken || acted {
                if let Some(source) = runtime
                    .world()
                    .entity_id("nursery-teacher")
                    .and_then(|id| runtime.world().entity(id))
                    .map(|o| o.position)
                {
                    // An ordinary spatial Hand praise stimulus: world reach and
                    // occlusion can reject it. No synthetic reward is written.
                    if runtime.provide_player_care(subject, source, true).is_ok() {
                        scenario
                            .last_language_praise_tick
                            .set(Some(runtime.world().tick().raw()));
                        scenario
                            .language_praise_count
                            .set(scenario.language_praise_count.get() + 1);
                    }
                }
            }
        }
        if !scenario.silent_request
            && (runtime.world().tick().raw() == scenario.start_tick
                || (scenario.repeat_vocabulary
                    && runtime
                        .world()
                        .tick()
                        .raw()
                        .saturating_sub(scenario.start_tick)
                        .is_multiple_of(24)
                    && (!matches!(token, 8 | 11)
                        || scenario
                            .vocabulary_target
                            .and_then(|id| runtime.world().entity(id))
                            .is_some_and(|object| !object.consumed))))
        {
            let (subject, entity) = runtime.world().organism_entity_ids()[0];
            let position = runtime
                .world()
                .entity(entity)
                .ok_or("vocabulary subject missing")?
                .position;
            let target_position = scenario
                .vocabulary_target
                .and_then(|id| runtime.world().entity(id))
                .map_or(position, |o| o.position);
            let mut tokens = vec![alife_core::LanguageTokenId::new(token)?];
            if (5..=9).contains(&token) || token == 13 {
                if let Some(noun) = scenario.vocabulary_noun {
                    tokens.push(alife_core::LanguageTokenId::new(noun)?);
                }
            }
            let dx = target_position.x - position.x;
            let dz = target_position.z - position.z;
            let norm = dx.hypot(dz).max(0.1);
            // Stand beside the object, not on the learner's sightline to it.
            let teacher_position =
                scenario
                    .fixed_speaker_position
                    .unwrap_or(alife_core::Vec3f::new(
                        target_position.x - 2.0 * dz / norm,
                        target_position.y,
                        target_position.z + 2.0 * dx / norm,
                    ));
            alife_school::LanguageNursery::speak_in_world(
                runtime.world_mut(),
                subject,
                teacher_position,
                tokens,
            )?;
        }
    }
    close_foundation_navigation_gate_in_world(runtime.world_mut(), scenario)
}

pub(crate) fn close_foundation_navigation_gate_in_world(
    world: &mut alife_world::HeadlessWorld,
    scenario: &FoundationScenarioSetup,
) -> Result<()> {
    if world.tick().raw() >= 2 {
        if let Some((gate, position)) = scenario.closing_gate {
            if world
                .entity(gate)
                .is_some_and(|object| object.position != position)
            {
                move_scenario_object(world, gate, position)?;
            }
        }
    }
    Ok(())
}

fn configure_care_evaluation_condition(
    scenario: &mut FoundationScenarioSetup,
    lesson: Option<FoundationTeacherLesson>,
    silent: bool,
) {
    scenario.silent_request = silent;
    // Evaluation-only paired requests; the existing Feeding training mix is
    // unchanged. Silence gates emission, not the physical scene or needs.
    if lesson == Some(FoundationTeacherLesson::Feeding) {
        scenario.teacher_cue_tokens = vec![8, 1];
    }
}

pub(crate) fn expose_foundation_teacher_cue(
    world: &mut alife_world::HeadlessWorld,
    scenario: &FoundationScenarioSetup,
) -> Result<()> {
    if scenario.silent_request
        || scenario.teacher_cue_tokens.is_empty()
        || !world
            .tick()
            .raw()
            .saturating_sub(scenario.start_tick)
            .is_multiple_of(24)
        || world.entity(scenario.food).is_none_or(|food| food.consumed)
    {
        return Ok(());
    }
    let (subject, entity) = world.organism_entity_ids()[0];
    world.entity(entity).ok_or("teacher cue subject missing")?;
    let food = world
        .entity(scenario.food)
        .ok_or("teacher cue food missing")?;
    let position = food.position;
    let tokens: &[u16] = if (scenario.held_food_setup.is_some() && food.carried_by != Some(subject))
        || (scenario.grab_food_setup.is_some() && food.carried_by == Some(subject))
    {
        // Name released or acquired food without repeating the satisfied action request.
        &[1]
    } else {
        &scenario.teacher_cue_tokens
    };
    // These are contextual naming/request words for the real food object,
    // not a declaration that the learner has already completed an action.
    alife_school::LanguageNursery::speak_in_world(
        world,
        subject,
        alife_core::Vec3f::new(position.x, position.y, position.z + 2.0),
        tokens
            .iter()
            .copied()
            .map(alife_core::LanguageTokenId::new)
            .collect::<std::result::Result<Vec<_>, _>>()?,
    )?;
    Ok(())
}

fn scenario_random(seed: u64, stream: u64) -> f32 {
    // SplitMix64 keeps adjacent cohort seeds from producing adjacent layouts.
    let mut value = seed.wrapping_add(stream.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((value ^ (value >> 31)) >> 40) as u32 as f32) / 16_777_216.0
}

const HELD_FOOD_POSE_ATTEMPTS: u32 = 32;
const HELD_FOOD_POSITION_RADIUS: f32 = 4.0;

fn sample_foundation_held_food_pose(
    world: &alife_world::HeadlessWorld,
    subject: alife_core::WorldEntityId,
    food: alife_core::WorldEntityId,
    seed: u64,
) -> Result<(alife_core::Vec3f, f32, u32)> {
    let body = world.entity(subject).ok_or("held-food body missing")?;
    let food_radius = world.entity(food).ok_or("held-food target missing")?.radius;
    let terrain = world.terrain().ok_or("held-food terrain missing")?;
    let objects = world.object_snapshots();
    for attempt in 1..=HELD_FOOD_POSE_ATTEMPTS {
        let stream = 1000 + u64::from(attempt) * 3;
        let x = body.position.x
            + HELD_FOOD_POSITION_RADIUS * (2.0 * scenario_random(seed, stream) - 1.0);
        let z = body.position.z
            + HELD_FOOD_POSITION_RADIUS * (2.0 * scenario_random(seed, stream + 1) - 1.0);
        let yaw = std::f32::consts::TAU * scenario_random(seed, stream + 2) - std::f32::consts::PI;
        let Some(y) = terrain.surface().height(x, z) else {
            continue;
        };
        let position = alife_core::Vec3f::new(x, y, z);
        let grip = alife_core::Vec3f::new(x + 0.5 * yaw.cos(), y, z + 0.5 * yaw.sin());
        if !terrain.walkable(x, z) || terrain.resolve_move(position, grip).is_none() {
            continue;
        }
        let clear = objects
            .iter()
            .filter(|object| object.id != subject && object.id != food && !object.consumed)
            .all(|object| {
                (object.position.x - x).hypot(object.position.z - z)
                    > body.radius + object.radius + 0.1
                    && (object.position.x - grip.x).hypot(object.position.z - grip.z)
                        > food_radius + object.radius + 0.1
            });
        if clear {
            return Ok((position, yaw, attempt));
        }
    }
    Err(format!("held-food pose sampling exhausted {HELD_FOOD_POSE_ATTEMPTS} blocked or invalid ground attempts for seed {seed}").into())
}

fn establish_foundation_held_food(
    world: &mut alife_world::HeadlessWorld,
    target: alife_core::WorldEntityId,
    seed: u64,
) -> Result<FoundationHeldFoodSetup> {
    establish_foundation_food(world, target, seed, true)?
        .0
        .ok_or_else(|| "held-food setup did not produce its receipt".into())
}

fn establish_foundation_grab_food(
    world: &mut alife_world::HeadlessWorld,
    target: alife_core::WorldEntityId,
    seed: u64,
) -> Result<crate::FoundationGrabFoodSetup> {
    establish_foundation_food(world, target, seed, false)?
        .1
        .ok_or_else(|| "Grab-only setup did not produce its receipt".into())
}

fn establish_foundation_food(
    world: &mut alife_world::HeadlessWorld,
    target: alife_core::WorldEntityId,
    seed: u64,
    setup_grab: bool,
) -> Result<(
    Option<FoundationHeldFoodSetup>,
    Option<crate::FoundationGrabFoodSetup>,
)> {
    let (organism, entity) = world.organism_entity_ids()[0];
    food_need::advance_healthy_need(world, organism)?;
    let food = world.entity(target).ok_or("held-food target missing")?;
    if food.kind != alife_world::WorldObjectKind::Food
        || food.carried_by.is_some()
        || food.consumed
        || food.nutrition <= 0.0
        || food.hazard_pain != 0.0
    {
        return Err("held-food lesson requires safe unconsumed nutritious food".into());
    }
    let (position, requested_yaw, sampling_attempts) =
        sample_foundation_held_food_pose(world, entity, target, seed)?;
    // Arrangement remains outside learner capture. Facing changes execute
    // ordinary registered body turns and their ordinary physiological cost.
    let mut arranged = world.clone();
    move_scenario_object(&mut arranged, entity, position)?;
    for _ in 0..10 {
        let yaw = arranged
            .entity(entity)
            .ok_or("held-food body missing")?
            .body_yaw;
        let delta = (requested_yaw - yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        if delta.abs() <= 0.0001 {
            break;
        }
        let turn = alife_core::ActionCommand::structured(
            organism,
            if delta >= 0.0 {
                alife_world::HeadlessActionIds::TURN_LEFT
            } else {
                alife_world::HeadlessActionIds::TURN_RIGHT
            },
            alife_core::ActionKind::Look,
            alife_core::ActionTarget::NONE,
            alife_core::Intensity::new((delta.abs() / 20.0_f32.to_radians()).min(1.0))?,
            alife_core::DurationTicks::new(1),
            alife_core::Confidence::new(0.9)?,
            0,
            None,
            None,
            None,
        )?;
        let next = Tick::new(arranged.tick().raw().checked_add(1).ok_or_else(invalid)?);
        let receipt = arranged.apply_registered_command(&turn, entity, next)?;
        arranged.try_advance_tick()?;
        if !receipt.action_result.execution.succeeded {
            return Err("held-food sampled body turn was physically blocked".into());
        }
    }
    let realized_yaw = arranged
        .entity(entity)
        .ok_or("held-food body missing")?
        .body_yaw;
    if (realized_yaw - requested_yaw).abs() > 0.0002 {
        return Err("held-food bounded ordinary turns did not realize sampled facing".into());
    }
    move_scenario_object(
        &mut arranged,
        target,
        alife_core::Vec3f::new(
            position.x + 0.5 * realized_yaw.cos(),
            position.y,
            position.z + 0.5 * realized_yaw.sin(),
        ),
    )?;
    let command = alife_core::ActionCommand::structured(
        organism,
        alife_world::HeadlessActionIds::GRAB,
        alife_core::ActionKind::Hold,
        alife_core::ActionTarget::new(Some(target), None),
        alife_core::Intensity::new(1.0)?,
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(0.9)?,
        0,
        None,
        None,
        None,
    )?;
    if !setup_grab {
        let record = arranged
            .organism_registry()
            .get(organism)
            .ok_or("Grab-only learner missing after arrangement")?;
        let state = record.biochemistry();
        if state.body.sleeping
            || state.body.health < 0.95
            || state.body.injury > 0.01
            || state.homeostasis.drives.pain > 0.01
            || state.body.energy <= 0.2
            || state.body.energy > 0.9
            || state.homeostasis.drives.hunger < 0.12
        {
            return Err(
                "Grab-only ordinary arrangement did not preserve healthy measurable need".into(),
            );
        }
        let body = arranged.entity(entity).ok_or("Grab-only body missing")?;
        let food = arranged.entity(target).ok_or("Grab-only food missing")?;
        if food.carried_by.is_some() || food.consumed {
            return Err("Grab-only setup requires unowned unconsumed food".into());
        }
        let setup = crate::FoundationGrabFoodSetup {
            target,
            organism,
            setup_tick: arranged.tick().raw(),
            initial_energy: state.body.energy,
            initial_hunger: state.homeostasis.drives.hunger,
            initial_health: state.body.health,
            initial_sleeping: state.body.sleeping,
            initial_owner: food.carried_by,
            initial_consumed: food.consumed,
            sampling_seed: seed,
            sampling_attempts,
            realized_body_position: body.position,
            realized_body_yaw: body.body_yaw,
            food_position: food.position,
        };
        *world = arranged;
        return Ok((None, Some(setup)));
    }
    let next = Tick::new(arranged.tick().raw().checked_add(1).ok_or_else(invalid)?);
    let receipt = arranged.apply_registered_command(&command, entity, next)?;
    arranged.try_advance_tick()?;
    if !receipt.action_result.execution.succeeded
        || receipt.action_result.execution.physical.contact
            != alife_core::PhysicalContactKind::Touch
        || arranged
            .entity(target)
            .is_none_or(|food| food.carried_by != Some(organism))
    {
        return Err("held-food legal setup Grab did not establish possession".into());
    }
    let state = arranged
        .organism_registry()
        .get(organism)
        .ok_or("held-food organism missing after setup")?
        .biochemistry();
    if state.body.sleeping
        || state.body.health < 0.95
        || state.body.injury > 0.01
        || state.homeostasis.drives.pain > 0.01
        || state.body.energy <= 0.2
        || state.body.energy > 0.9
        || state.homeostasis.drives.hunger < 0.12
    {
        return Err("held-food ordinary pose setup did not preserve a healthy awake learner with measurable need".into());
    }
    let body = arranged
        .entity(entity)
        .ok_or("held-food body missing after setup")?;
    let grip = arranged
        .entity(target)
        .ok_or("held-food target missing after setup")?
        .position;
    let setup = FoundationHeldFoodSetup {
        target,
        organism,
        setup_tick: arranged.tick().raw(),
        grab_command: command,
        grab_physical: receipt.action_result.execution.physical,
        initial_energy: state.body.energy,
        initial_hunger: state.homeostasis.drives.hunger,
        initial_health: state.body.health,
        initial_sleeping: state.body.sleeping,
        sampling_seed: seed,
        sampling_attempts,
        realized_body_position: Some(body.position),
        realized_body_yaw: Some(body.body_yaw),
        realized_grip_position: Some(grip),
    };
    *world = arranged;
    Ok((Some(setup), None))
}

/// Canonical fixtures start in legacy X/Y coordinates. Production terrain
/// admission already converts them to X/Z and grounds movement. Offline lives
/// must use that same admission path instead of learning to walk into the air.
pub(crate) fn ground_foundation_training_world(
    world: &mut alife_world::HeadlessWorld,
) -> Result<()> {
    if world.terrain().is_none() {
        let terrain = alife_world::WorldTerrain::new(
            alife_world::TerrainData {
                width: 2,
                depth: 2,
                origin_x: -256.0,
                origin_z: -256.0,
                spacing: 512.0,
                heights: vec![0.0; 4],
                obstacles: Vec::new(),
                water_level: None,
            },
            alife_world::LocomotionLimits::default(),
        )?;
        world.enable_terrain_for_new_game(terrain, alife_core::Vec3f::ZERO)?;
    }
    Ok(())
}

pub(crate) fn configure_foundation_scenario_with_food_need(
    world: &mut alife_world::HeadlessWorld,
    seed: u64,
    lesson: Option<FoundationTeacherLesson>,
    food_position: Option<[f32; 2]>,
    precondition_recovery: bool,
    condition: FoundationFoodNeedCondition,
) -> Result<FoundationScenarioSetup> {
    condition.validate_lesson(lesson)?;
    let mut scenario =
        configure_foundation_scenario(world, seed, lesson, food_position, precondition_recovery)?;
    if condition == FoundationFoodNeedCondition::OrdinaryHealthyAgingV1 {
        scenario.food_need_initialization = Some(food_need::initialize(world, condition)?);
        // Relocation and repeated cues measure time from the prepared scene,
        // never from biological setup time.
        scenario.start_tick = world.tick().raw();
    }
    Ok(scenario)
}

pub(crate) fn configure_foundation_scenario(
    world: &mut alife_world::HeadlessWorld,
    seed: u64,
    lesson: Option<FoundationTeacherLesson>,
    food_position: Option<[f32; 2]>,
    precondition_recovery: bool,
) -> Result<FoundationScenarioSetup> {
    ground_foundation_training_world(world)?;
    if food_position.is_some() && lesson != Some(FoundationTeacherLesson::Feeding) {
        return Err("custom food placement is only supported for feeding lessons".into());
    }
    let food = world
        .entity_id("food-01")
        .ok_or("teacher world has no food")?;
    // Separate physical variety from the vocabulary residue; otherwise all
    // demonstrations of the word food would always show the same recipe.
    world.set_food_variety(food, alife_world::FoodVariety::from_seed(seed / 12))?;
    let hazard = world
        .entity_id("hazard-01")
        .ok_or("teacher world has no hazard")?;
    let waypoint = world
        .entity_id("obstacle-02")
        .ok_or("teacher world has no second obstacle")?;
    let organism = world.organism_entity_ids()[0].1;
    let origin = world
        .entity(organism)
        .ok_or("scenario founder is missing")?
        .position;
    for label in ["meadow-ball", "meadow-activity-toy"] {
        if let Some(id) = world.entity_id(label) {
            move_scenario_object(
                world,
                id,
                alife_core::Vec3f::new(origin.x - 80.0, origin.y, origin.z - 80.0),
            )?;
        }
    }
    let mut closing_gate = None;
    let mut maze_walls = Vec::new();
    let mut demonstration_route = Vec::new();
    let mut vocabulary_target = None;
    let mut vocabulary_noun = None;
    let mut vocabulary_token = None;
    match lesson {
        Some(
            FoundationTeacherLesson::EatHeldFood
            | FoundationTeacherLesson::EatReachableFood
            | FoundationTeacherLesson::GrabFood,
        ) => {
            // Keep either first manipulation primitive free of navigation.
            // Eat setup acquires food; Grab setup leaves it unowned within reach.
            for label in ["obstacle-01", "obstacle-02", "hazard-01", "food-02"] {
                if let Some(entity) = world.entity_id(label) {
                    move_scenario_object(
                        world,
                        entity,
                        alife_core::Vec3f::new(origin.x - 30.0, origin.y, origin.z + 20.0),
                    )?;
                }
            }
        }
        Some(
            FoundationTeacherLesson::Feeding
            | FoundationTeacherLesson::VisionSearch
            | FoundationTeacherLesson::RelocatedFood,
        ) => {
            let angle = std::f32::consts::TAU * scenario_random(seed, 0);
            let distance = 2.2 + 1.4 * scenario_random(seed, 1);
            let [x, z] = food_position.unwrap_or([
                origin.x + distance * angle.cos(),
                origin.z + distance * angle.sin(),
            ]);
            move_scenario_object(world, food, alife_core::Vec3f::new(x, 0.0, z))?;
            if lesson == Some(FoundationTeacherLesson::RelocatedFood) {
                // Isolate following the relocated food from hazards and routing.
                for label in ["obstacle-01", "obstacle-02", "hazard-01", "food-02"] {
                    if let Some(entity) = world.entity_id(label) {
                        move_scenario_object(
                            world,
                            entity,
                            alife_core::Vec3f::new(origin.x - 30.0, origin.y, origin.z + 20.0),
                        )?;
                    }
                }
            }
        }
        Some(FoundationTeacherLesson::HazardAvoidance) => {
            // Once the hazard is out of the sensed danger range, the same
            // teacher must resume care instead of learning to idle forever.
            move_scenario_object(
                world,
                food,
                alife_core::Vec3f::new(
                    origin.x - 5.0 - scenario_random(seed, 2),
                    0.0,
                    origin.z + 1.4 * (scenario_random(seed, 3) - 0.5),
                ),
            )?;
            move_scenario_object(
                world,
                hazard,
                alife_core::Vec3f::new(5.0, 0.0, (seed % 3) as f32 - 1.0),
            )?;
        }
        Some(FoundationTeacherLesson::ObstacleNavigation) => {
            let angle = (scenario_random(seed, 4) - 0.5) * 2.6;
            let forward = [angle.cos(), angle.sin()];
            let lateral = [-forward[1], forward[0]];
            let side = if seed & 2 == 0 { -1.0 } else { 1.0 };
            let food_distance = 6.2 + 0.7 * scenario_random(seed, 5);
            let food_lateral = scenario_random(seed, 6) - 0.5;
            let blocker_distance = 4.0 + 0.2 * scenario_random(seed, 7);
            let position = |ahead: f32, across: f32| {
                alife_core::Vec3f::new(
                    origin.x + ahead * forward[0] + across * lateral[0],
                    0.0,
                    origin.z + ahead * forward[1] + across * lateral[1],
                )
            };
            let blocker = world
                .entity_id("obstacle-01")
                .ok_or("teacher world has no first obstacle")?;
            move_scenario_object(world, food, position(food_distance, food_lateral))?;
            move_scenario_object(world, blocker, position(blocker_distance, side * 7.0))?;
            closing_gate = Some((
                blocker,
                position(
                    blocker_distance,
                    food_lateral * blocker_distance / food_distance,
                ),
            ));
            move_scenario_object(world, waypoint, position(0.0, side * 6.4))?;
            // This lesson isolates routing; the hazard belongs to its own lesson.
            move_scenario_object(world, hazard, position(-8.0, 7.0))?;
        }
        Some(FoundationTeacherLesson::Recovery) => {
            move_scenario_object(
                world,
                food,
                alife_core::Vec3f::new(
                    origin.x + 1.5 + scenario_random(seed, 8),
                    0.0,
                    origin.z + 2.0 * (scenario_random(seed, 9) - 0.5),
                ),
            )?;
        }
        Some(FoundationTeacherLesson::MazeNavigation) => {
            for label in ["obstacle-01", "obstacle-02", "hazard-01"] {
                if let Some(entity) = world.entity_id(label) {
                    move_scenario_object(
                        world,
                        entity,
                        alife_core::Vec3f::new(origin.x - 30.0, origin.y, origin.z + 20.0),
                    )?;
                }
            }
            let layout = maze::configure(world, seed, origin, food)?;
            maze_walls = layout.walls;
            demonstration_route = layout.demonstration_route;
        }
        Some(
            FoundationTeacherLesson::VocabularyReception
            | FoundationTeacherLesson::VocabularyProduction,
        ) => {
            let words = alife_core::FOUNDATION_LESSON_VOCABULARY;
            vocabulary_token = Some(words[(seed % words.len() as u64) as usize]);
            if let Some(word @ 15..=17) = vocabulary_token {
                world.set_food_variety(
                    food,
                    alife_world::FoodVariety::from_seed(u64::from(word - 15)),
                )?;
            }
            move_scenario_object(
                world,
                food,
                alife_core::Vec3f::new(origin.x + 1.5, origin.y, origin.z),
            )?;
            // `get` must select the movable example. Noun lessons alternate
            // physical toy uses across seeds rather than equating toy with a ball.
            let movable = matches!(vocabulary_token, Some(9 | 14))
                || (vocabulary_token != Some(18) && (seed / 18).is_multiple_of(2));
            let toy = world.spawn_toy(
                "vocabulary-toy",
                alife_core::Vec3f::new(origin.x + 1.5, origin.y, origin.z + 2.0),
                movable,
            )?;
            let creature = world.spawn_social_agent(
                "vocabulary-creature",
                alife_core::OrganismId(
                    world
                        .organism_entity_ids()
                        .iter()
                        .map(|(id, _)| id.raw())
                        .max()
                        .unwrap_or(0)
                        + 1,
                ),
                alife_core::Vec3f::new(origin.x + 3.0, origin.y, origin.z - 2.0),
                0.75,
            )?;
            move_scenario_object(
                world,
                waypoint,
                alife_core::Vec3f::new(origin.x + 3.0, origin.y, origin.z + 3.0),
            )?;
            if let Some(entity) = world.entity_id("obstacle-01") {
                move_scenario_object(
                    world,
                    entity,
                    alife_core::Vec3f::new(origin.x - 30.0, origin.y, origin.z + 20.0),
                )?;
            }
            move_scenario_object(
                world,
                hazard,
                alife_core::Vec3f::new(origin.x - 30.0, origin.y, origin.z - 20.0),
            )?;
            let targets = [food, toy, creature, waypoint];
            for (i, entity) in targets.iter().enumerate() {
                let angle = (-75.0
                    + 50.0 * ((i + ((seed / 10) % 4) as usize) % 4) as f32
                    + (scenario_random(seed, 19) - 0.5) * 40.0)
                    .to_radians();
                move_scenario_object(
                    world,
                    *entity,
                    alife_core::Vec3f::new(
                        origin.x + 3.0 * angle.cos(),
                        origin.y,
                        origin.z + 3.0 * angle.sin(),
                    ),
                )?;
            }
            // Category and subtype words must survive a physical same-category choice.
            let food_position = world
                .entity(food)
                .ok_or("vocabulary food missing")?
                .position;
            let food_bearing = (food_position.z - origin.z).atan2(food_position.x - origin.x)
                + 25.0_f32.to_radians();
            if let Some(other_food) = world.entity_id("food-02") {
                let variety = match vocabulary_token {
                    Some(word @ 15..=17) => u64::from(word - 15),
                    _ => seed / 12,
                };
                world.set_food_variety(
                    other_food,
                    alife_world::FoodVariety::from_seed(variety + 1),
                )?;
                move_scenario_object(
                    world,
                    other_food,
                    alife_core::Vec3f::new(
                        origin.x + 3.8 * food_bearing.cos(),
                        origin.y,
                        origin.z + 3.8 * food_bearing.sin(),
                    ),
                )?;
            }
            let toy_position = world.entity(toy).ok_or("vocabulary toy missing")?.position;
            let toy_bearing = (toy_position.z - origin.z).atan2(toy_position.x - origin.x)
                - 25.0_f32.to_radians();
            world.spawn_toy(
                "vocabulary-other-toy",
                alife_core::Vec3f::new(
                    origin.x + 3.8 * toy_bearing.cos(),
                    origin.y,
                    origin.z + 3.8 * toy_bearing.sin(),
                ),
                !movable,
            )?;
            let noun = match vocabulary_token {
                Some(n @ 1..=4) => n,
                Some(9 | 13 | 14 | 18) => 2,
                Some(5..=7) => 1 + ((seed / 10) % 4) as u16,
                _ => 1,
            };
            vocabulary_noun = Some(match noun {
                1 => 15 + ((seed / 12) % 3) as u16,
                2 => {
                    if matches!(vocabulary_token, Some(9 | 14))
                        || (vocabulary_token != Some(18) && (seed / 18).is_multiple_of(2))
                    {
                        14
                    } else {
                        18
                    }
                }
                _ => noun,
            });
            vocabulary_target = Some(targets[noun as usize - 1]);
            if vocabulary_token == Some(7) {
                // Retreat must start from an actionable visible referent. The
                // terrain profile exposes only three objects to the motor
                // candidate window; four equally distant examples can hide
                // the named object there even while it is in forward sight.
                // Keep distractors, but make this initial referent nearer.
                let target = targets[noun as usize - 1];
                let position = world
                    .entity(target)
                    .ok_or("retreat target missing")?
                    .position;
                let scale = (2.5 + scenario_random(seed, 23) * 0.2) / 3.0;
                move_scenario_object(
                    world,
                    target,
                    alife_core::Vec3f::new(
                        origin.x + (position.x - origin.x) * scale,
                        position.y,
                        origin.z + (position.z - origin.z) * scale,
                    ),
                )?;
            }
        }
        None => {}
    }
    if precondition_recovery
        && (lesson == Some(FoundationTeacherLesson::Recovery) || vocabulary_token == Some(12))
    {
        let organism = world.organism_entity_ids()[0].0;
        let required_fatigue = 0.12 + (seed % 4) as f32 * 0.025;
        // The inherited waking emitter releases at most 0.00007 per tick,
        // before developmental expression and decay. Even its maximum rate
        // cannot reach the upper 0.195 lesson target within 2,400 ticks.
        // Allow ordinary biology to reach the target; never inject tiredness.
        for _ in 0..7_200 {
            let fatigue = world
                .organism_registry()
                .get(organism)
                .ok_or("recovery organism is missing")?
                .biochemistry()
                .homeostasis
                .drives
                .fatigue;
            if fatigue >= required_fatigue {
                break;
            }
            world.try_advance_tick()?;
        }
        let fatigue = world
            .organism_registry()
            .get(organism)
            .ok_or("recovery organism is missing")?
            .biochemistry()
            .homeostasis
            .drives
            .fatigue;
        if fatigue < required_fatigue {
            return Err(format!(
                "ordinary world aging produced fatigue {fatigue:.6}, below lesson target {required_fatigue:.6} after 7200 ticks"
            )
            .into());
        }
    }
    if precondition_recovery && vocabulary_token == Some(11) {
        let organism = world.organism_entity_ids()[0].0;
        for _ in 0..2400 {
            let need = world
                .organism_registry()
                .get(organism)
                .ok_or("hunger organism missing")?
                .biochemistry()
                .homeostasis
                .drives
                .hunger;
            if need >= 0.12 {
                break;
            }
            world.try_advance_tick()?;
        }
        if world
            .organism_registry()
            .get(organism)
            .ok_or("hunger organism missing")?
            .biochemistry()
            .homeostasis
            .drives
            .hunger
            < 0.12
        {
            return Err("ordinary biology did not produce a measurable hunger need".into());
        }
    }
    let initial_hazard_distance = if lesson == Some(FoundationTeacherLesson::HazardAvoidance) {
        let organism = world.organism_entity_ids()[0].1;
        let subject = world
            .entity(organism)
            .ok_or("evaluation organism is missing")?
            .position;
        let hazard_position = world
            .entity(hazard)
            .ok_or("evaluation hazard is missing")?
            .position;
        Some(
            ((subject.x - hazard_position.x).powi(2) + (subject.z - hazard_position.z).powi(2))
                .sqrt(),
        )
    } else {
        None
    };
    let held_food_setup = if lesson == Some(FoundationTeacherLesson::EatHeldFood) {
        Some(establish_foundation_held_food(world, food, seed)?)
    } else {
        None
    };
    let grab_food_setup = if lesson == Some(FoundationTeacherLesson::GrabFood) {
        Some(establish_foundation_grab_food(world, food, seed)?)
    } else {
        None
    };
    let reachable_food_setup = if lesson == Some(FoundationTeacherLesson::EatReachableFood) {
        Some(establish_foundation_grab_food(world, food, seed)?)
    } else {
        None
    };
    let teacher_cue_tokens = if grab_food_setup.is_some() {
        vec![9, 1] // Contextual request: "get food", through spatial hearing.
    } else if held_food_setup.is_some() || reachable_food_setup.is_some() {
        vec![8, 1] // Contextual request: "eat food", through spatial hearing.
    } else {
        Vec::new()
    };
    let food_need_initialization = if matches!(
        lesson,
        Some(FoundationTeacherLesson::Feeding | FoundationTeacherLesson::RelocatedFood)
    ) {
        Some(food_need::initialize(
            world,
            FoundationFoodNeedCondition::NewbornV1,
        )?)
    } else {
        None
    };
    Ok(FoundationScenarioSetup {
        food,
        food_need_initialization,
        hazard,
        waypoint,
        initial_hazard_distance,
        closing_gate,
        maze_walls,
        demonstration_route,
        vocabulary_token,
        teacher_cue_tokens,
        held_food_setup,
        grab_food_setup,
        reachable_food_setup,
        vocabulary_target,
        vocabulary_noun,
        repeat_vocabulary: true,
        silent_request: false,
        fixed_speaker_position: None,
        training_language_feedback: !matches!(
            lesson,
            Some(
                FoundationTeacherLesson::EatHeldFood
                    | FoundationTeacherLesson::EatReachableFood
                    | FoundationTeacherLesson::GrabFood
            )
        ),
        start_tick: world.tick().raw(),
        last_language_praise_tick: std::cell::Cell::new(None),
        language_praise_count: std::cell::Cell::new(0),
    })
}

fn held_food_learner_distance(
    world: &alife_world::HeadlessWorld,
    food: alife_core::WorldEntityId,
    learner: alife_core::OrganismId,
) -> Option<f32> {
    // A remaining teacher or peer is never a substitute for the learner.
    // Retired body positions are not guessed from a former carried object.
    let record = world.organism_registry().get(learner)?;
    if !record.lifecycle().is_alive() {
        return None;
    }
    let body = world.entity(record.world_entity_id())?;
    if body.organism_id != Some(learner) {
        return None;
    }
    let food = world.entity(food)?.position;
    let position = body.position;
    Some(
        ((food.x - position.x).powi(2)
            + (food.y - position.y).powi(2)
            + (food.z - position.z).powi(2))
        .sqrt(),
    )
}

fn teacher_food_distance(runtime: &GpuLiveBrainRuntime) -> Result<f32> {
    let world = runtime.world();
    let food = world
        .entity_id("food-01")
        .ok_or("teacher world has no food")?;
    let organism = world
        .organism_entity_ids()
        .into_iter()
        .next()
        .ok_or("teacher world has no organism")?
        .1;
    let food = world
        .entity(food)
        .ok_or("teacher food is missing")?
        .position;
    let organism = world
        .entity(organism)
        .ok_or("teacher organism is missing")?
        .position;
    Ok(((food.x - organism.x).powi(2)
        + (food.y - organism.y).powi(2)
        + (food.z - organism.z).powi(2))
    .sqrt())
}

fn compare_replay_values(
    tick: usize,
    label: &str,
    actual: &[f32],
    expected: &[f32],
) -> Result<f32> {
    if actual.len() != expected.len() {
        return Err(invalid().into());
    }
    let mut maximum = 0.0f32;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        if !actual.is_finite() || !expected.is_finite() || error > 1.0e-4 + 1.0e-4 * expected.abs()
        {
            return Err(
                format!("tick {tick}: {label}[{index}] mismatch {actual} vs {expected}").into(),
            );
        }
        maximum = maximum.max(error);
    }
    Ok(maximum)
}

/// Verify exact GPU rollout/replay agreement at a new waking segment, including structural growth.
/// This is deliberately run once per sleep boundary, not on every collection tick.
pub fn verify_foundation_replay_step(
    trainer: &mut FoundationTrainer,
    step: &FoundationTrainingStep,
) -> Result<()> {
    let sequence = foundation_replay_sequence(std::slice::from_ref(step), 0)?;
    let replay = trainer.evaluate_replay(&sequence)?;
    compare_replay_values(
        0,
        "activation",
        &replay.final_activations[0],
        &snapshot_activation(&step.after_inference)?,
    )?;
    let observed = &step.behavior.logits;
    let support = step
        .behavior
        .motor_masks
        .iter()
        .fold(step.behavior.representative_mask, |mask, channel| {
            mask | channel
        });
    if replay.candidate_logits[0].len() != observed.len() {
        return Err(invalid().into());
    }
    for (candidate, (actual, expected)) in
        replay.candidate_logits[0].iter().zip(observed).enumerate()
    {
        if !expected.is_finite() {
            if support & (1u32 << candidate) != 0 {
                return Err("nonfinite production logit is in sampled policy support".into());
            }
            continue;
        }
        compare_replay_values(0, "candidate logit", &[*actual], &[*expected])?;
    }
    let homeostasis = snapshot_values(
        &step.after_inference,
        step.after_inference
            .brain_slot
            .word_ranges()
            .homeostasis_words
            .clone(),
    )?;
    let (homeostasis, _) = homeostasis.as_chunks::<2>();
    let ema: Vec<f32> = homeostasis.iter().map(|row| row[0]).collect();
    let metabolic: Vec<f32> = homeostasis.iter().map(|row| row[1]).collect();
    compare_replay_values(0, "activity EMA", &replay.final_activity_ema[0], &ema)?;
    compare_replay_values(
        0,
        "metabolic load",
        &replay.final_metabolic_load[0],
        &metabolic,
    )?;
    Ok(())
}

pub const FOUNDATION_REPLAY_HOST_LIMIT_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const FOUNDATION_REPLAY_DISK_LIMIT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const FOUNDATION_REPLAY_RECORD_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
// Schema 2 always encodes candidate innate_bias, including zero. Schema 1's
// omitted positional fields cannot be recovered without guessing recorded data.
const FOUNDATION_REPLAY_SCHEMA: u32 = 2;

fn deserialize_replay_schema<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<u32, D::Error> {
    let schema = <u32 as serde::Deserialize>::deserialize(deserializer)?;
    if schema != FOUNDATION_REPLAY_SCHEMA {
        return Err(serde::de::Error::custom(format!(
            "unsupported compact replay schema {schema}; expected {FOUNDATION_REPLAY_SCHEMA}; regenerate the recorded corpus"
        )));
    }
    Ok(schema)
}

/// Recorded provenance, not authentication. The caller obtains the checkpoint
/// digest from the actual frozen actor, and keeps that actor pinned for the life.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationReplaySource {
    pub source_revision: String,
    pub policy_version: u64,
    pub actor_checkpoint_digest: alife_core::Blake3Digest,
    pub foundation_asset_digest: alife_core::Blake3Digest,
    pub phenotype_hash: alife_core::PhenotypeHash,
    pub compiler_inputs_digest: [u64; 4],
}

pub(crate) fn foundation_replay_source(
    phenotype: &alife_core::BrainPhenotype,
    asset: &FoundationWeightAsset,
    policy_version: u64,
    actor_checkpoint: &[u8],
) -> Result<FoundationReplaySource> {
    static CACHED_SOURCE_REVISION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let source_revision = if let Some(cached) = CACHED_SOURCE_REVISION.get() {
        cached.clone()
    } else {
        // Launch from the qualified checkout; a downloaded binary's build-host path
        // may not exist on this computer.
        let revision = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()?;
        if !revision.status.success() {
            return Err("could not identify training source revision".into());
        }
        let parsed = String::from_utf8(revision.stdout)?.trim().to_owned();
        if parsed.is_empty() {
            return Err("could not identify training source revision".into());
        }
        let _ = CACHED_SOURCE_REVISION.set(parsed.clone());
        parsed
    };
    Ok(FoundationReplaySource {
        source_revision,
        policy_version,
        actor_checkpoint_digest: alife_core::Blake3Digest::from_bytes(
            *blake3::hash(actor_checkpoint).as_bytes(),
        ),
        foundation_asset_digest: asset.digest(),
        phenotype_hash: phenotype.phenotype_hash(),
        compiler_inputs_digest: phenotype.compiler_inputs_digest(),
    })
}

/// Resident-process ceiling, not merely a cap on the serialized record. The
/// runner can use check_additional before requesting its next GPU capture too.
#[derive(Debug, Clone, Copy)]
pub struct FoundationReplayBudget {
    pub host_limit_bytes: u64,
}
impl Default for FoundationReplayBudget {
    fn default() -> Self {
        Self {
            host_limit_bytes: FOUNDATION_REPLAY_HOST_LIMIT_BYTES,
        }
    }
}
impl FoundationReplayBudget {
    pub fn check_additional(self, bytes: u64) -> Result<()> {
        if self.host_limit_bytes == 0 || self.host_limit_bytes > FOUNDATION_REPLAY_HOST_LIMIT_BYTES
        {
            return Err("replay host limit must be positive and at most 8 GiB".into());
        }
        let allocated = replay_process_bytes()?;
        if allocated
            .checked_add(bytes)
            .and_then(|n| n.checked_add(64 * 1024 * 1024))
            .is_none_or(|n| n > self.host_limit_bytes)
        {
            return Err(
                "replay allocation would exceed the host memory ceiling; shorten the replay window"
                    .into(),
            );
        }
        Ok(())
    }
}

#[cfg(windows)]
fn replay_process_bytes() -> Result<u64> {
    use windows_sys::Win32::System::{
        ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    // SAFETY: zero initializes a plain Windows ABI output record; its cb is set
    // before the API receives a valid writable pointer to that exact record.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: process pseudo-handle and record pointer remain valid for this call.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(counters.WorkingSetSize.max(counters.PagefileUsage) as u64)
}
#[cfg(not(windows))]
fn replay_process_bytes() -> Result<u64> {
    Err("bounded production replay currently requires the Windows process-memory query".into())
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ReplayContinuity {
    organism_id: u64,
    slot: u32,
    slot_generation: u32,
    dispatch_generation: u64,
    activation_side: u8,
    weight_generation: u64,
    weight_bank: u8,
    recurrent_digest: [u8; 32],
    weight_digest: [u8; 32],
    dendrites_digest: [u8; 32],
}
fn dendritic_branches_digest(branches: &alife_core::DendriticBranchSet) -> Result<[u8; 32]> {
    thread_local! {
        static LAST_DENDRITES: std::cell::RefCell<Option<(alife_core::DendriticBranchSet, [u8; 32])>> =
            const { std::cell::RefCell::new(None) };
    }
    if let Some(cached) = LAST_DENDRITES.with(|slot| {
        slot.borrow().as_ref().and_then(|(prev, digest)| {
            dendritic_branches_exact_eq(prev, branches).then_some(*digest)
        })
    }) {
        return Ok(cached);
    }
    let mut hasher = blake3::Hasher::new();
    serde_json::to_writer(&mut hasher, branches)?;
    let digest = *hasher.finalize().as_bytes();
    LAST_DENDRITES.with(|slot| {
        *slot.borrow_mut() = Some((branches.clone(), digest));
    });
    Ok(digest)
}

fn dendritic_branches_exact_eq(
    a: &alife_core::DendriticBranchSet,
    b: &alife_core::DendriticBranchSet,
) -> bool {
    a.branches().len() == b.branches().len()
        && a.branches().iter().zip(b.branches()).all(|(a, b)| {
            a.target == b.target
                && a.threshold.to_bits() == b.threshold.to_bits()
                && a.output_gain.to_bits() == b.output_gain.to_bits()
                && a.inputs.len() == b.inputs.len()
                && a.inputs
                    .iter()
                    .zip(&b.inputs)
                    .all(|(a, b)| a.source == b.source && a.weight.to_bits() == b.weight.to_bits())
        })
}

fn hash_replay_words_le(hasher: &mut blake3::Hasher, words: &[u32]) {
    #[cfg(target_endian = "little")]
    hasher.update(bytemuck::cast_slice(words));
    #[cfg(not(target_endian = "little"))]
    for word in words {
        hasher.update(&word.to_le_bytes());
    }
}

impl ReplayContinuity {
    fn capture_recurrent_digest(snapshot: &GpuTrainingStateSnapshot) -> Result<[u8; 32]> {
        let mut recurrent = blake3::Hasher::new();
        for range in [
            activation_range(snapshot)?,
            snapshot.brain_slot.word_ranges().homeostasis_words.clone(),
        ] {
            let words = snapshot_words(snapshot, range)?;
            hash_replay_words_le(&mut recurrent, words);
        }
        Ok(*recurrent.finalize().as_bytes())
    }

    fn capture(snapshot: &GpuTrainingStateSnapshot) -> Result<Self> {
        let recurrent_digest = Self::capture_recurrent_digest(snapshot)?;
        let mut weights = blake3::Hasher::new();
        let (lifetime, fast) = active_weight_ranges(snapshot)?;
        for range in [lifetime, fast] {
            let words = snapshot_words(snapshot, range)?;
            hash_replay_words_le(&mut weights, words);
        }
        Ok(Self {
            organism_id: snapshot.handle.organism_id().raw(),
            slot: snapshot.handle.slot(),
            slot_generation: snapshot.handle.generation(),
            dispatch_generation: snapshot.logical_dispatch_generation,
            activation_side: snapshot.active_activation_side,
            weight_generation: snapshot.active_weight_generation,
            weight_bank: snapshot.active_weight_bank,
            recurrent_digest,
            weight_digest: *weights.finalize().as_bytes(),
            dendrites_digest: dendritic_branches_digest(&snapshot.v11.dendritic_branches)?,
        })
    }

    fn capture_step_pair(
        before_snapshot: &GpuTrainingStateSnapshot,
        after_snapshot: &GpuTrainingStateSnapshot,
    ) -> Result<(Self, Self)> {
        let before = Self::capture(before_snapshot)?;
        let (bl, bf) = active_weight_ranges(before_snapshot)?;
        let (al, af) = active_weight_ranges(after_snapshot)?;
        let same_weights = snapshot_words(before_snapshot, bl)?
            == snapshot_words(after_snapshot, al)?
            && snapshot_words(before_snapshot, bf)? == snapshot_words(after_snapshot, af)?;
        if same_weights
            && dendritic_branches_exact_eq(
                &before_snapshot.v11.dendritic_branches,
                &after_snapshot.v11.dendritic_branches,
            )
        {
            let after = Self {
                organism_id: after_snapshot.handle.organism_id().raw(),
                slot: after_snapshot.handle.slot(),
                slot_generation: after_snapshot.handle.generation(),
                dispatch_generation: after_snapshot.logical_dispatch_generation,
                activation_side: after_snapshot.active_activation_side,
                weight_generation: after_snapshot.active_weight_generation,
                weight_bank: after_snapshot.active_weight_bank,
                recurrent_digest: Self::capture_recurrent_digest(after_snapshot)?,
                weight_digest: before.weight_digest,
                dendrites_digest: before.dendrites_digest,
            };
            Ok((before, after))
        } else {
            Ok((before, Self::capture(after_snapshot)?))
        }
    }
    fn validate_next(&self, next: &Self) -> Result<()> {
        if self.organism_id != next.organism_id
            || self.slot != next.slot
            || self.slot_generation != next.slot_generation
            || self.dispatch_generation != next.dispatch_generation
            || self.activation_side != next.activation_side
            || self.recurrent_digest != next.recurrent_digest
            || self.dendrites_digest != next.dendrites_digest
            || next.weight_generation < self.weight_generation
            || (next.weight_generation == self.weight_generation
                && (next.weight_bank != self.weight_bank
                    || next.weight_digest != self.weight_digest))
        {
            return Err(
                "replay discontinuity: start an explicit segment after sleep/reset/state change"
                    .into(),
            );
        }
        Ok(())
    }
}

/// A compact disk record contains replay inputs and the original sealed world
/// outcome. It contains no full mutable GPU allocation or second world state.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationReplayRecord {
    #[serde(deserialize_with = "deserialize_replay_schema")]
    schema: u32,
    pub source: FoundationReplaySource,
    pub record_index: u64,
    pub segment: u64,
    pub tick: u64,
    pub organism_id: u64,
    pub sequence: TrainingSequence,
    pub behavior: alife_gpu_backend::GpuTrainingRolloutReceipt,
    #[serde(with = "replay_patch_json")]
    pub patch: alife_core::ExperiencePatch,
    before: ReplayContinuity,
    after: ReplayContinuity,
}

// ExperiencePatch contains an untagged legacy variant. Preserve its validated
// JSON wire inside the compact binary envelope instead of changing that type.
mod replay_patch_json {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        patch: &alife_core::ExperiencePatch,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let bytes = serde_json::to_vec(patch).map_err(serde::ser::Error::custom)?;
        bytes.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<alife_core::ExperiencePatch, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        serde_json::from_slice(&bytes).map_err(serde::de::Error::custom)
    }
}

/// Keep these small references in the life manifest, not full GPU captures.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationReplayRecordRef {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cohort: Option<FoundationCohortReplayLocation>,
    pub record_index: u64,
    pub segment: u64,
    pub tick: u64,
    pub encoded_bytes: u64,
    pub digest: [u8; 32],
}
impl FoundationReplayRecordRef {
    pub fn file_name(&self) -> String {
        format!("replay-{:012}.bin.zst", self.record_index)
    }
}

/// Streaming writer retains only the compiled topology and one compact boundary
/// fingerprint. Drop each FoundationTrainingStep after append returns.
pub struct FoundationReplayWriter {
    directory: std::path::PathBuf,
    source: FoundationReplaySource,
    phenotype: alife_core::BrainPhenotype,
    verified_phenotype_arc: Option<std::sync::Arc<alife_core::BrainPhenotype>>,
    upload: alife_gpu_backend::closed_loop_buffers::GpuPhenotypeUpload,
    recurrent_synapse_count: usize,
    max_non_speech_decoder_lane: Option<usize>,
    budget: FoundationReplayBudget,
    next_index: u64,
    written_bytes: u64,
    segment: u64,
    previous: Option<(u64, ReplayContinuity, alife_gpu_backend::GpuBrainSlot)>,
}
impl FoundationReplayWriter {
    pub fn new(
        directory: &Path,
        source: FoundationReplaySource,
        phenotype: alife_core::BrainPhenotype,
        asset: &FoundationWeightAsset,
        budget: FoundationReplayBudget,
    ) -> Result<Self> {
        asset.validate_against(&phenotype)?;
        if source.source_revision.is_empty()
            || source.source_revision.len() > 128
            || source.foundation_asset_digest != asset.digest()
            || source.phenotype_hash != phenotype.phenotype_hash()
            || source.compiler_inputs_digest != phenotype.compiler_inputs_digest()
            || phenotype
                .synapses()
                .iter()
                .zip(asset.weights())
                .any(|(s, w)| s.genetic_weight().to_bits() != w.to_bits())
        {
            return Err("replay source is not the exact frozen actor phenotype".into());
        }
        budget.check_additional((phenotype.synapses().len() as u64).saturating_mul(256))?;
        std::fs::create_dir_all(directory)?;
        if std::fs::read_dir(directory)?.next().is_some() {
            return Err("replay writer requires a new empty life directory; existing records are never overwritten".into());
        }
        let upload =
            alife_gpu_backend::closed_loop_buffers::GpuPhenotypeUpload::try_from(&phenotype)?;
        let recurrent_synapse_count = recurrent_synapse_count(&phenotype);
        let max_non_speech_decoder_lane = max_non_speech_decoder_lane(&phenotype);
        Ok(Self {
            directory: directory.to_path_buf(),
            source,
            phenotype,
            verified_phenotype_arc: None,
            upload,
            recurrent_synapse_count,
            max_non_speech_decoder_lane,
            budget,
            next_index: 0,
            written_bytes: 0,
            segment: 0,
            previous: None,
        })
    }

    /// A real sleep/reset/gap ends recurrent continuity. This does not terminate
    /// the biological life or GAE; the runner records its actual outcome separately.
    pub fn start_segment(&mut self) -> Result<()> {
        self.segment = self.segment.checked_add(1).ok_or_else(invalid)?;
        self.previous = None;
        Ok(())
    }

    pub fn append(&mut self, step: &FoundationTrainingStep) -> Result<FoundationReplayRecordRef> {
        let directory = self.directory.clone();
        self.append_with(step, |record| write_replay_record(&directory, record))
    }

    pub(crate) fn append_cohort(
        &mut self,
        step: &FoundationTrainingStep,
        cohort: &mut cohort_replay::CohortReplayWriter,
    ) -> Result<FoundationReplayRecordRef> {
        let result = self.append_with(step, |record| cohort.append(record));
        if result.is_err() {
            cohort.poison();
        }
        result
    }

    fn append_with(
        &mut self,
        step: &FoundationTrainingStep,
        write: impl FnOnce(&FoundationReplayRecord) -> Result<FoundationReplayRecordRef>,
    ) -> Result<FoundationReplayRecordRef> {
        let before_matches = self
            .verified_phenotype_arc
            .as_ref()
            .is_some_and(|arc| std::sync::Arc::ptr_eq(arc, &step.before.phenotype))
            || step.before.phenotype.as_ref() == &self.phenotype;
        let after_matches = (before_matches
            && std::sync::Arc::ptr_eq(&step.after_inference.phenotype, &step.before.phenotype))
            || step.after_inference.phenotype.as_ref() == &self.phenotype;
        if !before_matches || !after_matches {
            return Err("frozen genetic actor changed within a replay life".into());
        }
        if self.verified_phenotype_arc.is_none() {
            self.verified_phenotype_arc = Some(step.before.phenotype.clone());
        }
        // Reserve conversion's temporary float arrays, candidate/patch copies,
        // and serialized evidence before creating another record-sized object.
        let scratch = (step.before.mutable_words.len() as u64)
            .checked_add(step.after_inference.mutable_words.len() as u64)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(invalid)?;
        self.budget.check_additional(scratch)?;
        let sequence = foundation_replay_sequence_with_invariants(
            std::slice::from_ref(step),
            0,
            &self.upload,
            self.recurrent_synapse_count,
            self.max_non_speech_decoder_lane,
        )?;
        if alife_core::OutcomeCreditPacket::from_sealed_patch(&step.patch)? != step.outcome_credit {
            return Err("capture outcome credit differs from its sealed world patch".into());
        }
        let (before, after) =
            ReplayContinuity::capture_step_pair(&step.before, &step.after_inference)?;
        if let Some((tick, previous, slot)) = &self.previous {
            if tick.checked_add(1) != Some(step.frame.tick().raw())
                || *slot != step.before.brain_slot
            {
                return Err("replay tick/allocation gap requires an explicit new segment".into());
            }
            previous.validate_next(&before)?;
        }
        let record = FoundationReplayRecord {
            schema: FOUNDATION_REPLAY_SCHEMA,
            source: self.source.clone(),
            record_index: self.next_index,
            segment: self.segment,
            tick: step.frame.tick().raw(),
            organism_id: step.frame.organism_id().raw(),
            sequence,
            behavior: step.behavior.clone(),
            patch: step.patch.clone(),
            before,
            after: after.clone(),
        };
        record.validate_with_options(&self.source, &self.phenotype, true)?;
        if self.written_bytes >= FOUNDATION_REPLAY_DISK_LIMIT_BYTES {
            return Err("compact replay reached its 4 GiB disk ceiling".into());
        }
        let reference = write(&record)?;
        let next_bytes = self
            .written_bytes
            .checked_add(reference.encoded_bytes)
            .ok_or_else(invalid)?;
        if next_bytes > FOUNDATION_REPLAY_DISK_LIMIT_BYTES {
            if reference.cohort.is_none() {
                alife_storage::remove_file(self.directory.join(reference.file_name()))?;
            }
            return Err("compact replay would exceed its 4 GiB disk ceiling".into());
        }
        self.previous = Some((record.tick, after, step.after_inference.brain_slot.clone()));
        self.next_index = self.next_index.checked_add(1).ok_or_else(invalid)?;
        self.written_bytes = next_bytes;
        cache_verified_replay_record(&reference, &record, self.budget);
        Ok(reference)
    }
}

type VerifiedReplayCacheKey = ([u8; 32], u64);

// Bound decoded retention, not compressed file size. Eight times the complete
// uncompressed binary representation conservatively charges owned vectors,
// nested patch objects and allocator overhead. The existing measured-process
// host admission remains authoritative; this is not an RSS measurement.
// Retain the ordinary 128-row burn-in overlap when its charged size fits,
// rather than charging insertion work while immediately evicting that overlap.
const VERIFIED_REPLAY_CACHE_CHARGE_LIMIT: u64 = 256 * 1024 * 1024;
const VERIFIED_REPLAY_CACHE_ENTRIES: usize = 512;

struct ReplayRecordCache<T> {
    entries: std::collections::VecDeque<(VerifiedReplayCacheKey, T, u64)>,
    charged_bytes: u64,
    byte_limit: u64,
    entry_limit: usize,
}
impl<T: Clone> ReplayRecordCache<T> {
    fn new(byte_limit: u64, entry_limit: usize) -> Self {
        Self {
            entries: std::collections::VecDeque::new(),
            charged_bytes: 0,
            byte_limit,
            entry_limit,
        }
    }
    fn insert(&mut self, key: VerifiedReplayCacheKey, value: T, charge: u64) {
        if charge > self.byte_limit || self.entry_limit == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == key) {
            let (_, _, old_charge) = self.entries.remove(pos).expect("checked cache index");
            self.charged_bytes -= old_charge;
        }
        while self.entries.len() >= self.entry_limit
            || self.charged_bytes > self.byte_limit - charge
        {
            let Some((_, _, old_charge)) = self.entries.pop_front() else {
                break;
            };
            self.charged_bytes -= old_charge;
        }
        self.charged_bytes += charge;
        self.entries.push_back((key, value, charge));
    }
    fn get(&mut self, key: &VerifiedReplayCacheKey) -> Option<T> {
        let pos = self.entries.iter().position(|(k, _, _)| k == key)?;
        let entry = self.entries.remove(pos)?;
        let value = entry.1.clone();
        self.entries.push_back(entry);
        Some(value)
    }
}

fn verified_replay_record_cache(
) -> &'static std::sync::Mutex<ReplayRecordCache<FoundationReplayRecord>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<ReplayRecordCache<FoundationReplayRecord>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        std::sync::Mutex::new(ReplayRecordCache::new(
            VERIFIED_REPLAY_CACHE_CHARGE_LIMIT,
            VERIFIED_REPLAY_CACHE_ENTRIES,
        ))
    })
}

struct ReplayCacheChargeWriter(u64);
impl std::io::Write for ReplayCacheChargeWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let next = self
            .0
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("replay cache charge overflow"))?;
        if next > VERIFIED_REPLAY_CACHE_CHARGE_LIMIT / 8 {
            return Err(std::io::Error::other(
                "replay exceeds optional cache budget",
            ));
        }
        self.0 = next;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

thread_local! {
    static LAST_REPLAY_UNCOMPRESSED_BYTES: std::cell::Cell<Option<(VerifiedReplayCacheKey, u64)>> =
        const { std::cell::Cell::new(None) };
}

fn cache_verified_replay_record(
    reference: &FoundationReplayRecordRef,
    record: &FoundationReplayRecord,
    budget: FoundationReplayBudget,
) {
    cache_verified_replay_record_with_admission(reference, record, |charge| {
        budget.check_additional(charge).is_ok()
    });
}

fn cache_verified_replay_record_with_admission(
    reference: &FoundationReplayRecordRef,
    record: &FoundationReplayRecord,
    admit: impl FnOnce(u64) -> bool,
) {
    let key = (reference.digest, reference.encoded_bytes);
    let cached_uncompressed = LAST_REPLAY_UNCOMPRESSED_BYTES
        .with(|cell| cell.take().filter(|(k, _)| *k == key).map(|(_, n)| n));
    let raw_bytes = match cached_uncompressed {
        Some(bytes) if bytes <= VERIFIED_REPLAY_CACHE_CHARGE_LIMIT / 8 => bytes,
        Some(_) => return,
        None => {
            let mut charge = ReplayCacheChargeWriter(0);
            if bincode::serde::encode_into_std_write(
                record,
                &mut charge,
                bincode::config::standard(),
            )
            .is_err()
            {
                return;
            }
            charge.0
        }
    };
    let charge = raw_bytes
        .saturating_mul(8)
        .saturating_add(std::mem::size_of::<FoundationReplayRecord>() as u64);
    // Retention is optional. Decide the charge and measured headroom BEFORE
    // allocating a second owned record, including records too large to retain.
    if charge > VERIFIED_REPLAY_CACHE_CHARGE_LIMIT || !admit(charge) {
        return;
    }
    if let Ok(mut guard) = verified_replay_record_cache().lock() {
        guard.insert(key, record.clone(), charge);
    }
}

fn get_cached_verified_replay_record(
    reference: &FoundationReplayRecordRef,
    expected: &FoundationReplaySource,
    phenotype: &alife_core::BrainPhenotype,
) -> Option<FoundationReplayRecord> {
    let key = (reference.digest, reference.encoded_bytes);
    let mut guard = verified_replay_record_cache().lock().ok()?;
    let record = guard.get(&key)?;
    drop(guard);
    if record.schema != FOUNDATION_REPLAY_SCHEMA
        || &record.source != expected
        || record.source.phenotype_hash != phenotype.phenotype_hash()
        || record.source.compiler_inputs_digest != phenotype.compiler_inputs_digest()
        || reference
            .cohort
            .as_ref()
            .is_some_and(|location| location.organism_id != record.organism_id)
        || record.record_index != reference.record_index
        || record.segment != reference.segment
        || record.tick != reference.tick
    {
        return None;
    }
    Some(record)
}

impl FoundationReplayRecord {
    fn validate(
        &self,
        expected: &FoundationReplaySource,
        phenotype: &alife_core::BrainPhenotype,
    ) -> Result<()> {
        self.validate_with_options(expected, phenotype, false)
    }

    fn validate_with_options(
        &self,
        expected: &FoundationReplaySource,
        phenotype: &alife_core::BrainPhenotype,
        prevalidated_sequence_and_patch: bool,
    ) -> Result<()> {
        if self.schema != FOUNDATION_REPLAY_SCHEMA
            || &self.source != expected
            || self.source.phenotype_hash != phenotype.phenotype_hash()
            || self.source.compiler_inputs_digest != phenotype.compiler_inputs_digest()
            || self.sequence.ticks.len() != 1
            || self.sequence.burn_in_ticks != 0
            || self.tick != self.behavior.tick
            || self.organism_id != self.behavior.organism_id
            || self.organism_id != self.before.organism_id
            || self.organism_id != self.after.organism_id
            || self.patch.pre_action().perception().frame_digest() != self.behavior.frame_digest
            || self.patch.pre_action().perception().tick().raw() != self.tick
            || self.patch.pre_action().perception().organism_id().raw() != self.organism_id
            || self.before.weight_generation != self.behavior.active_weight_generation
            || self.after.weight_generation != self.before.weight_generation
            || self.after.weight_bank != self.before.weight_bank
            || self.after.weight_digest != self.before.weight_digest
            || self.after.dispatch_generation != self.behavior.dispatch_generation
            || self.after.activation_side
                != (self.before.activation_side
                    ^ (self.sequence.ticks[0].microstep_count as u8 & 1))
        {
            return Err("replay record identity/continuity contract mismatch".into());
        }
        if !prevalidated_sequence_and_patch {
            self.sequence.validate_for(phenotype)?;
        }
        // Check float bits after decoding too. A codec/parser change must fail
        // rather than silently alter the recurrent boundary used by replay.
        let mut recurrent = blake3::Hasher::new();
        #[cfg(target_endian = "little")]
        recurrent.update(bytemuck::cast_slice(&self.sequence.initial.activations));
        #[cfg(not(target_endian = "little"))]
        for value in &self.sequence.initial.activations {
            recurrent.update(&value.to_bits().to_le_bytes());
        }
        let mut homeo_chunk = [0u8; 512];
        let mut chunk_len = 0usize;
        for (activity, metabolic) in self
            .sequence
            .initial
            .activity_ema
            .iter()
            .zip(&self.sequence.initial.metabolic_load)
        {
            homeo_chunk[chunk_len..chunk_len + 4]
                .copy_from_slice(&activity.to_bits().to_le_bytes());
            homeo_chunk[chunk_len + 4..chunk_len + 8]
                .copy_from_slice(&metabolic.to_bits().to_le_bytes());
            chunk_len += 8;
            if chunk_len == homeo_chunk.len() {
                recurrent.update(&homeo_chunk);
                chunk_len = 0;
            }
        }
        if chunk_len > 0 {
            recurrent.update(&homeo_chunk[..chunk_len]);
        }
        if recurrent.finalize().as_bytes() != &self.before.recurrent_digest
            || dendritic_branches_digest(&self.sequence.initial.dendrites)?
                != self.before.dendrites_digest
        {
            return Err("decoded replay initial state differs from the captured boundary".into());
        }
        if !prevalidated_sequence_and_patch {
            self.patch.validate_contract()?;
        }
        self.behavior.sampling.validate()?;
        if !prevalidated_sequence_and_patch {
            // The sealed patch retains actual body/homeostasis and measured outcome,
            // rather than constructing reward or physiology from the proposed action.
            alife_core::OutcomeCreditPacket::from_sealed_patch(&self.patch)?;
        }
        let tick = &self.sequence.ticks[0];
        let count = tick.candidates.len();
        if count == 0
            || count > 32
            || self.behavior.logits.len() != count
            || self.behavior.forced_motor_slots.len() != count
            || self.behavior.decoder_input_stride > 54
            || self.behavior.decoder_input_stride < 24
            || self.behavior.decoder_inputs.len() != count * self.behavior.decoder_input_stride
            || self.patch.pre_action().perception().candidates().len() != count
            || !self
                .behavior
                .logits
                .iter()
                .chain(self.behavior.factor_log_probabilities.iter())
                .all(|x| x.is_finite())
            || !self.behavior.policy_joint_log_probability.is_finite()
        {
            return Err(invalid().into());
        }
        for (index, candidate) in tick.candidates.iter().enumerate() {
            let begin = index * self.behavior.decoder_input_stride;
            if candidate.family != self.patch.pre_action().perception().candidates()[index].family
                || candidate.decoder_inputs[..self.behavior.decoder_input_stride]
                    != self.behavior.decoder_inputs
                        [begin..begin + self.behavior.decoder_input_stride]
            {
                return Err("replay candidate inputs differ from GPU behavior evidence".into());
            }
        }
        if self.behavior.behavior == alife_gpu_backend::GpuTrainingBehaviorKind::OnPolicy {
            self.behavior.on_policy_log_probability()?;
        } else if self.behavior.joint_log_probability.is_some()
            || self.behavior.sampling.demonstrator.is_none()
        {
            return Err("demonstration record cannot claim on-policy behavior likelihood".into());
        }
        Ok(())
    }
}

struct ReplayDigestWriter<W> {
    inner: W,
    hasher: blake3::Hasher,
    bytes: u64,
}
impl<W: std::io::Write> std::io::Write for ReplayDigestWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.bytes.saturating_add(bytes.len() as u64) > FOUNDATION_REPLAY_RECORD_LIMIT_BYTES {
            return Err(std::io::Error::other(
                "compact replay record exceeds file limit",
            ));
        }
        let n = self.inner.write(bytes)?;
        self.hasher.update(&bytes[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}
fn encode_replay_record<W: std::io::Write>(
    out: &mut W,
    record: &FoundationReplayRecord,
) -> Result<(u64, [u8; 32])> {
    let mut writer = ReplayDigestWriter {
        inner: out,
        hasher: blake3::Hasher::new(),
        bytes: 0,
    };
    let mut encoder = zstd::stream::write::Encoder::new(&mut writer, 3)?;
    let uncompressed_bytes =
        bincode::serde::encode_into_std_write(record, &mut encoder, bincode::config::standard())?
            as u64;
    encoder.finish()?;
    let digest = *writer.hasher.finalize().as_bytes();
    LAST_REPLAY_UNCOMPRESSED_BYTES.with(|cell| {
        cell.set(Some(((digest, writer.bytes), uncompressed_bytes)));
    });
    Ok((writer.bytes, digest))
}

fn write_replay_record(
    directory: &Path,
    record: &FoundationReplayRecord,
) -> Result<FoundationReplayRecordRef> {
    use std::io::Write;
    let mut reference = FoundationReplayRecordRef {
        cohort: None,
        record_index: record.record_index,
        segment: record.segment,
        tick: record.tick,
        encoded_bytes: 0,
        digest: [0; 32],
    };
    let destination = directory.join(reference.file_name());
    let temporary = directory.join(format!("replay-{:012}.pending", record.record_index));
    if destination.exists() {
        return Err("replay record already exists".into());
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<_> {
        let mut writer =
            std::io::BufWriter::with_capacity(64 * 1024, alife_storage::writer(&temporary, file)?);
        let (bytes, digest) = encode_replay_record(&mut writer, record)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        reference.encoded_bytes = bytes;
        reference.digest = digest;
        drop(writer);
        alife_storage::rename(&temporary, &destination)?;
        Ok(reference)
    })();
    if result.is_err() {
        let _ = alife_storage::remove_file(temporary);
    }
    result
}

// Authenticate the complete compressed encoding before parsing it. The caller's
// existing 8x encoded-size plus record-limit budget includes this bounded buffer.
// Reusing these exact bytes also prevents a hash/decode race across two file reads.
fn read_verified_replay_bytes(
    reader: impl std::io::Read,
    encoded_bytes: u64,
    digest: &[u8; 32],
) -> Result<Vec<u8>> {
    use std::io::Read;
    if encoded_bytes == 0 || encoded_bytes > FOUNDATION_REPLAY_RECORD_LIMIT_BYTES {
        return Err(invalid().into());
    }
    let mut bytes = Vec::with_capacity(encoded_bytes as usize);
    reader.take(encoded_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != encoded_bytes {
        return Err("replay file length mismatch".into());
    }
    if blake3::hash(&bytes).as_bytes() != digest {
        return Err("replay file digest mismatch".into());
    }
    Ok(bytes)
}

/// Load one verified record without reading the entire life. BLAKE3 binds the
/// exact encoded bytes and provenance; typed validation still runs after decode.
pub fn load_foundation_replay_record(
    directory: &Path,
    reference: &FoundationReplayRecordRef,
    expected: &FoundationReplaySource,
    phenotype: &alife_core::BrainPhenotype,
    budget: FoundationReplayBudget,
) -> Result<FoundationReplayRecord> {
    let mut cohort = if reference.cohort.is_some() {
        Some(cohort_replay::CohortReplayReader::open(
            directory.parent().ok_or("missing cohort parent")?,
            expected,
        )?)
    } else {
        None
    };
    load_foundation_replay_record_with_cohort(
        directory,
        reference,
        expected,
        phenotype,
        budget,
        cohort.as_mut(),
    )
}

fn load_foundation_replay_record_with_cohort(
    directory: &Path,
    reference: &FoundationReplayRecordRef,
    expected: &FoundationReplaySource,
    phenotype: &alife_core::BrainPhenotype,
    budget: FoundationReplayBudget,
    cohort: Option<&mut cohort_replay::CohortReplayReader>,
) -> Result<FoundationReplayRecord> {
    if reference.encoded_bytes == 0
        || reference.encoded_bytes > FOUNDATION_REPLAY_RECORD_LIMIT_BYTES
    {
        return Err(invalid().into());
    }
    // Conservative allowance for JSON decoding, vector capacities and validation
    // temporaries. Existing loaded windows are included in measured process use.
    budget.check_additional(
        reference
            .encoded_bytes
            .checked_mul(8)
            .and_then(|n| n.checked_add(FOUNDATION_REPLAY_RECORD_LIMIT_BYTES))
            .ok_or_else(invalid)?,
    )?;
    load_foundation_replay_record_from_storage(
        directory,
        reference,
        expected,
        phenotype,
        cohort,
        |charge| budget.check_additional(charge).is_ok(),
    )
}

// The production entry point performs measured process-memory admission first.
// Keeping storage admission separate also allows device-/Windows-free codec
// regressions without pretending Linux has the Windows memory-query contract.
fn load_foundation_replay_record_from_storage(
    directory: &Path,
    reference: &FoundationReplayRecordRef,
    expected: &FoundationReplaySource,
    phenotype: &alife_core::BrainPhenotype,
    cohort: Option<&mut cohort_replay::CohortReplayReader>,
    admit_retention: impl FnOnce(u64) -> bool,
) -> Result<FoundationReplayRecord> {
    use std::io::Read;
    if reference.encoded_bytes == 0
        || reference.encoded_bytes > FOUNDATION_REPLAY_RECORD_LIMIT_BYTES
    {
        return Err(invalid().into());
    }
    let bytes = if reference.cohort.is_some() {
        cohort
            .ok_or("cohort reference requires its sealed index")?
            .read(reference)?
    } else {
        let file = std::fs::File::open(directory.join(reference.file_name()))?;
        if file.metadata()?.len() != reference.encoded_bytes {
            return Err("replay file length mismatch".into());
        }
        read_verified_replay_bytes(file, reference.encoded_bytes, &reference.digest)?
    };
    if let Some(cached) = get_cached_verified_replay_record(reference, expected, phenotype) {
        return Ok(cached);
    }
    let decoder = zstd::stream::read::Decoder::new(bytes.as_slice())?;
    let record: FoundationReplayRecord = bincode::serde::decode_from_std_read(
        &mut decoder.take(FOUNDATION_REPLAY_RECORD_LIMIT_BYTES + 1),
        bincode::config::standard().with_limit::<268435456>(),
    )?;
    record.validate(expected, phenotype)?;
    if reference
        .cohort
        .as_ref()
        .is_some_and(|location| location.organism_id != record.organism_id)
        || record.record_index != reference.record_index
        || record.segment != reference.segment
        || record.tick != reference.tick
    {
        return Err(invalid().into());
    }
    cache_verified_replay_record_with_admission(reference, &record, admit_retention);
    Ok(record)
}

pub struct FoundationReplayWindow {
    pub sequence: TrainingSequence,
    /// Aligned with every replay row, including burn-in. The loss builder must
    /// exclude burn-in and calculate global life GAE before slicing its targets.
    pub behavior: Vec<alife_gpu_backend::GpuTrainingRolloutReceipt>,
    pub patches: Vec<alife_core::ExperiencePatch>,
    pub first_tick: u64,
    pub segment: u64,
}

/// Reload a bounded contiguous window from immutable record references. A caller
/// may overlap earlier rows as burn-in; this neither duplicates loss rows nor
/// invents a reset state. Segment boundaries cannot be crossed silently.
pub fn load_foundation_replay_window(
    directory: &Path,
    references: &[FoundationReplayRecordRef],
    burn_in_ticks: usize,
    expected: &FoundationReplaySource,
    phenotype: &alife_core::BrainPhenotype,
    budget: FoundationReplayBudget,
) -> Result<FoundationReplayWindow> {
    if references.is_empty()
        || references.len() > alife_training::MAX_TRAINING_SEQUENCE_TICKS
        || burn_in_ticks >= references.len()
    {
        return Err(invalid().into());
    }
    let total = references.iter().try_fold(0u64, |sum, r| {
        sum.checked_add(r.encoded_bytes).ok_or_else(invalid)
    })?;
    budget.check_additional(total.checked_mul(8).ok_or_else(invalid)?)?;
    let mut cohort = if references[0].cohort.is_some() {
        Some(cohort_replay::CohortReplayReader::open(
            directory.parent().ok_or("missing cohort parent")?,
            expected,
        )?)
    } else {
        None
    };
    if references
        .iter()
        .any(|r| r.cohort.is_some() != cohort.is_some())
    {
        return Err("replay window mixes cohort and standalone storage".into());
    }
    let mut records = references.iter();
    let first = load_foundation_replay_record_with_cohort(
        directory,
        records.next().ok_or_else(invalid)?,
        expected,
        phenotype,
        budget,
        cohort.as_mut(),
    )?;
    let mut window = FoundationReplayWindow {
        sequence: first.sequence,
        behavior: vec![first.behavior],
        patches: vec![first.patch],
        first_tick: first.tick,
        segment: first.segment,
    };
    let mut previous = first.after;
    let mut tick = first.tick;
    let mut index = first.record_index;
    for reference in records {
        if reference.segment != window.segment
            || tick.checked_add(1) != Some(reference.tick)
            || index.checked_add(1) != Some(reference.record_index)
        {
            return Err("replay window crosses a gap or segment boundary".into());
        }
        let record = load_foundation_replay_record_with_cohort(
            directory,
            reference,
            expected,
            phenotype,
            budget,
            cohort.as_mut(),
        )?;
        previous.validate_next(&record.before)?;
        window.sequence.ticks.extend(record.sequence.ticks);
        window.behavior.push(record.behavior);
        window.patches.push(record.patch);
        previous = record.after;
        tick = record.tick;
        index = record.record_index;
    }
    window.sequence.burn_in_ticks = burn_in_ticks;
    window.sequence.validate_for(phenotype)?;
    Ok(window)
}
