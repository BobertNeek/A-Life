//! Read-only supporting evidence for later need-choice assessments.
//! These observations are neither a curriculum gate nor causal attribution.
use alife_core::{
    BiochemicalDriveChannel, BiochemicalSourceLocus, BiochemicalTargetLocus, ChemicalSpeciesId,
    CreaturePhenotype, ExperiencePatch, MotorChannel, OrganismId, Tick, Validate, WorldEntityId,
};

use crate::gpu_live_runtime::FoundationActivityEvidence;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationPlayAssessment {
    pub organism_id: OrganismId,
    pub target: WorldEntityId,
    pub source_tick: Tick,
    pub outcome_tick: Tick,
    pub sequence_id: u64,
    pub play_stimulation: f32,
    /// Investigation remains evidence even when stimulation is zero.
    pub investigation: f32,
    /// Unknown if physiology or the supported inherited boredom circuit is absent.
    pub boredom: Option<FoundationPlayBoredomObservation>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationPlayBoredomObservation {
    pub before: f32,
    pub after: f32,
    pub inherited_nominal: f32,
    pub inherited_value_weight: f32,
    /// Existing need and measured decrease during this stimulated activation.
    /// Concurrent chemistry/channels prevent attributing the decrease to Play alone.
    pub relief_observed: bool,
}

/// Assess one exact-target completed Play, independently of vocabulary completion
/// and praise. Missing/mismatched activation returns None; novelty-only activation
/// remains observable but cannot establish boredom relief. No episode-wide delta
/// can substitute for this activation's measured before/after transition.
pub fn assess_foundation_play(
    phenotype: &CreaturePhenotype,
    patch: &ExperiencePatch,
    activity: Option<&FoundationActivityEvidence>,
    target: WorldEntityId,
) -> Option<FoundationPlayAssessment> {
    patch.validate_contract().ok()?;
    let activity = activity?;
    let receipt = &activity.receipt;
    if !activity.completed_play(patch, Some(target))
        || ![receipt.play_stimulation, receipt.investigation]
            .iter()
            .all(|dose| dose.is_finite() && (0.0..=1.0).contains(dose))
        || !patch
            .outcome()
            .joint
            .as_ref()?
            .channel_outcomes
            .iter()
            .any(|channel| {
                channel.channel == MotorChannel::Manipulation
                    && channel.physical == receipt.physical
            })
    {
        return None;
    }
    Some(FoundationPlayAssessment {
        organism_id: activity.organism_id,
        target,
        source_tick: activity.source_tick,
        outcome_tick: activity.outcome_tick,
        sequence_id: activity.sequence_id,
        play_stimulation: receipt.play_stimulation,
        investigation: receipt.investigation,
        boredom: boredom_observation(phenotype, patch, receipt.play_stimulation),
    })
}

fn boredom_observation(
    phenotype: &CreaturePhenotype,
    patch: &ExperiencePatch,
    stimulation: f32,
) -> Option<FoundationPlayBoredomObservation> {
    let physiology = patch.outcome().measured_physiology?;
    physiology.validate_contract().ok()?;
    physiology.before.validate_against(phenotype).ok()?;
    physiology.after.validate_against(phenotype).ok()?;
    if physiology.before.tick != patch.pre_action().perception().tick()
        || physiology.after.tick != patch.outcome().outcome_tick
        || physiology.before.source_genome_id != patch.pre_action().genome_id
        || physiology.before.homeostasis != *patch.pre_action().homeostasis()
    {
        return None;
    }
    // Extension0 is replaceable, not a universal boredom ABI. Recognize the
    // inherited reference circuit only: species 22, one positive analogue
    // receptor, relief-oriented value, and a PlayStimulation release that lowers
    // that species. Other inherited circuits need an explicit interpretation.
    let graph = &phenotype.chemistry.biochemical;
    let mut receptors = graph.receptors().iter().filter(|receptor| {
        receptor.target == BiochemicalTargetLocus::Drive(BiochemicalDriveChannel::Extension0)
    });
    let receptor = receptors.next()?;
    let weight = physiology.before.value_profile().drives[9];
    if receptors.next().is_some()
        || receptor.source != ChemicalSpeciesId(22)
        || receptor.gain <= 0.0
        || receptor.digital
        || weight >= 0.0
        || !graph.emitters().iter().any(|emitter| {
            emitter.source == BiochemicalSourceLocus::PlayStimulation
                && emitter.target == receptor.source
                && emitter.gain < 0.0
        })
    {
        return None;
    }
    let before = physiology.before.homeostasis.drives.extension[0];
    let after = physiology.after.homeostasis.drives.extension[0];
    Some(FoundationPlayBoredomObservation {
        before,
        after,
        inherited_nominal: receptor.nominal,
        inherited_value_weight: weight,
        relief_observed: stimulation > 0.0 && before > receptor.nominal && after < before,
    })
}
