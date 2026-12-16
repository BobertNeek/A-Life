//! Read-only supporting evidence for later need-choice assessments.
use crate::gpu_live_runtime::FoundationActivityEvidence;
use alife_core::{
    BiochemicalDriveChannel, BiochemicalSourceLocus, BiochemicalTargetLocus, ChemicalSpeciesId, CreaturePhenotype,
    ExperiencePatch, MotorChannel, OrganismId, Tick, Validate, WorldEntityId,
};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationPlayAssessment {
    pub organism_id: OrganismId,
    pub target: WorldEntityId,
    pub source_tick: Tick,
    pub outcome_tick: Tick,
    pub sequence_id: u64,
    pub play_stimulation: f32,
    pub investigation: f32,
    pub boredom: Option<FoundationPlayBoredomObservation>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundationPlayBoredomObservation {
    pub before: f32,
    pub after: f32,
    pub inherited_nominal: f32,
    pub inherited_value_weight: f32,
    pub relief_observed: bool,
}

pub fn assess_foundation_play(
    phenotype: &CreaturePhenotype,
    patch: &ExperiencePatch,
    activity: Option<&FoundationActivityEvidence>,
    target: WorldEntityId,
) -> Option<FoundationPlayAssessment> {
    patch.validate_contract().ok()?;
    let activity = activity?;
    let r = &activity.receipt;
    let valid_doses = [r.play_stimulation, r.investigation].iter().all(|d| d.is_finite() && (0.0..=1.0).contains(d));
    let matched = patch
        .outcome()
        .joint
        .as_ref()?
        .channel_outcomes
        .iter()
        .any(|ch| ch.channel == MotorChannel::Manipulation && ch.physical == r.physical);
    if !activity.completed_play(patch, Some(target)) || !valid_doses || !matched {
        return None;
    }
    Some(FoundationPlayAssessment {
        organism_id: activity.organism_id,
        target,
        source_tick: activity.source_tick,
        outcome_tick: activity.outcome_tick,
        sequence_id: activity.sequence_id,
        play_stimulation: r.play_stimulation,
        investigation: r.investigation,
        boredom: boredom_observation(phenotype, patch, r.play_stimulation),
    })
}

fn boredom_observation(
    phenotype: &CreaturePhenotype,
    patch: &ExperiencePatch,
    stimulation: f32,
) -> Option<FoundationPlayBoredomObservation> {
    let p = patch.outcome().measured_physiology?;
    p.validate_contract().ok()?;
    p.before.validate_against(phenotype).ok()?;
    p.after.validate_against(phenotype).ok()?;
    if p.before.tick != patch.pre_action().perception().tick()
        || p.after.tick != patch.outcome().outcome_tick
        || p.before.source_genome_id != patch.pre_action().genome_id
        || p.before.homeostasis != *patch.pre_action().homeostasis()
    {
        return None;
    }
    let graph = &phenotype.chemistry.biochemical;
    let mut receptors = graph
        .receptors()
        .iter()
        .filter(|r| r.target == BiochemicalTargetLocus::Drive(BiochemicalDriveChannel::Extension0));
    let rec = receptors.next()?;
    let weight = p.before.value_profile().drives[9];
    let has_emitter = graph
        .emitters()
        .iter()
        .any(|e| e.source == BiochemicalSourceLocus::PlayStimulation && e.target == rec.source && e.gain < 0.0);
    if receptors.next().is_some()
        || rec.source != ChemicalSpeciesId(22)
        || rec.gain <= 0.0
        || rec.digital
        || weight >= 0.0
        || !has_emitter
    {
        return None;
    }
    let (before, after) = (p.before.homeostasis.drives.extension[0], p.after.homeostasis.drives.extension[0]);
    Some(FoundationPlayBoredomObservation {
        before,
        after,
        inherited_nominal: rec.nominal,
        inherited_value_weight: weight,
        relief_observed: stimulation > 0.0 && before > rec.nominal && after < before,
    })
}
