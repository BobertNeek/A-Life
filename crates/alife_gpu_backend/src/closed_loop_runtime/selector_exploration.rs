//! Opt-in scalar reconstruction of captured GPU selector diagnostics.

use super::{
    GpuMemoryContextUpload, GpuSelectorCandidateDiagnostic, GpuSelectorDiagnosticReceipt,
    GpuSelectorExplorationMode, PerceptionFrame, ScaffoldContractError,
};
use alife_core::{
    ActionCandidate, ActionKind, CandidateFeatureVector, CandidateObservationRef, Confidence,
    DurationTicks, NormalizedScalar,
};
use serde::{Deserialize, Serialize};

/// Primitive details missing from the raw-logit diagnostic but included in the
/// canonical, target-bound candidate identity. The digest is verified against
/// these details and the diagnostic's existing action ID, family, and target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuSelectorExplorationCandidateIdentity {
    pub digest: [u32; 4],
    pub kind: ActionKind,
    pub min_duration: DurationTicks,
    pub max_duration: DurationTicks,
}

impl GpuSelectorExplorationCandidateIdentity {
    fn from_candidate(candidate: &ActionCandidate) -> Result<Self, ScaffoldContractError> {
        Ok(Self {
            digest: crate::game_candidate_exploration_identity(candidate)?,
            kind: candidate.kind,
            min_duration: candidate.min_duration,
            max_duration: candidate.max_duration,
        })
    }

    fn validate(
        &self,
        candidate: &GpuSelectorCandidateDiagnostic,
    ) -> Result<(), ScaffoldContractError> {
        let source = ActionCandidate::new(
            candidate.candidate_index,
            candidate.action_id,
            self.kind,
            candidate.family,
            CandidateObservationRef::None,
            candidate.target,
            CandidateFeatureVector::zero(),
            Confidence(1.0),
            NormalizedScalar(0.0),
            self.min_duration,
            self.max_duration,
        )?;
        if crate::game_candidate_exploration_identity(&source)? != self.digest {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

/// Bounded source cues and durable draw identity for an opt-in diagnostic.
/// Candidate gaps are the already-uploaded cognitive gap-match lane, not a
/// second memory query or the legacy remembered-outcome-magnitude lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuSelectorAdaptiveExplorationDiagnostic {
    pub organism_id_raw: u64,
    pub world_tick: u64,
    pub focal_novelty: f32,
    pub curiosity: f32,
    pub urgency: f32,
    pub candidate_gap_matches: Vec<f32>,
    /// Support uploaded to the global selector, absent on older receipts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blockage_support: Vec<f32>,
    pub candidate_identities: Vec<GpuSelectorExplorationCandidateIdentity>,
}

impl GpuSelectorAdaptiveExplorationDiagnostic {
    pub(super) fn from_frame(
        frame: &PerceptionFrame,
        memory_upload: Option<&GpuMemoryContextUpload>,
        decoder_input_stride: u32,
    ) -> Result<Self, ScaffoldContractError> {
        let drives = frame.homeostasis().drives;
        let need = drives
            .hunger
            .max(drives.fatigue.max(drives.temperature_stress));
        let critical_need = ((need - 0.65) / (1.0 - 0.65)).clamp(0.0, 1.0);
        let candidate_gap_matches = (0..frame.candidates().len())
            .map(|index| {
                if decoder_input_stride < 54 {
                    return Ok(0.0);
                }
                let Some(upload) = memory_upload else {
                    return Ok(0.0);
                };
                let row = upload
                    .cognitive_records
                    .get(index)
                    .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
                if row.candidate_index as usize != index {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                match row.schema_version {
                    0 => Ok(0.0),
                    1 => Ok(row.values[14]),
                    _ => Err(ScaffoldContractError::InvalidDecisionEvidence),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let diagnostic = Self {
            organism_id_raw: frame.organism_id().raw(),
            world_tick: frame.tick().raw(),
            focal_novelty: frame.sensory().channels.novelty_signal.raw(),
            curiosity: drives.curiosity,
            urgency: drives.fear.max(drives.pain).max(critical_need),
            candidate_gap_matches,
            blockage_support: memory_upload.map_or_else(Vec::new, |m| m.blockage_support.clone()),
            candidate_identities: frame
                .candidates()
                .iter()
                .map(GpuSelectorExplorationCandidateIdentity::from_candidate)
                .collect::<Result<Vec<_>, _>>()?,
        };
        diagnostic.validate(frame.candidates().len())?;
        Ok(diagnostic)
    }

    fn validate(&self, candidate_count: usize) -> Result<(), ScaffoldContractError> {
        if self.organism_id_raw == 0
            || self.candidate_gap_matches.len() != candidate_count
            || (!self.blockage_support.is_empty() && self.blockage_support.len() != candidate_count)
            || self.candidate_identities.len() != candidate_count
            || [self.focal_novelty, self.curiosity, self.urgency]
                .iter()
                .chain(&self.candidate_gap_matches)
                .chain(&self.blockage_support)
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }

    fn scale(&self, candidate_index: usize) -> f32 {
        0.5 * self
            .focal_novelty
            .max(self.candidate_gap_matches[candidate_index])
            * (0.6 + 0.4 * self.curiosity)
            * (1.0 - self.urgency)
    }

    /// Reconstruct the pre-blockage score for a candidate from this diagnostic.
    pub fn score(&self, candidate: &GpuSelectorCandidateDiagnostic, logit: f32) -> f32 {
        let scale = self.scale(usize::from(candidate.candidate_index));
        if scale == 0.0 {
            return logit;
        }
        let identity = &self.candidate_identities[usize::from(candidate.candidate_index)];
        logit + scale * identity.noise(self.organism_id_raw, self.world_tick)
    }
}

impl GpuSelectorExplorationCandidateIdentity {
    fn noise(&self, organism: u64, tick: u64) -> f32 {
        let draw_tick = if self.kind == ActionKind::Move {
            tick >> 2
        } else {
            tick
        };
        bounded_noise(organism, draw_tick, self.digest)
    }
}

fn mix(mut value: u32) -> u32 {
    value = (value ^ (value >> 16)).wrapping_mul(0x7feb_352d);
    value = (value ^ (value >> 15)).wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

fn bounded_noise(organism: u64, tick: u64, candidate_identity: [u32; 4]) -> f32 {
    let mut value = 0x6d2b_79f5;
    for word in [
        organism as u32,
        (organism >> 32) as u32,
        tick as u32,
        (tick >> 32) as u32,
        candidate_identity[0],
        candidate_identity[1],
        candidate_identity[2],
        candidate_identity[3],
    ] {
        value = mix(value ^ word);
    }
    let uniform = ((value >> 9) as f32 + 0.5) / 8_388_608.0;
    2.0 * (2.0 * uniform - 1.0)
}

pub(super) fn validate_arbitration(
    receipt: &GpuSelectorDiagnosticReceipt,
) -> Result<(), ScaffoldContractError> {
    match receipt.policy.exploration_mode {
        GpuSelectorExplorationMode::Disabled => {
            if receipt.adaptive_exploration.is_some()
                || receipt.chosen_candidate_index != receipt.argmax_candidate_index
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            return Ok(());
        }
        GpuSelectorExplorationMode::AdaptiveBoundedUniformV1 => {}
    }
    let evidence = receipt
        .adaptive_exploration
        .as_ref()
        .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
    evidence.validate(receipt.candidates.len())?;
    // The global receipt must validate against the global margin, even if
    // an independent motor slot uses a different runner-up.
    let support = |i: u16| {
        evidence
            .blockage_support
            .get(usize::from(i))
            .copied()
            .unwrap_or(0.)
    };
    let mut gap = 0.;
    if evidence.blockage_support.iter().any(|&p| p > 0.) {
        let mut top = [f32::NEG_INFINITY; 2];
        for c in &receipt.candidates {
            if let Some(raw) = c.final_logit {
                let score = evidence.score(c, raw);
                if score > top[0] {
                    top = [score, top[0]];
                } else {
                    top[1] = top[1].max(score);
                }
            }
        }
        if top[1].is_finite() {
            gap = top[0] - top[1];
        }
    }
    let mut best = None::<(u16, f32)>;
    let mut chosen_score = None;
    for candidate in &receipt.candidates {
        evidence.candidate_identities[usize::from(candidate.candidate_index)]
            .validate(candidate)?;
        let Some(logit) = candidate.final_logit else {
            continue;
        };
        let score =
            evidence.score(candidate, logit) - 2.0 * support(candidate.candidate_index) * gap;
        if !score.is_finite() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        if candidate.candidate_index == receipt.chosen_candidate_index {
            chosen_score = Some(score);
        }
        if best.is_none_or(|(index, maximum)| {
            let precedes = if gap == 0. && support(candidate.candidate_index) != support(index) {
                support(candidate.candidate_index) < support(index)
            } else {
                candidate.candidate_index < index
            };
            score > maximum || (score == maximum && precedes)
        }) {
            best = Some((candidate.candidate_index, score));
        }
    }
    let (best_index, best_score) = best.ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
    let chosen_score = chosen_score.ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
    if best_index != receipt.chosen_candidate_index {
        // Preserve exact no-exploration and lowest-index tie semantics. The
        // narrow tolerance covers a GPU's permitted fused multiply/add only.
        let both_cold = evidence.scale(usize::from(best_index)) == 0.0
            && evidence.scale(usize::from(receipt.chosen_candidate_index)) == 0.0;
        let tolerance = 8.0 * f32::EPSILON * best_score.abs().max(chosen_score.abs()).max(1.0);
        if both_cold || best_score == chosen_score || best_score - chosen_score > tolerance {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{ActionId, ActionTarget, CandidateActionFamily, Vec3f, WorldEntityId};

    #[test]
    fn locomotion_draw_tracks_entities_and_shifts_the_full_clock() {
        let identity = |entity, x, kind| {
            let (action, family) = match kind {
                ActionKind::Move => (ActionId(101), CandidateActionFamily::Approach),
                ActionKind::Look => (
                    ActionKind::Look.canonical_id(),
                    CandidateActionFamily::Inspect,
                ),
                _ => unreachable!(),
            };
            let candidate = ActionCandidate::new(
                0,
                action,
                kind,
                family,
                CandidateObservationRef::None,
                ActionTarget::new(entity, Some(Vec3f::new(x, 0., 1.))),
                CandidateFeatureVector::zero(),
                Confidence(1.),
                NormalizedScalar(0.),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap();
            GpuSelectorExplorationCandidateIdentity::from_candidate(&candidate).unwrap()
        };
        let entity = Some(WorldEntityId(7));
        let first = identity(entity, 1., ActionKind::Move);
        assert_eq!(first, identity(entity, 2., ActionKind::Move));
        assert_ne!(
            first,
            identity(Some(WorldEntityId(8)), 1., ActionKind::Move)
        );
        assert_ne!(
            identity(None, 1., ActionKind::Move),
            identity(None, 2., ActionKind::Move)
        );
        let tick = 1u64 << 32;
        for t in tick..tick + 4 {
            assert_eq!(first.noise(30, t).to_bits(), 0x3e1b32b0);
        }
        assert_eq!(first.noise(30, tick + 4).to_bits(), 0x3fb199d6);
        let look = identity(entity, 1., ActionKind::Look);
        assert_ne!(look, identity(entity, 2., ActionKind::Look));
        assert_eq!(look.noise(30, tick), bounded_noise(30, tick, look.digest));
        assert_ne!(look.noise(30, tick), look.noise(30, tick + 1));
    }
}
