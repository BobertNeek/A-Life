//! Research extension to the existing representative action-family estimate.
//! There is no second index, matcher, action score, or independent lifetime.

use super::*;
use crate::{BiochemistryState, BrainCapacityClass, BrainPhenotype, N4096ResearchLayoutV1, PerceptionContextKind};

pub(super) const RECORD_SCHEMA: u16 = 4;
const N: usize = N4096ResearchLayoutV1::DRIVE_COUNT;
pub(super) type DriveBits = [u32; N];

pub(super) fn record_schema(joint: bool, drives: bool) -> Result<u16, ScaffoldContractError> {
    match (joint, drives) {
        (false, false) => Ok(MEMORY_RECALL_SCHEMA_VERSION),
        (true, false) => Ok(joint_membership::RECORD_SCHEMA),
        (false, true) => Ok(RECORD_SCHEMA),
        (true, true) => Err(ScaffoldContractError::MemoryModeConflict),
    }
}

fn lanes(delta: DriveDelta) -> [f32; N] {
    let values = delta.to_array();
    std::array::from_fn(|i| values[i].clamp(-1.0, 1.0))
}

fn bits(delta: DriveDelta) -> Box<DriveBits> {
    Box::new(lanes(delta).map(|v| if v == 0.0 { 0 } else { v.to_bits() }))
}

fn decode(raw: &DriveBits) -> DriveDelta {
    let [hunger, fatigue, fear, pain, loneliness, curiosity, brain_atp, temperature_stress, reproductive_drive, boredom] =
        raw.map(f32::from_bits);
    DriveDelta {
        hunger,
        fatigue,
        fear,
        pain,
        loneliness,
        curiosity,
        brain_atp,
        temperature_stress,
        reproductive_drive,
        extension: [boredom, 0.0],
    }
}

pub(super) fn validate(raw: &DriveBits) -> Result<(), ScaffoldContractError> {
    if raw.iter().any(|&v| v == (-0.0f32).to_bits() || !(-1.0..=1.0).contains(&f32::from_bits(v))) {
        return Err(ScaffoldContractError::InvalidMemoryQuery);
    }
    Ok(())
}

pub(super) fn write_digest(
    digest: &mut CanonicalDigestBuilder,
    raw: Option<&DriveBits>,
) -> Result<(), ScaffoldContractError> {
    if let Some(raw) = raw {
        validate(raw)?;
        digest.write_bytes(b"ALIFE-RESEARCH-DRIVE-DELTA-V1");
        for &word in raw {
            digest.write_u32(word);
        }
    }
    Ok(())
}

/// Only a GPU decision made with the research context opts into observation.
/// These are measured after-minus-before drive fractions for the whole event.
pub(super) fn capture(patch: &ExperiencePatch) -> Result<Option<Box<DriveBits>>, ScaffoldContractError> {
    let pre = patch.pre_action();
    if pre.perception().context().context_kind() != PerceptionContextKind::ResearchDriveMemoryV1 {
        return Ok(None);
    }
    if !matches!(
        pre.brain_evidence,
        crate::PreActionBrainEvidence::NeuralClosedLoopGpu {
            capacity_class_id: BrainCapacityClass::N4096_RESEARCH_ID,
            ..
        }
    ) {
        return Err(ScaffoldContractError::UnsupportedProductionBrainClass);
    }
    let outcome = patch.outcome();
    let measured = outcome.measured_physiology.as_ref().ok_or(ScaffoldContractError::LearningEvidenceMismatch)?;
    measured.validate_contract()?;
    if measured.before.tick != pre.tick
        || measured.after.tick != outcome.outcome_tick
        || measured.before.homeostasis != *pre.homeostasis()
        || measured.homeostatic_delta != outcome.homeostatic_delta
    {
        return Err(ScaffoldContractError::LearningEvidenceMismatch);
    }
    // Keep the research format but do not attribute another channel's
    // benefit to a failed representative.
    if crate::experience::failed_representative_with_sibling_benefit(patch.decision(), outcome) {
        return Ok(Some(Box::new([0; N])));
    }
    let mut delta = measured.homeostatic_delta.drives;
    if !measured.before.development.puberty_reached || !measured.after.development.puberty_reached {
        delta.reproductive_drive = 0.0;
    }
    Ok(Some(bits(delta)))
}

/// Keep the ordinary observation-count weights, including when old records
/// have no vector. Missing evidence contributes zero, never an inferred value.
pub(super) fn merge(
    old: Option<&DriveBits>,
    next: Option<&DriveBits>,
    old_weight: f32,
    new_weight: f32,
) -> Option<Box<DriveBits>> {
    if old.is_none() && next.is_none() {
        return None;
    }
    let mut delta = DriveDelta::zero();
    for (raw, weight) in [(old, old_weight), (next, new_weight)] {
        if let Some(raw) = raw {
            delta = weighted_drive_delta(delta, decode(raw), weight);
        }
    }
    Some(bits(delta))
}

impl MemorySidecarState {
    /// Audited recall for a Large4096 drive-memory experiment. Use the
    /// organism's current chemistry after routing perception, before selection.
    pub fn recall_frame_with_drive_memory(
        &self,
        draft: &PerceptionFrameDraft,
        brain: &BrainPhenotype,
        chemistry: &BiochemistryState,
    ) -> Result<PreparedMemoryRecall, ScaffoldContractError> {
        if !brain.research_drive_memory_enabled() {
            return Err(ScaffoldContractError::UnsupportedProductionBrainClass);
        }
        if self.bank().candidate_store.joint_records != 0 {
            return Err(ScaffoldContractError::MemoryModeConflict);
        }
        chemistry.validate_contract()?;
        if chemistry.tick != draft.tick()
            || &chemistry.homeostasis != draft.homeostasis()
            || brain.sensor_profile() != draft.sensor_profile()
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        let mut prepared = self.recall_frame_with_family_sources(draft)?;
        let sources = prepared.family_sources.as_ref().ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
        let mut values = prepared.encoded_context.values().to_vec();
        values.reserve(sources.len() * N);
        for family in sources {
            let mut predicted = DriveDelta::zero();
            // Reuse the exact shortlisted, normalized family weights. Retention
            // and category attenuation are already in family_confidence.
            for source in family.sources.iter().flatten() {
                let record = self
                    .bank()
                    .candidate_store
                    .records
                    .get(&source.memory_id.raw())
                    .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
                if let Some(raw) = record.predicted_drive_delta_bits.as_deref() {
                    predicted = weighted_drive_delta(predicted, decode(raw), source.aggregate_weight);
                }
            }
            if !chemistry.development.puberty_reached {
                predicted.reproductive_drive = 0.0;
            }
            values.extend(lanes(predicted));
        }
        prepared.encoded_context = PerceptionContextBlock::try_new(
            prepared.encoded_context.schema_version(),
            PerceptionContextKind::ResearchDriveMemoryV1,
            values,
        )?;
        prepared.receipt.context_digest = prepared.encoded_context.canonical_digest();
        Ok(prepared)
    }
}

pub(super) fn matches_context(
    context: &EpisodicRetrievalContextV1,
    encoded: &PerceptionContextBlock,
) -> Result<bool, ScaffoldContractError> {
    let ordinary = context.to_perception_context_block()?;
    Ok(match encoded.research_drive_deltas() {
        None => ordinary.canonical_digest() == encoded.canonical_digest(),
        Some(deltas) => deltas.len() == context.candidates.len() && encoded.values().starts_with(ordinary.values()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_merge_preserves_count_weights_and_retired_zero() {
        let first = bits(DriveDelta { hunger: -0.25, pain: 0.5, extension: [-0.25, 0.875], ..DriveDelta::zero() });
        let next = bits(DriveDelta { hunger: 0.5, pain: -0.5, extension: [0.75, -0.75], ..DriveDelta::zero() });
        let merged = decode(&merge(Some(&first), Some(&next), 0.75, 0.25).unwrap());
        assert_eq!(merged.hunger, -0.0625);
        assert_eq!(merged.pain, 0.25);
        assert_eq!(merged.extension, [0.0; 2]);
        let mixed = decode(&merge(None, Some(&next), 0.75, 0.25).unwrap());
        assert_eq!(mixed.hunger, 0.125);
        assert_eq!(mixed.pain, -0.125);
        assert_eq!(mixed.extension, [0.1875, 0.0]);
        assert!(merge(None, None, 0.5, 0.5).is_none());
        for invalid in [f32::NAN, -0.0, 1.01, -1.01, f32::INFINITY] {
            let mut words = *next;
            words[1] = invalid.to_bits();
            assert!(validate(&words).is_err());
        }
    }

    #[test]
    fn drive_rows_are_bounded_and_bound_to_the_context_digest() {
        let stride = crate::MEMORY_CONTEXT_V1_LANES_PER_CANDIDATE + N;
        let build = |values| {
            PerceptionContextBlock::try_new(
                crate::SchemaVersions::CURRENT.perception.raw(),
                PerceptionContextKind::ResearchDriveMemoryV1,
                values,
            )
        };
        let mut values = vec![0.0; 2 * stride];
        let empty = build(values.clone()).unwrap();
        values[2 * stride - 1] = -0.5;
        let context = build(values.clone()).unwrap();
        assert_ne!(context.canonical_digest(), empty.canonical_digest());
        let rows = context.research_drive_deltas().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], [0.0; N]);
        assert_eq!(rows[1][N - 1], -0.5);
        for bad in [f32::NAN, -1.1, f32::INFINITY] {
            values[2 * stride - 1] = bad;
            assert!(build(values.clone()).is_err());
        }
        assert!(build(vec![0.0; stride - 1]).is_err());
        assert!(build(vec![0.0; stride * (MAX_ACTION_CANDIDATES + 1)]).is_err());
        assert!(build(Vec::new()).is_err());
    }
}
