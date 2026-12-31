//! Portable bounded sleep replay batches.

use serde::{Deserialize, Serialize};

use crate::{
    ActionId, BrainPhenotype, CandidateActionFamily, CandidateFeatureDigest, CanonicalDigestBuilder,
    CoactivationEvidence, ContractError, ContractResult, ExperienceSequenceId, NeuromodulatoryFrame,
    PerceptionFrameDigest, PredictionTargetReceipt, Tick, Validate,
};

pub const BOUNDED_REPLAY_BATCH_SCHEMA_VERSION: u16 = 1;
pub const MAX_SLEEP_TRANSACTION_EVENTS: u32 = 256;
// Standard2048 captures 128 replay events across 64 selected synapse spans.
pub const MAX_SLEEP_TRANSACTION_SAMPLES: u32 = 8_192;
const REPLAY_BATCH_DIGEST_DOMAIN: &[u8] = b"ALIFE-GPU-SLEEP-REPLAY-BATCH-V1";
const SLEEP_REPLAY_EVIDENCE_DIGEST_DOMAIN: &[u8] = b"ALIFE-SLEEP-REPLAY-EVIDENCE-V1";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SleepReplayEvent {
    pub sequence_id: ExperienceSequenceId,
    pub originating_tick: Tick,
    pub frame_digest: PerceptionFrameDigest,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub action_id: ActionId,
    pub family: CandidateActionFamily,
    pub modulator: NeuromodulatoryFrame,
}

impl SleepReplayEvent {
    fn validate_contract(&self) -> ContractResult<()> {
        self.sequence_id.validate()?;
        self.action_id.validate()?;
        crate::reject_if(
            self.frame_digest == PerceptionFrameDigest([0; 4])
                || self.candidate_feature_digest == CandidateFeatureDigest([0; 2])
                || self.modulator.lanes().iter().any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v)),
            ContractError::ConsolidationGenerationMismatch,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayEligibilitySample {
    pub event_index: u16,
    pub eligibility_q15: i16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplaySynapseSpan {
    pub local_synapse_id: u32,
    pub sample_start: u32,
    pub sample_count: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundedReplayBatch {
    pub schema_version: u16,
    pub events: Vec<SleepReplayEvent>,
    pub synapse_spans: Vec<ReplaySynapseSpan>,
    pub eligibility_samples: Vec<ReplayEligibilitySample>,
    pub canonical_digest: [u64; 4],
}

impl BoundedReplayBatch {
    /// Derive bounded growth proposals from eligible replay spans. The caller
    /// resolves local IDs against its active topology and may filter targets.
    pub fn structural_evidence(
        &self,
        phenotype: &BrainPhenotype,
        allow_fallback: bool,
        resolve: impl Fn(usize) -> Option<(u32, u32)>,
    ) -> Vec<CoactivationEvidence> {
        let plan = phenotype.cognitive_architecture();
        let gain = plan.structural_learning_gain();
        if gain == 0.0 {
            return Vec::new();
        }
        let budget = usize::from(plan.structural_candidate_budget());
        let active = self
            .synapse_spans
            .iter()
            .filter_map(|span| {
                let start = usize::try_from(span.sample_start).ok()?;
                let count = usize::try_from(span.sample_count).ok()?;
                let samples = self.eligibility_samples.get(start..start.checked_add(count)?)?;
                let eligibility =
                    samples.iter().map(|s| u32::from(s.eligibility_q15.unsigned_abs())).max().unwrap_or(0);
                let eligibility = (eligibility as f32 * gain).round() as u32;
                if eligibility == 0 {
                    return None;
                }
                let (source, target) = resolve(usize::try_from(span.local_synapse_id).ok()?)?;
                Some((source, target, eligibility))
            })
            .take(budget.max(2))
            .collect::<smallvec::SmallVec<[_; 32]>>();

        let Some(&(source, target, eligibility)) = active.first() else { return Vec::new() };
        let reach = if budget > crate::MAX_REPLAY_CAPTURE_SYNAPSES as usize { active.len() } else { 2 };
        let proposals = (1..reach)
            .flat_map(|distance| active.iter().zip(active.iter().skip(distance)))
            .take(budget)
            .map(|(a, b)| (a.0, b.1, a.2));
        let offsets = if allow_fallback { 8_u32 } else { 0 };
        let fallback = (1..=offsets).map(|offset| {
            let count = phenotype.neuron_count();
            (source, (target % count).wrapping_add(offset) % count, eligibility)
        });
        let mut missing: std::collections::BTreeSet<_> = proposals
            .clone()
            .chain(fallback.clone())
            .filter(|(from, to, _)| from != to)
            .map(|(from, to, _)| (from, to))
            .collect();
        for edge in phenotype.synapses() {
            missing.remove(&(edge.source(), edge.target()));
            if missing.is_empty() {
                return Vec::new();
            }
        }
        let evidence = |(source, target, eligibility)| {
            missing.contains(&(source, target)).then_some(CoactivationEvidence {
                region: 0,
                source,
                target,
                coactivation: 1,
                eligibility,
                concept_gap_support: 0,
            })
        };
        let mut result: Vec<_> = proposals.filter_map(evidence).collect();
        if result.is_empty() {
            result.extend(fallback.filter_map(evidence).take(1));
        }
        result
    }

    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(REPLAY_BATCH_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.try_write_seq(&self.events, |d, event| {
            event.validate_contract()?;
            d.write_u64s(&[event.sequence_id.raw(), event.originating_tick.raw()]);
            d.write_u64s(&event.frame_digest.0);
            d.write_u64s(&event.candidate_feature_digest.0);
            d.write_u32(event.action_id.0);
            d.write_u8(event.family.raw());
            let lanes = event.modulator.lanes();
            d.write_f32s(&lanes[..5])?;
            d.write_f32s(lanes)
        })?;
        d.write_seq(&self.synapse_spans, |d, s| {
            d.write_u32s(&[s.local_synapse_id, s.sample_start, s.sample_count, s.reserved]);
        });
        d.write_seq(&self.eligibility_samples, |d, s| {
            d.write_u16(s.event_index);
            d.write_i16(s.eligibility_q15);
        });
        Ok(d.finish256())
    }
    pub fn validate_contract(&self, max_events: u32, max_samples: u32, synapse_count: u32) -> ContractResult<()> {
        let err = ContractError::ConsolidationGenerationMismatch;
        bail_if!(
            self.schema_version != BOUNDED_REPLAY_BATCH_SCHEMA_VERSION
                || max_events == 0
                || max_events > 65_536
                || max_samples == 0
                || synapse_count == 0
                || self.events.len() > max_events as usize
                || self.events.len() > 65_536
                || self.eligibility_samples.len() > max_samples as usize
                || self.events.windows(2).any(|p| p[0].sequence_id.raw() >= p[1].sequence_id.raw())
                || self.synapse_spans.windows(2).any(|p| p[0].local_synapse_id >= p[1].local_synapse_id),
            err
        );
        let event_count = u32::try_from(self.events.len()).map_err(|_| err)?;
        let mut expected_sample_start = 0_u32;
        for span in &self.synapse_spans {
            bail_if!(
                span.local_synapse_id >= synapse_count
                    || span.reserved != 0
                    || span.sample_start != expected_sample_start
                    || span.sample_count != event_count,
                err
            );
            let start = usize::try_from(span.sample_start).map_err(|_| err)?;
            let end_u32 = span.sample_start.checked_add(span.sample_count).ok_or(err)?;
            let end = usize::try_from(end_u32).map_err(|_| err)?;
            let samples = self.eligibility_samples.get(start..end).ok_or(err)?;
            for (event_index, sample) in samples.iter().enumerate() {
                bail_if!(sample.event_index as usize != event_index || sample.eligibility_q15 == i16::MIN, err);
            }
            expected_sample_start = end_u32;
        }
        crate::reject_if(
            usize::try_from(expected_sample_start).ok() != Some(self.eligibility_samples.len())
                || self.canonical_digest != self.recompute_canonical_digest()?,
            err,
        )
    }
}

/// Finalized replay evidence joined to the grounded successor targets that
/// were produced by the waking action/outcome path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepReplayEvidence {
    pub batch: BoundedReplayBatch,
    pub prediction_targets: Vec<PredictionTargetReceipt>,
    pub canonical_digest: [u64; 4],
}

impl SleepReplayEvidence {
    pub fn new(batch: BoundedReplayBatch, prediction_targets: Vec<PredictionTargetReceipt>) -> ContractResult<Self> {
        let mut evidence = Self { batch, prediction_targets, canonical_digest: [0; 4] };
        evidence.canonical_digest = evidence.recompute_canonical_digest()?;
        evidence.validate_contract()?;
        Ok(evidence)
    }
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.batch.validate_contract(MAX_SLEEP_TRANSACTION_EVENTS, MAX_SLEEP_TRANSACTION_SAMPLES, u32::MAX)?;
        bail_if!(self.prediction_targets.len() != self.batch.events.len(), ContractError::InvalidDecisionEvidence);
        let mut digest = CanonicalDigestBuilder::new(SLEEP_REPLAY_EVIDENCE_DIGEST_DOMAIN);
        digest.write_u64_seq(&self.batch.canonical_digest);
        digest.write_sequence_len(self.prediction_targets.len());
        for target in &self.prediction_targets {
            digest.write_u64s(&target.canonical_digest()?);
        }
        Ok(digest.finish256())
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        let err = ContractError::InvalidDecisionEvidence;
        bail_if!(self.canonical_digest != self.recompute_canonical_digest()?, err);
        for (event, target) in self.batch.events.iter().zip(&self.prediction_targets) {
            target.validate_contract()?;
            bail_if!(
                target.experience_sequence != event.sequence_id
                    || target.decision != event.action_id
                    || target.source_digest != event.frame_digest.0
                    || target.world_tick.raw() < event.originating_tick.raw(),
                err
            );
        }
        Ok(())
    }
}

pub fn encode_replay_eligibility_q15(value: f32) -> ContractResult<i16> {
    bail_if!(!value.is_finite(), ContractError::NonFiniteFloat);
    Ok(((value.clamp(-1.0, 1.0) * 32_767.0).round() as i32).clamp(-32_767, 32_767) as i16)
}
