//! Bounded live values reused until the next recall, concept and topology updates.
//! These are acquired state. They never enter a founder's genome.
use super::*;
use crate::{
    CognitiveConceptView, CognitiveGapView, DriveSnapshot, NormalizedScalar, SensorProfileIdentity, TrackedObjectId,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RuntimeCognitionCheckpoint {
    pub recall: RuntimeMemoryRecallCache,
    pub summary: Option<(CognitiveConceptView, CognitiveGapView)>,
    pub object_evidence: BTreeMap<TrackedObjectId, (NormalizedScalar, NormalizedScalar)>,
    pub last_full_recall_tick: Option<Tick>,
    pub last_summary_tick: Option<Tick>,
    pub last_topology_tick: Option<Tick>,
    pub targets: Vec<TrackedObjectId>,
    pub drives: [f32; DriveSnapshot::CHANNEL_COUNT],
    pub force_refresh: bool,
}

impl RuntimeCognitionCheckpoint {
    pub fn profile(&self) -> Option<SensorProfileIdentity> {
        self.recall.profile
    }

    pub fn validate_for(&self, owner: OrganismId, tick: Tick) -> crate::ContractResult<()> {
        let bad = ContractError::InvalidMemoryQuery;
        owner.validate()?;
        bail_if!(
            [self.last_full_recall_tick, self.last_summary_tick, self.last_topology_tick]
                .into_iter()
                .flatten()
                .any(|t| t.raw() > tick.raw())
                || self.last_summary_tick.is_some() != self.summary.is_some()
                || self.targets.len() > crate::MAX_GROUNDED_OBJECT_SLOTS
                || self.object_evidence.len() > crate::MAX_GROUNDED_OBJECT_SLOTS
                || self.drives.iter().any(|d| !(0.0..=1.0).contains(d)),
            bad,
        );
        if let Some((concept, gap)) = &self.summary {
            concept.validate_contract()?;
            gap.validate_contract()?;
        }
        for id in self.targets.iter().chain(self.object_evidence.keys()) {
            id.validate()?;
        }
        let recall = &self.recall;
        let Some(profile) = recall.profile else {
            bail_if!(
                recall != &RuntimeMemoryRecallCache::default()
                    || self.last_full_recall_tick.is_some()
                    || self.summary.is_some()
                    || !self.targets.is_empty()
                    || !self.object_evidence.is_empty(),
                bad,
            );
            return Ok(());
        };
        profile.validate_contract()?;
        bail_if!(recall.owner != owner.raw(), ContractError::BrainOwnershipMismatch);
        bail_if!(
            recall.entries.len() > MAX_ACTION_CANDIDATES
                || recall.entries.len() != recall.attention.len()
                || self.last_full_recall_tick.is_none()
                || self.summary.is_none(),
            bad,
        );
        for (index, (entry, attention)) in recall.entries.iter().zip(&recall.attention).enumerate() {
            let key = entry.key;
            ActionId(key.action).validate()?;
            CandidateActionFamily::try_from_raw(key.family)?;
            if let Some(target) = key.target {
                target.validate()?;
            }
            if let Some(entity) = key.untracked_entity {
                entity.validate()?;
            }
            entry.context.validate_contract()?;
            if let Some(emission) = entry.social_emission {
                emission.validate_contract()?;
            }
            bail_if!(
                (key.target.is_some() && key.untracked_entity.is_some())
                    || usize::from(entry.context.candidate_index) != index
                    || *attention
                        != crate::memory_query::memory_attention_evidence_for_context(key.target, &entry.context)?,
                bad,
            );
        }
        Ok(())
    }
}
