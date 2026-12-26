//! Bounded live values reused until the next recall, concept and topology updates.
//! These are acquired state. They never enter a founder's genome.
use super::*;
use crate::{CognitiveConceptView, CognitiveGapView, DriveSnapshot, SensorProfileIdentity, TrackedObjectId};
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

    pub fn validate_for(&self, owner: OrganismId, tick: Tick) -> Result<(), ScaffoldContractError> {
        owner.validate()?;
        if [self.last_full_recall_tick, self.last_summary_tick, self.last_topology_tick]
            .into_iter()
            .flatten()
            .any(|t| t.raw() > tick.raw())
            || self.last_summary_tick.is_some() != self.summary.is_some()
            || self.targets.len() > crate::MAX_GROUNDED_OBJECT_SLOTS
            || self.object_evidence.len() > crate::MAX_GROUNDED_OBJECT_SLOTS
            || self.drives.iter().any(|d| !(0.0..=1.0).contains(d))
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        if let Some((concept, gap)) = &self.summary {
            concept.validate_contract()?;
            gap.validate_contract()?;
        }
        for id in self.targets.iter().chain(self.object_evidence.keys()) {
            id.validate()?;
        }
        let recall = &self.recall;
        let Some(profile) = recall.profile else {
            // A topology observation can precede the first intermittent recall.
            if recall != &RuntimeMemoryRecallCache::default()
                || self.last_full_recall_tick.is_some()
                || self.summary.is_some()
                || !self.targets.is_empty()
                || !self.object_evidence.is_empty()
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
            return Ok(());
        };
        profile.validate_contract()?;
        if recall.owner != owner.raw() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        if recall.entries.len() > MAX_ACTION_CANDIDATES
            || recall.entries.len() != recall.attention.len()
            || self.last_full_recall_tick.is_none()
            || self.summary.is_none()
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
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
            if (key.target.is_some() && key.untracked_entity.is_some())
                || usize::from(entry.context.candidate_index) != index
                || *attention != crate::memory_query::memory_attention_evidence_for_context(key.target, &entry.context)?
            {
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_before_first_recall_is_still_resume_state() {
        let owner = OrganismId(1);
        let cache = RuntimeCognitionCheckpoint {
            last_topology_tick: Some(Tick::ZERO),
            force_refresh: true,
            ..Default::default()
        };
        let json = serde_json::to_vec(&cache).unwrap();
        let recovered: RuntimeCognitionCheckpoint = serde_json::from_slice(&json).unwrap();
        recovered.validate_for(owner, Tick::ZERO).unwrap();
        assert_eq!(cache, recovered);
        let mut invalid = recovered.clone();
        invalid.drives[0] = f32::NAN;
        assert!(invalid.validate_for(owner, Tick::ZERO).is_err());
        invalid = recovered.clone();
        invalid.targets.push(TrackedObjectId::INVALID);
        assert!(invalid.validate_for(owner, Tick::ZERO).is_err());
        invalid = recovered;
        invalid.last_full_recall_tick = Some(Tick::ZERO);
        assert!(invalid.validate_for(owner, Tick::ZERO).is_err());
    }
}
