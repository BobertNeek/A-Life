//! Portable brain checkpoint modes.

use serde::{Deserialize, Serialize};

use crate::{
    ActionId, CandidateActionFamily, CandidateFeatureDigest, ContractError, ContractResult, PerceptionFrameDigest,
    Tick, Validate,
};

/// Declares which durable parts of a creature brain a checkpoint carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BrainCheckpointMode {
    /// Rebuild immutable genetic state and clear all acquired state.
    GeneticRebuild,
    /// Carry consolidated individual learning into a healthy founder body.
    DurableLearnedFounder,
    /// Restore every mutable field required for same-save continuation.
    ExactResume,
}

impl BrainCheckpointMode {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::GeneticRebuild => "genetic-rebuild",
            Self::DurableLearnedFounder => "durable-learned-founder",
            Self::ExactResume => "exact-resume",
        }
    }
    pub fn try_from_slug(value: &str) -> ContractResult<Self> {
        match value {
            "genetic-rebuild" => Ok(Self::GeneticRebuild),
            "durable-learned-founder" => Ok(Self::DurableLearnedFounder),
            "exact-resume" => Ok(Self::ExactResume),
            _ => Err(ContractError::InvalidId),
        }
    }
}

impl Validate for BrainCheckpointMode {
    fn validate_contract(&self) -> ContractResult<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingEligibilityCheckpoint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_selection: Option<crate::JointActionSelectionV1>,
    pub dispatch_generation: u64,
    pub originating_tick: Tick,
    pub frame_digest: PerceptionFrameDigest,
    pub active_activation_side: u8,
    pub candidate_index: u16,
    pub action_id: ActionId,
    pub action_family: CandidateActionFamily,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub active_eligibility_generation: u64,
    pub staging_eligibility_generation: u64,
}

impl PendingEligibilityCheckpoint {
    copy_getters! {
        joint_selection: Option<crate::JointActionSelectionV1>,
        dispatch_generation: u64,
        originating_tick: Tick,
        frame_digest: PerceptionFrameDigest,
        active_activation_side: u8,
        candidate_index: u16,
        action_id: ActionId,
        action_family: CandidateActionFamily,
        candidate_feature_digest: CandidateFeatureDigest,
        active_eligibility_generation: u64,
        staging_eligibility_generation: u64,
    }
    pub fn write_canonical(&self, d: &mut crate::CanonicalDigestBuilder) {
        d.write_u64(self.dispatch_generation);
        d.write_u64(self.originating_tick.raw());
        d.write_u64s(&self.frame_digest.0);
        d.write_u8(self.active_activation_side);
        d.write_u16(self.candidate_index);
        d.write_u32(self.action_id.raw());
        d.write_u8(self.action_family.raw());
        d.write_u64s(&self.candidate_feature_digest.0);
        d.write_u64s(&[self.active_eligibility_generation, self.staging_eligibility_generation]);
        if let Some(joint) = self.joint_selection {
            d.write_bytes(b"alife.pending-joint-action.v1");
            joint.write_canonical(d);
        }
    }

    pub fn validated(self) -> ContractResult<Self> {
        self.validate_contract()?;
        Ok(self)
    }
    pub fn with_joint_selection(mut self, joint: Option<crate::JointActionSelectionV1>) -> ContractResult<Self> {
        self.joint_selection = joint;
        self.validated()
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.action_id.validate()?;
        if usize::from(self.candidate_index) >= crate::MAX_ACTION_CANDIDATES {
            return Err(ContractError::LearningEvidenceMismatch);
        }
        if let Some(joint) = self.joint_selection {
            joint.validate()?;
            let slot = self.candidate_index.checked_add(1).ok_or(ContractError::LearningEvidenceMismatch)?;
            bail_if!(!joint.candidate_slots().contains(&slot), ContractError::LearningEvidenceMismatch);
        }
        crate::reject_if(
            self.dispatch_generation == 0
                || self.frame_digest == PerceptionFrameDigest([0; 4])
                || self.active_activation_side > 1
                || self.candidate_feature_digest == CandidateFeatureDigest([0; 2])
                || self.active_eligibility_generation == 0
                || Some(self.staging_eligibility_generation) != self.active_eligibility_generation.checked_add(1),
            ContractError::LearningEvidenceMismatch,
        )
    }
}
