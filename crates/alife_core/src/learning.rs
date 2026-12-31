//! Three-factor learning evidence and replay protection for sealed experience.
//!
//! GPU storage and weight updates live in `alife_gpu_backend`.

use serde::{de::Error as _, Deserialize, Deserializer, Serialize};

use crate::{
    require_current_version, ActionId, CandidateActionFamily, CandidateFeatureDigest, ContractError,
    ContractError::LearningEvidenceMismatch, ContractResult, ExperiencePatch, ExperiencePatchPhase,
    ExperienceSequenceId, NeuralReceptorClass, NeuralReceptorFrame, OrganismId, PerceptionFrameDigest, PhenotypeHash,
    PreActionBrainEvidence, SchemaKind, SchemaVersions, Tick, Validate,
};

pub const NEUROMODULATORY_LANE_COUNT: usize = 8;

fn validate_bounded_lanes(values: &[f32; NEUROMODULATORY_LANE_COUNT], bound: f32) -> ContractResult<()> {
    bail_if!(values.iter().any(|v| !v.is_finite()), ContractError::NonFiniteFloat);
    crate::reject_if(values.iter().any(|v| !(-bound..=bound).contains(v)), ContractError::ScalarOutOfRange)
}

/// Bounded biological and predictive evidence. No lane is a finished reward.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(transparent)]
pub struct NeuromodulatoryFrame {
    lanes: [f32; NEUROMODULATORY_LANE_COUNT],
}

impl NeuromodulatoryFrame {
    pub fn try_new(lanes: [f32; NEUROMODULATORY_LANE_COUNT]) -> ContractResult<Self> {
        validate_bounded_lanes(&lanes, 1.0)?;
        Ok(Self { lanes })
    }
    ref_getters! { lanes: &[f32; NEUROMODULATORY_LANE_COUNT] }
}

impl<'de> Deserialize<'de> for NeuromodulatoryFrame {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::try_new(<[f32; NEUROMODULATORY_LANE_COUNT]>::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

/// Heritable local projection from the shared lane frame into one third factor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(transparent)]
pub struct PlasticityReceptorProfile {
    weights: [f32; NEUROMODULATORY_LANE_COUNT],
}

impl PlasticityReceptorProfile {
    pub fn try_new(weights: [f32; NEUROMODULATORY_LANE_COUNT]) -> ContractResult<Self> {
        validate_bounded_lanes(&weights, 2.0)?;
        Ok(Self { weights })
    }
    ref_getters! { weights: &[f32; NEUROMODULATORY_LANE_COUNT] }
    pub fn project(&self, frame: &NeuromodulatoryFrame) -> ContractResult<f32> {
        let scale = self.weights.iter().map(|w| w.abs()).sum::<f32>();
        bail_if!(!scale.is_finite(), ContractError::NonFiniteFloat);
        if scale == 0.0 {
            return Ok(0.0);
        }
        let value = self.weights.iter().zip(frame.lanes).map(|(w, l)| w * l).sum::<f32>() / scale;
        bail_if!(!value.is_finite(), ContractError::NonFiniteFloat);
        Ok(value.clamp(-1.0, 1.0))
    }
}

impl<'de> Deserialize<'de> for PlasticityReceptorProfile {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::try_new(<[f32; NEUROMODULATORY_LANE_COUNT]>::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

impl NeuromodulatoryFrame {
    /// Construct a sample with the canonical bounded three-factor formula.
    pub fn from_components(
        prediction_residual: f32,
        pain: f32,
        homeostatic_improvement: f32,
        frustration: f32,
        novelty: f32,
    ) -> ContractResult<Self> {
        Self::try_new([prediction_residual, pain, homeostatic_improvement, frustration, novelty, 0.0, 0.0, 0.0])
    }
    pub const fn prediction_residual(self) -> f32 {
        self.lanes[0]
    }
    pub const fn pain(self) -> f32 {
        self.lanes[1]
    }
    pub const fn homeostatic_improvement(self) -> f32 {
        self.lanes[2]
    }
    pub const fn frustration(self) -> f32 {
        self.lanes[3]
    }
    pub const fn novelty(self) -> f32 {
        self.lanes[4]
    }
    pub fn with_biochemical_receptors(self, receptors: &NeuralReceptorFrame) -> ContractResult<Self> {
        receptors.validate_contract()?;
        let mut lanes = self.lanes;
        let appetitive = self.homeostatic_improvement().max(0.0);
        let aversive =
            (self.pain().max(0.0) + (-self.homeostatic_improvement()).max(0.0) + self.frustration().max(0.0))
                .clamp(0.0, 1.0);
        lanes[6] = appetitive * receptors.activation_for(NeuralReceptorClass::PlasticityAppetitive);
        lanes[7] = aversive * receptors.activation_for(NeuralReceptorClass::PlasticityAversive);
        Self::try_new(lanes)
    }
}

/// Compact outcome credit derived exclusively from one sealed neural patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutcomeCreditPacket {
    policy_backend: crate::PolicyBackend,
    schema_version: u16,
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    sequence_id: ExperienceSequenceId,
    originating_tick: Tick,
    outcome_tick: Tick,
    frame_digest: PerceptionFrameDigest,
    active_activation_side: u8,
    selected_candidate: u16,
    selected_family: CandidateActionFamily,
    selected_action: ActionId,
    candidate_feature_digest: CandidateFeatureDigest,
    dispatch_generation: u64,
    modulator: NeuromodulatoryFrame,
}

impl OutcomeCreditPacket {
    /// Derive credit while preserving its explicit neural execution domain.
    pub fn from_sealed_patch(patch: &ExperiencePatch) -> ContractResult<Self> {
        patch.validate_contract().map_err(|_| LearningEvidenceMismatch)?;
        Self::from_sealed_patch_runtime(patch)
    }

    /// Derive credit from an already-validated in-memory sealed patch.
    pub fn from_sealed_patch_runtime(patch: &ExperiencePatch) -> ContractResult<Self> {
        let err = LearningEvidenceMismatch;
        bail_if!(patch.header().phase != ExperiencePatchPhase::Sealed, err);
        let evidence = patch.decision().neural_evidence().map_err(|_| err)?;
        let pre_action_hash = match patch.pre_action().brain_evidence {
            PreActionBrainEvidence::NeuralClosedLoopGpu { phenotype_hash, frame_digest, .. }
            | PreActionBrainEvidence::NeuralClosedLoopCpu { phenotype_hash, frame_digest, .. }
                if frame_digest == evidence.frame_digest =>
            {
                phenotype_hash
            }
            _ => return Err(err),
        };
        bail_if!(
            pre_action_hash != evidence.phenotype_hash
                || patch.header().organism_id != patch.decision().organism_id
                || patch.header().organism_id != patch.outcome().organism_id
                || patch.header().sequence_id != patch.decision().sequence_id
                || patch.header().sequence_id != patch.outcome().sequence_id
                || patch.decision().selected_action.action_id != evidence.action_id
                || evidence.active_activation_side > 1
                || evidence.dispatch_generation == 0,
            err
        );
        let outcome = patch.outcome();
        let physiology = outcome.measured_physiology.as_ref().ok_or(err)?;
        let homeostatic_improvement =
            if crate::experience::failed_representative_with_sibling_benefit(patch.decision(), outcome) {
                physiology.homeostatic_improvement().min(0.0)
            } else {
                physiology.homeostatic_improvement()
            };
        let modulator = NeuromodulatoryFrame::from_components(
            outcome.prediction_error.raw(),
            physiology.aversive_value(),
            homeostatic_improvement,
            (outcome.frustration_delta.raw() * physiology.before.value_profile().disappointment).clamp(0.0, 1.0),
            0.0,
        )?;
        Ok(Self {
            policy_backend: patch.decision().policy_backend(),
            schema_version: SchemaVersions::CURRENT.learning.raw(),
            organism_id: patch.header().organism_id,
            phenotype_hash: evidence.phenotype_hash,
            sequence_id: patch.header().sequence_id,
            originating_tick: patch.header().world_tick,
            outcome_tick: outcome.outcome_tick,
            frame_digest: evidence.frame_digest,
            active_activation_side: evidence.active_activation_side,
            selected_candidate: evidence.candidate_index,
            selected_family: evidence.action_family,
            selected_action: evidence.action_id,
            candidate_feature_digest: evidence.candidate_feature_digest,
            dispatch_generation: evidence.dispatch_generation,
            modulator,
        })
    }
    copy_getters! {
        policy_backend: crate::PolicyBackend,
        schema_version: u16,
        organism_id: OrganismId,
        phenotype_hash: PhenotypeHash,
        sequence_id: ExperienceSequenceId,
        originating_tick: Tick,
        outcome_tick: Tick,
        frame_digest: PerceptionFrameDigest,
        active_activation_side: u8,
        selected_candidate: u16,
        selected_family: CandidateActionFamily,
        selected_action: ActionId,
        candidate_feature_digest: CandidateFeatureDigest,
        dispatch_generation: u64,
        modulator: NeuromodulatoryFrame,
    }
    pub fn with_biochemical_receptors(mut self, receptors: &NeuralReceptorFrame) -> ContractResult<Self> {
        bail_if!(
            receptors.source_tick.raw() < self.originating_tick.raw()
                || receptors.source_tick.raw() > self.outcome_tick.raw(),
            LearningEvidenceMismatch
        );
        self.modulator = self.modulator.with_biochemical_receptors(receptors)?;
        Ok(self)
    }
    pub const fn replay_key(&self) -> OutcomeCreditReplayKey {
        OutcomeCreditReplayKey {
            organism_id: self.organism_id,
            phenotype_hash: self.phenotype_hash,
            sequence_id: self.sequence_id,
        }
    }
}

/// Stable replay identity for an outcome-credit application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OutcomeCreditReplayKey {
    pub organism_id: OrganismId,
    pub phenotype_hash: PhenotypeHash,
    pub sequence_id: ExperienceSequenceId,
}

/// Single-use authorization returned by a read-only sequence preflight.
#[derive(Debug, PartialEq, Eq)]
pub struct LearningCommitToken {
    expected_previous: Option<OutcomeCreditReplayKey>,
    next: OutcomeCreditReplayKey,
}

/// Organism- and phenotype-bound replay guard for committed GPU learning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearningSequenceGuard {
    organism_id: OrganismId,
    phenotype_hash: PhenotypeHash,
    last_committed: Option<OutcomeCreditReplayKey>,
}

impl LearningSequenceGuard {
    pub const fn new(organism_id: OrganismId, phenotype_hash: PhenotypeHash) -> Self {
        Self { organism_id, phenotype_hash, last_committed: None }
    }
    pub fn restore_validated(
        organism_id: OrganismId,
        phenotype_hash: PhenotypeHash,
        last_committed: Option<OutcomeCreditReplayKey>,
    ) -> ContractResult<Self> {
        organism_id.validate()?;
        if let Some(last) = last_committed {
            last.sequence_id.validate()?;
            bail_if!(
                last.organism_id != organism_id || last.phenotype_hash != phenotype_hash,
                LearningEvidenceMismatch
            );
        }
        Ok(Self { organism_id, phenotype_hash, last_committed })
    }
    copy_getters! { last_committed: Option<OutcomeCreditReplayKey> }

    /// Rebind the current-policy replay cursor without forgetting any committed
    /// sequence. Prepare on a clone before an irreversible policy installation.
    pub fn rebind_phenotype(&mut self, expected: PhenotypeHash, next: PhenotypeHash) -> ContractResult<()> {
        self.organism_id.validate()?;
        bail_if!(
            self.phenotype_hash != expected
                || next == PhenotypeHash([0; 4])
                || self
                    .last_committed
                    .is_some_and(|last| last.organism_id != self.organism_id || last.phenotype_hash != expected),
            LearningEvidenceMismatch
        );
        if let Some(last) = &mut self.last_committed {
            last.phenotype_hash = next;
        }
        self.phenotype_hash = next;
        Ok(())
    }
    pub fn validate_next(&self, next: OutcomeCreditReplayKey) -> ContractResult<LearningCommitToken> {
        self.organism_id.validate()?;
        next.organism_id.validate()?;
        next.sequence_id.validate()?;
        bail_if!(
            next.organism_id != self.organism_id || next.phenotype_hash != self.phenotype_hash,
            LearningEvidenceMismatch
        );
        bail_if!(
            self.last_committed.is_some_and(|last| next.sequence_id.raw() <= last.sequence_id.raw()),
            ContractError::LearningReplayRejected
        );
        Ok(LearningCommitToken { expected_previous: self.last_committed, next })
    }
    pub fn commit_validated(&mut self, token: LearningCommitToken) -> ContractResult<()> {
        bail_if!(
            token.expected_previous != self.last_committed
                || token.next.organism_id != self.organism_id
                || token.next.phenotype_hash != self.phenotype_hash
                || self.last_committed.is_some_and(|last| token.next.sequence_id.raw() <= last.sequence_id.raw()),
            ContractError::LearningReplayRejected
        );
        token.next.sequence_id.validate()?;
        self.last_committed = Some(token.next);
        Ok(())
    }
}

/// Validate a packet's learning ABI before backend upload.
pub fn validate_outcome_credit_schema(packet: &OutcomeCreditPacket) -> ContractResult<()> {
    require_current_version(SchemaKind::Learning, packet.schema_version)
}
