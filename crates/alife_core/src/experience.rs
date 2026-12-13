//! Causal three-phase ExperiencePatch and neural decision evidence.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use std::num::{NonZeroU32, NonZeroU64};

use crate::{
    ensure_current_version, validate_finite, validate_optional_target, ActionArbitrationTrace,
    ActionArbitrationTraceRef, ActionCandidate, ActionCommand, ActionDecision,
    ActionDecisionStatus, ActionProposal, ActionWtaResult, BiochemistryState, BodySnapshot,
    BrainClassId, BrainClassSpec, BrainGenome, BrainScaleTier, CandidateActionFamily,
    CandidateFeatureDigest, CandidateFeatureVector, CandidateObservationRef,
    CanonicalDigestBuilder, CognitiveContextFrame, CognitiveWorkReceipt, ConceptCellId, Confidence,
    DevelopmentState, DriveDelta, EndocrineDelta, EpisodicDecisionKeyV2, ExperienceSequenceId,
    FinalizedMemoryRecall, GenomeId, HomeostaticDelta, HomeostaticSnapshot, JointMotorCondition,
    LobeLayout, MeasuredChannelObservation, MemoryId, MotorChannel, MotorCommandBundle,
    NeuralActionSelection, NormalizedScalar, OrganismId, PerceptionBaseDigest, PerceptionFrame,
    PerceptionFrameDigest, PhenotypeHash, PolicyBackend, Pose, PredictionTargetReceipt,
    RankedActionProposal, RoutingMatrix, ScaffoldContractError, SchemaKind, SchemaVersions,
    SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensorySnapshot, SignedValence,
    TeacherPerceptionChannel, Tick, Validate, Vec3f, Velocity, WeightSplitContract, WorldEntityId,
    MAX_ACTION_CANDIDATES,
};

/// Cognitive-context experience extends the base header ABI; joint motor
/// outcomes use the following version.
pub const V11_EXPERIENCE_ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION + 1;
pub const V12_EXPERIENCE_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION + 1;

const V12_EXPERIENCE_PATCH_DIGEST_DOMAIN: &[u8] = b"ALIFE-V12-EXPERIENCE-PATCH";
const V12_CHANNEL_OUTCOMES_DIGEST_DOMAIN: &[u8] = b"ALIFE-V12-JOINT-CHANNEL-PHYSICAL-OUTCOMES";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExperiencePatchPhase {
    PreActionSnapshot,
    DecisionSnapshot,
    PostActionOutcome,
    Sealed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperiencePatchHeader {
    pub abi_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub world_tick: Tick,
    pub sensor_profile: SensorProfileProvenance,
    pub phase: ExperiencePatchPhase,
}

impl ExperiencePatchHeader {
    pub const ABI_VERSION: u16 = SchemaVersions::CURRENT.experience.0;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;

    pub fn new(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        sensor_profile: SensorProfileProvenance,
    ) -> Result<Self, ScaffoldContractError> {
        Self::for_phase(
            organism_id,
            sequence_id,
            world_tick,
            sensor_profile,
            ExperiencePatchPhase::PreActionSnapshot,
        )
    }

    pub fn for_phase(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        sensor_profile: SensorProfileProvenance,
        phase: ExperiencePatchPhase,
    ) -> Result<Self, ScaffoldContractError> {
        let header = Self {
            abi_version: Self::ABI_VERSION,
            organism_id,
            sequence_id,
            world_tick,
            sensor_profile,
            phase,
        };
        header.validate_contract()?;
        Ok(header)
    }

    pub fn for_v11_phase(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        sensor_profile: SensorProfileProvenance,
        phase: ExperiencePatchPhase,
    ) -> Result<Self, ScaffoldContractError> {
        let header = Self {
            abi_version: Self::V11_ABI_VERSION,
            organism_id,
            sequence_id,
            world_tick,
            sensor_profile,
            phase,
        };
        header.validate_contract()?;
        Ok(header)
    }

    pub fn for_v12_phase(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        sensor_profile: SensorProfileProvenance,
        phase: ExperiencePatchPhase,
    ) -> Result<Self, ScaffoldContractError> {
        let header = Self {
            abi_version: Self::V12_ABI_VERSION,
            organism_id,
            sequence_id,
            world_tick,
            sensor_profile,
            phase,
        };
        header.validate_contract()?;
        Ok(header)
    }
}

impl Validate for ExperiencePatchHeader {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_experience_abi(self.abi_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.sensor_profile.validate_contract()?;
        if self.sensor_profile.source_tick != self.world_tick {
            return Err(ScaffoldContractError::SensorProfileMismatch);
        }
        Ok(())
    }
}

fn validate_experience_abi(actual: u16) -> Result<(), ScaffoldContractError> {
    if actual == ExperiencePatchHeader::ABI_VERSION
        || actual == V11_EXPERIENCE_ABI_VERSION
        || actual == V12_EXPERIENCE_ABI_VERSION
    {
        Ok(())
    } else {
        ensure_current_version(SchemaKind::Experience, actual)
    }
}

fn is_v11_abi(actual: u16) -> bool {
    actual == V11_EXPERIENCE_ABI_VERSION
}

fn is_v12_abi(actual: u16) -> bool {
    actual == V12_EXPERIENCE_ABI_VERSION
}

fn is_v11_or_v12_abi(actual: u16) -> bool {
    is_v11_abi(actual) || is_v12_abi(actual)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryExpectancySnapshot {
    pub expected_valence: SignedValence,
    pub predicted_drive_delta: DriveDelta,
    pub affordance_bias: NormalizedScalar,
    pub danger_bias: NormalizedScalar,
    pub safety_bias: NormalizedScalar,
    pub salience_hint: NormalizedScalar,
}

impl MemoryExpectancySnapshot {
    pub const fn neutral() -> Self {
        Self {
            expected_valence: SignedValence(0.0),
            predicted_drive_delta: DriveDelta::zero(),
            affordance_bias: NormalizedScalar(0.0),
            danger_bias: NormalizedScalar(0.0),
            safety_bias: NormalizedScalar(0.0),
            salience_hint: NormalizedScalar(0.0),
        }
    }
}

impl Validate for MemoryExpectancySnapshot {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        SignedValence::new(self.expected_valence.raw())?;
        self.predicted_drive_delta.validate_contract()?;
        NormalizedScalar::new(self.affordance_bias.raw())?;
        NormalizedScalar::new(self.danger_bias.raw())?;
        NormalizedScalar::new(self.safety_bias.raw())?;
        NormalizedScalar::new(self.salience_hint.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvidenceKind {
    NeuralClosedLoopGpu,
    HeuristicBaseline,
    NeuralClosedLoopCpu,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeuristicPreActionEvidence {
    pub baseline_schema_version: u16,
    pub brain_class_id: BrainClassId,
    pub brain_scale_tier: BrainScaleTier,
    pub brain_neuron_count: u32,
    pub max_active_synapses: u32,
    pub max_active_microtiles: u32,
    pub routing_schema_version: u16,
    pub lobe_layout: LobeLayout,
    pub routing_matrix: RoutingMatrix,
    pub weight_split: WeightSplitContract,
    pub memory_expectancy: MemoryExpectancySnapshot,
}

impl HeuristicPreActionEvidence {
    pub const SCHEMA_VERSION: u16 = 1;
}

impl Validate for HeuristicPreActionEvidence {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.baseline_schema_version != Self::SCHEMA_VERSION {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        self.brain_class_id.validate()?;
        ensure_current_version(SchemaKind::NeuralProjection, self.routing_schema_version)?;
        self.lobe_layout
            .validate_for_neuron_count(self.brain_neuron_count)?;
        self.routing_matrix.validate_for_layout(&self.lobe_layout)?;
        self.weight_split.validate_contract()?;
        self.memory_expectancy.validate_contract()?;
        if self.max_active_synapses == 0
            || self.max_active_microtiles == 0
            || self.weight_split.genetic_fixed.descriptor.brain_class_id != self.brain_class_id
            || self
                .weight_split
                .lifetime_consolidated
                .descriptor
                .brain_class_id
                != self.brain_class_id
            || self.weight_split.h_operational.descriptor.brain_class_id != self.brain_class_id
            || self.weight_split.h_shadow.descriptor.brain_class_id != self.brain_class_id
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PreActionBrainEvidence {
    NeuralClosedLoopGpu {
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        sensor_profile: SensorProfile,
        base_digest: PerceptionBaseDigest,
        frame_digest: PerceptionFrameDigest,
    },
    HeuristicBaseline {
        baseline_schema_version: u16,
    },
    NeuralClosedLoopCpu {
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        sensor_profile: SensorProfile,
        base_digest: PerceptionBaseDigest,
        frame_digest: PerceptionFrameDigest,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreActionSnapshot {
    pub abi_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub tick: Tick,
    pub genome_id: GenomeId,
    pub genome_schema_version: u16,
    pub development_state: DevelopmentState,
    pub brain_evidence: PreActionBrainEvidence,
    perception: PerceptionFrame,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    heuristic_evidence: Option<HeuristicPreActionEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cognitive_context: Option<CognitiveContextFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_target: Option<PredictionTargetReceipt>,
}

impl PreActionSnapshot {
    /// The same causal perception contract with explicit CPU execution provenance.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cpu_neural_frame(
        sequence_id: ExperienceSequenceId,
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        genome_id: GenomeId,
        genome_schema_version: u16,
        development_state: DevelopmentState,
        perception: PerceptionFrame,
    ) -> Result<Self, ScaffoldContractError> {
        let evidence = PreActionBrainEvidence::NeuralClosedLoopCpu {
            capacity_class_id,
            phenotype_hash,
            sensor_profile: perception.sensor_profile(),
            base_digest: perception.base_digest(),
            frame_digest: perception.frame_digest(),
        };
        let mut snapshot = Self::from_neural_frame(
            sequence_id,
            capacity_class_id,
            phenotype_hash,
            genome_id,
            genome_schema_version,
            development_state,
            perception,
        )?;
        snapshot.brain_evidence = evidence;
        snapshot.validate_contract()?;
        Ok(snapshot)
    }
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;

    #[allow(clippy::too_many_arguments)]
    pub fn from_neural_frame(
        sequence_id: ExperienceSequenceId,
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        genome_id: GenomeId,
        genome_schema_version: u16,
        development_state: DevelopmentState,
        perception: PerceptionFrame,
    ) -> Result<Self, ScaffoldContractError> {
        perception.validate_contract()?;
        let snapshot = Self {
            abi_version: Self::ABI_VERSION,
            organism_id: perception.organism_id(),
            sequence_id,
            tick: perception.tick(),
            genome_id,
            genome_schema_version,
            development_state,
            brain_evidence: PreActionBrainEvidence::NeuralClosedLoopGpu {
                capacity_class_id,
                phenotype_hash,
                sensor_profile: perception.sensor_profile(),
                base_digest: perception.base_digest(),
                frame_digest: perception.frame_digest(),
            },
            perception,
            heuristic_evidence: None,
            cognitive_context: None,
            prediction_target: None,
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_heuristic_frame(
        sequence_id: ExperienceSequenceId,
        perception: PerceptionFrame,
        brain_class: BrainClassSpec,
        genome: BrainGenome,
        development_state: DevelopmentState,
        weight_split: WeightSplitContract,
        memory_expectancy: MemoryExpectancySnapshot,
    ) -> Result<Self, ScaffoldContractError> {
        let heuristic_evidence = HeuristicPreActionEvidence {
            baseline_schema_version: HeuristicPreActionEvidence::SCHEMA_VERSION,
            brain_class_id: brain_class.id,
            brain_scale_tier: brain_class.tier,
            brain_neuron_count: brain_class.neuron_count,
            max_active_synapses: brain_class.max_active_synapses,
            max_active_microtiles: brain_class.max_active_microtiles,
            routing_schema_version: brain_class.routing_schema_version,
            lobe_layout: brain_class.lobe_layout,
            routing_matrix: brain_class.routing_matrix,
            weight_split,
            memory_expectancy,
        };
        Self::from_heuristic_components(
            sequence_id,
            perception,
            genome.id,
            genome.schema_version,
            development_state,
            heuristic_evidence,
        )
    }

    fn from_heuristic_components(
        sequence_id: ExperienceSequenceId,
        perception: PerceptionFrame,
        genome_id: GenomeId,
        genome_schema_version: u16,
        development_state: DevelopmentState,
        heuristic_evidence: HeuristicPreActionEvidence,
    ) -> Result<Self, ScaffoldContractError> {
        perception.validate_contract()?;
        heuristic_evidence.validate_contract()?;
        let baseline_schema_version = heuristic_evidence.baseline_schema_version;
        let snapshot = Self {
            abi_version: Self::ABI_VERSION,
            organism_id: perception.organism_id(),
            sequence_id,
            tick: perception.tick(),
            genome_id,
            genome_schema_version,
            development_state,
            brain_evidence: PreActionBrainEvidence::HeuristicBaseline {
                baseline_schema_version,
            },
            perception,
            heuristic_evidence: Some(heuristic_evidence),
            cognitive_context: None,
            prediction_target: None,
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    pub const fn perception(&self) -> &PerceptionFrame {
        &self.perception
    }

    pub fn with_v11_context(
        self,
        cognitive_context: CognitiveContextFrame,
        prediction_target: PredictionTargetReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        self.with_versioned_context(cognitive_context, prediction_target, Self::V11_ABI_VERSION)
    }

    pub fn with_v12_context(
        self,
        cognitive_context: CognitiveContextFrame,
        prediction_target: PredictionTargetReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        self.with_versioned_context(cognitive_context, prediction_target, Self::V12_ABI_VERSION)
    }

    fn with_versioned_context(
        mut self,
        cognitive_context: CognitiveContextFrame,
        prediction_target: PredictionTargetReceipt,
        abi_version: u16,
    ) -> Result<Self, ScaffoldContractError> {
        cognitive_context.validate_contract()?;
        prediction_target.validate_contract()?;
        self.abi_version = abi_version;
        self.cognitive_context = Some(cognitive_context);
        self.prediction_target = Some(prediction_target);
        self.validate_contract_inner(false)?;
        Ok(self)
    }

    fn with_versioned_context_validated(
        mut self,
        cognitive_context: CognitiveContextFrame,
        prediction_target: PredictionTargetReceipt,
        abi_version: u16,
    ) -> Result<Self, ScaffoldContractError> {
        #[cfg(debug_assertions)]
        {
            cognitive_context.validate_contract()?;
            prediction_target.validate_contract()?;
        }
        self.abi_version = abi_version;
        self.cognitive_context = Some(cognitive_context);
        self.prediction_target = Some(prediction_target);
        self.validate_contract_inner(false)?;
        Ok(self)
    }

    pub fn body(&self) -> BodySnapshot {
        self.perception.body()
    }

    pub fn homeostasis(&self) -> &HomeostaticSnapshot {
        self.perception.homeostasis()
    }

    pub fn sensory(&self) -> &SensorySnapshot {
        self.perception.sensory()
    }

    pub fn base_digest(&self) -> Result<PerceptionBaseDigest, ScaffoldContractError> {
        self.validate_contract()?;
        Ok(self.perception.base_digest())
    }

    pub fn frame_digest(&self) -> Result<PerceptionFrameDigest, ScaffoldContractError> {
        self.validate_contract()?;
        Ok(self.perception.frame_digest())
    }

    pub const fn evidence_kind(&self) -> EvidenceKind {
        match self.brain_evidence {
            PreActionBrainEvidence::NeuralClosedLoopGpu { .. } => EvidenceKind::NeuralClosedLoopGpu,
            PreActionBrainEvidence::NeuralClosedLoopCpu { .. } => EvidenceKind::NeuralClosedLoopCpu,
            PreActionBrainEvidence::HeuristicBaseline { .. } => EvidenceKind::HeuristicBaseline,
        }
    }

    pub const fn policy_backend(&self) -> PolicyBackend {
        match self.evidence_kind() {
            EvidenceKind::NeuralClosedLoopGpu => PolicyBackend::NeuralClosedLoopGpu,
            EvidenceKind::NeuralClosedLoopCpu => PolicyBackend::NeuralClosedLoopCpu,
            EvidenceKind::HeuristicBaseline => PolicyBackend::HeuristicBaseline,
        }
    }

    pub fn heuristic_evidence(&self) -> Result<&HeuristicPreActionEvidence, ScaffoldContractError> {
        if !matches!(
            self.brain_evidence,
            PreActionBrainEvidence::HeuristicBaseline { .. }
        ) {
            return Err(ScaffoldContractError::EvidenceKindMismatch);
        }
        self.heuristic_evidence
            .as_ref()
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)
    }

    pub fn brain_class_id(&self) -> Result<BrainClassId, ScaffoldContractError> {
        match self.brain_evidence {
            PreActionBrainEvidence::NeuralClosedLoopGpu {
                capacity_class_id, ..
            }
            | PreActionBrainEvidence::NeuralClosedLoopCpu {
                capacity_class_id, ..
            } => Ok(capacity_class_id),
            PreActionBrainEvidence::HeuristicBaseline { .. } => {
                Ok(self.heuristic_evidence()?.brain_class_id)
            }
        }
    }
}

impl PreActionSnapshot {
    fn validate_contract_inner(
        &self,
        validate_cognitive_parts: bool,
    ) -> Result<(), ScaffoldContractError> {
        validate_experience_abi(self.abi_version)?;
        ensure_current_version(SchemaKind::Genome, self.genome_schema_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.genome_id.validate()?;
        self.development_state.validate_contract()?;
        self.perception.validate_contract()?;
        if self.development_state.genome_id != self.genome_id
            || self.organism_id != self.perception.organism_id()
            || self.tick != self.perception.tick()
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        match (&self.cognitive_context, &self.prediction_target) {
            (Some(context), Some(prediction)) => {
                if validate_cognitive_parts {
                    context.validate_contract()?;
                    prediction.validate_contract()?;
                }
                if !is_v11_or_v12_abi(self.abi_version)
                    || context.organism_id != self.organism_id
                    || context.sequence_id != self.sequence_id
                    || context.world_tick != self.tick
                    || prediction.organism_id != self.organism_id
                    || prediction.experience_sequence != self.sequence_id
                    || prediction.world_tick != self.tick
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
            (None, None) if self.abi_version == ExperiencePatchHeader::ABI_VERSION => {}
            _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
        }
        match self.brain_evidence {
            PreActionBrainEvidence::NeuralClosedLoopGpu {
                capacity_class_id,
                sensor_profile,
                base_digest,
                frame_digest,
                ..
            }
            | PreActionBrainEvidence::NeuralClosedLoopCpu {
                capacity_class_id,
                sensor_profile,
                base_digest,
                frame_digest,
                ..
            } => {
                capacity_class_id.validate()?;
                if self.heuristic_evidence.is_some()
                    || sensor_profile != self.perception.sensor_profile()
                    || base_digest != self.perception.base_digest()
                    || frame_digest != self.perception.frame_digest()
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
            PreActionBrainEvidence::HeuristicBaseline {
                baseline_schema_version,
            } => {
                let evidence = self.heuristic_evidence()?;
                evidence.validate_contract()?;
                if baseline_schema_version != evidence.baseline_schema_version {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
        }
        Ok(())
    }
}

impl Validate for PreActionSnapshot {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.validate_contract_inner(true)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeuristicDecisionEvidence {
    pub baseline_schema_version: u16,
    pub proposals: Vec<ActionProposal>,
    pub rejected_top_proposal: Option<RankedActionProposal>,
    pub ranked_top_proposals: Vec<RankedActionProposal>,
    pub arbitration_trace: ActionArbitrationTrace,
    pub status: ActionDecisionStatus,
}

impl HeuristicDecisionEvidence {
    pub const SCHEMA_VERSION: u16 = 1;
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralDecisionEvidence {
    pub phenotype_hash: PhenotypeHash,
    pub dispatch_generation: u64,
    pub base_digest: PerceptionBaseDigest,
    pub frame_digest: PerceptionFrameDigest,
    pub active_activation_side: u8,
    pub candidate_index: u16,
    pub action_id: crate::ActionId,
    pub action_family: CandidateActionFamily,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub logit: f32,
    pub confidence: Confidence,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)] // Preserve the public unboxed representation.
pub enum DecisionEvidence {
    NeuralClosedLoopGpu(NeuralDecisionEvidence),
    HeuristicBaseline(HeuristicDecisionEvidence),
    NeuralClosedLoopCpu(NeuralDecisionEvidence),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkbenchDecisionRowSeal {
    pub backend_instance_id: NonZeroU64,
    pub handle_generation: NonZeroU32,
}

fn reject_workbench_seal<S: serde::Serializer>(
    _: &Option<WorkbenchDecisionRowSeal>,
    _: S,
) -> Result<S::Ok, S::Error> {
    Err(serde::ser::Error::custom(
        "workbench decision rows are process-local",
    ))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecisionSnapshot {
    pub abi_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub decision_tick: Tick,
    pub action_abi_version: u16,
    pub selected_action: ActionCommand,
    pub confidence: Confidence,
    pub evidence: DecisionEvidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    episodic_key: Option<EpisodicDecisionKeyV2>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_bundle: Option<MotorCommandBundle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_target: Option<PredictionTargetReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cognitive_work: Option<CognitiveWorkReceipt>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "reject_workbench_seal"
    )]
    workbench_row_seal: Option<WorkbenchDecisionRowSeal>,
}

impl<'de> Deserialize<'de> for DecisionSnapshot {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            abi_version: u16,
            organism_id: OrganismId,
            sequence_id: ExperienceSequenceId,
            decision_tick: Tick,
            action_abi_version: u16,
            selected_action: ActionCommand,
            confidence: Confidence,
            evidence: DecisionEvidence,
            #[serde(default)]
            episodic_key: Option<EpisodicDecisionKeyV2>,
            #[serde(default)]
            selected_bundle: Option<MotorCommandBundle>,
            #[serde(default)]
            prediction_target: Option<PredictionTargetReceipt>,
            #[serde(default)]
            cognitive_work: Option<CognitiveWorkReceipt>,
            #[serde(default)]
            workbench_row_seal: Option<serde::de::IgnoredAny>,
        }

        let wire = Wire::deserialize(deserializer)?;
        if wire.workbench_row_seal.is_some() {
            return Err(D::Error::custom(
                "workbench decision rows are process-local",
            ));
        }
        let snapshot = Self {
            abi_version: wire.abi_version,
            organism_id: wire.organism_id,
            sequence_id: wire.sequence_id,
            decision_tick: wire.decision_tick,
            action_abi_version: wire.action_abi_version,
            selected_action: wire.selected_action,
            confidence: wire.confidence,
            evidence: wire.evidence,
            episodic_key: wire.episodic_key,
            selected_bundle: wire.selected_bundle,
            prediction_target: wire.prediction_target,
            cognitive_work: wire.cognitive_work,
            workbench_row_seal: None,
        };
        snapshot.validate_contract().map_err(D::Error::custom)?;
        Ok(snapshot)
    }
}

impl DecisionSnapshot {
    pub fn with_workbench_row_seal(mut self, seal: WorkbenchDecisionRowSeal) -> Self {
        self.workbench_row_seal = Some(seal);
        self
    }

    pub const fn workbench_row_seal(&self) -> Option<WorkbenchDecisionRowSeal> {
        self.workbench_row_seal
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_cpu_neural_selection(
        sequence_id: ExperienceSequenceId,
        phenotype_hash: PhenotypeHash,
        dispatch_generation: u64,
        active_activation_side: u8,
        frame: &PerceptionFrame,
        selection: NeuralActionSelection,
        command: ActionCommand,
    ) -> Result<Self, ScaffoldContractError> {
        let mut snapshot = Self::from_neural_selection(
            sequence_id,
            phenotype_hash,
            dispatch_generation,
            active_activation_side,
            frame,
            selection,
            command,
        )?;
        let DecisionEvidence::NeuralClosedLoopGpu(evidence) = snapshot.evidence else {
            unreachable!()
        };
        snapshot.evidence = DecisionEvidence::NeuralClosedLoopCpu(evidence);
        snapshot.validate_contract()?;
        Ok(snapshot)
    }
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;

    pub fn from_action_decision(
        sequence_id: ExperienceSequenceId,
        decision_tick: Tick,
        proposals: Vec<ActionProposal>,
        decision: ActionDecision,
    ) -> Result<Self, ScaffoldContractError> {
        let snapshot = Self {
            abi_version: Self::ABI_VERSION,
            organism_id: decision.selected.organism_id,
            sequence_id,
            decision_tick,
            action_abi_version: ActionCommand::ABI_VERSION,
            confidence: decision.selected.confidence,
            selected_action: decision.selected,
            evidence: DecisionEvidence::HeuristicBaseline(HeuristicDecisionEvidence {
                baseline_schema_version: HeuristicDecisionEvidence::SCHEMA_VERSION,
                proposals,
                rejected_top_proposal: decision.rejected_top_proposal,
                ranked_top_proposals: decision.ranked_top_proposals,
                arbitration_trace: decision.trace,
                status: decision.status,
            }),
            episodic_key: None,
            selected_bundle: None,
            prediction_target: None,
            cognitive_work: None,
            workbench_row_seal: None,
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_neural_selection(
        sequence_id: ExperienceSequenceId,
        phenotype_hash: PhenotypeHash,
        dispatch_generation: u64,
        active_activation_side: u8,
        frame: &PerceptionFrame,
        selection: NeuralActionSelection,
        command: ActionCommand,
    ) -> Result<Self, ScaffoldContractError> {
        frame.validate_contract()?;
        selection.validate_contract()?;
        sequence_id.validate()?;
        command.validate_contract()?;
        if dispatch_generation == 0 || active_activation_side > 1 {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let candidate = frame
            .candidates()
            .get(usize::from(selection.candidate_index))
            .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        if candidate.candidate_index != selection.candidate_index
            || command.organism_id != frame.organism_id()
            || command.action_id != candidate.action_id
            || command.kind != candidate.kind
            || command.target_entity != candidate.target.entity
            || !same_optional_vec3_bits(command.target_position, candidate.target.position)
            || command.intensity.raw() != 1.0
            || command.duration_ticks != candidate.min_duration
            || !same_f32_bits(command.confidence.raw(), selection.confidence.raw())
            || command.source_mask != 0
            || command.teacher_lesson.is_some()
            || command.motor_payload.is_some()
            || command.arbitration_trace.is_some()
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let snapshot = Self {
            abi_version: Self::ABI_VERSION,
            organism_id: frame.organism_id(),
            sequence_id,
            decision_tick: frame.tick(),
            action_abi_version: ActionCommand::ABI_VERSION,
            selected_action: command,
            confidence: selection.confidence,
            evidence: DecisionEvidence::NeuralClosedLoopGpu(NeuralDecisionEvidence {
                phenotype_hash,
                dispatch_generation,
                base_digest: frame.base_digest(),
                frame_digest: frame.frame_digest(),
                active_activation_side,
                candidate_index: selection.candidate_index,
                action_id: candidate.action_id,
                action_family: candidate.family,
                candidate_feature_digest: candidate.feature_digest()?,
                logit: selection.logit,
                confidence: selection.confidence,
            }),
            episodic_key: None,
            selected_bundle: None,
            prediction_target: None,
            cognitive_work: None,
            workbench_row_seal: None,
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    pub fn from_v11_bundle(
        sequence_id: ExperienceSequenceId,
        bundle: MotorCommandBundle,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        bundle.validate_contract()?;
        prediction_target.validate_contract()?;
        cognitive_work.validate_contract()?;
        if bundle.sequence_id != sequence_id
            || prediction_target.organism_id != bundle.organism_id
            || prediction_target.experience_sequence != sequence_id
            || prediction_target.world_tick != bundle.tick
            || prediction_target.decision.raw() == 0
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let selected_action = legacy_action_for_bundle(&bundle, prediction_target.decision)?;
        let snapshot = Self {
            abi_version: V11_EXPERIENCE_ABI_VERSION,
            organism_id: bundle.organism_id,
            sequence_id,
            decision_tick: bundle.tick,
            action_abi_version: ActionCommand::ABI_VERSION,
            confidence: bundle
                .channels
                .iter()
                .map(|command| command.confidence.raw())
                .reduce(f32::min)
                .map_or_else(|| Confidence::new(0.0), Confidence::new)?,
            selected_action,
            evidence: DecisionEvidence::HeuristicBaseline(HeuristicDecisionEvidence {
                baseline_schema_version: HeuristicDecisionEvidence::SCHEMA_VERSION,
                proposals: Vec::new(),
                rejected_top_proposal: None,
                ranked_top_proposals: Vec::new(),
                arbitration_trace: v11_compatibility_trace(),
                status: ActionDecisionStatus::FallbackSelected,
            }),
            episodic_key: None,
            selected_bundle: Some(bundle),
            prediction_target: Some(prediction_target),
            cognitive_work: Some(cognitive_work),
            workbench_row_seal: None,
        };
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    pub fn from_v12_bundle(
        sequence_id: ExperienceSequenceId,
        bundle: MotorCommandBundle,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        let mut snapshot =
            Self::from_v11_bundle(sequence_id, bundle, prediction_target, cognitive_work)?;
        snapshot.abi_version = Self::V12_ABI_VERSION;
        snapshot.validate_contract()?;
        Ok(snapshot)
    }

    pub const fn evidence_kind(&self) -> EvidenceKind {
        match self.evidence {
            DecisionEvidence::NeuralClosedLoopGpu(_) => EvidenceKind::NeuralClosedLoopGpu,
            DecisionEvidence::NeuralClosedLoopCpu(_) => EvidenceKind::NeuralClosedLoopCpu,
            DecisionEvidence::HeuristicBaseline(_) => EvidenceKind::HeuristicBaseline,
        }
    }

    pub const fn policy_backend(&self) -> PolicyBackend {
        match self.evidence_kind() {
            EvidenceKind::NeuralClosedLoopGpu => PolicyBackend::NeuralClosedLoopGpu,
            EvidenceKind::NeuralClosedLoopCpu => PolicyBackend::NeuralClosedLoopCpu,
            EvidenceKind::HeuristicBaseline => PolicyBackend::HeuristicBaseline,
        }
    }

    pub fn neural_evidence(&self) -> Result<&NeuralDecisionEvidence, ScaffoldContractError> {
        match &self.evidence {
            DecisionEvidence::NeuralClosedLoopGpu(evidence)
            | DecisionEvidence::NeuralClosedLoopCpu(evidence) => Ok(evidence),
            DecisionEvidence::HeuristicBaseline(_) => {
                Err(ScaffoldContractError::EvidenceKindMismatch)
            }
        }
    }

    pub fn heuristic_evidence(&self) -> Result<&HeuristicDecisionEvidence, ScaffoldContractError> {
        match &self.evidence {
            DecisionEvidence::HeuristicBaseline(evidence) => Ok(evidence),
            DecisionEvidence::NeuralClosedLoopGpu(_) | DecisionEvidence::NeuralClosedLoopCpu(_) => {
                Err(ScaffoldContractError::EvidenceKindMismatch)
            }
        }
    }

    pub fn with_finalized_memory_recall(
        mut self,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        selected_candidate_index: u16,
    ) -> Result<Self, ScaffoldContractError> {
        self.validate_contract()?;
        recall.validate_for_frame(frame)?;
        if self.episodic_key.is_some() {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let evidence = self.neural_evidence()?;
        if selected_candidate_index != evidence.candidate_index {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        let index = usize::from(selected_candidate_index);
        let candidate = frame
            .candidates()
            .get(index)
            .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
        let key = recall
            .candidate_keys()
            .get(index)
            .ok_or(ScaffoldContractError::InvalidMemoryQuery)?;
        key.validate_contract()?;
        key.query().validate_against_frame(frame, candidate)?;
        if candidate.candidate_index != selected_candidate_index
            || key.query().organism_id() != frame.organism_id()
            || key.query().tick() != frame.tick()
            || key.query().profile() != frame.profile_provenance().identity()
            || key.query().action_id() != evidence.action_id
            || key.query().action_kind() != candidate.kind
            || key.query().action_family() != evidence.action_family
            || key.query().candidate_feature_digest() != evidence.candidate_feature_digest
            || key.query().base_frame_digest() != evidence.base_digest
            || key.retrieval_context_digest() != frame.context().canonical_digest()
            || key.final_frame_digest() != evidence.frame_digest
            || recall.base_frame_digest() != evidence.base_digest
            || recall.context_digest() != frame.context().canonical_digest()
            || recall.final_frame_digest() != evidence.frame_digest
        {
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        self.episodic_key = Some(key.clone());
        self.validate_contract()?;
        Ok(self)
    }

    pub const fn episodic_key(&self) -> Option<&EpisodicDecisionKeyV2> {
        self.episodic_key.as_ref()
    }
}

fn v11_compatibility_trace() -> ActionArbitrationTrace {
    ActionArbitrationTrace {
        trace_ref: ActionArbitrationTraceRef(1),
        inhibition_inputs: Vec::new(),
        inhibition_outputs: Vec::new(),
        wta_result: ActionWtaResult {
            selected_proposal_index: None,
            selected_action_id: None,
            selected_score: 0.0,
        },
        score_threshold: 0.0,
        confidence_threshold: 0.0,
        tied_proposal_indices: Vec::new(),
        suppressed_proposals: Vec::new(),
        tie_breaker_seed: 0,
        tie_breaker_index: None,
    }
}

fn legacy_action_for_bundle(
    bundle: &MotorCommandBundle,
    action_id: crate::ActionId,
) -> Result<ActionCommand, ScaffoldContractError> {
    let command = bundle
        .channels
        .iter()
        .find(|command| command.primitive == action_id)
        .or_else(|| bundle.channels.first());
    let (kind, target, intensity, duration_ticks, confidence) = match command {
        Some(command) => {
            let kind = match command.channel {
                MotorChannel::Locomotion => crate::ActionKind::Move,
                MotorChannel::Orientation => crate::ActionKind::Inspect,
                MotorChannel::Manipulation => crate::ActionKind::Interact,
                MotorChannel::Vocal => crate::ActionKind::Vocalize,
                MotorChannel::Posture => crate::ActionKind::Gesture,
                MotorChannel::SpeciesSpecific(_) => crate::ActionKind::Gesture,
            };
            (
                kind,
                command
                    .target
                    .unwrap_or_else(|| crate::ActionTarget::new(None, None)),
                command.intensity,
                command.duration_ticks,
                command.confidence,
            )
        }
        None => (
            crate::ActionKind::Idle,
            crate::ActionTarget::new(None, None),
            crate::Intensity::new(0.0)?,
            crate::DurationTicks::new(1),
            crate::Confidence::new(0.0)?,
        ),
    };
    ActionCommand::structured(
        bundle.organism_id,
        action_id,
        kind,
        target,
        intensity,
        duration_ticks,
        confidence,
        0,
        None,
        None,
        Some(ActionArbitrationTraceRef(1)),
    )
}

impl Validate for DecisionSnapshot {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_experience_abi(self.abi_version)?;
        ensure_current_version(SchemaKind::ActionAbi, self.action_abi_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.selected_action.validate_contract()?;
        if self.selected_action.organism_id != self.organism_id {
            return Err(ScaffoldContractError::MismatchedCreatureId);
        }
        Confidence::new(self.confidence.raw())?;
        match (
            is_v11_or_v12_abi(self.abi_version),
            &self.selected_bundle,
            &self.prediction_target,
            &self.cognitive_work,
        ) {
            (true, Some(bundle), Some(prediction), Some(work)) => {
                bundle.validate_contract()?;
                prediction.validate_contract()?;
                work.validate_contract()?;
                if bundle.organism_id != self.organism_id
                    || bundle.sequence_id != self.sequence_id
                    || bundle.tick != self.decision_tick
                    || prediction.organism_id != self.organism_id
                    || prediction.experience_sequence != self.sequence_id
                    || prediction.world_tick != self.decision_tick
                    || prediction.decision != self.selected_action.action_id
                    || !bundle
                        .channels
                        .iter()
                        .any(|command| command.primitive == prediction.decision)
                    || prediction.motor_condition != JointMotorCondition::from_bundle(bundle)?
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
            (false, None, None, None) => {}
            _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
        }
        match &self.evidence {
            DecisionEvidence::HeuristicBaseline(evidence) => {
                if self.episodic_key.is_some() {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                if evidence.baseline_schema_version != HeuristicDecisionEvidence::SCHEMA_VERSION {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                validate_action_trace(&evidence.arbitration_trace)?;
                validate_action_decision_consistency(self, evidence)?;
                validate_action_proposals(&evidence.proposals)?;
                if let Some(proposal) = evidence.rejected_top_proposal {
                    validate_ranked_proposal(proposal)?;
                }
                for proposal in &evidence.ranked_top_proposals {
                    validate_ranked_proposal(*proposal)?;
                }
            }
            DecisionEvidence::NeuralClosedLoopGpu(evidence)
            | DecisionEvidence::NeuralClosedLoopCpu(evidence) => {
                evidence.action_id.validate()?;
                Confidence::new(evidence.confidence.raw())?;
                if evidence.dispatch_generation == 0
                    || evidence.active_activation_side > 1
                    || !evidence.logit.is_finite()
                    || evidence.action_id != self.selected_action.action_id
                    || !evidence
                        .action_family
                        .is_compatible_with(self.selected_action.kind)
                    || !same_f32_bits(evidence.confidence.raw(), self.confidence.raw())
                    || !same_f32_bits(
                        evidence.confidence.raw(),
                        self.selected_action.confidence.raw(),
                    )
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                if let Some(key) = &self.episodic_key {
                    key.validate_contract()?;
                    let query = key.query();
                    if query.organism_id() != self.organism_id
                        || query.tick() != self.decision_tick
                        || query.candidate_index() != evidence.candidate_index
                        || query.action_id() != evidence.action_id
                        || query.action_kind() != self.selected_action.kind
                        || query.action_family() != evidence.action_family
                        || query.candidate_feature_digest() != evidence.candidate_feature_digest
                        || query.base_frame_digest() != evidence.base_digest
                        || key.final_frame_digest() != evidence.frame_digest
                    {
                        return Err(ScaffoldContractError::InvalidDecisionEvidence);
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysicalContactKind {
    None,
    Touch,
    Collision,
    Blocked,
    Consumed,
    Moved,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicalActionOutcome {
    pub contact: PhysicalContactKind,
    pub target_entity: Option<WorldEntityId>,
    pub displacement: Vec3f,
    pub collision_normal: Option<Vec3f>,
    pub energy_cost: NormalizedScalar,
}

impl Validate for PhysicalActionOutcome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_optional_target(self.target_entity)?;
        self.displacement.validate()?;
        if let Some(normal) = self.collision_normal {
            normal.validate()?;
        }
        NormalizedScalar::new(self.energy_cost.raw())?;
        Ok(())
    }
}

/// Provenance from one actually executed World channel. These are inputs to
/// the shared biology transaction, NOT a counterfactual per-channel physiology
/// delta, object-causal reward, or a partition of the final joint outcome.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExecutedChannelEvidenceV1 {
    pub schema_version: u16,
    pub primitive: crate::ActionId,
    pub command_target: Option<crate::WorldEntityId>,
    pub succeeded: bool,
    pub body_inputs: crate::BodyEventDelta,
}
impl ExecutedChannelEvidenceV1 {
    pub fn new(
        primitive: crate::ActionId,
        command_target: Option<crate::WorldEntityId>,
        succeeded: bool,
        body_inputs: crate::BodyEventDelta,
    ) -> Result<Self, ScaffoldContractError> {
        let evidence = Self {
            schema_version: 1,
            primitive,
            command_target,
            succeeded,
            body_inputs,
        };
        evidence.validate_contract()?;
        Ok(evidence)
    }
    pub fn write_canonical(
        &self,
        builder: &mut CanonicalDigestBuilder,
    ) -> Result<(), ScaffoldContractError> {
        self.validate_contract()?;
        builder.write_u16(self.schema_version);
        builder.write_u32(self.primitive.raw());
        builder.write_u64(self.command_target.map_or(0, |id| id.raw()));
        builder.write_u8(u8::from(self.succeeded));
        let b = self.body_inputs;
        for value in [
            b.energy,
            b.damage,
            b.temperature_stress,
            b.nutrition,
            b.social_contact,
            b.player_reward,
            b.social_disapproval_v1,
            b.play_stimulation,
            b.perceived_novelty,
            b.investigation,
            b.sleep_recovery,
            b.mating_opportunity,
        ] {
            builder.write_f32(value)?;
        }
        if b.ingested_repair_v1 != 0.0 {
            builder.write_bytes(b"ingested-repair-v1");
            builder.write_f32(b.ingested_repair_v1)?;
        }
        Ok(())
    }
}
impl Validate for ExecutedChannelEvidenceV1 {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1 {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        self.primitive.validate()?;
        validate_optional_target(self.command_target)?;
        self.body_inputs.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelPhysicalOutcome {
    pub channel: MotorChannel,
    pub physical: PhysicalActionOutcome,
    /// Missing in legacy recordings: unknown, never reconstructed from aggregate biology.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_evidence: Option<ExecutedChannelEvidenceV1>,
}

impl ChannelPhysicalOutcome {
    pub fn new(
        channel: MotorChannel,
        physical: PhysicalActionOutcome,
    ) -> Result<Self, ScaffoldContractError> {
        let outcome = Self {
            channel,
            physical,
            execution_evidence: None,
        };
        outcome.validate_contract()?;
        Ok(outcome)
    }
    pub fn with_execution_evidence(
        mut self,
        evidence: ExecutedChannelEvidenceV1,
    ) -> Result<Self, ScaffoldContractError> {
        self.execution_evidence = Some(evidence);
        self.validate_contract()?;
        Ok(self)
    }
}

impl Validate for ChannelPhysicalOutcome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.physical.validate_contract()?;
        if let Some(evidence) = self.execution_evidence {
            evidence.validate_contract()?;
            if self.physical.contact == PhysicalContactKind::Consumed
                && (!evidence.succeeded
                    || evidence.command_target.is_none()
                    || evidence.command_target != self.physical.target_entity)
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointPhysicalOutcome {
    pub execution: PhysicalActionOutcome,
    pub channel_observations: Vec<MeasuredChannelObservation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channel_outcomes: Vec<ChannelPhysicalOutcome>,
}

impl JointPhysicalOutcome {
    pub fn new(
        execution: PhysicalActionOutcome,
        channel_observations: Vec<MeasuredChannelObservation>,
    ) -> Result<Self, ScaffoldContractError> {
        let outcome = Self {
            execution,
            channel_observations,
            channel_outcomes: Vec::new(),
        };
        outcome.validate_contract()?;
        Ok(outcome)
    }

    pub fn with_channel_outcomes(
        mut self,
        channel_outcomes: Vec<ChannelPhysicalOutcome>,
    ) -> Result<Self, ScaffoldContractError> {
        self.channel_outcomes = channel_outcomes;
        self.validate_contract()?;
        Ok(self)
    }
}

impl Validate for JointPhysicalOutcome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.execution.validate_contract()?;
        if self.channel_observations.len() > crate::MAX_MOTOR_CHANNELS
            || self.channel_outcomes.len() > crate::MAX_MOTOR_CHANNELS
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        for observation in &self.channel_observations {
            observation.validate_contract()?;
        }
        for outcome in &self.channel_outcomes {
            outcome.validate_contract()?;
        }
        if self
            .channel_observations
            .iter()
            .enumerate()
            .any(|(index, observation)| {
                self.channel_observations[..index]
                    .iter()
                    .any(|previous| previous.channel == observation.channel)
            })
            || self
                .channel_outcomes
                .iter()
                .enumerate()
                .any(|(index, outcome)| {
                    self.channel_outcomes[..index]
                        .iter()
                        .any(|previous| previous.channel == outcome.channel)
                })
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConceptHint {
    pub concept_id: ConceptCellId,
    pub salience: NormalizedScalar,
    pub contradiction_observed: bool,
}

impl Validate for ConceptHint {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.concept_id.validate()?;
        NormalizedScalar::new(self.salience.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryHint {
    pub memory_id: MemoryId,
    pub salience: NormalizedScalar,
}

impl Validate for MemoryHint {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.memory_id.validate()?;
        NormalizedScalar::new(self.salience.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeacherFeedbackObservation {
    pub channel: TeacherPerceptionChannel,
    pub source_entity: Option<WorldEntityId>,
    pub valence: SignedValence,
    pub confidence: Confidence,
}

impl Validate for TeacherFeedbackObservation {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_optional_target(self.source_entity)?;
        SignedValence::new(self.valence.raw())?;
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

/// A measured transition of the organism-owned physiology across one action.
/// The world reports physical facts; biological value is derived here from the
/// authoritative organism state, never supplied as a host-authored reward.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasuredPhysiologyTransition {
    pub before: BiochemistryState,
    pub after: BiochemistryState,
    pub homeostatic_delta: HomeostaticDelta,
    pub energy_delta: SignedValence,
    pub pain_delta: SignedValence,
}

impl MeasuredPhysiologyTransition {
    pub fn new(
        before: BiochemistryState,
        after: BiochemistryState,
    ) -> Result<Self, ScaffoldContractError> {
        before.validate_contract()?;
        after.validate_contract()?;
        if before.source_genome_id != after.source_genome_id {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        Tick::validate_monotonic(before.tick, after.tick)?;
        let value = Self {
            homeostatic_delta: measured_homeostatic_delta(before.homeostasis, after.homeostasis)?,
            energy_delta: SignedValence::new(after.body.energy - before.body.energy)?,
            pain_delta: SignedValence::new(
                after.homeostasis.drives.pain - before.homeostasis.drives.pain,
            )?,
            before,
            after,
        };
        value.validate_contract()?;
        Ok(value)
    }

    /// A fresh rise in perceived pain reinforces withdrawal. Ongoing pain
    /// remains a sensory input even when the receptor is saturated.
    pub fn aversive_harm(&self) -> f32 {
        self.pain_delta.raw().max(0.0)
    }

    /// The same oriented biological value used by sealed action credit.
    pub fn homeostatic_improvement(&self) -> f32 {
        self.before
            .value_profile()
            .value_change(self.homeostatic_delta)
    }

    /// Genetic sensitivity changes valuation, never the measured injury.
    pub fn aversive_value(&self) -> f32 {
        (self.before.value_profile().injury * self.aversive_harm()).clamp(0.0, 1.0)
    }
}

impl Validate for MeasuredPhysiologyTransition {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.before.validate_contract()?;
        self.after.validate_contract()?;
        if self.before.source_genome_id != self.after.source_genome_id {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        if self.before.value_profile() != self.after.value_profile() {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        Tick::validate_monotonic(self.before.tick, self.after.tick)?;
        let expected = measured_homeostatic_delta(self.before.homeostasis, self.after.homeostasis)?;
        if expected != self.homeostatic_delta
            || self.energy_delta.raw().to_bits()
                != (self.after.body.energy - self.before.body.energy).to_bits()
            || self.pain_delta.raw().to_bits()
                != (self.after.homeostasis.drives.pain - self.before.homeostasis.drives.pain)
                    .to_bits()
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        Ok(())
    }
}

fn measured_homeostatic_delta(
    before: HomeostaticSnapshot,
    after: HomeostaticSnapshot,
) -> Result<HomeostaticDelta, ScaffoldContractError> {
    let before_drives = before.drives;
    let after_drives = after.drives;
    let before_hormones = before.hormones;
    let after_hormones = after.hormones;
    let mut drive_extension = [0.0; crate::DRIVE_EXTENSION_SLOTS];
    for (value, (old, new)) in drive_extension.iter_mut().zip(
        before_drives
            .extension
            .into_iter()
            .zip(after_drives.extension),
    ) {
        *value = new - old;
    }
    let mut endocrine_extension = [0.0; crate::ENDOCRINE_EXTENSION_SLOTS];
    for (value, (old, new)) in endocrine_extension.iter_mut().zip(
        before_hormones
            .extension
            .into_iter()
            .zip(after_hormones.extension),
    ) {
        *value = new - old;
    }
    let delta = HomeostaticDelta {
        drives: DriveDelta {
            hunger: after_drives.hunger - before_drives.hunger,
            fatigue: after_drives.fatigue - before_drives.fatigue,
            fear: after_drives.fear - before_drives.fear,
            pain: after_drives.pain - before_drives.pain,
            loneliness: after_drives.loneliness - before_drives.loneliness,
            curiosity: after_drives.curiosity - before_drives.curiosity,
            brain_atp: after_drives.brain_atp - before_drives.brain_atp,
            temperature_stress: after_drives.temperature_stress - before_drives.temperature_stress,
            reproductive_drive: after_drives.reproductive_drive - before_drives.reproductive_drive,
            extension: drive_extension,
        },
        hormones: EndocrineDelta {
            adrenaline: after_hormones.adrenaline - before_hormones.adrenaline,
            cortisol: after_hormones.cortisol - before_hormones.cortisol,
            dopamine: after_hormones.dopamine - before_hormones.dopamine,
            oxytocin: after_hormones.oxytocin - before_hormones.oxytocin,
            serotonin: after_hormones.serotonin - before_hormones.serotonin,
            acetylcholine: after_hormones.acetylcholine - before_hormones.acetylcholine,
            learning_modulator: after_hormones.learning_modulator
                - before_hormones.learning_modulator,
            developmental_hormone: after_hormones.developmental_hormone
                - before_hormones.developmental_hormone,
            sleep_pressure: after_hormones.sleep_pressure - before_hormones.sleep_pressure,
            extension: endocrine_extension,
        },
    };
    delta.validate_contract()?;
    Ok(delta)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostActionOutcome {
    pub abi_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub outcome_tick: Tick,
    pub success: bool,
    pub physical: PhysicalActionOutcome,
    pub homeostatic_delta: HomeostaticDelta,
    pub reward_valence: SignedValence,
    pub frustration_delta: NormalizedScalar,
    /// Fresh perceived pain for learning and memory. The signed change
    /// in the pain drive remains in `measured_physiology.pain_delta`.
    pub pain_delta: NormalizedScalar,
    /// Physical accounting only. Neural valuation and recall use chemical changes.
    pub energy_delta: SignedValence,
    pub prediction_error: NormalizedScalar,
    pub contradiction_observed: bool,
    pub concept_hints: Vec<ConceptHint>,
    pub memory_hints: Vec<MemoryHint>,
    pub teacher_feedback: Option<TeacherFeedbackObservation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<JointPhysicalOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cognitive_work: Option<CognitiveWorkReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_physiology: Option<MeasuredPhysiologyTransition>,
}

impl PostActionOutcome {
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        outcome_tick: Tick,
        success: bool,
        physical: PhysicalActionOutcome,
        homeostatic_delta: HomeostaticDelta,
        reward_valence: SignedValence,
        frustration_delta: NormalizedScalar,
        pain_delta: NormalizedScalar,
        energy_delta: SignedValence,
        prediction_error: NormalizedScalar,
    ) -> Result<Self, ScaffoldContractError> {
        let outcome = Self {
            abi_version: Self::ABI_VERSION,
            organism_id,
            sequence_id,
            outcome_tick,
            success,
            physical,
            homeostatic_delta,
            reward_valence,
            frustration_delta,
            pain_delta,
            energy_delta,
            prediction_error,
            contradiction_observed: false,
            concept_hints: Vec::new(),
            memory_hints: Vec::new(),
            teacher_feedback: None,
            joint: None,
            cognitive_work: None,
            measured_physiology: None,
        };
        outcome.validate_contract()?;
        Ok(outcome)
    }

    pub fn with_v11_joint(
        mut self,
        joint: JointPhysicalOutcome,
        cognitive_work: CognitiveWorkReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        joint.validate_contract()?;
        cognitive_work.validate_contract()?;
        if !joint.channel_outcomes.is_empty() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        self.abi_version = V11_EXPERIENCE_ABI_VERSION;
        self.physical = joint.execution;
        self.joint = Some(joint);
        self.cognitive_work = Some(cognitive_work);
        self.validate_contract()?;
        Ok(self)
    }

    pub fn with_v12_joint(
        mut self,
        joint: JointPhysicalOutcome,
        cognitive_work: CognitiveWorkReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        joint.validate_contract()?;
        cognitive_work.validate_contract()?;
        self.abi_version = V12_EXPERIENCE_ABI_VERSION;
        self.physical = joint.execution;
        self.joint = Some(joint);
        self.cognitive_work = Some(cognitive_work);
        self.validate_contract()?;
        Ok(self)
    }

    pub fn with_measured_physiology(
        mut self,
        transition: MeasuredPhysiologyTransition,
    ) -> Result<Self, ScaffoldContractError> {
        transition.validate_contract()?;
        self.homeostatic_delta = transition.homeostatic_delta;
        self.energy_delta = transition.energy_delta;
        self.pain_delta = NormalizedScalar::new(transition.aversive_harm())?;
        self.reward_valence = SignedValence::ZERO;
        self.measured_physiology = Some(transition);
        self.validate_contract()?;
        Ok(self)
    }

    /// A signed memory summary of the measured, genetically valued consequence.
    /// This does not replace the distinct neuromodulatory learning lanes.
    pub fn experienced_valence(&self) -> SignedValence {
        match self.measured_physiology.as_ref() {
            Some(physiology) => SignedValence::new(
                (physiology.homeostatic_improvement()
                    - physiology.aversive_value()
                    - self.frustration_delta.raw()
                        * physiology.before.value_profile().disappointment)
                    .clamp(-1.0, 1.0),
            )
            .expect("validated biological value is finite and bounded"),
            None => self.reward_valence,
        }
    }
}

impl Validate for PostActionOutcome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_experience_abi(self.abi_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.physical.validate_contract()?;
        self.homeostatic_delta.validate_contract()?;
        SignedValence::new(self.reward_valence.raw())?;
        NormalizedScalar::new(self.frustration_delta.raw())?;
        NormalizedScalar::new(self.pain_delta.raw())?;
        SignedValence::new(self.energy_delta.raw())?;
        NormalizedScalar::new(self.prediction_error.raw())?;
        for hint in &self.concept_hints {
            hint.validate_contract()?;
        }
        for hint in &self.memory_hints {
            hint.validate_contract()?;
        }
        if let Some(feedback) = self.teacher_feedback {
            feedback.validate_contract()?;
        }
        if let Some(transition) = self.measured_physiology {
            transition.validate_contract()?;
            if transition.after.tick != self.outcome_tick
                || transition.homeostatic_delta != self.homeostatic_delta
                || transition.energy_delta != self.energy_delta
                || self.reward_valence != SignedValence::ZERO
            {
                return Err(ScaffoldContractError::LearningEvidenceMismatch);
            }
        }
        match (&self.joint, &self.cognitive_work) {
            (Some(joint), Some(work)) => {
                if !is_v11_or_v12_abi(self.abi_version) {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                joint.validate_contract()?;
                work.validate_contract()?;
                if self.abi_version == V11_EXPERIENCE_ABI_VERSION
                    && !joint.channel_outcomes.is_empty()
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                if joint.execution != self.physical {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                if self.measured_physiology.is_none() {
                    return Err(ScaffoldContractError::LearningEvidenceMismatch);
                }
            }
            (None, None) if self.abi_version == ExperiencePatchHeader::ABI_VERSION => {}
            _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperiencePatchBuilder {
    sequence_id: ExperienceSequenceId,
    pre_action: Option<PreActionSnapshot>,
    decision: Option<DecisionSnapshot>,
    outcome: Option<PostActionOutcome>,
    next_phase: ExperiencePatchPhase,
}

impl ExperiencePatchBuilder {
    pub fn new(sequence_id: ExperienceSequenceId) -> Self {
        Self {
            sequence_id,
            pre_action: None,
            decision: None,
            outcome: None,
            next_phase: ExperiencePatchPhase::PreActionSnapshot,
        }
    }

    /// Returns the exact pre-action/decision pair only while this transaction
    /// is waiting for its measured world outcome. Checkpoint adapters use this
    /// to bind a pending GPU eligibility receipt to causal builder state.
    pub fn pending_decision(
        &self,
    ) -> Result<(&PreActionSnapshot, &DecisionSnapshot), ScaffoldContractError> {
        if self.next_phase != ExperiencePatchPhase::PostActionOutcome || self.outcome.is_some() {
            return Err(ScaffoldContractError::UnorderedExperiencePhase);
        }
        let pre_action = self
            .pre_action
            .as_ref()
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        let decision = self
            .decision
            .as_ref()
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        pre_action.validate_contract()?;
        decision.validate_contract()?;
        validate_same_sequence(self.sequence_id, pre_action.sequence_id)?;
        validate_same_sequence(self.sequence_id, decision.sequence_id)?;
        validate_same_creature(pre_action.organism_id, decision.organism_id)?;
        validate_decision_binding(pre_action, decision)?;
        Ok((pre_action, decision))
    }

    pub fn record_pre_action(
        mut self,
        pre_action: PreActionSnapshot,
    ) -> Result<Self, ScaffoldContractError> {
        if self.next_phase != ExperiencePatchPhase::PreActionSnapshot {
            return Err(ScaffoldContractError::UnorderedExperiencePhase);
        }
        self.sequence_id.validate()?;
        pre_action.validate_contract()?;
        if pre_action.sequence_id != self.sequence_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.pre_action = Some(pre_action);
        self.next_phase = ExperiencePatchPhase::DecisionSnapshot;
        Ok(self)
    }

    pub fn record_decision(
        mut self,
        decision: DecisionSnapshot,
    ) -> Result<Self, ScaffoldContractError> {
        if self.next_phase != ExperiencePatchPhase::DecisionSnapshot {
            return Err(ScaffoldContractError::UnorderedExperiencePhase);
        }
        let pre_action = self
            .pre_action
            .as_ref()
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        decision.validate_contract()?;
        validate_same_sequence(self.sequence_id, decision.sequence_id)?;
        validate_same_creature(pre_action.organism_id, decision.organism_id)?;
        Tick::validate_monotonic(pre_action.tick, decision.decision_tick)?;
        validate_decision_binding(pre_action, &decision)?;
        self.decision = Some(decision);
        self.next_phase = ExperiencePatchPhase::PostActionOutcome;
        Ok(self)
    }

    pub fn record_outcome(
        mut self,
        outcome: PostActionOutcome,
    ) -> Result<Self, ScaffoldContractError> {
        if self.next_phase != ExperiencePatchPhase::PostActionOutcome {
            return Err(ScaffoldContractError::UnorderedExperiencePhase);
        }
        let pre_action = self
            .pre_action
            .as_ref()
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        let decision = self
            .decision
            .as_ref()
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        outcome.validate_contract()?;
        validate_same_sequence(self.sequence_id, outcome.sequence_id)?;
        validate_same_creature(pre_action.organism_id, outcome.organism_id)?;
        Tick::validate_monotonic(decision.decision_tick, outcome.outcome_tick)?;
        self.outcome = Some(outcome);
        self.next_phase = ExperiencePatchPhase::Sealed;
        Ok(self)
    }

    pub fn seal(self) -> Result<ExperiencePatch, ScaffoldContractError> {
        let pre_action = self
            .pre_action
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        let decision = self
            .decision
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        let outcome = self
            .outcome
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        let header = ExperiencePatchHeader::for_phase(
            pre_action.organism_id,
            self.sequence_id,
            pre_action.tick,
            pre_action.perception().profile_provenance(),
            ExperiencePatchPhase::Sealed,
        )?;
        let patch = ExperiencePatch(std::sync::Arc::new(ExperiencePatchInner {
            header,
            pre_action,
            decision,
            outcome,
            prediction_target: None,
            cognitive_work: None,
            cached_pre_action_context_digest: None,
        }));
        patch.validate_contract()?;
        Ok(patch)
    }
}

#[derive(Debug, Clone, Serialize)]
struct ExperiencePatchInner {
    header: ExperiencePatchHeader,
    pre_action: PreActionSnapshot,
    decision: DecisionSnapshot,
    outcome: PostActionOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prediction_target: Option<PredictionTargetReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cognitive_work: Option<CognitiveWorkReceipt>,
    #[serde(skip)]
    cached_pre_action_context_digest: Option<[u64; 4]>,
}

impl PartialEq for ExperiencePatchInner {
    fn eq(&self, other: &Self) -> bool {
        self.header == other.header
            && self.pre_action == other.pre_action
            && self.decision == other.decision
            && self.outcome == other.outcome
            && self.prediction_target == other.prediction_target
            && self.cognitive_work == other.cognitive_work
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExperiencePatch(std::sync::Arc<ExperiencePatchInner>);

impl Serialize for ExperiencePatch {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.0.serialize(serializer)
    }
}

impl ExperiencePatch {
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;

    pub fn new_v11(
        pre_action: PreActionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
    ) -> Result<Self, ScaffoldContractError> {
        let pre_action =
            pre_action.with_v11_context(cognitive_context, prediction_target.clone())?;
        let decision = DecisionSnapshot::from_v11_bundle(
            pre_action.sequence_id,
            bundle,
            prediction_target.clone(),
            cognitive_work,
        )?;
        Self::new_v11_from_parts(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
        )
    }

    pub fn new_v12(
        pre_action: PreActionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
    ) -> Result<Self, ScaffoldContractError> {
        let pre_action =
            pre_action.with_v12_context(cognitive_context, prediction_target.clone())?;
        let decision = DecisionSnapshot::from_v12_bundle(
            pre_action.sequence_id,
            bundle,
            prediction_target.clone(),
            cognitive_work,
        )?;
        Self::new_v12_from_parts(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
        )
    }

    pub fn new_v11_with_decision(
        pre_action: PreActionSnapshot,
        mut decision: DecisionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
    ) -> Result<Self, ScaffoldContractError> {
        let pre_action =
            pre_action.with_v11_context(cognitive_context, prediction_target.clone())?;
        decision.abi_version = V11_EXPERIENCE_ABI_VERSION;
        decision.selected_bundle = Some(bundle);
        decision.prediction_target = Some(prediction_target.clone());
        decision.cognitive_work = Some(cognitive_work);
        Self::new_v11_from_parts(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
        )
    }

    pub fn new_v12_with_decision(
        pre_action: PreActionSnapshot,
        mut decision: DecisionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
    ) -> Result<Self, ScaffoldContractError> {
        let pre_action =
            pre_action.with_v12_context(cognitive_context, prediction_target.clone())?;
        decision.abi_version = V12_EXPERIENCE_ABI_VERSION;
        decision.selected_bundle = Some(bundle);
        decision.prediction_target = Some(prediction_target.clone());
        decision.cognitive_work = Some(cognitive_work);
        Self::new_versioned_from_parts_inner(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
            Self::V12_ABI_VERSION,
            true,
            false,
            None,
        )
    }

    /// Seals a v12 experience patch whose `cognitive_context`, `prediction_target`,
    /// `bundle`, and `cognitive_work` were freshly constructed and validated in
    /// the current tick, optionally attaching the precomputed `cognitive_context`
    /// canonical digest for fast authority sealing.
    #[allow(clippy::too_many_arguments)]
    pub fn new_v12_with_decision_validated(
        pre_action: PreActionSnapshot,
        mut decision: DecisionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
        cached_pre_action_context_digest: Option<[u64; 4]>,
    ) -> Result<Self, ScaffoldContractError> {
        #[cfg(debug_assertions)]
        if let Some(cached) = cached_pre_action_context_digest {
            if cached != cognitive_context.canonical_digest()? {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
        }
        let pre_action = pre_action.with_versioned_context_validated(
            cognitive_context,
            prediction_target.clone(),
            Self::V12_ABI_VERSION,
        )?;
        decision.abi_version = V12_EXPERIENCE_ABI_VERSION;
        decision.selected_bundle = Some(bundle);
        decision.prediction_target = Some(prediction_target.clone());
        decision.cognitive_work = Some(cognitive_work);
        Self::new_versioned_from_parts_inner(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
            Self::V12_ABI_VERSION,
            true,
            true,
            cached_pre_action_context_digest,
        )
    }

    fn new_v11_from_parts(
        pre_action: PreActionSnapshot,
        decision: DecisionSnapshot,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        Self::new_versioned_from_parts_inner(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
            Self::V11_ABI_VERSION,
            false,
            false,
            None,
        )
    }

    fn new_v12_from_parts(
        pre_action: PreActionSnapshot,
        decision: DecisionSnapshot,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
    ) -> Result<Self, ScaffoldContractError> {
        Self::new_versioned_from_parts_inner(
            pre_action,
            decision,
            outcome,
            prediction_target,
            cognitive_work,
            Self::V12_ABI_VERSION,
            false,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_versioned_from_parts_inner(
        pre_action: PreActionSnapshot,
        decision: DecisionSnapshot,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        abi_version: u16,
        pre_action_validated: bool,
        prediction_validated: bool,
        cached_pre_action_context_digest: Option<[u64; 4]>,
    ) -> Result<Self, ScaffoldContractError> {
        outcome.validate_contract()?;
        if outcome.organism_id != pre_action.organism_id
            || outcome.sequence_id != pre_action.sequence_id
            || outcome.joint.is_none()
            || outcome.cognitive_work.as_ref() != Some(&cognitive_work)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        if !pre_action_validated {
            pre_action.validate_contract()?;
        }
        if !prediction_validated {
            decision.validate_contract()?;
            prediction_target.validate_contract()?;
        } else {
            #[cfg(debug_assertions)]
            {
                decision.validate_contract()?;
                prediction_target.validate_contract()?;
            }
        }
        cognitive_work.validate_contract()?;
        let work = decision
            .cognitive_work
            .as_ref()
            .copied()
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        if outcome.cognitive_work.as_ref() != Some(&work) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let header = match abi_version {
            Self::V11_ABI_VERSION => ExperiencePatchHeader::for_v11_phase(
                pre_action.organism_id,
                pre_action.sequence_id,
                pre_action.tick,
                pre_action.perception().profile_provenance(),
                ExperiencePatchPhase::Sealed,
            )?,
            Self::V12_ABI_VERSION => ExperiencePatchHeader::for_v12_phase(
                pre_action.organism_id,
                pre_action.sequence_id,
                pre_action.tick,
                pre_action.perception().profile_provenance(),
                ExperiencePatchPhase::Sealed,
            )?,
            _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
        };
        let patch = Self(std::sync::Arc::new(ExperiencePatchInner {
            header,
            pre_action,
            decision,
            outcome,
            prediction_target: Some(prediction_target),
            cognitive_work: Some(work),
            cached_pre_action_context_digest,
        }));
        patch.validate_cross_part_contract()?;
        Ok(patch)
    }

    pub fn header(&self) -> &ExperiencePatchHeader {
        &self.0.header
    }

    pub fn pre_action(&self) -> &PreActionSnapshot {
        &self.0.pre_action
    }

    pub fn decision(&self) -> &DecisionSnapshot {
        &self.0.decision
    }

    pub fn has_workbench_row_seal(&self) -> bool {
        self.0.decision.workbench_row_seal().is_some()
    }

    pub fn outcome(&self) -> &PostActionOutcome {
        &self.0.outcome
    }

    pub fn selected_bundle(&self) -> Option<&MotorCommandBundle> {
        self.0.decision.selected_bundle.as_ref()
    }

    pub fn prediction_target(&self) -> Option<&PredictionTargetReceipt> {
        self.0.prediction_target.as_ref()
    }

    pub fn cognitive_work(&self) -> Option<&CognitiveWorkReceipt> {
        self.0.cognitive_work.as_ref()
    }

    pub fn causal_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        self.validate_contract()?;
        self.causal_digest_runtime()
    }

    /// Computes the exact causal digest of an already-validated sealed patch
    /// without re-running full recursive contract validation.
    pub fn causal_digest_runtime(&self) -> Result<[u64; 4], ScaffoldContractError> {
        let inner = self.0.as_ref();
        let digest_domain = if is_v12_abi(inner.header.abi_version) {
            V12_EXPERIENCE_PATCH_DIGEST_DOMAIN
        } else {
            b"ALIFE-V11-EXPERIENCE-PATCH"
        };
        let mut builder = CanonicalDigestBuilder::new(digest_domain);
        builder.write_u16(inner.header.abi_version);
        builder.write_u64(inner.header.organism_id.raw());
        builder.write_u64(inner.header.sequence_id.raw());
        builder.write_u64(inner.header.world_tick.raw());
        if let Some(context) = &inner.pre_action.cognitive_context {
            let context_digest = match inner.cached_pre_action_context_digest {
                Some(digest) => digest,
                None => context.canonical_digest()?,
            };
            for word in context_digest {
                builder.write_u64(word);
            }
        }
        if let Some(bundle) = self.selected_bundle() {
            for word in bundle.canonical_digest()? {
                builder.write_u64(word);
            }
        }
        if let Some(prediction) = self.prediction_target() {
            for word in prediction.canonical_digest()? {
                builder.write_u64(word);
            }
        }
        if let Some(work) = self.cognitive_work() {
            for word in work.canonical_digest()? {
                builder.write_u64(word);
            }
        }
        write_physical_outcome(&mut builder, inner.outcome.physical)?;
        match &inner.outcome.joint {
            Some(joint) => {
                builder.write_some();
                write_joint_channel_observations(&mut builder, joint)?;
            }
            None => builder.write_none(),
        }
        Ok(builder.finish256())
    }

    fn validate_cross_part_contract(&self) -> Result<(), ScaffoldContractError> {
        let inner = self.0.as_ref();
        inner.header.validate_contract()?;
        if inner.header.phase != ExperiencePatchPhase::Sealed {
            return Err(ScaffoldContractError::UnorderedExperiencePhase);
        }
        if inner.pre_action.abi_version != inner.header.abi_version
            || inner.decision.abi_version != inner.header.abi_version
            || inner.outcome.abi_version != inner.header.abi_version
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        validate_same_sequence(inner.header.sequence_id, inner.pre_action.sequence_id)?;
        validate_same_sequence(inner.header.sequence_id, inner.decision.sequence_id)?;
        validate_same_sequence(inner.header.sequence_id, inner.outcome.sequence_id)?;
        validate_same_creature(inner.header.organism_id, inner.pre_action.organism_id)?;
        validate_same_creature(inner.header.organism_id, inner.decision.organism_id)?;
        validate_same_creature(inner.header.organism_id, inner.outcome.organism_id)?;
        if inner.header.world_tick != inner.pre_action.tick {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        if inner.header.sensor_profile != inner.pre_action.perception().profile_provenance() {
            return Err(ScaffoldContractError::SensorProfileMismatch);
        }
        Tick::validate_monotonic(inner.pre_action.tick, inner.decision.decision_tick)?;
        Tick::validate_monotonic(inner.decision.decision_tick, inner.outcome.outcome_tick)?;
        validate_decision_binding(&inner.pre_action, &inner.decision)?;
        if is_v11_or_v12_abi(inner.header.abi_version) {
            let prediction = inner
                .prediction_target
                .as_ref()
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            let work = inner
                .cognitive_work
                .as_ref()
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            if inner.decision.prediction_target.as_ref() != Some(prediction)
                || inner.decision.cognitive_work.as_ref() != Some(work)
                || inner.pre_action.prediction_target.as_ref() != Some(prediction)
                || inner.outcome.cognitive_work.as_ref() != Some(work)
                || inner.decision.selected_bundle.is_none()
                || prediction.organism_id != inner.header.organism_id
                || prediction.experience_sequence != inner.header.sequence_id
                || prediction.world_tick != inner.header.world_tick
                || inner.outcome.joint.is_none()
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            let bundle = inner
                .decision
                .selected_bundle
                .as_ref()
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            if bundle.organism_id != inner.header.organism_id
                || bundle.sequence_id != inner.header.sequence_id
                || bundle.tick != inner.header.world_tick
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            validate_joint_channel_outcomes_against_bundle(
                inner
                    .outcome
                    .joint
                    .as_ref()
                    .ok_or(ScaffoldContractError::MissingPhaseData)?,
                bundle,
            )?;
        } else if inner.prediction_target.is_some() || inner.cognitive_work.is_some() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }

    pub const fn phase_sequence(&self) -> [ExperiencePatchPhase; 4] {
        [
            ExperiencePatchPhase::PreActionSnapshot,
            ExperiencePatchPhase::DecisionSnapshot,
            ExperiencePatchPhase::PostActionOutcome,
            ExperiencePatchPhase::Sealed,
        ]
    }
}

impl Validate for ExperiencePatch {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        let inner = self.0.as_ref();
        inner.header.validate_contract()?;
        if inner.header.phase != ExperiencePatchPhase::Sealed {
            return Err(ScaffoldContractError::UnorderedExperiencePhase);
        }
        // The header selects validation and digest semantics. Even a legacy
        // header must match every sealed part instead of relabeling its data.
        if inner.pre_action.abi_version != inner.header.abi_version
            || inner.decision.abi_version != inner.header.abi_version
            || inner.outcome.abi_version != inner.header.abi_version
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        inner.pre_action.validate_contract()?;
        inner.decision.validate_contract()?;
        inner.outcome.validate_contract()?;
        validate_same_sequence(inner.header.sequence_id, inner.pre_action.sequence_id)?;
        validate_same_sequence(inner.header.sequence_id, inner.decision.sequence_id)?;
        validate_same_sequence(inner.header.sequence_id, inner.outcome.sequence_id)?;
        validate_same_creature(inner.header.organism_id, inner.pre_action.organism_id)?;
        validate_same_creature(inner.header.organism_id, inner.decision.organism_id)?;
        validate_same_creature(inner.header.organism_id, inner.outcome.organism_id)?;
        if inner.header.world_tick != inner.pre_action.tick {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        if inner.header.sensor_profile != inner.pre_action.perception().profile_provenance() {
            return Err(ScaffoldContractError::SensorProfileMismatch);
        }
        Tick::validate_monotonic(inner.pre_action.tick, inner.decision.decision_tick)?;
        Tick::validate_monotonic(inner.decision.decision_tick, inner.outcome.outcome_tick)?;
        validate_decision_binding(&inner.pre_action, &inner.decision)?;
        if is_v11_or_v12_abi(inner.header.abi_version) {
            let prediction = inner
                .prediction_target
                .as_ref()
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            let work = inner
                .cognitive_work
                .as_ref()
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            if inner.decision.prediction_target.as_ref() != Some(prediction)
                || inner.decision.cognitive_work.as_ref() != Some(work)
                || inner.pre_action.prediction_target.as_ref() != Some(prediction)
                || inner.outcome.cognitive_work.as_ref() != Some(work)
                || inner.decision.selected_bundle.is_none()
                || prediction.organism_id != inner.header.organism_id
                || prediction.experience_sequence != inner.header.sequence_id
                || prediction.world_tick != inner.header.world_tick
                || inner.outcome.joint.is_none()
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            let bundle = inner
                .decision
                .selected_bundle
                .as_ref()
                .ok_or(ScaffoldContractError::MissingPhaseData)?;
            if bundle.organism_id != inner.header.organism_id
                || bundle.sequence_id != inner.header.sequence_id
                || bundle.tick != inner.header.world_tick
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            validate_joint_channel_outcomes_against_bundle(
                inner
                    .outcome
                    .joint
                    .as_ref()
                    .ok_or(ScaffoldContractError::MissingPhaseData)?,
                bundle,
            )?;
        } else if inner.prediction_target.is_some() || inner.cognitive_work.is_some() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

fn validate_joint_channel_outcomes_against_bundle(
    joint: &JointPhysicalOutcome,
    bundle: &MotorCommandBundle,
) -> Result<(), ScaffoldContractError> {
    if joint.channel_outcomes.is_empty() {
        return Ok(());
    }
    let mut expected = bundle
        .channels
        .iter()
        .map(|command| command.channel.canonical_key())
        .collect::<Vec<_>>();
    let mut actual = joint
        .channel_outcomes
        .iter()
        .map(|outcome| outcome.channel.canonical_key())
        .collect::<Vec<_>>();
    expected.sort_unstable();
    actual.sort_unstable();
    if actual != expected {
        return Err(ScaffoldContractError::InvalidDecisionEvidence);
    }
    for outcome in &joint.channel_outcomes {
        if let Some(evidence) = outcome.execution_evidence {
            let command = bundle
                .channels
                .iter()
                .find(|c| c.channel == outcome.channel)
                .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
            if evidence.primitive != command.primitive
                || evidence.command_target != command.target.and_then(|t| t.entity)
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct CurrentExperiencePatchWire {
    header: ExperiencePatchHeader,
    pre_action: PreActionSnapshot,
    decision: DecisionSnapshot,
    outcome: PostActionOutcome,
    #[serde(default)]
    prediction_target: Option<PredictionTargetReceipt>,
    #[serde(default)]
    cognitive_work: Option<CognitiveWorkReceipt>,
}

#[derive(Deserialize)]
struct LegacyExperiencePatchHeader {
    abi_version: u16,
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    world_tick: Tick,
    phase: ExperiencePatchPhase,
}

#[derive(Deserialize)]
struct LegacyDecisionSnapshotV2 {
    abi_version: u16,
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    decision_tick: Tick,
    action_abi_version: u16,
    selected_action: ActionCommand,
    confidence: Confidence,
    evidence: DecisionEvidence,
    #[serde(default)]
    episodic_key: Option<EpisodicDecisionKeyV2>,
    #[serde(default)]
    workbench_row_seal: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct LegacyExperiencePatchV2 {
    header: LegacyExperiencePatchHeader,
    pre_action: PreActionSnapshot,
    decision: LegacyDecisionSnapshotV2,
    outcome: PostActionOutcome,
}

#[derive(Deserialize)]
struct LegacyPreActionSnapshotV1 {
    abi_version: u16,
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    tick: Tick,
    brain_class_id: BrainClassId,
    brain_scale_tier: BrainScaleTier,
    brain_neuron_count: u32,
    max_active_synapses: u32,
    max_active_microtiles: u32,
    routing_schema_version: u16,
    lobe_layout: LobeLayout,
    routing_matrix: RoutingMatrix,
    genome_id: GenomeId,
    genome_schema_version: u16,
    development_state: DevelopmentState,
    weight_split: WeightSplitContract,
    sensory_abi_version: SensoryAbiVersion,
    chemistry_schema_version: u16,
    body_pose: Pose,
    body_velocity: Velocity,
    homeostasis: HomeostaticSnapshot,
    sensory: SensorySnapshot,
    memory_expectancy: MemoryExpectancySnapshot,
}

#[derive(Deserialize)]
struct LegacyDecisionSnapshotV1 {
    abi_version: u16,
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    decision_tick: Tick,
    action_abi_version: u16,
    proposals: Vec<ActionProposal>,
    selected_action: ActionCommand,
    rejected_top_proposal: Option<RankedActionProposal>,
    ranked_top_proposals: Vec<RankedActionProposal>,
    arbitration_trace: ActionArbitrationTrace,
    confidence: Confidence,
    status: ActionDecisionStatus,
    #[serde(default)]
    workbench_row_seal: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct LegacyExperiencePatchV1 {
    header: LegacyExperiencePatchHeader,
    pre_action: LegacyPreActionSnapshotV1,
    decision: LegacyDecisionSnapshotV1,
    outcome: PostActionOutcome,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ExperiencePatchWire {
    Current(Box<CurrentExperiencePatchWire>),
    LegacyV2(Box<LegacyExperiencePatchV2>),
    LegacyV1(Box<LegacyExperiencePatchV1>),
}

impl<'de> Deserialize<'de> for ExperiencePatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match ExperiencePatchWire::deserialize(deserializer)? {
            ExperiencePatchWire::Current(wire) => {
                Ok(Self(std::sync::Arc::new(ExperiencePatchInner {
                    header: wire.header,
                    pre_action: wire.pre_action,
                    decision: wire.decision,
                    outcome: wire.outcome,
                    prediction_target: wire.prediction_target,
                    cognitive_work: wire.cognitive_work,
                    cached_pre_action_context_digest: None,
                })))
            }
            ExperiencePatchWire::LegacyV2(wire) => {
                Self::migrate_unprofiled_v2(*wire).map_err(serde::de::Error::custom)
            }
            ExperiencePatchWire::LegacyV1(wire) => {
                Self::migrate_legacy_baseline_v1(*wire).map_err(serde::de::Error::custom)
            }
        }
    }
}

impl ExperiencePatch {
    fn migrate_unprofiled_v2(
        legacy: LegacyExperiencePatchV2,
    ) -> Result<Self, ScaffoldContractError> {
        if legacy.decision.workbench_row_seal.is_some()
            || legacy.header.abi_version != 2
            || legacy.pre_action.abi_version != 2
            || legacy.decision.abi_version != 2
            || legacy.outcome.abi_version != 2
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let sensor_profile = legacy.pre_action.perception().profile_provenance();
        let header = ExperiencePatchHeader::for_phase(
            legacy.header.organism_id,
            legacy.header.sequence_id,
            legacy.header.world_tick,
            sensor_profile,
            legacy.header.phase,
        )?;
        let mut pre_action = legacy.pre_action;
        pre_action.abi_version = ExperiencePatchHeader::ABI_VERSION;
        let decision = DecisionSnapshot {
            abi_version: ExperiencePatchHeader::ABI_VERSION,
            organism_id: legacy.decision.organism_id,
            sequence_id: legacy.decision.sequence_id,
            decision_tick: legacy.decision.decision_tick,
            action_abi_version: legacy.decision.action_abi_version,
            selected_action: legacy.decision.selected_action,
            confidence: legacy.decision.confidence,
            evidence: legacy.decision.evidence,
            episodic_key: legacy.decision.episodic_key,
            selected_bundle: None,
            prediction_target: None,
            cognitive_work: None,
            workbench_row_seal: None,
        };
        let mut outcome = legacy.outcome;
        outcome.abi_version = ExperiencePatchHeader::ABI_VERSION;
        let patch = Self(std::sync::Arc::new(ExperiencePatchInner {
            header,
            pre_action,
            decision,
            outcome,
            prediction_target: None,
            cognitive_work: None,
            cached_pre_action_context_digest: None,
        }));
        patch.validate_contract()?;
        Ok(patch)
    }

    fn migrate_legacy_baseline_v1(
        legacy: LegacyExperiencePatchV1,
    ) -> Result<Self, ScaffoldContractError> {
        if legacy.decision.workbench_row_seal.is_some()
            || legacy.header.abi_version != 1
            || legacy.pre_action.abi_version != 1
            || legacy.decision.abi_version != 1
            || legacy.outcome.abi_version != 1
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        ensure_current_version(
            SchemaKind::SensoryAbi,
            legacy.pre_action.sensory_abi_version.raw(),
        )?;
        ensure_current_version(
            SchemaKind::Chemistry,
            legacy.pre_action.chemistry_schema_version,
        )?;
        ensure_current_version(SchemaKind::ActionAbi, legacy.decision.action_abi_version)?;

        let candidates = legacy_candidates(&legacy.decision)?;
        let perception = PerceptionFrame::new(
            legacy.pre_action.organism_id,
            legacy.pre_action.tick,
            SensorProfile::PrivilegedAffordanceV1,
            legacy.pre_action.sensory,
            BodySnapshot {
                pose: legacy.pre_action.body_pose,
                velocity: legacy.pre_action.body_velocity,
            },
            legacy.pre_action.homeostasis,
            candidates,
            crate::SensorProfileProvenance::new(
                SensorProfile::PrivilegedAffordanceV1,
                crate::SensoryAbiVersion::CURRENT,
                legacy.pre_action.tick,
            )?,
            Vec::new(),
        )?;
        let heuristic_pre_action = HeuristicPreActionEvidence {
            baseline_schema_version: HeuristicPreActionEvidence::SCHEMA_VERSION,
            brain_class_id: legacy.pre_action.brain_class_id,
            brain_scale_tier: legacy.pre_action.brain_scale_tier,
            brain_neuron_count: legacy.pre_action.brain_neuron_count,
            max_active_synapses: legacy.pre_action.max_active_synapses,
            max_active_microtiles: legacy.pre_action.max_active_microtiles,
            routing_schema_version: legacy.pre_action.routing_schema_version,
            lobe_layout: legacy.pre_action.lobe_layout,
            routing_matrix: legacy.pre_action.routing_matrix,
            weight_split: legacy.pre_action.weight_split,
            memory_expectancy: legacy.pre_action.memory_expectancy,
        };
        let pre_action = PreActionSnapshot::from_heuristic_components(
            legacy.pre_action.sequence_id,
            perception,
            legacy.pre_action.genome_id,
            legacy.pre_action.genome_schema_version,
            legacy.pre_action.development_state,
            heuristic_pre_action,
        )?;
        let decision = DecisionSnapshot {
            abi_version: DecisionSnapshot::ABI_VERSION,
            organism_id: legacy.decision.organism_id,
            sequence_id: legacy.decision.sequence_id,
            decision_tick: legacy.decision.decision_tick,
            action_abi_version: legacy.decision.action_abi_version,
            selected_action: legacy.decision.selected_action,
            confidence: legacy.decision.confidence,
            evidence: DecisionEvidence::HeuristicBaseline(HeuristicDecisionEvidence {
                baseline_schema_version: HeuristicDecisionEvidence::SCHEMA_VERSION,
                proposals: legacy.decision.proposals,
                rejected_top_proposal: legacy.decision.rejected_top_proposal,
                ranked_top_proposals: legacy.decision.ranked_top_proposals,
                arbitration_trace: legacy.decision.arbitration_trace,
                status: legacy.decision.status,
            }),
            episodic_key: None,
            selected_bundle: None,
            prediction_target: None,
            cognitive_work: None,
            workbench_row_seal: None,
        };
        let header = ExperiencePatchHeader::for_phase(
            legacy.header.organism_id,
            legacy.header.sequence_id,
            legacy.header.world_tick,
            pre_action.perception().profile_provenance(),
            legacy.header.phase,
        )?;
        let mut outcome = legacy.outcome;
        outcome.abi_version = PostActionOutcome::ABI_VERSION;
        let patch = Self(std::sync::Arc::new(ExperiencePatchInner {
            header,
            pre_action,
            decision,
            outcome,
            prediction_target: None,
            cognitive_work: None,
            cached_pre_action_context_digest: None,
        }));
        patch.validate_contract()?;
        Ok(patch)
    }
}

fn legacy_candidates(
    legacy: &LegacyDecisionSnapshotV1,
) -> Result<Vec<ActionCandidate>, ScaffoldContractError> {
    let selected_proposal_index = legacy_selected_proposal_index(legacy);
    let proposal_limit =
        if selected_proposal_index.is_some_and(|index| index < MAX_ACTION_CANDIDATES) {
            MAX_ACTION_CANDIDATES
        } else {
            MAX_ACTION_CANDIDATES.saturating_sub(1)
        };
    let retained_count = legacy.proposals.len().min(proposal_limit);
    let mut retained_indices = (0..retained_count).collect::<Vec<_>>();

    match selected_proposal_index {
        Some(index) if index >= MAX_ACTION_CANDIDATES => retained_indices.push(index),
        Some(_) => {}
        None => retained_indices.push(usize::MAX),
    }

    retained_indices
        .into_iter()
        .enumerate()
        .map(|(candidate_index, proposal_index)| {
            let candidate_index = u16::try_from(candidate_index)
                .map_err(|_| ScaffoldContractError::InvalidActionCandidate)?;
            match legacy.proposals.get(proposal_index) {
                Some(proposal) => legacy_candidate_from_proposal(
                    candidate_index,
                    *proposal,
                    (Some(proposal_index) == selected_proposal_index)
                        .then_some(legacy.selected_action.duration_ticks),
                ),
                None => legacy_candidate_from_command(candidate_index, legacy.selected_action),
            }
        })
        .collect()
}

fn legacy_selected_proposal_index(legacy: &LegacyDecisionSnapshotV1) -> Option<usize> {
    if legacy.status != ActionDecisionStatus::Selected {
        return None;
    }
    let index = legacy
        .arbitration_trace
        .wta_result
        .selected_proposal_index?;
    legacy
        .proposals
        .get(index)
        .filter(|proposal| legacy_proposal_matches_command(proposal, &legacy.selected_action))
        .map(|_| index)
}

fn legacy_proposal_matches_command(proposal: &ActionProposal, command: &ActionCommand) -> bool {
    proposal.action_id == command.action_id
        && proposal.kind == command.kind
        && proposal.target.entity == command.target_entity
        && same_optional_vec3_bits(proposal.target.position, command.target_position)
        && same_f32_bits(proposal.intensity.raw(), command.intensity.raw())
        && same_f32_bits(proposal.confidence.raw(), command.confidence.raw())
        && proposal.source_mask == command.source_mask
        && proposal.teacher_lesson == command.teacher_lesson
        && proposal.motor_payload == command.motor_payload
}

fn legacy_candidate_from_proposal(
    candidate_index: u16,
    proposal: ActionProposal,
    selected_duration: Option<crate::DurationTicks>,
) -> Result<ActionCandidate, ScaffoldContractError> {
    let duration = selected_duration.unwrap_or_else(|| crate::DurationTicks::new(1));
    ActionCandidate::new(
        candidate_index,
        proposal.action_id,
        proposal.kind,
        CandidateActionFamily::baseline_for_kind(proposal.kind),
        CandidateObservationRef::None,
        proposal.target,
        CandidateFeatureVector::zero(),
        proposal.confidence,
        NormalizedScalar::new(0.0)?,
        duration,
        duration,
    )
}

fn legacy_candidate_from_command(
    candidate_index: u16,
    command: ActionCommand,
) -> Result<ActionCandidate, ScaffoldContractError> {
    ActionCandidate::new(
        candidate_index,
        command.action_id,
        command.kind,
        CandidateActionFamily::baseline_for_kind(command.kind),
        CandidateObservationRef::None,
        crate::ActionTarget::new(command.target_entity, command.target_position),
        CandidateFeatureVector::zero(),
        command.confidence,
        NormalizedScalar::new(0.0)?,
        command.duration_ticks,
        command.duration_ticks,
    )
}

fn validate_same_sequence(
    expected: ExperienceSequenceId,
    actual: ExperienceSequenceId,
) -> Result<(), ScaffoldContractError> {
    expected.validate()?;
    actual.validate()?;
    if expected == actual {
        Ok(())
    } else {
        Err(ScaffoldContractError::InvalidId)
    }
}

fn validate_same_creature(
    expected: OrganismId,
    actual: OrganismId,
) -> Result<(), ScaffoldContractError> {
    expected.validate()?;
    actual.validate()?;
    if expected == actual {
        Ok(())
    } else {
        Err(ScaffoldContractError::MismatchedCreatureId)
    }
}

fn validate_decision_binding(
    pre_action: &PreActionSnapshot,
    decision: &DecisionSnapshot,
) -> Result<(), ScaffoldContractError> {
    if pre_action.policy_backend() != decision.policy_backend() {
        return Err(ScaffoldContractError::InvalidDecisionEvidence);
    }
    match (&pre_action.brain_evidence, &decision.evidence) {
        (
            PreActionBrainEvidence::NeuralClosedLoopGpu {
                phenotype_hash,
                base_digest,
                frame_digest,
                ..
            }
            | PreActionBrainEvidence::NeuralClosedLoopCpu {
                phenotype_hash,
                base_digest,
                frame_digest,
                ..
            },
            DecisionEvidence::NeuralClosedLoopGpu(evidence)
            | DecisionEvidence::NeuralClosedLoopCpu(evidence),
        ) => {
            let frame = pre_action.perception();
            let candidate = frame
                .candidates()
                .get(usize::from(evidence.candidate_index))
                .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
            if pre_action.tick != decision.decision_tick
                || phenotype_hash != &evidence.phenotype_hash
                || base_digest != &evidence.base_digest
                || frame_digest != &evidence.frame_digest
                || *base_digest != frame.base_digest()
                || *frame_digest != frame.frame_digest()
                || candidate.candidate_index != evidence.candidate_index
                || candidate.action_id != evidence.action_id
                || candidate.family != evidence.action_family
                || candidate.feature_digest()? != evidence.candidate_feature_digest
                || candidate.action_id != decision.selected_action.action_id
                || candidate.kind != decision.selected_action.kind
                || candidate.target.entity != decision.selected_action.target_entity
                || !same_optional_vec3_bits(
                    candidate.target.position,
                    decision.selected_action.target_position,
                )
                || decision.selected_action.intensity.raw() != 1.0
                || decision.selected_action.duration_ticks != candidate.min_duration
                || decision.selected_action.source_mask != 0
                || decision.selected_action.teacher_lesson.is_some()
                || decision.selected_action.motor_payload.is_some()
                || decision.selected_action.arbitration_trace.is_some()
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            if let Some(key) = decision.episodic_key() {
                key.validate_contract()?;
                key.query().validate_against_frame(frame, candidate)?;
                if key.query().organism_id() != pre_action.organism_id
                    || key.query().tick() != pre_action.tick
                    || key.query().profile() != frame.profile_provenance().identity()
                    || key.query().candidate_index() != evidence.candidate_index
                    || key.query().action_id() != candidate.action_id
                    || key.query().action_kind() != candidate.kind
                    || key.query().action_family() != candidate.family
                    || key.query().candidate_feature_digest() != candidate.feature_digest()?
                    || key.query().base_frame_digest() != frame.base_digest()
                    || key.retrieval_context_digest() != frame.context().canonical_digest()
                    || key.final_frame_digest() != frame.frame_digest()
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
        }
        (
            PreActionBrainEvidence::HeuristicBaseline { .. },
            DecisionEvidence::HeuristicBaseline(_),
        ) => {
            pre_action.heuristic_evidence()?.validate_contract()?;
            decision.heuristic_evidence()?;
        }
        _ => return Err(ScaffoldContractError::EvidenceKindMismatch),
    }
    Ok(())
}

fn validate_action_decision_consistency(
    snapshot: &DecisionSnapshot,
    evidence: &HeuristicDecisionEvidence,
) -> Result<(), ScaffoldContractError> {
    let trace_ref = snapshot
        .selected_action
        .arbitration_trace
        .ok_or(ScaffoldContractError::InvalidActionDecision)?;
    if trace_ref != evidence.arbitration_trace.trace_ref {
        return Err(ScaffoldContractError::InvalidActionDecision);
    }
    match evidence.status {
        ActionDecisionStatus::Selected => {
            if evidence.arbitration_trace.wta_result.selected_action_id
                != Some(snapshot.selected_action.action_id)
            {
                return Err(ScaffoldContractError::InvalidActionDecision);
            }
        }
        ActionDecisionStatus::FallbackSelected => {
            if evidence
                .arbitration_trace
                .wta_result
                .selected_action_id
                .is_some()
            {
                return Err(ScaffoldContractError::InvalidActionDecision);
            }
        }
    }
    Ok(())
}

fn same_f32_bits(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits()
}

fn same_optional_vec3_bits(left: Option<Vec3f>, right: Option<Vec3f>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            same_f32_bits(left.x, right.x)
                && same_f32_bits(left.y, right.y)
                && same_f32_bits(left.z, right.z)
        }
        _ => false,
    }
}

fn write_physical_outcome(
    builder: &mut CanonicalDigestBuilder,
    outcome: PhysicalActionOutcome,
) -> Result<(), ScaffoldContractError> {
    builder.write_u8(outcome.contact as u8);
    match outcome.target_entity {
        Some(entity) => {
            builder.write_some();
            builder.write_u64(entity.raw());
        }
        None => builder.write_none(),
    }
    builder.write_f32(outcome.displacement.x)?;
    builder.write_f32(outcome.displacement.y)?;
    builder.write_f32(outcome.displacement.z)?;
    match outcome.collision_normal {
        Some(normal) => {
            builder.write_some();
            builder.write_f32(normal.x)?;
            builder.write_f32(normal.y)?;
            builder.write_f32(normal.z)?;
        }
        None => builder.write_none(),
    }
    builder.write_f32(outcome.energy_cost.raw())
}

fn write_joint_channel_observations(
    builder: &mut CanonicalDigestBuilder,
    joint: &JointPhysicalOutcome,
) -> Result<(), ScaffoldContractError> {
    builder.write_sequence_len(joint.channel_observations.len());
    for observation in &joint.channel_observations {
        builder.write_u16(observation.channel.canonical_key());
        builder.write_u8(u8::from(observation.executed));
        builder.write_f32(observation.measured_intensity.raw())?;
        builder.write_f32(observation.displacement.x)?;
        builder.write_f32(observation.displacement.y)?;
        builder.write_f32(observation.displacement.z)?;
    }
    if !joint.channel_outcomes.is_empty() {
        builder.write_sequence_len(V12_CHANNEL_OUTCOMES_DIGEST_DOMAIN.len());
        for byte in V12_CHANNEL_OUTCOMES_DIGEST_DOMAIN {
            builder.write_u8(*byte);
        }
        builder.write_sequence_len(joint.channel_outcomes.len());
        for outcome in &joint.channel_outcomes {
            builder.write_u16(outcome.channel.canonical_key());
            write_physical_outcome(builder, outcome.physical)?;
        }
        // Append only for new evidence; legacy receipt digests remain exact.
        if joint
            .channel_outcomes
            .iter()
            .any(|o| o.execution_evidence.is_some())
        {
            let domain = b"ALIFE-EXECUTED-CHANNEL-EVIDENCE-V1";
            builder.write_sequence_len(domain.len());
            for byte in domain {
                builder.write_u8(*byte);
            }
            builder.write_sequence_len(joint.channel_outcomes.len());
            for outcome in &joint.channel_outcomes {
                builder.write_u16(outcome.channel.canonical_key());
                builder.write_u8(u8::from(outcome.execution_evidence.is_some()));
                if let Some(evidence) = outcome.execution_evidence {
                    evidence.write_canonical(builder)?;
                }
            }
        }
    }
    Ok(())
}

fn validate_action_trace(trace: &ActionArbitrationTrace) -> Result<(), ScaffoldContractError> {
    trace.trace_ref.validate()?;
    validate_finite(trace.wta_result.selected_score)?;
    validate_finite(trace.score_threshold)?;
    Confidence::new(trace.confidence_threshold)?;
    for sample in trace
        .inhibition_inputs
        .iter()
        .chain(trace.inhibition_outputs.iter())
    {
        validate_finite(sample.raw_score)?;
        validate_finite(sample.bias_delta)?;
        validate_finite(sample.output_score)?;
        Confidence::new(sample.confidence.raw())?;
    }
    if let Some(action_id) = trace.wta_result.selected_action_id {
        action_id.validate()?;
    }
    Ok(())
}

fn validate_action_proposals(proposals: &[ActionProposal]) -> Result<(), ScaffoldContractError> {
    for proposal in proposals {
        validate_action_proposal(*proposal)?;
    }
    Ok(())
}

fn validate_ranked_proposal(proposal: RankedActionProposal) -> Result<(), ScaffoldContractError> {
    validate_action_proposal(proposal.proposal)?;
    validate_finite(proposal.final_score)?;
    Ok(())
}

fn validate_action_proposal(proposal: ActionProposal) -> Result<(), ScaffoldContractError> {
    proposal.action_id.validate()?;
    validate_finite(proposal.score)?;
    Confidence::new(proposal.confidence.raw())?;
    proposal.target.validate()?;
    NormalizedScalar::new(proposal.salience.raw())?;
    crate::Intensity::new(proposal.intensity.raw())?;
    if let Some(score_bias) = proposal.score_bias {
        score_bias.validate()?;
    }
    if let Some(teacher_lesson) = proposal.teacher_lesson {
        teacher_lesson.validate()?;
    }
    if let Some(motor_payload) = proposal.motor_payload {
        motor_payload.validate()?;
    }
    Ok(())
}
