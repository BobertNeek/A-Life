//! Causal three-phase ExperiencePatch and neural decision evidence.

use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    ensure_current_version, reject_if, validate_optional_target, ActionCommand, ActionKind, BiochemistryState,
    BodySnapshot, BrainClassId, CandidateActionFamily, CandidateFeatureDigest, CanonicalDigestBuilder,
    CognitiveContextFrame, CognitiveWorkReceipt, ConceptCellId, Confidence, ContractError,
    ContractError::{InvalidDecisionEvidence, MissingPhaseData, UnorderedExperiencePhase},
    ContractResult, DevelopmentState, EpisodicDecisionKeyV2, ExperienceSequenceId, FinalizedMemoryRecall, GenomeId,
    HomeostaticDelta, HomeostaticSnapshot, JointMotorCondition, MeasuredChannelObservation, MemoryId, MotorChannel,
    MotorCommandBundle, NeuralActionSelection, NormalizedScalar, OrganismId, PerceptionBaseDigest, PerceptionFrame,
    PerceptionFrameDigest, PhenotypeHash, PolicyBackend, PredictionTargetReceipt, SchemaKind, SchemaVersions,
    SensorProfile, SensorProfileProvenance, SensorySnapshot, SignedValence, TeacherPerceptionChannel, Tick, Validate,
    Vec3f, WorldEntityId,
};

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
    ) -> ContractResult<Self> {
        Self::for_phase(organism_id, sequence_id, world_tick, sensor_profile, ExperiencePatchPhase::PreActionSnapshot)
    }
    pub fn for_phase(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        sensor_profile: SensorProfileProvenance,
        phase: ExperiencePatchPhase,
    ) -> ContractResult<Self> {
        Self::with_abi(Self::ABI_VERSION, organism_id, sequence_id, world_tick, sensor_profile, phase)
    }
    fn with_abi(
        abi_version: u16,
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        sensor_profile: SensorProfileProvenance,
        phase: ExperiencePatchPhase,
    ) -> ContractResult<Self> {
        Self { abi_version, organism_id, sequence_id, world_tick, sensor_profile, phase }.validated()
    }
}

impl Validate for ExperiencePatchHeader {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_experience_abi(self.abi_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.sensor_profile.validate_contract()?;
        reject_if(self.sensor_profile.source_tick != self.world_tick, ContractError::SensorProfileMismatch)
    }
}

fn validate_experience_abi(actual: u16) -> ContractResult<()> {
    if matches!(actual, ExperiencePatchHeader::ABI_VERSION | V11_EXPERIENCE_ABI_VERSION | V12_EXPERIENCE_ABI_VERSION) {
        Ok(())
    } else {
        ensure_current_version(SchemaKind::Experience, actual)
    }
}
fn is_v12_abi(actual: u16) -> bool {
    actual == V12_EXPERIENCE_ABI_VERSION
}
fn is_v11_or_v12_abi(actual: u16) -> bool {
    matches!(actual, V11_EXPERIENCE_ABI_VERSION | V12_EXPERIENCE_ABI_VERSION)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvidenceKind {
    NeuralClosedLoopGpu,
    NeuralClosedLoopCpu,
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
    pub cognitive_context: Option<CognitiveContextFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_target: Option<PredictionTargetReceipt>,
}

impl PreActionSnapshot {
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;
    #[allow(clippy::too_many_arguments)]
    pub fn from_cpu_neural_frame(
        sequence_id: ExperienceSequenceId,
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        genome_id: GenomeId,
        genome_schema_version: u16,
        development_state: DevelopmentState,
        perception: PerceptionFrame,
    ) -> ContractResult<Self> {
        Self::from_frame(
            sequence_id,
            capacity_class_id,
            phenotype_hash,
            genome_id,
            genome_schema_version,
            development_state,
            perception,
            true,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn from_neural_frame(
        sequence_id: ExperienceSequenceId,
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        genome_id: GenomeId,
        genome_schema_version: u16,
        development_state: DevelopmentState,
        perception: PerceptionFrame,
    ) -> ContractResult<Self> {
        Self::from_frame(
            sequence_id,
            capacity_class_id,
            phenotype_hash,
            genome_id,
            genome_schema_version,
            development_state,
            perception,
            false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn from_frame(
        sequence_id: ExperienceSequenceId,
        capacity_class_id: BrainClassId,
        phenotype_hash: PhenotypeHash,
        genome_id: GenomeId,
        genome_schema_version: u16,
        development_state: DevelopmentState,
        perception: PerceptionFrame,
        cpu: bool,
    ) -> ContractResult<Self> {
        perception.validate_contract()?;
        let (sensor_profile, base_digest, frame_digest) =
            (perception.sensor_profile(), perception.base_digest(), perception.frame_digest());
        let brain_evidence = if cpu {
            PreActionBrainEvidence::NeuralClosedLoopCpu {
                capacity_class_id,
                phenotype_hash,
                sensor_profile,
                base_digest,
                frame_digest,
            }
        } else {
            PreActionBrainEvidence::NeuralClosedLoopGpu {
                capacity_class_id,
                phenotype_hash,
                sensor_profile,
                base_digest,
                frame_digest,
            }
        };
        Self {
            abi_version: Self::ABI_VERSION,
            organism_id: perception.organism_id(),
            sequence_id,
            tick: perception.tick(),
            genome_id,
            genome_schema_version,
            development_state,
            brain_evidence,
            perception,
            cognitive_context: None,
            prediction_target: None,
        }
        .validated()
    }
    ref_getters! { perception: &PerceptionFrame }
    fn with_versioned_context(
        mut self,
        ctx: CognitiveContextFrame,
        pred: PredictionTargetReceipt,
        abi_version: u16,
        prevalidated: bool,
    ) -> ContractResult<Self> {
        if !prevalidated || cfg!(debug_assertions) {
            ctx.validate_contract()?;
            pred.validate_contract()?;
        }
        self.abi_version = abi_version;
        self.cognitive_context = Some(ctx);
        self.prediction_target = Some(pred);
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
    pub fn base_digest(&self) -> ContractResult<PerceptionBaseDigest> {
        self.validate_contract()?;
        Ok(self.perception.base_digest())
    }
    pub fn frame_digest(&self) -> ContractResult<PerceptionFrameDigest> {
        self.validate_contract()?;
        Ok(self.perception.frame_digest())
    }
    pub const fn evidence_kind(&self) -> EvidenceKind {
        match self.brain_evidence {
            PreActionBrainEvidence::NeuralClosedLoopGpu { .. } => EvidenceKind::NeuralClosedLoopGpu,
            PreActionBrainEvidence::NeuralClosedLoopCpu { .. } => EvidenceKind::NeuralClosedLoopCpu,
        }
    }
    pub const fn policy_backend(&self) -> PolicyBackend {
        match self.evidence_kind() {
            EvidenceKind::NeuralClosedLoopGpu => PolicyBackend::NeuralClosedLoopGpu,
            EvidenceKind::NeuralClosedLoopCpu => PolicyBackend::NeuralClosedLoopCpu,
        }
    }
    pub fn brain_class_id(&self) -> ContractResult<BrainClassId> {
        match self.brain_evidence {
            PreActionBrainEvidence::NeuralClosedLoopGpu { capacity_class_id, .. }
            | PreActionBrainEvidence::NeuralClosedLoopCpu { capacity_class_id, .. } => Ok(capacity_class_id),
        }
    }
    fn validate_contract_inner(&self, validate_cognitive_parts: bool) -> ContractResult<()> {
        validate_experience_abi(self.abi_version)?;
        ensure_current_version(SchemaKind::Genome, self.genome_schema_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.genome_id.validate()?;
        self.development_state.validate_contract()?;
        self.perception.validate_contract()?;
        bail_if!(
            self.development_state.genome_id != self.genome_id
                || self.organism_id != self.perception.organism_id()
                || self.tick != self.perception.tick(),
            ContractError::InvalidPerceptionFrame,
        );
        match (&self.cognitive_context, &self.prediction_target) {
            (Some(ctx), Some(pred)) => {
                if validate_cognitive_parts {
                    ctx.validate_contract()?;
                    pred.validate_contract()?;
                }
                bail_if!(
                    !is_v11_or_v12_abi(self.abi_version)
                        || ctx.organism_id != self.organism_id
                        || ctx.sequence_id != self.sequence_id
                        || ctx.world_tick != self.tick
                        || pred.organism_id != self.organism_id
                        || pred.experience_sequence != self.sequence_id
                        || pred.world_tick != self.tick,
                    InvalidDecisionEvidence,
                );
            }
            (None, None) if self.abi_version == ExperiencePatchHeader::ABI_VERSION => {}
            _ => return Err(InvalidDecisionEvidence),
        }
        let (PreActionBrainEvidence::NeuralClosedLoopGpu {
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
        }) = self.brain_evidence;
        capacity_class_id.validate()?;
        reject_if(
            sensor_profile != self.perception.sensor_profile()
                || base_digest != self.perception.base_digest()
                || frame_digest != self.perception.frame_digest(),
            InvalidDecisionEvidence,
        )
    }
}

impl Validate for PreActionSnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        self.validate_contract_inner(true)
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DecisionEvidence {
    NeuralClosedLoopGpu(NeuralDecisionEvidence),
    NeuralClosedLoopCpu(NeuralDecisionEvidence),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkbenchDecisionRowSeal {
    pub backend_instance_id: NonZeroU64,
    pub handle_generation: NonZeroU32,
}

fn reject_workbench_seal<S: serde::Serializer>(_: &Option<WorkbenchDecisionRowSeal>, _: S) -> Result<S::Ok, S::Error> {
    Err(serde::ser::Error::custom("workbench decision rows are process-local"))
}

validated_record! {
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
        #[serde(skip_serializing_if = "Option::is_none", serialize_with = "reject_workbench_seal")]
        workbench_row_seal: Option<WorkbenchDecisionRowSeal>,
    } => validate_contract
}

impl<'de> Deserialize<'de> for WorkbenchDecisionRowSeal {
    fn deserialize<D: Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(D::Error::custom("workbench decision rows are process-local"))
    }
}

impl DecisionSnapshot {
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;
    pub fn with_workbench_row_seal(mut self, seal: WorkbenchDecisionRowSeal) -> Self {
        self.workbench_row_seal = Some(seal);
        self
    }
    copy_getters! { workbench_row_seal: Option<WorkbenchDecisionRowSeal> }
    #[allow(clippy::too_many_arguments)]
    pub fn from_cpu_neural_selection(
        sequence_id: ExperienceSequenceId,
        phenotype_hash: PhenotypeHash,
        dispatch_generation: u64,
        active_activation_side: u8,
        frame: &PerceptionFrame,
        selection: NeuralActionSelection,
        command: ActionCommand,
    ) -> ContractResult<Self> {
        let mut s = Self::from_neural_selection(
            sequence_id,
            phenotype_hash,
            dispatch_generation,
            active_activation_side,
            frame,
            selection,
            command,
        )?;
        let DecisionEvidence::NeuralClosedLoopGpu(ev) = s.evidence else { unreachable!() };
        s.evidence = DecisionEvidence::NeuralClosedLoopCpu(ev);
        s.validated()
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
    ) -> ContractResult<Self> {
        frame.validate_contract()?;
        selection.validate_contract()?;
        sequence_id.validate()?;
        command.validate_contract()?;
        bail_if!(dispatch_generation == 0 || active_activation_side > 1, InvalidDecisionEvidence);
        let cand = frame.candidates().get(usize::from(selection.candidate_index)).ok_or(InvalidDecisionEvidence)?;
        bail_if!(
            cand.candidate_index != selection.candidate_index
                || command.organism_id != frame.organism_id()
                || command.action_id != cand.action_id
                || command.kind != cand.kind
                || command.target_entity != cand.target.entity
                || !same_optional_vec3_bits(command.target_position, cand.target.position)
                || command.intensity.raw() != 1.0
                || command.duration_ticks != cand.min_duration
                || !same_f32_bits(command.confidence.raw(), selection.confidence.raw())
                || command.source_mask != 0
                || command.teacher_lesson.is_some()
                || command.motor_payload.is_some()
                || command.arbitration_trace.is_some(),
            InvalidDecisionEvidence,
        );
        Self {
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
                action_id: cand.action_id,
                action_family: cand.family,
                candidate_feature_digest: cand.feature_digest()?,
                logit: selection.logit,
                confidence: selection.confidence,
            }),
            episodic_key: None,
            selected_bundle: None,
            prediction_target: None,
            cognitive_work: None,
            workbench_row_seal: None,
        }
        .validated()
    }
    pub const fn evidence_kind(&self) -> EvidenceKind {
        match self.evidence {
            DecisionEvidence::NeuralClosedLoopGpu(_) => EvidenceKind::NeuralClosedLoopGpu,
            DecisionEvidence::NeuralClosedLoopCpu(_) => EvidenceKind::NeuralClosedLoopCpu,
        }
    }
    pub const fn policy_backend(&self) -> PolicyBackend {
        match self.evidence_kind() {
            EvidenceKind::NeuralClosedLoopGpu => PolicyBackend::NeuralClosedLoopGpu,
            EvidenceKind::NeuralClosedLoopCpu => PolicyBackend::NeuralClosedLoopCpu,
        }
    }
    pub fn neural_evidence(&self) -> ContractResult<&NeuralDecisionEvidence> {
        match &self.evidence {
            DecisionEvidence::NeuralClosedLoopGpu(e) | DecisionEvidence::NeuralClosedLoopCpu(e) => Ok(e),
        }
    }
    pub fn with_finalized_memory_recall(
        mut self,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        selected_candidate_index: u16,
    ) -> ContractResult<Self> {
        let bad = ContractError::InvalidMemoryQuery;
        self.validate_contract()?;
        recall.validate_for_frame(frame)?;
        let ev = self.neural_evidence()?;
        bail_if!(self.episodic_key.is_some() || selected_candidate_index != ev.candidate_index, bad);
        let idx = usize::from(selected_candidate_index);
        let cand = frame.candidates().get(idx).ok_or(bad)?;
        let key = recall.candidate_keys().get(idx).ok_or(bad)?;
        key.validate_contract()?;
        key.query().validate_against_frame(frame, cand)?;
        let q = key.query();
        bail_if!(
            cand.candidate_index != selected_candidate_index
                || q.organism_id() != frame.organism_id()
                || q.tick() != frame.tick()
                || q.profile() != frame.profile_provenance().identity()
                || q.action_id() != ev.action_id
                || q.action_kind() != cand.kind
                || q.action_family() != ev.action_family
                || q.candidate_feature_digest() != ev.candidate_feature_digest
                || q.base_frame_digest() != ev.base_digest
                || key.retrieval_context_digest() != frame.context().canonical_digest()
                || key.final_frame_digest() != ev.frame_digest
                || recall.base_frame_digest() != ev.base_digest
                || recall.context_digest() != frame.context().canonical_digest()
                || recall.final_frame_digest() != ev.frame_digest,
            bad,
        );
        self.episodic_key = Some(key.clone());
        self.validated()
    }
    pub const fn episodic_key(&self) -> Option<&EpisodicDecisionKeyV2> {
        self.episodic_key.as_ref()
    }
}

impl Validate for DecisionSnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        let bad = InvalidDecisionEvidence;
        validate_experience_abi(self.abi_version)?;
        ensure_current_version(SchemaKind::ActionAbi, self.action_abi_version)?;
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.selected_action.validate_contract()?;
        bail_if!(self.selected_action.organism_id != self.organism_id, ContractError::MismatchedCreatureId);
        Confidence::new(self.confidence.raw())?;
        match (
            is_v11_or_v12_abi(self.abi_version),
            &self.selected_bundle,
            &self.prediction_target,
            &self.cognitive_work,
        ) {
            (true, Some(bundle), Some(pred), Some(work)) => {
                bundle.validate_contract()?;
                pred.validate_contract()?;
                work.validate_contract()?;
                bail_if!(
                    bundle.organism_id != self.organism_id
                        || bundle.sequence_id != self.sequence_id
                        || bundle.tick != self.decision_tick
                        || pred.organism_id != self.organism_id
                        || pred.experience_sequence != self.sequence_id
                        || pred.world_tick != self.decision_tick
                        || pred.decision != self.selected_action.action_id
                        || !bundle.channels.iter().any(|c| c.primitive == pred.decision)
                        || pred.motor_condition != JointMotorCondition::from_bundle(bundle)?,
                    bad,
                );
            }
            (false, None, None, None) => {}
            _ => return Err(bad),
        }
        let ev = self.neural_evidence()?;
        ev.action_id.validate()?;
        Confidence::new(ev.confidence.raw())?;
        bail_if!(
            ev.dispatch_generation == 0
                || ev.active_activation_side > 1
                || !ev.logit.is_finite()
                || ev.action_id != self.selected_action.action_id
                || !ev.action_family.is_compatible_with(self.selected_action.kind)
                || !same_f32_bits(ev.confidence.raw(), self.confidence.raw())
                || !same_f32_bits(ev.confidence.raw(), self.selected_action.confidence.raw()),
            bad,
        );
        if let Some(key) = &self.episodic_key {
            key.validate_contract()?;
            let q = key.query();
            bail_if!(
                q.organism_id() != self.organism_id
                    || q.tick() != self.decision_tick
                    || q.candidate_index() != ev.candidate_index
                    || q.action_id() != ev.action_id
                    || q.action_kind() != self.selected_action.kind
                    || q.action_family() != ev.action_family
                    || q.candidate_feature_digest() != ev.candidate_feature_digest
                    || q.base_frame_digest() != ev.base_digest
                    || key.final_frame_digest() != ev.frame_digest,
                bad,
            );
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
    fn validate_contract(&self) -> ContractResult<()> {
        validate_optional_target(self.target_entity)?;
        self.displacement.validate()?;
        if let Some(n) = self.collision_normal {
            n.validate()?;
        }
        NormalizedScalar::new(self.energy_cost.raw())?;
        Ok(())
    }
}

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
    ) -> ContractResult<Self> {
        Self { schema_version: 1, primitive, command_target, succeeded, body_inputs }.validated()
    }
    pub fn write_canonical(&self, b: &mut CanonicalDigestBuilder) -> ContractResult<()> {
        self.validate_contract()?;
        b.write_u16(self.schema_version);
        b.write_u32(self.primitive.raw());
        b.write_u64(self.command_target.map_or(0, |id| id.raw()));
        b.write_u8(u8::from(self.succeeded));
        let bi = self.body_inputs;
        b.write_f32s(&[
            bi.energy,
            bi.damage,
            bi.temperature_stress,
            bi.nutrition,
            bi.social_contact,
            bi.player_reward,
            bi.social_disapproval_v1,
            bi.play_stimulation,
            bi.perceived_novelty,
            bi.investigation,
            bi.sleep_recovery,
            bi.mating_opportunity,
        ])?;
        if bi.ingested_repair_v1 != 0.0 {
            b.write_bytes(b"ingested-repair-v1");
            b.write_f32(bi.ingested_repair_v1)?;
        }
        Ok(())
    }
}

impl Validate for ExecutedChannelEvidenceV1 {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.schema_version != 1, InvalidDecisionEvidence);
        self.primitive.validate()?;
        validate_optional_target(self.command_target)?;
        self.body_inputs.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelPhysicalOutcome {
    pub channel: MotorChannel,
    pub physical: PhysicalActionOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_evidence: Option<ExecutedChannelEvidenceV1>,
}

impl ChannelPhysicalOutcome {
    pub fn new(channel: MotorChannel, physical: PhysicalActionOutcome) -> ContractResult<Self> {
        Self { channel, physical, execution_evidence: None }.validated()
    }
    pub fn with_execution_evidence(mut self, evidence: ExecutedChannelEvidenceV1) -> ContractResult<Self> {
        self.execution_evidence = Some(evidence);
        self.validated()
    }
}

impl Validate for ChannelPhysicalOutcome {
    fn validate_contract(&self) -> ContractResult<()> {
        self.physical.validate_contract()?;
        if let Some(ev) = self.execution_evidence {
            ev.validate_contract()?;
            bail_if!(
                self.physical.contact == PhysicalContactKind::Consumed
                    && (!ev.succeeded
                        || ev.command_target.is_none()
                        || ev.command_target != self.physical.target_entity),
                InvalidDecisionEvidence,
            );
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
    ) -> ContractResult<Self> {
        Self { execution, channel_observations, channel_outcomes: Vec::new() }.validated()
    }
    pub fn with_channel_outcomes(mut self, channel_outcomes: Vec<ChannelPhysicalOutcome>) -> ContractResult<Self> {
        self.channel_outcomes = channel_outcomes;
        self.validated()
    }
}

impl Validate for JointPhysicalOutcome {
    fn validate_contract(&self) -> ContractResult<()> {
        self.execution.validate_contract()?;
        bail_if!(
            self.channel_observations.len() > crate::MAX_MOTOR_CHANNELS
                || self.channel_outcomes.len() > crate::MAX_MOTOR_CHANNELS,
            ContractError::InvalidActionDecision,
        );
        self.channel_observations.iter().try_for_each(Validate::validate_contract)?;
        self.channel_outcomes.iter().try_for_each(Validate::validate_contract)?;
        reject_if(
            self.channel_observations
                .iter()
                .enumerate()
                .any(|(i, o)| self.channel_observations[..i].iter().any(|p| p.channel == o.channel))
                || self
                    .channel_outcomes
                    .iter()
                    .enumerate()
                    .any(|(i, o)| self.channel_outcomes[..i].iter().any(|p| p.channel == o.channel)),
            ContractError::InvalidActionDecision,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConceptHint {
    pub concept_id: ConceptCellId,
    pub salience: NormalizedScalar,
    pub contradiction_observed: bool,
}
impl Validate for ConceptHint {
    fn validate_contract(&self) -> ContractResult<()> {
        self.concept_id.validate()?;
        NormalizedScalar::new(self.salience.raw()).map(|_| ())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryHint {
    pub memory_id: MemoryId,
    pub salience: NormalizedScalar,
}
impl Validate for MemoryHint {
    fn validate_contract(&self) -> ContractResult<()> {
        self.memory_id.validate()?;
        NormalizedScalar::new(self.salience.raw()).map(|_| ())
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
    fn validate_contract(&self) -> ContractResult<()> {
        validate_optional_target(self.source_entity)?;
        SignedValence::new(self.valence.raw())?;
        Confidence::new(self.confidence.raw()).map(|_| ())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasuredPhysiologyTransition {
    pub before: BiochemistryState,
    pub after: BiochemistryState,
    pub homeostatic_delta: HomeostaticDelta,
    pub energy_delta: SignedValence,
    pub pain_delta: SignedValence,
}

impl MeasuredPhysiologyTransition {
    pub fn new(before: BiochemistryState, after: BiochemistryState) -> ContractResult<Self> {
        before.validate_contract()?;
        after.validate_contract()?;
        bail_if!(before.source_genome_id != after.source_genome_id, ContractError::BrainOwnershipMismatch);
        Tick::validate_monotonic(before.tick, after.tick)?;
        Self {
            homeostatic_delta: measured_homeostatic_delta(before.homeostasis, after.homeostasis)?,
            energy_delta: SignedValence::new(after.body.energy - before.body.energy)?,
            pain_delta: SignedValence::new(after.homeostasis.drives.pain - before.homeostasis.drives.pain)?,
            before,
            after,
        }
        .validated()
    }
    pub fn aversive_harm(&self) -> f32 {
        self.pain_delta.raw().max(0.0)
    }
    pub fn homeostatic_improvement(&self) -> f32 {
        self.before.value_profile().value_change(self.homeostatic_delta)
    }
    pub fn aversive_value(&self) -> f32 {
        (self.before.value_profile().injury * self.aversive_harm()).clamp(0.0, 1.0)
    }
}

impl Validate for MeasuredPhysiologyTransition {
    fn validate_contract(&self) -> ContractResult<()> {
        self.before.validate_contract()?;
        self.after.validate_contract()?;
        bail_if!(self.before.source_genome_id != self.after.source_genome_id, ContractError::BrainOwnershipMismatch);
        bail_if!(self.before.value_profile() != self.after.value_profile(), ContractError::LearningEvidenceMismatch);
        Tick::validate_monotonic(self.before.tick, self.after.tick)?;
        reject_if(
            measured_homeostatic_delta(self.before.homeostasis, self.after.homeostasis)? != self.homeostatic_delta
                || self.energy_delta.raw().to_bits() != (self.after.body.energy - self.before.body.energy).to_bits()
                || self.pain_delta.raw().to_bits()
                    != (self.after.homeostasis.drives.pain - self.before.homeostasis.drives.pain).to_bits(),
            ContractError::LearningEvidenceMismatch,
        )
    }
}

fn measured_homeostatic_delta(
    before: HomeostaticSnapshot,
    after: HomeostaticSnapshot,
) -> ContractResult<HomeostaticDelta> {
    HomeostaticDelta {
        drives: after.drives.delta_from(before.drives),
        hormones: after.hormones.delta_from(before.hormones),
    }
    .validated()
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
    pub pain_delta: NormalizedScalar,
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
    ) -> ContractResult<Self> {
        Self {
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
        }
        .validated()
    }
    fn with_versioned_joint(
        mut self,
        abi_version: u16,
        joint: JointPhysicalOutcome,
        work: CognitiveWorkReceipt,
    ) -> ContractResult<Self> {
        joint.validate_contract()?;
        work.validate_contract()?;
        bail_if!(
            abi_version == V11_EXPERIENCE_ABI_VERSION && !joint.channel_outcomes.is_empty(),
            InvalidDecisionEvidence
        );
        self.abi_version = abi_version;
        self.physical = joint.execution;
        self.joint = Some(joint);
        self.cognitive_work = Some(work);
        self.validated()
    }
    pub fn with_v11_joint(self, joint: JointPhysicalOutcome, work: CognitiveWorkReceipt) -> ContractResult<Self> {
        self.with_versioned_joint(V11_EXPERIENCE_ABI_VERSION, joint, work)
    }
    pub fn with_v12_joint(self, joint: JointPhysicalOutcome, work: CognitiveWorkReceipt) -> ContractResult<Self> {
        self.with_versioned_joint(V12_EXPERIENCE_ABI_VERSION, joint, work)
    }
    pub fn with_measured_physiology(mut self, transition: MeasuredPhysiologyTransition) -> ContractResult<Self> {
        transition.validate_contract()?;
        self.homeostatic_delta = transition.homeostatic_delta;
        self.energy_delta = transition.energy_delta;
        self.pain_delta = NormalizedScalar::new(transition.aversive_harm())?;
        self.reward_valence = SignedValence::ZERO;
        self.measured_physiology = Some(transition);
        self.validated()
    }
    pub fn experienced_valence(&self) -> SignedValence {
        match self.measured_physiology.as_ref() {
            Some(p) => SignedValence::new(
                (p.homeostatic_improvement()
                    - p.aversive_value()
                    - self.frustration_delta.raw() * p.before.value_profile().disappointment)
                    .clamp(-1.0, 1.0),
            )
            .expect("validated biological value is finite and bounded"),
            None => self.reward_valence,
        }
    }
}

pub fn representative_joint_channel_outcome<'a>(
    selected: &ActionCommand,
    joint: &'a JointPhysicalOutcome,
) -> Option<&'a ChannelPhysicalOutcome> {
    let channel = match selected.kind {
        ActionKind::Idle | ActionKind::Hold | ActionKind::Rest | ActionKind::Inspect | ActionKind::Gesture => {
            MotorChannel::Posture
        }
        ActionKind::Move => MotorChannel::Locomotion,
        ActionKind::Look => MotorChannel::Orientation,
        ActionKind::Interact | ActionKind::Write => MotorChannel::Manipulation,
        ActionKind::Vocalize => MotorChannel::Vocal,
    };
    joint.channel_outcomes.iter().find(|e| {
        e.channel == channel
            && e.execution_evidence
                .is_some_and(|ev| ev.primitive == selected.action_id && ev.command_target == selected.target_entity)
    })
}

pub fn representative_joint_succeeded(selected: &ActionCommand, joint: &JointPhysicalOutcome, fallback: bool) -> bool {
    representative_joint_channel_outcome(selected, joint)
        .and_then(|e| e.execution_evidence)
        .map_or(fallback, |ev| ev.succeeded)
}

pub fn failed_representative_with_sibling_benefit(decision: &DecisionSnapshot, outcome: &PostActionOutcome) -> bool {
    let Some(joint) = outcome.joint.as_ref() else {
        return false;
    };
    let Some(rep) = representative_joint_channel_outcome(&decision.selected_action, joint) else {
        return false;
    };
    let Some(rep_ev) = rep.execution_evidence else {
        return false;
    };
    let has_app = |b: &crate::BodyEventDelta| {
        b.nutrition > 0.0 || b.play_stimulation > 0.0 || b.sleep_recovery > 0.0 || b.ingested_repair_v1 > 0.0
    };
    if rep_ev.succeeded || has_app(&rep_ev.body_inputs) {
        return false;
    }
    joint.channel_outcomes.iter().any(|e| {
        e.channel != rep.channel && e.execution_evidence.is_some_and(|ev| ev.succeeded && has_app(&ev.body_inputs))
    })
}

impl Validate for PostActionOutcome {
    fn validate_contract(&self) -> ContractResult<()> {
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
        self.concept_hints.iter().try_for_each(Validate::validate_contract)?;
        self.memory_hints.iter().try_for_each(Validate::validate_contract)?;
        if let Some(fb) = self.teacher_feedback {
            fb.validate_contract()?;
        }
        if let Some(t) = self.measured_physiology {
            t.validate_contract()?;
            bail_if!(
                t.after.tick != self.outcome_tick
                    || t.homeostatic_delta != self.homeostatic_delta
                    || t.energy_delta != self.energy_delta
                    || self.reward_valence != SignedValence::ZERO,
                ContractError::LearningEvidenceMismatch,
            );
        }
        match (&self.joint, &self.cognitive_work) {
            (Some(joint), Some(work)) => {
                bail_if!(!is_v11_or_v12_abi(self.abi_version), InvalidDecisionEvidence);
                joint.validate_contract()?;
                work.validate_contract()?;
                bail_if!(
                    (self.abi_version == V11_EXPERIENCE_ABI_VERSION && !joint.channel_outcomes.is_empty())
                        || joint.execution != self.physical,
                    InvalidDecisionEvidence,
                );
                bail_if!(self.measured_physiology.is_none(), ContractError::LearningEvidenceMismatch);
            }
            (None, None) if self.abi_version == ExperiencePatchHeader::ABI_VERSION => {}
            _ => return Err(InvalidDecisionEvidence),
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
    pub fn pending_decision(&self) -> ContractResult<(&PreActionSnapshot, &DecisionSnapshot)> {
        bail_if!(
            self.next_phase != ExperiencePatchPhase::PostActionOutcome || self.outcome.is_some(),
            UnorderedExperiencePhase
        );
        let pre = self.pre_action.as_ref().ok_or(MissingPhaseData)?;
        let dec = self.decision.as_ref().ok_or(MissingPhaseData)?;
        pre.validate_contract()?;
        dec.validate_contract()?;
        validate_same_sequence(self.sequence_id, pre.sequence_id)?;
        validate_same_sequence(self.sequence_id, dec.sequence_id)?;
        validate_same_creature(pre.organism_id, dec.organism_id)?;
        validate_decision_binding(pre, dec)?;
        Ok((pre, dec))
    }
    pub fn record_pre_action(mut self, pre_action: PreActionSnapshot) -> ContractResult<Self> {
        bail_if!(self.next_phase != ExperiencePatchPhase::PreActionSnapshot, UnorderedExperiencePhase);
        self.sequence_id.validate()?;
        pre_action.validate_contract()?;
        bail_if!(pre_action.sequence_id != self.sequence_id, ContractError::InvalidId);
        self.pre_action = Some(pre_action);
        self.next_phase = ExperiencePatchPhase::DecisionSnapshot;
        Ok(self)
    }
    pub fn record_decision(mut self, decision: DecisionSnapshot) -> ContractResult<Self> {
        bail_if!(self.next_phase != ExperiencePatchPhase::DecisionSnapshot, UnorderedExperiencePhase);
        let pre = self.pre_action.as_ref().ok_or(MissingPhaseData)?;
        decision.validate_contract()?;
        validate_same_sequence(self.sequence_id, decision.sequence_id)?;
        validate_same_creature(pre.organism_id, decision.organism_id)?;
        Tick::validate_monotonic(pre.tick, decision.decision_tick)?;
        validate_decision_binding(pre, &decision)?;
        self.decision = Some(decision);
        self.next_phase = ExperiencePatchPhase::PostActionOutcome;
        Ok(self)
    }
    pub fn record_outcome(mut self, outcome: PostActionOutcome) -> ContractResult<Self> {
        bail_if!(self.next_phase != ExperiencePatchPhase::PostActionOutcome, UnorderedExperiencePhase);
        let pre = self.pre_action.as_ref().ok_or(MissingPhaseData)?;
        let dec = self.decision.as_ref().ok_or(MissingPhaseData)?;
        outcome.validate_contract()?;
        validate_same_sequence(self.sequence_id, outcome.sequence_id)?;
        validate_same_creature(pre.organism_id, outcome.organism_id)?;
        Tick::validate_monotonic(dec.decision_tick, outcome.outcome_tick)?;
        self.outcome = Some(outcome);
        self.next_phase = ExperiencePatchPhase::Sealed;
        Ok(self)
    }
    pub fn seal(self) -> ContractResult<ExperiencePatch> {
        let pre = self.pre_action.ok_or(MissingPhaseData)?;
        let dec = self.decision.ok_or(MissingPhaseData)?;
        let out = self.outcome.ok_or(MissingPhaseData)?;
        let header = ExperiencePatchHeader::for_phase(
            pre.organism_id,
            self.sequence_id,
            pre.tick,
            pre.perception().profile_provenance(),
            ExperiencePatchPhase::Sealed,
        )?;
        let patch = ExperiencePatch(Arc::new(ExperiencePatchInner {
            header,
            pre_action: pre,
            decision: dec,
            outcome: out,
            prediction_target: None,
            cognitive_work: None,
            cached_pre_action_context_digest: None,
        }));
        patch.validate_contract()?;
        Ok(patch)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    fn eq(&self, o: &Self) -> bool {
        self.header == o.header
            && self.pre_action == o.pre_action
            && self.decision == o.decision
            && self.outcome == o.outcome
            && self.prediction_target == o.prediction_target
            && self.cognitive_work == o.cognitive_work
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExperiencePatch(Arc<ExperiencePatchInner>);

impl ExperiencePatch {
    pub const ABI_VERSION: u16 = ExperiencePatchHeader::ABI_VERSION;
    pub const V11_ABI_VERSION: u16 = V11_EXPERIENCE_ABI_VERSION;
    pub const V12_ABI_VERSION: u16 = V12_EXPERIENCE_ABI_VERSION;
    pub fn new_with_decision(
        pre_action: PreActionSnapshot,
        decision: DecisionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
    ) -> ContractResult<Self> {
        bail_if!(!is_v11_or_v12_abi(outcome.abi_version), InvalidDecisionEvidence);
        Self::seal_versioned(
            pre_action,
            decision,
            bundle,
            outcome,
            prediction_target,
            cognitive_work,
            cognitive_context,
            false,
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new_v12_with_decision_validated(
        pre_action: PreActionSnapshot,
        decision: DecisionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
        cached_pre_action_context_digest: Option<[u64; 4]>,
    ) -> ContractResult<Self> {
        bail_if!(outcome.abi_version != Self::V12_ABI_VERSION, InvalidDecisionEvidence);
        #[cfg(debug_assertions)]
        if let Some(cached) = cached_pre_action_context_digest {
            bail_if!(cached != cognitive_context.canonical_digest()?, InvalidDecisionEvidence);
        }
        Self::seal_versioned(
            pre_action,
            decision,
            bundle,
            outcome,
            prediction_target,
            cognitive_work,
            cognitive_context,
            true,
            cached_pre_action_context_digest,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn seal_versioned(
        pre_action: PreActionSnapshot,
        mut decision: DecisionSnapshot,
        bundle: MotorCommandBundle,
        outcome: PostActionOutcome,
        prediction_target: PredictionTargetReceipt,
        cognitive_work: CognitiveWorkReceipt,
        cognitive_context: CognitiveContextFrame,
        prevalidated: bool,
        cached_pre_action_context_digest: Option<[u64; 4]>,
    ) -> ContractResult<Self> {
        let abi_version = outcome.abi_version;
        let pre_action = pre_action.with_versioned_context(
            cognitive_context,
            prediction_target.clone(),
            abi_version,
            prevalidated,
        )?;
        decision.abi_version = abi_version;
        decision.selected_bundle = Some(bundle);
        decision.prediction_target = Some(prediction_target.clone());
        decision.cognitive_work = Some(cognitive_work);
        outcome.validate_contract()?;
        bail_if!(
            outcome.organism_id != pre_action.organism_id
                || outcome.sequence_id != pre_action.sequence_id
                || outcome.joint.is_none()
                || outcome.cognitive_work.as_ref() != Some(&cognitive_work),
            InvalidDecisionEvidence,
        );
        if !prevalidated || cfg!(debug_assertions) {
            decision.validate_contract()?;
            prediction_target.validate_contract()?;
        }
        cognitive_work.validate_contract()?;
        let header = ExperiencePatchHeader::with_abi(
            abi_version,
            pre_action.organism_id,
            pre_action.sequence_id,
            pre_action.tick,
            pre_action.perception().profile_provenance(),
            ExperiencePatchPhase::Sealed,
        )?;
        let patch = Self(Arc::new(ExperiencePatchInner {
            header,
            pre_action,
            decision,
            outcome,
            prediction_target: Some(prediction_target),
            cognitive_work: Some(cognitive_work),
            cached_pre_action_context_digest,
        }));
        patch.validate_cross_part_contract(false)?;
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
    pub fn causal_digest(&self) -> ContractResult<[u64; 4]> {
        self.validate_contract()?;
        self.causal_digest_runtime()
    }
    pub fn causal_digest_runtime(&self) -> ContractResult<[u64; 4]> {
        let inner = self.0.as_ref();
        let domain = if is_v12_abi(inner.header.abi_version) {
            V12_EXPERIENCE_PATCH_DIGEST_DOMAIN
        } else {
            b"ALIFE-V11-EXPERIENCE-PATCH"
        };
        let mut b = CanonicalDigestBuilder::new(domain);
        b.write_u16(inner.header.abi_version);
        b.write_u64s(&[inner.header.organism_id.raw(), inner.header.sequence_id.raw(), inner.header.world_tick.raw()]);
        if let Some(ctx) = &inner.pre_action.cognitive_context {
            let d = match inner.cached_pre_action_context_digest {
                Some(d) => d,
                None => ctx.canonical_digest()?,
            };
            b.write_u64s(&d);
        }
        if let Some(bundle) = self.selected_bundle() {
            b.write_u64s(&bundle.canonical_digest()?);
        }
        if let Some(pred) = self.prediction_target() {
            b.write_u64s(&pred.canonical_digest()?);
        }
        if let Some(work) = self.cognitive_work() {
            b.write_u64s(&work.canonical_digest()?);
        }
        write_physical_outcome(&mut b, inner.outcome.physical)?;
        b.write_opt(inner.outcome.joint.as_ref(), write_joint_channel_observations)?;
        Ok(b.finish256())
    }
    fn validate_cross_part_contract(&self, validate_parts: bool) -> ContractResult<()> {
        let inner = self.0.as_ref();
        inner.header.validate_contract()?;
        bail_if!(inner.header.phase != ExperiencePatchPhase::Sealed, UnorderedExperiencePhase);
        bail_if!(
            inner.pre_action.abi_version != inner.header.abi_version
                || inner.decision.abi_version != inner.header.abi_version
                || inner.outcome.abi_version != inner.header.abi_version,
            InvalidDecisionEvidence,
        );
        if validate_parts {
            inner.pre_action.validate_contract()?;
            inner.decision.validate_contract()?;
            inner.outcome.validate_contract()?;
        }
        validate_same_sequence(inner.header.sequence_id, inner.pre_action.sequence_id)?;
        validate_same_sequence(inner.header.sequence_id, inner.decision.sequence_id)?;
        validate_same_sequence(inner.header.sequence_id, inner.outcome.sequence_id)?;
        validate_same_creature(inner.header.organism_id, inner.pre_action.organism_id)?;
        validate_same_creature(inner.header.organism_id, inner.decision.organism_id)?;
        validate_same_creature(inner.header.organism_id, inner.outcome.organism_id)?;
        bail_if!(inner.header.world_tick != inner.pre_action.tick, ContractError::InvalidPerceptionFrame);
        bail_if!(
            inner.header.sensor_profile != inner.pre_action.perception().profile_provenance(),
            ContractError::SensorProfileMismatch
        );
        Tick::validate_monotonic(inner.pre_action.tick, inner.decision.decision_tick)?;
        Tick::validate_monotonic(inner.decision.decision_tick, inner.outcome.outcome_tick)?;
        validate_decision_binding(&inner.pre_action, &inner.decision)?;
        if is_v11_or_v12_abi(inner.header.abi_version) {
            let pred = inner.prediction_target.as_ref().ok_or(MissingPhaseData)?;
            let work = inner.cognitive_work.as_ref().ok_or(MissingPhaseData)?;
            bail_if!(
                inner.decision.prediction_target.as_ref() != Some(pred)
                    || inner.decision.cognitive_work.as_ref() != Some(work)
                    || inner.pre_action.prediction_target.as_ref() != Some(pred)
                    || inner.outcome.cognitive_work.as_ref() != Some(work)
                    || inner.decision.selected_bundle.is_none()
                    || pred.organism_id != inner.header.organism_id
                    || pred.experience_sequence != inner.header.sequence_id
                    || pred.world_tick != inner.header.world_tick
                    || inner.outcome.joint.is_none(),
                InvalidDecisionEvidence,
            );
            let bundle = inner.decision.selected_bundle.as_ref().ok_or(MissingPhaseData)?;
            bail_if!(
                bundle.organism_id != inner.header.organism_id
                    || bundle.sequence_id != inner.header.sequence_id
                    || bundle.tick != inner.header.world_tick,
                InvalidDecisionEvidence,
            );
            validate_joint_channel_outcomes_against_bundle(
                inner.outcome.joint.as_ref().ok_or(MissingPhaseData)?,
                bundle,
            )?;
        } else {
            bail_if!(inner.prediction_target.is_some() || inner.cognitive_work.is_some(), InvalidDecisionEvidence);
        }
        Ok(())
    }
}

impl Validate for ExperiencePatch {
    fn validate_contract(&self) -> ContractResult<()> {
        self.validate_cross_part_contract(true)
    }
}

fn validate_joint_channel_outcomes_against_bundle(
    joint: &JointPhysicalOutcome,
    bundle: &MotorCommandBundle,
) -> ContractResult<()> {
    if joint.channel_outcomes.is_empty() {
        return Ok(());
    }
    let mut expected: Vec<_> = bundle.channels.iter().map(|c| c.channel.canonical_key()).collect();
    let mut actual: Vec<_> = joint.channel_outcomes.iter().map(|o| o.channel.canonical_key()).collect();
    expected.sort_unstable();
    actual.sort_unstable();
    bail_if!(actual != expected, InvalidDecisionEvidence);
    for o in &joint.channel_outcomes {
        if let Some(ev) = o.execution_evidence {
            let cmd = bundle.channels.iter().find(|c| c.channel == o.channel).ok_or(InvalidDecisionEvidence)?;
            bail_if!(
                ev.primitive != cmd.primitive || ev.command_target != cmd.target.and_then(|t| t.entity),
                InvalidDecisionEvidence
            );
        }
    }
    Ok(())
}

fn validate_same_sequence(expected: ExperienceSequenceId, actual: ExperienceSequenceId) -> ContractResult<()> {
    expected.validate()?;
    actual.validate()?;
    reject_if(expected != actual, ContractError::InvalidId)
}

fn validate_same_creature(expected: OrganismId, actual: OrganismId) -> ContractResult<()> {
    expected.validate()?;
    actual.validate()?;
    reject_if(expected != actual, ContractError::MismatchedCreatureId)
}

fn validate_decision_binding(pre: &PreActionSnapshot, dec: &DecisionSnapshot) -> ContractResult<()> {
    let bad = InvalidDecisionEvidence;
    bail_if!(pre.policy_backend() != dec.policy_backend(), bad);
    let (PreActionBrainEvidence::NeuralClosedLoopGpu { phenotype_hash, base_digest, frame_digest, .. }
    | PreActionBrainEvidence::NeuralClosedLoopCpu { phenotype_hash, base_digest, frame_digest, .. }) =
        &pre.brain_evidence;
    let ev = dec.neural_evidence()?;
    let frame = pre.perception();
    let cand = frame.candidates().get(usize::from(ev.candidate_index)).ok_or(bad)?;
    bail_if!(
        pre.tick != dec.decision_tick
            || phenotype_hash != &ev.phenotype_hash
            || base_digest != &ev.base_digest
            || frame_digest != &ev.frame_digest
            || *base_digest != frame.base_digest()
            || *frame_digest != frame.frame_digest()
            || cand.candidate_index != ev.candidate_index
            || cand.action_id != ev.action_id
            || cand.family != ev.action_family
            || cand.feature_digest()? != ev.candidate_feature_digest
            || cand.action_id != dec.selected_action.action_id
            || cand.kind != dec.selected_action.kind
            || cand.target.entity != dec.selected_action.target_entity
            || !same_optional_vec3_bits(cand.target.position, dec.selected_action.target_position)
            || dec.selected_action.intensity.raw() != 1.0
            || dec.selected_action.duration_ticks != cand.min_duration
            || dec.selected_action.source_mask != 0
            || dec.selected_action.teacher_lesson.is_some()
            || dec.selected_action.motor_payload.is_some()
            || dec.selected_action.arbitration_trace.is_some(),
        bad,
    );
    if let Some(key) = dec.episodic_key() {
        key.validate_contract()?;
        key.query().validate_against_frame(frame, cand)?;
        let q = key.query();
        bail_if!(
            q.organism_id() != pre.organism_id
                || q.tick() != pre.tick
                || q.profile() != frame.profile_provenance().identity()
                || q.candidate_index() != ev.candidate_index
                || q.action_id() != cand.action_id
                || q.action_kind() != cand.kind
                || q.action_family() != cand.family
                || q.candidate_feature_digest() != cand.feature_digest()?
                || q.base_frame_digest() != frame.base_digest()
                || key.retrieval_context_digest() != frame.context().canonical_digest()
                || key.final_frame_digest() != frame.frame_digest(),
            bad,
        );
    }
    Ok(())
}

fn same_f32_bits(l: f32, r: f32) -> bool {
    l.to_bits() == r.to_bits()
}
fn same_optional_vec3_bits(l: Option<Vec3f>, r: Option<Vec3f>) -> bool {
    match (l, r) {
        (None, None) => true,
        (Some(l), Some(r)) => same_f32_bits(l.x, r.x) && same_f32_bits(l.y, r.y) && same_f32_bits(l.z, r.z),
        _ => false,
    }
}

fn write_physical_outcome(b: &mut CanonicalDigestBuilder, o: PhysicalActionOutcome) -> ContractResult<()> {
    b.write_u8(o.contact as u8);
    b.write_opt_with(o.target_entity, |b, e| b.write_u64(e.raw()));
    b.write_f32s(&[o.displacement.x, o.displacement.y, o.displacement.z])?;
    b.write_opt(o.collision_normal, |b, n| b.write_f32s(&[n.x, n.y, n.z]))?;
    b.write_f32(o.energy_cost.raw())
}

fn write_u8_seq(b: &mut CanonicalDigestBuilder, bytes: &[u8]) {
    b.write_sequence_len(bytes.len());
    b.write_u8s(bytes);
}

fn write_joint_channel_observations(
    b: &mut CanonicalDigestBuilder,
    joint: &JointPhysicalOutcome,
) -> ContractResult<()> {
    b.try_write_seq(&joint.channel_observations, |b, o| {
        b.write_u16(o.channel.canonical_key());
        b.write_u8(u8::from(o.executed));
        b.write_f32s(&[o.measured_intensity.raw(), o.displacement.x, o.displacement.y, o.displacement.z])
    })?;
    if !joint.channel_outcomes.is_empty() {
        write_u8_seq(b, V12_CHANNEL_OUTCOMES_DIGEST_DOMAIN);
        b.try_write_seq(&joint.channel_outcomes, |b, o| {
            b.write_u16(o.channel.canonical_key());
            write_physical_outcome(b, o.physical)
        })?;
        if joint.channel_outcomes.iter().any(|o| o.execution_evidence.is_some()) {
            write_u8_seq(b, b"ALIFE-EXECUTED-CHANNEL-EVIDENCE-V1");
            b.try_write_seq(&joint.channel_outcomes, |b, o| {
                b.write_u16(o.channel.canonical_key());
                b.write_u8(u8::from(o.execution_evidence.is_some()));
                if let Some(ev) = o.execution_evidence {
                    ev.write_canonical(b)?;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}
