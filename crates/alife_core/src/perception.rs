//! Same-tick perception and unscored action-candidate records.

use std::sync::Arc;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    ensure_current_version, reject_if, ActionCommand, ActionId, ActionKind, ActionTarget, CanonicalDigestBuilder,
    Confidence, ContextStreams, ContractError, ContractError::InvalidPerceptionFrame, ContractResult, DurationTicks,
    GroundedObjectSlotV1, HeardToken, HomeostaticSnapshot, Intensity, LanguageContextSnapshot, NormalizedScalar,
    OrganismId, Pose, SchemaKind, SchemaVersions, SensorProfileProvenance, SensoryChannels, SensorySnapshot,
    SocialContextSnapshot, Tick, Validate, Vec3f, Velocity, MAX_GROUNDED_OBJECT_SLOTS,
};

pub const CANDIDATE_FEATURE_COUNT: usize = 24;
pub const MAX_ACTION_CANDIDATES: usize = 32;
pub const TERRAIN_MOTION_CEILING_PER_TICK: f32 = 4.0 / crate::WORLD_TICKS_PER_SECOND as f32;

const PERCEPTION_BASE_DOMAIN: &[u8] = b"alife.perception.base.v1";
const PERCEPTION_CONTEXT_DOMAIN: &[u8] = b"alife.perception.context.v1";
const PERCEPTION_FRAME_DOMAIN: &[u8] = b"alife.perception.frame.v1";
const CANDIDATE_FEATURE_DOMAIN: &[u8] = b"alife.candidate.features.v1";

validated_record! {
    strict
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct GripProprioceptionV1 {
        inspected_objects: u64,
        held: bool,
        touch_gain: f32,
    } => validate
}

impl GripProprioceptionV1 {
    pub fn new(inspected_objects: u64, held: bool, touch_gain: f32) -> ContractResult<Self> {
        let v = Self { inspected_objects, held, touch_gain };
        v.validate()?;
        Ok(v)
    }
    fn validate(&self) -> ContractResult<()> {
        reject_if(
            self.inspected_objects > crate::cognitive_work::MAX_COGNITIVE_WORK_COUNTER - 3
                || (self.held && self.inspected_objects == 0)
                || !self.touch_gain.is_finite()
                || self.touch_gain < 0.0,
            InvalidPerceptionFrame,
        )
    }
    copy_getters! { inspected_objects: u64, held: bool, touch_gain: f32 }
    pub fn calibrated_output(&self) -> f32 {
        (f32::from(self.held) * self.touch_gain).clamp(0.0, 1.0)
    }
    pub const fn work_units(&self) -> u64 {
        self.inspected_objects + 3
    }
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SensorProfile {
    #[default]
    PrivilegedAffordanceV1 = 1,
    GroundedObjectSlotsV1 = 2,
    GroundedTerrainVisionV1 = 3,
    GroundedTerrainObjectPortsV2 = 4,
    GroundedTerrainMotionV3 = 5,
}

impl SensorProfile {
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub const fn has_terrain_vision(self) -> bool {
        self.uses_terrain_vision_v1_layout() || matches!(self, Self::GroundedTerrainObjectPortsV2)
    }
    pub const fn uses_gaze_motion(self) -> bool {
        matches!(self, Self::GroundedTerrainMotionV3)
    }
    pub const fn uses_terrain_vision_v1_layout(self) -> bool {
        matches!(self, Self::GroundedTerrainVisionV1 | Self::GroundedTerrainMotionV3)
    }
    pub fn try_from_raw(raw: u16) -> ContractResult<Self> {
        match raw {
            1 => Ok(Self::PrivilegedAffordanceV1),
            2 => Ok(Self::GroundedObjectSlotsV1),
            3 => Ok(Self::GroundedTerrainVisionV1),
            4 => Ok(Self::GroundedTerrainObjectPortsV2),
            5 => Ok(Self::GroundedTerrainMotionV3),
            _ => Err(ContractError::SensorProfileMismatch),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PolicyBackend {
    #[default]
    NeuralClosedLoopGpu,
    HeuristicBaseline,
    NeuralClosedLoopCpu,
}

impl PolicyBackend {
    pub const fn requires_gpu(self) -> bool {
        matches!(self, Self::NeuralClosedLoopGpu)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CandidateActionFamily {
    Idle = 0,
    Rest = 1,
    Inspect = 2,
    Approach = 3,
    Avoid = 4,
    Contact = 5,
    Ingest = 6,
    Other = 7,
}

impl CandidateActionFamily {
    pub const fn raw(self) -> u8 {
        self as u8
    }
    pub fn try_from_raw(raw: u8) -> ContractResult<Self> {
        match raw {
            0 => Ok(Self::Idle),
            1 => Ok(Self::Rest),
            2 => Ok(Self::Inspect),
            3 => Ok(Self::Approach),
            4 => Ok(Self::Avoid),
            5 => Ok(Self::Contact),
            6 => Ok(Self::Ingest),
            7 => Ok(Self::Other),
            _ => Err(ContractError::InvalidActionCandidate),
        }
    }
    pub const fn is_compatible_with(self, kind: ActionKind) -> bool {
        matches!(
            (self, kind),
            (Self::Idle, ActionKind::Idle)
                | (Self::Rest, ActionKind::Rest)
                | (Self::Inspect, ActionKind::Inspect | ActionKind::Look)
                | (Self::Approach | Self::Avoid, ActionKind::Move)
                | (Self::Contact | Self::Ingest, ActionKind::Interact)
                | (
                    Self::Other,
                    ActionKind::Interact
                        | ActionKind::Hold
                        | ActionKind::Gesture
                        | ActionKind::Vocalize
                        | ActionKind::Write
                )
        )
    }
    pub const fn baseline_for_kind(kind: ActionKind) -> Self {
        match kind {
            ActionKind::Idle => Self::Idle,
            ActionKind::Rest => Self::Rest,
            ActionKind::Inspect | ActionKind::Look => Self::Inspect,
            ActionKind::Move => Self::Approach,
            ActionKind::Interact => Self::Contact,
            ActionKind::Hold | ActionKind::Gesture | ActionKind::Vocalize | ActionKind::Write => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CandidateObservationRef {
    None,
    ObjectSlot(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodySnapshot {
    pub pose: Pose,
    pub velocity: Velocity,
}

pub fn normalized_gaze_velocity(v: Vec3f, (sin, cos): (f32, f32)) -> Vec3f {
    let lane = |x: f32| if x == 0.0 { 0.0 } else { (x / TERRAIN_MOTION_CEILING_PER_TICK).clamp(-1.0, 1.0) };
    Vec3f::new(lane(v.x * cos + v.z * sin), lane(v.y), lane(v.z * cos - v.x * sin))
}

impl BodySnapshot {
    pub fn neural_projection(mut self, profile: SensorProfile) -> Self {
        if profile.has_terrain_vision() {
            self.pose.translation = Vec3f::ZERO;
        }
        if profile.uses_gaze_motion() {
            let yaw = 2.0 * self.pose.rotation.y.atan2(self.pose.rotation.w);
            self.velocity.linear = normalized_gaze_velocity(self.velocity.linear, yaw.sin_cos());
        }
        self
    }
}

impl Validate for BodySnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        self.pose.validate()?;
        self.velocity.validate().map(|_| ())
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CandidateFeatureVector(pub [f32; CANDIDATE_FEATURE_COUNT]);

impl CandidateFeatureVector {
    pub const INTRINSIC_ACTION_BASIS_LANE: usize = 23;
    pub const fn zero() -> Self {
        Self([0.0; CANDIDATE_FEATURE_COUNT])
    }
    pub fn with_intrinsic_action_basis(mut self, kind: ActionKind) -> Self {
        self.0[Self::INTRINSIC_ACTION_BASIS_LANE] = 1.0;
        self.0[21] = f32::from(matches!(kind, ActionKind::Rest | ActionKind::Hold));
        self.0[22] = f32::from(kind == ActionKind::Vocalize);
        self
    }
    pub fn validate(&self) -> ContractResult<()> {
        self.validate_contract()
    }
}

impl Default for CandidateFeatureVector {
    fn default() -> Self {
        Self::zero()
    }
}

impl Validate for CandidateFeatureVector {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(
            !self.0.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)),
            ContractError::InvalidActionCandidate,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PerceptionBaseDigest(pub [u64; 4]);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PerceptionContextDigest(pub [u64; 4]);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PerceptionFrameDigest(pub [u64; 4]);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CandidateFeatureDigest(pub [u64; 2]);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActionCandidate {
    pub candidate_index: u16,
    pub action_id: ActionId,
    pub kind: ActionKind,
    pub family: CandidateActionFamily,
    pub observation: CandidateObservationRef,
    pub target: ActionTarget,
    pub features: CandidateFeatureVector,
    pub sensor_confidence: Confidence,
    pub required_effort: NormalizedScalar,
    pub min_duration: DurationTicks,
    pub max_duration: DurationTicks,
}

impl ActionCandidate {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        candidate_index: u16,
        action_id: ActionId,
        kind: ActionKind,
        family: CandidateActionFamily,
        observation: CandidateObservationRef,
        target: ActionTarget,
        features: CandidateFeatureVector,
        sensor_confidence: Confidence,
        required_effort: NormalizedScalar,
        min_duration: DurationTicks,
        max_duration: DurationTicks,
    ) -> ContractResult<Self> {
        Self {
            candidate_index,
            action_id,
            kind,
            family,
            observation,
            target,
            features,
            sensor_confidence,
            required_effort,
            min_duration,
            max_duration,
        }
        .validated()
    }
    pub fn validate(&self) -> ContractResult<()> {
        self.validate_contract()
    }
    pub fn feature_digest(self) -> ContractResult<CandidateFeatureDigest> {
        self.validate_contract()?;
        let mut b = CanonicalDigestBuilder::new(CANDIDATE_FEATURE_DOMAIN);
        encode_candidate_feature(&mut b, &self)?;
        Ok(CandidateFeatureDigest(b.finish128()))
    }
    pub fn to_command(self, organism_id: OrganismId, neural_confidence: Confidence) -> ContractResult<ActionCommand> {
        self.validate_contract()?;
        ActionCommand::structured(
            organism_id,
            self.action_id,
            self.kind,
            self.target,
            Intensity::new(1.0)?,
            self.min_duration,
            neural_confidence,
            0,
            None,
            None,
            None,
        )
    }
}

impl Validate for ActionCandidate {
    fn validate_contract(&self) -> ContractResult<()> {
        let bad = ContractError::InvalidActionCandidate;
        self.action_id.validate().map_err(|_| bad)?;
        self.target.validate().map_err(|_| bad)?;
        self.features.validate_contract()?;
        Confidence::new(self.sensor_confidence.raw()).map_err(|_| bad)?;
        NormalizedScalar::new(self.required_effort.raw()).map_err(|_| bad)?;
        reject_if(
            self.min_duration.raw() == 0
                || self.max_duration.raw() == 0
                || self.min_duration.raw() > self.max_duration.raw()
                || !self.family.is_compatible_with(self.kind),
            bad,
        )
    }
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PerceptionContextKind {
    None = 0,
    EpisodicCandidateV1 = 1,
}

impl PerceptionContextKind {
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub fn try_from_raw(raw: u16) -> ContractResult<Self> {
        match raw {
            0 => Ok(Self::None),
            1 => Ok(Self::EpisodicCandidateV1),
            _ => Err(InvalidPerceptionFrame),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OrientationRepertoireProvenance {
    GroundedOrientationV3,
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct PerceptionFrameDraft {
        schema_version: u16,
        organism_id: OrganismId,
        tick: Tick,
        sensor_profile: SensorProfile,
        sensory: SensorySnapshot,
        body: BodySnapshot,
        homeostasis: HomeostaticSnapshot,
        candidates: Vec<ActionCandidate>,
        profile_provenance: SensorProfileProvenance,
        grounded_object_slots: Vec<GroundedObjectSlotV1>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        orientation_repertoire: Option<OrientationRepertoireProvenance>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grip_proprioception: Option<GripProprioceptionV1>,
        base_digest: PerceptionBaseDigest,
    } => validate_decoded
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct PerceptionContextBlock {
        schema_version: u16,
        context_kind: PerceptionContextKind,
        values: Vec<f32>,
        canonical_digest: PerceptionContextDigest,
    } => validate_decoded
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    struct PerceptionFrameInner {
        base: PerceptionFrameDraft,
        context: PerceptionContextBlock,
        frame_digest: PerceptionFrameDigest,
    } => validate_decoded
}

impl PerceptionFrameInner {
    fn validate_decoded(&self) -> ContractResult<()> {
        reject_if(
            compute_frame_digest(self.base.base_digest, &self.context) != self.frame_digest,
            InvalidPerceptionFrame,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PerceptionFrame(Arc<PerceptionFrameInner>);

impl PerceptionFrameDraft {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        organism_id: OrganismId,
        tick: Tick,
        sensor_profile: SensorProfile,
        sensory: SensorySnapshot,
        body: BodySnapshot,
        homeostasis: HomeostaticSnapshot,
        candidates: Vec<ActionCandidate>,
        profile_provenance: SensorProfileProvenance,
        grounded_object_slots: Vec<GroundedObjectSlotV1>,
    ) -> ContractResult<Self> {
        Self::with_body_signals(
            organism_id,
            tick,
            sensor_profile,
            sensory,
            body,
            homeostasis,
            candidates,
            profile_provenance,
            grounded_object_slots,
            None,
            None,
        )
    }

    /// Validate and hash the complete sensory frame once, including the inherited motor repertoire and grip.
    #[allow(clippy::too_many_arguments)]
    pub fn with_body_signals(
        organism_id: OrganismId,
        tick: Tick,
        sensor_profile: SensorProfile,
        sensory: SensorySnapshot,
        body: BodySnapshot,
        homeostasis: HomeostaticSnapshot,
        candidates: Vec<ActionCandidate>,
        profile_provenance: SensorProfileProvenance,
        grounded_object_slots: Vec<GroundedObjectSlotV1>,
        orientation: Option<&crate::genome::CognitiveArchitectureGenomeParameters>,
        grip_proprioception: Option<GripProprioceptionV1>,
    ) -> ContractResult<Self> {
        let orientation_repertoire = if let Some(architecture) = orientation {
            architecture.validate_contract()?;
            bail_if!(!architecture.grounded_orientation_repertoire(), InvalidPerceptionFrame);
            Some(OrientationRepertoireProvenance::GroundedOrientationV3)
        } else {
            None
        };
        Self {
            schema_version: SchemaVersions::CURRENT.perception.raw(),
            organism_id,
            tick,
            sensor_profile,
            sensory,
            body,
            homeostasis,
            candidates,
            profile_provenance,
            grounded_object_slots,
            orientation_repertoire,
            grip_proprioception,
            base_digest: PerceptionBaseDigest([0; 4]),
        }
        .rebuild()
    }
    fn validate_decoded(&self) -> ContractResult<()> {
        reject_if(self.checked_base_digest()? != self.base_digest, InvalidPerceptionFrame)
    }
    fn rebuild(mut self) -> ContractResult<Self> {
        self.base_digest = self.checked_base_digest()?;
        Ok(self)
    }
    fn checked_base_digest(&self) -> ContractResult<PerceptionBaseDigest> {
        validate_frame_base(self)?;
        Ok(compute_base_digest(self))
    }
    copy_getters! {
        grip_proprioception: Option<GripProprioceptionV1>,
        schema_version: u16,
        organism_id: OrganismId,
        tick: Tick,
        sensor_profile: SensorProfile,
        body: BodySnapshot,
        profile_provenance: SensorProfileProvenance,
        base_digest: PerceptionBaseDigest,
    }
    ref_getters! { sensory: &SensorySnapshot, homeostasis: &HomeostaticSnapshot }
    slice_getters! { candidates: &[ActionCandidate], grounded_object_slots: &[GroundedObjectSlotV1] }
    pub const fn grounded_orientation_repertoire(&self) -> bool {
        self.orientation_repertoire.is_some()
    }
    pub fn validate(&self) -> ContractResult<()> {
        self.validate_contract()
    }
    pub fn finalize(self, context: PerceptionContextBlock) -> ContractResult<PerceptionFrame> {
        let frame_digest = compute_frame_digest(self.base_digest, &context);
        Ok(PerceptionFrame(Arc::new(PerceptionFrameInner { base: self, context, frame_digest })))
    }
    pub fn with_candidates(mut self, candidates: Vec<ActionCandidate>) -> ContractResult<Self> {
        self.candidates = candidates;
        self.rebuild()
    }
    pub fn with_remembered_novelty(mut self, novelty: f32) -> ContractResult<Self> {
        let next = NormalizedScalar::new(novelty)?;
        if self.sensory.channels.novelty_signal.raw().to_bits() == next.raw().to_bits() {
            return Ok(self);
        }
        self.sensory.channels.novelty_signal = next;
        self.rebuild()
    }
    pub fn with_candidates_and_remembered_novelty(
        mut self,
        candidates: Vec<ActionCandidate>,
        novelty: f32,
    ) -> ContractResult<Self> {
        self.sensory.channels.novelty_signal = NormalizedScalar::new(novelty)?;
        self.candidates = candidates;
        self.rebuild()
    }
}

impl Validate for PerceptionFrameDraft {
    fn validate_contract(&self) -> ContractResult<()> {
        Ok(())
    }
}

impl PerceptionContextBlock {
    fn validate_decoded(&self) -> ContractResult<()> {
        validate_context(self.schema_version, self.context_kind, &self.values)?;
        reject_if(
            compute_context_digest(self.schema_version, self.context_kind, &self.values) != self.canonical_digest,
            InvalidPerceptionFrame,
        )
    }
    pub fn empty() -> Self {
        Self::try_new(SchemaVersions::CURRENT.perception.raw(), PerceptionContextKind::None, Vec::new())
            .expect("the versioned empty perception context is valid")
    }
    pub fn try_new(schema_version: u16, context_kind: PerceptionContextKind, values: Vec<f32>) -> ContractResult<Self> {
        validate_context(schema_version, context_kind, &values)?;
        let canonical_digest = compute_context_digest(schema_version, context_kind, &values);
        Ok(Self { schema_version, context_kind, values, canonical_digest })
    }
    copy_getters! { schema_version: u16, context_kind: PerceptionContextKind, canonical_digest: PerceptionContextDigest }
    slice_getters! { values: &[f32] }
    pub fn validate(&self) -> ContractResult<()> {
        self.validate_contract()
    }
}

impl Validate for PerceptionContextBlock {
    fn validate_contract(&self) -> ContractResult<()> {
        Ok(())
    }
}

macro_rules! frame_base_getters {
    ($($method:ident: $ty:ty),+ $(,)?) => { $(pub fn $method(&self) -> $ty { self.0.base.$method() })+ };
}

impl PerceptionFrame {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        organism_id: OrganismId,
        tick: Tick,
        sensor_profile: SensorProfile,
        sensory: SensorySnapshot,
        body: BodySnapshot,
        homeostasis: HomeostaticSnapshot,
        candidates: Vec<ActionCandidate>,
        profile_provenance: SensorProfileProvenance,
        grounded_object_slots: Vec<GroundedObjectSlotV1>,
    ) -> ContractResult<Self> {
        PerceptionFrameDraft::new(
            organism_id,
            tick,
            sensor_profile,
            sensory,
            body,
            homeostasis,
            candidates,
            profile_provenance,
            grounded_object_slots,
        )?
        .finalize(PerceptionContextBlock::empty())
    }
    frame_base_getters! {
        grip_proprioception: Option<GripProprioceptionV1>, grounded_orientation_repertoire: bool,
        organism_id: OrganismId, tick: Tick, sensor_profile: SensorProfile, sensory: &SensorySnapshot,
        body: BodySnapshot, homeostasis: &HomeostaticSnapshot, candidates: &[ActionCandidate],
        profile_provenance: SensorProfileProvenance, grounded_object_slots: &[GroundedObjectSlotV1],
        base_digest: PerceptionBaseDigest,
    }
    pub fn context(&self) -> &PerceptionContextBlock {
        &self.0.context
    }
    pub fn frame_digest(&self) -> PerceptionFrameDigest {
        self.0.frame_digest
    }
    pub fn validate(&self) -> ContractResult<()> {
        self.validate_contract()
    }
}

impl Validate for PerceptionFrame {
    fn validate_contract(&self) -> ContractResult<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralActionSelection {
    pub candidate_index: u16,
    pub logit: f32,
    pub confidence: Confidence,
    pub active_tiles: u32,
    pub active_synapses: u32,
}

impl Validate for NeuralActionSelection {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(!self.logit.is_finite(), ContractError::InvalidDecisionEvidence);
        Confidence::new(self.confidence.raw()).map_err(|_| ContractError::InvalidDecisionEvidence)?;
        Ok(())
    }
}

fn validate_frame_base(d: &PerceptionFrameDraft) -> ContractResult<()> {
    let bad = InvalidPerceptionFrame;
    if let Some(r) = d.grip_proprioception {
        r.validate()?;
        bail_if!(
            d.sensor_profile != SensorProfile::GroundedObjectSlotsV1
                || d.sensory.channels.tactile_contact[2].to_bits() != r.calibrated_output().to_bits(),
            bad,
        );
    }
    bail_if!(d.orientation_repertoire.is_some() && d.sensor_profile != SensorProfile::GroundedObjectSlotsV1, bad);
    ensure_current_version(SchemaKind::Perception, d.schema_version).map_err(|_| bad)?;
    d.organism_id.validate().map_err(|_| bad)?;
    d.sensory.validate_contract().map_err(|_| bad)?;
    d.body.validate_contract().map_err(|_| bad)?;
    d.homeostasis.validate_contract().map_err(|_| bad)?;
    d.profile_provenance.validate_contract().map_err(|_| bad)?;
    bail_if!(
        d.sensory.organism_id != d.organism_id
            || d.sensory.tick != d.tick
            || d.homeostasis.tick != d.tick
            || d.profile_provenance.profile != d.sensor_profile
            || d.profile_provenance.source_tick != d.tick
            || d.profile_provenance.sensory_abi_version != d.sensory.abi_version
            || d.candidates.is_empty()
            || d.candidates.len() > MAX_ACTION_CANDIDATES
            || d.grounded_object_slots.len() > MAX_GROUNDED_OBJECT_SLOTS,
        bad,
    );
    for (i, slot) in d.grounded_object_slots.iter().enumerate() {
        slot.validate_contract()?;
        bail_if!(usize::from(slot.slot_index) != i, bad);
    }
    for (i, c) in d.candidates.iter().enumerate() {
        c.validate_contract()?;
        bail_if!(usize::from(c.candidate_index) != i, ContractError::InvalidActionCandidate);
    }
    match d.sensor_profile {
        SensorProfile::PrivilegedAffordanceV1 => {
            bail_if!(
                !d.grounded_object_slots.is_empty()
                    || d.candidates.iter().any(|c| c.observation != CandidateObservationRef::None),
                bad,
            );
        }
        SensorProfile::GroundedObjectSlotsV1
        | SensorProfile::GroundedTerrainVisionV1
        | SensorProfile::GroundedTerrainMotionV3
        | SensorProfile::GroundedTerrainObjectPortsV2 => {
            bail_if!(
                (d.sensor_profile == SensorProfile::GroundedObjectSlotsV1
                    && d.sensory.channels.visual_affordance.iter().any(|&v| v != 0.0))
                    || d.sensory.channels.nearby_affordances.raw() != 0,
                bad,
            );
            let orient_ok = d.sensor_profile.has_terrain_vision() || d.orientation_repertoire.is_some();
            for c in &d.candidates {
                let mut f = c.features;
                if c.observation == CandidateObservationRef::None
                    && f.0[CandidateFeatureVector::INTRINSIC_ACTION_BASIS_LANE] == 1.0
                {
                    let basis = CandidateFeatureVector::zero().with_intrinsic_action_basis(c.kind);
                    bail_if!(f.0[21..] != basis.0[21..], bad);
                    f.0[21..].fill(0.0);
                }
                let is_zero = c.target == ActionTarget::NONE && f == CandidateFeatureVector::zero();
                match (c.family, c.observation) {
                    (CandidateActionFamily::Idle, CandidateObservationRef::None) => {}
                    (CandidateActionFamily::Rest, CandidateObservationRef::None)
                        if c.kind == ActionKind::Rest && is_zero => {}
                    (CandidateActionFamily::Other, CandidateObservationRef::None)
                        if matches!(c.kind, ActionKind::Vocalize | ActionKind::Hold) && is_zero => {}
                    (CandidateActionFamily::Contact, CandidateObservationRef::None)
                        if c.kind == ActionKind::Interact && is_zero => {}
                    (CandidateActionFamily::Approach, CandidateObservationRef::None)
                        if c.kind == ActionKind::Move && is_zero => {}
                    (CandidateActionFamily::Approach, CandidateObservationRef::None)
                        if orient_ok
                            && c.kind == ActionKind::Move
                            && c.target == ActionTarget::NONE
                            && f.0[0] == 0.0
                            && f.0[1] == 1.0
                            && f.0[2..19].iter().all(|&v| v == 0.0)
                            && f.0[19] == 1.0
                            && f.0[20..].iter().all(|&v| v == 0.0) => {}
                    (CandidateActionFamily::Inspect, CandidateObservationRef::None)
                        if orient_ok
                            && c.kind == ActionKind::Look
                            && c.target == ActionTarget::NONE
                            && f.0[18] == 1.0
                            && f.0[2..18].iter().all(|&v| v == 0.0)
                            && f.0[19..].iter().all(|&v| v == 0.0)
                            && matches!((f.0[0], f.0[1]), (1.0, 0.0) | (-1.0, 0.0) | (0.0, 1.0) | (0.0, 0.0)) => {}
                    (CandidateActionFamily::Inspect, CandidateObservationRef::None)
                        if orient_ok
                            && c.kind == ActionKind::Look
                            && c.target == ActionTarget::NONE
                            && f.0[2..19].iter().all(|&v| v == 0.0)
                            && f.0[19] == 1.0
                            && f.0[20..].iter().all(|&v| v == 0.0)
                            && matches!((f.0[0], f.0[1]), (1.0, 0.0) | (-1.0, 0.0)) => {}
                    (CandidateActionFamily::Idle, CandidateObservationRef::ObjectSlot(_))
                    | (_, CandidateObservationRef::None) => return Err(bad),
                    (_, CandidateObservationRef::ObjectSlot(slot_index)) => {
                        let slot = d.grounded_object_slots.get(usize::from(slot_index)).ok_or(bad)?;
                        bail_if!(c.features != slot.candidate_features()?, bad);
                    }
                }
            }
        }
    }
    Ok(())
}

fn validate_context(schema_version: u16, kind: PerceptionContextKind, values: &[f32]) -> ContractResult<()> {
    let bad = InvalidPerceptionFrame;
    ensure_current_version(SchemaKind::Perception, schema_version).map_err(|_| bad)?;
    match kind {
        PerceptionContextKind::None => bail_if!(!values.is_empty(), bad),
        PerceptionContextKind::EpisodicCandidateV1 => {
            let (rows, rem) = values.as_chunks::<{ crate::MEMORY_CONTEXT_V1_LANES_PER_CANDIDATE }>();
            bail_if!(rows.is_empty() || !rem.is_empty(), bad);
            for row in rows {
                bail_if!(
                    row[..14].iter().any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v))
                        || row[14..].iter().any(|v| !v.is_finite() || !(0.0..=u16::MAX as f32).contains(v)),
                    bad,
                );
            }
        }
    }
    Ok(())
}

fn compute_base_digest(d: &PerceptionFrameDraft) -> PerceptionBaseDigest {
    let mut b = CanonicalDigestBuilder::new(PERCEPTION_BASE_DOMAIN);
    b.write_u16(d.schema_version);
    b.write_u64s(&[d.organism_id.raw(), d.tick.raw()]);
    b.write_u16s(&[
        d.sensor_profile.raw(),
        d.profile_provenance.schema_version,
        d.profile_provenance.profile.raw(),
        d.profile_provenance.sensory_abi_version.raw(),
    ]);
    b.write_u64(d.profile_provenance.source_tick.raw());
    encode_sensory_snapshot(&mut b, &d.sensory).expect("validated sensory snapshots have canonical finite fields");
    encode_body_snapshot(&mut b, d.body).expect("validated body snapshots have canonical finite fields");
    encode_homeostatic_snapshot(&mut b, &d.homeostasis)
        .expect("validated homeostatic snapshots have canonical finite fields");
    b.try_write_seq(&d.candidates, encode_action_candidate).expect("validated action candidates");
    b.try_write_seq(&d.grounded_object_slots, encode_grounded_object_slot).expect("validated grounded object slots");
    if d.orientation_repertoire == Some(OrientationRepertoireProvenance::GroundedOrientationV3) {
        b.write_u64(0x6d6f746f725f7633);
        b.write_u16(3);
    }
    if let Some(r) = d.grip_proprioception {
        b.write_u64s(&[0x677269705f763031, r.inspected_objects]);
        b.write_u16(u16::from(r.held));
        b.write_f32(r.touch_gain).expect("validated grip calibration");
    }
    PerceptionBaseDigest(b.finish256())
}

fn encode_grounded_object_slot(b: &mut CanonicalDigestBuilder, s: &GroundedObjectSlotV1) -> ContractResult<()> {
    b.write_u16(s.slot_index);
    b.write_u64(s.tracked_object_id.raw());
    b.write_f32_seq(&s.bearing)?;
    b.write_f32(s.distance)?;
    b.write_f32_seq(&s.relative_velocity)?;
    b.write_f32_seq(&s.color)?;
    b.write_f32_seq(&s.material)?;
    b.write_f32_seq(&s.shape)?;
    b.write_f32_seq(&s.chemical)?;
    b.write_f32(s.contact)?;
    b.write_f32_seq(&s.proprioception)?;
    b.write_f32(s.temperature)?;
    b.write_f32_seq(&s.terrain)?;
    b.write_f32(s.confidence.raw())
}

fn compute_context_digest(v: u16, k: PerceptionContextKind, values: &[f32]) -> PerceptionContextDigest {
    let mut b = CanonicalDigestBuilder::new(PERCEPTION_CONTEXT_DOMAIN);
    encode_context_fields(&mut b, v, k, values).expect("validated perception contexts have canonical finite fields");
    PerceptionContextDigest(b.finish256())
}

fn compute_frame_digest(base: PerceptionBaseDigest, ctx: &PerceptionContextBlock) -> PerceptionFrameDigest {
    let mut b = CanonicalDigestBuilder::new(PERCEPTION_FRAME_DOMAIN);
    b.write_u64_seq(&base.0);
    encode_context_fields(&mut b, ctx.schema_version, ctx.context_kind, &ctx.values)
        .expect("validated perception contexts have canonical finite fields");
    PerceptionFrameDigest(b.finish256())
}

fn encode_candidate_common_tail(b: &mut CanonicalDigestBuilder, c: &ActionCandidate) -> ContractResult<()> {
    b.write_f32_seq(&c.features.0)?;
    b.write_f32s(&[c.sensor_confidence.raw(), c.required_effort.raw()])?;
    b.write_u32s(&[c.min_duration.raw(), c.max_duration.raw()]);
    Ok(())
}

fn encode_candidate_feature(b: &mut CanonicalDigestBuilder, c: &ActionCandidate) -> ContractResult<()> {
    b.write_u8(c.kind.raw());
    b.write_u8(c.family.raw());
    encode_candidate_observation(b, c.observation);
    encode_candidate_common_tail(b, c)
}

fn encode_action_candidate(b: &mut CanonicalDigestBuilder, c: &ActionCandidate) -> ContractResult<()> {
    b.write_u16(c.candidate_index);
    b.write_u32(c.action_id.raw());
    b.write_u8(c.kind.raw());
    b.write_u8(c.family.raw());
    encode_candidate_observation(b, c.observation);
    b.write_opt_with(c.target.entity, |b, e| b.write_u64(e.raw()));
    b.write_opt(c.target.position, encode_vec3)?;
    encode_candidate_common_tail(b, c)
}

fn encode_candidate_observation(b: &mut CanonicalDigestBuilder, obs: CandidateObservationRef) {
    match obs {
        CandidateObservationRef::None => b.write_none(),
        CandidateObservationRef::ObjectSlot(slot) => {
            b.write_some();
            b.write_u16(slot);
        }
    }
}

fn encode_sensory_snapshot(b: &mut CanonicalDigestBuilder, s: &SensorySnapshot) -> ContractResult<()> {
    b.write_u16(s.abi_version.raw());
    b.write_u64s(&[s.organism_id.raw(), s.tick.raw()]);
    encode_vec3(b, s.observer_position)?;
    encode_sensory_channels(b, &s.channels)?;
    encode_context_streams(b, &s.context_streams)?;
    encode_social_context(b, &s.social_context)?;
    encode_language_context(b, &s.language_context)?;
    b.write_opt(s.semantic_context.as_ref(), |b, ctx| {
        b.write_u32(ctx.feature_flags.raw());
        b.write_f32(ctx.confidence.raw())?;
        b.try_write_seq(&ctx.compressed_codes, |b, c| {
            b.write_u16(c.codebook_id);
            b.write_u32(c.code);
            b.write_f32(c.salience.raw())
        })?;
        b.try_write_seq(&ctx.salience, |b, e| {
            b.write_u64(e.concept_id.raw());
            b.write_f32(e.salience.raw())
        })
    })?;
    b.write_opt(s.gaussian_context.as_ref(), |b, ctx| {
        b.write_u64(ctx.egocentric_bin_hash);
        b.write_u32(ctx.feature_flags.raw());
        b.write_f32(ctx.confidence.raw())?;
        b.try_write_seq(&ctx.clusters, |b, cl| {
            b.write_u64(cl.cluster_id.raw());
            b.write_f32s(&[cl.salience.raw(), cl.distance_meters])
        })
    })
}

fn encode_sensory_channels(b: &mut CanonicalDigestBuilder, ch: &SensoryChannels) -> ContractResult<()> {
    b.write_f32_seq(&ch.visual_affordance)?;
    b.write_f32_seq(&ch.auditory_acoustic)?;
    b.write_f32_seq(&ch.smell_chemistry)?;
    b.write_f32_seq(&ch.tactile_contact)?;
    b.write_f32s(&[ch.pain_signal.raw(), ch.novelty_signal.raw()])?;
    b.write_u32(ch.nearby_affordances.raw());
    Ok(())
}

fn encode_context_streams(b: &mut CanonicalDigestBuilder, s: &ContextStreams) -> ContractResult<()> {
    b.write_u16(s.abi_version.raw());
    b.write_f32s(&[
        s.atmospheric_temperature_celsius,
        s.ambient_light.raw(),
        s.energy_intake_trend.raw(),
        s.blood_sugar_trend.raw(),
    ])?;
    b.try_write_seq(&s.vocal_tokens, |b, t| encode_optional_heard_token(b, t.as_ref()))?;
    b.try_write_seq(&s.social_proximity, |b, e| {
        b.write_opt(e.as_ref(), |b, e| {
            b.write_u64(e.agent_id.raw());
            b.write_f32s(&[e.proximity.raw(), e.confidence.raw()])
        })
    })?;
    b.try_write_seq(&s.optional_environment, |b, e| {
        b.write_opt(e.as_ref(), |b, e| {
            b.write_u16(e.stream_id);
            b.write_f32s(&[e.value.raw(), e.confidence.raw()])
        })
    })
}

fn encode_optional_heard_token(b: &mut CanonicalDigestBuilder, token: Option<&HeardToken>) -> ContractResult<()> {
    b.write_opt(token, |b, t| {
        b.write_u64(t.utterance_id.raw());
        b.write_u8s(&[t.sequence_position, t.source_kind as u8]);
        b.write_opt_with(t.speaker_id, |b, id| b.write_u64(id.raw()));
        b.write_opt_with(t.addressee, |b, id| b.write_u64(id.raw()));
        b.write_opt_with(t.source_entity, |b, id| b.write_u64(id.raw()));
        b.write_u32(t.token_id);
        encode_vec3(b, t.source_position)?;
        b.write_f32(t.confidence.raw())?;
        b.write_opt_with(t.teacher_channel, |b, c| b.write_u8(c.raw()));
        Ok(())
    })
}

fn encode_social_context(b: &mut CanonicalDigestBuilder, ctx: &SocialContextSnapshot) -> ContractResult<()> {
    b.try_write_seq(&ctx.nearest_agents, |b, agent| {
        b.write_opt(agent.as_ref(), |b, a| {
            b.write_u64(a.agent_id.raw());
            b.write_opt_with(a.body_entity, |b, e| b.write_u64(e.raw()));
            encode_vec3(b, a.relative_position)?;
            encode_vec3(b, a.gaze_direction)?;
            encode_vec3(b, a.orientation_forward)?;
            b.write_f32s(&[a.affinity.raw(), a.proximity.raw()])
        })
    })
}

fn encode_language_context(b: &mut CanonicalDigestBuilder, ctx: &LanguageContextSnapshot) -> ContractResult<()> {
    b.try_write_seq(&ctx.heard_tokens, |b, t| encode_optional_heard_token(b, t.as_ref()))?;
    b.write_opt(ctx.vocalized_token.as_ref(), |b, t| {
        b.write_u32(t.token_id);
        b.write_f32(t.confidence.raw())
    })?;
    b.write_f32(ctx.word_confidence.raw())?;
    b.write_opt_with(ctx.teacher_channel_marker, |b, c| b.write_u8(c.raw()));
    Ok(())
}

fn encode_body_snapshot(b: &mut CanonicalDigestBuilder, body: BodySnapshot) -> ContractResult<()> {
    let (t, r, l, a) = (body.pose.translation, body.pose.rotation, body.velocity.linear, body.velocity.angular);
    b.write_f32s(&[t.x, t.y, t.z, r.x, r.y, r.z, r.w, l.x, l.y, l.z, a.x, a.y, a.z])
}

fn encode_homeostatic_snapshot(b: &mut CanonicalDigestBuilder, h: &HomeostaticSnapshot) -> ContractResult<()> {
    b.write_u16(h.schema_version);
    b.write_u64(h.tick.raw());
    h.drives.write_canonical(b)?;
    h.hormones.write_canonical(b)
}

fn encode_context_fields(
    b: &mut CanonicalDigestBuilder,
    v: u16,
    k: PerceptionContextKind,
    values: &[f32],
) -> ContractResult<()> {
    b.write_u16s(&[v, k.raw()]);
    b.write_f32_seq(values)
}

fn encode_vec3(b: &mut CanonicalDigestBuilder, v: Vec3f) -> ContractResult<()> {
    b.write_f32s(&[v.x, v.y, v.z])
}
