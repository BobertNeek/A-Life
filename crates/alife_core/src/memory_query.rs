//! Candidate-conditioned episodic queries and retrieval context.

use std::ops::Range;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    ensure_current_version, ActionCandidate, ActionId, ActionKind, BodySnapshot, CandidateActionFamily,
    CandidateFeatureDigest, CandidateObservationRef, CanonicalDigestBuilder, Confidence,
    ContractError::InvalidMemoryQuery, ContractResult, HomeostaticSnapshot, MemoryId, NormalizedScalar, OrganismId,
    PerceptionBaseDigest, PerceptionContextBlock, PerceptionContextDigest, PerceptionContextKind, PerceptionFrame,
    PerceptionFrameDigest, PerceptionFrameDraft, SchemaKind, SchemaVersions, SensorProfile, SensorProfileIdentity,
    SensorySnapshot, Tick, TrackedObjectId, Validate, MAX_ACTION_CANDIDATES,
};

pub const MEMORY_QUERY_V2_FEATURE_COUNT: usize = 96;
pub const MEMORY_STATE_SENSORY_RANGE: Range<usize> = 0..12;
pub const MEMORY_DRIVE_RANGE: Range<usize> = 12..23;
pub const MEMORY_HORMONE_RANGE: Range<usize> = 23..34;
pub const MEMORY_BODY_RANGE: Range<usize> = 34..40;
pub const MEMORY_ACTION_KIND_RANGE: Range<usize> = 40..49;
pub const MEMORY_ACTION_FAMILY_RANGE: Range<usize> = 49..57;
pub const MEMORY_TARGET_RANGE: Range<usize> = 57..81;
pub const MEMORY_PROFILE_RANGE: Range<usize> = 81..83;
// Formerly reserved lanes; preserves the frozen 96-value query layout and digests.
pub const MEMORY_LOOK_KIND_LANE: usize = 83;
pub const MEMORY_TERRAIN_VISION_PROFILE_LANE: usize = 84;
pub const MEMORY_OBJECT_PORT_PROFILE_LANE: usize = 85;
pub const MEMORY_TERRAIN_MOTION_PROFILE_LANE: usize = 86;
pub const MEMORY_RESERVED_RANGE: Range<usize> = 87..96;
pub const MEMORY_LATENT_V1_COUNT: usize = 8;
pub const MEMORY_VALUE_V1_COUNT: usize = 4;
pub const MEMORY_CONTEXT_V1_LANES_PER_CANDIDATE: usize = 16;
pub const MEMORY_CONTEXT_V1_MAX_SOURCES: u16 = 4;
pub const EPISODIC_RETRIEVAL_CONTEXT_SCHEMA_VERSION: u16 = 1;
pub const MAX_FINALIZED_MEMORY_ATTENTION_EVIDENCE: usize = MAX_ACTION_CANDIDATES;

const MEMORY_QUERY_DOMAIN: &[u8] = b"ALIFE-MEMORY-QUERY-V2";
const EPISODIC_DECISION_KEY_DOMAIN: &[u8] = b"ALIFE-EPISODIC-DECISION-KEY-V2";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FinalizedMemoryAttentionEvidence {
    pub tracked_object_id: Option<TrackedObjectId>,
    pub salience: NormalizedScalar,
    pub confidence: Confidence,
    pub source_count: u16,
}

impl Validate for FinalizedMemoryAttentionEvidence {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.source_count > MEMORY_CONTEXT_V1_MAX_SOURCES, InvalidMemoryQuery);
        if let Some(id) = self.tracked_object_id {
            id.validate()?;
        }
        NormalizedScalar::new(self.salience.raw())?;
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

pub(crate) fn memory_attention_evidence_for_candidate(
    query: &CandidateMemoryQueryV2,
    candidate: &CandidateMemoryContextV1,
) -> ContractResult<FinalizedMemoryAttentionEvidence> {
    bail_if!(query.candidate_index() != candidate.candidate_index, InvalidMemoryQuery);
    memory_attention_evidence_for_context(query.tracked_object_id(), candidate)
}

pub(crate) fn memory_attention_evidence_for_context(
    tracked_object_id: Option<TrackedObjectId>,
    candidate: &CandidateMemoryContextV1,
) -> ContractResult<FinalizedMemoryAttentionEvidence> {
    let confidence = candidate.target_confidence.raw().max(candidate.family_confidence.raw());
    let source_count = candidate.target_source_count.max(candidate.family_source_count);
    let signal =
        candidate.target_latent.iter().chain(candidate.family_value.iter()).copied().map(f32::abs).fold(0.0, f32::max);
    let source_support = f32::from(source_count) / f32::from(MEMORY_CONTEXT_V1_MAX_SOURCES);
    let salience = NormalizedScalar::new((confidence * 0.6 + source_support * 0.2 + signal * 0.2).clamp(0.0, 1.0))?;
    let entry = FinalizedMemoryAttentionEvidence {
        tracked_object_id,
        salience,
        confidence: Confidence::new(confidence)?,
        source_count,
    };
    entry.validate_contract()?;
    Ok(entry)
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryQueryVersion {
    StateActionTargetV2 = 2,
}

impl MemoryQueryVersion {
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub fn try_from_raw(raw: u16) -> ContractResult<Self> {
        match raw {
            2 => Ok(Self::StateActionTargetV2),
            _ => Err(InvalidMemoryQuery),
        }
    }
}

mod features_serde {
    use super::*;
    pub fn serialize<S: Serializer>(v: &[f32; MEMORY_QUERY_V2_FEATURE_COUNT], s: S) -> Result<S::Ok, S::Error> {
        v.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; MEMORY_QUERY_V2_FEATURE_COUNT], D::Error> {
        Vec::<f32>::deserialize(d)?.try_into().map_err(|f: Vec<f32>| {
            D::Error::custom(format_args!(
                "memory query features must contain exactly {MEMORY_QUERY_V2_FEATURE_COUNT} lanes, got {}",
                f.len()
            ))
        })
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct CandidateMemoryQueryV2 {
        schema_version: u16,
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfileIdentity,
        candidate_index: u16,
        action_id: ActionId,
        action_kind: ActionKind,
        action_family: CandidateActionFamily,
        base_frame_digest: PerceptionBaseDigest,
        candidate_feature_digest: CandidateFeatureDigest,
        tracked_object_id: Option<TrackedObjectId>,
        #[serde(with = "features_serde")]
        features: [f32; MEMORY_QUERY_V2_FEATURE_COUNT],
        canonical_digest: [u64; 4],
    } => validate_contract
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct EpisodicDecisionKeyV2 {
        query: CandidateMemoryQueryV2,
        retrieval_context_digest: PerceptionContextDigest,
        final_frame_digest: PerceptionFrameDigest,
        canonical_digest: [u64; 4],
    } => validate_contract
}

impl CandidateMemoryQueryV2 {
    fn finish(mut self) -> ContractResult<Self> {
        validate_query_fields(&self)?;
        self.canonical_digest = compute_query_digest(&self)?;
        Ok(self)
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        validate_query_fields(self)?;
        crate::reject_if(compute_query_digest(self)? != self.canonical_digest, InvalidMemoryQuery)
    }
    pub fn validate_against_frame(&self, frame: &PerceptionFrame, candidate: &ActionCandidate) -> ContractResult<()> {
        frame.validate_contract().map_err(|_| InvalidMemoryQuery)?;
        self.validate_against_validated_frame(frame, candidate)
    }
    pub(crate) fn validate_against_validated_frame(
        &self,
        frame: &PerceptionFrame,
        candidate: &ActionCandidate,
    ) -> ContractResult<()> {
        crate::reject_if(MemoryQueryEncoderV2::encode_from_frame(frame, candidate)? != *self, InvalidMemoryQuery)
    }
    pub const fn version(&self) -> MemoryQueryVersion {
        MemoryQueryVersion::StateActionTargetV2
    }
    copy_getters! {
        organism_id: OrganismId,
        tick: Tick,
        profile: SensorProfileIdentity,
        candidate_index: u16,
        action_id: ActionId,
        action_kind: ActionKind,
        action_family: CandidateActionFamily,
        base_frame_digest: PerceptionBaseDigest,
        candidate_feature_digest: CandidateFeatureDigest,
        tracked_object_id: Option<TrackedObjectId>,
        canonical_digest: [u64; 4],
    }
    ref_getters! { features: &[f32; MEMORY_QUERY_V2_FEATURE_COUNT] }
}

impl Validate for CandidateMemoryQueryV2 {
    fn validate_contract(&self) -> ContractResult<()> {
        Self::validate_contract(self)
    }
}

impl EpisodicDecisionKeyV2 {
    pub(crate) fn try_new(
        query: CandidateMemoryQueryV2,
        retrieval_context_digest: PerceptionContextDigest,
        final_frame_digest: PerceptionFrameDigest,
    ) -> ContractResult<Self> {
        query.validate_contract()?;
        Self::try_new_validated(query, retrieval_context_digest, final_frame_digest)
    }
    pub(crate) fn try_new_validated(
        query: CandidateMemoryQueryV2,
        retrieval_context_digest: PerceptionContextDigest,
        final_frame_digest: PerceptionFrameDigest,
    ) -> ContractResult<Self> {
        #[cfg(debug_assertions)]
        query.validate_contract()?;
        bail_if!(query.base_frame_digest.0 == final_frame_digest.0, InvalidMemoryQuery);
        let canonical_digest =
            compute_decision_key_digest(query.canonical_digest, retrieval_context_digest, final_frame_digest);
        Ok(Self { query, retrieval_context_digest, final_frame_digest, canonical_digest })
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.query.validate_contract()?;
        crate::reject_if(
            self.query.base_frame_digest.0 == self.final_frame_digest.0
                || compute_decision_key_digest(
                    self.query.canonical_digest,
                    self.retrieval_context_digest,
                    self.final_frame_digest,
                ) != self.canonical_digest,
            InvalidMemoryQuery,
        )
    }
    ref_getters! { query: &CandidateMemoryQueryV2 }
    copy_getters! {
        retrieval_context_digest: PerceptionContextDigest,
        final_frame_digest: PerceptionFrameDigest,
        canonical_digest: [u64; 4],
    }
}

impl Validate for EpisodicDecisionKeyV2 {
    fn validate_contract(&self) -> ContractResult<()> {
        Self::validate_contract(self)
    }
}

pub struct MemoryQueryEncoderV2;

impl MemoryQueryEncoderV2 {
    pub fn encode_candidate(
        draft: &PerceptionFrameDraft,
        candidate: &ActionCandidate,
    ) -> ContractResult<CandidateMemoryQueryV2> {
        draft.validate_contract().map_err(|_| InvalidMemoryQuery)?;
        Self::encode_validated_candidate(draft, candidate)
    }
    pub(crate) fn encode_validated_candidate(
        draft: &PerceptionFrameDraft,
        candidate: &ActionCandidate,
    ) -> ContractResult<CandidateMemoryQueryV2> {
        encode_query(
            draft.organism_id(),
            draft.tick(),
            draft.profile_provenance().identity(),
            draft.sensory(),
            draft.body(),
            draft.homeostasis(),
            draft.grounded_object_slots(),
            draft.base_digest(),
            draft.candidates().len(),
            candidate,
        )
    }
    pub(crate) fn encode_from_frame(
        frame: &PerceptionFrame,
        candidate: &ActionCandidate,
    ) -> ContractResult<CandidateMemoryQueryV2> {
        encode_query(
            frame.organism_id(),
            frame.tick(),
            frame.profile_provenance().identity(),
            frame.sensory(),
            frame.body(),
            frame.homeostasis(),
            frame.grounded_object_slots(),
            frame.base_digest(),
            frame.candidates().len(),
            candidate,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_query(
    organism_id: OrganismId,
    tick: Tick,
    profile: SensorProfileIdentity,
    sensory: &SensorySnapshot,
    body: BodySnapshot,
    homeostasis: &HomeostaticSnapshot,
    slots: &[crate::GroundedObjectSlotV1],
    base_frame_digest: PerceptionBaseDigest,
    candidate_count: usize,
    candidate: &ActionCandidate,
) -> ContractResult<CandidateMemoryQueryV2> {
    candidate.validate_contract().map_err(|_| InvalidMemoryQuery)?;
    let sensor_profile = profile.profile().map_err(|_| InvalidMemoryQuery)?;
    let body = body.neural_projection(sensor_profile);
    bail_if!(usize::from(candidate.candidate_index) >= candidate_count, InvalidMemoryQuery);
    let tracked_object_id = match candidate.observation {
        CandidateObservationRef::None => None,
        CandidateObservationRef::ObjectSlot(index) => {
            let slot = slots.get(usize::from(index)).ok_or(InvalidMemoryQuery)?;
            bail_if!(slot.slot_index != index, InvalidMemoryQuery);
            Some(slot.tracked_object_id)
        }
    };
    let mut features = [0.0; MEMORY_QUERY_V2_FEATURE_COUNT];
    let channels = &sensory.channels;
    write_mean_max(&mut features[0..2], &channels.visual_affordance);
    write_mean_max(&mut features[2..4], &channels.auditory_acoustic);
    write_mean_max(&mut features[4..6], &channels.smell_chemistry);
    write_mean_max(&mut features[6..8], &channels.tactile_contact);
    features[8] = channels.pain_signal.raw();
    features[9] = channels.novelty_signal.raw();
    features[10] = (channels.nearby_affordances.raw().count_ones() as f32 / 10.0).min(1.0);
    features[11] = candidate.sensor_confidence.raw();
    features[MEMORY_DRIVE_RANGE].copy_from_slice(&homeostasis.drives.to_array());
    features[MEMORY_HORMONE_RANGE].copy_from_slice(&homeostasis.hormones.to_array());
    features[MEMORY_BODY_RANGE].copy_from_slice(&[
        body.velocity.linear.x.clamp(-1.0, 1.0),
        body.velocity.linear.y.clamp(-1.0, 1.0),
        body.velocity.linear.z.clamp(-1.0, 1.0),
        body.velocity.angular.x.clamp(-1.0, 1.0),
        body.velocity.angular.y.clamp(-1.0, 1.0),
        body.velocity.angular.z.clamp(-1.0, 1.0),
    ]);
    if candidate.kind == ActionKind::Look {
        features[MEMORY_LOOK_KIND_LANE] = 1.0;
    } else {
        features[MEMORY_ACTION_KIND_RANGE.start + usize::from(candidate.kind.raw())] = 1.0;
    }
    features[MEMORY_ACTION_FAMILY_RANGE.start + usize::from(candidate.family.raw())] = 1.0;
    features[MEMORY_TARGET_RANGE].copy_from_slice(&candidate.features.0);
    features[profile_lane(sensor_profile)] = 1.0;
    CandidateMemoryQueryV2 {
        schema_version: MemoryQueryVersion::StateActionTargetV2.raw(),
        organism_id,
        tick,
        profile,
        candidate_index: candidate.candidate_index,
        action_id: candidate.action_id,
        action_kind: candidate.kind,
        action_family: candidate.family,
        base_frame_digest,
        candidate_feature_digest: candidate.feature_digest()?,
        tracked_object_id,
        features,
        canonical_digest: [0; 4],
    }
    .finish()
}

fn write_mean_max(output: &mut [f32], values: &[f32]) {
    debug_assert_eq!(output.len(), 2);
    let sum: f32 = values.iter().copied().sum();
    output[0] = if values.is_empty() { 0.0 } else { sum / values.len() as f32 };
    output[1] = values.iter().copied().fold(0.0, f32::max);
}

fn profile_lane(profile: SensorProfile) -> usize {
    match profile {
        SensorProfile::PrivilegedAffordanceV1 => MEMORY_PROFILE_RANGE.start,
        SensorProfile::GroundedObjectSlotsV1 => MEMORY_PROFILE_RANGE.start + 1,
        SensorProfile::GroundedTerrainVisionV1 => MEMORY_TERRAIN_VISION_PROFILE_LANE,
        SensorProfile::GroundedTerrainObjectPortsV2 => MEMORY_OBJECT_PORT_PROFILE_LANE,
        SensorProfile::GroundedTerrainMotionV3 => MEMORY_TERRAIN_MOTION_PROFILE_LANE,
    }
}

fn validate_query_fields(query: &CandidateMemoryQueryV2) -> ContractResult<()> {
    let bad = InvalidMemoryQuery;
    ensure_current_version(SchemaKind::MemoryQuery, query.schema_version).map_err(|_| bad)?;
    MemoryQueryVersion::try_from_raw(query.schema_version)?;
    query.organism_id.validate().map_err(|_| bad)?;
    let sensor_profile = query.profile.profile().map_err(|_| bad)?;
    query.action_id.validate().map_err(|_| bad)?;
    bail_if!(!query.action_family.is_compatible_with(query.action_kind), bad);
    if let Some(id) = query.tracked_object_id {
        id.validate().map_err(|_| bad)?;
    }
    bail_if!(
        query.features.iter().any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v))
            || query.features[MEMORY_RESERVED_RANGE].iter().any(|&v| v != 0.0),
        bad,
    );
    if query.action_kind == ActionKind::Look {
        bail_if!(
            query.features[MEMORY_ACTION_KIND_RANGE].iter().any(|&v| v != 0.0)
                || query.features[MEMORY_LOOK_KIND_LANE] != 1.0,
            bad,
        );
    } else {
        require_exact_one_hot(&query.features[MEMORY_ACTION_KIND_RANGE], usize::from(query.action_kind.raw()))?;
        bail_if!(query.features[MEMORY_LOOK_KIND_LANE] != 0.0, bad);
    }
    require_exact_one_hot(&query.features[MEMORY_ACTION_FAMILY_RANGE], usize::from(query.action_family.raw()))?;
    let expected = profile_lane(sensor_profile);
    for lane in MEMORY_PROFILE_RANGE.chain(MEMORY_TERRAIN_VISION_PROFILE_LANE..=MEMORY_TERRAIN_MOTION_PROFILE_LANE) {
        bail_if!(query.features[lane] != f32::from(lane == expected), bad);
    }
    Ok(())
}

fn require_exact_one_hot(values: &[f32], expected: usize) -> ContractResult<()> {
    crate::reject_if(!values.iter().enumerate().all(|(i, &v)| v == f32::from(i == expected)), InvalidMemoryQuery)
}

fn compute_query_digest(query: &CandidateMemoryQueryV2) -> ContractResult<[u64; 4]> {
    let mut b = CanonicalDigestBuilder::new(MEMORY_QUERY_DOMAIN);
    b.write_u16(query.schema_version);
    b.write_u64s(&[query.organism_id.raw(), query.tick.raw()]);
    b.write_u16s(&[
        query.profile.profile_id.raw(),
        query.profile.profile_schema_version,
        query.profile.sensory_abi_version,
        query.candidate_index,
    ]);
    b.write_u32(query.action_id.raw());
    b.write_u8s(&[query.action_kind.raw(), query.action_family.raw()]);
    b.write_u64_seq(&query.base_frame_digest.0);
    b.write_u64_seq(&query.candidate_feature_digest.0);
    b.write_opt_with(query.tracked_object_id, |b, id| b.write_u64(id.raw()));
    b.write_f32_seq(&query.features)?;
    Ok(b.finish256())
}

fn compute_decision_key_digest(
    query_digest: [u64; 4],
    context_digest: PerceptionContextDigest,
    frame_digest: PerceptionFrameDigest,
) -> [u64; 4] {
    let mut b = CanonicalDigestBuilder::new(EPISODIC_DECISION_KEY_DOMAIN);
    b.write_u64_seq(&query_digest);
    b.write_u64_seq(&context_digest.0);
    b.write_u64_seq(&frame_digest.0);
    b.finish256()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CandidateMemoryContextV1 {
    pub candidate_index: u16,
    pub target_latent: [f32; MEMORY_LATENT_V1_COUNT],
    pub family_value: [f32; MEMORY_VALUE_V1_COUNT],
    pub target_confidence: Confidence,
    pub family_confidence: Confidence,
    pub target_source_count: u16,
    pub family_source_count: u16,
    pub best_target_source: Option<MemoryId>,
    pub best_family_source: Option<MemoryId>,
}

impl Validate for CandidateMemoryContextV1 {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.target_latent
                .iter()
                .chain(self.family_value.iter())
                .any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v)),
            InvalidMemoryQuery,
        );
        Confidence::new(self.target_confidence.raw())?;
        Confidence::new(self.family_confidence.raw())?;
        for source in [self.best_target_source, self.best_family_source].into_iter().flatten() {
            source.validate()?;
        }
        validate_recall_channel_sources(
            &self.target_latent,
            self.target_confidence,
            self.target_source_count,
            self.best_target_source,
        )?;
        validate_recall_channel_sources(
            &self.family_value,
            self.family_confidence,
            self.family_source_count,
            self.best_family_source,
        )
    }
}

fn validate_recall_channel_sources(
    values: &[f32],
    confidence: Confidence,
    source_count: u16,
    best_source: Option<MemoryId>,
) -> ContractResult<()> {
    let bad = InvalidMemoryQuery;
    bail_if!(source_count > MEMORY_CONTEXT_V1_MAX_SOURCES, bad);
    if source_count == 0 {
        bail_if!(
            best_source.is_some()
                || confidence.raw().to_bits() != 0.0_f32.to_bits()
                || values.iter().any(|v| v.to_bits() != 0.0_f32.to_bits()),
            bad,
        );
    } else {
        bail_if!(best_source.is_none() || confidence.raw() <= 0.0, bad);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodicRetrievalContextV1 {
    pub schema_version: u16,
    pub tick: Tick,
    pub profile: SensorProfileIdentity,
    pub candidates: Vec<CandidateMemoryContextV1>,
}

impl EpisodicRetrievalContextV1 {
    pub fn new(
        tick: Tick,
        profile: SensorProfileIdentity,
        candidates: Vec<CandidateMemoryContextV1>,
    ) -> ContractResult<Self> {
        Self { schema_version: EPISODIC_RETRIEVAL_CONTEXT_SCHEMA_VERSION, tick, profile, candidates }.validated()
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        let bad = InvalidMemoryQuery;
        bail_if!(
            self.schema_version != EPISODIC_RETRIEVAL_CONTEXT_SCHEMA_VERSION
                || self.candidates.is_empty()
                || self.candidates.len() > MAX_ACTION_CANDIDATES,
            bad,
        );
        self.profile.validate_contract().map_err(|_| bad)?;
        for (index, candidate) in self.candidates.iter().enumerate() {
            candidate.validate_contract()?;
            bail_if!(usize::from(candidate.candidate_index) != index, bad);
        }
        Ok(())
    }
    pub fn to_perception_context_block(&self) -> ContractResult<PerceptionContextBlock> {
        self.validate_contract()?;
        let mut values = Vec::with_capacity(self.candidates.len() * MEMORY_CONTEXT_V1_LANES_PER_CANDIDATE);
        for c in &self.candidates {
            values.extend_from_slice(&c.target_latent);
            values.extend_from_slice(&c.family_value);
            values.extend_from_slice(&[
                c.target_confidence.raw(),
                c.family_confidence.raw(),
                f32::from(c.target_source_count),
                f32::from(c.family_source_count),
            ]);
        }
        PerceptionContextBlock::try_new(
            SchemaVersions::CURRENT.perception.raw(),
            PerceptionContextKind::EpisodicCandidateV1,
            values,
        )
    }
}

impl Validate for EpisodicRetrievalContextV1 {
    fn validate_contract(&self) -> ContractResult<()> {
        Self::validate_contract(self)
    }
}
