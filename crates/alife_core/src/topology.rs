//! Topological concept maps and curiosity gaps.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

mod working_set;
pub use working_set::{active_topology, ActiveContextLimits};

use crate::{
    reject_if, validate_finite, ActionId, ActionKind, AffordanceBits, CandidateActionFamily, CanonicalDigestBuilder,
    CognitiveConceptActivation, CognitiveGapActivation, ConceptCellId, Confidence, ContractError,
    ContractError::{InvalidDecisionEvidence, InvalidId, InvalidMemoryQuery, TopologyCapacityExceeded},
    ContractResult, DriveSnapshot, ExperiencePatch, ExperienceSequenceId, GaussianClusterId, NormalizedScalar,
    OrganismId, SignedValence, Tick, TrackedObjectId, Validate, Vec3f,
};

const MAX_BINDING_REFS: usize = 32;
const MAX_SIMPLEX_CONCEPTS: usize = 8;
const CONTRADICTION_ERROR_THRESHOLD: f32 = 0.65;
const GAP_RESOLUTION_ERROR_THRESHOLD: f32 = 0.25;
const GAP_RESOLUTION_VOLTAGE_THRESHOLD: f32 = 0.1;
const ACTIVE_STATE_DECAY_SCALE: f32 = 0.1;
const CONCEPT_SPLIT_MIN_OBSERVATIONS: u32 = 3;
const CONCEPT_SPLIT_MIN_GAP_VOLTAGE: f32 = 0.5;
const CONCEPT_SPLIT_MIN_GAP_TICKS: u64 = 1;
const CONCEPT_MERGE_MIN_SURVIVOR_OBSERVATIONS: u32 = 4;
const CONCEPT_MERGE_MIN_ABSORBED_OBSERVATIONS: u32 = 2;
const CONCEPT_MERGE_MAX_MEAN_PREDICTION_ERROR: f32 = 0.35;
const EDGE_STRENGTH_INCREMENT: f32 = 0.2;
const TOPOLOGY_MAP_DIGEST_DOMAIN: &[u8] = b"alife.topology.map.v2";
const PORTABLE_TOPOLOGY_SIDECAR_DIGEST_DOMAIN: &[u8] = b"ALIFE-PORTABLE-TOPOLOGY-SIDECAR-V1";

pub const PORTABLE_TOPOLOGY_SIDECAR_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologyDriveBindingV1 {
    pub channel_raw: u8,
    pub value_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologyActionBindingV1 {
    pub action_id_raw: u32,
    pub action_kind_raw: u8,
    pub confidence_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologyBindingSetV1 {
    pub tracked_object_ids_raw: Vec<u64>,
    pub word_ids_raw: Vec<u32>,
    pub drives: Vec<PortableTopologyDriveBindingV1>,
    pub actions: Vec<PortableTopologyActionBindingV1>,
    pub action_families_raw: Vec<u8>,
    pub location_bits: Vec<[u32; 3]>,
    pub agent_ids_raw: Vec<u64>,
    pub semantic_concept_ids_raw: Vec<u64>,
    pub cluster_ids_raw: Vec<u64>,
    pub affordance_bits_raw: u32,
    pub mean_valence_bits: u32,
    pub mean_prediction_error_bits: u32,
    pub emotion_observation_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologyConceptV1 {
    pub id_raw: u64,
    pub is_summary: bool,
    pub bindings: PortableTopologyBindingSetV1,
    pub observation_count: u32,
    pub first_tick_raw: u64,
    pub last_tick_raw: u64,
    pub confidence_bits: u32,
    pub salience_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologyEdgeV1 {
    pub id_raw: u64,
    pub from_raw: u64,
    pub to_raw: u64,
    pub relation_raw: u16,
    pub strength_bits: u32,
    pub evidence_count: u32,
    pub first_tick_raw: u64,
    pub last_tick_raw: u64,
    pub confidence_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologySimplexV1 {
    pub id_raw: u64,
    pub concept_ids_raw: Vec<u64>,
    pub observation_count: u32,
    pub mean_valence_bits: u32,
    pub mean_prediction_error_bits: u32,
    pub salience_bits: u32,
    pub first_tick_raw: u64,
    pub last_tick_raw: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologyGapV1 {
    pub id_raw: u64,
    pub source_concept_ids_raw: Vec<u64>,
    pub contradiction_raw: u16,
    pub prediction_error_bits: u32,
    pub curiosity_voltage_bits: u32,
    pub salience_bits: u32,
    pub first_tick_raw: u64,
    pub last_tick_raw: u64,
    pub confidence_bits: u32,
    pub status_raw: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableTopologySidecarAssetV1 {
    pub schema_version: u16,
    pub organism_id_raw: u64,
    pub profile: crate::SensorProfileIdentity,
    pub max_concepts: u32,
    pub max_edges: u32,
    pub max_simplexes: u32,
    pub max_unresolved_gaps: u32,
    pub max_bindings_per_kind: u32,
    pub edge_decay_bits: u32,
    pub last_observed_sequence_id_raw: u64,
    pub last_observed_key_digest: [u64; 4],
    pub next_concept_id_raw: u64,
    pub next_edge_id_raw: u64,
    pub next_simplex_id_raw: u64,
    pub next_gap_id_raw: u64,
    pub concepts: Vec<PortableTopologyConceptV1>,
    pub edges: Vec<PortableTopologyEdgeV1>,
    pub simplexes: Vec<PortableTopologySimplexV1>,
    pub gaps: Vec<PortableTopologyGapV1>,
    pub observation_count: u64,
    pub degradation_count: u64,
    pub invalid_rejection_count: u64,
    pub replay_rejection_count: u64,
    pub map_digest: [u64; 4],
    pub canonical_digest: [u64; 4],
}

crate::define_nonzero_u64_id!(CognitiveEdgeId);
crate::define_nonzero_u64_id!(CognitiveSimplexId);
crate::define_nonzero_u64_id!(UnresolvedGapId);

macro_rules! enum_raw_codec {
    ($ty:ident, $raw:ty, $to:ident, $from:ident, [$($variant:ident => $code:literal),+ $(,)?]) => {
        fn $to(value: $ty) -> $raw { match value { $($ty::$variant => $code),+ } }
        fn $from(value: $raw) -> Result<$ty, ContractError> {
            match value { $($code => Ok($ty::$variant),)+ _ => Err(InvalidMemoryQuery) }
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DriveChannel {
    Hunger,
    Fatigue,
    Fear,
    Pain,
    Loneliness,
    Curiosity,
    BrainAtp,
    TemperatureStress,
    ReproductiveDrive,
    Extension0,
    Extension1,
}

enum_raw_codec!(DriveChannel, u8, drive_channel_raw, drive_channel_from_raw, [
    Hunger => 1, Fatigue => 2, Fear => 3, Pain => 4, Loneliness => 5, Curiosity => 6,
    BrainAtp => 7, TemperatureStress => 8, ReproductiveDrive => 9, Extension0 => 10, Extension1 => 11,
]);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DriveBinding {
    pub channel: DriveChannel,
    pub value: f32,
}

impl Validate for DriveBinding {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_finite(self.value)?;
        reject_if(!(0.0..=1.0).contains(&self.value), ContractError::ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActionObservationFact {
    pub action_id: ActionId,
    pub kind: ActionKind,
    pub confidence: Confidence,
}

impl Validate for ActionObservationFact {
    fn validate_contract(&self) -> ContractResult<()> {
        self.action_id.validate()?;
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmotionValenceSummary {
    pub mean_valence: SignedValence,
    pub mean_prediction_error: NormalizedScalar,
    pub observation_count: u32,
}

impl Default for EmotionValenceSummary {
    fn default() -> Self {
        Self { mean_valence: SignedValence(0.0), mean_prediction_error: NormalizedScalar(0.0), observation_count: 0 }
    }
}

impl EmotionValenceSummary {
    fn record(&mut self, valence: SignedValence, prediction_error: NormalizedScalar) -> ContractResult<()> {
        self.validate_contract()?;
        SignedValence::new(valence.raw())?;
        NormalizedScalar::new(prediction_error.raw())?;
        let count = self.observation_count.saturating_add(1);
        let (prev, next) = (self.observation_count as f32, count as f32);
        self.mean_valence = SignedValence::new(((self.mean_valence.raw() * prev) + valence.raw()) / next)?;
        self.mean_prediction_error =
            NormalizedScalar::new(((self.mean_prediction_error.raw() * prev) + prediction_error.raw()) / next)?;
        self.observation_count = count;
        Ok(())
    }
}

impl Validate for EmotionValenceSummary {
    fn validate_contract(&self) -> ContractResult<()> {
        SignedValence::new(self.mean_valence.raw())?;
        NormalizedScalar::new(self.mean_prediction_error.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConceptBindings {
    pub objects: Vec<TrackedObjectId>,
    pub words: Vec<u32>,
    pub drives: Vec<DriveBinding>,
    pub actions: Vec<ActionObservationFact>,
    #[serde(default)]
    pub action_families: Vec<CandidateActionFamily>,
    pub emotions: EmotionValenceSummary,
    pub locations: Vec<Vec3f>,
    pub agents: Vec<OrganismId>,
    pub affordances: AffordanceBits,
    pub semantic_refs: Vec<ConceptCellId>,
    pub cluster_refs: Vec<GaussianClusterId>,
}

impl Validate for ConceptBindings {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            [
                self.objects.len(),
                self.words.len(),
                self.drives.len(),
                self.actions.len(),
                self.action_families.len(),
                self.locations.len(),
                self.agents.len(),
                self.semantic_refs.len(),
                self.cluster_refs.len(),
            ]
            .into_iter()
            .any(|n| n > MAX_BINDING_REFS),
            TopologyCapacityExceeded,
        );
        self.objects.iter().try_for_each(|id| id.validate().map(|_| ()))?;
        bail_if!(self.words.contains(&0), InvalidId);
        self.drives.iter().try_for_each(Validate::validate_contract)?;
        self.actions.iter().try_for_each(Validate::validate_contract)?;
        self.emotions.validate_contract()?;
        self.locations.iter().try_for_each(|l| l.validate().map(|_| ()))?;
        self.agents.iter().try_for_each(|id| id.validate().map(|_| ()))?;
        self.semantic_refs.iter().try_for_each(|id| id.validate().map(|_| ()))?;
        self.cluster_refs.iter().try_for_each(|id| id.validate().map(|_| ()))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptCell {
    pub id: ConceptCellId,
    pub bindings: ConceptBindings,
    #[serde(default)]
    pub is_summary: bool,
    pub observation_count: u32,
    pub first_tick: Tick,
    pub last_tick: Tick,
    pub confidence: Confidence,
    pub salience: NormalizedScalar,
}

impl ConceptCell {
    pub fn new(id: ConceptCellId, bindings: ConceptBindings) -> ContractResult<Self> {
        id.validate()?;
        bindings.validate_contract()?;
        Ok(Self {
            id,
            bindings,
            is_summary: false,
            observation_count: 0,
            first_tick: Tick::ZERO,
            last_tick: Tick::ZERO,
            confidence: Confidence(0.0),
            salience: NormalizedScalar(0.0),
        })
    }
    fn observe(
        &mut self,
        mut bindings: ConceptBindings,
        tick: Tick,
        salience: NormalizedScalar,
    ) -> ContractResult<bool> {
        bindings.validate_contract()?;
        NormalizedScalar::new(salience.raw())?;
        if self.observation_count == 0 {
            self.first_tick = tick;
        }
        Tick::validate_monotonic(self.last_tick, tick)?;
        self.last_tick = tick;
        self.observation_count = self.observation_count.saturating_add(1);
        let mut truncated = false;
        truncated |= append_unique_bounded(&mut self.bindings.objects, bindings.objects.drain(..));
        truncated |= append_unique_bounded(&mut self.bindings.words, bindings.words.drain(..));
        truncated |= merge_drive_bindings(&mut self.bindings.drives, bindings.drives.drain(..))?;
        truncated |= merge_action_observations(&mut self.bindings.actions, bindings.actions.drain(..))?;
        truncated |= append_unique_bounded(&mut self.bindings.action_families, bindings.action_families.drain(..));
        truncated |= merge_location_samples(&mut self.bindings.locations, bindings.locations.drain(..), tick)?;
        truncated |= append_unique_bounded(&mut self.bindings.agents, bindings.agents.drain(..));
        truncated |= append_unique_bounded(&mut self.bindings.semantic_refs, bindings.semantic_refs.drain(..));
        truncated |= append_unique_bounded(&mut self.bindings.cluster_refs, bindings.cluster_refs.drain(..));
        self.bindings.affordances |= bindings.affordances;
        self.bindings.emotions.record(bindings.emotions.mean_valence, bindings.emotions.mean_prediction_error)?;
        self.confidence = Confidence::new((self.observation_count as f32 / 4.0).min(1.0))?;
        self.salience = NormalizedScalar::new(self.salience.raw().max(salience.raw()))?;
        self.validate_contract()?;
        Ok(truncated)
    }
}

impl Validate for ConceptCell {
    fn validate_contract(&self) -> ContractResult<()> {
        self.id.validate()?;
        self.bindings.validate_contract()?;
        Confidence::new(self.confidence.raw())?;
        NormalizedScalar::new(self.salience.raw())?;
        Tick::validate_monotonic(self.first_tick, self.last_tick).map(|_| ())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeRelationKind {
    Predicts,
    Causes,
    SatisfiesDrive,
    BelongsTo,
    SociallyLiked,
    SociallyFeared,
    Contradicts,
    CoOccurs,
    Enables,
    Blocks,
    TeacherLabels,
}

enum_raw_codec!(EdgeRelationKind, u16, edge_relation_raw, edge_relation_from_raw, [
    Predicts => 1, Causes => 2, SatisfiesDrive => 3, BelongsTo => 4, SociallyLiked => 5, SociallyFeared => 6,
    Contradicts => 7, CoOccurs => 8, Enables => 9, Blocks => 10, TeacherLabels => 11,
]);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveEdge {
    pub id: CognitiveEdgeId,
    pub from: ConceptCellId,
    pub to: ConceptCellId,
    pub relation: EdgeRelationKind,
    pub strength: NormalizedScalar,
    pub evidence_count: u32,
    pub first_tick: Tick,
    pub last_tick: Tick,
    pub confidence: Confidence,
}

impl CognitiveEdge {
    pub fn new(
        from: ConceptCellId,
        to: ConceptCellId,
        relation: EdgeRelationKind,
        strength: NormalizedScalar,
        tick: Tick,
    ) -> ContractResult<Self> {
        Self::with_id(CognitiveEdgeId(1), from, to, relation, strength, tick)
    }
    fn with_id(
        id: CognitiveEdgeId,
        from: ConceptCellId,
        to: ConceptCellId,
        relation: EdgeRelationKind,
        strength: NormalizedScalar,
        tick: Tick,
    ) -> ContractResult<Self> {
        id.validate()?;
        from.validate()?;
        to.validate()?;
        NormalizedScalar::new(strength.raw())?;
        Ok(Self {
            id,
            from,
            to,
            relation,
            strength,
            evidence_count: 1,
            first_tick: tick,
            last_tick: tick,
            confidence: Confidence::new(strength.raw())?,
        })
    }
    fn strengthen(&mut self, amount: f32, tick: Tick) -> ContractResult<CognitiveEdgeId> {
        validate_finite(amount)?;
        Tick::validate_monotonic(self.last_tick, tick)?;
        self.strength = NormalizedScalar::new((self.strength.raw() + amount).clamp(0.0, 1.0))?;
        self.evidence_count = self.evidence_count.saturating_add(1);
        self.last_tick = tick;
        self.confidence = Confidence::new((self.evidence_count as f32 / 4.0).min(1.0))?;
        Ok(self.id)
    }
    fn decay(&mut self, amount: f32) -> ContractResult<()> {
        validate_finite(amount)?;
        self.strength = NormalizedScalar::new((self.strength.raw() - amount).max(0.0))?;
        Ok(())
    }
}

impl Validate for CognitiveEdge {
    fn validate_contract(&self) -> ContractResult<()> {
        self.id.validate()?;
        self.from.validate()?;
        self.to.validate()?;
        NormalizedScalar::new(self.strength.raw())?;
        Confidence::new(self.confidence.raw())?;
        Tick::validate_monotonic(self.first_tick, self.last_tick).map(|_| ())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveSimplex {
    pub id: CognitiveSimplexId,
    pub concept_ids: Vec<ConceptCellId>,
    pub observation_count: u32,
    pub mean_valence: SignedValence,
    pub mean_prediction_error: NormalizedScalar,
    pub salience: NormalizedScalar,
    pub first_tick: Tick,
    pub last_tick: Tick,
}

impl CognitiveSimplex {
    pub fn new(
        id: CognitiveSimplexId,
        mut concept_ids: Vec<ConceptCellId>,
        valence: SignedValence,
        prediction_error: NormalizedScalar,
        salience: NormalizedScalar,
        tick: Tick,
    ) -> ContractResult<Self> {
        concept_ids.sort_by_key(|c| c.raw());
        concept_ids.dedup();
        Self {
            id,
            concept_ids,
            observation_count: 1,
            mean_valence: valence,
            mean_prediction_error: prediction_error,
            salience,
            first_tick: tick,
            last_tick: tick,
        }
        .validated()
    }
}

impl Validate for CognitiveSimplex {
    fn validate_contract(&self) -> ContractResult<()> {
        self.id.validate()?;
        bail_if!(
            self.concept_ids.is_empty() || self.concept_ids.len() > MAX_SIMPLEX_CONCEPTS,
            TopologyCapacityExceeded,
        );
        self.concept_ids.iter().try_for_each(|id| id.validate().map(|_| ()))?;
        SignedValence::new(self.mean_valence.raw())?;
        NormalizedScalar::new(self.mean_prediction_error.raw())?;
        NormalizedScalar::new(self.salience.raw())?;
        Tick::validate_monotonic(self.first_tick, self.last_tick).map(|_| ())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContradictionType {
    OutcomeContradiction,
    PredictionError,
    TeacherLabelConflict,
    SocialValenceConflict,
}

enum_raw_codec!(ContradictionType, u16, contradiction_raw, contradiction_from_raw, [
    OutcomeContradiction => 1, PredictionError => 2, TeacherLabelConflict => 3, SocialValenceConflict => 4,
]);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GapResolutionStatus {
    Open,
    BiasingCuriosity,
    Resolved,
    Dismissed,
}

enum_raw_codec!(GapResolutionStatus, u16, gap_status_raw, gap_status_from_raw, [
    Open => 1, BiasingCuriosity => 2, Resolved => 3, Dismissed => 4,
]);

impl GapResolutionStatus {
    const fn is_active(self) -> bool {
        matches!(self, Self::Open | Self::BiasingCuriosity)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnresolvedGap {
    pub id: UnresolvedGapId,
    pub source_concepts: Vec<ConceptCellId>,
    pub contradiction_type: ContradictionType,
    pub prediction_error: NormalizedScalar,
    pub curiosity_voltage: NormalizedScalar,
    pub salience: NormalizedScalar,
    pub first_tick: Tick,
    pub last_tick: Tick,
    pub confidence: Confidence,
    pub status: GapResolutionStatus,
}

impl UnresolvedGap {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: UnresolvedGapId,
        mut source_concepts: Vec<ConceptCellId>,
        contradiction_type: ContradictionType,
        prediction_error: NormalizedScalar,
        curiosity_voltage: NormalizedScalar,
        salience: NormalizedScalar,
        tick: Tick,
    ) -> ContractResult<Self> {
        source_concepts.sort_by_key(|c| c.raw());
        source_concepts.dedup();
        Self {
            id,
            source_concepts,
            contradiction_type,
            prediction_error,
            curiosity_voltage,
            salience,
            first_tick: tick,
            last_tick: tick,
            confidence: Confidence::new(salience.raw())?,
            status: GapResolutionStatus::Open,
        }
        .validated()
    }
    fn reinforce(
        &mut self,
        prediction_error: NormalizedScalar,
        salience: NormalizedScalar,
        tick: Tick,
    ) -> ContractResult<UnresolvedGapId> {
        Tick::validate_monotonic(self.last_tick, tick)?;
        self.prediction_error = NormalizedScalar::new(self.prediction_error.raw().max(prediction_error.raw()))?;
        self.curiosity_voltage =
            NormalizedScalar::new((self.curiosity_voltage.raw() + prediction_error.raw() * 0.2).clamp(0.0, 1.0))?;
        self.salience = NormalizedScalar::new(self.salience.raw().max(salience.raw()))?;
        self.last_tick = tick;
        self.confidence = Confidence::new((self.confidence.raw() + 0.2).min(1.0))?;
        Ok(self.id)
    }
    fn resolve(&mut self, prediction_error: NormalizedScalar, tick: Tick) -> ContractResult<UnresolvedGapId> {
        Tick::validate_monotonic(self.last_tick, tick)?;
        self.prediction_error = NormalizedScalar::new(
            (self.prediction_error.raw() * 0.75 + prediction_error.raw() * 0.25).clamp(0.0, 1.0),
        )?;
        self.curiosity_voltage = NormalizedScalar::new((self.curiosity_voltage.raw() * 0.25).clamp(0.0, 1.0))?;
        self.last_tick = tick;
        self.status = if self.curiosity_voltage.raw() <= GAP_RESOLUTION_VOLTAGE_THRESHOLD {
            GapResolutionStatus::Resolved
        } else {
            GapResolutionStatus::BiasingCuriosity
        };
        Ok(self.id)
    }
    fn decay(&mut self, amount: f32) -> ContractResult<()> {
        validate_finite(amount)?;
        self.curiosity_voltage = NormalizedScalar::new((self.curiosity_voltage.raw() - amount).max(0.0))?;
        self.salience = NormalizedScalar::new((self.salience.raw() - amount).max(0.0))?;
        if self.curiosity_voltage.raw() <= GAP_RESOLUTION_VOLTAGE_THRESHOLD && self.status.is_active() {
            self.status = GapResolutionStatus::Dismissed;
        }
        Ok(())
    }
}

impl Validate for UnresolvedGap {
    fn validate_contract(&self) -> ContractResult<()> {
        self.id.validate()?;
        bail_if!(
            self.source_concepts.is_empty() || self.source_concepts.len() > MAX_SIMPLEX_CONCEPTS,
            TopologyCapacityExceeded,
        );
        self.source_concepts.iter().try_for_each(|id| id.validate().map(|_| ()))?;
        ensure_unique_raw(self.source_concepts.iter().map(|id| id.raw()))?;
        NormalizedScalar::new(self.prediction_error.raw())?;
        NormalizedScalar::new(self.curiosity_voltage.raw())?;
        NormalizedScalar::new(self.salience.raw())?;
        Confidence::new(self.confidence.raw())?;
        Tick::validate_monotonic(self.first_tick, self.last_tick).map(|_| ())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopologicalMapConfig {
    pub max_concepts: usize,
    pub max_edges: usize,
    pub max_simplexes: usize,
    pub max_unresolved_gaps: usize,
    pub edge_decay_per_tick: NormalizedScalar,
}

impl Default for TopologicalMapConfig {
    fn default() -> Self {
        Self {
            max_concepts: 256,
            max_edges: 512,
            max_simplexes: 1024,
            max_unresolved_gaps: 64,
            edge_decay_per_tick: NormalizedScalar(0.01),
        }
    }
}

impl Validate for TopologicalMapConfig {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.max_concepts == 0 || self.max_edges == 0 || self.max_simplexes == 0 || self.max_unresolved_gaps == 0,
            TopologyCapacityExceeded,
        );
        NormalizedScalar::new(self.edge_decay_per_tick.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologyUpdate {
    pub primary_concept_id: ConceptCellId,
    pub edge_ids: Vec<CognitiveEdgeId>,
    pub simplex_id: CognitiveSimplexId,
    pub gap_ids: Vec<UnresolvedGapId>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyCounts {
    pub concepts: u32,
    pub edges: u32,
    pub simplexes: u32,
    pub unresolved_gaps: u32,
}

impl TopologyCounts {
    pub fn within(self, config: &TopologicalMapConfig) -> bool {
        usize::try_from(self.concepts).is_ok_and(|v| v <= config.max_concepts)
            && usize::try_from(self.edges).is_ok_and(|v| v <= config.max_edges)
            && usize::try_from(self.simplexes).is_ok_and(|v| v <= config.max_simplexes)
            && usize::try_from(self.unresolved_gaps).is_ok_and(|v| v <= config.max_unresolved_gaps)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyIdCounters {
    pub next_concept_id: u64,
    pub next_edge_id: u64,
    pub next_simplex_id: u64,
    pub next_gap_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopologyDegradationKind {
    ConceptMergedIntoSummary,
    EdgeEvicted,
    SimplexReplaced,
    GapReplaced,
    PrimaryBindingTruncated,
    ActionBindingTruncated,
    InvalidObservationRejected,
    ReplayRejected,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologyObservationReceipt {
    pub organism_id_raw: u64,
    pub sealed_sequence_id: ExperienceSequenceId,
    pub update: Option<TopologyUpdate>,
    pub degradations: Vec<TopologyDegradationKind>,
    pub before_counts: TopologyCounts,
    pub after_counts: TopologyCounts,
    pub before_next_ids: TopologyIdCounters,
    pub after_next_ids: TopologyIdCounters,
    pub before_digest: [u64; 4],
    pub after_digest: [u64; 4],
    pub rejected_invalid: bool,
    pub replay_rejected: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologySidecarDiagnostics {
    pub organism_id_raw: u64,
    pub observations: u64,
    pub degradations: u64,
    pub invalid_rejections: u64,
    pub replay_rejections: u64,
    pub terminal_errors: u64,
    pub canonical_digest: [u64; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CuriosityBias {
    pub gap_id: UnresolvedGapId,
    pub source_concepts: Vec<ConceptCellId>,
    pub salience: NormalizedScalar,
    pub curiosity_voltage: NormalizedScalar,
    pub confidence: Confidence,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologyContextContribution {
    pub active_concepts: Vec<CognitiveConceptActivation>,
    pub active_gaps: Vec<CognitiveGapActivation>,
    pub topology_digest: [u64; 4],
    pub gap_voltage: NormalizedScalar,
}

impl Validate for TopologyContextContribution {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.active_concepts.len() > crate::MAX_ACTIVE_CONCEPTS || self.active_gaps.len() > crate::MAX_ACTIVE_GAPS,
            InvalidDecisionEvidence,
        );
        self.active_concepts.iter().try_for_each(Validate::validate_contract)?;
        self.active_gaps.iter().try_for_each(Validate::validate_contract)?;
        NormalizedScalar::new(self.gap_voltage.raw())?;
        Ok(())
    }
}

fn has_grounded_binding(b: &ConceptBindings) -> bool {
    !b.objects.is_empty() || !b.actions.is_empty() || !b.agents.is_empty() || !b.locations.is_empty()
}

fn causal_identity_matches(left: &[ConceptCellId], right: &[ConceptCellId]) -> bool {
    left.len() == right.len() && left.iter().all(|id| right.contains(id)) && right.iter().all(|id| left.contains(id))
}

fn concepts_share_grounded_binding(l: &ConceptCell, r: &ConceptCell) -> bool {
    l.bindings.objects.iter().any(|o| r.bindings.objects.contains(o))
        || l.bindings.actions.iter().any(|a| r.bindings.actions.iter().any(|o| o.action_id == a.action_id))
        || l.bindings.agents.iter().any(|a| r.bindings.agents.contains(a))
        || l.bindings.locations.iter().any(|loc| r.bindings.locations.contains(loc))
}

fn remap_concept_ids(ids: &mut Vec<ConceptCellId>, absorbed: ConceptCellId, survivor: ConceptCellId) {
    for id in ids.iter_mut() {
        if *id == absorbed {
            *id = survivor;
        }
    }
    ids.sort_by_key(|id| id.raw());
    ids.dedup();
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ConceptSignature {
    TrackedObject(TrackedObjectId),
    Action { family: CandidateActionFamily, action_id: ActionId },
    Word(u32),
    Sequence(u64),
}

#[derive(Debug, Clone, PartialEq)]
struct TopologyObservationBindings {
    primary_bindings: ConceptBindings,
    action_bindings: ConceptBindings,
}

#[derive(Debug, Clone, PartialEq)]
struct TopologyMutationPlan {
    map: TopologicalMap,
    final_digest: [u64; 4],
    degradations: Vec<TopologyDegradationKind>,
    update: TopologyUpdate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologicalMap {
    config: TopologicalMapConfig,
    concepts: Vec<ConceptCell>,
    edges: Vec<CognitiveEdge>,
    simplexes: Vec<CognitiveSimplex>,
    unresolved_gaps: Vec<UnresolvedGap>,
    next_concept_id: u64,
    next_edge_id: u64,
    next_simplex_id: u64,
    next_gap_id: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologySidecar {
    organism_id: OrganismId,
    profile: crate::SensorProfileIdentity,
    map: TopologicalMap,
    diagnostics: TopologySidecarDiagnostics,
    last_observed_sequence_id: Option<ExperienceSequenceId>,
    last_observed_key_digest: Option<[u64; 4]>,
}

impl TopologicalMap {
    pub fn new(config: TopologicalMapConfig) -> ContractResult<Self> {
        config.validate_contract()?;
        Ok(Self {
            config,
            concepts: Vec::new(),
            edges: Vec::new(),
            simplexes: Vec::new(),
            unresolved_gaps: Vec::new(),
            next_concept_id: 1,
            next_edge_id: 1,
            next_simplex_id: 1,
            next_gap_id: 1,
        })
    }
    slice_getters! {
        concepts: &[ConceptCell],
        edges: &[CognitiveEdge],
        simplexes: &[CognitiveSimplex],
        unresolved_gaps: &[UnresolvedGap],
    }
    ref_getters! { config: &TopologicalMapConfig }
    pub fn concept(&self, id: ConceptCellId) -> Option<&ConceptCell> {
        self.concepts.iter().find(|c| c.id == id)
    }
    pub fn edge(&self, id: CognitiveEdgeId) -> Option<&CognitiveEdge> {
        self.edges.iter().find(|e| e.id == id)
    }
    pub fn gap(&self, id: UnresolvedGapId) -> Option<&UnresolvedGap> {
        self.unresolved_gaps.iter().find(|g| g.id == id)
    }
    pub fn context_contribution(&self) -> ContractResult<TopologyContextContribution> {
        self.validate_contract()?;
        let mut concepts: Vec<_> = self
            .concepts
            .iter()
            .filter_map(|c| {
                let act = c.confidence.raw() * c.salience.raw();
                (act > 0.0).then_some((q16(act), c.id.raw(), c))
            })
            .collect();
        concepts.sort_by_key(|(s, id, _)| (std::cmp::Reverse(*s), *id));
        let active_concepts = concepts
            .into_iter()
            .take(crate::MAX_ACTIVE_CONCEPTS)
            .map(|(_, _, c)| {
                Ok(CognitiveConceptActivation {
                    concept_id: c.id,
                    activation: NormalizedScalar::new(c.confidence.raw() * c.salience.raw())?,
                    utility: c.salience,
                })
            })
            .collect::<Result<Vec<_>, ContractError>>()?;
        let mut gaps: Vec<_> = self
            .unresolved_gaps
            .iter()
            .filter(|g| g.status.is_active() && g.curiosity_voltage.raw() > 0.0)
            .map(|g| (q16(g.curiosity_voltage.raw() * g.salience.raw()), g.id.raw(), g))
            .collect();
        gaps.sort_by_key(|(s, id, _)| (std::cmp::Reverse(*s), *id));
        let gap_voltage = gaps.iter().map(|(_, _, g)| g.curiosity_voltage.raw()).fold(0.0, f32::max);
        let active_gaps = gaps
            .into_iter()
            .take(crate::MAX_ACTIVE_GAPS)
            .map(|(_, _, g)| {
                Ok(CognitiveGapActivation {
                    gap_id: g.id,
                    voltage: g.curiosity_voltage,
                    uncertainty: NormalizedScalar::new((g.prediction_error.raw() + (1.0 - g.confidence.raw())) * 0.5)?,
                })
            })
            .collect::<Result<Vec<_>, ContractError>>()?;
        let contribution = TopologyContextContribution {
            active_concepts,
            active_gaps,
            topology_digest: self.canonical_digest()?,
            gap_voltage: NormalizedScalar::new(gap_voltage)?,
        };
        contribution.validated()
    }
    fn decay_active_state_unchecked(&mut self, elapsed_ticks: u64) -> ContractResult<()> {
        let elapsed = elapsed_ticks.min(u64::from(u32::MAX)) as f32;
        let amount = validate_finite(self.config.edge_decay_per_tick.raw() * elapsed * ACTIVE_STATE_DECAY_SCALE)?;
        for c in &mut self.concepts {
            c.salience = NormalizedScalar::new((c.salience.raw() - amount).max(0.0))?;
            c.confidence = Confidence::new((c.confidence.raw() - amount * 0.5).max(0.0))?;
        }
        for g in &mut self.unresolved_gaps {
            g.decay(amount)?;
        }
        Ok(())
    }
    pub fn decay_active_state(&mut self, elapsed_ticks: u64) -> ContractResult<()> {
        self.decay_active_state_unchecked(elapsed_ticks)?;
        self.validate_contract()
    }
    fn gap_eligible_for_split(gap: &UnresolvedGap) -> bool {
        gap.source_concepts.len() == 2
            && gap.prediction_error.raw() >= CONTRADICTION_ERROR_THRESHOLD
            && gap.curiosity_voltage.raw() >= CONCEPT_SPLIT_MIN_GAP_VOLTAGE
            && gap.first_tick.raw().saturating_add(CONCEPT_SPLIT_MIN_GAP_TICKS) <= gap.last_tick.raw()
            && gap.status.is_active()
    }
    fn lifecycle_split_candidate(&self) -> Option<(ConceptCellId, NormalizedScalar)> {
        if self.concepts.len() >= self.config.max_concepts {
            return None;
        }
        type SplitKey = (u16, u64, u64, u64);
        let mut best: Option<(SplitKey, ConceptCellId, NormalizedScalar)> = None;
        for gap in self.unresolved_gaps.iter().filter(|g| Self::gap_eligible_for_split(g)) {
            let Some(sec_id) = gap.source_concepts.iter().copied().find(|&id| id != gap.source_concepts[0]) else {
                continue;
            };
            let Some(sec) = self.concept(sec_id) else { continue };
            if sec.bindings.actions.is_empty() || sec.bindings.action_families.is_empty() {
                continue;
            }
            for &src_id in &gap.source_concepts {
                let Some(src) = self.concept(src_id) else { continue };
                if src.observation_count < CONCEPT_SPLIT_MIN_OBSERVATIONS
                    || src.bindings.semantic_refs.len() >= MAX_BINDING_REFS
                {
                    continue;
                }
                let key = (q16(gap.curiosity_voltage.raw()), gap.last_tick.raw(), gap.id.raw(), src_id.raw());
                if best.is_none_or(|b| key > b.0) {
                    best = Some((key, src_id, gap.salience));
                }
            }
        }
        best.map(|(_, src, sal)| (src, sal))
    }
    fn lifecycle_merge_candidate(&self) -> Option<(ConceptCellId, ConceptCellId)> {
        for absorbed in &self.concepts {
            for &survivor_id in &absorbed.bindings.semantic_refs {
                if survivor_id == absorbed.id {
                    continue;
                }
                let Some(survivor) = self.concept(survivor_id) else { continue };
                if survivor.observation_count >= CONCEPT_MERGE_MIN_SURVIVOR_OBSERVATIONS
                    && absorbed.observation_count >= CONCEPT_MERGE_MIN_ABSORBED_OBSERVATIONS
                    && concepts_share_grounded_binding(survivor, absorbed)
                    && survivor.bindings.emotions.mean_prediction_error.raw() <= CONCEPT_MERGE_MAX_MEAN_PREDICTION_ERROR
                {
                    return Some((survivor_id, absorbed.id));
                }
            }
        }
        None
    }
    fn run_lifecycle_split_merge(&mut self, tick: Tick) {
        if let Some((source_id, salience)) = self.lifecycle_split_candidate() {
            let _ = self.split_concept(source_id, tick, salience);
        }
        if let Some((survivor_id, absorbed_id)) = self.lifecycle_merge_candidate() {
            let _ = self.merge_concepts(survivor_id, absorbed_id, tick);
        }
    }
    pub fn split_concept(
        &mut self,
        source_id: ConceptCellId,
        tick: Tick,
        salience: NormalizedScalar,
    ) -> ContractResult<ConceptCellId> {
        source_id.validate()?;
        NormalizedScalar::new(salience.raw())?;
        let source = self.concept(source_id).cloned().ok_or(InvalidId)?;
        bail_if!(source.observation_count < CONCEPT_SPLIT_MIN_OBSERVATIONS, InvalidDecisionEvidence);
        let gap = self
            .unresolved_gaps
            .iter()
            .filter(|g| Self::gap_eligible_for_split(g) && g.source_concepts.contains(&source_id))
            .max_by_key(|g| (q16(g.curiosity_voltage.raw()), g.last_tick.raw(), g.id.raw()))
            .cloned()
            .ok_or(InvalidDecisionEvidence)?;
        let bindings = self.split_bindings_from_evidence(source_id, &gap)?;
        bail_if!(!has_grounded_binding(&bindings), InvalidDecisionEvidence);
        bail_if!(self.concepts.len() >= self.config.max_concepts, TopologyCapacityExceeded);
        let mut candidate = self.clone();
        let id = candidate.split_concept_unchecked(source_id, bindings, tick, salience)?;
        candidate.validate_contract()?;
        *self = candidate;
        Ok(id)
    }
    fn split_bindings_from_evidence(
        &self,
        source_id: ConceptCellId,
        gap: &UnresolvedGap,
    ) -> ContractResult<ConceptBindings> {
        let source = self.concept(source_id).ok_or(InvalidId)?;
        let sec_id = gap.source_concepts.iter().copied().find(|&id| id != source_id).ok_or(InvalidDecisionEvidence)?;
        let sec = self.concept(sec_id).ok_or(InvalidId)?;
        bail_if!(sec.bindings.actions.is_empty() || sec.bindings.action_families.is_empty(), InvalidDecisionEvidence);
        let mut bindings = source.bindings.clone();
        bindings.actions = sec.bindings.actions.clone();
        bindings.action_families = sec.bindings.action_families.clone();
        bindings.semantic_refs.clear();
        bindings.validated()
    }
    fn split_concept_unchecked(
        &mut self,
        source_id: ConceptCellId,
        mut bindings: ConceptBindings,
        tick: Tick,
        salience: NormalizedScalar,
    ) -> ContractResult<ConceptCellId> {
        let src_idx = self.concepts.iter().position(|c| c.id == source_id).ok_or(InvalidId)?;
        bail_if!(
            self.concepts[src_idx].bindings.semantic_refs.len() >= MAX_BINDING_REFS
                || bindings.semantic_refs.len() >= MAX_BINDING_REFS,
            TopologyCapacityExceeded,
        );
        bindings.semantic_refs.push(source_id);
        bindings.validate_contract()?;
        let id = ConceptCellId(self.next_concept_id);
        self.next_concept_id = self.next_concept_id.checked_add(1).ok_or(InvalidId)?;
        let mut child = ConceptCell::new(id, ConceptBindings::default())?;
        child.observe(bindings, tick, salience)?;
        self.concepts[src_idx].bindings.semantic_refs.push(id);
        self.concepts.push(child);
        let mut degradations = Vec::new();
        self.ensure_edge(source_id, id, EdgeRelationKind::Contradicts, salience, tick, &mut degradations)?;
        Ok(id)
    }
    pub fn merge_concepts(
        &mut self,
        survivor_id: ConceptCellId,
        absorbed_id: ConceptCellId,
        tick: Tick,
    ) -> ContractResult<()> {
        bail_if!(survivor_id == absorbed_id, InvalidId);
        let survivor = self.concept(survivor_id).cloned().ok_or(InvalidId)?;
        let absorbed = self.concept(absorbed_id).cloned().ok_or(InvalidId)?;
        bail_if!(
            survivor.observation_count < CONCEPT_MERGE_MIN_SURVIVOR_OBSERVATIONS
                || absorbed.observation_count < CONCEPT_MERGE_MIN_ABSORBED_OBSERVATIONS
                || !absorbed.bindings.semantic_refs.contains(&survivor_id)
                || !concepts_share_grounded_binding(&survivor, &absorbed)
                || survivor.bindings.emotions.mean_prediction_error.raw() > CONCEPT_MERGE_MAX_MEAN_PREDICTION_ERROR,
            InvalidDecisionEvidence,
        );
        let mut candidate = self.clone();
        candidate.merge_concepts_unchecked(survivor_id, absorbed_id, tick)?;
        candidate.validate_contract()?;
        *self = candidate;
        Ok(())
    }
    fn merge_concepts_unchecked(
        &mut self,
        survivor_id: ConceptCellId,
        absorbed_id: ConceptCellId,
        tick: Tick,
    ) -> ContractResult<()> {
        let surv_idx = self.concepts.iter().position(|c| c.id == survivor_id).ok_or(InvalidId)?;
        let abs_idx = self.concepts.iter().position(|c| c.id == absorbed_id).ok_or(InvalidId)?;
        let absorbed = self.concepts[abs_idx].clone();
        let absorbed_count = absorbed.observation_count.saturating_sub(1);
        self.concepts[surv_idx].observe(absorbed.bindings, tick, absorbed.salience)?;
        self.concepts[surv_idx].observation_count =
            self.concepts[surv_idx].observation_count.saturating_add(absorbed_count);
        self.concepts[surv_idx].salience =
            NormalizedScalar::new(self.concepts[surv_idx].salience.raw().max(absorbed.salience.raw()))?;
        for edge in &mut self.edges {
            if edge.from == absorbed_id {
                edge.from = survivor_id;
            }
            if edge.to == absorbed_id {
                edge.to = survivor_id;
            }
        }
        let mut retained = Vec::new();
        self.edges.retain(|e| {
            let key = (e.from, e.to, e.relation);
            e.from != e.to
                && (!retained.contains(&key) && {
                    retained.push(key);
                    true
                })
        });
        for c in &mut self.concepts {
            for s in &mut c.bindings.semantic_refs {
                if *s == absorbed_id {
                    *s = survivor_id;
                }
            }
            let mut seen = BTreeSet::new();
            c.bindings.semantic_refs.retain(|s| *s != c.id && seen.insert(s.raw()));
        }
        for s in &mut self.simplexes {
            remap_concept_ids(&mut s.concept_ids, absorbed_id, survivor_id);
        }
        for g in &mut self.unresolved_gaps {
            remap_concept_ids(&mut g.source_concepts, absorbed_id, survivor_id);
        }
        self.concepts.remove(abs_idx);
        self.validate_contract()
    }
    fn apply_observation_in_place(
        &mut self,
        patch: &ExperiencePatch,
        primary_sig: ConceptSignature,
        action_sig: ConceptSignature,
        obs: TopologyObservationBindings,
        salience: NormalizedScalar,
        degradations: &mut Vec<TopologyDegradationKind>,
    ) -> ContractResult<TopologyUpdate> {
        let tick = patch.outcome().outcome_tick;
        let primary_concept_id = self.ensure_concept(
            primary_sig,
            obs.primary_bindings.clone(),
            tick,
            salience,
            TopologyDegradationKind::PrimaryBindingTruncated,
            degradations,
        )?;
        let action_concept_id = self.ensure_concept(
            action_sig,
            obs.action_bindings,
            tick,
            salience,
            TopologyDegradationKind::ActionBindingTruncated,
            degradations,
        )?;
        self.observe_split_children(primary_concept_id, &obs.primary_bindings, tick, salience)?;
        let edge_id = self.ensure_edge(
            primary_concept_id,
            action_concept_id,
            EdgeRelationKind::CoOccurs,
            salience,
            tick,
            degradations,
        )?;
        let simplex_id = self.push_simplex(
            vec![primary_concept_id, action_concept_id],
            patch.outcome().experienced_valence(),
            patch.outcome().prediction_error,
            salience,
            tick,
            degradations,
        )?;
        let gap_ids =
            self.detect_or_update_gap(primary_concept_id, action_concept_id, patch, salience, tick, degradations)?;
        Ok(TopologyUpdate { primary_concept_id, edge_ids: vec![edge_id], simplex_id, gap_ids })
    }
    fn plan_observation(
        &self,
        patch: &ExperiencePatch,
        require_episodic_key: bool,
    ) -> ContractResult<TopologyMutationPlan> {
        patch.validate_contract()?;
        let key = patch.decision().episodic_key();
        bail_if!(require_episodic_key && key.is_none(), InvalidMemoryQuery);
        if let Some(key) = key {
            key.validate_contract()?;
        }
        let obs = bindings_from_patch(patch)?;
        let action_sig = ConceptSignature::Action {
            family: key.map_or_else(
                || CandidateActionFamily::baseline_for_kind(patch.decision().selected_action.kind),
                |v| v.query().action_family(),
            ),
            action_id: patch.decision().selected_action.action_id,
        };
        let mut planned = self.clone();
        let mut degradations = Vec::new();
        let update = planned.apply_observation_in_place(
            patch,
            primary_signature(patch),
            action_sig,
            obs,
            patch_salience(patch)?,
            &mut degradations,
        )?;
        planned.validate_contract()?;
        let final_digest = planned.canonical_digest()?;
        Ok(TopologyMutationPlan { map: planned, final_digest, degradations, update })
    }
    pub fn counts(&self) -> TopologyCounts {
        TopologyCounts {
            concepts: u32::try_from(self.concepts.len()).unwrap_or(u32::MAX),
            edges: u32::try_from(self.edges.len()).unwrap_or(u32::MAX),
            simplexes: u32::try_from(self.simplexes.len()).unwrap_or(u32::MAX),
            unresolved_gaps: u32::try_from(self.unresolved_gaps.len()).unwrap_or(u32::MAX),
        }
    }
    pub const fn next_ids(&self) -> TopologyIdCounters {
        TopologyIdCounters {
            next_concept_id: self.next_concept_id,
            next_edge_id: self.next_edge_id,
            next_simplex_id: self.next_simplex_id,
            next_gap_id: self.next_gap_id,
        }
    }
    pub fn decay_edges(&mut self, elapsed_ticks: u64) -> ContractResult<()> {
        let amount = self.edge_decay_per_tick_amount(elapsed_ticks)?;
        self.edges.iter_mut().try_for_each(|e| e.decay(amount))
    }
    pub fn curiosity_biases(&self) -> Vec<CuriosityBias> {
        self.unresolved_gaps
            .iter()
            .filter(|g| g.status.is_active())
            .map(|g| CuriosityBias {
                gap_id: g.id,
                source_concepts: g.source_concepts.clone(),
                salience: NormalizedScalar(g.salience.raw().max(g.curiosity_voltage.raw())),
                curiosity_voltage: g.curiosity_voltage,
                confidence: g.confidence,
            })
            .collect()
    }
    fn ensure_concept(
        &mut self,
        signature: ConceptSignature,
        mut bindings: ConceptBindings,
        tick: Tick,
        salience: NormalizedScalar,
        truncation: TopologyDegradationKind,
        degradations: &mut Vec<TopologyDegradationKind>,
    ) -> ContractResult<ConceptCellId> {
        if let Some(index) = self.concepts.iter().position(|c| concept_matches_signature(c, &signature)) {
            let id = self.concepts[index].id;
            if self.concepts[index].observe(bindings, tick, salience)? {
                push_degradation(degradations, truncation);
            }
            return Ok(id);
        }
        if self.concepts.len() >= self.config.max_concepts {
            let index = self
                .concepts
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (q16(c.salience.raw()), c.last_tick.raw(), c.id.raw()))
                .map(|(i, _)| i)
                .ok_or(TopologyCapacityExceeded)?;
            let id = self.concepts[index].id;
            clear_identity_specific_bindings(&mut self.concepts[index].bindings);
            clear_identity_specific_bindings(&mut bindings);
            self.concepts[index].is_summary = true;
            if self.concepts[index].observe(bindings, tick, salience)? {
                push_degradation(degradations, truncation);
            }
            push_degradation(degradations, TopologyDegradationKind::ConceptMergedIntoSummary);
            return Ok(id);
        }
        let id = ConceptCellId(self.next_concept_id);
        self.next_concept_id = self.next_concept_id.checked_add(1).ok_or(InvalidId)?;
        let mut concept = ConceptCell::new(id, ConceptBindings::default())?;
        if concept.observe(bindings, tick, salience)? {
            push_degradation(degradations, truncation);
        }
        self.concepts.push(concept);
        Ok(id)
    }
    fn observe_split_children(
        &mut self,
        source_id: ConceptCellId,
        bindings: &ConceptBindings,
        tick: Tick,
        salience: NormalizedScalar,
    ) -> ContractResult<()> {
        for child in
            self.concepts.iter_mut().filter(|c| c.id != source_id && c.bindings.semantic_refs.contains(&source_id))
        {
            child.observe(bindings.clone(), tick, salience)?;
        }
        Ok(())
    }
    fn ensure_edge(
        &mut self,
        from: ConceptCellId,
        to: ConceptCellId,
        relation: EdgeRelationKind,
        salience: NormalizedScalar,
        tick: Tick,
        degradations: &mut Vec<TopologyDegradationKind>,
    ) -> ContractResult<CognitiveEdgeId> {
        if let Some(edge) = self.edges.iter_mut().find(|e| e.from == from && e.to == to && e.relation == relation) {
            return edge.strengthen(EDGE_STRENGTH_INCREMENT.max(salience.raw() * 0.2), tick);
        }
        let id = CognitiveEdgeId(self.next_edge_id);
        self.next_edge_id = self.next_edge_id.checked_add(1).ok_or(InvalidId)?;
        let edge = CognitiveEdge::with_id(id, from, to, relation, salience, tick)?;
        if self.edges.len() >= self.config.max_edges {
            let index = self
                .edges
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (q16(e.strength.raw()), e.last_tick.raw(), e.id.raw()))
                .map(|(i, _)| i)
                .ok_or(TopologyCapacityExceeded)?;
            self.edges[index] = edge;
            push_degradation(degradations, TopologyDegradationKind::EdgeEvicted);
        } else {
            self.edges.push(edge);
        }
        Ok(id)
    }
    fn push_simplex(
        &mut self,
        concept_ids: Vec<ConceptCellId>,
        valence: SignedValence,
        prediction_error: NormalizedScalar,
        salience: NormalizedScalar,
        tick: Tick,
        degradations: &mut Vec<TopologyDegradationKind>,
    ) -> ContractResult<CognitiveSimplexId> {
        let id = CognitiveSimplexId(self.next_simplex_id);
        self.next_simplex_id = self.next_simplex_id.checked_add(1).ok_or(InvalidId)?;
        let simplex = CognitiveSimplex::new(id, concept_ids, valence, prediction_error, salience, tick)?;
        if self.simplexes.len() >= self.config.max_simplexes {
            let index = self
                .simplexes
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| (s.last_tick.raw(), s.id.raw()))
                .map(|(i, _)| i)
                .ok_or(TopologyCapacityExceeded)?;
            self.simplexes[index] = simplex;
            push_degradation(degradations, TopologyDegradationKind::SimplexReplaced);
        } else {
            self.simplexes.push(simplex);
        }
        Ok(id)
    }
    fn detect_or_update_gap(
        &mut self,
        source_concept: ConceptCellId,
        action_concept: ConceptCellId,
        patch: &ExperiencePatch,
        salience: NormalizedScalar,
        tick: Tick,
        degradations: &mut Vec<TopologyDegradationKind>,
    ) -> ContractResult<Vec<UnresolvedGapId>> {
        let prediction_error = patch.outcome().prediction_error;
        let contradiction_type = if patch.outcome().contradiction_observed {
            Some(ContradictionType::OutcomeContradiction)
        } else if prediction_error.raw() >= CONTRADICTION_ERROR_THRESHOLD {
            Some(ContradictionType::PredictionError)
        } else {
            None
        };
        let mut source_concepts = vec![source_concept, action_concept];
        source_concepts.sort_by_key(|id| id.raw());
        source_concepts.dedup();
        let Some(contradiction_type) = contradiction_type else {
            let mut resolved = Vec::new();
            if prediction_error.raw() <= GAP_RESOLUTION_ERROR_THRESHOLD {
                for g in &mut self.unresolved_gaps {
                    if causal_identity_matches(&g.source_concepts, &source_concepts) && g.status.is_active() {
                        resolved.push(g.resolve(prediction_error, tick)?);
                    }
                }
            }
            return Ok(resolved);
        };
        if let Some(gap) = self.unresolved_gaps.iter_mut().find(|g| {
            causal_identity_matches(&g.source_concepts, &source_concepts)
                && g.contradiction_type == contradiction_type
                && g.status.is_active()
        }) {
            return Ok(vec![gap.reinforce(prediction_error, salience, tick)?]);
        }
        let id = UnresolvedGapId(self.next_gap_id);
        self.next_gap_id = self.next_gap_id.checked_add(1).ok_or(InvalidId)?;
        let voltage = NormalizedScalar::new((prediction_error.raw() * 0.8 + salience.raw() * 0.2).min(1.0))?;
        let gap =
            UnresolvedGap::new(id, source_concepts, contradiction_type, prediction_error, voltage, salience, tick)?;
        if self.unresolved_gaps.len() >= self.config.max_unresolved_gaps {
            let index = self
                .unresolved_gaps
                .iter()
                .enumerate()
                .min_by_key(|(_, g)| {
                    (q16(g.curiosity_voltage.raw()), q16(g.salience.raw()), g.last_tick.raw(), g.id.raw())
                })
                .map(|(i, _)| i)
                .ok_or(TopologyCapacityExceeded)?;
            self.unresolved_gaps[index] = gap;
            push_degradation(degradations, TopologyDegradationKind::GapReplaced);
        } else {
            self.unresolved_gaps.push(gap);
        }
        Ok(vec![id])
    }
    fn edge_decay_per_tick_amount(&self, elapsed_ticks: u64) -> ContractResult<f32> {
        validate_finite(self.config.edge_decay_per_tick.raw() * elapsed_ticks.min(u64::from(u32::MAX)) as f32)
    }
    fn canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut b = CanonicalDigestBuilder::new(TOPOLOGY_MAP_DIGEST_DOMAIN);
        for cap in [
            self.config.max_concepts,
            self.config.max_edges,
            self.config.max_simplexes,
            self.config.max_unresolved_gaps,
        ] {
            b.write_u64(u64::try_from(cap).map_err(|_| TopologyCapacityExceeded)?);
        }
        b.write_f32(self.config.edge_decay_per_tick.raw())?;
        b.write_u64s(&[self.next_concept_id, self.next_edge_id, self.next_simplex_id, self.next_gap_id]);
        b.try_write_seq(&self.concepts, encode_concept)?;
        b.try_write_seq(&self.edges, encode_edge)?;
        b.try_write_seq(&self.simplexes, encode_simplex)?;
        b.try_write_seq(&self.unresolved_gaps, encode_gap)?;
        Ok(b.finish256())
    }
}

impl Validate for TopologicalMap {
    fn validate_contract(&self) -> ContractResult<()> {
        self.config.validate_contract()?;
        bail_if!(
            self.concepts.len() > self.config.max_concepts
                || self.edges.len() > self.config.max_edges
                || self.simplexes.len() > self.config.max_simplexes
                || self.unresolved_gaps.len() > self.config.max_unresolved_gaps,
            TopologyCapacityExceeded,
        );
        self.concepts.iter().try_for_each(Validate::validate_contract)?;
        for edge in &self.edges {
            edge.validate_contract()?;
            bail_if!(self.concept(edge.from).is_none() || self.concept(edge.to).is_none(), InvalidId);
        }
        for simplex in &self.simplexes {
            simplex.validate_contract()?;
            bail_if!(simplex.concept_ids.iter().any(|&id| self.concept(id).is_none()), InvalidId);
        }
        for gap in &self.unresolved_gaps {
            gap.validate_contract()?;
            bail_if!(gap.source_concepts.iter().any(|&id| self.concept(id).is_none()), InvalidId);
        }
        reject_if(
            self.next_concept_id == 0
                || self.next_edge_id == 0
                || self.next_simplex_id == 0
                || self.next_gap_id == 0
                || self.concepts.iter().any(|v| v.id.raw() >= self.next_concept_id)
                || self.edges.iter().any(|v| v.id.raw() >= self.next_edge_id)
                || self.simplexes.iter().any(|v| v.id.raw() >= self.next_simplex_id)
                || self.unresolved_gaps.iter().any(|v| v.id.raw() >= self.next_gap_id),
            InvalidId,
        )
    }
}

impl TopologySidecar {
    pub fn new(organism_id: OrganismId, config: TopologicalMapConfig) -> ContractResult<Self> {
        Self::new_profiled(
            organism_id,
            crate::SensorProfileIdentity {
                profile_id: crate::SensorProfile::PrivilegedAffordanceV1.into(),
                profile_schema_version: 1,
                sensory_abi_version: crate::SensoryAbiVersion::CURRENT.raw(),
            },
            config,
        )
    }
    pub fn new_profiled(
        organism_id: OrganismId,
        profile: crate::SensorProfileIdentity,
        config: TopologicalMapConfig,
    ) -> ContractResult<Self> {
        organism_id.validate()?;
        profile.validate_contract()?;
        let map = TopologicalMap::new(config)?;
        let canonical_digest = map.canonical_digest()?;
        Ok(Self {
            organism_id,
            profile,
            map,
            diagnostics: TopologySidecarDiagnostics {
                organism_id_raw: organism_id.raw(),
                canonical_digest,
                ..TopologySidecarDiagnostics::default()
            },
            last_observed_sequence_id: None,
            last_observed_key_digest: None,
        })
    }
    pub fn observe_sealed_patch(&mut self, patch: &ExperiencePatch) -> TopologyObservationReceipt {
        self.observe_patch(patch, true)
    }
    fn fast_path_key<'a>(&self, patch: &'a ExperiencePatch) -> Option<&'a crate::EpisodicDecisionKeyV2> {
        let key = patch.decision().episodic_key()?;
        (key.query().organism_id() == self.organism_id
            && patch.header().organism_id == self.organism_id
            && patch.header().sensor_profile.identity() == self.profile
            && !self.last_observed_sequence_id.is_some_and(|last| patch.header().sequence_id.raw() <= last.raw()))
        .then_some(key)
    }
    fn record_observed(&mut self, sequence: ExperienceSequenceId, key_digest: [u64; 4], deg_len: usize) {
        self.last_observed_sequence_id = Some(sequence);
        self.last_observed_key_digest = Some(key_digest);
        self.diagnostics.observations = self.diagnostics.observations.saturating_add(1);
        self.diagnostics.degradations =
            self.diagnostics.degradations.saturating_add(u64::try_from(deg_len).unwrap_or(u64::MAX));
    }
    pub fn observe_sealed_patch_and_advance_lifecycle(
        &mut self,
        patch: &ExperiencePatch,
        tick: Tick,
    ) -> ContractResult<()> {
        let Some(key) = self.fast_path_key(patch) else {
            self.observe_sealed_patch(patch);
            return self.advance_lifecycle(tick);
        };
        let sequence = patch.header().sequence_id;
        let key_digest = key.canonical_digest();
        let obs = bindings_from_patch(patch)?;
        let action_sig = ConceptSignature::Action {
            family: key.query().action_family(),
            action_id: patch.decision().selected_action.action_id,
        };
        let mut degradations = Vec::new();
        let _ = self.map.apply_observation_in_place(
            patch,
            primary_signature(patch),
            action_sig,
            obs,
            patch_salience(patch)?,
            &mut degradations,
        )?;
        self.record_observed(sequence, key_digest, degradations.len());
        self.map.decay_active_state_unchecked(1)?;
        self.map.run_lifecycle_split_merge(tick);
        self.diagnostics.canonical_digest = self.map.canonical_digest()?;
        Ok(())
    }
    pub fn observe_sealed_patch_and_advance_lifecycle_receipt(
        &mut self,
        patch: &ExperiencePatch,
        tick: Tick,
    ) -> TopologyObservationReceipt {
        let sequence = patch.header().sequence_id;
        let (before_counts, before_next_ids, before_digest) =
            (self.map.counts(), self.map.next_ids(), self.diagnostics.canonical_digest);
        let fallback = |this: &mut Self| {
            let receipt = this.observe_sealed_patch(patch);
            let _ = this.advance_lifecycle(tick);
            receipt
        };
        let Some(key) = self.fast_path_key(patch) else {
            return fallback(self);
        };
        let key_digest = key.canonical_digest();
        let (Ok(obs), Ok(salience)) = (bindings_from_patch(patch), patch_salience(patch)) else {
            return fallback(self);
        };
        let action_sig = ConceptSignature::Action {
            family: key.query().action_family(),
            action_id: patch.decision().selected_action.action_id,
        };
        let mut degradations = Vec::new();
        let update = match self.map.apply_observation_in_place(
            patch,
            primary_signature(patch),
            action_sig,
            obs,
            salience,
            &mut degradations,
        ) {
            Ok(update) => update,
            Err(_) => {
                self.diagnostics.invalid_rejections = self.diagnostics.invalid_rejections.saturating_add(1);
                return rejected_topology_receipt(
                    self.organism_id,
                    sequence,
                    before_counts,
                    before_next_ids,
                    before_digest,
                    TopologyDegradationKind::InvalidObservationRejected,
                    false,
                );
            }
        };
        self.record_observed(sequence, key_digest, degradations.len());
        let _ = self.map.decay_active_state_unchecked(1);
        self.map.run_lifecycle_split_merge(tick);
        let after_digest = self.map.canonical_digest().unwrap_or(before_digest);
        self.diagnostics.canonical_digest = after_digest;
        TopologyObservationReceipt {
            organism_id_raw: self.organism_id.raw(),
            sealed_sequence_id: sequence,
            update: Some(update),
            degradations,
            before_counts,
            after_counts: self.map.counts(),
            before_next_ids,
            after_next_ids: self.map.next_ids(),
            before_digest,
            after_digest,
            rejected_invalid: false,
            replay_rejected: false,
        }
    }
    copy_getters! {
        organism_id: OrganismId,
        profile: crate::SensorProfileIdentity,
        diagnostics: TopologySidecarDiagnostics,
    }
    ref_getters! { map: &TopologicalMap }
    pub fn config(&self) -> &TopologicalMapConfig {
        self.map.config()
    }
    pub fn counts(&self) -> TopologyCounts {
        self.map.counts()
    }
    pub const fn next_ids(&self) -> TopologyIdCounters {
        self.map.next_ids()
    }
    pub fn context_contribution(&self) -> ContractResult<TopologyContextContribution> {
        self.map.context_contribution()
    }
    pub fn decay_active_state(&mut self, elapsed_ticks: u64) -> ContractResult<()> {
        self.map.decay_active_state(elapsed_ticks)?;
        self.refresh_diagnostics_after_map_mutation()
    }
    pub fn advance_lifecycle(&mut self, tick: Tick) -> ContractResult<()> {
        let mut candidate = self.clone();
        candidate.map.decay_active_state(1)?;
        candidate.map.run_lifecycle_split_merge(tick);
        candidate.organism_id.validate()?;
        candidate.profile.validate_contract()?;
        let final_digest = candidate.map.canonical_digest()?;
        candidate.diagnostics.canonical_digest = final_digest;
        candidate.validate_diagnostics(final_digest)?;
        *self = candidate;
        Ok(())
    }
    fn validate_diagnostics(&self, map_digest: [u64; 4]) -> ContractResult<()> {
        bail_if!(
            self.diagnostics.organism_id_raw != self.organism_id.raw()
                || self.diagnostics.canonical_digest != map_digest
                || self.diagnostics.terminal_errors != 0
                || self.last_observed_sequence_id.is_some() != self.last_observed_key_digest.is_some(),
            InvalidMemoryQuery,
        );
        if let Some(seq) = self.last_observed_sequence_id {
            seq.validate()?;
        }
        Ok(())
    }
    pub fn split_concept(
        &mut self,
        source_id: ConceptCellId,
        tick: Tick,
        salience: NormalizedScalar,
    ) -> ContractResult<ConceptCellId> {
        let id = self.map.split_concept(source_id, tick, salience)?;
        self.refresh_diagnostics_after_map_mutation()?;
        Ok(id)
    }
    pub fn merge_concepts(
        &mut self,
        survivor_id: ConceptCellId,
        absorbed_id: ConceptCellId,
        tick: Tick,
    ) -> ContractResult<()> {
        self.map.merge_concepts(survivor_id, absorbed_id, tick)?;
        self.refresh_diagnostics_after_map_mutation()
    }
    pub(crate) fn map_mut(&mut self) -> &mut TopologicalMap {
        &mut self.map
    }
    pub fn decay_edges(&mut self, elapsed_ticks: u64) -> ContractResult<()> {
        self.map.decay_edges(elapsed_ticks)?;
        self.refresh_diagnostics_after_map_mutation()
    }
    pub(crate) fn refresh_diagnostics_after_map_mutation(&mut self) -> ContractResult<()> {
        self.map.validate_contract()?;
        self.diagnostics.canonical_digest = self.map.canonical_digest()?;
        Ok(())
    }
    fn observe_patch(&mut self, patch: &ExperiencePatch, require_episodic_key: bool) -> TopologyObservationReceipt {
        let sequence = patch.header().sequence_id;
        let (before_counts, before_next_ids, before_digest) =
            (self.map.counts(), self.map.next_ids(), self.diagnostics.canonical_digest);
        let validation = patch.validate_contract().and_then(|()| {
            bail_if!(patch.header().organism_id != self.organism_id, ContractError::BrainOwnershipMismatch);
            bail_if!(patch.header().sensor_profile.identity() != self.profile, ContractError::SensorProfileMismatch);
            match patch.decision().episodic_key() {
                Some(key) => {
                    key.validate_contract()?;
                    reject_if(key.query().organism_id() != self.organism_id, ContractError::BrainOwnershipMismatch)
                }
                None if require_episodic_key => Err(InvalidMemoryQuery),
                None => Ok(()),
            }
        });
        if validation.is_err() {
            self.diagnostics.invalid_rejections = self.diagnostics.invalid_rejections.saturating_add(1);
            return rejected_topology_receipt(
                self.organism_id,
                sequence,
                before_counts,
                before_next_ids,
                before_digest,
                TopologyDegradationKind::InvalidObservationRejected,
                false,
            );
        }
        let key_digest = patch.decision().episodic_key().map_or([0; 4], |k| k.canonical_digest());
        if self.last_observed_sequence_id.is_some_and(|last| sequence.raw() <= last.raw()) {
            self.diagnostics.replay_rejections = self.diagnostics.replay_rejections.saturating_add(1);
            return rejected_topology_receipt(
                self.organism_id,
                sequence,
                before_counts,
                before_next_ids,
                before_digest,
                TopologyDegradationKind::ReplayRejected,
                true,
            );
        }
        let plan = match self.map.plan_observation(patch, require_episodic_key) {
            Ok(plan) => plan,
            Err(_) => {
                self.diagnostics.invalid_rejections = self.diagnostics.invalid_rejections.saturating_add(1);
                return rejected_topology_receipt(
                    self.organism_id,
                    sequence,
                    before_counts,
                    before_next_ids,
                    before_digest,
                    TopologyDegradationKind::InvalidObservationRejected,
                    false,
                );
            }
        };
        let (after_counts, after_next_ids, after_digest) = (plan.map.counts(), plan.map.next_ids(), plan.final_digest);
        self.map = plan.map;
        self.record_observed(sequence, key_digest, plan.degradations.len());
        self.diagnostics.canonical_digest = after_digest;
        TopologyObservationReceipt {
            organism_id_raw: self.organism_id.raw(),
            sealed_sequence_id: sequence,
            update: Some(plan.update),
            degradations: plan.degradations,
            before_counts,
            after_counts,
            before_next_ids,
            after_next_ids,
            before_digest,
            after_digest,
            rejected_invalid: false,
            replay_rejected: false,
        }
    }
    pub fn export_portable(&self) -> ContractResult<PortableTopologySidecarAssetV1> {
        self.validate_contract()?;
        let cfg = self.map.config;
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| TopologyCapacityExceeded);
        let mut asset = PortableTopologySidecarAssetV1 {
            schema_version: PORTABLE_TOPOLOGY_SIDECAR_SCHEMA_VERSION,
            organism_id_raw: self.organism_id.raw(),
            profile: self.profile,
            max_concepts: to_u32(cfg.max_concepts)?,
            max_edges: to_u32(cfg.max_edges)?,
            max_simplexes: to_u32(cfg.max_simplexes)?,
            max_unresolved_gaps: to_u32(cfg.max_unresolved_gaps)?,
            max_bindings_per_kind: MAX_BINDING_REFS as u32,
            edge_decay_bits: portable_topology_bits(cfg.edge_decay_per_tick.raw()),
            last_observed_sequence_id_raw: self.last_observed_sequence_id.map_or(0, ExperienceSequenceId::raw),
            last_observed_key_digest: self.last_observed_key_digest.unwrap_or([0; 4]),
            next_concept_id_raw: self.map.next_concept_id,
            next_edge_id_raw: self.map.next_edge_id,
            next_simplex_id_raw: self.map.next_simplex_id,
            next_gap_id_raw: self.map.next_gap_id,
            concepts: self.map.concepts.iter().map(portable_concept).collect(),
            edges: self.map.edges.iter().map(portable_edge).collect(),
            simplexes: self.map.simplexes.iter().map(portable_simplex).collect(),
            gaps: self.map.unresolved_gaps.iter().map(portable_gap).collect(),
            observation_count: self.diagnostics.observations,
            degradation_count: self.diagnostics.degradations,
            invalid_rejection_count: self.diagnostics.invalid_rejections,
            replay_rejection_count: self.diagnostics.replay_rejections,
            map_digest: self.diagnostics.canonical_digest,
            canonical_digest: [0; 4],
        };
        asset.canonical_digest = asset.recompute_canonical_digest()?;
        asset.validate_contract()?;
        Ok(asset)
    }
    pub fn restore_portable(asset: PortableTopologySidecarAssetV1) -> ContractResult<Self> {
        asset.validate_contract().map_err(|_| InvalidMemoryQuery)?;
        let map = topological_map_from_portable(&asset)?;
        let has_seq = asset.last_observed_sequence_id_raw != 0;
        Self {
            organism_id: OrganismId(asset.organism_id_raw),
            profile: asset.profile,
            map,
            diagnostics: TopologySidecarDiagnostics {
                organism_id_raw: asset.organism_id_raw,
                observations: asset.observation_count,
                degradations: asset.degradation_count,
                invalid_rejections: asset.invalid_rejection_count,
                replay_rejections: asset.replay_rejection_count,
                terminal_errors: 0,
                canonical_digest: asset.map_digest,
            },
            last_observed_sequence_id: has_seq.then_some(ExperienceSequenceId(asset.last_observed_sequence_id_raw)),
            last_observed_key_digest: has_seq.then_some(asset.last_observed_key_digest),
        }
        .validated()
    }
}

impl std::ops::Deref for TopologySidecar {
    type Target = TopologicalMap;
    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl Validate for TopologySidecar {
    fn validate_contract(&self) -> ContractResult<()> {
        self.organism_id.validate()?;
        self.profile.validate_contract()?;
        self.map.validate_contract()?;
        self.validate_diagnostics(self.map.canonical_digest()?)
    }
}

impl PortableTopologySidecarAssetV1 {
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(PORTABLE_TOPOLOGY_SIDECAR_DIGEST_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64(self.organism_id_raw);
        d.write_u16s(&[
            self.profile.profile_id.raw(),
            self.profile.profile_schema_version,
            self.profile.sensory_abi_version,
        ]);
        d.write_u32s(&[
            self.max_concepts,
            self.max_edges,
            self.max_simplexes,
            self.max_unresolved_gaps,
            self.max_bindings_per_kind,
        ]);
        d.write_f32(portable_topology_float(self.edge_decay_bits)?)?;
        d.write_u64(self.last_observed_sequence_id_raw);
        d.write_u64s(&self.last_observed_key_digest);
        d.write_u64s(&[
            self.next_concept_id_raw,
            self.next_edge_id_raw,
            self.next_simplex_id_raw,
            self.next_gap_id_raw,
            self.observation_count,
            self.degradation_count,
            self.invalid_rejection_count,
            self.replay_rejection_count,
        ]);
        d.write_u64s(&self.map_digest);
        Ok(d.finish256())
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        let bad = InvalidMemoryQuery;
        self.profile.validate_contract().map_err(|_| bad)?;
        OrganismId(self.organism_id_raw).validate()?;
        let config = portable_topology_config(self)?;
        bail_if!(
            self.schema_version != PORTABLE_TOPOLOGY_SIDECAR_SCHEMA_VERSION
                || self.max_bindings_per_kind != MAX_BINDING_REFS as u32
                || self.concepts.len() > config.max_concepts
                || self.edges.len() > config.max_edges
                || self.simplexes.len() > config.max_simplexes
                || self.gaps.len() > config.max_unresolved_gaps
                || (self.last_observed_sequence_id_raw == 0) != (self.last_observed_key_digest == [0; 4])
                || (self.observation_count == 0) != (self.last_observed_sequence_id_raw == 0),
            bad,
        );
        if self.last_observed_sequence_id_raw != 0 {
            ExperienceSequenceId(self.last_observed_sequence_id_raw).validate()?;
        }
        let map = topological_map_from_portable(self)?;
        reject_if(
            map.canonical_digest()? != self.map_digest || self.canonical_digest != self.recompute_canonical_digest()?,
            bad,
        )
    }
}

fn portable_concept(c: &ConceptCell) -> PortableTopologyConceptV1 {
    PortableTopologyConceptV1 {
        id_raw: c.id.raw(),
        is_summary: c.is_summary,
        bindings: portable_bindings(&c.bindings),
        observation_count: c.observation_count,
        first_tick_raw: c.first_tick.raw(),
        last_tick_raw: c.last_tick.raw(),
        confidence_bits: portable_topology_bits(c.confidence.raw()),
        salience_bits: portable_topology_bits(c.salience.raw()),
    }
}

fn portable_bindings(b: &ConceptBindings) -> PortableTopologyBindingSetV1 {
    PortableTopologyBindingSetV1 {
        tracked_object_ids_raw: b.objects.iter().map(|v| v.raw()).collect(),
        word_ids_raw: b.words.clone(),
        drives: b
            .drives
            .iter()
            .map(|v| PortableTopologyDriveBindingV1 {
                channel_raw: drive_channel_raw(v.channel),
                value_bits: portable_topology_bits(v.value),
            })
            .collect(),
        actions: b
            .actions
            .iter()
            .map(|v| PortableTopologyActionBindingV1 {
                action_id_raw: v.action_id.raw(),
                action_kind_raw: v.kind.raw(),
                confidence_bits: portable_topology_bits(v.confidence.raw()),
            })
            .collect(),
        action_families_raw: b.action_families.iter().map(|v| v.raw()).collect(),
        location_bits: b
            .locations
            .iter()
            .map(|v| [portable_topology_bits(v.x), portable_topology_bits(v.y), portable_topology_bits(v.z)])
            .collect(),
        agent_ids_raw: b.agents.iter().map(|v| v.raw()).collect(),
        semantic_concept_ids_raw: b.semantic_refs.iter().map(|v| v.raw()).collect(),
        cluster_ids_raw: b.cluster_refs.iter().map(|v| v.raw()).collect(),
        affordance_bits_raw: b.affordances.raw(),
        mean_valence_bits: portable_topology_bits(b.emotions.mean_valence.raw()),
        mean_prediction_error_bits: portable_topology_bits(b.emotions.mean_prediction_error.raw()),
        emotion_observation_count: b.emotions.observation_count,
    }
}

fn portable_edge(e: &CognitiveEdge) -> PortableTopologyEdgeV1 {
    PortableTopologyEdgeV1 {
        id_raw: e.id.raw(),
        from_raw: e.from.raw(),
        to_raw: e.to.raw(),
        relation_raw: edge_relation_raw(e.relation),
        strength_bits: portable_topology_bits(e.strength.raw()),
        evidence_count: e.evidence_count,
        first_tick_raw: e.first_tick.raw(),
        last_tick_raw: e.last_tick.raw(),
        confidence_bits: portable_topology_bits(e.confidence.raw()),
    }
}

fn portable_simplex(s: &CognitiveSimplex) -> PortableTopologySimplexV1 {
    PortableTopologySimplexV1 {
        id_raw: s.id.raw(),
        concept_ids_raw: s.concept_ids.iter().map(|v| v.raw()).collect(),
        observation_count: s.observation_count,
        mean_valence_bits: portable_topology_bits(s.mean_valence.raw()),
        mean_prediction_error_bits: portable_topology_bits(s.mean_prediction_error.raw()),
        salience_bits: portable_topology_bits(s.salience.raw()),
        first_tick_raw: s.first_tick.raw(),
        last_tick_raw: s.last_tick.raw(),
    }
}

fn portable_gap(g: &UnresolvedGap) -> PortableTopologyGapV1 {
    PortableTopologyGapV1 {
        id_raw: g.id.raw(),
        source_concept_ids_raw: g.source_concepts.iter().map(|v| v.raw()).collect(),
        contradiction_raw: contradiction_raw(g.contradiction_type),
        prediction_error_bits: portable_topology_bits(g.prediction_error.raw()),
        curiosity_voltage_bits: portable_topology_bits(g.curiosity_voltage.raw()),
        salience_bits: portable_topology_bits(g.salience.raw()),
        first_tick_raw: g.first_tick.raw(),
        last_tick_raw: g.last_tick.raw(),
        confidence_bits: portable_topology_bits(g.confidence.raw()),
        status_raw: gap_status_raw(g.status),
    }
}

fn topological_map_from_portable(asset: &PortableTopologySidecarAssetV1) -> ContractResult<TopologicalMap> {
    let config = portable_topology_config(asset)?;
    let concepts = asset.concepts.iter().map(domain_concept).collect::<Result<Vec<_>, _>>()?;
    let edges = asset.edges.iter().map(domain_edge).collect::<Result<Vec<_>, _>>()?;
    let simplexes = asset.simplexes.iter().map(domain_simplex).collect::<Result<Vec<_>, _>>()?;
    let unresolved_gaps = asset.gaps.iter().map(domain_gap).collect::<Result<Vec<_>, _>>()?;
    ensure_unique_raw(concepts.iter().map(|v| v.id.raw()))?;
    ensure_unique_raw(edges.iter().map(|v| v.id.raw()))?;
    ensure_unique_raw(simplexes.iter().map(|v| v.id.raw()))?;
    ensure_unique_raw(unresolved_gaps.iter().map(|v| v.id.raw()))?;
    let map = TopologicalMap {
        config,
        concepts,
        edges,
        simplexes,
        unresolved_gaps,
        next_concept_id: asset.next_concept_id_raw,
        next_edge_id: asset.next_edge_id_raw,
        next_simplex_id: asset.next_simplex_id_raw,
        next_gap_id: asset.next_gap_id_raw,
    };
    map.validate_contract().map_err(|_| InvalidMemoryQuery)?;
    Ok(map)
}

fn domain_concept(v: &PortableTopologyConceptV1) -> ContractResult<ConceptCell> {
    let c = ConceptCell {
        id: ConceptCellId(v.id_raw),
        bindings: domain_bindings(&v.bindings)?,
        is_summary: v.is_summary,
        observation_count: v.observation_count,
        first_tick: Tick::new(v.first_tick_raw),
        last_tick: Tick::new(v.last_tick_raw),
        confidence: Confidence::new(portable_topology_float(v.confidence_bits)?)?,
        salience: NormalizedScalar::new(portable_topology_float(v.salience_bits)?)?,
    };
    c.validate_contract()?;
    Ok(c)
}

fn domain_bindings(v: &PortableTopologyBindingSetV1) -> ContractResult<ConceptBindings> {
    bail_if!(v.affordance_bits_raw & !0x03ff != 0, InvalidMemoryQuery);
    ensure_unique_raw(v.tracked_object_ids_raw.iter().copied())?;
    ensure_unique_raw(v.word_ids_raw.iter().copied().map(u64::from))?;
    ensure_unique_raw(v.agent_ids_raw.iter().copied())?;
    ensure_unique_raw(v.semantic_concept_ids_raw.iter().copied())?;
    ensure_unique_raw(v.cluster_ids_raw.iter().copied())?;
    let bindings = ConceptBindings {
        objects: v.tracked_object_ids_raw.iter().copied().map(TrackedObjectId).collect(),
        words: v.word_ids_raw.clone(),
        drives: v
            .drives
            .iter()
            .map(|d| {
                Ok(DriveBinding {
                    channel: drive_channel_from_raw(d.channel_raw)?,
                    value: portable_topology_float(d.value_bits)?,
                })
            })
            .collect::<Result<Vec<_>, ContractError>>()?,
        actions: v
            .actions
            .iter()
            .map(|a| {
                Ok(ActionObservationFact {
                    action_id: ActionId(a.action_id_raw),
                    kind: ActionKind::try_from_raw(a.action_kind_raw)?,
                    confidence: Confidence::new(portable_topology_float(a.confidence_bits)?)?,
                })
            })
            .collect::<Result<Vec<_>, ContractError>>()?,
        action_families: v
            .action_families_raw
            .iter()
            .copied()
            .map(CandidateActionFamily::try_from_raw)
            .collect::<Result<Vec<_>, _>>()?,
        emotions: EmotionValenceSummary {
            mean_valence: SignedValence::new(portable_topology_float(v.mean_valence_bits)?)?,
            mean_prediction_error: NormalizedScalar::new(portable_topology_float(v.mean_prediction_error_bits)?)?,
            observation_count: v.emotion_observation_count,
        },
        locations: v
            .location_bits
            .iter()
            .map(|b| {
                Ok(Vec3f::new(
                    portable_topology_float(b[0])?,
                    portable_topology_float(b[1])?,
                    portable_topology_float(b[2])?,
                ))
            })
            .collect::<Result<Vec<_>, ContractError>>()?,
        agents: v.agent_ids_raw.iter().copied().map(OrganismId).collect(),
        affordances: AffordanceBits(v.affordance_bits_raw),
        semantic_refs: v.semantic_concept_ids_raw.iter().copied().map(ConceptCellId).collect(),
        cluster_refs: v.cluster_ids_raw.iter().copied().map(GaussianClusterId).collect(),
    };
    bindings.validate_contract()?;
    Ok(bindings)
}

fn domain_edge(v: &PortableTopologyEdgeV1) -> ContractResult<CognitiveEdge> {
    let e = CognitiveEdge {
        id: CognitiveEdgeId(v.id_raw),
        from: ConceptCellId(v.from_raw),
        to: ConceptCellId(v.to_raw),
        relation: edge_relation_from_raw(v.relation_raw)?,
        strength: NormalizedScalar::new(portable_topology_float(v.strength_bits)?)?,
        evidence_count: v.evidence_count,
        first_tick: Tick::new(v.first_tick_raw),
        last_tick: Tick::new(v.last_tick_raw),
        confidence: Confidence::new(portable_topology_float(v.confidence_bits)?)?,
    };
    e.validate_contract()?;
    Ok(e)
}

fn domain_simplex(v: &PortableTopologySimplexV1) -> ContractResult<CognitiveSimplex> {
    ensure_unique_raw(v.concept_ids_raw.iter().copied())?;
    let s = CognitiveSimplex {
        id: CognitiveSimplexId(v.id_raw),
        concept_ids: v.concept_ids_raw.iter().copied().map(ConceptCellId).collect(),
        observation_count: v.observation_count,
        mean_valence: SignedValence::new(portable_topology_float(v.mean_valence_bits)?)?,
        mean_prediction_error: NormalizedScalar::new(portable_topology_float(v.mean_prediction_error_bits)?)?,
        salience: NormalizedScalar::new(portable_topology_float(v.salience_bits)?)?,
        first_tick: Tick::new(v.first_tick_raw),
        last_tick: Tick::new(v.last_tick_raw),
    };
    s.validate_contract()?;
    Ok(s)
}

fn domain_gap(v: &PortableTopologyGapV1) -> ContractResult<UnresolvedGap> {
    ensure_unique_raw(v.source_concept_ids_raw.iter().copied())?;
    let g = UnresolvedGap {
        id: UnresolvedGapId(v.id_raw),
        source_concepts: v.source_concept_ids_raw.iter().copied().map(ConceptCellId).collect(),
        contradiction_type: contradiction_from_raw(v.contradiction_raw)?,
        prediction_error: NormalizedScalar::new(portable_topology_float(v.prediction_error_bits)?)?,
        curiosity_voltage: NormalizedScalar::new(portable_topology_float(v.curiosity_voltage_bits)?)?,
        salience: NormalizedScalar::new(portable_topology_float(v.salience_bits)?)?,
        first_tick: Tick::new(v.first_tick_raw),
        last_tick: Tick::new(v.last_tick_raw),
        confidence: Confidence::new(portable_topology_float(v.confidence_bits)?)?,
        status: gap_status_from_raw(v.status_raw)?,
    };
    g.validate_contract()?;
    Ok(g)
}

fn portable_topology_config(asset: &PortableTopologySidecarAssetV1) -> ContractResult<TopologicalMapConfig> {
    let to_usize = |n: u32| usize::try_from(n).map_err(|_| InvalidMemoryQuery);
    let config = TopologicalMapConfig {
        max_concepts: to_usize(asset.max_concepts)?,
        max_edges: to_usize(asset.max_edges)?,
        max_simplexes: to_usize(asset.max_simplexes)?,
        max_unresolved_gaps: to_usize(asset.max_unresolved_gaps)?,
        edge_decay_per_tick: NormalizedScalar::new(portable_topology_float(asset.edge_decay_bits)?)?,
    };
    config.validate_contract().map_err(|_| InvalidMemoryQuery)?;
    Ok(config)
}

fn ensure_unique_raw(values: impl IntoIterator<Item = u64>) -> ContractResult<()> {
    let mut seen = BTreeSet::new();
    reject_if(!values.into_iter().all(|v| seen.insert(v)), InvalidMemoryQuery)
}

fn portable_topology_float(bits: u32) -> ContractResult<f32> {
    let value = f32::from_bits(bits);
    bail_if!(!value.is_finite() || bits == (-0.0_f32).to_bits(), InvalidMemoryQuery);
    Ok(value)
}

fn portable_topology_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

fn rejected_topology_receipt(
    organism_id: OrganismId,
    sequence: ExperienceSequenceId,
    counts: TopologyCounts,
    next_ids: TopologyIdCounters,
    digest: [u64; 4],
    degradation: TopologyDegradationKind,
    replay_rejected: bool,
) -> TopologyObservationReceipt {
    TopologyObservationReceipt {
        organism_id_raw: organism_id.raw(),
        sealed_sequence_id: sequence,
        update: None,
        degradations: vec![degradation],
        before_counts: counts,
        after_counts: counts,
        before_next_ids: next_ids,
        after_next_ids: next_ids,
        before_digest: digest,
        after_digest: digest,
        rejected_invalid: !replay_rejected,
        replay_rejected,
    }
}

fn clear_identity_specific_bindings(b: &mut ConceptBindings) {
    b.objects.clear();
    b.words.clear();
    b.locations.clear();
    b.agents.clear();
    b.semantic_refs.clear();
    b.cluster_refs.clear();
}

fn push_degradation(degradations: &mut Vec<TopologyDegradationKind>, degradation: TopologyDegradationKind) {
    if !degradations.contains(&degradation) {
        degradations.push(degradation);
    }
}

fn q16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
}

fn write_u64_iter(b: &mut CanonicalDigestBuilder, len: usize, iter: impl Iterator<Item = u64>) {
    b.write_sequence_len(len);
    for v in iter {
        b.write_u64(v);
    }
}

fn encode_concept(b: &mut CanonicalDigestBuilder, c: &ConceptCell) -> ContractResult<()> {
    b.write_u64(c.id.raw());
    b.write_bool(c.is_summary);
    b.write_u32(c.observation_count);
    b.write_u64s(&[c.first_tick.raw(), c.last_tick.raw()]);
    b.write_f32s(&[c.confidence.raw(), c.salience.raw()])?;
    encode_bindings(b, &c.bindings)
}

fn encode_bindings(b: &mut CanonicalDigestBuilder, bindings: &ConceptBindings) -> ContractResult<()> {
    write_u64_iter(b, bindings.objects.len(), bindings.objects.iter().map(|v| v.raw()));
    b.write_u32_seq(&bindings.words);
    b.try_write_seq(&bindings.drives, |b, v| {
        b.write_u8(v.channel as u8);
        b.write_f32(v.value)
    })?;
    b.try_write_seq(&bindings.actions, |b, v| {
        b.write_u32(v.action_id.raw());
        b.write_u8(v.kind as u8);
        b.write_f32(v.confidence.raw())
    })?;
    b.write_seq(&bindings.action_families, |b, v| b.write_u8(v.raw()));
    b.write_f32s(&[bindings.emotions.mean_valence.raw(), bindings.emotions.mean_prediction_error.raw()])?;
    b.write_u32(bindings.emotions.observation_count);
    b.try_write_seq(&bindings.locations, |b, v| b.write_f32s(&[v.x, v.y, v.z]))?;
    write_u64_iter(b, bindings.agents.len(), bindings.agents.iter().map(|v| v.raw()));
    b.write_u32(bindings.affordances.raw());
    write_u64_iter(b, bindings.semantic_refs.len(), bindings.semantic_refs.iter().map(|v| v.raw()));
    write_u64_iter(b, bindings.cluster_refs.len(), bindings.cluster_refs.iter().map(|v| v.raw()));
    Ok(())
}

fn encode_edge(b: &mut CanonicalDigestBuilder, e: &CognitiveEdge) -> ContractResult<()> {
    b.write_u64s(&[e.id.raw(), e.from.raw(), e.to.raw()]);
    b.write_u8(e.relation as u8);
    b.write_f32(e.strength.raw())?;
    b.write_u32(e.evidence_count);
    b.write_u64s(&[e.first_tick.raw(), e.last_tick.raw()]);
    b.write_f32(e.confidence.raw())
}

fn encode_simplex(b: &mut CanonicalDigestBuilder, s: &CognitiveSimplex) -> ContractResult<()> {
    b.write_u64(s.id.raw());
    write_u64_iter(b, s.concept_ids.len(), s.concept_ids.iter().map(|v| v.raw()));
    b.write_u32(s.observation_count);
    b.write_f32s(&[s.mean_valence.raw(), s.mean_prediction_error.raw(), s.salience.raw()])?;
    b.write_u64s(&[s.first_tick.raw(), s.last_tick.raw()]);
    Ok(())
}

fn encode_gap(b: &mut CanonicalDigestBuilder, g: &UnresolvedGap) -> ContractResult<()> {
    b.write_u64(g.id.raw());
    write_u64_iter(b, g.source_concepts.len(), g.source_concepts.iter().map(|v| v.raw()));
    b.write_u8(g.contradiction_type as u8);
    b.write_f32s(&[g.prediction_error.raw(), g.curiosity_voltage.raw(), g.salience.raw()])?;
    b.write_u64s(&[g.first_tick.raw(), g.last_tick.raw()]);
    b.write_f32(g.confidence.raw())?;
    b.write_u8(g.status as u8);
    Ok(())
}

fn primary_signature(patch: &ExperiencePatch) -> ConceptSignature {
    patch
        .decision()
        .episodic_key()
        .and_then(|k| k.query().tracked_object_id())
        .map(ConceptSignature::TrackedObject)
        .or_else(|| first_heard_word(patch).map(ConceptSignature::Word))
        .unwrap_or_else(|| ConceptSignature::Sequence(patch.header().sequence_id.raw()))
}

fn first_heard_word(patch: &ExperiencePatch) -> Option<u32> {
    let s = patch.pre_action().sensory();
    s.context_streams
        .vocal_tokens
        .iter()
        .chain(&s.language_context.heard_tokens)
        .flatten()
        .map(|t| t.token_id)
        .find(|&id| id != 0)
}

fn bindings_from_patch(patch: &ExperiencePatch) -> ContractResult<TopologyObservationBindings> {
    let (mut primary_bindings, mut action_bindings) = (ConceptBindings::default(), ConceptBindings::default());
    let (pre, decision, outcome) = (patch.pre_action(), patch.decision(), patch.outcome());
    let action = ActionObservationFact {
        action_id: decision.selected_action.action_id,
        kind: decision.selected_action.kind,
        confidence: decision.selected_action.confidence,
    };
    let action_family = decision.episodic_key().map_or_else(
        || CandidateActionFamily::baseline_for_kind(decision.selected_action.kind),
        |k| k.query().action_family(),
    );
    for b in [&mut primary_bindings, &mut action_bindings] {
        b.actions.push(action);
        b.action_families.push(action_family);
        b.emotions.record(outcome.experienced_valence(), outcome.prediction_error)?;
    }
    if let Some(tracked) = decision.episodic_key().and_then(|k| k.query().tracked_object_id()) {
        push_unique(&mut primary_bindings.objects, tracked);
    }
    push_unique(&mut primary_bindings.locations, pre.body().pose.translation);
    let sensory = pre.sensory();
    primary_bindings.affordances = sensory.channels.nearby_affordances;
    primary_bindings.drives = drive_bindings(pre.homeostasis().drives);
    for token in sensory.context_streams.vocal_tokens.iter().chain(&sensory.language_context.heard_tokens).flatten() {
        push_unique(&mut primary_bindings.words, token.token_id);
        if let Some(speaker) = token.speaker_id {
            push_unique(&mut primary_bindings.agents, speaker);
        }
    }
    if let Some(token) = sensory.language_context.vocalized_token {
        push_unique(&mut primary_bindings.words, token.token_id);
    }
    for social in sensory.social_context.nearest_agents.iter().flatten() {
        push_unique(&mut primary_bindings.agents, social.agent_id);
    }
    if let Some(semantic) = &sensory.semantic_context {
        for entry in &semantic.salience {
            push_unique(&mut primary_bindings.semantic_refs, entry.concept_id);
        }
    }
    if let Some(gaussian) = &sensory.gaussian_context {
        for entry in &gaussian.clusters {
            push_unique(&mut primary_bindings.cluster_refs, entry.cluster_id);
        }
    }
    primary_bindings.validate_contract()?;
    action_bindings.validate_contract()?;
    Ok(TopologyObservationBindings { primary_bindings, action_bindings })
}

fn drive_bindings(d: DriveSnapshot) -> Vec<DriveBinding> {
    [
        (DriveChannel::Hunger, d.hunger),
        (DriveChannel::Fatigue, d.fatigue),
        (DriveChannel::Fear, d.fear),
        (DriveChannel::Pain, d.pain),
        (DriveChannel::Loneliness, d.loneliness),
        (DriveChannel::Curiosity, d.curiosity),
        (DriveChannel::BrainAtp, d.brain_atp),
        (DriveChannel::TemperatureStress, d.temperature_stress),
        (DriveChannel::ReproductiveDrive, d.reproductive_drive),
        (DriveChannel::Extension0, d.extension[0]),
        (DriveChannel::Extension1, d.extension[1]),
    ]
    .into_iter()
    .map(|(channel, value)| DriveBinding { channel, value })
    .collect()
}

fn patch_salience(patch: &ExperiencePatch) -> ContractResult<NormalizedScalar> {
    let (pre, outcome) = (patch.pre_action(), patch.outcome());
    let drive = pre.homeostasis().drives.curiosity.max(pre.homeostasis().drives.fear);
    let sensory = pre.sensory().channels.novelty_signal.raw().max(pre.sensory().channels.pain_signal.raw());
    let out = outcome.prediction_error.raw().max(outcome.experienced_valence().raw().abs());
    NormalizedScalar::new(drive.max(sensory).max(out))
}

fn concept_matches_signature(concept: &ConceptCell, signature: &ConceptSignature) -> bool {
    match signature {
        ConceptSignature::TrackedObject(id) => !concept.is_summary && concept.bindings.objects.contains(id),
        ConceptSignature::Action { family, action_id } => {
            concept.bindings.objects.is_empty()
                && !concept.is_summary
                && concept.bindings.actions.iter().any(|a| a.action_id == *action_id)
                && concept.bindings.action_families.contains(family)
        }
        ConceptSignature::Word(id) => concept.bindings.words.contains(id),
        ConceptSignature::Sequence(seq) => concept.id.raw() == *seq && concept.observation_count > 0,
    }
}

trait TopologyBindingKey {
    fn topology_binding_key(self) -> u128;
}

impl TopologyBindingKey for u32 {
    fn topology_binding_key(self) -> u128 {
        u128::from(self)
    }
}

macro_rules! impl_raw_binding_key {
    ($($ty:ty),+ $(,)?) => {
        $(impl TopologyBindingKey for $ty {
            fn topology_binding_key(self) -> u128 { u128::from(self.raw()) }
        })+
    };
}
impl_raw_binding_key!(TrackedObjectId, OrganismId, ConceptCellId, GaussianClusterId, CandidateActionFamily);

fn append_unique_bounded<T: Copy + PartialEq + TopologyBindingKey>(
    target: &mut Vec<T>,
    values: impl Iterator<Item = T>,
) -> bool {
    let before = target.len();
    for v in values {
        if !target.contains(&v) {
            target.push(v);
        }
    }
    target.sort_by_key(|v| v.topology_binding_key());
    target.dedup();
    let truncated = target.len() > MAX_BINDING_REFS;
    target.truncate(MAX_BINDING_REFS);
    truncated || before > MAX_BINDING_REFS
}

fn merge_drive_bindings(
    target: &mut Vec<DriveBinding>,
    values: impl Iterator<Item = DriveBinding>,
) -> ContractResult<bool> {
    for v in values {
        v.validate_contract()?;
        if let Some(existing) = target.iter_mut().find(|e| e.channel == v.channel) {
            existing.value = v.value;
        } else {
            target.push(v);
        }
    }
    target.sort_by_key(|v| v.channel as u8);
    let truncated = target.len() > MAX_BINDING_REFS;
    target.truncate(MAX_BINDING_REFS);
    Ok(truncated)
}

fn merge_action_observations(
    target: &mut Vec<ActionObservationFact>,
    values: impl Iterator<Item = ActionObservationFact>,
) -> ContractResult<bool> {
    for v in values {
        v.validate_contract()?;
        if let Some(existing) = target.iter_mut().find(|e| e.action_id == v.action_id && e.kind == v.kind) {
            existing.confidence = Confidence::new(existing.confidence.raw().max(v.confidence.raw()))?;
        } else {
            target.push(v);
        }
    }
    target.sort_by_key(|v| (v.action_id.raw(), v.kind as u8));
    let truncated = target.len() > MAX_BINDING_REFS;
    target.truncate(MAX_BINDING_REFS);
    Ok(truncated)
}

fn merge_location_samples(
    target: &mut Vec<Vec3f>,
    values: impl Iterator<Item = Vec3f>,
    tick: Tick,
) -> ContractResult<bool> {
    let mut truncated = false;
    for v in values {
        v.validate()?;
        if target.contains(&v) {
            continue;
        }
        if target.len() < MAX_BINDING_REFS {
            target.push(v);
        } else {
            target[(tick.raw() as usize) % MAX_BINDING_REFS] = v;
            truncated = true;
        }
    }
    target.sort_by_key(|v| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits()));
    target.dedup();
    Ok(truncated)
}

fn push_unique<T: Copy + PartialEq>(target: &mut Vec<T>, value: T) {
    if !target.contains(&value) && target.len() < MAX_BINDING_REFS {
        target.push(value);
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    fn reference_lifecycle(sidecar: &mut TopologySidecar, tick: Tick) -> ContractResult<()> {
        let mut candidate = sidecar.clone();
        candidate.decay_active_state(1)?;
        if let Some((source_id, salience)) = candidate.map.lifecycle_split_candidate() {
            let _ = candidate.split_concept(source_id, tick, salience);
        }
        if let Some((survivor_id, absorbed_id)) = candidate.map.lifecycle_merge_candidate() {
            let _ = candidate.merge_concepts(survivor_id, absorbed_id, tick);
        }
        candidate.validate_contract()?;
        *sidecar = candidate;
        Ok(())
    }
    fn mature_sidecar(owner: u64, size: usize) -> TopologySidecar {
        let mut sidecar = TopologySidecar::new(OrganismId(owner), TopologicalMapConfig::default()).unwrap();
        for raw in 1..=size as u64 {
            let id = ConceptCellId(raw);
            let mut concept = ConceptCell::new(
                id,
                ConceptBindings { objects: vec![TrackedObjectId(raw)], ..ConceptBindings::default() },
            )
            .unwrap();
            concept.observation_count = 4;
            concept.confidence = Confidence(0.9);
            concept.salience = NormalizedScalar(0.8);
            concept.first_tick = Tick(10);
            concept.last_tick = Tick(20);
            sidecar.map.concepts.push(concept);
            sidecar.map.simplexes.push(
                CognitiveSimplex::new(
                    CognitiveSimplexId(raw),
                    vec![id],
                    SignedValence(0.2),
                    NormalizedScalar(0.1),
                    NormalizedScalar(0.8),
                    Tick(20),
                )
                .unwrap(),
            );
            if raw > 1 {
                sidecar.map.edges.push(
                    CognitiveEdge::with_id(
                        CognitiveEdgeId(raw - 1),
                        ConceptCellId(raw - 1),
                        id,
                        EdgeRelationKind::CoOccurs,
                        NormalizedScalar(0.8),
                        Tick(20),
                    )
                    .unwrap(),
                );
            }
            if raw <= 64 {
                sidecar.map.unresolved_gaps.push(
                    UnresolvedGap::new(
                        UnresolvedGapId(raw),
                        vec![id],
                        ContradictionType::PredictionError,
                        NormalizedScalar(0.8),
                        NormalizedScalar(0.8),
                        NormalizedScalar(0.8),
                        Tick(20),
                    )
                    .unwrap(),
                );
            }
        }
        sidecar.map.next_concept_id = size as u64 + 1;
        sidecar.map.next_edge_id = size.max(1) as u64;
        sidecar.map.next_simplex_id = size as u64 + 1;
        sidecar.map.next_gap_id = size.min(64) as u64 + 1;
        sidecar.last_observed_sequence_id = Some(ExperienceSequenceId(7));
        sidecar.last_observed_key_digest = Some([1, 2, 3, 4]);
        sidecar.diagnostics.observations = 7;
        sidecar.refresh_diagnostics_after_map_mutation().unwrap();
        sidecar.validate_contract().unwrap();
        sidecar
    }
    fn prepare_split(sidecar: &mut TopologySidecar, source: usize, action: usize) {
        sidecar.map.concepts[source].bindings.emotions.mean_prediction_error = NormalizedScalar(0.8);
        sidecar.map.concepts[action].observation_count = 1;
        sidecar.map.concepts[action].bindings.actions = vec![ActionObservationFact {
            action_id: ActionId(200),
            kind: ActionKind::Idle,
            confidence: Confidence(0.8),
        }];
        sidecar.map.concepts[action].bindings.action_families = vec![CandidateActionFamily::Idle];
        let gap = &mut sidecar.map.unresolved_gaps[source];
        gap.source_concepts = vec![sidecar.map.concepts[source].id, sidecar.map.concepts[action].id];
        gap.first_tick = Tick(10);
        sidecar.refresh_diagnostics_after_map_mutation().unwrap();
    }
    fn prepare_merge(sidecar: &mut TopologySidecar) {
        let survivor = sidecar.map.concepts[0].id;
        sidecar.map.concepts[1].bindings.objects = sidecar.map.concepts[0].bindings.objects.clone();
        sidecar.map.concepts[1].bindings.semantic_refs = vec![survivor];
        for gap in &mut sidecar.map.unresolved_gaps {
            gap.status = GapResolutionStatus::Resolved;
        }
        sidecar.map.simplexes[0].concept_ids = vec![survivor, sidecar.map.concepts[1].id];
        sidecar.map.unresolved_gaps[0].source_concepts = vec![survivor, sidecar.map.concepts[1].id];
        sidecar.refresh_diagnostics_after_map_mutation().unwrap();
    }
    fn compare_tick(sidecar: &mut TopologySidecar, tick: Tick) {
        let mut reference = sidecar.clone();
        assert_eq!(sidecar.advance_lifecycle(tick), reference_lifecycle(&mut reference, tick));
        assert_eq!(sidecar, &reference);
        sidecar.validate_contract().unwrap();
        let portable = sidecar.export_portable().unwrap();
        assert_eq!(portable, reference.export_portable().unwrap());
        assert_eq!(TopologySidecar::restore_portable(portable).unwrap(), *sidecar);
    }

    #[test]
    fn lifecycle_matches_reference_for_split_merge_pruning_and_capacity() {
        let mut split = mature_sidecar(1, 2);
        prepare_split(&mut split, 0, 1);
        compare_tick(&mut split, Tick(30));
        assert_eq!((split.map.concepts.len(), split.map.next_concept_id), (3, 4));
        let mut saturated = mature_sidecar(1, 2);
        prepare_split(&mut saturated, 0, 1);
        saturated.map.config.max_concepts = 2;
        saturated.refresh_diagnostics_after_map_mutation().unwrap();
        compare_tick(&mut saturated, Tick(30));
        assert_eq!(saturated.map.concepts.len(), 2);
        let mut failed_split = mature_sidecar(1, 2);
        prepare_split(&mut failed_split, 0, 1);
        failed_split.map.next_concept_id = u64::MAX;
        failed_split.refresh_diagnostics_after_map_mutation().unwrap();
        compare_tick(&mut failed_split, Tick(30));
        assert_eq!((failed_split.map.concepts.len(), failed_split.map.next_concept_id), (2, u64::MAX));
        let mut merged = mature_sidecar(1, 3);
        prepare_merge(&mut merged);
        compare_tick(&mut merged, Tick(30));
        assert_eq!(merged.map.concepts.len(), 2);
        assert!(merged.map.edges.iter().all(|e| e.from != e.to));
        assert_eq!(merged.map.simplexes[0].concept_ids, vec![ConceptCellId(1)]);
        assert_eq!(merged.map.unresolved_gaps[0].source_concepts, vec![ConceptCellId(1)]);
        let mut failed_merge = mature_sidecar(1, 3);
        prepare_merge(&mut failed_merge);
        compare_tick(&mut failed_merge, Tick(9));
        assert_eq!(failed_merge.map.concepts.len(), 3);
        let mut both = mature_sidecar(1, 4);
        prepare_merge(&mut both);
        prepare_split(&mut both, 2, 3);
        both.map.unresolved_gaps[2].status = GapResolutionStatus::Open;
        both.refresh_diagnostics_after_map_mutation().unwrap();
        compare_tick(&mut both, Tick(30));
        assert_eq!((both.map.concepts.len(), both.map.next_concept_id), (4, 6));
    }
}
