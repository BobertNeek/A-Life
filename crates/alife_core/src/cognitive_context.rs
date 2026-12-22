//! Bounded cognitive context assembled before a decision.

use serde::{Deserialize, Serialize};

use crate::predictive::SuccessorPrediction;
use crate::{
    AttentionFrame, CandidateFeatureDigest, CanonicalDigestBuilder, ConceptCellId, ExperienceSequenceId,
    HysteresisState, MemoryId, NormalizedScalar, OrganismId, PerceptionBaseDigest, SalienceComponents,
    ScaffoldContractError, SemanticStateVector, SignedValence, StableFocusIdentity, Tick, TrackedObjectId,
    UnresolvedGapId, Validate, MAX_ACTION_CANDIDATES, MAX_FOCAL_TARGETS, MAX_PERIPHERAL_SUMMARIES,
    MAX_SEMANTIC_STATE_VALUES,
};

pub const COGNITIVE_CONTEXT_SCHEMA_VERSION: u16 = 2;
pub const MAX_CONTEXT_MEMORY_EXPECTANCIES: usize = 32;
pub const MAX_ACTIVE_CONCEPTS: usize = 32;
pub const MAX_ACTIVE_GAPS: usize = 32;
pub const MAX_PREDICTION_ERROR_FEATURES: usize = MAX_SEMANTIC_STATE_VALUES;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitivePeripheralView {
    pub summaries: Vec<crate::PeripheralSummary>,
}

impl Validate for CognitivePeripheralView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.summaries.len() > MAX_PERIPHERAL_SUMMARIES {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for summary in &self.summaries {
            summary.validate_contract()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitiveFocalView {
    pub identities: Vec<StableFocusIdentity>,
    pub salience: Vec<SalienceComponents>,
    pub hysteresis: HysteresisState,
}

impl Validate for CognitiveFocalView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.identities.len() > MAX_FOCAL_TARGETS || self.salience.len() > MAX_FOCAL_TARGETS {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for identity in &self.identities {
            validate_focus_identity(*identity)?;
        }
        if self.identities.iter().enumerate().any(|(index, identity)| self.identities[..index].contains(identity)) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for salience in &self.salience {
            salience.validate_contract()?;
        }
        self.hysteresis.validate_contract()?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveInteroceptiveView {
    pub hunger: NormalizedScalar,
    pub fatigue: NormalizedScalar,
    pub pain: NormalizedScalar,
    pub temperature_stress: NormalizedScalar,
    pub sleep_pressure: NormalizedScalar,
    pub energy: NormalizedScalar,
}

impl Default for CognitiveInteroceptiveView {
    fn default() -> Self {
        Self {
            hunger: NormalizedScalar(0.0),
            fatigue: NormalizedScalar(0.0),
            pain: NormalizedScalar(0.0),
            temperature_stress: NormalizedScalar(0.0),
            sleep_pressure: NormalizedScalar(0.0),
            energy: NormalizedScalar(1.0),
        }
    }
}

impl Validate for CognitiveInteroceptiveView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        for value in [self.hunger, self.fatigue, self.pain, self.temperature_stress, self.sleep_pressure, self.energy] {
            NormalizedScalar::new(value.raw())?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveMemoryExpectancy {
    pub memory_id: MemoryId,
    pub expected_valence: SignedValence,
    pub confidence: NormalizedScalar,
}

impl Validate for CognitiveMemoryExpectancy {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.memory_id.validate()?;
        SignedValence::new(self.expected_valence.raw())?;
        NormalizedScalar::new(self.confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitiveMemoryView {
    pub expectancies: Vec<CognitiveMemoryExpectancy>,
}

impl Validate for CognitiveMemoryView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.expectancies.len() > MAX_CONTEXT_MEMORY_EXPECTANCIES {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for expectancy in &self.expectancies {
            expectancy.validate_contract()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveConceptActivation {
    pub concept_id: ConceptCellId,
    pub activation: NormalizedScalar,
    pub utility: NormalizedScalar,
}

impl Validate for CognitiveConceptActivation {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.concept_id.validate()?;
        NormalizedScalar::new(self.activation.raw())?;
        NormalizedScalar::new(self.utility.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitiveConceptView {
    pub active_concepts: Vec<CognitiveConceptActivation>,
    pub topology_digest: [u64; 4],
}

impl Validate for CognitiveConceptView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.active_concepts.len() > MAX_ACTIVE_CONCEPTS {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for concept in &self.active_concepts {
            concept.validate_contract()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveGapActivation {
    pub gap_id: UnresolvedGapId,
    pub voltage: NormalizedScalar,
    pub uncertainty: NormalizedScalar,
}

impl Validate for CognitiveGapActivation {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.gap_id.validate()?;
        NormalizedScalar::new(self.voltage.raw())?;
        NormalizedScalar::new(self.uncertainty.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveGapView {
    pub active_gaps: Vec<CognitiveGapActivation>,
    pub gap_voltage: NormalizedScalar,
}

impl Default for CognitiveGapView {
    fn default() -> Self {
        Self { active_gaps: Vec::new(), gap_voltage: NormalizedScalar(0.0) }
    }
}

impl Validate for CognitiveGapView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.active_gaps.len() > MAX_ACTIVE_GAPS {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        NormalizedScalar::new(self.gap_voltage.raw())?;
        for gap in &self.active_gaps {
            gap.validate_contract()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitivePredictionView {
    pub source_digest: [u64; 4],
    pub semantic_state_abi: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_state: Option<SemanticStateVector>,
    pub prediction_error: Vec<NormalizedScalar>,
    pub motor_condition_magnitude: NormalizedScalar,
    pub category_coverage: Option<crate::predictive::PredictionCategoryCoverage>,
}

impl Default for CognitivePredictionView {
    fn default() -> Self {
        Self {
            source_digest: [0; 4],
            semantic_state_abi: 0,
            source_state: None,
            prediction_error: Vec::new(),
            motor_condition_magnitude: NormalizedScalar(0.0),
            category_coverage: None,
        }
    }
}

impl Validate for CognitivePredictionView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.prediction_error.len() > MAX_PREDICTION_ERROR_FEATURES {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        match (&self.source_state, self.semantic_state_abi) {
            (None, 0) if self.prediction_error.is_empty() && self.source_digest == [0; 4] => {}
            (Some(state), abi) => {
                state.validate_contract()?;
                if abi != state.abi_version || self.source_digest == [0; 4] {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
            _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
        }
        NormalizedScalar::new(self.motor_condition_magnitude.raw())?;
        match (&self.source_state, self.category_coverage) {
            (None, None) => {}
            (Some(_), Some(coverage)) => coverage.validate_contract()?,
            _ => return Err(ScaffoldContractError::InvalidDecisionEvidence),
        }
        for value in &self.prediction_error {
            NormalizedScalar::new(value.raw())?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CognitiveBudgetView {
    pub peripheral_capacity: u16,
    pub focal_capacity: u8,
    pub work_limit: u64,
    pub work_used: u64,
}

impl Default for CognitiveBudgetView {
    fn default() -> Self {
        Self {
            peripheral_capacity: MAX_PERIPHERAL_SUMMARIES as u16,
            focal_capacity: MAX_FOCAL_TARGETS as u8,
            work_limit: 0,
            work_used: 0,
        }
    }
}

impl Validate for CognitiveBudgetView {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if usize::from(self.peripheral_capacity) > MAX_PERIPHERAL_SUMMARIES
            || usize::from(self.focal_capacity) > MAX_FOCAL_TARGETS
            || self.work_used > self.work_limit
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveObjectEvidence {
    pub tracked_object_id: TrackedObjectId,
    pub concept_match: NormalizedScalar,
    pub gap_match: NormalizedScalar,
    pub prior_residual: NormalizedScalar,
}

impl Validate for CognitiveObjectEvidence {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.tracked_object_id.validate()?;
        for value in [self.concept_match, self.gap_match, self.prior_residual] {
            NormalizedScalar::new(value.raw())?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveCandidateInput {
    pub candidate_index: u16,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub tracked_object_id: Option<TrackedObjectId>,
    pub prediction: SuccessorPrediction,
    pub forecast_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<CognitiveContinuationV1>,
    pub concept_match: NormalizedScalar,
    pub gap_match: NormalizedScalar,
    pub prior_residual: NormalizedScalar,
}

/// A distinct second motor proposal using the first action's predicted
/// successor as input. The second candidate came from the same grounded
/// frame. This is a hypothesis, not a promise of future action legality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CognitiveContinuationV1 {
    pub candidate_index: u16,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub prediction: SuccessorPrediction,
    pub uncertainty: NormalizedScalar,
}

impl CognitiveCandidateInput {
    /// The trained readout has thirteen addressed position, velocity and
    /// drive inputs. Extra targets participate in prediction error, learning,
    /// and the continuation summary. They must never displace the five
    /// context fields or be confused with the trained input coordinates.
    pub fn decoder_values(&self, forecast_enabled: bool) -> Result<[f32; 18], ScaffoldContractError> {
        let forecast = &self.prediction.predicted_successor;
        if forecast.len() != self.prediction.source_state.len()
            || forecast.is_empty()
            || forecast.len() > MAX_SEMANTIC_STATE_VALUES
            || forecast.iter().any(|x| !(0.0..=1.0).contains(x))
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let mut values = [0.0; 18];
        if forecast_enabled {
            let count = forecast.len().min(13);
            values[..count].copy_from_slice(&forecast[..count]);
        }
        values[13] = self.concept_match.raw();
        values[14] = self.gap_match.raw();
        values[15] = self.prior_residual.raw();
        if forecast_enabled && self.forecast_available {
            values[16] = 1.;
            if let Some(next) = self.continuation.as_ref() {
                let prediction = &next.prediction;
                if prediction.predicted_successor.len() != forecast.len() || prediction.source_state.values != *forecast
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
                let change = prediction
                    .predicted_successor
                    .iter()
                    .zip(forecast)
                    .map(|(next, previous)| (next - previous).abs())
                    .sum::<f32>()
                    / forecast.len() as f32;
                values[17] = change * (1. - next.uncertainty.raw());
            }
        }
        Ok(values)
    }
}

impl Validate for CognitiveCandidateInput {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if usize::from(self.candidate_index) >= MAX_ACTION_CANDIDATES {
            return Err(ScaffoldContractError::InvalidActionCandidate);
        }
        if let Some(tracked_object_id) = self.tracked_object_id {
            tracked_object_id.validate()?;
        }
        for value in [self.concept_match, self.gap_match, self.prior_residual] {
            NormalizedScalar::new(value.raw())?;
        }
        self.prediction.source_state.validate_contract()?;
        if self.prediction.source_digest == [0; 4]
            || self.prediction.source_state.abi_version != self.prediction.semantic_state_abi
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        if let Some(next) = &self.continuation {
            next.prediction.source_state.validate_contract()?;
            next.prediction.motor_condition.validate_contract()?;
            next.prediction.category_coverage.validate_contract()?;
            NormalizedScalar::new(next.uncertainty.raw())?;
            if !self.forecast_available
                || next.candidate_index == self.candidate_index
                || next.prediction.source_state.values != self.prediction.predicted_successor
                || next.prediction.source_digest != next.prediction.source_state.canonical_digest()?
                || next.prediction.predicted_successor.len() != next.prediction.source_state.len()
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            for value in &next.prediction.predicted_successor {
                NormalizedScalar::new(*value)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveProjectionFrame {
    pub schema_version: u16,
    pub base_frame_digest: PerceptionBaseDigest,
    pub candidates: Vec<CognitiveCandidateInput>,
    pub objects: Vec<CognitiveObjectEvidence>,
}

impl CognitiveProjectionFrame {
    pub const SCHEMA_VERSION: u16 = 1;
}

impl Validate for CognitiveProjectionFrame {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != Self::SCHEMA_VERSION
            || self.base_frame_digest.0 == [0; 4]
            || self.candidates.len() > MAX_ACTION_CANDIDATES
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for (index, candidate) in self.candidates.iter().enumerate() {
            candidate.validate_contract()?;
            if usize::from(candidate.candidate_index) != index {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            if let Some(next) = &candidate.continuation {
                let observed = self
                    .candidates
                    .get(usize::from(next.candidate_index))
                    .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
                if observed.candidate_feature_digest != next.candidate_feature_digest
                    || observed.prediction.motor_condition != next.prediction.motor_condition
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence);
                }
            }
        }
        if self.objects.len() > MAX_PERIPHERAL_SUMMARIES
            || self.objects.windows(2).any(|pair| pair[0].tracked_object_id >= pair[1].tracked_object_id)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        for object in &self.objects {
            object.validate_contract()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveContextFrame {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub world_tick: Tick,
    pub attention: AttentionFrame,
    pub peripheral: CognitivePeripheralView,
    pub focal: CognitiveFocalView,
    pub interoceptive: CognitiveInteroceptiveView,
    pub memory: CognitiveMemoryView,
    pub concept: CognitiveConceptView,
    pub gap: CognitiveGapView,
    pub prediction: CognitivePredictionView,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cognitive_projection: Option<CognitiveProjectionFrame>,
    pub budget: CognitiveBudgetView,
}

impl CognitiveContextFrame {
    pub fn empty(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
    ) -> Result<Self, ScaffoldContractError> {
        let attention = AttentionFrame::empty(organism_id, sequence_id, world_tick)?;
        let frame = Self {
            schema_version: COGNITIVE_CONTEXT_SCHEMA_VERSION,
            organism_id,
            sequence_id,
            world_tick,
            attention,
            peripheral: CognitivePeripheralView::default(),
            focal: CognitiveFocalView::default(),
            interoceptive: CognitiveInteroceptiveView::default(),
            memory: CognitiveMemoryView::default(),
            concept: CognitiveConceptView::default(),
            gap: CognitiveGapView::default(),
            prediction: CognitivePredictionView::default(),
            cognitive_projection: None,
            budget: CognitiveBudgetView::default(),
        };
        frame.validate_contract()?;
        Ok(frame)
    }
    pub fn apply_topology_context(
        &mut self,
        contribution: &crate::topology::TopologyContextContribution,
    ) -> Result<(), ScaffoldContractError> {
        contribution.validate_contract()?;
        self.concept = CognitiveConceptView {
            active_concepts: contribution.active_concepts.clone(),
            topology_digest: contribution.topology_digest,
        };
        self.gap =
            CognitiveGapView { active_gaps: contribution.active_gaps.clone(), gap_voltage: contribution.gap_voltage };
        self.validate_contract()
    }
    pub fn canonical_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        self.validate_contract()?;
        self.canonical_digest_validated()
    }

    /// Computes the exact canonical digest of an already-validated
    /// `CognitiveContextFrame` without re-validating all nested candidate projections.
    pub fn canonical_digest_validated(&self) -> Result<[u64; 4], ScaffoldContractError> {
        #[cfg(debug_assertions)]
        self.validate_contract()?;
        let mut builder = CanonicalDigestBuilder::new(b"ALIFE-V11-COGNITIVE-CONTEXT");
        builder.write_u16(self.schema_version);
        builder.write_u64(self.organism_id.raw());
        builder.write_u64(self.sequence_id.raw());
        builder.write_u64(self.world_tick.raw());
        for word in self.attention.canonical_digest()? {
            builder.write_u64(word);
        }
        builder.write_sequence_len(self.peripheral.summaries.len());
        for summary in &self.peripheral.summaries {
            let summary_digest = {
                let mut nested = CanonicalDigestBuilder::new(b"ALIFE-V11-PERIPHERAL-SUMMARY");
                nested.write_u8(summary.identity.kind_tag());
                nested.write_u64(summary.identity.raw());
                nested.write_f32(summary.confidence.raw())?;
                for value in [
                    summary.salience.peripheral_intensity,
                    summary.salience.drive,
                    summary.salience.memory_expectancy,
                    summary.salience.concept,
                    summary.salience.novelty,
                    summary.salience.uncertainty,
                    summary.salience.gap_voltage,
                ] {
                    nested.write_f32(value.raw())?;
                }
                nested.finish256()
            };
            for word in summary_digest {
                builder.write_u64(word);
            }
        }
        builder.write_sequence_len(self.focal.identities.len());
        for identity in &self.focal.identities {
            builder.write_u8(identity.kind_tag());
            builder.write_u64(identity.raw());
        }
        builder.write_sequence_len(self.focal.salience.len());
        for salience in &self.focal.salience {
            write_salience(&mut builder, *salience)?;
        }
        builder.write_u16(self.focal.hysteresis.retained_ticks);
        builder.write_f32(self.focal.hysteresis.switch_margin.raw())?;
        write_interoceptive(&mut builder, self.interoceptive)?;
        builder.write_sequence_len(self.memory.expectancies.len());
        for entry in &self.memory.expectancies {
            builder.write_u64(entry.memory_id.raw());
            builder.write_f32(entry.expected_valence.raw())?;
            builder.write_f32(entry.confidence.raw())?;
        }
        builder.write_sequence_len(self.concept.active_concepts.len());
        for concept in &self.concept.active_concepts {
            builder.write_u64(concept.concept_id.raw());
            builder.write_f32(concept.activation.raw())?;
            builder.write_f32(concept.utility.raw())?;
        }
        for word in self.concept.topology_digest {
            builder.write_u64(word);
        }
        builder.write_sequence_len(self.gap.active_gaps.len());
        for gap in &self.gap.active_gaps {
            builder.write_u64(gap.gap_id.raw());
            builder.write_f32(gap.voltage.raw())?;
            builder.write_f32(gap.uncertainty.raw())?;
        }
        builder.write_f32(self.gap.gap_voltage.raw())?;
        builder.write_sequence_len(self.prediction.prediction_error.len());
        for value in &self.prediction.prediction_error {
            builder.write_f32(value.raw())?;
        }
        builder.write_u16(self.prediction.semantic_state_abi);
        for word in self.prediction.source_digest {
            builder.write_u64(word);
        }
        match &self.prediction.source_state {
            Some(state) => {
                builder.write_some();
                for word in state.canonical_digest()? {
                    builder.write_u64(word);
                }
            }
            None => builder.write_none(),
        }
        builder.write_f32(self.prediction.motor_condition_magnitude.raw())?;
        match self.prediction.category_coverage {
            Some(coverage) => {
                builder.write_some();
                builder.write_u16(coverage.stored_categorical_keys);
                builder.write_u16(coverage.modelled_categories);
                builder.write_u16(coverage.unmodelled_categories);
            }
            None => builder.write_none(),
        }
        if let Some(projection) = &self.cognitive_projection {
            builder.write_some();
            builder.write_u16(projection.schema_version);
            for word in projection.base_frame_digest.0 {
                builder.write_u64(word);
            }
            builder.write_sequence_len(projection.candidates.len());
            for candidate in &projection.candidates {
                builder.write_u16(candidate.candidate_index);
                builder.write_u64(candidate.candidate_feature_digest.0[0]);
                builder.write_u64(candidate.candidate_feature_digest.0[1]);
                match candidate.tracked_object_id {
                    Some(id) => {
                        builder.write_some();
                        builder.write_u64(id.raw());
                    }
                    None => builder.write_none(),
                }
                builder.write_bool(candidate.forecast_available);
                for value in [candidate.concept_match, candidate.gap_match, candidate.prior_residual] {
                    builder.write_f32(value.raw())?;
                }
                for word in candidate.prediction.source_digest {
                    builder.write_u64(word);
                }
                for value in &candidate.prediction.predicted_successor {
                    builder.write_f32(*value)?;
                }
                if let Some(next) = &candidate.continuation {
                    builder.write_bytes(b"grounded-continuation-v1");
                    builder.write_u16(next.candidate_index);
                    for word in next.candidate_feature_digest.0 {
                        builder.write_u64(word);
                    }
                    for value in &next.prediction.predicted_successor {
                        builder.write_f32(*value)?;
                    }
                    builder.write_f32(next.uncertainty.raw())?;
                }
            }
            builder.write_sequence_len(projection.objects.len());
            for object in &projection.objects {
                builder.write_u64(object.tracked_object_id.raw());
                for value in [object.concept_match, object.gap_match, object.prior_residual] {
                    builder.write_f32(value.raw())?;
                }
            }
        }
        builder.write_u16(self.budget.peripheral_capacity);
        builder.write_u8(self.budget.focal_capacity);
        builder.write_u64(self.budget.work_limit);
        builder.write_u64(self.budget.work_used);
        Ok(builder.finish256())
    }
    /// Validates all contract invariants assuming `self.cognitive_projection`
    /// was already validated by the caller in the current pass.
    pub fn validate_contract_with_validated_projection(&self) -> Result<(), ScaffoldContractError> {
        self.validate_contract_inner(false)
    }
    fn validate_contract_inner(&self, validate_projection: bool) -> Result<(), ScaffoldContractError> {
        if self.schema_version != COGNITIVE_CONTEXT_SCHEMA_VERSION {
            return Err(ScaffoldContractError::IncompatibleAbi {
                kind: crate::SchemaKind::Experience,
                expected: COGNITIVE_CONTEXT_SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.attention.validate_contract()?;
        if self.attention.organism_id != self.organism_id
            || self.attention.sequence_id != self.sequence_id
            || self.attention.world_tick != self.world_tick
        {
            return Err(ScaffoldContractError::MismatchedCreatureId);
        }
        self.peripheral.validate_contract()?;
        self.focal.validate_contract()?;
        self.interoceptive.validate_contract()?;
        self.memory.validate_contract()?;
        self.concept.validate_contract()?;
        self.gap.validate_contract()?;
        self.prediction.validate_contract()?;
        if let Some(projection) = &self.cognitive_projection {
            if validate_projection || cfg!(debug_assertions) {
                projection.validate_contract()?;
            }
        }
        self.budget.validate_contract()?;
        if self.peripheral.summaries.len() > usize::from(self.budget.peripheral_capacity)
            || self.focal.identities.len() > usize::from(self.budget.focal_capacity)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

impl Validate for CognitiveContextFrame {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.validate_contract_inner(true)
    }
}

fn validate_focus_identity(identity: StableFocusIdentity) -> Result<(), ScaffoldContractError> {
    match identity {
        StableFocusIdentity::TrackedObject(id) => id.validate().map(|_| ()),
        StableFocusIdentity::Organism(id) => id.validate().map(|_| ()),
        StableFocusIdentity::Concept(id) => id.validate().map(|_| ()),
        StableFocusIdentity::NeuralStructural(id) => id.validate().map(|_| ()),
    }
}

fn write_salience(
    builder: &mut CanonicalDigestBuilder,
    salience: SalienceComponents,
) -> Result<(), ScaffoldContractError> {
    for value in [
        salience.peripheral_intensity,
        salience.drive,
        salience.memory_expectancy,
        salience.concept,
        salience.novelty,
        salience.uncertainty,
        salience.gap_voltage,
    ] {
        builder.write_f32(value.raw())?;
    }
    Ok(())
}

fn write_interoceptive(
    builder: &mut CanonicalDigestBuilder,
    view: CognitiveInteroceptiveView,
) -> Result<(), ScaffoldContractError> {
    for value in [view.hunger, view.fatigue, view.pain, view.temperature_stress, view.sleep_pressure, view.energy] {
        builder.write_f32(value.raw())?;
    }
    Ok(())
}

trait FocusIdentityEncoding {
    fn kind_tag(self) -> u8;
    fn raw(self) -> u64;
}

impl FocusIdentityEncoding for StableFocusIdentity {
    fn kind_tag(self) -> u8 {
        match self {
            StableFocusIdentity::TrackedObject(_) => 0,
            StableFocusIdentity::Organism(_) => 1,
            StableFocusIdentity::Concept(_) => 2,
            StableFocusIdentity::NeuralStructural(_) => 3,
        }
    }
    fn raw(self) -> u64 {
        match self {
            StableFocusIdentity::TrackedObject(id) => id.raw(),
            StableFocusIdentity::Organism(id) => id.raw(),
            StableFocusIdentity::Concept(id) => id.raw(),
            StableFocusIdentity::NeuralStructural(id) => id.raw(),
        }
    }
}
