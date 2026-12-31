//! Bounded cognitive context assembled before a decision.

use serde::{Deserialize, Serialize};

use crate::predictive::SuccessorPrediction;
use crate::{
    AttentionFrame, CandidateFeatureDigest, CanonicalDigestBuilder, ConceptCellId, ContractError,
    ContractError::InvalidDecisionEvidence, ContractResult, ExperienceSequenceId, HysteresisState, MemoryId,
    NormalizedScalar, OrganismId, PerceptionBaseDigest, SalienceComponents, SemanticStateVector, SignedValence,
    StableFocusIdentity, Tick, TrackedObjectId, UnresolvedGapId, Validate, MAX_ACTION_CANDIDATES, MAX_FOCAL_TARGETS,
    MAX_PERIPHERAL_SUMMARIES, MAX_SEMANTIC_STATE_VALUES,
};

pub const COGNITIVE_CONTEXT_SCHEMA_VERSION: u16 = 2;
pub const MAX_CONTEXT_MEMORY_EXPECTANCIES: usize = 32;
pub const MAX_ACTIVE_CONCEPTS: usize = 32;
pub const MAX_ACTIVE_GAPS: usize = 32;
pub const MAX_PREDICTION_ERROR_FEATURES: usize = MAX_SEMANTIC_STATE_VALUES;

fn validate_list<T: Validate>(items: &[T], limit: usize) -> ContractResult<()> {
    bail_if!(items.len() > limit, InvalidDecisionEvidence);
    for item in items {
        item.validate_contract()?;
    }
    Ok(())
}

fn validate_scalars(values: &[NormalizedScalar]) -> ContractResult<()> {
    for &v in values {
        NormalizedScalar::new(v.raw())?;
    }
    Ok(())
}

fn focus_tag_raw(id: StableFocusIdentity) -> (u8, u64) {
    match id {
        StableFocusIdentity::TrackedObject(v) => (0, v.raw()),
        StableFocusIdentity::Organism(v) => (1, v.raw()),
        StableFocusIdentity::Concept(v) => (2, v.raw()),
        StableFocusIdentity::NeuralStructural(v) => (3, v.raw()),
    }
}

fn validate_focus_identity(id: StableFocusIdentity) -> ContractResult<()> {
    match id {
        StableFocusIdentity::TrackedObject(v) => v.validate().map(|_| ()),
        StableFocusIdentity::Organism(v) => v.validate().map(|_| ()),
        StableFocusIdentity::Concept(v) => v.validate().map(|_| ()),
        StableFocusIdentity::NeuralStructural(v) => v.validate().map(|_| ()),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitivePeripheralView {
    pub summaries: Vec<crate::PeripheralSummary>,
}
impl Validate for CognitivePeripheralView {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_list(&self.summaries, MAX_PERIPHERAL_SUMMARIES)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitiveFocalView {
    pub identities: Vec<StableFocusIdentity>,
    pub salience: Vec<SalienceComponents>,
    pub hysteresis: HysteresisState,
}
impl Validate for CognitiveFocalView {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.identities.len() > MAX_FOCAL_TARGETS, InvalidDecisionEvidence);
        for (i, &id) in self.identities.iter().enumerate() {
            validate_focus_identity(id)?;
            bail_if!(self.identities[..i].contains(&id), InvalidDecisionEvidence);
        }
        validate_list(&self.salience, MAX_FOCAL_TARGETS)?;
        self.hysteresis.validate_contract()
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
        let z = NormalizedScalar(0.0);
        Self { hunger: z, fatigue: z, pain: z, temperature_stress: z, sleep_pressure: z, energy: NormalizedScalar(1.0) }
    }
}
impl Validate for CognitiveInteroceptiveView {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_scalars(&[
            self.hunger,
            self.fatigue,
            self.pain,
            self.temperature_stress,
            self.sleep_pressure,
            self.energy,
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveMemoryExpectancy {
    pub memory_id: MemoryId,
    pub expected_valence: SignedValence,
    pub confidence: NormalizedScalar,
}
impl Validate for CognitiveMemoryExpectancy {
    fn validate_contract(&self) -> ContractResult<()> {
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
    fn validate_contract(&self) -> ContractResult<()> {
        validate_list(&self.expectancies, MAX_CONTEXT_MEMORY_EXPECTANCIES)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveConceptActivation {
    pub concept_id: ConceptCellId,
    pub activation: NormalizedScalar,
    pub utility: NormalizedScalar,
}
impl Validate for CognitiveConceptActivation {
    fn validate_contract(&self) -> ContractResult<()> {
        self.concept_id.validate()?;
        validate_scalars(&[self.activation, self.utility])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CognitiveConceptView {
    pub active_concepts: Vec<CognitiveConceptActivation>,
    pub topology_digest: [u64; 4],
}
impl Validate for CognitiveConceptView {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_list(&self.active_concepts, MAX_ACTIVE_CONCEPTS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveGapActivation {
    pub gap_id: UnresolvedGapId,
    pub voltage: NormalizedScalar,
    pub uncertainty: NormalizedScalar,
}
impl Validate for CognitiveGapActivation {
    fn validate_contract(&self) -> ContractResult<()> {
        self.gap_id.validate()?;
        validate_scalars(&[self.voltage, self.uncertainty])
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
    fn validate_contract(&self) -> ContractResult<()> {
        NormalizedScalar::new(self.gap_voltage.raw())?;
        validate_list(&self.active_gaps, MAX_ACTIVE_GAPS)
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
    fn validate_contract(&self) -> ContractResult<()> {
        let err = InvalidDecisionEvidence;
        bail_if!(self.prediction_error.len() > MAX_PREDICTION_ERROR_FEATURES, err);
        match (&self.source_state, self.semantic_state_abi) {
            (None, 0) if self.prediction_error.is_empty() && self.source_digest == [0; 4] => {}
            (Some(state), abi) => {
                state.validate_contract()?;
                bail_if!(abi != state.abi_version || self.source_digest == [0; 4], err);
            }
            _ => return Err(err),
        }
        NormalizedScalar::new(self.motor_condition_magnitude.raw())?;
        match (&self.source_state, self.category_coverage) {
            (None, None) => {}
            (Some(_), Some(coverage)) => coverage.validate_contract()?,
            _ => return Err(err),
        }
        validate_scalars(&self.prediction_error)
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
    fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(
            usize::from(self.peripheral_capacity) > MAX_PERIPHERAL_SUMMARIES
                || usize::from(self.focal_capacity) > MAX_FOCAL_TARGETS
                || self.work_used > self.work_limit,
            InvalidDecisionEvidence,
        )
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
    fn validate_contract(&self) -> ContractResult<()> {
        self.tracked_object_id.validate()?;
        validate_scalars(&[self.concept_match, self.gap_match, self.prior_residual])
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CognitiveContinuationV1 {
    pub candidate_index: u16,
    pub candidate_feature_digest: CandidateFeatureDigest,
    pub prediction: SuccessorPrediction,
    pub uncertainty: NormalizedScalar,
}

impl CognitiveCandidateInput {
    pub fn decoder_values(&self, forecast_enabled: bool) -> ContractResult<[f32; 18]> {
        let forecast = &self.prediction.predicted_successor;
        bail_if!(
            forecast.len() != self.prediction.source_state.len()
                || forecast.is_empty()
                || forecast.len() > MAX_SEMANTIC_STATE_VALUES
                || forecast.iter().any(|x| !(0.0..=1.0).contains(x)),
            InvalidDecisionEvidence
        );
        let mut values = [0.0; 18];
        if forecast_enabled {
            let count = forecast.len().min(13);
            values[..count].copy_from_slice(&forecast[..count]);
        }
        values[13] = self.concept_match.raw();
        values[14] = self.gap_match.raw();
        values[15] = self.prior_residual.raw();
        if forecast_enabled && self.forecast_available {
            values[16] = 1.0;
            if let Some(next) = self.continuation.as_ref() {
                let p = &next.prediction;
                bail_if!(
                    p.predicted_successor.len() != forecast.len() || p.source_state.values != *forecast,
                    InvalidDecisionEvidence
                );
                let change = p.predicted_successor.iter().zip(forecast).map(|(n, prev)| (n - prev).abs()).sum::<f32>()
                    / forecast.len() as f32;
                values[17] = change * (1.0 - next.uncertainty.raw());
            }
        }
        Ok(values)
    }
}

impl Validate for CognitiveCandidateInput {
    fn validate_contract(&self) -> ContractResult<()> {
        let err = InvalidDecisionEvidence;
        bail_if!(usize::from(self.candidate_index) >= MAX_ACTION_CANDIDATES, ContractError::InvalidActionCandidate);
        if let Some(id) = self.tracked_object_id {
            id.validate()?;
        }
        validate_scalars(&[self.concept_match, self.gap_match, self.prior_residual])?;
        self.prediction.source_state.validate_contract()?;
        bail_if!(
            self.prediction.source_digest == [0; 4]
                || self.prediction.source_state.abi_version != self.prediction.semantic_state_abi,
            err
        );
        if let Some(next) = &self.continuation {
            next.prediction.source_state.validate_contract()?;
            next.prediction.motor_condition.validate_contract()?;
            next.prediction.category_coverage.validate_contract()?;
            NormalizedScalar::new(next.uncertainty.raw())?;
            bail_if!(
                !self.forecast_available
                    || next.candidate_index == self.candidate_index
                    || next.prediction.source_state.values != self.prediction.predicted_successor
                    || next.prediction.source_digest != next.prediction.source_state.canonical_digest()?
                    || next.prediction.predicted_successor.len() != next.prediction.source_state.len(),
                err
            );
            for &v in &next.prediction.predicted_successor {
                NormalizedScalar::new(v)?;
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
    fn validate_contract(&self) -> ContractResult<()> {
        let err = InvalidDecisionEvidence;
        bail_if!(
            self.schema_version != Self::SCHEMA_VERSION
                || self.base_frame_digest.0 == [0; 4]
                || self.candidates.len() > MAX_ACTION_CANDIDATES,
            err
        );
        for (i, c) in self.candidates.iter().enumerate() {
            c.validate_contract()?;
            bail_if!(usize::from(c.candidate_index) != i, err);
            if let Some(next) = &c.continuation {
                let obs = self.candidates.get(usize::from(next.candidate_index)).ok_or(err)?;
                bail_if!(
                    obs.candidate_feature_digest != next.candidate_feature_digest
                        || obs.prediction.motor_condition != next.prediction.motor_condition,
                    err
                );
            }
        }
        bail_if!(
            self.objects.len() > MAX_PERIPHERAL_SUMMARIES
                || self.objects.windows(2).any(|p| p[0].tracked_object_id >= p[1].tracked_object_id),
            err
        );
        validate_list(&self.objects, MAX_PERIPHERAL_SUMMARIES)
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
    pub fn empty(organism_id: OrganismId, sequence_id: ExperienceSequenceId, world_tick: Tick) -> ContractResult<Self> {
        Self {
            schema_version: COGNITIVE_CONTEXT_SCHEMA_VERSION,
            organism_id,
            sequence_id,
            world_tick,
            attention: AttentionFrame::empty(organism_id, sequence_id, world_tick)?,
            peripheral: Default::default(),
            focal: Default::default(),
            interoceptive: Default::default(),
            memory: Default::default(),
            concept: Default::default(),
            gap: Default::default(),
            prediction: Default::default(),
            cognitive_projection: None,
            budget: Default::default(),
        }
        .validated()
    }
    pub fn apply_topology_context(
        &mut self,
        contribution: &crate::topology::TopologyContextContribution,
    ) -> ContractResult<()> {
        contribution.validate_contract()?;
        self.concept = CognitiveConceptView {
            active_concepts: contribution.active_concepts.clone(),
            topology_digest: contribution.topology_digest,
        };
        self.gap =
            CognitiveGapView { active_gaps: contribution.active_gaps.clone(), gap_voltage: contribution.gap_voltage };
        self.validate_contract()
    }
    pub fn canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.validate_contract()?;
        self.canonical_digest_validated()
    }
    pub fn canonical_digest_validated(&self) -> ContractResult<[u64; 4]> {
        #[cfg(debug_assertions)]
        self.validate_contract()?;
        let mut b = CanonicalDigestBuilder::new(b"ALIFE-V11-COGNITIVE-CONTEXT");
        b.write_u16(self.schema_version);
        b.write_u64s(&[self.organism_id.raw(), self.sequence_id.raw(), self.world_tick.raw()]);
        b.write_u64s(&self.attention.canonical_digest()?);
        b.try_write_seq(&self.peripheral.summaries, |b, s| {
            let mut nested = CanonicalDigestBuilder::new(b"ALIFE-V11-PERIPHERAL-SUMMARY");
            let (tag, raw) = focus_tag_raw(s.identity);
            nested.write_u8(tag);
            nested.write_u64(raw);
            nested.write_f32(s.confidence.raw())?;
            write_salience(&mut nested, s.salience)?;
            b.write_u64s(&nested.finish256());
            Ok(())
        })?;
        b.write_seq(&self.focal.identities, |b, &id| {
            let (tag, raw) = focus_tag_raw(id);
            b.write_u8(tag);
            b.write_u64(raw);
        });
        b.try_write_seq(&self.focal.salience, |b, &sal| write_salience(b, sal))?;
        b.write_u16(self.focal.hysteresis.retained_ticks);
        b.write_f32(self.focal.hysteresis.switch_margin.raw())?;
        let i = self.interoceptive;
        b.write_f32s(&[
            i.hunger.raw(),
            i.fatigue.raw(),
            i.pain.raw(),
            i.temperature_stress.raw(),
            i.sleep_pressure.raw(),
            i.energy.raw(),
        ])?;
        b.try_write_seq(&self.memory.expectancies, |b, e| {
            b.write_u64(e.memory_id.raw());
            b.write_f32s(&[e.expected_valence.raw(), e.confidence.raw()])
        })?;
        b.try_write_seq(&self.concept.active_concepts, |b, c| {
            b.write_u64(c.concept_id.raw());
            b.write_f32s(&[c.activation.raw(), c.utility.raw()])
        })?;
        b.write_u64s(&self.concept.topology_digest);
        b.try_write_seq(&self.gap.active_gaps, |b, g| {
            b.write_u64(g.gap_id.raw());
            b.write_f32s(&[g.voltage.raw(), g.uncertainty.raw()])
        })?;
        b.write_f32(self.gap.gap_voltage.raw())?;
        b.try_write_seq(&self.prediction.prediction_error, |b, v| b.write_f32(v.raw()))?;
        b.write_u16(self.prediction.semantic_state_abi);
        b.write_u64s(&self.prediction.source_digest);
        b.write_opt(self.prediction.source_state.as_ref(), |b, s| {
            b.write_u64s(&s.canonical_digest()?);
            Ok(())
        })?;
        b.write_f32(self.prediction.motor_condition_magnitude.raw())?;
        b.write_opt_with(self.prediction.category_coverage, |b, cov| {
            b.write_u16s(&[cov.stored_categorical_keys, cov.modelled_categories, cov.unmodelled_categories]);
        });
        if let Some(proj) = &self.cognitive_projection {
            b.write_some();
            b.write_u16(proj.schema_version);
            b.write_u64s(&proj.base_frame_digest.0);
            b.try_write_seq(&proj.candidates, |b, c| {
                b.write_u16(c.candidate_index);
                b.write_u64s(&c.candidate_feature_digest.0);
                b.write_opt_with(c.tracked_object_id, |b, id| b.write_u64(id.raw()));
                b.write_bool(c.forecast_available);
                b.write_f32s(&[c.concept_match.raw(), c.gap_match.raw(), c.prior_residual.raw()])?;
                b.write_u64s(&c.prediction.source_digest);
                b.write_f32s(&c.prediction.predicted_successor)?;
                if let Some(next) = &c.continuation {
                    b.write_bytes(b"grounded-continuation-v1");
                    b.write_u16(next.candidate_index);
                    b.write_u64s(&next.candidate_feature_digest.0);
                    b.write_f32s(&next.prediction.predicted_successor)?;
                    b.write_f32(next.uncertainty.raw())?;
                }
                Ok(())
            })?;
            b.try_write_seq(&proj.objects, |b, o| {
                b.write_u64(o.tracked_object_id.raw());
                b.write_f32s(&[o.concept_match.raw(), o.gap_match.raw(), o.prior_residual.raw()])
            })?;
        }
        b.write_u16(self.budget.peripheral_capacity);
        b.write_u8(self.budget.focal_capacity);
        b.write_u64s(&[self.budget.work_limit, self.budget.work_used]);
        Ok(b.finish256())
    }
    pub fn validate_contract_with_validated_projection(&self) -> ContractResult<()> {
        self.validate_contract_inner(false)
    }
    fn validate_contract_inner(&self, validate_projection: bool) -> ContractResult<()> {
        bail_if!(
            self.schema_version != COGNITIVE_CONTEXT_SCHEMA_VERSION,
            ContractError::IncompatibleAbi {
                kind: crate::SchemaKind::Experience,
                expected: COGNITIVE_CONTEXT_SCHEMA_VERSION,
                actual: self.schema_version,
            }
        );
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        self.attention.validate_contract()?;
        bail_if!(
            self.attention.organism_id != self.organism_id
                || self.attention.sequence_id != self.sequence_id
                || self.attention.world_tick != self.world_tick,
            ContractError::MismatchedCreatureId
        );
        self.peripheral.validate_contract()?;
        self.focal.validate_contract()?;
        self.interoceptive.validate_contract()?;
        self.memory.validate_contract()?;
        self.concept.validate_contract()?;
        self.gap.validate_contract()?;
        self.prediction.validate_contract()?;
        if let Some(p) = &self.cognitive_projection {
            if validate_projection || cfg!(debug_assertions) {
                p.validate_contract()?;
            }
        }
        self.budget.validate_contract()?;
        crate::reject_if(
            self.peripheral.summaries.len() > usize::from(self.budget.peripheral_capacity)
                || self.focal.identities.len() > usize::from(self.budget.focal_capacity),
            InvalidDecisionEvidence,
        )
    }
}

impl Validate for CognitiveContextFrame {
    fn validate_contract(&self) -> ContractResult<()> {
        self.validate_contract_inner(true)
    }
}

fn write_salience(b: &mut CanonicalDigestBuilder, s: SalienceComponents) -> ContractResult<()> {
    b.write_f32s(&[
        s.peripheral_intensity.raw(),
        s.drive.raw(),
        s.memory_expectancy.raw(),
        s.concept.raw(),
        s.novelty.raw(),
        s.uncertainty.raw(),
        s.gap_voltage.raw(),
    ])
}
