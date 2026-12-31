//! Bounded two-tier attention.

use serde::{Deserialize, Serialize};

use crate::{
    CanonicalDigestBuilder, ConceptCellId, Confidence, ContractError, ContractResult, ExperienceSequenceId,
    NormalizedScalar, OrganismId, Tick, TrackedObjectId, Validate,
};

pub const ATTENTION_SCHEMA_VERSION: u16 = 1;
pub const MAX_PERIPHERAL_SUMMARIES: usize = 64;
pub const MAX_FOCAL_TARGETS: usize = 8;
pub const MAX_ATTENTION_SALIENCE_COMPONENTS: usize = 64;

crate::define_nonzero_u64_id!(NeuralStructuralIdentity);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StableFocusIdentity {
    TrackedObject(TrackedObjectId),
    Organism(OrganismId),
    Concept(ConceptCellId),
    NeuralStructural(NeuralStructuralIdentity),
}

impl StableFocusIdentity {
    fn validate_contract(&self) -> ContractResult<()> {
        match self {
            Self::TrackedObject(id) => id.validate().map(|_| ()),
            Self::Organism(id) => id.validate().map(|_| ()),
            Self::Concept(id) => id.validate().map(|_| ()),
            Self::NeuralStructural(id) => id.validate().map(|_| ()),
        }
    }
    fn canonical_key(self) -> (u8, u64) {
        match self {
            Self::TrackedObject(id) => (0, id.raw()),
            Self::Organism(id) => (1, id.raw()),
            Self::Concept(id) => (2, id.raw()),
            Self::NeuralStructural(id) => (3, id.raw()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SalienceComponents {
    #[serde(default = "default_peripheral_intensity")]
    pub peripheral_intensity: NormalizedScalar,
    pub drive: NormalizedScalar,
    pub memory_expectancy: NormalizedScalar,
    pub concept: NormalizedScalar,
    pub novelty: NormalizedScalar,
    pub uncertainty: NormalizedScalar,
    pub gap_voltage: NormalizedScalar,
}

fn default_peripheral_intensity() -> NormalizedScalar {
    NormalizedScalar(0.0)
}

impl SalienceComponents {
    const fn values(self) -> [f32; 7] {
        [
            self.peripheral_intensity.raw(),
            self.drive.raw(),
            self.memory_expectancy.raw(),
            self.concept.raw(),
            self.novelty.raw(),
            self.uncertainty.raw(),
            self.gap_voltage.raw(),
        ]
    }
}

impl Default for SalienceComponents {
    fn default() -> Self {
        let z = NormalizedScalar(0.0);
        Self {
            peripheral_intensity: z,
            drive: z,
            memory_expectancy: z,
            concept: z,
            novelty: z,
            uncertainty: z,
            gap_voltage: z,
        }
    }
}

impl Validate for SalienceComponents {
    fn validate_contract(&self) -> ContractResult<()> {
        for v in self.values() {
            NormalizedScalar::new(v)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeripheralSummary {
    pub identity: StableFocusIdentity,
    pub salience: SalienceComponents,
    pub confidence: Confidence,
}

impl Default for PeripheralSummary {
    fn default() -> Self {
        Self {
            identity: StableFocusIdentity::TrackedObject(TrackedObjectId(1)),
            salience: SalienceComponents::default(),
            confidence: Confidence(0.0),
        }
    }
}

impl Validate for PeripheralSummary {
    fn validate_contract(&self) -> ContractResult<()> {
        self.identity.validate_contract()?;
        self.salience.validate_contract()?;
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HysteresisState {
    pub previous_identity: Option<StableFocusIdentity>,
    pub retained_ticks: u16,
    pub switch_margin: NormalizedScalar,
}

impl Default for HysteresisState {
    fn default() -> Self {
        Self { previous_identity: None, retained_ticks: 0, switch_margin: NormalizedScalar(0.0) }
    }
}

impl Validate for HysteresisState {
    fn validate_contract(&self) -> ContractResult<()> {
        if let Some(id) = self.previous_identity {
            id.validate_contract()?;
        }
        NormalizedScalar::new(self.switch_margin.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttentionSelectionPolicy {
    pub focal_capacity: u8,
    pub protected_minimum: u8,
    pub requested_focal_count: u8,
    pub switch_cost: NormalizedScalar,
    pub hysteresis_margin: NormalizedScalar,
}

impl Default for AttentionSelectionPolicy {
    fn default() -> Self {
        Self {
            focal_capacity: MAX_FOCAL_TARGETS as u8,
            protected_minimum: 0,
            requested_focal_count: MAX_FOCAL_TARGETS as u8,
            switch_cost: NormalizedScalar(0.05),
            hysteresis_margin: NormalizedScalar(0.05),
        }
    }
}

impl Validate for AttentionSelectionPolicy {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            usize::from(self.focal_capacity) > MAX_FOCAL_TARGETS
                || self.protected_minimum > self.focal_capacity
                || self.requested_focal_count > self.focal_capacity,
            ContractError::InvalidDecisionEvidence
        );
        NormalizedScalar::new(self.switch_cost.raw())?;
        NormalizedScalar::new(self.hysteresis_margin.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionBudgetReceipt {
    pub schema_version: u16,
    pub peripheral_capacity: u16,
    pub focal_capacity: u8,
    pub protected_minimum: u8,
    pub requested_focal_count: u8,
    pub granted_focal_count: u8,
    pub work_units: u64,
}

impl AttentionBudgetReceipt {
    pub fn new(
        peripheral_capacity: u16,
        focal_capacity: u8,
        protected_minimum: u8,
        requested_focal_count: u8,
        granted_focal_count: u8,
        work_units: u64,
    ) -> ContractResult<Self> {
        Self {
            schema_version: ATTENTION_SCHEMA_VERSION,
            peripheral_capacity,
            focal_capacity,
            protected_minimum,
            requested_focal_count,
            granted_focal_count,
            work_units,
        }
        .validated()
    }
}

impl Default for AttentionBudgetReceipt {
    fn default() -> Self {
        Self {
            schema_version: ATTENTION_SCHEMA_VERSION,
            peripheral_capacity: MAX_PERIPHERAL_SUMMARIES as u16,
            focal_capacity: MAX_FOCAL_TARGETS as u8,
            protected_minimum: 0,
            requested_focal_count: 0,
            granted_focal_count: 0,
            work_units: 0,
        }
    }
}

impl Validate for AttentionBudgetReceipt {
    fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(
            self.schema_version != ATTENTION_SCHEMA_VERSION
                || usize::from(self.peripheral_capacity) > MAX_PERIPHERAL_SUMMARIES
                || usize::from(self.focal_capacity) > MAX_FOCAL_TARGETS
                || self.protected_minimum > self.focal_capacity
                || self.requested_focal_count > self.focal_capacity
                || self.granted_focal_count > self.requested_focal_count
                || self.granted_focal_count < self.protected_minimum,
            ContractError::InvalidDecisionEvidence,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttentionFrame {
    pub schema_version: u16,
    pub organism_id: OrganismId,
    pub sequence_id: ExperienceSequenceId,
    pub world_tick: Tick,
    pub peripheral_summaries: Vec<PeripheralSummary>,
    pub focal_targets: Vec<StableFocusIdentity>,
    pub salience_components: Vec<SalienceComponents>,
    pub hysteresis: HysteresisState,
    pub budget_receipt: AttentionBudgetReceipt,
}

impl AttentionFrame {
    pub fn empty(organism_id: OrganismId, sequence_id: ExperienceSequenceId, world_tick: Tick) -> ContractResult<Self> {
        Self::new(
            organism_id,
            sequence_id,
            world_tick,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            HysteresisState::default(),
            AttentionBudgetReceipt::default(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        organism_id: OrganismId,
        sequence_id: ExperienceSequenceId,
        world_tick: Tick,
        peripheral_summaries: Vec<PeripheralSummary>,
        focal_targets: Vec<StableFocusIdentity>,
        salience_components: Vec<SalienceComponents>,
        hysteresis: HysteresisState,
        budget_receipt: AttentionBudgetReceipt,
    ) -> ContractResult<Self> {
        Self {
            schema_version: ATTENTION_SCHEMA_VERSION,
            organism_id,
            sequence_id,
            world_tick,
            peripheral_summaries,
            focal_targets,
            salience_components,
            hysteresis,
            budget_receipt,
        }
        .validated()
    }
    pub fn canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.validate_contract()?;
        let mut builder = CanonicalDigestBuilder::new(b"ALIFE-V11-ATTENTION-FRAME");
        builder.write_u16(self.schema_version);
        builder.write_u64s(&[self.organism_id.raw(), self.sequence_id.raw(), self.world_tick.raw()]);
        builder.write_sequence_len(self.peripheral_summaries.len());
        for summary in &self.peripheral_summaries {
            write_identity(&mut builder, summary.identity);
            builder.write_f32s(&summary.salience.values())?;
            builder.write_f32(summary.confidence.raw())?;
        }
        builder.write_sequence_len(self.focal_targets.len());
        for &identity in &self.focal_targets {
            write_identity(&mut builder, identity);
        }
        builder.write_sequence_len(self.salience_components.len());
        for &salience in &self.salience_components {
            builder.write_f32s(&salience.values())?;
        }
        builder.write_opt(self.hysteresis.previous_identity, |b, id| {
            write_identity(b, id);
            Ok(())
        })?;
        builder.write_u16(self.hysteresis.retained_ticks);
        builder.write_f32(self.hysteresis.switch_margin.raw())?;
        let r = self.budget_receipt;
        builder.write_u16(r.schema_version);
        builder.write_u16(r.peripheral_capacity);
        for v in [r.focal_capacity, r.protected_minimum, r.requested_focal_count, r.granted_focal_count] {
            builder.write_u8(v);
        }
        builder.write_u64(r.work_units);
        Ok(builder.finish256())
    }
}

impl Validate for AttentionFrame {
    fn validate_contract(&self) -> ContractResult<()> {
        let err = ContractError::InvalidDecisionEvidence;
        bail_if!(
            self.schema_version != ATTENTION_SCHEMA_VERSION,
            ContractError::IncompatibleAbi {
                kind: crate::SchemaKind::Experience,
                expected: ATTENTION_SCHEMA_VERSION,
                actual: self.schema_version,
            }
        );
        self.organism_id.validate()?;
        self.sequence_id.validate()?;
        bail_if!(
            self.peripheral_summaries.len() > MAX_PERIPHERAL_SUMMARIES
                || self.focal_targets.len() > MAX_FOCAL_TARGETS
                || self.salience_components.len() > MAX_ATTENTION_SALIENCE_COMPONENTS
                || self.focal_targets.len() > usize::from(self.budget_receipt.granted_focal_count),
            err
        );
        for summary in &self.peripheral_summaries {
            summary.validate_contract()?;
        }
        for (i, id) in self.focal_targets.iter().enumerate() {
            id.validate_contract()?;
            bail_if!(self.focal_targets[..i].contains(id), err);
        }
        for salience in &self.salience_components {
            salience.validate_contract()?;
        }
        self.hysteresis.validate_contract()?;
        self.budget_receipt.validate_contract()?;
        crate::reject_if(
            usize::from(self.budget_receipt.peripheral_capacity) < self.peripheral_summaries.len()
                || self.budget_receipt.granted_focal_count as usize != self.focal_targets.len(),
            err,
        )
    }
}

fn write_identity(builder: &mut CanonicalDigestBuilder, identity: StableFocusIdentity) {
    let (kind, raw) = identity.canonical_key();
    builder.write_u8(kind);
    builder.write_u64(raw);
}

pub fn select_focal_targets(
    organism_id: OrganismId,
    sequence_id: ExperienceSequenceId,
    world_tick: Tick,
    peripheral_summaries: &[PeripheralSummary],
    previous_hysteresis: HysteresisState,
    policy: AttentionSelectionPolicy,
) -> ContractResult<AttentionFrame> {
    let err = ContractError::InvalidDecisionEvidence;
    policy.validate_contract()?;
    bail_if!(
        peripheral_summaries.len() > MAX_PERIPHERAL_SUMMARIES
            || usize::from(policy.requested_focal_count) < usize::from(policy.protected_minimum),
        err
    );
    for summary in peripheral_summaries {
        summary.validate_contract()?;
    }
    let requested = usize::from(policy.requested_focal_count);
    let mut ranked: Vec<_> =
        peripheral_summaries.iter().enumerate().map(|(i, s)| (i, salience_score(s.salience))).collect();
    ranked.sort_by(|l, r| {
        r.1.total_cmp(&l.1).then_with(|| {
            peripheral_summaries[l.0].identity.canonical_key().cmp(&peripheral_summaries[r.0].identity.canonical_key())
        })
    });
    let mut selected: Vec<_> = ranked.iter().take(requested).map(|&(i, _)| i).collect();
    if let Some(prev_idx) = previous_hysteresis
        .previous_identity
        .and_then(|prev| peripheral_summaries.iter().position(|s| s.identity == prev))
    {
        let prev_score = salience_score(peripheral_summaries[prev_idx].salience);
        let challenger_exceeds = ranked
            .iter()
            .find_map(|&(i, score)| (i != prev_idx).then_some(score))
            .is_some_and(|score| score > prev_score + policy.switch_cost.raw());
        if !challenger_exceeds && requested > 0 {
            selected.retain(|&i| i != prev_idx);
            selected.insert(0, prev_idx);
        }
    }
    selected.truncate(requested);
    bail_if!(selected.len() < usize::from(policy.protected_minimum), err);
    let first_identity = selected.first().map(|&i| peripheral_summaries[i].identity);
    let switches = u64::from(previous_hysteresis.previous_identity.is_some_and(|p| Some(p) != first_identity));
    let work_units = u64::try_from(peripheral_summaries.len())
        .unwrap_or(u64::MAX)
        .saturating_add(u64::try_from(ranked.len()).unwrap_or(u64::MAX).saturating_mul(2))
        .saturating_add(u64::try_from(selected.len()).unwrap_or(u64::MAX).saturating_mul(3))
        .saturating_add(switches.saturating_mul(7));
    let budget_receipt = AttentionBudgetReceipt::new(
        u16::try_from(peripheral_summaries.len()).map_err(|_| err)?,
        policy.focal_capacity,
        policy.protected_minimum,
        policy.requested_focal_count,
        u8::try_from(selected.len()).map_err(|_| err)?,
        work_units,
    )?;
    let retained_ticks = if previous_hysteresis.previous_identity == first_identity {
        previous_hysteresis.retained_ticks.saturating_add(1)
    } else {
        u16::from(first_identity.is_some())
    };
    AttentionFrame::new(
        organism_id,
        sequence_id,
        world_tick,
        peripheral_summaries.to_vec(),
        selected.iter().map(|&i| peripheral_summaries[i].identity).collect(),
        selected.iter().map(|&i| peripheral_summaries[i].salience).collect(),
        HysteresisState { previous_identity: first_identity, retained_ticks, switch_margin: policy.hysteresis_margin },
        budget_receipt,
    )
}

fn salience_score(s: SalienceComponents) -> f32 {
    0.20 * s.peripheral_intensity.raw()
        + 0.10 * s.novelty.raw()
        + 0.10 * s.uncertainty.raw()
        + 0.20 * s.drive.raw()
        + 0.20 * s.memory_expectancy.raw()
        + 0.10 * s.concept.raw()
        + 0.10 * s.gap_voltage.raw()
}
