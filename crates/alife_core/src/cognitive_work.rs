//! Versioned, hardware-independent cognitive work receipts.

use serde::{Deserialize, Serialize};

use crate::{CanonicalDigestBuilder, ContractError, ContractResult, Validate};

pub const COGNITIVE_WORK_SCHEMA_VERSION: u16 = 1;
pub const COGNITIVE_WORK_POLICY_VERSION: u16 = 1;
pub const MAX_COGNITIVE_WORK_COUNTER: u64 = 1_000_000_000;
pub const MAX_COGNITIVE_ENERGY_PER_WORK_UNIT: f32 = 1.0;

fn validate_counters(values: [u64; 12]) -> ContractResult<()> {
    crate::reject_if(values.into_iter().any(|v| v > MAX_COGNITIVE_WORK_COUNTER), ContractError::ScalarOutOfRange)
}

/// Optional world/species conversion from semantic work units into body energy expenditure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CognitiveWorkCostPolicy {
    pub enabled: bool,
    pub energy_per_work_unit: f32,
}

impl CognitiveWorkCostPolicy {
    pub const fn disabled() -> Self {
        Self { enabled: false, energy_per_work_unit: 0.0 }
    }
    pub fn enabled(energy_per_work_unit: f32) -> ContractResult<Self> {
        Self { enabled: true, energy_per_work_unit }.validated()
    }
    pub const fn is_enabled(self) -> bool {
        self.enabled
    }
    pub fn energy_debit(&self, receipt: &CognitiveWorkReceipt) -> ContractResult<f32> {
        self.validate_contract()?;
        receipt.validate_contract()?;
        if !self.enabled {
            return Ok(0.0);
        }
        let debit = (receipt.weighted_total as f64 * f64::from(self.energy_per_work_unit)) as f32;
        bail_if!(!debit.is_finite(), ContractError::NonFiniteFloat);
        Ok(debit)
    }
}

impl Default for CognitiveWorkCostPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

impl Validate for CognitiveWorkCostPolicy {
    fn validate_contract(&self) -> ContractResult<()> {
        crate::reject_if(
            !self.energy_per_work_unit.is_finite()
                || self.energy_per_work_unit < 0.0
                || self.energy_per_work_unit > MAX_COGNITIVE_ENERGY_PER_WORK_UNIT,
            ContractError::ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CognitiveWorkReceipt {
    pub schema_version: u16,
    pub neural_updates: u64,
    pub synapses_evaluated: u64,
    pub dendritic_ops: u64,
    pub focal_target_ops: u64,
    pub memory_ops: u64,
    pub concept_ops: u64,
    pub gap_ops: u64,
    pub prediction_ops: u64,
    pub replay_ops: u64,
    pub structural_ops: u64,
    pub learning_ops: u64,
    pub sleep_ops: u64,
    pub weighted_total: u64,
    pub policy_version: u16,
}

impl CognitiveWorkReceipt {
    pub const fn zero() -> Self {
        Self {
            schema_version: COGNITIVE_WORK_SCHEMA_VERSION,
            neural_updates: 0,
            synapses_evaluated: 0,
            dendritic_ops: 0,
            focal_target_ops: 0,
            memory_ops: 0,
            concept_ops: 0,
            gap_ops: 0,
            prediction_ops: 0,
            replay_ops: 0,
            structural_ops: 0,
            learning_ops: 0,
            sleep_ops: 0,
            weighted_total: 0,
            policy_version: COGNITIVE_WORK_POLICY_VERSION,
        }
    }
    const fn counter_values(&self) -> [u64; 12] {
        [
            self.neural_updates,
            self.synapses_evaluated,
            self.dendritic_ops,
            self.focal_target_ops,
            self.memory_ops,
            self.concept_ops,
            self.gap_ops,
            self.prediction_ops,
            self.replay_ops,
            self.structural_ops,
            self.learning_ops,
            self.sleep_ops,
        ]
    }
    pub fn recompute_total(&self) -> ContractResult<u64> {
        self.counter_values()
            .into_iter()
            .try_fold(0u64, |total, v| total.checked_add(v).ok_or(ContractError::ScalarOutOfRange))
    }
    pub fn with_computed_total(mut self) -> ContractResult<Self> {
        validate_counters(self.counter_values())?;
        self.weighted_total = self.recompute_total()?;
        Ok(self)
    }
    pub fn canonical_digest(&self) -> ContractResult<[u64; 4]> {
        self.validate_contract()?;
        let mut builder = CanonicalDigestBuilder::new(b"ALIFE-V11-COGNITIVE-WORK");
        builder.write_u16(self.schema_version);
        builder.write_u64s(&self.counter_values());
        builder.write_u64(self.weighted_total);
        builder.write_u16(self.policy_version);
        Ok(builder.finish256())
    }
}

impl Default for CognitiveWorkReceipt {
    fn default() -> Self {
        Self::zero()
    }
}

impl Validate for CognitiveWorkReceipt {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != COGNITIVE_WORK_SCHEMA_VERSION
                || self.policy_version != COGNITIVE_WORK_POLICY_VERSION,
            ContractError::IncompatibleAbi {
                kind: crate::SchemaKind::Experience,
                expected: COGNITIVE_WORK_SCHEMA_VERSION,
                actual: self.schema_version,
            }
        );
        validate_counters(self.counter_values())?;
        crate::reject_if(self.weighted_total != self.recompute_total()?, ContractError::InvalidDecisionEvidence)
    }
}
