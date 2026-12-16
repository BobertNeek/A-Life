//! Action execution and outcome observation data types shared across world and runtime.

use serde::{Deserialize, Serialize};

use crate::{
    HomeostaticDelta, NormalizedScalar, PhysicalActionOutcome, ScaffoldContractError, SignedValence, Validate,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrainTickStatus {
    Normal,
    RecoverableActionFailure,
    TerminalInvalidState,
    SafeIdle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReferenceActionFailure {
    MissingAffordance,
    ActionRejected,
    Blocked,
    ExecutorInvalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReferenceActionExecution {
    pub succeeded: bool,
    pub failure: Option<ReferenceActionFailure>,
    pub physical: PhysicalActionOutcome,
}

impl ReferenceActionExecution {
    pub fn succeeded(physical: PhysicalActionOutcome) -> Result<Self, ScaffoldContractError> {
        let value = Self { succeeded: true, failure: None, physical };
        value.validate_contract()?;
        Ok(value)
    }
    pub fn failed(
        failure: ReferenceActionFailure,
        physical: PhysicalActionOutcome,
    ) -> Result<Self, ScaffoldContractError> {
        let value = Self { succeeded: false, failure: Some(failure), physical };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for ReferenceActionExecution {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.physical.validate_contract()?;
        match (self.succeeded, self.failure) {
            (true, None) | (false, Some(_)) => Ok(()),
            _ => Err(ScaffoldContractError::InvalidActionDecision),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceOutcomeObservation {
    pub success: bool,
    pub homeostatic_delta: HomeostaticDelta,
    pub reward_valence: SignedValence,
    pub frustration_delta: NormalizedScalar,
    pub pain_delta: NormalizedScalar,
    pub energy_delta: SignedValence,
    pub prediction_error: NormalizedScalar,
    pub contradiction_observed: bool,
}

impl ReferenceOutcomeObservation {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        success: bool,
        homeostatic_delta: HomeostaticDelta,
        reward_valence: SignedValence,
        frustration_delta: NormalizedScalar,
        pain_delta: NormalizedScalar,
        energy_delta: SignedValence,
        prediction_error: NormalizedScalar,
    ) -> Result<Self, ScaffoldContractError> {
        let value = Self {
            success,
            homeostatic_delta,
            reward_valence,
            frustration_delta,
            pain_delta,
            energy_delta,
            prediction_error,
            contradiction_observed: false,
        };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for ReferenceOutcomeObservation {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.homeostatic_delta.validate_contract()?;
        SignedValence::new(self.reward_valence.raw())?;
        NormalizedScalar::new(self.frustration_delta.raw())?;
        NormalizedScalar::new(self.pain_delta.raw())?;
        SignedValence::new(self.energy_delta.raw())?;
        NormalizedScalar::new(self.prediction_error.raw())?;
        Ok(())
    }
}
