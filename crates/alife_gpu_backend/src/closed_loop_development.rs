//! Submission-local sensitive-period metadata.
use alife_core::{
    BrainPhenotype, CriticalPeriod, DevelopmentState, PlasticityGenomeParameters,
    ScaffoldContractError, Validate,
};

/// Cached route factors and inherited rate ceilings for the age at actual mutation.
/// The phenotype retains its stable compilation; this metadata does not edit it or the banks.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuDevelopmentalPlasticity {
    periods: Option<Vec<CriticalPeriod>>,
    phenotype_hash: Option<alife_core::PhenotypeHash>,
    words: Vec<u32>,
}

impl Default for GpuDevelopmentalPlasticity {
    fn default() -> Self {
        Self {
            periods: None,
            phenotype_hash: None,
            words: vec![0, 0, 0, 0],
        }
    }
}

impl GpuDevelopmentalPlasticity {
    /// Refresh only when open periods or inherited ceilings change, not when age increments.
    pub fn update(
        &mut self,
        phenotype: &BrainPhenotype,
        development: &DevelopmentState,
        parameters: &PlasticityGenomeParameters,
    ) -> Result<bool, ScaffoldContractError> {
        development.validate_contract()?;
        parameters.validate_contract()?;
        let ceilings = [
            parameters.base_learning_rate().to_bits(),
            parameters.sleep_replay_rate().to_bits(),
            parameters.normalization_rate().to_bits(),
        ];
        if self.phenotype_hash == Some(phenotype.phenotype_hash())
            && self.periods.as_ref() == Some(&development.open_critical_periods)
            && self.words[1..4] == ceilings
        {
            return Ok(false);
        }
        let count = phenotype.projections().len();
        let mut words = vec![1.0_f32.to_bits(); 4 + count];
        words[0] = u32::try_from(count).map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
        words[1..4].copy_from_slice(&ceilings);
        // Route indices are canonical dense identities, unlike packed synapse spans.
        for (index, projection) in phenotype.projections().iter().enumerate() {
            if usize::from(projection.route_index()) != index {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            let bias = development
                .open_critical_periods
                .iter()
                .filter(|p| {
                    p.lobe == projection.source_lobe() || p.lobe == projection.target_lobe()
                })
                .map(|p| p.plasticity_bias.raw())
                .fold(0.0_f32, f32::max);
            words[4 + index] = (1.0 + bias).to_bits();
        }
        self.words = words;
        self.phenotype_hash = Some(phenotype.phenotype_hash());
        self.periods = Some(development.open_critical_periods.clone());
        Ok(true)
    }

    /// Exact transient GPU payload: route count, three ceilings, then route multipliers.
    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

/// Assemble exactly the transient waking row used by the production batch dispatch.
pub(crate) fn append_developmental_outcome(
    payload: &mut Vec<u32>,
    outcome: &crate::GpuOutcomeCreditRecord,
    development: &GpuDevelopmentalPlasticity,
) -> Result<u32, crate::GpuClosedLoopError> {
    let offset =
        u32::try_from(payload.len()).map_err(|_| crate::GpuClosedLoopError::CapacityExceeded)?;
    payload.extend_from_slice(outcome.words());
    payload.extend_from_slice(development.words());
    Ok(offset)
}

/// Append current-age metadata after the existing replay samples, preserving the replay journal.
pub(crate) fn append_sleep_development(
    payload: &mut Vec<u32>,
    sample_offset: u32,
    sample_count: u32,
    development: &GpuDevelopmentalPlasticity,
) -> Result<(), ScaffoldContractError> {
    let end = sample_offset
        .checked_add(sample_count)
        .ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if payload.len() != end as usize {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    payload.extend_from_slice(development.words());
    Ok(())
}
