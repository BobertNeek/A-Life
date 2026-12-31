//! Submission-local sensitive-period metadata.
use alife_core::{
    BrainPhenotype, ContractError, CriticalPeriod, DevelopmentState, PlasticityGenomeParameters, Validate,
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
        Self { periods: None, phenotype_hash: None, words: vec![0, 0, 0, 0] }
    }
}

impl GpuDevelopmentalPlasticity {
    // Count, three rate ceilings, age and architecture per route, two global gains.
    pub(crate) const fn payload_words(routes: usize) -> usize {
        6 + 2 * routes
    }

    pub(crate) fn for_phenotype(phenotype: &BrainPhenotype) -> Self {
        let count = phenotype.projections().len();
        let mut words = vec![1.0_f32.to_bits(); Self::payload_words(count)];
        words[0] = count as u32;
        let plan = phenotype.cognitive_architecture();
        for (i, p) in phenotype.projections().iter().enumerate() {
            words[4 + count + i] = plan.regional_learning_gain(p.source_lobe(), p.target_lobe()).to_bits();
        }
        words[4 + count * 2] = plan
            .regional_learning_gain(alife_core::LobeKind::ActionPlanning, alife_core::LobeKind::ActionPlanning)
            .to_bits();
        words[5 + count * 2] = plan.replay_learning_gain().to_bits();
        Self { periods: None, phenotype_hash: Some(phenotype.phenotype_hash()), words }
    }

    /// CPU counterpart of developmental_plasticity_rate in closed_loop_abi.
    /// Lanes 1, 2, and 3 hold waking, replay, and normalization ceilings.
    pub fn effective_rate(&self, rate: f32, recurrent_route: Option<u16>, lane: usize) -> f32 {
        let count = self.words[0] as usize;
        if count == 0 {
            return rate;
        }
        let val = |i: usize| f32::from_bits(self.words[i]);
        let (capped, gain) = match recurrent_route {
            Some(r) => ((rate * val(4 + usize::from(r))).min(val(lane)), val(4 + count + usize::from(r))),
            None => (rate, val(4 + count * 2)),
        };
        let replay = if lane == 2 { val(5 + count * 2) } else { 1.0 };
        (capped * gain * replay).min(1.0)
    }

    /// Refresh only when open periods or inherited ceilings change, not when age increments.
    pub fn update(
        &mut self,
        phenotype: &BrainPhenotype,
        development: &DevelopmentState,
        parameters: &PlasticityGenomeParameters,
    ) -> alife_core::ContractResult<bool> {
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
        let mut words = Self::for_phenotype(phenotype).words;
        words[1..4].copy_from_slice(&ceilings);
        for (i, p) in phenotype.projections().iter().enumerate() {
            bail_if!(usize::from(p.route_index()) != i, ContractError::PhenotypeCompile);
            let bias = development
                .open_critical_periods
                .iter()
                .filter(|c| c.lobe == p.source_lobe() || c.lobe == p.target_lobe())
                .map(|c| c.plasticity_bias.raw())
                .fold(0.0_f32, f32::max);
            words[4 + i] = (1.0 + bias).to_bits();
        }
        self.words = words;
        self.phenotype_hash = Some(phenotype.phenotype_hash());
        self.periods = Some(development.open_critical_periods.clone());
        Ok(true)
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

pub(crate) fn append_developmental_outcome(
    payload: &mut Vec<u32>,
    outcome: &crate::GpuOutcomeCreditRecord,
    development: &GpuDevelopmentalPlasticity,
) -> Result<u32, crate::GpuClosedLoopError> {
    let offset = u32::try_from(payload.len()).map_err(|_| crate::GpuClosedLoopError::CapacityExceeded)?;
    payload.extend_from_slice(outcome.words());
    payload.extend_from_slice(development.words());
    Ok(offset)
}

pub(crate) fn append_sleep_development(
    payload: &mut Vec<u32>,
    sample_offset: u32,
    sample_count: u32,
    development: &GpuDevelopmentalPlasticity,
) -> alife_core::ContractResult<()> {
    let end = sample_offset.checked_add(sample_count).ok_or(ContractError::ConsolidationGenerationMismatch)?;
    bail_if!(payload.len() != end as usize, ContractError::ConsolidationGenerationMismatch);
    payload.extend_from_slice(development.words());
    Ok(())
}
