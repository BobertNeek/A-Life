//! Submission-local sensitive-period metadata.
use alife_core::{
    BrainPhenotype, CriticalPeriod, DevelopmentState, PlasticityGenomeParameters, ScaffoldContractError, Validate,
};

/// Cached route factors and inherited rate ceilings for the age at actual mutation.
/// The phenotype retains its stable compilation; this metadata does not edit it or the banks.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuDevelopmentalPlasticity {
    periods: Option<Vec<CriticalPeriod>>,
    phenotype_hash: Option<alife_core::PhenotypeHash>,
    words: Vec<u32>,
    #[cfg(feature = "n4096-selective-plasticity")]
    selective: Option<SelectiveMask>,
}

impl Default for GpuDevelopmentalPlasticity {
    fn default() -> Self {
        Self {
            periods: None,
            phenotype_hash: None,
            words: vec![0, 0, 0, 0],
            #[cfg(feature = "n4096-selective-plasticity")]
            selective: None,
        }
    }
}

impl GpuDevelopmentalPlasticity {
    // Count, three rate ceilings, age and architecture per route, two global gains.
    pub(crate) const fn payload_words(routes: usize) -> usize {
        6 + 2 * routes
    }

    /// Architecturally determined gains apply even before a host has supplied
    /// its first age update. Keep them out of the saved receptor ABI.
    pub(crate) fn for_phenotype(phenotype: &BrainPhenotype) -> Self {
        let count = phenotype.projections().len();
        let mut words = vec![1.0_f32.to_bits(); Self::payload_words(count)];
        words[0] = count as u32;
        let plan = phenotype.cognitive_architecture();
        for (index, projection) in phenotype.projections().iter().enumerate() {
            words[4 + count + index] =
                plan.regional_learning_gain(projection.source_lobe(), projection.target_lobe()).to_bits();
        }
        words[4 + count * 2] = plan
            .regional_learning_gain(alife_core::LobeKind::ActionPlanning, alife_core::LobeKind::ActionPlanning)
            .to_bits();
        words[5 + count * 2] = plan.replay_learning_gain().to_bits();
        Self {
            periods: None,
            phenotype_hash: Some(phenotype.phenotype_hash()),
            words,
            #[cfg(feature = "n4096-selective-plasticity")]
            selective: None,
        }
    }

    /// CPU counterpart of developmental_plasticity_rate in closed_loop_abi.
    /// Lanes 1, 2, and 3 hold waking, replay, and normalization ceilings.
    pub fn effective_rate(&self, rate: f32, recurrent_route: Option<u16>, lane: usize) -> f32 {
        let count = self.words[0] as usize;
        if count == 0 {
            return rate;
        }
        let value = |index: usize| f32::from_bits(self.words[index]);
        let (capped, gain) = if let Some(route) = recurrent_route {
            let route = usize::from(route);
            ((rate * value(4 + route)).min(value(lane)), value(4 + count + route))
        } else {
            (rate, value(4 + count * 2))
        };
        let replay = if lane == 2 { value(5 + count * 2) } else { 1.0 };
        (capped * gain * replay).min(1.0)
    }

    /// Refresh only when open periods or inherited ceilings change, not when age increments.
    pub fn update(
        &mut self,
        phenotype: &BrainPhenotype,
        development: &DevelopmentState,
        parameters: &PlasticityGenomeParameters,
    ) -> Result<bool, ScaffoldContractError> {
        development.validate_contract()?;
        parameters.validate_contract()?;
        #[cfg(feature = "n4096-selective-plasticity")]
        if let Some(mask) = &self.selective {
            if self.phenotype_hash != Some(phenotype.phenotype_hash())
                || mask.genome != development.genome_id
                || mask.parameters != *parameters
                || development
                    .open_critical_periods
                    .iter()
                    .any(|period| !(period.opens_at..=period.closes_at).contains(&development.age_ticks))
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        let ceilings = [
            parameters.base_learning_rate().to_bits(),
            parameters.sleep_replay_rate().to_bits(),
            parameters.normalization_rate().to_bits(),
        ];
        if self.phenotype_hash == Some(phenotype.phenotype_hash())
            && self.periods.as_ref() == Some(&development.open_critical_periods)
            && self.words[1..4] == ceilings
        {
            #[cfg(feature = "n4096-selective-plasticity")]
            if let Some(mask) = &mut self.selective {
                let next = development.maturation.raw().to_bits();
                return Ok(std::mem::replace(&mut mask.maturation, next) != next);
            }
            return Ok(false);
        }
        let mut words = Self::for_phenotype(phenotype).words;
        words[1..4].copy_from_slice(&ceilings);
        // Route indices are canonical dense identities, unlike packed synapse spans.
        for (index, projection) in phenotype.projections().iter().enumerate() {
            if usize::from(projection.route_index()) != index {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            let bias = development
                .open_critical_periods
                .iter()
                .filter(|p| p.lobe == projection.source_lobe() || p.lobe == projection.target_lobe())
                .map(|p| p.plasticity_bias.raw())
                .fold(0.0_f32, f32::max);
            words[4 + index] = (1.0 + bias).to_bits();
        }
        self.words = words;
        self.phenotype_hash = Some(phenotype.phenotype_hash());
        self.periods = Some(development.open_critical_periods.clone());
        #[cfg(feature = "n4096-selective-plasticity")]
        if let Some(mask) = &mut self.selective {
            mask.maturation = development.maturation.raw().to_bits();
        }
        Ok(true)
    }

    /// Route count, three ceilings, one age multiplier per route, one
    /// architectural gain per route, decoder gain, then replay gain.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    fn append_to(&self, payload: &mut Vec<u32>) {
        #[cfg(feature = "n4096-selective-plasticity")]
        let start = payload.len();
        payload.extend_from_slice(self.words());
        #[cfg(feature = "n4096-selective-plasticity")]
        if let Some(mask) = &self.selective {
            payload[start] |= 0x5153_0000;
            payload.push(mask.maturation);
            payload.extend_from_slice(&mask.packed);
        }
    }
}

#[cfg(feature = "n4096-selective-plasticity")]
#[derive(Debug, Clone, PartialEq)]
struct SelectiveMask {
    genome: alife_core::GenomeId,
    parameters: PlasticityGenomeParameters,
    maturation: u32,
    packed: std::sync::Arc<[u32]>,
}

#[cfg(feature = "n4096-selective-plasticity")]
impl GpuDevelopmentalPlasticity {
    pub(crate) const SELECTIVE_WORDS: usize = 1 + 65_536 / 8;

    pub(crate) fn is_selective(&self) -> bool {
        self.selective.is_some()
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn invalidate_first_stratum(&mut self) -> Result<(), ScaffoldContractError> {
        let mask = self.selective.as_mut().ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
        std::sync::Arc::make_mut(&mut mask.packed)[0] &= !0xf;
        Ok(())
    }

    pub(crate) fn for_research(
        plan: &alife_core::phenotype::selective_plasticity::SelectivePlasticityPlan,
        development: &DevelopmentState,
    ) -> Result<Self, ScaffoldContractError> {
        use alife_core::phenotype::selective_plasticity::PlasticityStratum;
        use ScaffoldContractError::GpuLayoutMismatch;
        let phenotype = plan.phenotype();
        let parameters = plan.parameters_for(development.genome_id)?;
        let upload = crate::GpuPhenotypeUpload::try_from(phenotype).map_err(|_| GpuLayoutMismatch)?;
        if plan.strata().len() != 65_536 || upload.canonical_to_local_synapse.len() != plan.strata().len() {
            return Err(GpuLayoutMismatch);
        }
        // One-hot nibbles make missing rows and single-bit corruption invalid.
        // The immutable upload is CSR-sorted, unlike the growth receipt.
        let mut packed = vec![0u32; Self::SELECTIVE_WORDS - 1];
        for (&local, stratum) in upload.canonical_to_local_synapse.iter().zip(plan.strata()) {
            let word = packed.get_mut(local as usize / 8).ok_or(GpuLayoutMismatch)?;
            let shift = (local % 8) * 4;
            if (*word >> shift) & 15 != 0 {
                return Err(GpuLayoutMismatch);
            }
            *word |= match stratum {
                PlasticityStratum::Protected => 1,
                PlasticityStratum::Inherited => 2,
                PlasticityStratum::Reserve => 4,
            } << shift;
        }
        let mut value = Self::for_phenotype(phenotype);
        value.selective = Some(SelectiveMask {
            genome: development.genome_id,
            parameters: *parameters,
            maturation: development.maturation.raw().to_bits(),
            packed: packed.into(),
        });
        value.update(phenotype, development, parameters)?;
        Ok(value)
    }
}

/// Assemble exactly the transient waking row used by the production batch dispatch.
pub(crate) fn append_developmental_outcome(
    payload: &mut Vec<u32>,
    outcome: &crate::GpuOutcomeCreditRecord,
    development: &GpuDevelopmentalPlasticity,
) -> Result<u32, crate::GpuClosedLoopError> {
    let offset = u32::try_from(payload.len()).map_err(|_| crate::GpuClosedLoopError::CapacityExceeded)?;
    payload.extend_from_slice(outcome.words());
    development.append_to(payload);
    Ok(offset)
}

/// Append current-age metadata after the existing replay samples, preserving the replay journal.
pub(crate) fn append_sleep_development(
    payload: &mut Vec<u32>,
    sample_offset: u32,
    sample_count: u32,
    development: &GpuDevelopmentalPlasticity,
) -> Result<(), ScaffoldContractError> {
    let end = sample_offset.checked_add(sample_count).ok_or(ScaffoldContractError::ConsolidationGenerationMismatch)?;
    if payload.len() != end as usize {
        return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
    }
    development.append_to(payload);
    Ok(())
}
