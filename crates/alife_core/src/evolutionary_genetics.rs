//! Diploid genomes, chromosomes, and allele expression.

mod prenatal;
pub use prenatal::{PrenatalCheck, PrenatalCircuit};

use serde::{Deserialize, Serialize};

use crate::{
    validate_finite, BiochemicalPhenotype, BrainCapacityClass, BrainClassId, BrainGenome, ContractError,
    ContractError::{IncompatibleGeneticClass, InvalidGeneticBounds},
    ContractResult, CriticalPeriod, CrossoverPolicy, DevelopmentStage, DevelopmentState, DevelopmentalMilestone,
    DevelopmentalSchedule, EndocrineProfile, EndocrineSnapshot, GenomeId, HomeostaticParameters, InheritancePolicy,
    InnatePriorityGenes, LanguageTokenId, LineageId, LobeKind, LobeRatioOverride, LobeRatioPlan, MotorAffordanceGene,
    MotorAffordanceKind, MutationRates, NormalizedScalar, ProjectionPlasticityMask, SchemaKind, SensorChannelGene,
    SensorChannelKind, SensorLayoutGene, Tick, Validate,
};

pub const CREATURE_GENOME_SCHEMA_VERSION: u16 = 3;
pub const MAX_CROSSOVER_SEGMENTS: u8 = 8;
pub const MAX_MUTATION_DELTA: f32 = 0.25;
pub const KIN_SCENT_CHANNELS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KinScentLoci {
    pub maternal: [f32; KIN_SCENT_CHANNELS],
    pub paternal: [f32; KIN_SCENT_CHANNELS],
}

impl KinScentLoci {
    pub fn new(maternal: [f32; KIN_SCENT_CHANNELS], paternal: [f32; KIN_SCENT_CHANNELS]) -> ContractResult<Self> {
        Self { maternal, paternal }.validated()
    }
    pub fn homozygous(signature: [f32; KIN_SCENT_CHANNELS]) -> ContractResult<Self> {
        Self::new(signature, signature)
    }
    pub fn expressed(&self) -> [f32; KIN_SCENT_CHANNELS] {
        std::array::from_fn(|i| ((self.maternal[i] + self.paternal[i]) * 0.5).clamp(0.0, 1.0))
    }
    pub fn similarity(a: [f32; KIN_SCENT_CHANNELS], b: [f32; KIN_SCENT_CHANNELS]) -> f32 {
        let diff: f32 = (0..KIN_SCENT_CHANNELS).map(|i| (a[i] - b[i]).abs()).sum();
        (1.0 - diff / KIN_SCENT_CHANNELS as f32).clamp(0.0, 1.0)
    }
}

impl Validate for KinScentLoci {
    fn validate_contract(&self) -> ContractResult<()> {
        for &value in self.maternal.iter().chain(&self.paternal) {
            validate_finite(value)?;
            bail_if!(!(0.0..=1.0).contains(&value), InvalidGeneticBounds);
        }
        Ok(())
    }
}

const SHARED_MUTATION_BUDGET: usize = 4096;
pub const MAX_MUTATION_RECORDS: usize = SHARED_MUTATION_BUDGET + 2 * KIN_SCENT_CHANNELS;

const N2048_SENSORY_NEUTRAL_BAND: (f32, f32) = (0.20, 0.23);
const N2048_ASSOCIATION_NEUTRAL_BAND: (f32, f32) = (0.26, 0.30);
const N2048_WORKING_MEMORY_NEUTRAL_BAND: (f32, f32) = (0.10, 0.13);
const N2048_CONNECTIVITY_NEUTRAL_BAND: (f32, f32) = (0.45, 0.52);
const HEBBIAN_PLASTICITY_THRESHOLD: f32 = 0.10;
const N2048_FOUNDER_RECEPTOR_SENSITIVITY_BAND: (f32, f32) = (0.50, 0.58);
const BRAIN_MOTOR_HEAD_WIDTH_LOCUS: u16 = 69;
const N2048_MOTOR_HEAD_WIDTH_MUTATION_FLOOR: f32 = 8.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContinuousLocus {
    pub maternal: f32,
    pub paternal: f32,
    pub lower: f32,
    pub upper: f32,
    pub maternal_weight: f32,
}

impl ContinuousLocus {
    pub fn midpoint_value(maternal: f32, paternal: f32) -> f32 {
        maternal.mul_add(0.5, paternal * 0.5)
    }
    pub fn mean(maternal: f32, paternal: f32) -> ContractResult<Self> {
        Self::with_bounds(maternal, paternal, 0.0, 1.0, 0.5)
    }
    pub fn with_bounds(
        maternal: f32,
        paternal: f32,
        lower: f32,
        upper: f32,
        maternal_weight: f32,
    ) -> ContractResult<Self> {
        Self { maternal, paternal, lower, upper, maternal_weight }.validated()
    }
    pub fn expressed(self) -> ContractResult<f32> {
        self.validate_contract()?;
        let value = self.maternal.mul_add(self.maternal_weight, self.paternal * (1.0 - self.maternal_weight));
        validate_finite(value)?;
        bail_if!(!(self.lower..=self.upper).contains(&value), InvalidGeneticBounds);
        Ok(value)
    }
}

impl Validate for ContinuousLocus {
    fn validate_contract(&self) -> ContractResult<()> {
        for v in [self.maternal, self.paternal, self.lower, self.upper, self.maternal_weight] {
            validate_finite(v)?;
        }
        crate::reject_if(
            self.lower >= self.upper
                || !(self.lower..=self.upper).contains(&self.maternal)
                || !(self.lower..=self.upper).contains(&self.paternal)
                || !(0.0..1.0).contains(&self.maternal_weight),
            InvalidGeneticBounds,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlleleDominance {
    Recessive,
    Dominant,
    Codominant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteAllele<T> {
    pub value: T,
    pub dominance: AlleleDominance,
}

impl<T> DiscreteAllele<T> {
    pub const fn new(value: T, dominance: AlleleDominance) -> Self {
        Self { value, dominance }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteLocus<T> {
    pub maternal: DiscreteAllele<T>,
    pub paternal: DiscreteAllele<T>,
}

impl<T> DiscreteLocus<T> {
    pub const fn new(maternal: DiscreteAllele<T>, paternal: DiscreteAllele<T>) -> Self {
        Self { maternal, paternal }
    }
}

impl<T: Copy + PartialEq> DiscreteLocus<T> {
    pub fn expressed(self) -> DiscreteExpression<T> {
        if self.maternal.value == self.paternal.value {
            return DiscreteExpression::Single(self.maternal.value);
        }
        if self.maternal.dominance == AlleleDominance::Codominant
            || self.paternal.dominance == AlleleDominance::Codominant
        {
            return DiscreteExpression::Codominant(self.maternal.value, self.paternal.value);
        }
        match (self.maternal.dominance, self.paternal.dominance) {
            (AlleleDominance::Dominant, AlleleDominance::Recessive) => DiscreteExpression::Single(self.maternal.value),
            (AlleleDominance::Recessive, AlleleDominance::Dominant) => DiscreteExpression::Single(self.paternal.value),
            _ => DiscreteExpression::Codominant(self.maternal.value, self.paternal.value),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteExpression<T> {
    Single(T),
    Codominant(T, T),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyFrame {
    Light,
    Balanced,
    Sturdy,
}

impl BodyFrame {
    pub fn bulk(self) -> f32 {
        match self {
            Self::Light => -1.0,
            Self::Balanced => 0.0,
            Self::Sturdy => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatePreference {
    Novelty,
    Similarity,
    Health,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StarterVocabularyProfile {
    Minimal,
    Foraging,
    Social,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChromosomeKind {
    Body,
    Brain,
    Chemistry,
    Development,
    Reproduction,
    Predisposition,
    KinScent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlleleSide {
    Maternal,
    Paternal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromosomeRecombinationRecord {
    pub chromosome: ChromosomeKind,
    pub maternal_segments: u8,
    pub paternal_segments: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MutationRecord {
    Continuous {
        chromosome: ChromosomeKind,
        locus_index: u16,
        allele: AlleleSide,
        before: f32,
        after: f32,
        lower: f32,
        upper: f32,
    },
    Discrete {
        chromosome: ChromosomeKind,
        locus_index: u16,
        allele: AlleleSide,
        before: u16,
        after: u16,
    },
    GeneticWeight {
        index: u16,
        before: f32,
        after: f32,
    },
}

impl MutationRecord {
    pub(crate) fn is_kin_scent(&self) -> bool {
        matches!(self, Self::Continuous { chromosome: ChromosomeKind::KinScent, .. })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneticLineageProvenance {
    pub conception_seed: u64,
    pub ordinary_birth: bool,
    pub recombination: Vec<ChromosomeRecombinationRecord>,
    pub mutations: Vec<MutationRecord>,
}

impl GeneticLineageProvenance {
    pub fn kin_scent_mutations(&self) -> impl Iterator<Item = &MutationRecord> {
        self.mutations.iter().filter(|r| r.is_kin_scent())
    }
    fn founder(seed: u64) -> Self {
        Self { conception_seed: seed, ordinary_birth: false, recombination: Vec::new(), mutations: Vec::new() }
    }
}

impl Validate for GeneticLineageProvenance {
    fn validate_contract(&self) -> ContractResult<()> {
        let err = ContractError::MutationOverflow;
        bail_if!(
            self.conception_seed == 0
                || self.mutations.len() > MAX_MUTATION_RECORDS
                || (self.ordinary_birth && self.recombination.len() != 6)
                || (!self.ordinary_birth && (!self.recombination.is_empty() || !self.mutations.is_empty())),
            err,
        );
        let mut seen = [false; 6];
        for r in &self.recombination {
            let idx = match r.chromosome {
                ChromosomeKind::Body => 0,
                ChromosomeKind::Brain => 1,
                ChromosomeKind::Chemistry => 2,
                ChromosomeKind::Development => 3,
                ChromosomeKind::Reproduction => 4,
                ChromosomeKind::Predisposition => 5,
                ChromosomeKind::KinScent => return Err(err),
            };
            bail_if!(
                r.maternal_segments == 0
                    || r.paternal_segments == 0
                    || r.maternal_segments > MAX_CROSSOVER_SEGMENTS
                    || r.paternal_segments > MAX_CROSSOVER_SEGMENTS
                    || seen[idx],
                err,
            );
            seen[idx] = true;
        }
        let mut seen_scent = [[false; KIN_SCENT_CHANNELS]; 2];
        let mut shared = self.mutations.len();
        for r in &self.mutations {
            match *r {
                MutationRecord::Continuous { chromosome, locus_index, allele, before, after, lower, upper } => {
                    for v in [before, after, lower, upper] {
                        validate_finite(v)?;
                    }
                    bail_if!(
                        lower >= upper
                            || !(lower..=upper).contains(&before)
                            || !(lower..=upper).contains(&after)
                            || before == after,
                        err
                    );
                    if chromosome == ChromosomeKind::KinScent {
                        let side = usize::from(matches!(allele, AlleleSide::Paternal));
                        let ch = usize::from(locus_index);
                        bail_if!(lower != 0.0 || upper != 1.0 || ch >= KIN_SCENT_CHANNELS || seen_scent[side][ch], err);
                        seen_scent[side][ch] = true;
                        shared -= 1;
                    }
                }
                MutationRecord::Discrete { chromosome, before, after, .. } => {
                    bail_if!(before == after || chromosome == ChromosomeKind::KinScent, err);
                }
                MutationRecord::GeneticWeight { index, before, after } => {
                    validate_finite(before)?;
                    validate_finite(after)?;
                    bail_if!(usize::from(index) >= 32_768 || before.to_bits() == after.to_bits(), err);
                }
            }
        }
        crate::reject_if(shared > SHARED_MUTATION_BUDGET, err)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyChromosome {
    pub size: ContinuousLocus,
    pub metabolic_efficiency: ContinuousLocus,
    #[serde(default = "legacy_metabolic_turnover", skip_serializing_if = "is_legacy_metabolic_turnover")]
    pub metabolic_turnover_log2: ContinuousLocus,
    pub sensory_acuity: ContinuousLocus,
    pub movement_efficiency: ContinuousLocus,
    pub lifespan: ContinuousLocus,
    pub injury_resistance: ContinuousLocus,
    pub temperature_tolerance: ContinuousLocus,
    pub appearance_hue: ContinuousLocus,
    pub frame: DiscreteLocus<BodyFrame>,
}

impl Validate for BodyChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.metabolic_turnover_log2.lower != -10.0 || self.metabolic_turnover_log2.upper != 0.0,
            InvalidGeneticBounds,
        );
        validate_loci(&[
            &self.size,
            &self.metabolic_efficiency,
            &self.metabolic_turnover_log2,
            &self.sensory_acuity,
            &self.movement_efficiency,
            &self.lifespan,
            &self.injury_resistance,
            &self.temperature_tolerance,
            &self.appearance_hue,
        ])
    }
}

fn legacy_metabolic_turnover() -> ContinuousLocus {
    ContinuousLocus { maternal: 0.0, paternal: 0.0, lower: -10.0, upper: 0.0, maternal_weight: 0.5 }
}
fn is_legacy_metabolic_turnover(v: &ContinuousLocus) -> bool {
    *v == legacy_metabolic_turnover()
}
fn legacy_turnover_rate() -> f32 {
    1.0
}
fn is_legacy_turnover_rate(v: &f32) -> bool {
    *v == 1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainConstructionChromosome {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n2048_germline_branches: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "crate::dendritic::option_arc_wiring_serde")]
    pub inherited_wiring: Option<std::sync::Arc<crate::dendritic::InheritedNeuralWiring>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episodic_capacity_log2: Option<ContinuousLocus>,
    #[serde(
        default = "crate::genome::legacy_distance_gain",
        skip_serializing_if = "crate::genome::is_legacy_distance_gain"
    )]
    pub maternal_distance_gain: f32,
    #[serde(
        default = "crate::genome::legacy_distance_gain",
        skip_serializing_if = "crate::genome::is_legacy_distance_gain"
    )]
    pub paternal_distance_gain: f32,
    pub maternal_architecture: crate::genome::CognitiveArchitectureGenomeParameters,
    pub paternal_architecture: crate::genome::CognitiveArchitectureGenomeParameters,
    pub maternal_learning: crate::PlasticityGenomeParameters,
    pub paternal_learning: crate::PlasticityGenomeParameters,
}

impl Default for BrainConstructionChromosome {
    fn default() -> Self {
        Self {
            n2048_germline_branches: None,
            inherited_wiring: None,
            episodic_capacity_log2: None,
            maternal_distance_gain: 1.0,
            paternal_distance_gain: 1.0,
            maternal_architecture: crate::genome::CognitiveArchitectureGenomeParameters::canonical_default(),
            paternal_architecture: crate::genome::CognitiveArchitectureGenomeParameters::canonical_default(),
            maternal_learning: crate::PlasticityGenomeParameters::canonical_default(),
            paternal_learning: crate::PlasticityGenomeParameters::canonical_default(),
        }
    }
}

impl BrainConstructionChromosome {
    fn memory_locus(capacity: u32) -> ContractResult<ContinuousLocus> {
        let value = (capacity as f32).log2();
        ContinuousLocus::with_bounds(
            value,
            value,
            (crate::MEMORY_RECALL_TOP_K as f32).log2(),
            (crate::MEMORY_BANK_MAX_CAPACITY as f32).log2(),
            0.5,
        )
    }
    pub fn set_episodic_capacity(&mut self, capacity: u32) -> ContractResult<()> {
        self.episodic_capacity_log2 = Some(Self::memory_locus(capacity)?);
        Ok(())
    }
    pub fn episodic_capacity(&self) -> ContractResult<u32> {
        match self.episodic_capacity_log2 {
            None => Ok(crate::NeuralAllocationV1::default().episodic_capacity),
            Some(locus) => {
                let r = Self::memory_locus(256)?;
                bail_if!(locus.lower != r.lower || locus.upper != r.upper, InvalidGeneticBounds);
                Ok((f64::from(locus.expressed()?).exp2().round() as u32).min(crate::MEMORY_BANK_MAX_CAPACITY as u32))
            }
        }
    }
    fn is_default(&self) -> bool {
        self == &Self::default()
    }
    fn validate(&self) -> ContractResult<()> {
        self.episodic_capacity()?;
        crate::genome::validate_distance_gain(self.maternal_distance_gain)?;
        crate::genome::validate_distance_gain(self.paternal_distance_gain)?;
        self.maternal_architecture.validate_contract()?;
        self.paternal_architecture.validate_contract()?;
        self.maternal_learning.validate_contract()?;
        self.paternal_learning.validate_contract()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainChromosome {
    #[serde(default, skip_serializing_if = "BrainConstructionChromosome::is_default")]
    pub construction: BrainConstructionChromosome,
    pub brain_class: DiscreteLocus<BrainClassId>,
    pub sensory_lobe_ratio: ContinuousLocus,
    pub association_lobe_ratio: ContinuousLocus,
    pub working_memory_ratio: ContinuousLocus,
    pub connectivity_density: ContinuousLocus,
    pub plasticity: ContinuousLocus,
    pub receptor_sensitivity: ContinuousLocus,
    #[serde(rename = "genetic_weight_bias", alias = "genetic_weight_variation")]
    pub genetic_weight_variation: ContinuousLocus,
}

impl BrainChromosome {
    pub fn inherit_allocation(&mut self, plan: crate::NeuralAllocationV1) -> ContractResult<()> {
        use crate::NeuralAllocationV1 as A;
        plan.validate_for_class(self.expressed_brain_class()?)?;
        if plan.episodic_capacity != A::default().episodic_capacity {
            self.construction.set_episodic_capacity(plan.episodic_capacity)?;
        }
        for (gene, count, (low, high), limit) in [
            (&mut self.sensory_lobe_ratio, plan.sensory, N2048_SENSORY_NEUTRAL_BAND, A::SITES_PER_REGION),
            (&mut self.association_lobe_ratio, plan.association, N2048_ASSOCIATION_NEUTRAL_BAND, A::SITES_PER_REGION),
            (
                &mut self.working_memory_ratio,
                plan.working_context,
                N2048_WORKING_MEMORY_NEUTRAL_BAND,
                A::SITES_PER_REGION,
            ),
            (&mut self.connectivity_density, plan.recurrent_edges, N2048_CONNECTIVITY_NEUTRAL_BAND, A::DENSITY_EDGES),
        ] {
            if count != 0 {
                let frac = (f32::from(count.unsigned_abs()) - 0.5) / f32::from(limit);
                let v = if count > 0 { high + frac * (1.0 - high) } else { low * (1.0 - frac) };
                *gene = ContinuousLocus::mean(v, v)?;
            }
        }
        Ok(())
    }
    pub fn neural_allocation(&self) -> ContractResult<crate::NeuralAllocationV1> {
        use crate::NeuralAllocationV1 as A;
        let mut plan = A { episodic_capacity: self.construction.episodic_capacity()?, ..A::default() };
        if self.construction.n2048_germline_branches.is_some() {
            let change = |gene: ContinuousLocus, (low, high): (f32, f32), limit: i16| {
                let dose = |v: f32| if v < low { (v - low) / low } else { (v - high).max(0.0) / (1.0 - high) };
                let v = dose(gene.maternal)
                    .mul_add(gene.maternal_weight, dose(gene.paternal) * (1.0 - gene.maternal_weight));
                (v * f32::from(limit)).abs().ceil().copysign(v) as i16
            };
            plan.sensory = change(self.sensory_lobe_ratio, N2048_SENSORY_NEUTRAL_BAND, A::SITES_PER_REGION);
            plan.association = change(self.association_lobe_ratio, N2048_ASSOCIATION_NEUTRAL_BAND, A::SITES_PER_REGION);
            plan.working_context =
                change(self.working_memory_ratio, N2048_WORKING_MEMORY_NEUTRAL_BAND, A::SITES_PER_REGION);
            plan.recurrent_edges = change(self.connectivity_density, N2048_CONNECTIVITY_NEUTRAL_BAND, A::DENSITY_EDGES);
        }
        plan.validate_for_class(self.expressed_brain_class()?)?;
        Ok(plan)
    }
    pub fn expressed_brain_class(&self) -> ContractResult<BrainClassId> {
        match self.brain_class.expressed() {
            DiscreteExpression::Single(id) => {
                BrainCapacityClass::production_for_id(id)?;
                Ok(id)
            }
            DiscreteExpression::Codominant(_, _) => Err(IncompatibleGeneticClass),
        }
    }
    fn expressed_architecture(
        &self,
        seed: u64,
        class: BrainClassId,
        allocation: &mut crate::NeuralAllocationV1,
    ) -> ContractResult<crate::genome::CognitiveArchitectureGenomeParameters> {
        let c = &self.construction;
        let (layout, other) = if seed & 1 == 0 {
            (&c.maternal_architecture, &c.paternal_architecture)
        } else {
            (&c.paternal_architecture, &c.maternal_architecture)
        };
        let arch = layout.map_inherited_parameters(other, class, |_, a, b, _, _| Ok((a + b) * 0.5))?;
        match c.n2048_germline_branches {
            Some(req) => arch.fit_n2048_germline(
                req,
                c.inherited_wiring.as_ref().map_or(0, |w| w.vnext_sparse_edges.len()),
                allocation,
            ),
            None => Ok(arch),
        }
    }
    fn expressed_learning(&self, seed: u64) -> ContractResult<crate::PlasticityGenomeParameters> {
        let (left, right) = (&self.construction.maternal_learning, &self.construction.paternal_learning);
        let learning = left.map_inherited_parameters(right, |_, a, b, _, _| Ok((a + b) * 0.5))?;
        Ok(learning.with_inherited_decoder_policies_from(if seed & 1 == 0 { left } else { right }))
    }
}

impl Validate for BrainChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        self.construction.validate()?;
        if let Some(wiring) = &self.construction.inherited_wiring {
            let req = self.construction.n2048_germline_branches.ok_or(IncompatibleGeneticClass)?;
            wiring.validate(self.expressed_brain_class()?, req)?;
            bail_if!(wiring.dendritic_branches.branches().len() != usize::from(req), IncompatibleGeneticClass);
        }
        if let Some(req) = self.construction.n2048_germline_branches {
            bail_if!(
                self.expressed_brain_class()? != BrainCapacityClass::N2048_ID
                    || usize::from(req) > crate::dendritic::MAX_DENDRITIC_BRANCHES,
                IncompatibleGeneticClass,
            );
        }
        BrainCapacityClass::production_for_id(self.brain_class.maternal.value)?;
        BrainCapacityClass::production_for_id(self.brain_class.paternal.value)?;
        self.expressed_brain_class()?;
        validate_loci(&[
            &self.sensory_lobe_ratio,
            &self.association_lobe_ratio,
            &self.working_memory_ratio,
            &self.connectivity_density,
            &self.plasticity,
            &self.receptor_sensitivity,
            &self.genetic_weight_variation,
        ])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChemistryChromosome {
    pub graph: BiochemicalGraphChromosome,
    pub stress_baseline: ContinuousLocus,
    pub reward_sensitivity: ContinuousLocus,
    pub bonding_sensitivity: ContinuousLocus,
    pub hormone_production: ContinuousLocus,
    pub hormone_decay: ContinuousLocus,
    pub hunger_threshold: ContinuousLocus,
    pub fatigue_threshold: ContinuousLocus,
    pub sleep_threshold: ContinuousLocus,
    pub reproductive_threshold: ContinuousLocus,
    pub brain_atp_efficiency: ContinuousLocus,
}

impl Validate for ChemistryChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        self.graph.validate_contract()?;
        validate_loci(&[
            &self.stress_baseline,
            &self.reward_sensitivity,
            &self.bonding_sensitivity,
            &self.hormone_production,
            &self.hormone_decay,
            &self.hunger_threshold,
            &self.fatigue_threshold,
            &self.sleep_threshold,
            &self.reproductive_threshold,
            &self.brain_atp_efficiency,
        ])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiochemicalGraphChromosome {
    maternal: BiochemicalPhenotype,
    paternal: BiochemicalPhenotype,
    expressed_homolog: AlleleSide,
}

macro_rules! delegate_homolog_ops {
    (owned: $($name:ident),+ $(,)?) => {
        $(pub fn $name(self, side: AlleleSide) -> Result<Self, ContractError> {
            self.map_homolog(side, |h| h.clone().$name())
        })+
    };
    (ref_args: $($name:ident($($arg:ident: $ty:ty),+)),+ $(,)?) => {
        $(pub fn $name(self, side: AlleleSide, $($arg: $ty),+) -> Result<Self, ContractError> {
            self.map_homolog(side, |h| h.$name($($arg),+))
        })+
    };
}

impl BiochemicalGraphChromosome {
    pub fn calibrate_founder_signals(&mut self) -> ContractResult<()> {
        self.maternal.calibrate_continuous_signals()?;
        self.paternal.calibrate_continuous_signals()?;
        self.validate_contract()
    }
    fn map_homolog(
        mut self,
        side: AlleleSide,
        f: impl FnOnce(&BiochemicalPhenotype) -> ContractResult<BiochemicalPhenotype>,
    ) -> ContractResult<Self> {
        let h = match side {
            AlleleSide::Maternal => &mut self.maternal,
            AlleleSide::Paternal => &mut self.paternal,
        };
        *h = f(h)?;
        self.validated()
    }
    delegate_homolog_ops!(owned:
        with_health_distress, with_play_stimulation, with_social_disapproval_v1,
        with_player_reward, with_waking_recovery, with_recovery_timescale_v1, with_awake_rest_recovery_v1,
    );
    delegate_homolog_ops!(ref_args:
        with_value_profile(profile: crate::chemistry::BiologicalValueProfile),
        with_reaction_rate(reaction_index: usize, rate: f32),
        with_emitter_expression_floor(emitter_index: usize, floor: f32),
        with_emitter_gain(emitter_index: usize, gain: f32),
        with_receptor_nominal(receptor_index: usize, nominal: f32),
    );
    pub fn new(
        maternal: BiochemicalPhenotype,
        paternal: BiochemicalPhenotype,
        expressed_homolog: AlleleSide,
    ) -> ContractResult<Self> {
        Self { maternal, paternal, expressed_homolog }.validated()
    }
    pub fn expressed(&self) -> &BiochemicalPhenotype {
        match self.expressed_homolog {
            AlleleSide::Maternal => &self.maternal,
            AlleleSide::Paternal => &self.paternal,
        }
    }
}

impl Validate for BiochemicalGraphChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        self.maternal.validate_contract()?;
        self.paternal.validate_contract()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentChromosome {
    pub maturation_rate: ContinuousLocus,
    pub puberty_onset: ContinuousLocus,
    pub sensor_activation: ContinuousLocus,
    pub lobe_activation: ContinuousLocus,
    pub biochemical_activation: ContinuousLocus,
    pub critical_period_open: ContinuousLocus,
    pub critical_period_close: ContinuousLocus,
    pub migration_checkpoint: ContinuousLocus,
}

impl Validate for DevelopmentChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_loci(&[
            &self.maturation_rate,
            &self.puberty_onset,
            &self.sensor_activation,
            &self.lobe_activation,
            &self.biochemical_activation,
            &self.critical_period_open,
            &self.critical_period_close,
            &self.migration_checkpoint,
        ])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReproductionChromosome {
    pub fertility: ContinuousLocus,
    pub crossover_probability: ContinuousLocus,
    pub max_crossover_segments: ContinuousLocus,
    pub mutation_rate: ContinuousLocus,
    pub discrete_mutation_rate: ContinuousLocus,
    pub max_mutation_delta: ContinuousLocus,
    pub parental_investment: ContinuousLocus,
    pub mate_preference: DiscreteLocus<MatePreference>,
}

impl Validate for ReproductionChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_loci(&[
            &self.fertility,
            &self.crossover_probability,
            &self.max_crossover_segments,
            &self.mutation_rate,
            &self.discrete_mutation_rate,
            &self.max_mutation_delta,
            &self.parental_investment,
        ])?;
        crate::reject_if(self.max_mutation_delta.expressed()? > MAX_MUTATION_DELTA, ContractError::MutationOverflow)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredispositionChromosome {
    pub starter_vocabulary: DiscreteLocus<StarterVocabularyProfile>,
    pub reflex_strength: ContinuousLocus,
    pub food_attraction: ContinuousLocus,
    pub hazard_aversion: ContinuousLocus,
    pub social_attention: ContinuousLocus,
    pub novelty_bias: ContinuousLocus,
}

impl Validate for PredispositionChromosome {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_loci(&[
            &self.reflex_strength,
            &self.food_attraction,
            &self.hazard_aversion,
            &self.social_attention,
            &self.novelty_bias,
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundationGeneticIdentity {
    pub foundation_id: u64,
    pub version: u16,
    pub compatibility_family_id: u64,
    pub brain_class_id: BrainClassId,
}

impl FoundationGeneticIdentity {
    pub fn new(
        foundation_id: u64,
        version: u16,
        compatibility_family_id: u64,
        brain_class_id: BrainClassId,
    ) -> ContractResult<Self> {
        Self { foundation_id, version, compatibility_family_id, brain_class_id }.validated()
    }
}

impl Validate for FoundationGeneticIdentity {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.foundation_id == 0 || self.version == 0 || self.compatibility_family_id == 0,
            ContractError::InvalidId
        );
        BrainCapacityClass::production_for_id(self.brain_class_id)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreatureGenome {
    pub schema_version: u16,
    pub id: GenomeId,
    pub parent_genome_ids: Vec<GenomeId>,
    pub lineage_id: LineageId,
    pub conception_seed: u64,
    pub foundation: FoundationGeneticIdentity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n2048_foundation_candidate: Option<crate::FoundationWeightAsset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n2048_sensor_layout_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_development_prior: Option<crate::CompactDevelopmentPriorV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kin_scent: Option<KinScentLoci>,
    pub provenance: GeneticLineageProvenance,
    pub body: BodyChromosome,
    pub brain: BrainChromosome,
    pub chemistry: ChemistryChromosome,
    pub development: DevelopmentChromosome,
    pub reproduction: ReproductionChromosome,
    pub predisposition: PredispositionChromosome,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyPhenotype {
    pub frame: DiscreteExpression<BodyFrame>,
    pub size_scale: f32,
    pub metabolic_efficiency: f32,
    #[serde(default = "legacy_turnover_rate", skip_serializing_if = "is_legacy_turnover_rate")]
    pub metabolic_turnover: f32,
    pub sensory_acuity: f32,
    pub movement_efficiency: f32,
    pub lifespan_scale: f32,
    pub injury_resistance: f32,
    pub temperature_tolerance: f32,
    pub appearance_hue: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChemistryPhenotype {
    pub biochemical: BiochemicalPhenotype,
    pub endocrine: EndocrineProfile,
    pub stress_baseline: f32,
    pub reward_sensitivity: f32,
    pub bonding_sensitivity: f32,
    pub hormone_production: f32,
    pub hormone_decay: f32,
    pub hunger_threshold: f32,
    pub fatigue_threshold: f32,
    pub sleep_threshold: f32,
    pub reproductive_threshold: f32,
    pub brain_atp_efficiency: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentPhenotype {
    pub maturation_duration_ticks: u32,
    pub puberty_tick: Tick,
    pub sensor_activation_maturation: NormalizedScalar,
    pub lobe_activation_maturation: NormalizedScalar,
    pub biochemical_activation_maturation: NormalizedScalar,
    pub critical_period: CriticalPeriod,
    pub migration_checkpoint: NormalizedScalar,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReproductionPhenotype {
    pub fertility: f32,
    pub crossover_probability: f32,
    pub max_crossover_segments: u8,
    pub mutation_rate: f32,
    pub discrete_mutation_rate: f32,
    pub max_mutation_delta: f32,
    pub parental_investment: f32,
    pub mate_preference: DiscreteExpression<MatePreference>,
}

impl ReproductionPhenotype {
    pub fn mate_response(&self, own: &CreaturePhenotype, other: &CreaturePhenotype, health: f32) -> f32 {
        let diff = ((own.body.size_scale - other.body.size_scale).abs()
            + (own.body.metabolic_efficiency - other.body.metabolic_efficiency).abs()
            + (own.body.appearance_hue - other.body.appearance_hue).abs())
            / 3.0;
        let resp = |p| match p {
            MatePreference::Health => health.clamp(0.0, 1.0),
            MatePreference::Similarity => 1.0 - diff,
            MatePreference::Novelty => 0.5 + 0.5 * diff,
        };
        match self.mate_preference {
            DiscreteExpression::Single(p) => resp(p),
            DiscreteExpression::Codominant(a, b) => (resp(a) + resp(b)) * 0.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredispositionPhenotype {
    pub starter_vocabulary: DiscreteExpression<StarterVocabularyProfile>,
    pub starter_tokens: Vec<LanguageTokenId>,
    pub reflex_strength: f32,
    pub food_attraction: f32,
    pub hazard_aversion: f32,
    pub social_attention: f32,
    pub novelty_bias: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreaturePhenotype {
    pub source_genome_id: GenomeId,
    pub lineage_id: LineageId,
    pub foundation: FoundationGeneticIdentity,
    pub genetic_provenance: GeneticLineageProvenance,
    pub brain_genome: BrainGenome,
    pub body: BodyPhenotype,
    pub chemistry: ChemistryPhenotype,
    pub development: DevelopmentPhenotype,
    pub reproduction: ReproductionPhenotype,
    pub predisposition: PredispositionPhenotype,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kin_scent: Option<[f32; KIN_SCENT_CHANNELS]>,
}

impl CreatureGenome {
    pub fn with_n2048_foundation_candidate(mut self, asset: crate::FoundationWeightAsset) -> ContractResult<Self> {
        self.validate_contract()?;
        bail_if!(
            self.foundation.brain_class_id != BrainCapacityClass::N2048_ID
                || asset.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID,
            ContractError::PhenotypeCompile,
        );
        if asset.manifest().foundation_id() == crate::FoundationId::N2048_V1 {
            self.brain.construction.n2048_germline_branches.get_or_insert(0);
        }
        self.n2048_foundation_candidate = Some(asset);
        self.n2048_sensor_layout_seed = None;
        self.validated()
    }
    pub fn early_mammal_founder(species_seed: u64, foundation: FoundationGeneticIdentity) -> ContractResult<Self> {
        bail_if!(species_seed == 0, ContractError::InvalidId);
        foundation.validate_contract()?;
        let class = foundation.brain_class_id;
        let (rec, dom, cod) = (AlleleDominance::Recessive, AlleleDominance::Dominant, AlleleDominance::Codominant);
        let m = ContinuousLocus::mean;
        let reference = BiochemicalPhenotype::early_mammal_reference(EndocrineProfile::baseline(), 0.75)?;
        Self {
            schema_version: CREATURE_GENOME_SCHEMA_VERSION,
            id: GenomeId(nonzero_mix(species_seed ^ 0xE10_0001)),
            parent_genome_ids: Vec::new(),
            lineage_id: LineageId(nonzero_mix(species_seed ^ 0xE10_0002)),
            conception_seed: species_seed,
            foundation,
            n2048_foundation_candidate: None,
            n2048_sensor_layout_seed: None,
            compact_development_prior: None,
            kin_scent: None,
            provenance: GeneticLineageProvenance::founder(species_seed),
            body: BodyChromosome {
                size: m(0.42, 0.48)?,
                metabolic_efficiency: m(0.56, 0.61)?,
                metabolic_turnover_log2: legacy_metabolic_turnover(),
                sensory_acuity: m(0.48, 0.55)?,
                movement_efficiency: m(0.50, 0.57)?,
                lifespan: m(0.44, 0.51)?,
                injury_resistance: m(0.38, 0.46)?,
                temperature_tolerance: m(0.47, 0.54)?,
                appearance_hue: m(0.28, 0.36)?,
                frame: DiscreteLocus::new(
                    DiscreteAllele::new(BodyFrame::Balanced, dom),
                    DiscreteAllele::new(BodyFrame::Sturdy, rec),
                ),
            },
            brain: BrainChromosome {
                construction: BrainConstructionChromosome {
                    n2048_germline_branches: (class == BrainCapacityClass::N2048_ID).then_some(0),
                    maternal_distance_gain: 6.0,
                    paternal_distance_gain: 6.0,
                    ..BrainConstructionChromosome::default()
                },
                brain_class: DiscreteLocus::new(DiscreteAllele::new(class, dom), DiscreteAllele::new(class, rec)),
                sensory_lobe_ratio: m(N2048_SENSORY_NEUTRAL_BAND.0, N2048_SENSORY_NEUTRAL_BAND.1)?,
                association_lobe_ratio: m(N2048_ASSOCIATION_NEUTRAL_BAND.0, N2048_ASSOCIATION_NEUTRAL_BAND.1)?,
                working_memory_ratio: m(N2048_WORKING_MEMORY_NEUTRAL_BAND.0, N2048_WORKING_MEMORY_NEUTRAL_BAND.1)?,
                connectivity_density: m(N2048_CONNECTIVITY_NEUTRAL_BAND.0, N2048_CONNECTIVITY_NEUTRAL_BAND.1)?,
                plasticity: m(0.48, 0.56)?,
                receptor_sensitivity: m(
                    N2048_FOUNDER_RECEPTOR_SENSITIVITY_BAND.0,
                    N2048_FOUNDER_RECEPTOR_SENSITIVITY_BAND.1,
                )?,
                genetic_weight_variation: m(0.47, 0.53)?,
            },
            chemistry: ChemistryChromosome {
                graph: BiochemicalGraphChromosome::new(reference.clone(), reference, AlleleSide::Maternal)?,
                stress_baseline: m(0.18, 0.24)?,
                reward_sensitivity: m(0.50, 0.58)?,
                bonding_sensitivity: m(0.46, 0.54)?,
                hormone_production: m(0.45, 0.52)?,
                hormone_decay: m(0.50, 0.57)?,
                hunger_threshold: m(0.38, 0.44)?,
                fatigue_threshold: m(0.66, 0.72)?,
                sleep_threshold: m(0.72, 0.80)?,
                reproductive_threshold: m(0.62, 0.69)?,
                brain_atp_efficiency: m(0.52, 0.60)?,
            },
            development: DevelopmentChromosome {
                maturation_rate: m(0.44, 0.52)?,
                puberty_onset: m(0.58, 0.64)?,
                sensor_activation: m(0.12, 0.18)?,
                lobe_activation: m(0.22, 0.28)?,
                biochemical_activation: m(0.08, 0.14)?,
                critical_period_open: m(0.08, 0.12)?,
                critical_period_close: m(0.66, 0.74)?,
                migration_checkpoint: m(0.82, 0.90)?,
            },
            reproduction: ReproductionChromosome {
                fertility: m(0.50, 0.58)?,
                crossover_probability: m(0.18, 0.24)?,
                max_crossover_segments: m(0.35, 0.45)?,
                mutation_rate: m(0.015, 0.025)?,
                discrete_mutation_rate: m(0.002, 0.006)?,
                max_mutation_delta: m(0.08, 0.12)?,
                parental_investment: m(0.48, 0.56)?,
                mate_preference: DiscreteLocus::new(
                    DiscreteAllele::new(MatePreference::Health, cod),
                    DiscreteAllele::new(MatePreference::Novelty, rec),
                ),
            },
            predisposition: PredispositionChromosome {
                starter_vocabulary: DiscreteLocus::new(
                    DiscreteAllele::new(StarterVocabularyProfile::Foraging, cod),
                    DiscreteAllele::new(StarterVocabularyProfile::Social, cod),
                ),
                reflex_strength: m(0.44, 0.52)?,
                food_attraction: m(0.54, 0.62)?,
                hazard_aversion: m(0.58, 0.66)?,
                social_attention: m(0.42, 0.50)?,
                novelty_bias: m(0.45, 0.53)?,
            },
        }
        .validated()
    }
    pub fn compatible_n2048_foundation_assets(&self, other: &Self) -> bool {
        if self.n2048_sensor_layout_seed != other.n2048_sensor_layout_seed {
            return false;
        }
        match (&self.n2048_foundation_candidate, &other.n2048_foundation_candidate) {
            (Some(a), Some(b)) if a.same_n2048_founder_coordinates(b) => true,
            (a, b) => a == b,
        }
    }
    pub fn reproduce(maternal: &Self, paternal: &Self, conception_seed: u64) -> ContractResult<Self> {
        Self::reproduce_with_mutation(maternal, paternal, conception_seed, true)
    }
    pub fn reproduce_with_mutation(
        maternal: &Self,
        paternal: &Self,
        conception_seed: u64,
        allow_mutation: bool,
    ) -> ContractResult<Self> {
        maternal.validate_contract()?;
        paternal.validate_contract()?;
        bail_if!(
            conception_seed == 0
                || !maternal.compatible_n2048_foundation_assets(paternal)
                || maternal.foundation.compatibility_family_id != paternal.foundation.compatibility_family_id
                || maternal.foundation.brain_class_id != paternal.foundation.brain_class_id
                || maternal.expressed_brain_class()? != paternal.expressed_brain_class()?,
            IncompatibleGeneticClass,
        );
        let class = maternal.foundation.brain_class_id;
        bail_if!(
            [
                maternal.brain.brain_class.maternal.value,
                maternal.brain.brain_class.paternal.value,
                paternal.brain.brain_class.maternal.value,
                paternal.brain.brain_class.paternal.value,
            ]
            .into_iter()
            .any(|c| c != class),
            IncompatibleGeneticClass,
        );
        let mut settings = ReproductionSettings::from_parents(maternal, paternal)?;
        if !allow_mutation {
            settings.mutation_rate = 0.0;
            settings.discrete_mutation_rate = 0.0;
        }
        let mixed_seed = conception_seed
            ^ maternal.id.0.rotate_left(17)
            ^ paternal.id.0.rotate_right(11)
            ^ maternal.lineage_id.0.rotate_left(31)
            ^ paternal.lineage_id.0.rotate_right(23);
        let mut context = ReproductionContext::new(class, mixed_seed, settings);
        let foundation = choose_child_foundation(maternal, paternal, &mut context.rng);
        let body = recombine_body(&maternal.body, &paternal.body, &mut context)?;
        let brain = recombine_brain(&maternal.brain, &paternal.brain, &mut context)?;
        let chemistry = recombine_chemistry(&maternal.chemistry, &paternal.chemistry, &mut context)?;
        let development = recombine_development(&maternal.development, &paternal.development, &mut context)?;
        let reproduction = recombine_reproduction(&maternal.reproduction, &paternal.reproduction, &mut context)?;
        let predisposition =
            recombine_predisposition(&maternal.predisposition, &paternal.predisposition, &mut context)?;
        let id = GenomeId(nonzero_mix(mixed_seed ^ context.rng.next_u64() ^ 0xC41D_6E00_0000_0001));
        let lineage_id = if maternal.lineage_id == paternal.lineage_id {
            maternal.lineage_id
        } else {
            LineageId(nonzero_mix(maternal.lineage_id.0 ^ paternal.lineage_id.0.rotate_left(29) ^ conception_seed))
        };
        let genome = Self {
            schema_version: CREATURE_GENOME_SCHEMA_VERSION,
            id,
            parent_genome_ids: vec![maternal.id, paternal.id],
            lineage_id,
            conception_seed,
            foundation,
            n2048_foundation_candidate: maternal.n2048_foundation_candidate.clone(),
            n2048_sensor_layout_seed: maternal.n2048_sensor_layout_seed,
            compact_development_prior: crate::CompactDevelopmentPriorV1::blend(
                maternal.compact_development_prior,
                paternal.compact_development_prior,
            ),
            kin_scent: recombine_kin_scent(maternal.kin_scent, paternal.kin_scent, &mut context)?,
            provenance: GeneticLineageProvenance {
                conception_seed,
                ordinary_birth: true,
                recombination: context.recombination,
                mutations: context.mutations,
            },
            body,
            brain,
            chemistry,
            development,
            reproduction,
            predisposition,
        };
        genome.validate_contract()?;
        genome.bind_newborn_foundation()
    }
    pub fn bind_newborn_foundation(mut self) -> ContractResult<Self> {
        self.validate_contract()?;
        if let Some(asset) = self
            .n2048_foundation_candidate
            .as_ref()
            .filter(|a| a.manifest().foundation_id() == crate::FoundationId::N2048_V1)
        {
            let newborn = self.express()?;
            let dev = crate::DevelopmentState::new(self.id, Tick::ZERO, NormalizedScalar::new(1.0)?);
            let capacity = BrainCapacityClass::n2048();
            let profile = asset.manifest().sensor_profile();
            if crate::PhenotypeCompiler::compile_n2048_foundation_candidate(
                newborn.brain_genome.clone(),
                dev.clone(),
                asset.clone(),
            )
            .is_err()
            {
                let baseline = crate::PhenotypeCompiler::compile(&newborn.brain_genome, &capacity, &dev, profile)?;
                let rebound = crate::FoundationWeightAsset::from_trained_weights(
                    &baseline,
                    asset.weights().to_vec(),
                    asset.manifest().training_stage(),
                )?;
                bail_if!(!asset.same_n2048_founder_coordinates(&rebound), IncompatibleGeneticClass);
                crate::PhenotypeCompiler::compile_n2048_foundation_candidate(
                    newborn.brain_genome,
                    dev,
                    rebound.clone(),
                )?;
                self.n2048_foundation_candidate = Some(rebound);
                self.validate_contract()?;
            }
        }
        Ok(self)
    }
    pub fn express(&self) -> ContractResult<CreaturePhenotype> {
        self.validate_contract()?;
        let body = express_body(&self.body)?;
        let mut chemistry = express_chemistry(&self.chemistry)?;
        let development = express_development(&self.development)?;
        let reproduction = express_reproduction(&self.reproduction)?;
        let mut predisposition = express_predisposition(&self.predisposition)?;
        if let Some(prior) = self.compact_development_prior {
            predisposition.food_attraction = (predisposition.food_attraction + prior.foraging_gain()).min(1.0);
        }
        chemistry.biochemical = chemistry.biochemical.with_chromosome_traits(&body, &chemistry, &predisposition)?;
        let brain_genome = express_brain_genome(self, &body, &chemistry, &development, &reproduction)?;
        Ok(CreaturePhenotype {
            source_genome_id: self.id,
            lineage_id: self.lineage_id,
            foundation: self.foundation,
            genetic_provenance: self.provenance.clone(),
            brain_genome,
            body,
            chemistry,
            development,
            reproduction,
            predisposition,
            kin_scent: self.kin_scent.map(|loci| loci.expressed()),
        })
    }
    pub fn expressed_brain_class(&self) -> ContractResult<BrainClassId> {
        self.brain.expressed_brain_class()
    }
    pub fn inherit_receptor_counts(&mut self, layout: &SensorLayoutGene) -> ContractResult<()> {
        let channels = &layout.channels;
        if channels.len() != BIRTH_RECEPTORS.len()
            || !channels.iter().zip(BIRTH_RECEPTORS).all(|(c, (kind, _))| c.kind == kind)
        {
            return Ok(());
        }
        let (acuity, sensitivity) =
            (self.body.sensory_acuity.expressed()?, self.brain.receptor_sensitivity.expressed()?);
        let matches = |a, s| {
            channels.iter().zip(BIRTH_RECEPTORS).all(|(c, (kind, base))| {
                let count = scaled_receptor_count(base, a, s);
                if kind == SensorChannelKind::Interoception {
                    count.max(interoceptive_minimum(s)) == c.receptor_count.max(16)
                } else {
                    count == c.receptor_count
                }
            })
        };
        if matches(acuity, sensitivity) {
            return Ok(());
        }
        let (mut low, mut high) = (0.5_f32, 1.5_f32);
        for (c, (_, base)) in channels.iter().zip(BIRTH_RECEPTORS).skip(1) {
            let n = f32::from(c.receptor_count);
            low = low.max((n - 0.5) / f32::from(base));
            high = high.min((n + 0.5) / f32::from(base));
        }
        let n = f32::from(channels[0].receptor_count.max(16));
        let width = INTERNAL_CHANNELS as f32;
        let shared_floor = if n == 16. { 0.5 } else { (n - 0.5) / 16. };
        let top_s = ((n + 0.5) / width).min(1.);
        let top_sum = (2. * high.min((n + 0.5) / 16.) - 1.).min(top_s + 1.);
        let mut answer = None;
        for (min_gain, min_s) in [(low.max(shared_floor), 0.), (low, (n - 0.5) / width)] {
            let min_sum = (2. * min_gain - 1.).max(min_s);
            if min_sum >= top_sum || min_s >= top_s {
                continue;
            }
            let sum = (min_sum + top_sum) * 0.5;
            let (lo, hi) = (min_s.max(sum - 1.), top_s.min(sum));
            let s = ((min_sum - acuity).max(min_s) + (top_sum - acuity).min(top_s)) * 0.5;
            if (0.0..=1.0).contains(&s) && matches(acuity, s) {
                answer = Some((acuity, s));
                break;
            }
            let s = (lo + hi) * 0.5;
            if matches(sum - s, s) {
                answer = Some((sum - s, s));
            }
        }
        let (a, s) = answer.ok_or(ContractError::PhenotypeCompile)?;
        if a != acuity {
            self.body.sensory_acuity = ContinuousLocus::mean(a, a)?;
        }
        self.brain.receptor_sensitivity = ContinuousLocus::mean(s, s)?;
        Ok(())
    }
}

impl CreaturePhenotype {
    pub fn matches_genome(&self, genome: &CreatureGenome) -> ContractResult<bool> {
        let expressed = genome.express()?;
        if !self.matches_outside_graph(&expressed) {
            return Ok(false);
        }
        let graph = &self.chemistry.biochemical;
        if graph.matches_expressed(&expressed.chemistry.biochemical) {
            return Ok(true);
        }
        graph.matches_rounded_products(&express_chemistry(&genome.chemistry)?.biochemical, &expressed)
    }
    pub fn matches_expressed(&self, other: &Self) -> bool {
        self.matches_outside_graph(other) && self.chemistry.biochemical.matches_expressed(&other.chemistry.biochemical)
    }
    fn matches_outside_graph(&self, other: &Self) -> bool {
        let f32_ulps = |a: f32, b: f32| {
            a == b
                || (a.is_finite()
                    && b.is_finite()
                    && a.is_sign_negative() == b.is_sign_negative()
                    && a.to_bits().abs_diff(b.to_bits()) <= 4)
        };
        let (lb, rb) = (&self.body, &other.body);
        let body_ok = lb.frame == rb.frame
            && lb.size_scale == rb.size_scale
            && lb.metabolic_efficiency == rb.metabolic_efficiency
            && f32_ulps(lb.metabolic_turnover, rb.metabolic_turnover)
            && lb.sensory_acuity == rb.sensory_acuity
            && lb.movement_efficiency == rb.movement_efficiency
            && lb.lifespan_scale == rb.lifespan_scale
            && lb.injury_resistance == rb.injury_resistance
            && lb.temperature_tolerance == rb.temperature_tolerance
            && lb.appearance_hue == rb.appearance_hue;
        let (lc, rc) = (&self.chemistry, &other.chemistry);
        let chem_ok = lc.endocrine == rc.endocrine
            && lc.stress_baseline == rc.stress_baseline
            && lc.reward_sensitivity == rc.reward_sensitivity
            && lc.bonding_sensitivity == rc.bonding_sensitivity
            && lc.hormone_production == rc.hormone_production
            && lc.hormone_decay == rc.hormone_decay
            && lc.hunger_threshold == rc.hunger_threshold
            && lc.fatigue_threshold == rc.fatigue_threshold
            && lc.sleep_threshold == rc.sleep_threshold
            && lc.reproductive_threshold == rc.reproductive_threshold
            && lc.brain_atp_efficiency == rc.brain_atp_efficiency;
        self.source_genome_id == other.source_genome_id
            && self.lineage_id == other.lineage_id
            && self.foundation == other.foundation
            && self.genetic_provenance == other.genetic_provenance
            && self.brain_genome == other.brain_genome
            && body_ok
            && chem_ok
            && self.development == other.development
            && self.reproduction == other.reproduction
            && self.predisposition == other.predisposition
            && self.kin_scent == other.kin_scent
    }
    pub fn development_state_at(&self, age: Tick) -> ContractResult<DevelopmentState> {
        let maturation =
            (age.raw() as f64 / f64::from(self.development.maturation_duration_ticks)).clamp(0.0, 1.0) as f32;
        let enabled_lobes = if maturation >= self.development.lobe_activation_maturation.raw() {
            LobeKind::CORE.to_vec()
        } else {
            vec![
                LobeKind::PerceptualIntegration,
                LobeKind::InteroceptiveMotivational,
                LobeKind::TemporalPredictive,
                LobeKind::ActionPlanning,
                LobeKind::FlexibleReserve,
            ]
        };
        let mut active_sensor_channels = vec![SensorChannelKind::Interoception, SensorChannelKind::Proprioception];
        if maturation >= self.development.sensor_activation_maturation.raw() {
            active_sensor_channels.extend([
                SensorChannelKind::Vision,
                SensorChannelKind::Hearing,
                SensorChannelKind::Touch,
                SensorChannelKind::Smell,
            ]);
        }
        let active_motor_affordances = self
            .brain_genome
            .motor_affordances
            .iter()
            .filter(|g| g.enabled && f32::from(g.enabled_at_maturation) <= maturation * 100.0)
            .map(|g| g.kind)
            .collect();
        let open_critical_periods = (age >= self.development.critical_period.opens_at
            && age <= self.development.critical_period.closes_at)
            .then_some(self.development.critical_period)
            .into_iter()
            .collect();
        let state = DevelopmentState {
            genome_id: self.brain_genome.id,
            age_ticks: age,
            maturation: NormalizedScalar::new(maturation)?,
            enabled_lobes,
            active_sensor_channels,
            active_motor_affordances,
            open_critical_periods,
            sleep_cycle_count: 0,
            consolidation_cycle_count: 0,
            last_sleep_tick: None,
        };
        state.validate_contract()?;
        Ok(state)
    }
}

fn express_body(body: &BodyChromosome) -> ContractResult<BodyPhenotype> {
    let frame = body.frame.expressed();
    let bulk = match frame {
        DiscreteExpression::Single(v) => v.bulk(),
        DiscreteExpression::Codominant(a, b) => (a.bulk() + b.bulk()) * 0.5,
    };
    Ok(BodyPhenotype {
        frame,
        size_scale: (body.size.expressed()? + bulk * 0.10).clamp(0.0, 1.0),
        metabolic_efficiency: body.metabolic_efficiency.expressed()?,
        metabolic_turnover: body.metabolic_turnover_log2.expressed()?.exp2(),
        sensory_acuity: body.sensory_acuity.expressed()?,
        movement_efficiency: body.movement_efficiency.expressed()?,
        lifespan_scale: body.lifespan.expressed()?,
        injury_resistance: (body.injury_resistance.expressed()? + bulk * 0.05).clamp(0.0, 1.0),
        temperature_tolerance: body.temperature_tolerance.expressed()?,
        appearance_hue: body.appearance_hue.expressed()?,
    })
}

fn express_chemistry(c: &ChemistryChromosome) -> ContractResult<ChemistryPhenotype> {
    let stress_baseline = c.stress_baseline.expressed()?;
    let reward_sensitivity = c.reward_sensitivity.expressed()?;
    let bonding_sensitivity = c.bonding_sensitivity.expressed()?;
    let hormone_production = c.hormone_production.expressed()?;
    let hormone_decay = c.hormone_decay.expressed()?;
    let hunger_threshold = c.hunger_threshold.expressed()?;
    let fatigue_threshold = c.fatigue_threshold.expressed()?;
    let sleep_threshold = c.sleep_threshold.expressed()?;
    let reproductive_threshold = c.reproductive_threshold.expressed()?;
    let brain_atp_efficiency = c.brain_atp_efficiency.expressed()?;
    let endocrine = EndocrineProfile {
        baseline: EndocrineSnapshot {
            adrenaline: (0.10 + 0.35 * stress_baseline).clamp(0.0, 1.0),
            cortisol: stress_baseline,
            dopamine: reward_sensitivity,
            oxytocin: bonding_sensitivity,
            serotonin: (0.35 + 0.45 * bonding_sensitivity).clamp(0.0, 1.0),
            acetylcholine: (0.30 + 0.50 * hormone_production).clamp(0.0, 1.0),
            learning_modulator: (reward_sensitivity * hormone_production).clamp(0.0, 1.0),
            developmental_hormone: hormone_production,
            sleep_pressure: (sleep_threshold * 0.25).clamp(0.0, 1.0),
            extension: [0.0; crate::ENDOCRINE_EXTENSION_SLOTS],
        },
        parameters: HomeostaticParameters {
            hunger_drift_per_update: 0.002 + 0.018 * (1.0 - brain_atp_efficiency),
            fatigue_drift_per_update: 0.002 + 0.018 * (1.0 - brain_atp_efficiency),
            loneliness_drift_per_update: 0.001 + 0.006 * (1.0 - bonding_sensitivity),
            curiosity_drift_per_update: 0.001 + 0.004 * reward_sensitivity,
            reproductive_drift_per_update: 0.0005 + 0.0045 * hormone_production,
            brain_atp_drain_per_update: 0.002 + 0.018 * (1.0 - brain_atp_efficiency),
            drive_decay_per_update: 0.01 + 0.07 * hormone_decay,
            hormone_decay_per_update: 0.01 + 0.09 * hormone_decay,
            sleep_pressure_drift_per_update: 0.002 + 0.018 * (1.0 - brain_atp_efficiency),
            seizure_adrenaline_threshold: (0.82 + 0.15 * (1.0 - stress_baseline)).clamp(0.0, 1.0),
            seizure_cortisol_threshold: (0.80 + 0.15 * (1.0 - stress_baseline)).clamp(0.0, 1.0),
            catatonia_brain_atp_threshold: (0.02 + 0.10 * (1.0 - brain_atp_efficiency)).clamp(0.0, 1.0),
            fatigue_sleep_threshold: fatigue_threshold,
            sleep_pressure_threshold: sleep_threshold,
            pain_frustration_threshold: (0.65 + 0.25 * (1.0 - stress_baseline)).clamp(0.0, 1.0),
            safe_idle_brain_atp_threshold: (0.03 + 0.10 * (1.0 - brain_atp_efficiency)).clamp(0.0, 1.0),
            safe_idle_pain_threshold: (0.88 + 0.10 * (1.0 - stress_baseline)).clamp(0.0, 1.0),
        },
    };
    endocrine.validate_contract()?;
    let other = match c.graph.expressed_homolog {
        AlleleSide::Maternal => &c.graph.paternal,
        AlleleSide::Paternal => &c.graph.maternal,
    };
    let biochemical = c.graph.expressed().map_homologous_parameters(other, |a, b, _, _, _| Ok((a + b) * 0.5))?;
    Ok(ChemistryPhenotype {
        biochemical,
        endocrine,
        stress_baseline,
        reward_sensitivity,
        bonding_sensitivity,
        hormone_production,
        hormone_decay,
        hunger_threshold,
        fatigue_threshold,
        sleep_threshold,
        reproductive_threshold,
        brain_atp_efficiency,
    })
}

fn express_development(d: &DevelopmentChromosome) -> ContractResult<DevelopmentPhenotype> {
    let rate = d.maturation_rate.expressed()?;
    let duration = (2_400.0 - 1_200.0 * rate).round() as u32;
    let puberty_tick =
        ((duration as f32 * d.puberty_onset.expressed()?).round() as u32).clamp(duration / 3 + 1, duration - 1);
    let opens_at =
        ((duration as f32 * d.critical_period_open.expressed()?).round() as u64).min(u64::from(duration) - 2);
    let closes_at = ((duration as f32 * d.critical_period_close.expressed()?).round() as u64)
        .clamp(opens_at + 1, u64::from(duration));
    let critical_period = CriticalPeriod {
        lobe: LobeKind::TemporalPredictive,
        opens_at: Tick(opens_at),
        closes_at: Tick(closes_at),
        plasticity_bias: NormalizedScalar::new(0.55 + 0.40 * rate)?,
    };
    critical_period.validate_contract()?;
    Ok(DevelopmentPhenotype {
        maturation_duration_ticks: duration,
        puberty_tick: Tick(u64::from(puberty_tick)),
        sensor_activation_maturation: NormalizedScalar::new(d.sensor_activation.expressed()?)?,
        lobe_activation_maturation: NormalizedScalar::new(d.lobe_activation.expressed()?)?,
        biochemical_activation_maturation: NormalizedScalar::new(d.biochemical_activation.expressed()?)?,
        critical_period,
        migration_checkpoint: NormalizedScalar::new(d.migration_checkpoint.expressed()?)?,
    })
}

fn express_reproduction(r: &ReproductionChromosome) -> ContractResult<ReproductionPhenotype> {
    let seg = r.max_crossover_segments.expressed()?;
    Ok(ReproductionPhenotype {
        fertility: r.fertility.expressed()?,
        crossover_probability: r.crossover_probability.expressed()?,
        max_crossover_segments: (1 + (seg * f32::from(MAX_CROSSOVER_SEGMENTS - 1)).round() as u8)
            .clamp(1, MAX_CROSSOVER_SEGMENTS),
        mutation_rate: r.mutation_rate.expressed()?,
        discrete_mutation_rate: r.discrete_mutation_rate.expressed()?,
        max_mutation_delta: r.max_mutation_delta.expressed()?,
        parental_investment: r.parental_investment.expressed()?,
        mate_preference: r.mate_preference.expressed(),
    })
}

fn express_predisposition(p: &PredispositionChromosome) -> ContractResult<PredispositionPhenotype> {
    let starter_vocabulary = p.starter_vocabulary.expressed();
    let mut starter_tokens = Vec::new();
    match starter_vocabulary {
        DiscreteExpression::Single(prof) => append_starter_tokens(&mut starter_tokens, prof)?,
        DiscreteExpression::Codominant(l, r) => {
            append_starter_tokens(&mut starter_tokens, l)?;
            append_starter_tokens(&mut starter_tokens, r)?;
        }
    }
    starter_tokens.sort_unstable();
    starter_tokens.dedup();
    Ok(PredispositionPhenotype {
        starter_vocabulary,
        starter_tokens,
        reflex_strength: p.reflex_strength.expressed()?,
        food_attraction: p.food_attraction.expressed()?,
        hazard_aversion: p.hazard_aversion.expressed()?,
        social_attention: p.social_attention.expressed()?,
        novelty_bias: p.novelty_bias.expressed()?,
    })
}

fn express_brain_genome(
    source: &CreatureGenome,
    body: &BodyPhenotype,
    chemistry: &ChemistryPhenotype,
    development: &DevelopmentPhenotype,
    reproduction: &ReproductionPhenotype,
) -> ContractResult<BrainGenome> {
    let brain_class_id = source.expressed_brain_class()?;
    let mut genome = BrainGenome::scaffold(source.conception_seed, brain_class_id);
    if let Some(seed) = source.n2048_sensor_layout_seed {
        genome.seeds.sensor_layout_seed = seed;
    }
    let construction = &source.brain.construction;
    genome.neural_allocation = source.brain.neural_allocation()?;
    genome.inherited_wiring = construction.inherited_wiring.clone();
    genome.procedural_distance_gain = (construction.maternal_distance_gain + construction.paternal_distance_gain) * 0.5;
    let arch =
        source.brain.expressed_architecture(source.conception_seed, brain_class_id, &mut genome.neural_allocation)?;
    let sleep_threshold = (arch.sleep_trigger_threshold()
        + (chemistry.sleep_threshold - ContinuousLocus::midpoint_value(0.72, 0.80)))
    .clamp(0.0, 1.0);
    genome = genome.with_cognitive_architecture(arch.with_sleep_trigger(sleep_threshold)?)?;
    genome = genome.with_plasticity_parameters(source.brain.expressed_learning(source.conception_seed)?)?;
    genome.id = source.id;
    genome.innate_priority = InnatePriorityGenes {
        reflex_strength: source.predisposition.reflex_strength.expressed()?,
        food_attraction: (source.predisposition.food_attraction.expressed()?
            + if source.n2048_foundation_candidate.is_some() {
                0.0
            } else {
                source.compact_development_prior.map_or(0.0, crate::CompactDevelopmentPriorV1::foraging_gain)
            })
        .min(1.0),
        hazard_aversion: source.predisposition.hazard_aversion.expressed()?,
    };
    genome.parent_genome_ids = source.parent_genome_ids.clone();
    genome.lineage_id = Some(source.lineage_id);
    let (sr, ar, wr) = (
        source.brain.sensory_lobe_ratio.expressed()?,
        source.brain.association_lobe_ratio.expressed()?,
        source.brain.working_memory_ratio.expressed()?,
    );
    if brain_class_id != BrainCapacityClass::N2048_ID {
        genome.lobe_ratios = LobeRatioPlan::InlineOverrides(vec![
            LobeRatioOverride { lobe: LobeKind::PerceptualIntegration, ratio: NormalizedScalar::new(sr)? },
            LobeRatioOverride { lobe: LobeKind::TemporalPredictive, ratio: NormalizedScalar::new(ar)? },
            LobeRatioOverride { lobe: LobeKind::WorkingContextExecutive, ratio: NormalizedScalar::new(wr)? },
        ]);
    }
    let connectivity = source.brain.connectivity_density.expressed()?;
    if brain_class_id != BrainCapacityClass::N2048_ID {
        let scale = 0.5 + connectivity;
        for row in &mut genome.sparse_density_priors {
            row.density = NormalizedScalar::new((row.density.raw() * scale).clamp(0.001, 1.0))?;
        }
    }
    let plasticity = source.brain.plasticity.expressed()?;
    genome.alpha_mask.default_alpha = NormalizedScalar::new(0.05 + 0.40 * plasticity)?;
    genome.plasticity_mask.oja_enabled = plasticity > 0.0;
    genome.plasticity_mask.hebbian_enabled = plasticity >= HEBBIAN_PLASTICITY_THRESHOLD;
    genome.plasticity_mask.projection_masks = genome
        .macro_connectome_masks
        .iter()
        .filter(|m| m.enabled)
        .map(|m| ProjectionPlasticityMask {
            projection: m.projection,
            learning_rate_scale: NormalizedScalar(plasticity),
            plasticity_enabled: plasticity > 0.0,
        })
        .collect();
    let receptor_sensitivity = source.brain.receptor_sensitivity.expressed()?;
    let sensor_gate = (development.sensor_activation_maturation.raw() * 100.0).round() as u8;
    genome.sensor_layout = SensorLayoutGene {
        channels: BIRTH_RECEPTORS
            .iter()
            .map(|&(kind, base)| {
                let internal = kind == SensorChannelKind::Interoception;
                let minimum = if internal && construction.n2048_germline_branches.is_some() {
                    interoceptive_minimum(receptor_sensitivity)
                } else {
                    1
                };
                SensorChannelGene {
                    kind,
                    receptor_count: scaled_receptor_count(base, body.sensory_acuity, receptor_sensitivity).max(minimum),
                    target_lobe: if internal {
                        LobeKind::InteroceptiveMotivational
                    } else {
                        LobeKind::PerceptualIntegration
                    },
                    enabled_at_maturation: if internal || kind == SensorChannelKind::Proprioception {
                        0
                    } else {
                        sensor_gate
                    },
                }
            })
            .collect(),
    };
    let lobe_gate = (development.lobe_activation_maturation.raw() * 100.0).round() as u8;
    let puberty_gate = ((development.puberty_tick.raw() as f64 / f64::from(development.maturation_duration_ticks))
        * 100.0)
        .round() as u8;
    genome.motor_affordances = [
        (MotorAffordanceKind::Move, 8, 0),
        (MotorAffordanceKind::Rest, 4, 0),
        (MotorAffordanceKind::Interact, 4, lobe_gate),
        (MotorAffordanceKind::Vocalize, 2, sensor_gate),
        (MotorAffordanceKind::Reproduce, 2, puberty_gate),
    ]
    .into_iter()
    .map(|(kind, motor_lobe_units, enabled_at_maturation)| MotorAffordanceGene {
        kind,
        enabled: true,
        motor_lobe_units,
        enabled_at_maturation,
    })
    .collect();
    let pt = reproduction.mutation_rate;
    genome.mutation_rates = MutationRates {
        point: NormalizedScalar::new(pt)?,
        structural: NormalizedScalar::new(pt * 0.20)?,
        lobe_ratio: NormalizedScalar::new(pt * 0.75)?,
        density: NormalizedScalar::new(pt)?,
        alpha: NormalizedScalar::new(pt)?,
        endocrine: NormalizedScalar::new(pt * 0.50)?,
        developmental_schedule: NormalizedScalar::new(pt * 0.35)?,
    };
    genome.crossover = CrossoverPolicy {
        enabled: reproduction.crossover_probability > 0.0,
        max_segments: reproduction.max_crossover_segments,
        parent_mix_bias: NormalizedScalar::new(reproduction.crossover_probability)?,
    };
    genome.developmental_schedule =
        expressed_schedule(brain_class_id, development, ContinuousLocus::midpoint_value(0.72, 0.80))?;
    genome.inheritance = InheritancePolicy::default();
    let prior_seed = nonzero_mix(
        genome.seeds.genetic_prior_seed ^ u64::from(source.brain.genetic_weight_variation.expressed()?.to_bits()),
    );
    genome.seeds.genetic_prior_seed = prior_seed;
    genome.genetic_prior_seed = prior_seed;
    genome.validate_contract()?;
    Ok(genome)
}

fn expressed_schedule(
    brain_class_id: BrainClassId,
    dev: &DevelopmentPhenotype,
    sleep_threshold: f32,
) -> ContractResult<DevelopmentalSchedule> {
    let adult = u64::from(dev.maturation_duration_ticks);
    let schedule = DevelopmentalSchedule {
        milestones: vec![
            DevelopmentalMilestone {
                stage: DevelopmentStage::Hatchling,
                begins_at: Tick::ZERO,
                maturation: NormalizedScalar(0.0),
                target_brain_class_id: Some(brain_class_id),
            },
            DevelopmentalMilestone {
                stage: DevelopmentStage::Juvenile,
                begins_at: Tick(adult / 3),
                maturation: NormalizedScalar(1.0 / 3.0),
                target_brain_class_id: None,
            },
            DevelopmentalMilestone {
                stage: DevelopmentStage::Adolescent,
                begins_at: dev.puberty_tick,
                maturation: NormalizedScalar::new(dev.puberty_tick.raw() as f32 / adult as f32)?,
                target_brain_class_id: None,
            },
            DevelopmentalMilestone {
                stage: DevelopmentStage::Adult,
                begins_at: Tick(adult),
                maturation: NormalizedScalar(1.0),
                target_brain_class_id: None,
            },
        ],
        critical_periods: vec![dev.critical_period],
        consolidation_cadence_ticks: (dev.maturation_duration_ticks / 2).max(1),
        sleep_pressure_maturation_gate: NormalizedScalar::new(sleep_threshold)?,
    };
    schedule.validate_contract()?;
    Ok(schedule)
}

fn append_starter_tokens(out: &mut Vec<LanguageTokenId>, profile: StarterVocabularyProfile) -> ContractResult<()> {
    let raw: &[u16] = match profile {
        StarterVocabularyProfile::Minimal => &[1, 2],
        StarterVocabularyProfile::Foraging => &[1, 2, 3, 4],
        StarterVocabularyProfile::Social => &[1, 2, 5, 6],
    };
    for &t in raw {
        out.push(LanguageTokenId::new(t)?);
    }
    Ok(())
}

const INTERNAL_CHANNELS: usize = crate::DriveSnapshot::CHANNEL_COUNT + EndocrineSnapshot::CHANNEL_COUNT;
fn interoceptive_minimum(sensitivity: f32) -> u16 {
    16.max((INTERNAL_CHANNELS as f32 * sensitivity).round() as u16)
}

const BIRTH_RECEPTORS: [(SensorChannelKind, u16); 6] = [
    (SensorChannelKind::Interoception, 16),
    (SensorChannelKind::Vision, 64),
    (SensorChannelKind::Hearing, 32),
    (SensorChannelKind::Touch, 24),
    (SensorChannelKind::Smell, 16),
    (SensorChannelKind::Proprioception, 26),
];

fn scaled_receptor_count(base: u16, acuity: f32, sensitivity: f32) -> u16 {
    (f32::from(base) * (0.5 + (acuity + sensitivity) * 0.5)).round().clamp(1.0, 256.0) as u16
}

#[derive(Debug, Clone, Copy)]
struct ReproductionSettings {
    crossover_probability: f32,
    max_segments: u8,
    mutation_rate: f32,
    discrete_mutation_rate: f32,
    max_mutation_delta: f32,
}

impl ReproductionSettings {
    fn from_parents(m: &CreatureGenome, p: &CreatureGenome) -> ContractResult<Self> {
        let avg =
            |a: ContinuousLocus, b: ContinuousLocus| Ok::<_, ContractError>((a.expressed()? + b.expressed()?) * 0.5);
        let seg = avg(m.reproduction.max_crossover_segments, p.reproduction.max_crossover_segments)?;
        let s = Self {
            crossover_probability: avg(m.reproduction.crossover_probability, p.reproduction.crossover_probability)?,
            max_segments: (1 + (seg * f32::from(MAX_CROSSOVER_SEGMENTS - 1)).round() as u8)
                .clamp(1, MAX_CROSSOVER_SEGMENTS),
            mutation_rate: avg(m.reproduction.mutation_rate, p.reproduction.mutation_rate)?,
            discrete_mutation_rate: avg(m.reproduction.discrete_mutation_rate, p.reproduction.discrete_mutation_rate)?,
            max_mutation_delta: avg(m.reproduction.max_mutation_delta, p.reproduction.max_mutation_delta)?,
        };
        bail_if!(s.max_mutation_delta > MAX_MUTATION_DELTA, ContractError::MutationOverflow);
        Ok(s)
    }
}

struct ReproductionContext {
    brain_class: BrainClassId,
    rng: SeededRng,
    settings: ReproductionSettings,
    recombination: Vec<ChromosomeRecombinationRecord>,
    mutations: Vec<MutationRecord>,
}

impl ReproductionContext {
    fn new(brain_class: BrainClassId, seed: u64, settings: ReproductionSettings) -> Self {
        Self {
            brain_class,
            rng: SeededRng::new(seed),
            settings,
            recombination: Vec::with_capacity(6),
            mutations: Vec::new(),
        }
    }
    fn selectors(&mut self) -> (GameteSelector, GameteSelector) {
        let s = self.settings;
        (
            GameteSelector::new(self.rng.next_bool(), s.crossover_probability, s.max_segments),
            GameteSelector::new(self.rng.next_bool(), s.crossover_probability, s.max_segments),
        )
    }
    fn finish_chromosome(&mut self, chromosome: ChromosomeKind, m: GameteSelector, p: GameteSelector) {
        self.recombination.push(ChromosomeRecombinationRecord {
            chromosome,
            maternal_segments: m.segments,
            paternal_segments: p.segments,
        });
    }
    fn mutation_limit(&self, chromosome: ChromosomeKind, locus: u16) -> Option<MutationLimit> {
        use MutationLimit::{Ceiling, Floor, Range};
        if self.brain_class != BrainCapacityClass::N2048_ID || chromosome != ChromosomeKind::Brain {
            return None;
        }
        let defaults = crate::genome::CognitiveArchitectureGenomeParameters::canonical_default();
        Some(match locus {
            1 => Floor(N2048_SENSORY_NEUTRAL_BAND.0),
            2 => Floor(N2048_ASSOCIATION_NEUTRAL_BAND.0),
            3 => Floor(N2048_WORKING_MEMORY_NEUTRAL_BAND.0),
            4 => Floor(N2048_CONNECTIVITY_NEUTRAL_BAND.0),
            5 => Floor(HEBBIAN_PLASTICITY_THRESHOLD),
            6 => Floor(N2048_FOUNDER_RECEPTOR_SENSITIVITY_BAND.0),
            64 => Ceiling(2.0),
            65 => Floor(f32::from(defaults.active_concept_limit())),
            66 => Floor(f32::from(defaults.active_gap_limit())),
            67 => Floor(f32::from(defaults.predictor_capacity())),
            BRAIN_MOTOR_HEAD_WIDTH_LOCUS => Floor(N2048_MOTOR_HEAD_WIDTH_MUTATION_FLOOR),
            73 => Range(0.001, 0.05),
            75 | 76 | 84 | 87 => Floor(0.05),
            77..=80 => Floor(0.001),
            81 => Floor(0.5),
            82 => Range(0.001, 0.03),
            98 => Floor(0.125_f32.ln_1p()),
            99 => Floor((crate::NeuralAllocationV1::default().episodic_capacity as f32).log2()),
            _ => return None,
        })
    }
}

struct Recombiner<'a> {
    chromosome: ChromosomeKind,
    mat: GameteSelector,
    pat: GameteSelector,
    ctx: &'a mut ReproductionContext,
}

impl<'a> Recombiner<'a> {
    fn new(chromosome: ChromosomeKind, ctx: &'a mut ReproductionContext) -> Self {
        let (mat, pat) = ctx.selectors();
        Self { chromosome, mat, pat, ctx }
    }
    fn cont(
        &mut self,
        m: &ContinuousLocus,
        p: &ContinuousLocus,
        idx: u16,
        upper_override: Option<f32>,
    ) -> ContractResult<ContinuousLocus> {
        child_continuous(m, p, &mut self.mat, &mut self.pat, self.ctx, self.chromosome, idx, upper_override)
    }
    fn disc<T: DiscreteDomain + 'static>(
        &mut self,
        m: &DiscreteLocus<T>,
        p: &DiscreteLocus<T>,
        idx: u16,
    ) -> DiscreteLocus<T> {
        let mut mat = self.mat.select_discrete(m, &mut self.ctx.rng);
        let mut pat = self.pat.select_discrete(p, &mut self.ctx.rng);
        mutate_discrete_allele(&mut mat, self.chromosome, idx, AlleleSide::Maternal, self.ctx);
        mutate_discrete_allele(&mut pat, self.chromosome, idx, AlleleSide::Paternal, self.ctx);
        DiscreteLocus::new(mat, pat)
    }
    fn finish(self) {
        self.ctx.finish_chromosome(self.chromosome, self.mat, self.pat);
    }
}

#[derive(Debug, Clone, Copy)]
struct GameteSelector {
    select_maternal_homolog: bool,
    crossover_probability: f32,
    max_segments: u8,
    segments: u8,
    seen_locus: bool,
}

impl GameteSelector {
    fn new(select_maternal_homolog: bool, crossover_probability: f32, max_segments: u8) -> Self {
        Self { select_maternal_homolog, crossover_probability, max_segments, segments: 1, seen_locus: false }
    }
    fn select_continuous(&mut self, locus: &ContinuousLocus, rng: &mut SeededRng) -> f32 {
        self.maybe_cross(rng);
        if self.select_maternal_homolog {
            locus.maternal
        } else {
            locus.paternal
        }
    }
    fn select_discrete<T: Copy>(&mut self, locus: &DiscreteLocus<T>, rng: &mut SeededRng) -> DiscreteAllele<T> {
        self.maybe_cross(rng);
        if self.select_maternal_homolog {
            locus.maternal
        } else {
            locus.paternal
        }
    }
    fn maybe_cross(&mut self, rng: &mut SeededRng) {
        if self.seen_locus && self.segments < self.max_segments && rng.next_unit() < self.crossover_probability {
            self.select_maternal_homolog = !self.select_maternal_homolog;
            self.segments += 1;
        }
        self.seen_locus = true;
    }
}

struct SeededRng(u64);

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self(nonzero_mix(seed))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        nonzero_mix(self.0)
    }
    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 / (1_u32 << 24) as f32
    }
    fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
    fn choose_index(&mut self, len: usize) -> usize {
        (self.next_u64() % len as u64) as usize
    }
}

fn choose_child_foundation(m: &CreatureGenome, p: &CreatureGenome, rng: &mut SeededRng) -> FoundationGeneticIdentity {
    if m.foundation == p.foundation {
        m.foundation
    } else if m.foundation.version != p.foundation.version {
        if m.foundation.version > p.foundation.version {
            m.foundation
        } else {
            p.foundation
        }
    } else if rng.next_bool() {
        m.foundation
    } else {
        p.foundation
    }
}

#[allow(clippy::too_many_arguments)]
fn child_continuous(
    m_locus: &ContinuousLocus,
    p_locus: &ContinuousLocus,
    m_sel: &mut GameteSelector,
    p_sel: &mut GameteSelector,
    ctx: &mut ReproductionContext,
    chromosome: ChromosomeKind,
    locus_index: u16,
    mutation_upper_override: Option<f32>,
) -> ContractResult<ContinuousLocus> {
    m_locus.validate_contract()?;
    p_locus.validate_contract()?;
    bail_if!(
        m_locus.lower.to_bits() != p_locus.lower.to_bits() || m_locus.upper.to_bits() != p_locus.upper.to_bits(),
        InvalidGeneticBounds,
    );
    let mut maternal = m_sel.select_continuous(m_locus, &mut ctx.rng);
    let mut paternal = p_sel.select_continuous(p_locus, &mut ctx.rng);
    let upper = mutation_upper_override.unwrap_or(m_locus.upper).min(m_locus.upper);
    mutate_continuous_value(
        &mut maternal,
        (m_locus.lower, upper),
        None,
        chromosome,
        locus_index,
        AlleleSide::Maternal,
        ctx,
    )?;
    mutate_continuous_value(
        &mut paternal,
        (p_locus.lower, upper),
        None,
        chromosome,
        locus_index,
        AlleleSide::Paternal,
        ctx,
    )?;
    ContinuousLocus::with_bounds(
        maternal,
        paternal,
        m_locus.lower,
        m_locus.upper,
        (m_locus.maternal_weight + p_locus.maternal_weight) * 0.5,
    )
}

enum MutationLimit {
    Floor(f32),
    Ceiling(f32),
    Range(f32, f32),
}

impl MutationLimit {
    fn apply(self, before: f32, proposal: f32, lower: f32, upper: f32) -> ContractResult<f32> {
        validate_finite(proposal)?;
        let (lo, hi) = match self {
            Self::Floor(min) => (min.min(before), upper),
            Self::Ceiling(max) => (lower, max.max(before)),
            Self::Range(min, max) => (min.min(before), max.max(before)),
        };
        let value = match self {
            Self::Floor(_) if proposal > upper => reflect_into_bounds(proposal, lower, upper)?,
            Self::Ceiling(_) if proposal < lower => reflect_into_bounds(proposal, lower, upper)?,
            _ => proposal,
        };
        Ok(value.clamp(lo.max(lower), hi.min(upper)))
    }
}

fn mutate_continuous_value(
    value: &mut f32,
    (lower, upper): (f32, f32),
    zero_flow: Option<f32>,
    chromosome: ChromosomeKind,
    locus_index: u16,
    allele: AlleleSide,
    ctx: &mut ReproductionContext,
) -> ContractResult<()> {
    if ctx.mutations.len() >= SHARED_MUTATION_BUDGET || ctx.rng.next_unit() >= ctx.settings.mutation_rate {
        return Ok(());
    }
    let before = *value;
    let signed = ctx.rng.next_unit().mul_add(2.0, -1.0);
    let learning_rate = ctx.brain_class == BrainCapacityClass::N2048_ID
        && chromosome == ChromosomeKind::Brain
        && matches!(locus_index, 73 | 77..=80 | 82..=83);
    let scale =
        if learning_rate { before.abs().max(0.001) } else { zero_flow.map_or(1.0, |o| (before - o).abs().max(1e-5)) };
    let candidate = before + signed * ctx.settings.max_mutation_delta * scale;
    validate_finite(candidate)?;
    let after = if let Some(limit) = ctx.mutation_limit(chromosome, locus_index) {
        limit.apply(before, candidate, lower, upper)?
    } else if (learning_rate || zero_flow.is_some()) && (lower..=upper).contains(&candidate) {
        candidate
    } else {
        reflect_into_bounds(candidate, lower, upper)?
    };
    *value = after;
    if before.to_bits() != after.to_bits() {
        ctx.mutations.push(MutationRecord::Continuous { chromosome, locus_index, allele, before, after, lower, upper });
    }
    Ok(())
}

fn reflect_into_bounds(value: f32, lower: f32, upper: f32) -> ContractResult<f32> {
    for c in [value, lower, upper] {
        validate_finite(c)?;
    }
    let width = upper - lower;
    bail_if!(width <= 0.0, InvalidGeneticBounds);
    let offset = (value - lower).rem_euclid(width * 2.0);
    Ok(if offset <= width { lower + offset } else { upper - (offset - width) })
}

trait DiscreteDomain: Copy + PartialEq {
    fn values() -> &'static [Self];
    fn code(self) -> u16;
    fn mutation_dominance(self) -> AlleleDominance;
}

macro_rules! impl_discrete_domain {
    ($ty:ident, [$($v:ident => ($code:literal, $dom:ident)),+ $(,)?]) => {
        impl DiscreteDomain for $ty {
            fn values() -> &'static [Self] { &[$(Self::$v),+] }
            fn code(self) -> u16 { match self { $(Self::$v => $code),+ } }
            fn mutation_dominance(self) -> AlleleDominance { match self { $(Self::$v => AlleleDominance::$dom),+ } }
        }
    };
}
impl_discrete_domain!(BodyFrame, [Light => (0, Recessive), Balanced => (1, Dominant), Sturdy => (2, Recessive)]);
impl_discrete_domain!(MatePreference, [Novelty => (0, Recessive), Similarity => (1, Dominant), Health => (2, Codominant)]);
impl_discrete_domain!(StarterVocabularyProfile, [Minimal => (0, Recessive), Foraging => (1, Codominant), Social => (2, Codominant)]);

fn mutate_discrete_allele<T: DiscreteDomain + 'static>(
    allele: &mut DiscreteAllele<T>,
    chromosome: ChromosomeKind,
    locus_index: u16,
    side: AlleleSide,
    ctx: &mut ReproductionContext,
) {
    let values = T::values();
    if ctx.mutations.len() >= SHARED_MUTATION_BUDGET
        || values.len() < 2
        || ctx.rng.next_unit() >= ctx.settings.discrete_mutation_rate
    {
        return;
    }
    let before = allele.value;
    let cur = values.iter().position(|&v| v == before).expect("discrete allele must belong to its declared domain");
    let offset = 1 + ctx.rng.choose_index(values.len() - 1);
    allele.value = values[(cur + offset) % values.len()];
    allele.dominance = allele.value.mutation_dominance();
    ctx.mutations.push(MutationRecord::Discrete {
        chromosome,
        locus_index,
        allele: side,
        before: before.code(),
        after: allele.value.code(),
    });
}

fn recombine_body(
    m: &BodyChromosome,
    p: &BodyChromosome,
    ctx: &mut ReproductionContext,
) -> ContractResult<BodyChromosome> {
    let mut r = Recombiner::new(ChromosomeKind::Body, ctx);
    let out = BodyChromosome {
        size: r.cont(&m.size, &p.size, 0, None)?,
        metabolic_efficiency: r.cont(&m.metabolic_efficiency, &p.metabolic_efficiency, 1, None)?,
        sensory_acuity: r.cont(&m.sensory_acuity, &p.sensory_acuity, 2, None)?,
        movement_efficiency: r.cont(&m.movement_efficiency, &p.movement_efficiency, 3, None)?,
        lifespan: r.cont(&m.lifespan, &p.lifespan, 4, None)?,
        injury_resistance: r.cont(&m.injury_resistance, &p.injury_resistance, 5, None)?,
        temperature_tolerance: r.cont(&m.temperature_tolerance, &p.temperature_tolerance, 6, None)?,
        appearance_hue: r.cont(&m.appearance_hue, &p.appearance_hue, 7, None)?,
        frame: r.disc(&m.frame, &p.frame, 8),
        metabolic_turnover_log2: r.cont(&m.metabolic_turnover_log2, &p.metabolic_turnover_log2, 9, None)?,
    };
    r.finish();
    Ok(out)
}

fn recombine_brain(
    m: &BrainChromosome,
    p: &BrainChromosome,
    ctx: &mut ReproductionContext,
) -> ContractResult<BrainChromosome> {
    let mut r = Recombiner::new(ChromosomeKind::Brain, ctx);
    let brain_class = DiscreteLocus::new(
        r.mat.select_discrete(&m.brain_class, &mut r.ctx.rng),
        r.pat.select_discrete(&p.brain_class, &mut r.ctx.rng),
    );
    let class = m.expressed_brain_class()?;
    let (maternal_architecture, maternal_learning, maternal_distance_gain) =
        construction_gamete(&m.construction, &mut r.mat, r.ctx, AlleleSide::Maternal, class)?;
    let (paternal_architecture, paternal_learning, paternal_distance_gain) =
        construction_gamete(&p.construction, &mut r.pat, r.ctx, AlleleSide::Paternal, class)?;
    let episodic_capacity_log2 = match (m.construction.episodic_capacity_log2, p.construction.episodic_capacity_log2) {
        (None, None) => None,
        (l, ri) => {
            let legacy = BrainConstructionChromosome::memory_locus(256)?;
            Some(r.cont(&l.unwrap_or(legacy), &ri.unwrap_or(legacy), 99, None)?)
        }
    };
    let (left, right) = if r.mat.select_maternal_homolog {
        (&m.construction, &p.construction)
    } else {
        (&p.construction, &m.construction)
    };
    let inherited_wiring = left.inherited_wiring.as_ref().or(right.inherited_wiring.as_ref()).cloned();
    let n2048_germline_branches = match &inherited_wiring {
        Some(w) => Some(w.dendritic_branches.branches().len() as u16),
        None => left
            .n2048_germline_branches
            .max(right.n2048_germline_branches)
            .or_else(|| (class == BrainCapacityClass::N2048_ID).then_some(0)),
    };
    let out = BrainChromosome {
        construction: BrainConstructionChromosome {
            n2048_germline_branches,
            inherited_wiring,
            episodic_capacity_log2,
            maternal_distance_gain,
            paternal_distance_gain,
            maternal_architecture,
            paternal_architecture,
            maternal_learning,
            paternal_learning,
        },
        brain_class,
        sensory_lobe_ratio: r.cont(&m.sensory_lobe_ratio, &p.sensory_lobe_ratio, 1, None)?,
        association_lobe_ratio: r.cont(&m.association_lobe_ratio, &p.association_lobe_ratio, 2, None)?,
        working_memory_ratio: r.cont(&m.working_memory_ratio, &p.working_memory_ratio, 3, None)?,
        connectivity_density: r.cont(&m.connectivity_density, &p.connectivity_density, 4, None)?,
        plasticity: r.cont(&m.plasticity, &p.plasticity, 5, None)?,
        receptor_sensitivity: r.cont(&m.receptor_sensitivity, &p.receptor_sensitivity, 6, None)?,
        genetic_weight_variation: r.cont(&m.genetic_weight_variation, &p.genetic_weight_variation, 7, None)?,
    };
    r.finish();
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn inherited_parameter(
    a: f32,
    b: f32,
    lower: f32,
    upper: f32,
    zero_flow: Option<f32>,
    selector: &mut GameteSelector,
    ctx: &mut ReproductionContext,
    chromosome: ChromosomeKind,
    index: u16,
    side: AlleleSide,
) -> ContractResult<f32> {
    if lower == upper {
        selector.maybe_cross(&mut ctx.rng);
        return Ok(lower);
    }
    let locus = ContinuousLocus::with_bounds(a, b, lower, upper, 0.5)?;
    let mut value = selector.select_continuous(&locus, &mut ctx.rng);
    if chromosome == ChromosomeKind::Brain && (64..=72).contains(&index) {
        if ctx.mutations.len() < SHARED_MUTATION_BUDGET && ctx.rng.next_unit() < ctx.settings.discrete_mutation_rate {
            let before = value;
            let relative = ctx.brain_class == BrainCapacityClass::N2048_ID;
            let step = if relative && ctx.settings.max_mutation_delta == 0.0 {
                0.0
            } else {
                (ctx.settings.max_mutation_delta * if relative { before } else { upper - lower }).round().max(1.0)
            };
            let delta = if ctx.rng.next_bool() { step } else { -step };
            value = match ctx.mutation_limit(chromosome, index) {
                Some(limit) => limit.apply(before, before + delta, lower, upper)?,
                None => reflect_into_bounds(before + delta, lower, upper)?,
            }
            .round()
            .clamp(lower, upper);
            if before != value {
                ctx.mutations.push(MutationRecord::Continuous {
                    chromosome,
                    locus_index: index,
                    allele: side,
                    before,
                    after: value,
                    lower,
                    upper,
                });
            }
        }
        return Ok(value);
    }
    mutate_continuous_value(&mut value, (lower, upper), zero_flow, chromosome, index, side, ctx)?;
    Ok(value)
}

fn graph_gamete(
    chromosome: &BiochemicalGraphChromosome,
    selector: &mut GameteSelector,
    ctx: &mut ReproductionContext,
    side: AlleleSide,
) -> ContractResult<BiochemicalPhenotype> {
    let reversed = !selector.select_maternal_homolog;
    let (a, b) = if reversed {
        (&chromosome.paternal, &chromosome.maternal)
    } else {
        (&chromosome.maternal, &chromosome.paternal)
    };
    let mut index = 256_u16;
    a.map_homologous_parameters(b, |l, r, lower, upper, zero_flow| {
        let (l, r) = if reversed { (r, l) } else { (l, r) };
        let res =
            inherited_parameter(l, r, lower, upper, zero_flow, selector, ctx, ChromosomeKind::Chemistry, index, side);
        index = index.checked_add(1).ok_or(ContractError::MutationOverflow)?;
        res
    })
}

fn construction_gamete(
    c: &BrainConstructionChromosome,
    selector: &mut GameteSelector,
    ctx: &mut ReproductionContext,
    side: AlleleSide,
    class: BrainClassId,
) -> ContractResult<(crate::genome::CognitiveArchitectureGenomeParameters, crate::PlasticityGenomeParameters, f32)> {
    let reverse = !selector.select_maternal_homolog;
    let (a, b) = if reverse {
        (&c.paternal_architecture, &c.maternal_architecture)
    } else {
        (&c.maternal_architecture, &c.paternal_architecture)
    };
    let arch = a.map_inherited_parameters(b, class, |locus, l, r, lo, hi| {
        let (l, r) = if reverse { (r, l) } else { (l, r) };
        inherited_parameter(l, r, lo, hi, None, selector, ctx, ChromosomeKind::Brain, locus, side)
    })?;
    let learning = c.maternal_learning.map_inherited_parameters(&c.paternal_learning, |locus, l, r, lo, hi| {
        inherited_parameter(l, r, lo, hi, None, selector, ctx, ChromosomeKind::Brain, locus, side)
    })?;
    ctx.mutations.retain_mut(|record| {
        if let MutationRecord::Continuous {
            chromosome: ChromosomeKind::Brain,
            locus_index,
            allele,
            before,
            after,
            ..
        } = record
        {
            if *allele != side {
                return true;
            }
            match *locus_index {
                68 => *after = f32::from(arch.motor_head_count()),
                85 => *after = learning.fast_bounds().0,
                86 => *after = learning.fast_bounds().1,
                _ => return true,
            }
            return *before != *after;
        }
        true
    });
    let credit_src = if selector.select_maternal_homolog { &c.maternal_learning } else { &c.paternal_learning };
    let learning = learning.with_inherited_decoder_policies_from(credit_src);
    let dist = if selector.select_maternal_homolog { c.maternal_distance_gain } else { c.paternal_distance_gain };
    Ok((arch, learning, dist))
}

fn recombine_chemistry(
    m: &ChemistryChromosome,
    p: &ChemistryChromosome,
    ctx: &mut ReproductionContext,
) -> ContractResult<ChemistryChromosome> {
    let mut r = Recombiner::new(ChromosomeKind::Chemistry, ctx);
    let graph = BiochemicalGraphChromosome::new(
        graph_gamete(&m.graph, &mut r.mat, r.ctx, AlleleSide::Maternal)?,
        graph_gamete(&p.graph, &mut r.pat, r.ctx, AlleleSide::Paternal)?,
        if r.ctx.rng.next_bool() { AlleleSide::Maternal } else { AlleleSide::Paternal },
    )?;
    let out = ChemistryChromosome {
        graph,
        stress_baseline: r.cont(&m.stress_baseline, &p.stress_baseline, 0, None)?,
        reward_sensitivity: r.cont(&m.reward_sensitivity, &p.reward_sensitivity, 1, None)?,
        bonding_sensitivity: r.cont(&m.bonding_sensitivity, &p.bonding_sensitivity, 2, None)?,
        hormone_production: r.cont(&m.hormone_production, &p.hormone_production, 3, None)?,
        hormone_decay: r.cont(&m.hormone_decay, &p.hormone_decay, 4, None)?,
        hunger_threshold: r.cont(&m.hunger_threshold, &p.hunger_threshold, 5, None)?,
        fatigue_threshold: r.cont(&m.fatigue_threshold, &p.fatigue_threshold, 6, None)?,
        sleep_threshold: r.cont(&m.sleep_threshold, &p.sleep_threshold, 7, None)?,
        reproductive_threshold: r.cont(&m.reproductive_threshold, &p.reproductive_threshold, 8, None)?,
        brain_atp_efficiency: r.cont(&m.brain_atp_efficiency, &p.brain_atp_efficiency, 9, None)?,
    };
    r.finish();
    Ok(out)
}

fn recombine_development(
    m: &DevelopmentChromosome,
    p: &DevelopmentChromosome,
    ctx: &mut ReproductionContext,
) -> ContractResult<DevelopmentChromosome> {
    let mut r = Recombiner::new(ChromosomeKind::Development, ctx);
    let out = DevelopmentChromosome {
        maturation_rate: r.cont(&m.maturation_rate, &p.maturation_rate, 0, None)?,
        puberty_onset: r.cont(&m.puberty_onset, &p.puberty_onset, 1, None)?,
        sensor_activation: r.cont(&m.sensor_activation, &p.sensor_activation, 2, None)?,
        lobe_activation: r.cont(&m.lobe_activation, &p.lobe_activation, 3, None)?,
        biochemical_activation: r.cont(&m.biochemical_activation, &p.biochemical_activation, 4, None)?,
        critical_period_open: r.cont(&m.critical_period_open, &p.critical_period_open, 5, None)?,
        critical_period_close: r.cont(&m.critical_period_close, &p.critical_period_close, 6, None)?,
        migration_checkpoint: r.cont(&m.migration_checkpoint, &p.migration_checkpoint, 7, None)?,
    };
    r.finish();
    Ok(out)
}

fn recombine_reproduction(
    m: &ReproductionChromosome,
    p: &ReproductionChromosome,
    ctx: &mut ReproductionContext,
) -> ContractResult<ReproductionChromosome> {
    let mut r = Recombiner::new(ChromosomeKind::Reproduction, ctx);
    let out = ReproductionChromosome {
        fertility: r.cont(&m.fertility, &p.fertility, 0, None)?,
        crossover_probability: r.cont(&m.crossover_probability, &p.crossover_probability, 1, None)?,
        max_crossover_segments: r.cont(&m.max_crossover_segments, &p.max_crossover_segments, 2, None)?,
        mutation_rate: r.cont(&m.mutation_rate, &p.mutation_rate, 3, None)?,
        discrete_mutation_rate: r.cont(&m.discrete_mutation_rate, &p.discrete_mutation_rate, 4, None)?,
        max_mutation_delta: r.cont(&m.max_mutation_delta, &p.max_mutation_delta, 5, Some(MAX_MUTATION_DELTA))?,
        parental_investment: r.cont(&m.parental_investment, &p.parental_investment, 6, None)?,
        mate_preference: r.disc(&m.mate_preference, &p.mate_preference, 7),
    };
    r.finish();
    Ok(out)
}

fn recombine_predisposition(
    m: &PredispositionChromosome,
    p: &PredispositionChromosome,
    ctx: &mut ReproductionContext,
) -> ContractResult<PredispositionChromosome> {
    let mut r = Recombiner::new(ChromosomeKind::Predisposition, ctx);
    let out = PredispositionChromosome {
        starter_vocabulary: r.disc(&m.starter_vocabulary, &p.starter_vocabulary, 0),
        reflex_strength: r.cont(&m.reflex_strength, &p.reflex_strength, 1, None)?,
        food_attraction: r.cont(&m.food_attraction, &p.food_attraction, 2, None)?,
        hazard_aversion: r.cont(&m.hazard_aversion, &p.hazard_aversion, 3, None)?,
        social_attention: r.cont(&m.social_attention, &p.social_attention, 4, None)?,
        novelty_bias: r.cont(&m.novelty_bias, &p.novelty_bias, 5, None)?,
    };
    r.finish();
    Ok(out)
}

fn recombine_kin_scent(
    maternal: Option<KinScentLoci>,
    paternal: Option<KinScentLoci>,
    ctx: &mut ReproductionContext,
) -> ContractResult<Option<KinScentLoci>> {
    if maternal.is_none() && paternal.is_none() {
        return Ok(None);
    }
    let neutral = KinScentLoci { maternal: [0.5; KIN_SCENT_CHANNELS], paternal: [0.5; KIN_SCENT_CHANNELS] };
    let mut pick = |parent: KinScentLoci, allele: AlleleSide| {
        let mut gamete = [0.0_f32; KIN_SCENT_CHANNELS];
        for (i, v) in gamete.iter_mut().enumerate() {
            let before = if ctx.rng.next_u64() & 1 == 0 { parent.maternal[i] } else { parent.paternal[i] };
            *v = before;
            if ctx.settings.mutation_rate > 0.0 && ctx.rng.next_unit() < ctx.settings.mutation_rate {
                let signed = ctx.rng.next_unit().mul_add(2.0, -1.0);
                *v = (before + signed * ctx.settings.max_mutation_delta * 0.5).clamp(0.0, 1.0);
                if *v != before {
                    ctx.mutations.push(MutationRecord::Continuous {
                        chromosome: ChromosomeKind::KinScent,
                        locus_index: i as u16,
                        allele,
                        before,
                        after: *v,
                        lower: 0.0,
                        upper: 1.0,
                    });
                }
            }
        }
        gamete
    };
    let cm = pick(maternal.unwrap_or(neutral), AlleleSide::Maternal);
    let cp = pick(paternal.unwrap_or(neutral), AlleleSide::Paternal);
    KinScentLoci::new(cm, cp).map(Some)
}

impl Validate for CreatureGenome {
    fn validate_contract(&self) -> ContractResult<()> {
        if let Some(prior) = self.compact_development_prior {
            prior.validate_contract()?;
        }
        if let Some(scent) = self.kin_scent {
            scent.validate_contract()?;
        }
        crate::require_version(SchemaKind::Genome, CREATURE_GENOME_SCHEMA_VERSION, self.schema_version)?;
        self.id.validate()?;
        self.lineage_id.validate()?;
        bail_if!(self.conception_seed == 0 || !matches!(self.parent_genome_ids.len(), 0 | 2), ContractError::InvalidId);
        self.parent_genome_ids.iter().try_for_each(|p| p.validate().map(|_| ()))?;
        self.foundation.validate_contract()?;
        if let Some(seed) = self.n2048_sensor_layout_seed {
            bail_if!(
                seed == 0
                    || !self
                        .n2048_foundation_candidate
                        .as_ref()
                        .is_some_and(|a| a.manifest().foundation_id() == crate::FoundationId::N2048_V1),
                ContractError::PhenotypeCompile,
            );
        }
        if let Some(asset) = &self.n2048_foundation_candidate {
            asset.encode_canonical()?;
            let m = asset.manifest();
            bail_if!(
                self.foundation.brain_class_id != BrainCapacityClass::N2048_ID
                    || m.capacity_class_id() != BrainCapacityClass::N2048_ID
                    || m.foundation_id().raw() != self.foundation.foundation_id
                    || m.foundation_version().raw() != u32::from(self.foundation.version)
                    || m.compatibility_family_id().raw() != self.foundation.compatibility_family_id,
                ContractError::PhenotypeCompile,
            );
        }
        self.provenance.validate_contract()?;
        bail_if!(
            self.provenance.conception_seed != self.conception_seed
                || self.provenance.ordinary_birth != (self.parent_genome_ids.len() == 2),
            ContractError::InvalidId,
        );
        self.body.validate_contract()?;
        self.brain.validate_contract()?;
        self.chemistry.validate_contract()?;
        self.development.validate_contract()?;
        self.reproduction.validate_contract()?;
        self.predisposition.validate_contract()?;
        crate::reject_if(self.expressed_brain_class()? != self.foundation.brain_class_id, IncompatibleGeneticClass)
    }
}

fn validate_loci(loci: &[&ContinuousLocus]) -> ContractResult<()> {
    loci.iter().try_for_each(|l| l.validate_contract())
}

fn nonzero_mix(v: u64) -> u64 {
    let m = crate::canonical_digest::splitmix64(v);
    if m == 0 {
        1
    } else {
        m
    }
}
