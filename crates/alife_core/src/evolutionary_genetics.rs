//! Diploid genomes, chromosomes, and allele expression.

mod prenatal;
pub use prenatal::{PrenatalCheck, PrenatalCircuit};

use serde::{Deserialize, Serialize};

use crate::{
    validate_finite, BiochemicalPhenotype, BrainCapacityClass, BrainClassId, BrainGenome, CriticalPeriod,
    CrossoverPolicy, DevelopmentStage, DevelopmentState, DevelopmentalMilestone, DevelopmentalSchedule,
    EndocrineProfile, EndocrineSnapshot, GenomeId, HomeostaticParameters, InheritancePolicy, InnatePriorityGenes,
    LanguageTokenId, LineageId, LobeKind, LobeRatioOverride, LobeRatioPlan, MotorAffordanceGene, MotorAffordanceKind,
    MutationRates, NormalizedScalar, ProjectionPlasticityMask, ScaffoldContractError, SchemaKind, SensorChannelGene,
    SensorChannelKind, SensorLayoutGene, Tick, Validate,
};

pub const CREATURE_GENOME_SCHEMA_VERSION: u16 = 3;
pub const MAX_CROSSOVER_SEGMENTS: u8 = 8;
pub const MAX_MUTATION_DELTA: f32 = 0.25;
pub const KIN_SCENT_CHANNELS: usize = 4;

/// Heritable diploid kin-scent signature used for emergent family/clan recognition.
/// Legacy genomes and benchmarks omit this field (`None`) and experience zero change.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KinScentLoci {
    pub maternal: [f32; KIN_SCENT_CHANNELS],
    pub paternal: [f32; KIN_SCENT_CHANNELS],
}

impl KinScentLoci {
    pub fn new(
        maternal: [f32; KIN_SCENT_CHANNELS],
        paternal: [f32; KIN_SCENT_CHANNELS],
    ) -> Result<Self, ScaffoldContractError> {
        let loci = Self { maternal, paternal };
        loci.validate_contract()?;
        Ok(loci)
    }

    pub fn homozygous(signature: [f32; KIN_SCENT_CHANNELS]) -> Result<Self, ScaffoldContractError> {
        Self::new(signature, signature)
    }

    /// Codominant expressed scent profile in `[0.0, 1.0]^4`.
    pub fn expressed(&self) -> [f32; KIN_SCENT_CHANNELS] {
        let mut out = [0.0; KIN_SCENT_CHANNELS];
        for i in 0..KIN_SCENT_CHANNELS {
            out[i] = ((self.maternal[i] + self.paternal[i]) * 0.5).clamp(0.0, 1.0);
        }
        out
    }

    /// Normalized scent similarity in `[0.0, 1.0]` (`1.0` = identical kin scent).
    pub fn similarity(a: [f32; KIN_SCENT_CHANNELS], b: [f32; KIN_SCENT_CHANNELS]) -> f32 {
        let mut diff = 0.0_f32;
        for i in 0..KIN_SCENT_CHANNELS {
            diff += (a[i] - b[i]).abs();
        }
        (1.0 - diff / KIN_SCENT_CHANNELS as f32).clamp(0.0, 1.0)
    }
}

impl Validate for KinScentLoci {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        for value in self.maternal.iter().chain(self.paternal.iter()) {
            validate_finite(*value)?;
            if !(0.0..=1.0).contains(value) {
                return Err(ScaffoldContractError::InvalidGeneticBounds);
            }
        }
        Ok(())
    }
}

// Scent already mutated independently of the cap shared by chromosomes and
// genetic weights. Logging those changes must never displace a weight draw.
const SHARED_MUTATION_BUDGET: usize = 4096;
/// Maximum birth journal length including one change per diploid scent allele.
pub const MAX_MUTATION_RECORDS: usize = SHARED_MUTATION_BUDGET + 2 * KIN_SCENT_CHANNELS;

// Ancestral neutral bands for Standard2048 allocation loci. Reused by founder
// construction, signed allocation expression, and Standard2048 new-mutation floors.
const N2048_SENSORY_NEUTRAL_BAND: (f32, f32) = (0.20, 0.23);
const N2048_ASSOCIATION_NEUTRAL_BAND: (f32, f32) = (0.26, 0.30);
const N2048_WORKING_MEMORY_NEUTRAL_BAND: (f32, f32) = (0.10, 0.13);
const N2048_CONNECTIVITY_NEUTRAL_BAND: (f32, f32) = (0.45, 0.52);
// Shared Hebbian enable threshold for expression and Standard2048 new mutations.
const HEBBIAN_PLASTICITY_THRESHOLD: f32 = 0.10;
// Founder allele band for receptor_sensitivity; its lower allele is the Standard2048 floor.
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
    /// The exact same operation order as ordinary equal-weight expression.
    /// Default-centered modifiers must not introduce floating-point drift.
    pub fn midpoint_value(maternal: f32, paternal: f32) -> f32 {
        maternal.mul_add(0.5, paternal * 0.5)
    }
    pub fn mean(maternal: f32, paternal: f32) -> Result<Self, ScaffoldContractError> {
        Self::with_bounds(maternal, paternal, 0.0, 1.0, 0.5)
    }
    pub fn with_bounds(
        maternal: f32,
        paternal: f32,
        lower: f32,
        upper: f32,
        maternal_weight: f32,
    ) -> Result<Self, ScaffoldContractError> {
        let locus = Self { maternal, paternal, lower, upper, maternal_weight };
        locus.validate_contract()?;
        Ok(locus)
    }
    pub fn expressed(self) -> Result<f32, ScaffoldContractError> {
        self.validate_contract()?;
        let value = self.maternal.mul_add(self.maternal_weight, self.paternal * (1.0 - self.maternal_weight));
        validate_finite(value)?;
        if (self.lower..=self.upper).contains(&value) {
            Ok(value)
        } else {
            Err(ScaffoldContractError::InvalidGeneticBounds)
        }
    }
}

impl Validate for ContinuousLocus {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        for value in [self.maternal, self.paternal, self.lower, self.upper, self.maternal_weight] {
            validate_finite(value)?;
        }
        if self.lower >= self.upper
            || !(self.lower..=self.upper).contains(&self.maternal)
            || !(self.lower..=self.upper).contains(&self.paternal)
            || !(0.0..1.0).contains(&self.maternal_weight)
        {
            return Err(ScaffoldContractError::InvalidGeneticBounds);
        }
        Ok(())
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
    /// Independently sampled channels. Only mutation records use this tag.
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
    /// Mutation to an inherited V2 genetic synapse weight, not lifetime learning.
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
    /// Recorded substitutions only. Legacy histories cannot recover omitted scent changes.
    pub fn kin_scent_mutations(&self) -> impl Iterator<Item = &MutationRecord> {
        self.mutations.iter().filter(|record| record.is_kin_scent())
    }

    fn founder(seed: u64) -> Self {
        Self { conception_seed: seed, ordinary_birth: false, recombination: Vec::new(), mutations: Vec::new() }
    }
}

impl Validate for GeneticLineageProvenance {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.conception_seed == 0
            || self.mutations.len() > MAX_MUTATION_RECORDS
            || (self.ordinary_birth && self.recombination.len() != 6)
            || (!self.ordinary_birth && (!self.recombination.is_empty() || !self.mutations.is_empty()))
        {
            return Err(ScaffoldContractError::MutationOverflow);
        }
        let mut seen_chromosomes = [false; 6];
        for record in &self.recombination {
            let chromosome_index = match record.chromosome {
                ChromosomeKind::Body => 0,
                ChromosomeKind::Brain => 1,
                ChromosomeKind::Chemistry => 2,
                ChromosomeKind::Development => 3,
                ChromosomeKind::Reproduction => 4,
                ChromosomeKind::Predisposition => 5,
                ChromosomeKind::KinScent => return Err(ScaffoldContractError::MutationOverflow),
            };
            if record.maternal_segments == 0
                || record.paternal_segments == 0
                || record.maternal_segments > MAX_CROSSOVER_SEGMENTS
                || record.paternal_segments > MAX_CROSSOVER_SEGMENTS
                || seen_chromosomes[chromosome_index]
            {
                return Err(ScaffoldContractError::MutationOverflow);
            }
            seen_chromosomes[chromosome_index] = true;
        }
        let mut seen_scent = [[false; KIN_SCENT_CHANNELS]; 2];
        let mut shared_records = self.mutations.len();
        for record in &self.mutations {
            match *record {
                MutationRecord::Continuous { chromosome, locus_index, allele, before, after, lower, upper } => {
                    for value in [before, after, lower, upper] {
                        validate_finite(value)?;
                    }
                    if lower >= upper
                        || !(lower..=upper).contains(&before)
                        || !(lower..=upper).contains(&after)
                        || before == after
                    {
                        return Err(ScaffoldContractError::MutationOverflow);
                    }
                    if chromosome == ChromosomeKind::KinScent {
                        let side = match allele {
                            AlleleSide::Maternal => 0,
                            AlleleSide::Paternal => 1,
                        };
                        let channel = usize::from(locus_index);
                        if lower != 0.0 || upper != 1.0 || channel >= KIN_SCENT_CHANNELS || seen_scent[side][channel] {
                            return Err(ScaffoldContractError::MutationOverflow);
                        }
                        seen_scent[side][channel] = true;
                        shared_records -= 1;
                    }
                }
                MutationRecord::Discrete { chromosome, before, after, .. }
                    if before == after || chromosome == ChromosomeKind::KinScent =>
                {
                    return Err(ScaffoldContractError::MutationOverflow);
                }
                MutationRecord::Discrete { .. } => {}
                MutationRecord::GeneticWeight { index, before, after } => {
                    validate_finite(before)?;
                    validate_finite(after)?;
                    if usize::from(index) >= 32_768 || before.to_bits() == after.to_bits() {
                        return Err(ScaffoldContractError::MutationOverflow);
                    }
                }
            }
        }
        if shared_records > SHARED_MUTATION_BUDGET {
            return Err(ScaffoldContractError::MutationOverflow);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyChromosome {
    pub size: ContinuousLocus,
    pub metabolic_efficiency: ContinuousLocus,
    /// Log2 reserve turnover per biological workload, bounded to [-10, 0].
    /// Zero preserves legacy economics; logarithmic mutation stays positive.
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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.metabolic_turnover_log2.lower != -10.0 || self.metabolic_turnover_log2.upper != 0.0 {
            return Err(ScaffoldContractError::InvalidGeneticBounds);
        }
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

fn is_legacy_metabolic_turnover(value: &ContinuousLocus) -> bool {
    *value == legacy_metabolic_turnover()
}

fn legacy_turnover_rate() -> f32 {
    1.0
}
fn is_legacy_turnover_rate(value: &f32) -> bool {
    *value == 1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainConstructionChromosome {
    /// Present for fresh N2048 V1 founders and inherited by their descendants.
    /// This is a size constraint on immutable topology, never acquired state.
    /// Absent in earlier genomes so they re-express with their original layout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n2048_germline_branches: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "crate::dendritic::option_arc_wiring_serde")]
    pub inherited_wiring: Option<std::sync::Arc<crate::dendritic::InheritedNeuralWiring>>,
    /// Opt-in independent storage gene. Log2 encoding allows small relative
    /// changes across the whole bank range. Legacy crosses consume no draw.
    /// Standard2048 protects the founder bank of 256 episodes (log2 = 8).
    /// A four-episode bank impaired feeding. Retaining all 256 is a precaution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episodic_capacity_log2: Option<ContinuousLocus>,
    /// Whole, linked birth-prior alleles; absent legacy values are identity gain.
    /// They never contain or rewrite acquired neural weights.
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
    fn memory_locus(capacity: u32) -> Result<ContinuousLocus, ScaffoldContractError> {
        let value = (capacity as f32).log2();
        ContinuousLocus::with_bounds(
            value,
            value,
            (crate::MEMORY_RECALL_TOP_K as f32).log2(),
            (crate::MEMORY_BANK_MAX_CAPACITY as f32).log2(),
            0.5,
        )
    }

    pub fn set_episodic_capacity(&mut self, capacity: u32) -> Result<(), ScaffoldContractError> {
        self.episodic_capacity_log2 = Some(Self::memory_locus(capacity)?);
        Ok(())
    }

    pub fn episodic_capacity(&self) -> Result<u32, ScaffoldContractError> {
        match self.episodic_capacity_log2 {
            None => Ok(crate::NeuralAllocationV1::default().episodic_capacity),
            Some(locus) => {
                let reference = Self::memory_locus(256)?;
                if locus.lower != reference.lower || locus.upper != reference.upper {
                    return Err(ScaffoldContractError::InvalidGeneticBounds);
                }
                Ok((f64::from(locus.expressed()?).exp2().round() as u32).min(crate::MEMORY_BANK_MAX_CAPACITY as u32))
            }
        }
    }

    fn is_default(&self) -> bool {
        self == &Self::default()
    }
    fn validate(&self) -> Result<(), ScaffoldContractError> {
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
    /// Optional in old saves; these are construction parameters, never lifetime state.
    #[serde(default, skip_serializing_if = "BrainConstructionChromosome::is_default")]
    pub construction: BrainConstructionChromosome,
    /// Inherited unchanged so the trained brain retains compatible coordinates.
    pub brain_class: DiscreteLocus<BrainClassId>,
    /// Standard2048 minimum 0.20 preserves the trained sensory outputs.
    pub sensory_lobe_ratio: ContinuousLocus,
    /// Standard2048 minimum 0.26 keeps the trained association outputs connected.
    pub association_lobe_ratio: ContinuousLocus,
    /// Standard2048 minimum 0.10 keeps trained working-memory outputs connected.
    pub working_memory_ratio: ContinuousLocus,
    /// Standard2048 minimum 0.45 avoids withdrawing trained recurrent connections.
    pub connectivity_density: ContinuousLocus,
    /// Standard2048 minimum 0.10 keeps Hebbian learning enabled. R83 could
    /// still survive with all 24,576 recurrent learning sites disabled at zero.
    pub plasticity: ContinuousLocus,
    /// Standard2048 minimum 0.50 preserves the lower founder allele as a
    /// precaution. Lower sensitivity can remove sensory inputs.
    pub receptor_sensitivity: ContinuousLocus,
    /// Procedural construction diversity; inactive for exact trained foundations.
    #[serde(rename = "genetic_weight_bias", alias = "genetic_weight_variation")]
    pub genetic_weight_variation: ContinuousLocus,
}

impl BrainChromosome {
    /// Bind a checkpoint's expressed allocation to a fresh diploid genotype.
    /// Neutral loci retain the ordinary founder heterozygosity.
    pub fn inherit_allocation(&mut self, plan: crate::NeuralAllocationV1) -> Result<(), ScaffoldContractError> {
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
                let fraction = (f32::from(count.unsigned_abs()) - 0.5) / f32::from(limit);
                let value = if count > 0 { high + fraction * (1.0 - high) } else { low * (1.0 - fraction) };
                *gene = ContinuousLocus::mean(value, value)?;
            }
        }
        Ok(())
    }

    pub fn neural_allocation(&self) -> Result<crate::NeuralAllocationV1, ScaffoldContractError> {
        use crate::NeuralAllocationV1 as A;
        let mut plan = A { episodic_capacity: self.construction.episodic_capacity()?, ..A::default() };
        if self.construction.n2048_germline_branches.is_some() {
            // Each ancestral homolog already encodes the trained allocation.
            // Only the excess on each side is recruitment or withdrawal.
            let change = |gene: ContinuousLocus, (low, high): (f32, f32), limit: i16| {
                let dose = |v: f32| if v < low { (v - low) / low } else { (v - high).max(0.0) / (1.0 - high) };
                let value = dose(gene.maternal)
                    .mul_add(gene.maternal_weight, dose(gene.paternal) * (1.0 - gene.maternal_weight));
                (value * f32::from(limit)).abs().ceil().copysign(value) as i16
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
    pub fn expressed_brain_class(&self) -> Result<BrainClassId, ScaffoldContractError> {
        match self.brain_class.expressed() {
            DiscreteExpression::Single(class_id) => {
                BrainCapacityClass::production_for_id(class_id)?;
                Ok(class_id)
            }
            DiscreteExpression::Codominant(_, _) => Err(ScaffoldContractError::IncompatibleGeneticClass),
        }
    }
}

impl Validate for BrainChromosome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.construction.validate()?;
        if let Some(wiring) = &self.construction.inherited_wiring {
            let required =
                self.construction.n2048_germline_branches.ok_or(ScaffoldContractError::IncompatibleGeneticClass)?;
            wiring.validate(self.expressed_brain_class()?, required)?;
            if wiring.dendritic_branches.branches().len() != usize::from(required) {
                return Err(ScaffoldContractError::IncompatibleGeneticClass);
            }
        }
        if let Some(required) = self.construction.n2048_germline_branches {
            if self.expressed_brain_class()? != BrainCapacityClass::N2048_ID
                || usize::from(required) > crate::dendritic::MAX_DENDRITIC_BRANCHES
            {
                return Err(ScaffoldContractError::IncompatibleGeneticClass);
            }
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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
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

/// Diploid biochemical construction genes. These contain no live concentration state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiochemicalGraphChromosome {
    maternal: BiochemicalPhenotype,
    paternal: BiochemicalPhenotype,
    expressed_homolog: AlleleSide,
}

impl BiochemicalGraphChromosome {
    pub fn calibrate_founder_signals(&mut self) -> Result<(), ScaffoldContractError> {
        self.maternal.calibrate_continuous_signals()?;
        self.paternal.calibrate_continuous_signals()?;
        self.validate_contract()
    }
    fn map_homolog(
        mut self,
        side: AlleleSide,
        f: impl FnOnce(&BiochemicalPhenotype) -> Result<BiochemicalPhenotype, ScaffoldContractError>,
    ) -> Result<Self, ScaffoldContractError> {
        let homolog = match side {
            AlleleSide::Maternal => &mut self.maternal,
            AlleleSide::Paternal => &mut self.paternal,
        };
        *homolog = f(homolog)?;
        self.validate_contract()?;
        Ok(self)
    }
    pub fn with_health_distress(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_health_distress())
    }
    pub fn with_play_stimulation(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_play_stimulation())
    }
    pub fn with_social_disapproval_v1(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_social_disapproval_v1())
    }
    pub fn with_player_reward(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_player_reward())
    }
    pub fn with_waking_recovery(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_waking_recovery())
    }
    pub fn with_recovery_timescale_v1(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_recovery_timescale_v1())
    }
    pub fn with_awake_rest_recovery_v1(self, side: AlleleSide) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.clone().with_awake_rest_recovery_v1())
    }
    pub fn with_value_profile(
        self,
        side: AlleleSide,
        profile: crate::chemistry::BiologicalValueProfile,
    ) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.with_value_profile(profile))
    }
    pub fn new(
        maternal: BiochemicalPhenotype,
        paternal: BiochemicalPhenotype,
        expressed_homolog: AlleleSide,
    ) -> Result<Self, ScaffoldContractError> {
        let value = Self { maternal, paternal, expressed_homolog };
        value.validate_contract()?;
        Ok(value)
    }
    pub fn expressed(&self) -> &BiochemicalPhenotype {
        match self.expressed_homolog {
            AlleleSide::Maternal => &self.maternal,
            AlleleSide::Paternal => &self.paternal,
        }
    }
    pub fn with_reaction_rate(
        self,
        side: AlleleSide,
        reaction_index: usize,
        rate: f32,
    ) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.with_reaction_rate(reaction_index, rate))
    }
    pub fn with_emitter_expression_floor(
        self,
        side: AlleleSide,
        emitter_index: usize,
        floor: f32,
    ) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.with_emitter_expression_floor(emitter_index, floor))
    }
    pub fn with_emitter_gain(
        self,
        side: AlleleSide,
        emitter_index: usize,
        gain: f32,
    ) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.with_emitter_gain(emitter_index, gain))
    }
    pub fn with_receptor_nominal(
        self,
        side: AlleleSide,
        receptor_index: usize,
        nominal: f32,
    ) -> Result<Self, ScaffoldContractError> {
        self.map_homolog(side, |h| h.with_receptor_nominal(receptor_index, nominal))
    }
}

impl Validate for BiochemicalGraphChromosome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.maternal.validate_contract()?;
        self.paternal.validate_contract()?;
        Ok(())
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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_loci(&[
            &self.maturation_rate,
            &self.puberty_onset,
            &self.sensor_activation,
            &self.lobe_activation,
            &self.biochemical_activation,
            &self.critical_period_open,
            &self.critical_period_close,
            &self.migration_checkpoint,
        ])?;
        Ok(())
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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_loci(&[
            &self.fertility,
            &self.crossover_probability,
            &self.max_crossover_segments,
            &self.mutation_rate,
            &self.discrete_mutation_rate,
            &self.max_mutation_delta,
            &self.parental_investment,
        ])?;
        if self.max_mutation_delta.expressed()? > MAX_MUTATION_DELTA {
            return Err(ScaffoldContractError::MutationOverflow);
        }
        Ok(())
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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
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
    ) -> Result<Self, ScaffoldContractError> {
        let identity = Self { foundation_id, version, compatibility_family_id, brain_class_id };
        identity.validate_contract()?;
        Ok(identity)
    }
}

impl Validate for FoundationGeneticIdentity {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.foundation_id == 0 || self.version == 0 || self.compatibility_family_id == 0 {
            return Err(ScaffoldContractError::InvalidId);
        }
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
    pub nano512_readout_candidate: Option<crate::Nano512ReadoutCandidateV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nano512_action_credit_candidate_v2: Option<crate::Nano512ActionCreditCandidateV2>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n2048_foundation_candidate: Option<crate::FoundationWeightAsset>,
    /// Sensory coordinates inherited with a trained V1 policy. Bare foundations
    /// and genomes without a checkpoint use their individual scaffold layout.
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
    /// Legacy diagnostic projection only. Physiology uses `biochemical` exclusively.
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
    /// Chemical response to an encountered potential mate, not a candidate score
    /// or a controller that selects the creature's actions.
    pub fn mate_response(&self, own: &CreaturePhenotype, other: &CreaturePhenotype, health: f32) -> f32 {
        let difference = ((own.body.size_scale - other.body.size_scale).abs()
            + (own.body.metabolic_efficiency - other.body.metabolic_efficiency).abs()
            + (own.body.appearance_hue - other.body.appearance_hue).abs())
            / 3.0;
        let response = |preference| match preference {
            MatePreference::Health => health.clamp(0.0, 1.0),
            MatePreference::Similarity => 1.0 - difference,
            MatePreference::Novelty => 0.5 + 0.5 * difference,
        };
        match self.mate_preference {
            DiscreteExpression::Single(preference) => response(preference),
            DiscreteExpression::Codominant(a, b) => (response(a) + response(b)) * 0.5,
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
    pub fn with_compact_development_prior(
        mut self,
        prior: crate::CompactDevelopmentPriorV1,
    ) -> Result<Self, ScaffoldContractError> {
        if !self.parent_genome_ids.is_empty() || self.compact_development_prior.is_some() {
            return Err(ScaffoldContractError::InvalidGeneticBounds);
        }
        prior.validate_contract()?;
        let content = u64::from(u16::from_le_bytes(prior.canonical_bytes()));
        self.id = GenomeId(nonzero_mix(self.id.0 ^ content.rotate_left(19)));
        self.compact_development_prior = Some(prior);
        self.validate_contract()?;
        Ok(self)
    }
    /// Attach heritable diploid kin-scent loci to a genome without altering its brain.
    pub fn with_kin_scent(mut self, kin_scent: KinScentLoci) -> Result<Self, ScaffoldContractError> {
        kin_scent.validate_contract()?;
        self.kin_scent = Some(kin_scent);
        self.validate_contract()?;
        Ok(self)
    }
    /// Persist the exact inherited N2048 asset, never acquired life state.
    pub fn with_n2048_foundation_candidate(
        mut self,
        asset: crate::FoundationWeightAsset,
    ) -> Result<Self, ScaffoldContractError> {
        self.validate_contract()?;
        if self.foundation.brain_class_id != BrainCapacityClass::N2048_ID
            || asset.manifest().capacity_class_id() != BrainCapacityClass::N2048_ID
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        if asset.manifest().foundation_id() == crate::FoundationId::N2048_V1 {
            self.brain.construction.n2048_germline_branches.get_or_insert(0);
        }
        self.n2048_foundation_candidate = Some(asset);
        self.n2048_sensor_layout_seed = None;
        self.validate_contract()?;
        Ok(self)
    }

    /// Attach an explicit, sanitized fixed-graph prior to a fresh genome.
    pub fn with_nano512_readout_candidate(
        mut self,
        asset: &crate::FoundationWeightAsset,
    ) -> Result<Self, ScaffoldContractError> {
        self.validate_contract()?;
        let candidate = crate::Nano512ReadoutCandidateV1::new(asset)?;
        self.foundation = candidate.genetic_identity();
        self.nano512_readout_candidate = Some(candidate);
        self.nano512_action_credit_candidate_v2 = None;
        self.validate_contract()?;
        Ok(self)
    }
    pub fn with_nano512_action_credit_candidate(
        mut self,
        candidate: crate::Nano512ActionCreditCandidateV2,
    ) -> Result<Self, ScaffoldContractError> {
        self.validate_contract()?;
        self.foundation = candidate.source().genetic_identity();
        self.nano512_readout_candidate = None;
        self.nano512_action_credit_candidate_v2 = Some(candidate);
        self.validate_contract()?;
        Ok(self)
    }
    pub fn early_mammal_founder(
        species_seed: u64,
        foundation: FoundationGeneticIdentity,
    ) -> Result<Self, ScaffoldContractError> {
        if species_seed == 0 {
            return Err(ScaffoldContractError::InvalidId);
        }
        foundation.validate_contract()?;
        let class = foundation.brain_class_id;
        let recessive = AlleleDominance::Recessive;
        let dominant = AlleleDominance::Dominant;
        let codominant = AlleleDominance::Codominant;
        let genome = Self {
            schema_version: CREATURE_GENOME_SCHEMA_VERSION,
            id: GenomeId(nonzero_mix(species_seed ^ 0xE10_0001)),
            parent_genome_ids: Vec::new(),
            lineage_id: LineageId(nonzero_mix(species_seed ^ 0xE10_0002)),
            conception_seed: species_seed,
            foundation,
            nano512_readout_candidate: None,
            nano512_action_credit_candidate_v2: None,
            n2048_foundation_candidate: None,
            n2048_sensor_layout_seed: None,
            compact_development_prior: None,
            kin_scent: None,
            provenance: GeneticLineageProvenance::founder(species_seed),
            body: BodyChromosome {
                size: ContinuousLocus::mean(0.42, 0.48)?,
                metabolic_efficiency: ContinuousLocus::mean(0.56, 0.61)?,
                metabolic_turnover_log2: legacy_metabolic_turnover(),
                sensory_acuity: ContinuousLocus::mean(0.48, 0.55)?,
                movement_efficiency: ContinuousLocus::mean(0.50, 0.57)?,
                lifespan: ContinuousLocus::mean(0.44, 0.51)?,
                injury_resistance: ContinuousLocus::mean(0.38, 0.46)?,
                temperature_tolerance: ContinuousLocus::mean(0.47, 0.54)?,
                appearance_hue: ContinuousLocus::mean(0.28, 0.36)?,
                frame: DiscreteLocus::new(
                    DiscreteAllele::new(BodyFrame::Balanced, dominant),
                    DiscreteAllele::new(BodyFrame::Sturdy, recessive),
                ),
            },
            brain: BrainChromosome {
                construction: BrainConstructionChromosome {
                    n2048_germline_branches: (class == BrainCapacityClass::N2048_ID).then_some(0),
                    maternal_distance_gain: 6.0,
                    paternal_distance_gain: 6.0,
                    ..BrainConstructionChromosome::default()
                },
                brain_class: DiscreteLocus::new(
                    DiscreteAllele::new(class, dominant),
                    DiscreteAllele::new(class, recessive),
                ),
                sensory_lobe_ratio: ContinuousLocus::mean(N2048_SENSORY_NEUTRAL_BAND.0, N2048_SENSORY_NEUTRAL_BAND.1)?,
                association_lobe_ratio: ContinuousLocus::mean(
                    N2048_ASSOCIATION_NEUTRAL_BAND.0,
                    N2048_ASSOCIATION_NEUTRAL_BAND.1,
                )?,
                working_memory_ratio: ContinuousLocus::mean(
                    N2048_WORKING_MEMORY_NEUTRAL_BAND.0,
                    N2048_WORKING_MEMORY_NEUTRAL_BAND.1,
                )?,
                connectivity_density: ContinuousLocus::mean(
                    N2048_CONNECTIVITY_NEUTRAL_BAND.0,
                    N2048_CONNECTIVITY_NEUTRAL_BAND.1,
                )?,
                plasticity: ContinuousLocus::mean(0.48, 0.56)?,
                receptor_sensitivity: ContinuousLocus::mean(
                    N2048_FOUNDER_RECEPTOR_SENSITIVITY_BAND.0,
                    N2048_FOUNDER_RECEPTOR_SENSITIVITY_BAND.1,
                )?,
                genetic_weight_variation: ContinuousLocus::mean(0.47, 0.53)?,
            },
            chemistry: ChemistryChromosome {
                graph: {
                    let reference = BiochemicalPhenotype::early_mammal_reference(EndocrineProfile::baseline(), 0.75)?;
                    BiochemicalGraphChromosome::new(reference.clone(), reference, AlleleSide::Maternal)?
                },
                stress_baseline: ContinuousLocus::mean(0.18, 0.24)?,
                reward_sensitivity: ContinuousLocus::mean(0.50, 0.58)?,
                bonding_sensitivity: ContinuousLocus::mean(0.46, 0.54)?,
                hormone_production: ContinuousLocus::mean(0.45, 0.52)?,
                hormone_decay: ContinuousLocus::mean(0.50, 0.57)?,
                hunger_threshold: ContinuousLocus::mean(0.38, 0.44)?,
                fatigue_threshold: ContinuousLocus::mean(0.66, 0.72)?,
                sleep_threshold: ContinuousLocus::mean(0.72, 0.80)?,
                reproductive_threshold: ContinuousLocus::mean(0.62, 0.69)?,
                brain_atp_efficiency: ContinuousLocus::mean(0.52, 0.60)?,
            },
            development: DevelopmentChromosome {
                maturation_rate: ContinuousLocus::mean(0.44, 0.52)?,
                puberty_onset: ContinuousLocus::mean(0.58, 0.64)?,
                sensor_activation: ContinuousLocus::mean(0.12, 0.18)?,
                lobe_activation: ContinuousLocus::mean(0.22, 0.28)?,
                biochemical_activation: ContinuousLocus::mean(0.08, 0.14)?,
                critical_period_open: ContinuousLocus::mean(0.08, 0.12)?,
                critical_period_close: ContinuousLocus::mean(0.66, 0.74)?,
                migration_checkpoint: ContinuousLocus::mean(0.82, 0.90)?,
            },
            reproduction: ReproductionChromosome {
                fertility: ContinuousLocus::mean(0.50, 0.58)?,
                crossover_probability: ContinuousLocus::mean(0.18, 0.24)?,
                max_crossover_segments: ContinuousLocus::mean(0.35, 0.45)?,
                mutation_rate: ContinuousLocus::mean(0.015, 0.025)?,
                discrete_mutation_rate: ContinuousLocus::mean(0.002, 0.006)?,
                max_mutation_delta: ContinuousLocus::mean(0.08, 0.12)?,
                parental_investment: ContinuousLocus::mean(0.48, 0.56)?,
                mate_preference: DiscreteLocus::new(
                    DiscreteAllele::new(MatePreference::Health, codominant),
                    DiscreteAllele::new(MatePreference::Novelty, recessive),
                ),
            },
            predisposition: PredispositionChromosome {
                starter_vocabulary: DiscreteLocus::new(
                    DiscreteAllele::new(StarterVocabularyProfile::Foraging, codominant),
                    DiscreteAllele::new(StarterVocabularyProfile::Social, codominant),
                ),
                reflex_strength: ContinuousLocus::mean(0.44, 0.52)?,
                food_attraction: ContinuousLocus::mean(0.54, 0.62)?,
                hazard_aversion: ContinuousLocus::mean(0.58, 0.66)?,
                social_attention: ContinuousLocus::mean(0.42, 0.50)?,
                novelty_bias: ContinuousLocus::mean(0.45, 0.53)?,
            },
        };
        genome.validate_contract()?;
        Ok(genome)
    }

    /// Anchored V2 or signed-motor V3 founders may carry different inherited
    /// weights within the same immutable policy/family and structural identity.
    /// A V1 dependency may be rebound only within its exact learned coordinates
    /// and hereditary weight payload.
    pub fn compatible_n2048_foundation_assets(&self, other: &Self) -> bool {
        if self.n2048_sensor_layout_seed != other.n2048_sensor_layout_seed {
            return false;
        }
        match (&self.n2048_foundation_candidate, &other.n2048_foundation_candidate) {
            (Some(a), Some(b))
                if a.uses_n2048_anchored_sensor_layout()
                    && b.uses_n2048_anchored_sensor_layout()
                    && a.manifest().foundation_id() == b.manifest().foundation_id()
                    && a.manifest().compatibility_family_id() == b.manifest().compatibility_family_id() =>
            {
                let x = a.manifest();
                let y = b.manifest();
                x.sensor_profile() == y.sensor_profile()
                    && x.layout_digest() == y.layout_digest()
                    && x.route_abi_digest() == y.route_abi_digest()
                    && x.address_map_digest() == y.address_map_digest()
                    && x.training_stage() == y.training_stage()
                    && a.weights().len() == b.weights().len()
            }
            (Some(a), Some(b)) if a.same_n2048_founder_coordinates(b) => true,
            (a, b) => a == b,
        }
    }
    pub fn reproduce(maternal: &Self, paternal: &Self, conception_seed: u64) -> Result<Self, ScaffoldContractError> {
        Self::reproduce_with_mutation(maternal, paternal, conception_seed, true)
    }

    /// The mutation switch applies to this conception only. Both parents still
    /// contribute gametes, including their heritable mutation-rate alleles.
    pub fn reproduce_with_mutation(
        maternal: &Self,
        paternal: &Self,
        conception_seed: u64,
        allow_mutation: bool,
    ) -> Result<Self, ScaffoldContractError> {
        maternal.validate_contract()?;
        paternal.validate_contract()?;
        if conception_seed == 0
            || !maternal.compatible_n2048_foundation_assets(paternal)
            || maternal.nano512_readout_candidate != paternal.nano512_readout_candidate
            || maternal.nano512_action_credit_candidate_v2 != paternal.nano512_action_credit_candidate_v2
            || maternal.foundation.compatibility_family_id != paternal.foundation.compatibility_family_id
            || maternal.foundation.brain_class_id != paternal.foundation.brain_class_id
            || maternal.expressed_brain_class()? != paternal.expressed_brain_class()?
        {
            return Err(ScaffoldContractError::IncompatibleGeneticClass);
        }
        let class = maternal.foundation.brain_class_id;
        if [
            maternal.brain.brain_class.maternal.value,
            maternal.brain.brain_class.paternal.value,
            paternal.brain.brain_class.maternal.value,
            paternal.brain.brain_class.paternal.value,
        ]
        .iter()
        .any(|candidate| *candidate != class)
        {
            return Err(ScaffoldContractError::IncompatibleGeneticClass);
        }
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
        // Reserve the same weight budget as before kin scent was journalled.
        let remaining_weight_records = SHARED_MUTATION_BUDGET
            .checked_sub(context.mutations.len())
            .ok_or(ScaffoldContractError::MutationOverflow)?;
        let id = GenomeId(nonzero_mix(mixed_seed ^ context.rng.next_u64() ^ 0xC41D_6E00_0000_0001));
        let lineage_id = if maternal.lineage_id == paternal.lineage_id {
            maternal.lineage_id
        } else {
            LineageId(nonzero_mix(maternal.lineage_id.0 ^ paternal.lineage_id.0.rotate_left(29) ^ conception_seed))
        };
        let mut genome = Self {
            schema_version: CREATURE_GENOME_SCHEMA_VERSION,
            id,
            parent_genome_ids: vec![maternal.id, paternal.id],
            lineage_id,
            conception_seed,
            foundation,
            nano512_readout_candidate: maternal.nano512_readout_candidate.clone(),
            nano512_action_credit_candidate_v2: maternal.nano512_action_credit_candidate_v2.clone(),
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
        if let Some(asset) =
            maternal.n2048_foundation_candidate.as_ref().filter(|a| a.uses_n2048_anchored_sensor_layout())
        {
            let profile = asset.manifest().sensor_profile();
            let compile_child = if asset.is_n2048_signed_motor_v3() {
                crate::PhenotypeCompiler::compile_n2048_signed_motor_v3_graph
            } else {
                crate::PhenotypeCompiler::compile_n2048_anchored_v2_graph
            };
            let compile_parent = |parent: &Self| -> Result<crate::BrainPhenotype, ScaffoldContractError> {
                let expressed = parent.express()?;
                let age = Tick::new(u64::from(expressed.development.maturation_duration_ticks));
                let development = expressed.development_state_at(age)?;
                let inherited =
                    parent.n2048_foundation_candidate.as_ref().ok_or(ScaffoldContractError::PhenotypeCompile)?;
                Ok(crate::PhenotypeCompiler::compile_n2048_experimental_foundation_candidate(
                    expressed.brain_genome,
                    development,
                    inherited.clone(),
                )?
                .0)
            };
            let left = compile_parent(maternal)?;
            let right = compile_parent(paternal)?;
            let expressed = genome.express()?;
            let age = Tick::new(u64::from(expressed.development.maturation_duration_ticks));
            let development = expressed.development_state_at(age)?;
            let (child, _) = compile_child(expressed.brain_genome, development, profile)?;
            let same_coordinates = |parent: &crate::BrainPhenotype| {
                parent.route_abi_digest() == child.route_abi_digest()
                    && parent.persistent_address_map().digest() == child.persistent_address_map().digest()
                    && parent.synapses().len() == child.synapses().len()
                    && parent.synapses().iter().zip(child.synapses()).all(|(a, b)| {
                        a.source() == b.source()
                            && a.target() == b.target()
                            && a.route_index() == b.route_index()
                            && a.kind() == b.kind()
                    })
            };
            if !same_coordinates(&left) || !same_coordinates(&right) {
                return Err(ScaffoldContractError::IncompatibleGeneticClass);
            }
            let paternal_asset =
                paternal.n2048_foundation_candidate.as_ref().ok_or(ScaffoldContractError::PhenotypeCompile)?;
            // Inherit one genetic value per verified matching coordinate. These
            // are founder-genome values, never learned lifetime or fast state.
            let mut inherited_weights: Vec<f32> = asset
                .weights()
                .iter()
                .zip(paternal_asset.weights())
                .map(|(a, b)| if a.to_bits() == b.to_bits() || context.rng.next_u64() & 1 == 0 { *a } else { *b })
                .collect();
            // Randomize the examination order: when the bounded provenance
            // budget is exhausted, every coordinate still has a fair chance.
            let mut mutation_order: Vec<usize> = (0..inherited_weights.len()).collect();
            let record_limit = genome.provenance.mutations.len() + remaining_weight_records;
            if context.settings.mutation_rate > 0.0 && remaining_weight_records > 0 {
                for i in (1..mutation_order.len()).rev() {
                    let bound = (i as u64) + 1;
                    let threshold = bound.wrapping_neg() % bound;
                    let pick = loop {
                        let r = context.rng.next_u64();
                        if r >= threshold {
                            break (r % bound) as usize;
                        }
                    };
                    mutation_order.swap(i, pick);
                }
            }
            for index in mutation_order {
                let before = inherited_weights[index];
                let mut after = before;
                if genome.provenance.mutations.len() < record_limit
                    && context.rng.next_unit() < context.settings.mutation_rate
                {
                    let signed = context.rng.next_unit().mul_add(2.0, -1.0);
                    after = before + signed * context.settings.max_mutation_delta;
                    validate_finite(after)?;
                    let synapse = &child.synapses()[index];
                    let projection = child
                        .projections()
                        .iter()
                        .find(|p| p.route_index() == synapse.route_index())
                        .ok_or(ScaffoldContractError::PhenotypeCompile)?;
                    after = match child.genetic_weight_sign_policy(synapse.kind(), projection.projection_type()) {
                        crate::GeneticWeightSignPolicy::StrictNegative => -after.abs().max(f32::MIN_POSITIVE),
                        crate::GeneticWeightSignPolicy::Nonnegative => after.abs(),
                        _ => after,
                    };
                    if before.to_bits() != after.to_bits() {
                        genome.provenance.mutations.push(MutationRecord::GeneticWeight {
                            index: u16::try_from(index).map_err(|_| ScaffoldContractError::MutationOverflow)?,
                            before,
                            after,
                        });
                    }
                }
                inherited_weights[index] = after;
            }
            // Mutation provenance participates in the child's compiled ABI.
            // Recompile after recording it, and never bind weights if those
            // records changed the structural coordinates.
            let expressed = genome.express()?;
            let age = Tick::new(u64::from(expressed.development.maturation_duration_ticks));
            let development = expressed.development_state_at(age)?;
            let (child_with_mutations, _) = compile_child(expressed.brain_genome, development, profile)?;
            if !same_coordinates(&child_with_mutations) {
                return Err(ScaffoldContractError::IncompatibleGeneticClass);
            }
            genome.n2048_foundation_candidate = Some(crate::FoundationWeightAsset::from_trained_weights(
                &child_with_mutations,
                inherited_weights,
                asset.manifest().training_stage(),
            )?);
            genome.validate_contract()?;
        }
        genome.bind_newborn_foundation()
    }

    /// Rebind a newly conceived or deliberately edited genome to its exact
    /// N2048 V1 weight coordinates. Never use to reinterpret a living brain.
    /// An incompatible layout, address map, codebook or weight is an error.
    pub fn bind_newborn_foundation(mut self) -> Result<Self, ScaffoldContractError> {
        self.validate_contract()?;
        if let Some(asset) = self
            .n2048_foundation_candidate
            .as_ref()
            .filter(|asset| asset.manifest().foundation_id() == crate::FoundationId::N2048_V1)
        {
            let newborn = self.express()?;
            let development = crate::DevelopmentState::new(self.id, Tick::ZERO, NormalizedScalar::new(1.0)?);
            let capacity = BrainCapacityClass::n2048();
            let profile = asset.manifest().sensor_profile();
            if crate::PhenotypeCompiler::compile_n2048_foundation_candidate(
                newborn.brain_genome.clone(),
                development.clone(),
                asset.clone(),
            )
            .is_err()
            {
                let baseline =
                    crate::PhenotypeCompiler::compile(&newborn.brain_genome, &capacity, &development, profile)?;
                let rebound = crate::FoundationWeightAsset::from_trained_weights(
                    &baseline,
                    asset.weights().to_vec(),
                    asset.manifest().training_stage(),
                )?;
                if !asset.same_n2048_founder_coordinates(&rebound) {
                    return Err(ScaffoldContractError::IncompatibleGeneticClass);
                }
                crate::PhenotypeCompiler::compile_n2048_foundation_candidate(
                    newborn.brain_genome,
                    development,
                    rebound.clone(),
                )?;
                self.n2048_foundation_candidate = Some(rebound);
                self.validate_contract()?;
            }
        }
        Ok(self)
    }

    pub fn express(&self) -> Result<CreaturePhenotype, ScaffoldContractError> {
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
    pub fn expressed_brain_class(&self) -> Result<BrainClassId, ScaffoldContractError> {
        self.brain.expressed_brain_class()
    }
}

impl CreaturePhenotype {
    /// Compare a stored phenotype without changing any saved coefficients.
    /// Replay compounded rounding only when the ordinary comparison fails.
    pub fn matches_genome(&self, genome: &CreatureGenome) -> Result<bool, ScaffoldContractError> {
        let expressed = genome.express()?;
        if !self.matches_outside_graph(&expressed) {
            return Ok(false);
        }
        let graph = &self.chemistry.biochemical;
        if graph.matches_expressed(&expressed.chemistry.biochemical) {
            return Ok(true);
        }
        let inherited = express_chemistry(&genome.chemistry)?.biochemical;
        graph.matches_rounded_products(&inherited, &expressed)
    }

    /// Compare two already expressed phenotypes with the ordinary four-ULP
    /// tolerance on libm results. Use `matches_genome` for portable saves.
    pub fn matches_expressed(&self, other: &Self) -> bool {
        self.matches_outside_graph(other) && self.chemistry.biochemical.matches_expressed(&other.chemistry.biochemical)
    }

    fn matches_outside_graph(&self, other: &Self) -> bool {
        fn f32_within_ulps(a: f32, b: f32, max_ulps: u32) -> bool {
            if a == b {
                return true;
            }
            if !a.is_finite() || !b.is_finite() || a.is_sign_negative() != b.is_sign_negative() {
                return false;
            }
            a.to_bits().abs_diff(b.to_bits()) <= max_ulps
        }
        const MAX_LIBM_ULPS: u32 = 4;
        let body_matches = self.body.frame == other.body.frame
            && self.body.size_scale == other.body.size_scale
            && self.body.metabolic_efficiency == other.body.metabolic_efficiency
            && f32_within_ulps(self.body.metabolic_turnover, other.body.metabolic_turnover, MAX_LIBM_ULPS)
            && self.body.sensory_acuity == other.body.sensory_acuity
            && self.body.movement_efficiency == other.body.movement_efficiency
            && self.body.lifespan_scale == other.body.lifespan_scale
            && self.body.injury_resistance == other.body.injury_resistance
            && self.body.temperature_tolerance == other.body.temperature_tolerance
            && self.body.appearance_hue == other.body.appearance_hue;
        let chemistry_matches = self.chemistry.endocrine == other.chemistry.endocrine
            && self.chemistry.stress_baseline == other.chemistry.stress_baseline
            && self.chemistry.reward_sensitivity == other.chemistry.reward_sensitivity
            && self.chemistry.bonding_sensitivity == other.chemistry.bonding_sensitivity
            && self.chemistry.hormone_production == other.chemistry.hormone_production
            && self.chemistry.hormone_decay == other.chemistry.hormone_decay
            && self.chemistry.hunger_threshold == other.chemistry.hunger_threshold
            && self.chemistry.fatigue_threshold == other.chemistry.fatigue_threshold
            && self.chemistry.sleep_threshold == other.chemistry.sleep_threshold
            && self.chemistry.reproductive_threshold == other.chemistry.reproductive_threshold
            && self.chemistry.brain_atp_efficiency == other.chemistry.brain_atp_efficiency;
        self.source_genome_id == other.source_genome_id
            && self.lineage_id == other.lineage_id
            && self.foundation == other.foundation
            && self.genetic_provenance == other.genetic_provenance
            && self.brain_genome == other.brain_genome
            && body_matches
            && chemistry_matches
            && self.development == other.development
            && self.reproduction == other.reproduction
            && self.predisposition == other.predisposition
            && self.kin_scent == other.kin_scent
    }
    pub fn development_state_at(&self, age: Tick) -> Result<DevelopmentState, ScaffoldContractError> {
        let duration = u64::from(self.development.maturation_duration_ticks);
        let maturation = (age.raw() as f64 / duration as f64).clamp(0.0, 1.0) as f32;
        let mut enabled_lobes = vec![
            LobeKind::PerceptualIntegration,
            LobeKind::InteroceptiveMotivational,
            LobeKind::TemporalPredictive,
            LobeKind::ActionPlanning,
            LobeKind::FlexibleReserve,
        ];
        if maturation >= self.development.lobe_activation_maturation.raw() {
            enabled_lobes = LobeKind::CORE.to_vec();
        }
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
            .filter(|gene| gene.enabled && f32::from(gene.enabled_at_maturation) <= maturation * 100.0)
            .map(|gene| gene.kind)
            .collect();
        let open_critical_periods = (age >= self.development.critical_period.opens_at
            && age <= self.development.critical_period.closes_at)
            .then_some(self.development.critical_period)
            .into_iter()
            .collect();
        let state = DevelopmentState {
            genome_id: self.brain_genome.id,
            age_ticks: age,
            maturation: normalized(maturation)?,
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

fn express_body(body: &BodyChromosome) -> Result<BodyPhenotype, ScaffoldContractError> {
    let frame = body.frame.expressed();
    let bulk = match frame {
        DiscreteExpression::Single(value) => value.bulk(),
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

fn express_chemistry(chemistry: &ChemistryChromosome) -> Result<ChemistryPhenotype, ScaffoldContractError> {
    let stress_baseline = chemistry.stress_baseline.expressed()?;
    let reward_sensitivity = chemistry.reward_sensitivity.expressed()?;
    let bonding_sensitivity = chemistry.bonding_sensitivity.expressed()?;
    let hormone_production = chemistry.hormone_production.expressed()?;
    let hormone_decay = chemistry.hormone_decay.expressed()?;
    let hunger_threshold = chemistry.hunger_threshold.expressed()?;
    let fatigue_threshold = chemistry.fatigue_threshold.expressed()?;
    let sleep_threshold = chemistry.sleep_threshold.expressed()?;
    let reproductive_threshold = chemistry.reproductive_threshold.expressed()?;
    let brain_atp_efficiency = chemistry.brain_atp_efficiency.expressed()?;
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
    let preferred = chemistry.graph.expressed();
    let other = match chemistry.graph.expressed_homolog {
        AlleleSide::Maternal => &chemistry.graph.paternal,
        AlleleSide::Paternal => &chemistry.graph.maternal,
    };
    let biochemical = preferred.map_homologous_parameters(other, |a, b, _, _, _| Ok((a + b) * 0.5))?;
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

fn express_development(development: &DevelopmentChromosome) -> Result<DevelopmentPhenotype, ScaffoldContractError> {
    let maturation_rate = development.maturation_rate.expressed()?;
    let maturation_duration_ticks = (2_400.0 - 1_200.0 * maturation_rate).round() as u32;
    let puberty_fraction = development.puberty_onset.expressed()?;
    let juvenile_tick = maturation_duration_ticks / 3;
    let puberty_tick = ((maturation_duration_ticks as f32 * puberty_fraction).round() as u32)
        .clamp(juvenile_tick + 1, maturation_duration_ticks - 1);
    let opens_at = ((maturation_duration_ticks as f32 * development.critical_period_open.expressed()?).round() as u64)
        .min(u64::from(maturation_duration_ticks) - 2);
    let closes_at = ((maturation_duration_ticks as f32 * development.critical_period_close.expressed()?).round()
        as u64)
        .clamp(opens_at + 1, u64::from(maturation_duration_ticks));
    let critical_period = CriticalPeriod {
        lobe: LobeKind::TemporalPredictive,
        opens_at: Tick(opens_at),
        closes_at: Tick(closes_at),
        plasticity_bias: normalized(0.55 + 0.40 * maturation_rate)?,
    };
    critical_period.validate_contract()?;
    Ok(DevelopmentPhenotype {
        maturation_duration_ticks,
        puberty_tick: Tick(u64::from(puberty_tick)),
        sensor_activation_maturation: normalized(development.sensor_activation.expressed()?)?,
        lobe_activation_maturation: normalized(development.lobe_activation.expressed()?)?,
        biochemical_activation_maturation: normalized(development.biochemical_activation.expressed()?)?,
        critical_period,
        migration_checkpoint: normalized(development.migration_checkpoint.expressed()?)?,
    })
}

fn express_reproduction(reproduction: &ReproductionChromosome) -> Result<ReproductionPhenotype, ScaffoldContractError> {
    let segment_gene = reproduction.max_crossover_segments.expressed()?;
    Ok(ReproductionPhenotype {
        fertility: reproduction.fertility.expressed()?,
        crossover_probability: reproduction.crossover_probability.expressed()?,
        max_crossover_segments: (1 + (segment_gene * f32::from(MAX_CROSSOVER_SEGMENTS - 1)).round() as u8)
            .clamp(1, MAX_CROSSOVER_SEGMENTS),
        mutation_rate: reproduction.mutation_rate.expressed()?,
        discrete_mutation_rate: reproduction.discrete_mutation_rate.expressed()?,
        max_mutation_delta: reproduction.max_mutation_delta.expressed()?,
        parental_investment: reproduction.parental_investment.expressed()?,
        mate_preference: reproduction.mate_preference.expressed(),
    })
}

fn express_predisposition(
    predisposition: &PredispositionChromosome,
) -> Result<PredispositionPhenotype, ScaffoldContractError> {
    let starter_vocabulary = predisposition.starter_vocabulary.expressed();
    let mut starter_tokens = Vec::new();
    match starter_vocabulary {
        DiscreteExpression::Single(profile) => append_starter_tokens(&mut starter_tokens, profile)?,
        DiscreteExpression::Codominant(left, right) => {
            append_starter_tokens(&mut starter_tokens, left)?;
            append_starter_tokens(&mut starter_tokens, right)?;
        }
    }
    starter_tokens.sort_unstable();
    starter_tokens.dedup();
    Ok(PredispositionPhenotype {
        starter_vocabulary,
        starter_tokens,
        reflex_strength: predisposition.reflex_strength.expressed()?,
        food_attraction: predisposition.food_attraction.expressed()?,
        hazard_aversion: predisposition.hazard_aversion.expressed()?,
        social_attention: predisposition.social_attention.expressed()?,
        novelty_bias: predisposition.novelty_bias.expressed()?,
    })
}

impl BrainChromosome {
    /// The same diploid expression and template fitting used at birth. This
    /// does not construct synapses or touch the trained weight bank.
    fn expressed_architecture(
        &self,
        seed: u64,
        class: BrainClassId,
        allocation: &mut crate::NeuralAllocationV1,
    ) -> Result<crate::genome::CognitiveArchitectureGenomeParameters, ScaffoldContractError> {
        let construction = &self.construction;
        let (layout, other) = if seed & 1 == 0 {
            (&construction.maternal_architecture, &construction.paternal_architecture)
        } else {
            (&construction.paternal_architecture, &construction.maternal_architecture)
        };
        let architecture = layout.map_inherited_parameters(other, class, |_, a, b, _, _| Ok((a + b) * 0.5))?;
        match construction.n2048_germline_branches {
            Some(required) => architecture.fit_n2048_germline(
                required,
                construction.inherited_wiring.as_ref().map_or(0, |w| w.vnext_sparse_edges.len()),
                allocation,
            ),
            None => Ok(architecture),
        }
    }

    fn expressed_learning(&self, seed: u64) -> Result<crate::PlasticityGenomeParameters, ScaffoldContractError> {
        let left = &self.construction.maternal_learning;
        let right = &self.construction.paternal_learning;
        let learning = left.map_inherited_parameters(right, |_, a, b, _, _| Ok((a + b) * 0.5))?;
        Ok(learning.with_inherited_decoder_policies_from(if seed & 1 == 0 { left } else { right }))
    }
}

fn express_brain_genome(
    source: &CreatureGenome,
    body: &BodyPhenotype,
    chemistry: &ChemistryPhenotype,
    development: &DevelopmentPhenotype,
    reproduction: &ReproductionPhenotype,
) -> Result<BrainGenome, ScaffoldContractError> {
    let brain_class_id = source.expressed_brain_class()?;
    let mut genome = BrainGenome::scaffold(source.conception_seed, brain_class_id);
    if let Some(seed) = source.n2048_sensor_layout_seed {
        genome.seeds.sensor_layout_seed = seed;
    }
    let construction = &source.brain.construction;
    genome.neural_allocation = source.brain.neural_allocation()?;
    genome.inherited_wiring = construction.inherited_wiring.clone();
    genome.procedural_distance_gain = (construction.maternal_distance_gain + construction.paternal_distance_gain) * 0.5;
    let architecture =
        source.brain.expressed_architecture(source.conception_seed, brain_class_id, &mut genome.neural_allocation)?;
    // Sleep maturation and the biological sleep-pressure setpoint are distinct.
    let sleep_threshold = (architecture.sleep_trigger_threshold()
        + (chemistry.sleep_threshold - ContinuousLocus::midpoint_value(0.72, 0.80)))
    .clamp(0.0, 1.0);
    genome = genome.with_cognitive_architecture(architecture.with_sleep_trigger(sleep_threshold)?)?;
    genome = genome.with_plasticity_parameters(source.brain.expressed_learning(source.conception_seed)?)?;
    if let Some(candidate) = &source.nano512_action_credit_candidate_v2 {
        let parameters =
            genome.plasticity_parameters().with_action_candidate_credit_profile(candidate.action_profile())?;
        genome = genome.with_plasticity_parameters(parameters)?;
    }
    genome.id = source.id;
    genome.innate_priority = InnatePriorityGenes {
        reflex_strength: source.predisposition.reflex_strength.expressed()?,
        // Explicit N2048 founders bind their inherited action-decoder ABI.
        // Their compact prior is expressed by the ordinary hunger receptors.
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
    let sensory_ratio = source.brain.sensory_lobe_ratio.expressed()?;
    let association_ratio = source.brain.association_lobe_ratio.expressed()?;
    let working_memory_ratio = source.brain.working_memory_ratio.expressed()?;
    if brain_class_id != BrainCapacityClass::N2048_ID {
        genome.lobe_ratios = LobeRatioPlan::InlineOverrides(vec![
            LobeRatioOverride { lobe: LobeKind::PerceptualIntegration, ratio: normalized(sensory_ratio)? },
            LobeRatioOverride { lobe: LobeKind::TemporalPredictive, ratio: normalized(association_ratio)? },
            LobeRatioOverride { lobe: LobeKind::WorkingContextExecutive, ratio: normalized(working_memory_ratio)? },
        ]);
    }
    let connectivity = source.brain.connectivity_density.expressed()?;
    if brain_class_id != BrainCapacityClass::N2048_ID {
        let density_scale = 0.5 + connectivity;
        for row in &mut genome.sparse_density_priors {
            row.density = normalized((row.density.raw() * density_scale).clamp(0.001, 1.0))?;
        }
    }
    let plasticity = source.brain.plasticity.expressed()?;
    genome.alpha_mask.default_alpha = normalized(0.05 + 0.40 * plasticity)?;
    genome.plasticity_mask.oja_enabled = plasticity > 0.0;
    genome.plasticity_mask.hebbian_enabled = plasticity >= HEBBIAN_PLASTICITY_THRESHOLD;
    genome.plasticity_mask.projection_masks = genome
        .macro_connectome_masks
        .iter()
        .filter(|mask| mask.enabled)
        .map(|mask| ProjectionPlasticityMask {
            projection: mask.projection,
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
                // The body determines general sensory gain. High neural sensitivity
                // alone can expose all internal signals, even with poor vision.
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
    genome.motor_affordances = vec![
        MotorAffordanceGene {
            kind: MotorAffordanceKind::Move,
            enabled: true,
            motor_lobe_units: 8,
            enabled_at_maturation: 0,
        },
        MotorAffordanceGene {
            kind: MotorAffordanceKind::Rest,
            enabled: true,
            motor_lobe_units: 4,
            enabled_at_maturation: 0,
        },
        MotorAffordanceGene {
            kind: MotorAffordanceKind::Interact,
            enabled: true,
            motor_lobe_units: 4,
            enabled_at_maturation: lobe_gate,
        },
        MotorAffordanceGene {
            kind: MotorAffordanceKind::Vocalize,
            enabled: true,
            motor_lobe_units: 2,
            enabled_at_maturation: sensor_gate,
        },
        MotorAffordanceGene {
            kind: MotorAffordanceKind::Reproduce,
            enabled: true,
            motor_lobe_units: 2,
            enabled_at_maturation: puberty_gate,
        },
    ];
    let point = reproduction.mutation_rate;
    genome.mutation_rates = MutationRates {
        point: normalized(point)?,
        structural: normalized(point * 0.20)?,
        lobe_ratio: normalized(point * 0.75)?,
        density: normalized(point)?,
        alpha: normalized(point)?,
        endocrine: normalized(point * 0.50)?,
        developmental_schedule: normalized(point * 0.35)?,
    };
    genome.crossover = CrossoverPolicy {
        enabled: reproduction.crossover_probability > 0.0,
        max_segments: reproduction.max_crossover_segments,
        parent_mix_bias: normalized(reproduction.crossover_probability)?,
    };
    genome.developmental_schedule =
        expressed_schedule(brain_class_id, development, ContinuousLocus::midpoint_value(0.72, 0.80))?;
    genome.inheritance = InheritancePolicy::default();
    let weight_bias_bits = u64::from(source.brain.genetic_weight_variation.expressed()?.to_bits());
    let genetic_prior_seed = nonzero_mix(genome.seeds.genetic_prior_seed ^ weight_bias_bits);
    genome.seeds.genetic_prior_seed = genetic_prior_seed;
    genome.genetic_prior_seed = genetic_prior_seed;
    genome.validate_contract()?;
    Ok(genome)
}

fn expressed_schedule(
    brain_class_id: BrainClassId,
    development: &DevelopmentPhenotype,
    sleep_threshold: f32,
) -> Result<DevelopmentalSchedule, ScaffoldContractError> {
    let adult_tick = u64::from(development.maturation_duration_ticks);
    let juvenile_tick = adult_tick / 3;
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
                begins_at: Tick(juvenile_tick),
                maturation: NormalizedScalar(1.0 / 3.0),
                target_brain_class_id: None,
            },
            DevelopmentalMilestone {
                stage: DevelopmentStage::Adolescent,
                begins_at: development.puberty_tick,
                maturation: normalized(development.puberty_tick.raw() as f32 / adult_tick as f32)?,
                target_brain_class_id: None,
            },
            DevelopmentalMilestone {
                stage: DevelopmentStage::Adult,
                begins_at: Tick(adult_tick),
                maturation: NormalizedScalar(1.0),
                target_brain_class_id: None,
            },
        ],
        critical_periods: vec![development.critical_period],
        consolidation_cadence_ticks: (development.maturation_duration_ticks / 2).max(1),
        sleep_pressure_maturation_gate: normalized(sleep_threshold)?,
    };
    schedule.validate_contract()?;
    Ok(schedule)
}

fn append_starter_tokens(
    output: &mut Vec<LanguageTokenId>,
    profile: StarterVocabularyProfile,
) -> Result<(), ScaffoldContractError> {
    let raw_tokens: &[u16] = match profile {
        StarterVocabularyProfile::Minimal => &[1, 2],
        StarterVocabularyProfile::Foraging => &[1, 2, 3, 4],
        StarterVocabularyProfile::Social => &[1, 2, 5, 6],
    };
    for raw in raw_tokens {
        output.push(LanguageTokenId::new(*raw)?);
    }
    Ok(())
}

const INTERNAL_CHANNELS: usize = crate::DriveSnapshot::CHANNEL_COUNT + EndocrineSnapshot::CHANNEL_COUNT;

fn interoceptive_minimum(sensitivity: f32) -> u16 {
    // The original sixteen trained addresses remain in place at every dose.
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

impl CreatureGenome {
    /// Recover the shared gain of a six-channel birth from an expressed-only
    /// handoff. Each rounded count specifies an interval of possible gains.
    /// A custom encoder or five-channel scaffold has no such inverse.
    pub fn inherit_receptor_counts(&mut self, layout: &SensorLayoutGene) -> Result<(), ScaffoldContractError> {
        let channels = &layout.channels;
        if channels.len() != BIRTH_RECEPTORS.len()
            || !channels.iter().zip(BIRTH_RECEPTORS).all(|(c, (kind, _))| c.kind == kind)
        {
            return Ok(());
        }
        let acuity = self.body.sensory_acuity.expressed()?;
        let sensitivity = self.brain.receptor_sensitivity.expressed()?;
        let mut low = 0.5_f32;
        let mut high = 1.5_f32;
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
        for (c, (_, base)) in channels.iter().zip(BIRTH_RECEPTORS).skip(1) {
            let n = f32::from(c.receptor_count);
            low = low.max((n - 0.5) / f32::from(base));
            high = high.min((n + 0.5) / f32::from(base));
        }
        // Either the shared gain or neural sensitivity supplied the observed
        // internal count. Intersect both possibilities with the body limits
        // and verify the result by forward expression before changing DNA.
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
            let lo = min_s.max(sum - 1.);
            let hi = top_s.min(sum);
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
        let (a, s) = answer.ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if a != acuity {
            self.body.sensory_acuity = ContinuousLocus::mean(a, a)?;
        }
        self.brain.receptor_sensitivity = ContinuousLocus::mean(s, s)?;
        Ok(())
    }
}

fn scaled_receptor_count(base: u16, acuity: f32, receptor_sensitivity: f32) -> u16 {
    let gain = 0.5 + (acuity + receptor_sensitivity) * 0.5;
    (f32::from(base) * gain).round().clamp(1.0, 256.0) as u16
}

fn normalized(value: f32) -> Result<NormalizedScalar, ScaffoldContractError> {
    NormalizedScalar::new(value)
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
    fn from_parents(maternal: &CreatureGenome, paternal: &CreatureGenome) -> Result<Self, ScaffoldContractError> {
        let crossover_probability = average_expressed(
            maternal.reproduction.crossover_probability,
            paternal.reproduction.crossover_probability,
        )?;
        let segment_gene = average_expressed(
            maternal.reproduction.max_crossover_segments,
            paternal.reproduction.max_crossover_segments,
        )?;
        let max_segments = 1 + (segment_gene * f32::from(MAX_CROSSOVER_SEGMENTS - 1)).round() as u8;
        let settings = Self {
            crossover_probability,
            max_segments: max_segments.clamp(1, MAX_CROSSOVER_SEGMENTS),
            mutation_rate: average_expressed(maternal.reproduction.mutation_rate, paternal.reproduction.mutation_rate)?,
            discrete_mutation_rate: average_expressed(
                maternal.reproduction.discrete_mutation_rate,
                paternal.reproduction.discrete_mutation_rate,
            )?,
            max_mutation_delta: average_expressed(
                maternal.reproduction.max_mutation_delta,
                paternal.reproduction.max_mutation_delta,
            )?,
        };
        if settings.max_mutation_delta > MAX_MUTATION_DELTA {
            return Err(ScaffoldContractError::MutationOverflow);
        }
        Ok(settings)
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
        (
            GameteSelector::new(self.rng.next_bool(), self.settings.crossover_probability, self.settings.max_segments),
            GameteSelector::new(self.rng.next_bool(), self.settings.crossover_probability, self.settings.max_segments),
        )
    }
    fn finish_chromosome(&mut self, chromosome: ChromosomeKind, maternal: GameteSelector, paternal: GameteSelector) {
        self.recombination.push(ChromosomeRecombinationRecord {
            chromosome,
            maternal_segments: maternal.segments,
            paternal_segments: paternal.segments,
        });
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
        let mantissa = (self.next_u64() >> 40) as u32;
        mantissa as f32 / (1_u32 << 24) as f32
    }
    fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
    fn choose_index(&mut self, len: usize) -> usize {
        (self.next_u64() % len as u64) as usize
    }
}

fn choose_child_foundation(
    maternal: &CreatureGenome,
    paternal: &CreatureGenome,
    rng: &mut SeededRng,
) -> FoundationGeneticIdentity {
    if maternal.foundation == paternal.foundation {
        maternal.foundation
    } else if maternal.foundation.version != paternal.foundation.version {
        if maternal.foundation.version > paternal.foundation.version {
            maternal.foundation
        } else {
            paternal.foundation
        }
    } else if rng.next_bool() {
        maternal.foundation
    } else {
        paternal.foundation
    }
}

fn average_expressed(maternal: ContinuousLocus, paternal: ContinuousLocus) -> Result<f32, ScaffoldContractError> {
    Ok((maternal.expressed()? + paternal.expressed()?) * 0.5)
}

// Explicit parental loci and selectors keep allele origin unambiguous in provenance.
#[allow(clippy::too_many_arguments)]
fn child_continuous(
    maternal_locus: &ContinuousLocus,
    paternal_locus: &ContinuousLocus,
    maternal_selector: &mut GameteSelector,
    paternal_selector: &mut GameteSelector,
    context: &mut ReproductionContext,
    chromosome: ChromosomeKind,
    locus_index: u16,
    mutation_upper_override: Option<f32>,
) -> Result<ContinuousLocus, ScaffoldContractError> {
    maternal_locus.validate_contract()?;
    paternal_locus.validate_contract()?;
    if maternal_locus.lower.to_bits() != paternal_locus.lower.to_bits()
        || maternal_locus.upper.to_bits() != paternal_locus.upper.to_bits()
    {
        return Err(ScaffoldContractError::InvalidGeneticBounds);
    }
    let mut maternal = maternal_selector.select_continuous(maternal_locus, &mut context.rng);
    let mut paternal = paternal_selector.select_continuous(paternal_locus, &mut context.rng);
    let mutation_upper = mutation_upper_override.unwrap_or(maternal_locus.upper).min(maternal_locus.upper);
    mutate_continuous_value(
        &mut maternal,
        (maternal_locus.lower, mutation_upper),
        None,
        chromosome,
        locus_index,
        AlleleSide::Maternal,
        context,
    )?;
    mutate_continuous_value(
        &mut paternal,
        (paternal_locus.lower, mutation_upper),
        None,
        chromosome,
        locus_index,
        AlleleSide::Paternal,
        context,
    )?;
    ContinuousLocus::with_bounds(
        maternal,
        paternal,
        maternal_locus.lower,
        maternal_locus.upper,
        (maternal_locus.maternal_weight + paternal_locus.maternal_weight) * 0.5,
    )
}

/// Only spontaneous Standard2048 brain changes use these limits. In particular
/// the allowed values for construction, inheritance and saved genomes stay wider.
enum MutationLimit {
    Floor(f32),
    Ceiling(f32),
    Range(f32, f32),
}

impl ReproductionContext {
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

impl MutationLimit {
    fn apply(self, before: f32, proposal: f32, lower: f32, upper: f32) -> Result<f32, ScaffoldContractError> {
        validate_finite(proposal)?;
        // A legacy value outside the new interval can move back toward it
        // gradually. Reject further damage without forcing a jump on birth.
        let (lo, hi) = match self {
            Self::Floor(min) => (min.min(before), upper),
            Self::Ceiling(max) => (lower, max.max(before)),
            Self::Range(min, max) => (min.min(before), max.max(before)),
        };
        // Clamp at a protected side before reflection can reverse the step.
        // Keep reflection at ordinary construction boundaries on the other side.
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
    context: &mut ReproductionContext,
) -> Result<(), ScaffoldContractError> {
    if context.mutations.len() >= SHARED_MUTATION_BUDGET || context.rng.next_unit() >= context.settings.mutation_rate {
        return Ok(());
    }
    let before = *value;
    let signed = context.rng.next_unit().mul_add(2.0, -1.0);
    // A 0.10 absolute step overwhelms a 0.001 learning rate. Let a low
    // or dormant rate recover gradually, using the same random draw.
    let learning_rate = context.brain_class == BrainCapacityClass::N2048_ID
        && chromosome == ChromosomeKind::Brain
        && matches!(locus_index, 73 | 77..=80 | 82..=83);
    let scale = if learning_rate {
        before.abs().max(0.001)
    } else {
        zero_flow.map_or(1.0, |origin| (before - origin).abs().max(1e-5))
    };
    let candidate = before + signed * context.settings.max_mutation_delta * scale;
    validate_finite(candidate)?;
    let after = if let Some(limit) = context.mutation_limit(chromosome, locus_index) {
        limit.apply(before, candidate, lower, upper)?
    } else if (learning_rate || zero_flow.is_some()) && (lower..=upper).contains(&candidate) {
        candidate
    } else {
        reflect_into_bounds(candidate, lower, upper)?
    };
    *value = after;
    if before.to_bits() != after.to_bits() {
        context.mutations.push(MutationRecord::Continuous {
            chromosome,
            locus_index,
            allele,
            before,
            after,
            lower,
            upper,
        });
    }
    Ok(())
}

fn reflect_into_bounds(value: f32, lower: f32, upper: f32) -> Result<f32, ScaffoldContractError> {
    for candidate in [value, lower, upper] {
        validate_finite(candidate)?;
    }
    let width = upper - lower;
    if width <= 0.0 {
        return Err(ScaffoldContractError::InvalidGeneticBounds);
    }
    let period = width * 2.0;
    let offset = (value - lower).rem_euclid(period);
    Ok(if offset <= width { lower + offset } else { upper - (offset - width) })
}

trait DiscreteDomain: Copy + PartialEq {
    fn values() -> &'static [Self];
    fn code(self) -> u16;
    fn mutation_dominance(self) -> AlleleDominance;
}

impl DiscreteDomain for BodyFrame {
    fn mutation_dominance(self) -> AlleleDominance {
        match self {
            Self::Balanced => AlleleDominance::Dominant,
            _ => AlleleDominance::Recessive,
        }
    }
    fn values() -> &'static [Self] {
        &[Self::Light, Self::Balanced, Self::Sturdy]
    }
    fn code(self) -> u16 {
        match self {
            Self::Light => 0,
            Self::Balanced => 1,
            Self::Sturdy => 2,
        }
    }
}

impl DiscreteDomain for MatePreference {
    fn mutation_dominance(self) -> AlleleDominance {
        match self {
            Self::Health => AlleleDominance::Codominant,
            Self::Similarity => AlleleDominance::Dominant,
            Self::Novelty => AlleleDominance::Recessive,
        }
    }
    fn values() -> &'static [Self] {
        &[Self::Novelty, Self::Similarity, Self::Health]
    }
    fn code(self) -> u16 {
        match self {
            Self::Novelty => 0,
            Self::Similarity => 1,
            Self::Health => 2,
        }
    }
}

impl DiscreteDomain for StarterVocabularyProfile {
    fn mutation_dominance(self) -> AlleleDominance {
        match self {
            Self::Minimal => AlleleDominance::Recessive,
            _ => AlleleDominance::Codominant,
        }
    }
    fn values() -> &'static [Self] {
        &[Self::Minimal, Self::Foraging, Self::Social]
    }
    fn code(self) -> u16 {
        match self {
            Self::Minimal => 0,
            Self::Foraging => 1,
            Self::Social => 2,
        }
    }
}

fn child_discrete<T: DiscreteDomain + 'static>(
    maternal_locus: &DiscreteLocus<T>,
    paternal_locus: &DiscreteLocus<T>,
    maternal_selector: &mut GameteSelector,
    paternal_selector: &mut GameteSelector,
    context: &mut ReproductionContext,
    chromosome: ChromosomeKind,
    locus_index: u16,
) -> DiscreteLocus<T> {
    let mut maternal = maternal_selector.select_discrete(maternal_locus, &mut context.rng);
    let mut paternal = paternal_selector.select_discrete(paternal_locus, &mut context.rng);
    mutate_discrete_allele(&mut maternal, chromosome, locus_index, AlleleSide::Maternal, context);
    mutate_discrete_allele(&mut paternal, chromosome, locus_index, AlleleSide::Paternal, context);
    DiscreteLocus::new(maternal, paternal)
}

fn child_discrete_unmutated<T: Copy>(
    maternal_locus: &DiscreteLocus<T>,
    paternal_locus: &DiscreteLocus<T>,
    maternal_selector: &mut GameteSelector,
    paternal_selector: &mut GameteSelector,
    rng: &mut SeededRng,
) -> DiscreteLocus<T> {
    DiscreteLocus::new(
        maternal_selector.select_discrete(maternal_locus, rng),
        paternal_selector.select_discrete(paternal_locus, rng),
    )
}

fn mutate_discrete_allele<T: DiscreteDomain + 'static>(
    allele: &mut DiscreteAllele<T>,
    chromosome: ChromosomeKind,
    locus_index: u16,
    allele_side: AlleleSide,
    context: &mut ReproductionContext,
) {
    let values = T::values();
    if context.mutations.len() >= SHARED_MUTATION_BUDGET
        || values.len() < 2
        || context.rng.next_unit() >= context.settings.discrete_mutation_rate
    {
        return;
    }
    let before = allele.value;
    let current =
        values.iter().position(|value| *value == before).expect("discrete allele must belong to its declared domain");
    let offset = 1 + context.rng.choose_index(values.len() - 1);
    allele.value = values[(current + offset) % values.len()];
    allele.dominance = allele.value.mutation_dominance();
    context.mutations.push(MutationRecord::Discrete {
        chromosome,
        locus_index,
        allele: allele_side,
        before: before.code(),
        after: allele.value.code(),
    });
}

fn recombine_body(
    maternal: &BodyChromosome,
    paternal: &BodyChromosome,
    context: &mut ReproductionContext,
) -> Result<BodyChromosome, ScaffoldContractError> {
    let (mut maternal_selector, mut paternal_selector) = context.selectors();
    let chromosome = ChromosomeKind::Body;
    let result = BodyChromosome {
        size: child_continuous(
            &maternal.size,
            &paternal.size,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            0,
            None,
        )?,
        metabolic_efficiency: child_continuous(
            &maternal.metabolic_efficiency,
            &paternal.metabolic_efficiency,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            1,
            None,
        )?,
        sensory_acuity: child_continuous(
            &maternal.sensory_acuity,
            &paternal.sensory_acuity,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            2,
            None,
        )?,
        movement_efficiency: child_continuous(
            &maternal.movement_efficiency,
            &paternal.movement_efficiency,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            3,
            None,
        )?,
        lifespan: child_continuous(
            &maternal.lifespan,
            &paternal.lifespan,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            4,
            None,
        )?,
        injury_resistance: child_continuous(
            &maternal.injury_resistance,
            &paternal.injury_resistance,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            5,
            None,
        )?,
        temperature_tolerance: child_continuous(
            &maternal.temperature_tolerance,
            &paternal.temperature_tolerance,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            6,
            None,
        )?,
        appearance_hue: child_continuous(
            &maternal.appearance_hue,
            &paternal.appearance_hue,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            7,
            None,
        )?,
        frame: child_discrete(
            &maternal.frame,
            &paternal.frame,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            8,
        ),
        // Default zero alleles participate in mutation like every other locus.
        metabolic_turnover_log2: child_continuous(
            &maternal.metabolic_turnover_log2,
            &paternal.metabolic_turnover_log2,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            9,
            None,
        )?,
    };
    context.finish_chromosome(chromosome, maternal_selector, paternal_selector);
    Ok(result)
}

fn recombine_brain(
    maternal: &BrainChromosome,
    paternal: &BrainChromosome,
    context: &mut ReproductionContext,
) -> Result<BrainChromosome, ScaffoldContractError> {
    let (mut maternal_selector, mut paternal_selector) = context.selectors();
    let chromosome = ChromosomeKind::Brain;
    let brain_class = child_discrete_unmutated(
        &maternal.brain_class,
        &paternal.brain_class,
        &mut maternal_selector,
        &mut paternal_selector,
        &mut context.rng,
    );
    let class = maternal.expressed_brain_class()?;
    let (maternal_architecture, maternal_learning, maternal_distance_gain) =
        construction_gamete(&maternal.construction, &mut maternal_selector, context, AlleleSide::Maternal, class)?;
    let (paternal_architecture, paternal_learning, paternal_distance_gain) =
        construction_gamete(&paternal.construction, &mut paternal_selector, context, AlleleSide::Paternal, class)?;
    let episodic_capacity_log2 =
        match (maternal.construction.episodic_capacity_log2, paternal.construction.episodic_capacity_log2) {
            (None, None) => None,
            (left, right) => {
                let legacy = BrainConstructionChromosome::memory_locus(256)?;
                Some(child_continuous(
                    &left.unwrap_or(legacy),
                    &right.unwrap_or(legacy),
                    &mut maternal_selector,
                    &mut paternal_selector,
                    context,
                    chromosome,
                    99,
                    None,
                )?)
            }
        };
    // Addressed wiring segregates as one linked unit. Select without
    // consuming a draw from any of the remaining chromosome streams.
    let (left, right) = if maternal_selector.select_maternal_homolog {
        (&maternal.construction, &paternal.construction)
    } else {
        (&paternal.construction, &maternal.construction)
    };
    let inherited_wiring = left.inherited_wiring.as_ref().or(right.inherited_wiring.as_ref()).cloned();
    let n2048_germline_branches = match &inherited_wiring {
        Some(w) => Some(w.dendritic_branches.branches().len() as u16),
        None => left
            .n2048_germline_branches
            .max(right.n2048_germline_branches)
            .or_else(|| (class == BrainCapacityClass::N2048_ID).then_some(0)),
    };
    let result = BrainChromosome {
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
        sensory_lobe_ratio: child_continuous(
            &maternal.sensory_lobe_ratio,
            &paternal.sensory_lobe_ratio,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            1,
            None,
        )?,
        association_lobe_ratio: child_continuous(
            &maternal.association_lobe_ratio,
            &paternal.association_lobe_ratio,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            2,
            None,
        )?,
        working_memory_ratio: child_continuous(
            &maternal.working_memory_ratio,
            &paternal.working_memory_ratio,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            3,
            None,
        )?,
        connectivity_density: child_continuous(
            &maternal.connectivity_density,
            &paternal.connectivity_density,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            4,
            None,
        )?,
        plasticity: child_continuous(
            &maternal.plasticity,
            &paternal.plasticity,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            5,
            None,
        )?,
        receptor_sensitivity: child_continuous(
            &maternal.receptor_sensitivity,
            &paternal.receptor_sensitivity,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            6,
            None,
        )?,
        genetic_weight_variation: child_continuous(
            &maternal.genetic_weight_variation,
            &paternal.genetic_weight_variation,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            7,
            None,
        )?,
    };
    context.finish_chromosome(chromosome, maternal_selector, paternal_selector);
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn inherited_parameter(
    a: f32,
    b: f32,
    lower: f32,
    upper: f32,
    zero_flow: Option<f32>,
    selector: &mut GameteSelector,
    context: &mut ReproductionContext,
    chromosome: ChromosomeKind,
    index: u16,
    side: AlleleSide,
) -> Result<f32, ScaffoldContractError> {
    if lower == upper {
        selector.maybe_cross(&mut context.rng);
        return Ok(lower);
    }
    let locus = ContinuousLocus::with_bounds(a, b, lower, upper, 0.5)?;
    let mut value = selector.select_continuous(&locus, &mut context.rng);
    // Count genes are discrete quantities: journal their applied integer change,
    // not a fractional mutation that disappears when construction rounds it.
    if chromosome == ChromosomeKind::Brain && (64..=72).contains(&index) {
        if context.mutations.len() < SHARED_MUTATION_BUDGET
            && context.rng.next_unit() < context.settings.discrete_mutation_rate
        {
            let before = value;
            // A percentage of the entire construction range can add hundreds
            // of branches to a small brain or triple its motor width in one step.
            let relative = context.brain_class == BrainCapacityClass::N2048_ID;
            let step = if relative && context.settings.max_mutation_delta == 0.0 {
                0.0
            } else {
                let scale = if relative { before } else { upper - lower };
                (context.settings.max_mutation_delta * scale).round().max(1.0)
            };
            let delta = if context.rng.next_bool() { step } else { -step };
            value = match context.mutation_limit(chromosome, index) {
                Some(limit) => limit.apply(before, before + delta, lower, upper)?,
                None => reflect_into_bounds(before + delta, lower, upper)?,
            }
            .round()
            .clamp(lower, upper);
            if before != value {
                context.mutations.push(MutationRecord::Continuous {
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
    mutate_continuous_value(&mut value, (lower, upper), zero_flow, chromosome, index, side, context)?;
    Ok(value)
}

fn graph_gamete(
    chromosome: &BiochemicalGraphChromosome,
    selector: &mut GameteSelector,
    context: &mut ReproductionContext,
    side: AlleleSide,
) -> Result<BiochemicalPhenotype, ScaffoldContractError> {
    let (a, b) = if selector.select_maternal_homolog {
        (&chromosome.maternal, &chromosome.paternal)
    } else {
        (&chromosome.paternal, &chromosome.maternal)
    };
    let reversed = !selector.select_maternal_homolog;
    let mut index = 256_u16;
    a.map_homologous_parameters(b, |left, right, lower, upper, zero_flow| {
        let (left, right) = if reversed { (right, left) } else { (left, right) };
        let result = inherited_parameter(
            left,
            right,
            lower,
            upper,
            zero_flow,
            selector,
            context,
            ChromosomeKind::Chemistry,
            index,
            side,
        );
        index = index.checked_add(1).ok_or(ScaffoldContractError::MutationOverflow)?;
        result
    })
}

fn construction_gamete(
    chromosome: &BrainConstructionChromosome,
    selector: &mut GameteSelector,
    context: &mut ReproductionContext,
    side: AlleleSide,
    class: BrainClassId,
) -> Result<
    (crate::genome::CognitiveArchitectureGenomeParameters, crate::PlasticityGenomeParameters, f32),
    ScaffoldContractError,
> {
    // Keep locus identities stable when the optional memory allele is present.
    // The extra log-space draw is 98, learning always starts at 81.
    let reverse = !selector.select_maternal_homolog;
    let (a, b) = if reverse {
        (&chromosome.paternal_architecture, &chromosome.maternal_architecture)
    } else {
        (&chromosome.maternal_architecture, &chromosome.paternal_architecture)
    };
    let architecture = a.map_inherited_parameters(b, class, |locus, left, right, lower, upper| {
        let (left, right) = if reverse { (right, left) } else { (left, right) };
        inherited_parameter(left, right, lower, upper, None, selector, context, ChromosomeKind::Brain, locus, side)
    })?;
    let learning = chromosome.maternal_learning.map_inherited_parameters(
        &chromosome.paternal_learning,
        |locus, left, right, lower, upper| {
            inherited_parameter(left, right, lower, upper, None, selector, context, ChromosomeKind::Brain, locus, side)
        },
    )?;
    // The selected motor layout and crossed fast-weight bounds can repair
    // an incompatible draw. Journal only the actual stored substitutions.
    context.mutations.retain_mut(|record| {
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
                68 => *after = f32::from(architecture.motor_head_count()),
                85 => *after = learning.fast_bounds().0,
                86 => *after = learning.fast_bounds().1,
                _ => return true,
            }
            return *before != *after;
        }
        true
    });
    // Named decoder policies are whole alleles, selected at this linked position.
    let credit_source =
        if selector.select_maternal_homolog { &chromosome.maternal_learning } else { &chromosome.paternal_learning };
    let learning = learning.with_inherited_decoder_policies_from(credit_source);
    // This whole birth-prior allele is linked to the existing decoder-policy
    // homolog. No new RNG draws: legacy reproduction keeps its exact stream.
    let distance_gain = if selector.select_maternal_homolog {
        chromosome.maternal_distance_gain
    } else {
        chromosome.paternal_distance_gain
    };
    Ok((architecture, learning, distance_gain))
}

fn recombine_chemistry(
    maternal: &ChemistryChromosome,
    paternal: &ChemistryChromosome,
    context: &mut ReproductionContext,
) -> Result<ChemistryChromosome, ScaffoldContractError> {
    let (mut maternal_selector, mut paternal_selector) = context.selectors();
    let chromosome = ChromosomeKind::Chemistry;
    macro_rules! locus {
        ($field:ident, $index:expr) => {
            child_continuous(
                &maternal.$field,
                &paternal.$field,
                &mut maternal_selector,
                &mut paternal_selector,
                context,
                chromosome,
                $index,
                None,
            )?
        };
    }
    let result = ChemistryChromosome {
        graph: BiochemicalGraphChromosome::new(
            graph_gamete(&maternal.graph, &mut maternal_selector, context, AlleleSide::Maternal)?,
            graph_gamete(&paternal.graph, &mut paternal_selector, context, AlleleSide::Paternal)?,
            if context.rng.next_bool() { AlleleSide::Maternal } else { AlleleSide::Paternal },
        )?,
        stress_baseline: locus!(stress_baseline, 0),
        reward_sensitivity: locus!(reward_sensitivity, 1),
        bonding_sensitivity: locus!(bonding_sensitivity, 2),
        hormone_production: locus!(hormone_production, 3),
        hormone_decay: locus!(hormone_decay, 4),
        hunger_threshold: locus!(hunger_threshold, 5),
        fatigue_threshold: locus!(fatigue_threshold, 6),
        sleep_threshold: locus!(sleep_threshold, 7),
        reproductive_threshold: locus!(reproductive_threshold, 8),
        brain_atp_efficiency: locus!(brain_atp_efficiency, 9),
    };
    context.finish_chromosome(chromosome, maternal_selector, paternal_selector);
    Ok(result)
}

fn recombine_development(
    maternal: &DevelopmentChromosome,
    paternal: &DevelopmentChromosome,
    context: &mut ReproductionContext,
) -> Result<DevelopmentChromosome, ScaffoldContractError> {
    let (mut maternal_selector, mut paternal_selector) = context.selectors();
    let chromosome = ChromosomeKind::Development;
    macro_rules! locus {
        ($field:ident, $index:expr) => {
            child_continuous(
                &maternal.$field,
                &paternal.$field,
                &mut maternal_selector,
                &mut paternal_selector,
                context,
                chromosome,
                $index,
                None,
            )?
        };
    }
    let result = DevelopmentChromosome {
        maturation_rate: locus!(maturation_rate, 0),
        puberty_onset: locus!(puberty_onset, 1),
        sensor_activation: locus!(sensor_activation, 2),
        lobe_activation: locus!(lobe_activation, 3),
        biochemical_activation: locus!(biochemical_activation, 4),
        critical_period_open: locus!(critical_period_open, 5),
        critical_period_close: locus!(critical_period_close, 6),
        migration_checkpoint: locus!(migration_checkpoint, 7),
    };
    context.finish_chromosome(chromosome, maternal_selector, paternal_selector);
    Ok(result)
}

fn recombine_reproduction(
    maternal: &ReproductionChromosome,
    paternal: &ReproductionChromosome,
    context: &mut ReproductionContext,
) -> Result<ReproductionChromosome, ScaffoldContractError> {
    let (mut maternal_selector, mut paternal_selector) = context.selectors();
    let chromosome = ChromosomeKind::Reproduction;
    let result = ReproductionChromosome {
        fertility: child_continuous(
            &maternal.fertility,
            &paternal.fertility,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            0,
            None,
        )?,
        crossover_probability: child_continuous(
            &maternal.crossover_probability,
            &paternal.crossover_probability,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            1,
            None,
        )?,
        max_crossover_segments: child_continuous(
            &maternal.max_crossover_segments,
            &paternal.max_crossover_segments,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            2,
            None,
        )?,
        mutation_rate: child_continuous(
            &maternal.mutation_rate,
            &paternal.mutation_rate,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            3,
            None,
        )?,
        discrete_mutation_rate: child_continuous(
            &maternal.discrete_mutation_rate,
            &paternal.discrete_mutation_rate,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            4,
            None,
        )?,
        max_mutation_delta: child_continuous(
            &maternal.max_mutation_delta,
            &paternal.max_mutation_delta,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            5,
            Some(MAX_MUTATION_DELTA),
        )?,
        parental_investment: child_continuous(
            &maternal.parental_investment,
            &paternal.parental_investment,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            6,
            None,
        )?,
        mate_preference: child_discrete(
            &maternal.mate_preference,
            &paternal.mate_preference,
            &mut maternal_selector,
            &mut paternal_selector,
            context,
            chromosome,
            7,
        ),
    };
    context.finish_chromosome(chromosome, maternal_selector, paternal_selector);
    Ok(result)
}

fn recombine_predisposition(
    maternal: &PredispositionChromosome,
    paternal: &PredispositionChromosome,
    context: &mut ReproductionContext,
) -> Result<PredispositionChromosome, ScaffoldContractError> {
    let (mut maternal_selector, mut paternal_selector) = context.selectors();
    let chromosome = ChromosomeKind::Predisposition;
    let starter_vocabulary = child_discrete(
        &maternal.starter_vocabulary,
        &paternal.starter_vocabulary,
        &mut maternal_selector,
        &mut paternal_selector,
        context,
        chromosome,
        0,
    );
    macro_rules! locus {
        ($field:ident, $index:expr) => {
            child_continuous(
                &maternal.$field,
                &paternal.$field,
                &mut maternal_selector,
                &mut paternal_selector,
                context,
                chromosome,
                $index,
                None,
            )?
        };
    }
    let result = PredispositionChromosome {
        starter_vocabulary,
        reflex_strength: locus!(reflex_strength, 1),
        food_attraction: locus!(food_attraction, 2),
        hazard_aversion: locus!(hazard_aversion, 3),
        social_attention: locus!(social_attention, 4),
        novelty_bias: locus!(novelty_bias, 5),
    };
    context.finish_chromosome(chromosome, maternal_selector, paternal_selector);
    Ok(result)
}

fn recombine_kin_scent(
    maternal: Option<KinScentLoci>,
    paternal: Option<KinScentLoci>,
    context: &mut ReproductionContext,
) -> Result<Option<KinScentLoci>, ScaffoldContractError> {
    if maternal.is_none() && paternal.is_none() {
        return Ok(None);
    }
    let neutral = KinScentLoci { maternal: [0.5; KIN_SCENT_CHANNELS], paternal: [0.5; KIN_SCENT_CHANNELS] };
    let mat = maternal.unwrap_or(neutral);
    let pat = paternal.unwrap_or(neutral);
    let mut pick_gamete = |parent: KinScentLoci, allele: AlleleSide| {
        let mut gamete = [0.0_f32; KIN_SCENT_CHANNELS];
        for (i, value) in gamete.iter_mut().enumerate() {
            let before = if context.rng.next_u64() & 1 == 0 { parent.maternal[i] } else { parent.paternal[i] };
            *value = before;
            if context.settings.mutation_rate > 0.0 && context.rng.next_unit() < context.settings.mutation_rate {
                let signed = context.rng.next_unit().mul_add(2.0, -1.0);
                *value = (before + signed * context.settings.max_mutation_delta * 0.5).clamp(0.0, 1.0);
                if *value != before {
                    context.mutations.push(MutationRecord::Continuous {
                        chromosome: ChromosomeKind::KinScent,
                        locus_index: i as u16,
                        allele,
                        before,
                        after: *value,
                        lower: 0.0,
                        upper: 1.0,
                    });
                }
            }
        }
        gamete
    };
    let child_maternal = pick_gamete(mat, AlleleSide::Maternal);
    let child_paternal = pick_gamete(pat, AlleleSide::Paternal);
    KinScentLoci::new(child_maternal, child_paternal).map(Some)
}

impl Validate for CreatureGenome {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if let Some(prior) = self.compact_development_prior {
            prior.validate_contract()?;
        }
        if let Some(scent) = self.kin_scent {
            scent.validate_contract()?;
        }
        crate::require_version(SchemaKind::Genome, CREATURE_GENOME_SCHEMA_VERSION, self.schema_version)?;
        self.id.validate()?;
        self.lineage_id.validate()?;
        if self.conception_seed == 0 || !matches!(self.parent_genome_ids.len(), 0 | 2) {
            return Err(ScaffoldContractError::InvalidId);
        }
        for parent in &self.parent_genome_ids {
            parent.validate()?;
        }
        self.foundation.validate_contract()?;
        if let Some(seed) = self.n2048_sensor_layout_seed {
            if seed == 0
                || !self
                    .n2048_foundation_candidate
                    .as_ref()
                    .is_some_and(|asset| asset.manifest().foundation_id() == crate::FoundationId::N2048_V1)
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        if let Some(asset) = &self.n2048_foundation_candidate {
            asset.encode_canonical()?;
            let manifest = asset.manifest();
            if self.nano512_readout_candidate.is_some()
                || self.nano512_action_credit_candidate_v2.is_some()
                || self.foundation.brain_class_id != BrainCapacityClass::N2048_ID
                || manifest.capacity_class_id() != BrainCapacityClass::N2048_ID
                || manifest.foundation_id().raw() != self.foundation.foundation_id
                || manifest.foundation_version().raw() != u32::from(self.foundation.version)
                || manifest.compatibility_family_id().raw() != self.foundation.compatibility_family_id
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        }
        match (&self.nano512_readout_candidate, &self.nano512_action_credit_candidate_v2) {
            (Some(_), Some(_)) => return Err(ScaffoldContractError::PhenotypeCompile),
            (Some(candidate), None) => {
                if self.foundation != candidate.genetic_identity() {
                    return Err(ScaffoldContractError::PhenotypeCompile);
                }
            }
            (None, Some(candidate)) => {
                if self.foundation != candidate.source().genetic_identity() {
                    return Err(ScaffoldContractError::PhenotypeCompile);
                }
            }
            (None, None) if self.foundation.foundation_id == crate::FoundationId::N512_READOUT_CANDIDATE_V1.raw() => {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            (None, None) => {}
        }
        self.provenance.validate_contract()?;
        if self.provenance.conception_seed != self.conception_seed
            || self.provenance.ordinary_birth != (self.parent_genome_ids.len() == 2)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.body.validate_contract()?;
        self.brain.validate_contract()?;
        self.chemistry.validate_contract()?;
        self.development.validate_contract()?;
        self.reproduction.validate_contract()?;
        self.predisposition.validate_contract()?;
        if self.expressed_brain_class()? != self.foundation.brain_class_id {
            return Err(ScaffoldContractError::IncompatibleGeneticClass);
        }
        Ok(())
    }
}

fn validate_loci(loci: &[&ContinuousLocus]) -> Result<(), ScaffoldContractError> {
    for locus in loci {
        locus.validate_contract()?;
    }
    Ok(())
}

fn nonzero_mix(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let mixed = value ^ (value >> 31);
    if mixed == 0 {
        1
    } else {
        mixed
    }
}

#[cfg(test)]
mod kin_scent_tests {
    use super::*;

    fn parent(seed: u64) -> CreatureGenome {
        let identity = FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap();
        let mut genome = CreatureGenome::early_mammal_founder(seed, identity).unwrap();
        genome.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        genome
    }

    #[test]
    fn inheritance_and_neutral_fallback_are_distinct_from_spontaneous_change() {
        let mut mother = parent(701);
        let father = parent(702);
        let unscented = CreatureGenome::reproduce(&mother, &father, 703).unwrap();
        assert_eq!(unscented.kin_scent, None);
        assert_eq!(unscented.provenance.kin_scent_mutations().count(), 0);
        mother.kin_scent = Some(KinScentLoci::new([0.2; KIN_SCENT_CHANNELS], [0.8; KIN_SCENT_CHANNELS]).unwrap());
        let parents = (mother.clone(), father.clone());

        for seed in 703..711 {
            let inherited = CreatureGenome::reproduce_with_mutation(&mother, &father, seed, false).unwrap();
            let loci = inherited.kin_scent.unwrap();
            assert!(loci.maternal.iter().all(|&v| v == 0.2 || v == 0.8));
            assert_eq!(loci.paternal, [0.5; KIN_SCENT_CHANNELS]);
            assert!(inherited.provenance.mutations.is_empty());

            let child = CreatureGenome::reproduce(&mother, &father, seed).unwrap();
            let loci = child.kin_scent.unwrap();
            let changes: Vec<_> = child.provenance.kin_scent_mutations().collect();
            assert_eq!(changes.len(), 2 * KIN_SCENT_CHANNELS);
            for (slot, change) in changes.iter().enumerate() {
                let MutationRecord::Continuous { allele, locus_index, before, after, lower, upper, .. } = **change
                else {
                    unreachable!()
                };
                let channel = slot % KIN_SCENT_CHANNELS;
                assert_eq!(usize::from(locus_index), channel);
                assert_eq!((lower, upper), (0.0, 1.0));
                assert_ne!(before, after);
                if slot < KIN_SCENT_CHANNELS {
                    assert_eq!(allele, AlleleSide::Maternal);
                    assert!(before == 0.2 || before == 0.8);
                    assert_eq!(after, loci.maternal[channel]);
                } else {
                    assert_eq!(allele, AlleleSide::Paternal);
                    assert_eq!(before, 0.5);
                    assert_eq!(after, loci.paternal[channel]);
                }
            }
            assert_eq!(child, CreatureGenome::reproduce(&mother, &father, seed).unwrap());
            assert_eq!(child.express().unwrap().genetic_provenance, child.provenance);
        }
        assert_eq!((mother.clone(), father.clone()), parents);

        // Turning scent on must leave the preceding chromosomes, their history and the ID untouched.
        let mut scented = CreatureGenome::reproduce(&mother, &father, 703).unwrap();
        scented.kin_scent = None;
        scented.provenance.mutations.truncate(unscented.provenance.mutations.len());
        assert_eq!(scented, unscented);
    }

    #[test]
    fn only_applied_changes_are_recorded_and_legacy_offspring_keep_their_history() {
        let mut mother = parent(801);
        let mut father = parent(802);
        for p in [&mut mother, &mut father] {
            p.reproduction.max_mutation_delta = ContinuousLocus::mean(0.0, 0.0).unwrap();
        }
        mother.kin_scent = Some(KinScentLoci::homozygous([0.0; KIN_SCENT_CHANNELS]).unwrap());
        father.kin_scent = Some(KinScentLoci::homozygous([1.0; KIN_SCENT_CHANNELS]).unwrap());
        let zero_delta = CreatureGenome::reproduce(&mother, &father, 803).unwrap();
        assert_eq!(zero_delta.provenance.kin_scent_mutations().count(), 0);
        for p in [&mut mother, &mut father] {
            p.reproduction.max_mutation_delta = ContinuousLocus::mean(0.1, 0.1).unwrap();
        }
        let mut child = CreatureGenome::reproduce(&mother, &father, 803).unwrap();
        let loci = child.kin_scent.unwrap();
        let changed =
            loci.maternal.iter().filter(|&&v| v != 0.0).count() + loci.paternal.iter().filter(|&&v| v != 1.0).count();
        assert!((1..2 * KIN_SCENT_CHANNELS).contains(&changed));
        assert_eq!(child.provenance.kin_scent_mutations().count(), changed);
        let mut invalid = child.provenance.clone();
        invalid.mutations.push(child.provenance.kin_scent_mutations().next().unwrap().clone());
        assert_eq!(invalid.validate_contract(), Err(ScaffoldContractError::MutationOverflow));

        // A saved child from before this journal has the actual allele but no record.
        child.provenance.mutations.truncate(child.provenance.mutations.len() - changed);
        let old_json = serde_json::to_vec(&child).unwrap();
        let restored: CreatureGenome = serde_json::from_slice(&old_json).unwrap();
        restored.validate_contract().unwrap();
        assert_eq!(restored, child);
        assert_eq!(restored.provenance.kin_scent_mutations().count(), 0);
        assert_eq!(serde_json::to_vec(&restored).unwrap(), old_json);
        assert_eq!(
            CreatureGenome::reproduce(&child, &father, 804).unwrap(),
            CreatureGenome::reproduce(&restored, &father, 804).unwrap()
        );
    }
}
