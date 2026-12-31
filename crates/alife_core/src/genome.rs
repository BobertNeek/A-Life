//! Genome, development, and genetic/acquired weight separation.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    ensure_current_version, reject_if, validate_finite, BrainClassId, ContractError,
    ContractError::{PhenotypeCompile, ScalarOutOfRange},
    ContractResult, GenomeId, LineageId, LobeKind, NeuronIndex, NormalizedScalar, SchemaKind, SchemaVersions, Tick,
    Validate,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainGenome {
    pub schema_version: u16,
    pub id: GenomeId,
    pub parent_genome_ids: Vec<GenomeId>,
    pub lineage_id: Option<LineageId>,
    pub species_seed: u64,
    pub brain_class_id: BrainClassId,
    pub genetic_prior_seed: u64,
    #[serde(default, skip_serializing_if = "InnatePriorityGenes::is_default")]
    pub innate_priority: InnatePriorityGenes,
    #[serde(default = "legacy_distance_gain", skip_serializing_if = "is_legacy_distance_gain")]
    pub procedural_distance_gain: f32,
    pub seeds: GenomeSeedSet,
    pub lobe_ratios: LobeRatioPlan,
    #[serde(default, skip_serializing_if = "NeuralAllocationV1::is_default")]
    pub neural_allocation: NeuralAllocationV1,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "crate::dendritic::option_arc_wiring_serde")]
    pub inherited_wiring: Option<std::sync::Arc<crate::dendritic::InheritedNeuralWiring>>,
    pub macro_connectome_masks: Vec<MacroConnectomeMask>,
    pub sparse_density_priors: Vec<SparseDensityPrior>,
    pub alpha_mask: AlphaMask,
    pub plasticity_mask: PlasticityMask,
    plasticity_parameters: PlasticityGenomeParameters,
    #[serde(default = "CognitiveArchitectureGenomeParameters::canonical_default")]
    cognitive_architecture: CognitiveArchitectureGenomeParameters,
    pub sensor_layout: SensorLayoutGene,
    pub motor_affordances: Vec<MotorAffordanceGene>,
    pub mutation_rates: MutationRates,
    pub crossover: CrossoverPolicy,
    pub developmental_schedule: DevelopmentalSchedule,
    pub inheritance: InheritancePolicy,
}

pub(crate) fn legacy_distance_gain() -> f32 {
    1.0
}
pub(crate) fn is_legacy_distance_gain(v: &f32) -> bool {
    *v == 1.0
}
pub(crate) fn validate_distance_gain(v: f32) -> ContractResult<()> {
    reject_if(!v.is_finite() || !(1.0..=16.0).contains(&v), ScalarOutOfRange)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InnatePriorityGenes {
    pub reflex_strength: f32,
    pub food_attraction: f32,
    pub hazard_aversion: f32,
}

impl Default for InnatePriorityGenes {
    fn default() -> Self {
        Self { reflex_strength: 0.0, food_attraction: 0.0, hazard_aversion: 0.0 }
    }
}

impl InnatePriorityGenes {
    const fn canonical_founder() -> Self {
        Self { reflex_strength: 0.48, food_attraction: 0.58, hazard_aversion: 0.62 }
    }
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Validate for InnatePriorityGenes {
    fn validate_contract(&self) -> ContractResult<()> {
        for v in [self.reflex_strength, self.food_attraction, self.hazard_aversion] {
            bail_if!(!v.is_finite() || !(0.0..=1.0).contains(&v), ScalarOutOfRange);
        }
        Ok(())
    }
}

validated_record! {
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct CognitiveArchitectureGenomeParameters {
        schema_version: u16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_candidate_bound: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inherited_motor_layout: Option<u16>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grip_proprioception: Option<bool>,
        attention_capacity: u8,
        active_concept_limit: u16,
        active_gap_limit: u8,
        predictor_capacity: u16,
        predictor_learning_rate: f32,
        motor_head_count: u8,
        motor_head_width: u16,
        dendritic_branch_capacity: u16,
        structural_candidate_budget: u16,
        structural_edit_budget: u8,
        sleep_trigger_threshold: f32,
        sleep_replay_rate: f32,
        sleep_consolidation_rate: f32,
        attention_learning_rate: f32,
        concept_learning_rate: f32,
        motor_learning_rate: f32,
        structural_learning_rate: f32,
    } => validate_contract
}

pub const COGNITIVE_ARCHITECTURE_SCHEMA_VERSION: u16 = 1;
pub const COGNITIVE_ARCHITECTURE_ORIENTATION_SCHEMA_VERSION: u16 = 2;
pub const COGNITIVE_ARCHITECTURE_GROUNDED_ORIENTATION_SCHEMA_VERSION: u16 = 3;
pub const COGNITIVE_ARCHITECTURE_MEMORY_BOUND_SCHEMA_VERSION: u16 = 4;
pub const COGNITIVE_ARCHITECTURE_GRIP_SCHEMA_VERSION: u16 = 5;

impl CognitiveArchitectureGenomeParameters {
    pub fn with_grip_proprioception_v5(mut self) -> ContractResult<Self> {
        let (layout, bound) = (self.motor_layout_schema_version(), self.memory_candidate_bound());
        self.schema_version = COGNITIVE_ARCHITECTURE_GRIP_SCHEMA_VERSION;
        self.inherited_motor_layout = Some(layout);
        self.memory_candidate_bound = Some(bound);
        self.grip_proprioception = Some(true);
        self.validated()
    }
    pub const fn grip_proprioception(&self) -> bool {
        matches!(self.grip_proprioception, Some(true))
    }
    pub fn with_memory_candidate_bound_v4(mut self, bound: f32) -> ContractResult<Self> {
        let layout = self.motor_layout_schema_version();
        if !self.grip_proprioception() {
            self.schema_version = COGNITIVE_ARCHITECTURE_MEMORY_BOUND_SCHEMA_VERSION;
        }
        self.memory_candidate_bound = Some(bound);
        self.inherited_motor_layout = Some(layout);
        self.validated()
    }
    pub const fn memory_candidate_bound(&self) -> f32 {
        match self.memory_candidate_bound {
            Some(b) => b,
            None => 0.5,
        }
    }
    pub const fn motor_layout_schema_version(&self) -> u16 {
        match self.inherited_motor_layout {
            Some(l) => l,
            None => self.schema_version,
        }
    }
    pub const fn grounded_orientation_repertoire(&self) -> bool {
        self.motor_layout_schema_version() == COGNITIVE_ARCHITECTURE_GROUNDED_ORIENTATION_SCHEMA_VERSION
    }
    fn motor_head_bound(&self) -> usize {
        if matches!(
            self.motor_layout_schema_version(),
            COGNITIVE_ARCHITECTURE_ORIENTATION_SCHEMA_VERSION
                | COGNITIVE_ARCHITECTURE_GROUNDED_ORIENTATION_SCHEMA_VERSION
        ) {
            5
        } else {
            crate::phenotype::FACTORIZED_MOTOR_CHANNEL_COUNT
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_v1(
        attention_capacity: u8,
        active_concept_limit: u16,
        active_gap_limit: u8,
        predictor_capacity: u16,
        predictor_learning_rate: f32,
        motor_head_count: u8,
        motor_head_width: u16,
        dendritic_branch_capacity: u16,
        structural_candidate_budget: u16,
        structural_edit_budget: u8,
        sleep_trigger_threshold: f32,
        sleep_replay_rate: f32,
        sleep_consolidation_rate: f32,
        attention_learning_rate: f32,
        concept_learning_rate: f32,
        motor_learning_rate: f32,
        structural_learning_rate: f32,
    ) -> ContractResult<Self> {
        Self {
            schema_version: COGNITIVE_ARCHITECTURE_SCHEMA_VERSION,
            memory_candidate_bound: None,
            inherited_motor_layout: None,
            grip_proprioception: None,
            attention_capacity,
            active_concept_limit,
            active_gap_limit,
            predictor_capacity,
            predictor_learning_rate,
            motor_head_count,
            motor_head_width,
            dendritic_branch_capacity,
            structural_candidate_budget,
            structural_edit_budget,
            sleep_trigger_threshold,
            sleep_replay_rate,
            sleep_consolidation_rate,
            attention_learning_rate,
            concept_learning_rate,
            motor_learning_rate,
            structural_learning_rate,
        }
        .validated()
    }
    pub(crate) const fn canonical_default() -> Self {
        Self {
            schema_version: COGNITIVE_ARCHITECTURE_SCHEMA_VERSION,
            memory_candidate_bound: None,
            inherited_motor_layout: None,
            grip_proprioception: None,
            attention_capacity: 1,
            active_concept_limit: 16,
            active_gap_limit: 4,
            predictor_capacity: 16,
            predictor_learning_rate: 0.01,
            motor_head_count: 1,
            motor_head_width: 8,
            dendritic_branch_capacity: 512,
            structural_candidate_budget: 32,
            structural_edit_budget: 1,
            sleep_trigger_threshold: 0.6,
            sleep_replay_rate: 0.25,
            sleep_consolidation_rate: 0.5,
            attention_learning_rate: 0.01,
            concept_learning_rate: 0.01,
            motor_learning_rate: 0.01,
            structural_learning_rate: 0.01,
        }
    }
    copy_getters! {
        schema_version: u16, attention_capacity: u8, active_concept_limit: u16, active_gap_limit: u8,
        predictor_capacity: u16, predictor_learning_rate: f32, motor_head_count: u8, motor_head_width: u16,
        dendritic_branch_capacity: u16, structural_candidate_budget: u16, structural_edit_budget: u8,
        sleep_trigger_threshold: f32, sleep_replay_rate: f32, sleep_consolidation_rate: f32,
        attention_learning_rate: f32, concept_learning_rate: f32, motor_learning_rate: f32, structural_learning_rate: f32,
    }
    pub(crate) fn map_inherited_parameters(
        &self,
        other: &Self,
        class: BrainClassId,
        mut map: impl FnMut(u16, f32, f32, f32, f32) -> ContractResult<f32>,
    ) -> ContractResult<Self> {
        let cap = crate::BrainCapacityClass::production_for_id(class)?.execution().max_neurons();
        let mut child = *self;
        macro_rules! count {
            ($i:expr, $f:ident, $lo:expr, $hi:expr, $ty:ty) => {
                child.$f = map($i, self.$f as f32, other.$f as f32, $lo as f32, $hi as f32)?.round() as $ty;
            };
        }
        count!(64, attention_capacity, 1, (cap / 512).clamp(1, crate::attention::MAX_FOCAL_TARGETS as u32), u8);
        count!(65, active_concept_limit, 1, crate::cognitive_context::MAX_ACTIVE_CONCEPTS, u16);
        count!(66, active_gap_limit, 1, crate::cognitive_context::MAX_ACTIVE_GAPS, u8);
        count!(67, predictor_capacity, 8, cap.min(crate::predictive::MAX_SUCCESSOR_FEATURES as u32), u16);
        count!(68, motor_head_count, 1, self.motor_head_bound().max(other.motor_head_bound()), u8);
        child.motor_head_count = child.motor_head_count.min(child.motor_head_bound() as u8);
        count!(69, motor_head_width, 1, 256, u16);
        count!(
            70,
            dendritic_branch_capacity,
            1,
            (cap * 2).min(crate::dendritic::max_dendritic_branches(cap) as u32),
            u16
        );
        count!(
            71,
            structural_candidate_budget,
            1,
            (cap / 2).min(crate::structural_plasticity::MAX_EVIDENCE_PER_PHASE as u32),
            u16
        );
        count!(72, structural_edit_budget, 1, crate::structural_plasticity::MAX_ACCEPTED_PER_PHASE, u8);
        macro_rules! rate {
            ($i:expr, $f:ident) => {
                child.$f = map($i, self.$f, other.$f, 0.0, 1.0)?;
            };
        }
        rate!(73, predictor_learning_rate);
        rate!(74, sleep_trigger_threshold);
        rate!(75, sleep_replay_rate);
        rate!(76, sleep_consolidation_rate);
        rate!(77, attention_learning_rate);
        rate!(78, concept_learning_rate);
        rate!(79, motor_learning_rate);
        rate!(80, structural_learning_rate);
        if self.memory_candidate_bound.is_some() || other.memory_candidate_bound.is_some() {
            let (left, right) = (self.memory_candidate_bound(), other.memory_candidate_bound());
            let (left_log, right_log) = (left.ln_1p(), right.ln_1p());
            let mapped = map(98, left_log, right_log, 0.0, f32::MAX.ln_1p())?;
            bail_if!(!mapped.is_finite() || mapped < 0.0 || mapped > f32::MAX.ln_1p(), ScalarOutOfRange);
            let bound = if mapped.to_bits() == left_log.to_bits() {
                left
            } else if mapped.to_bits() == right_log.to_bits() {
                right
            } else {
                f64::from(mapped).exp_m1().min(f64::from(f32::MAX)) as f32
            };
            child = child.with_memory_candidate_bound_v4(bound)?;
        }
        if self.grip_proprioception() || other.grip_proprioception() {
            child = child.with_grip_proprioception_v5()?;
        }
        child.validate_for_brain_class(class)?;
        Ok(child)
    }
    pub(crate) fn fit_n2048_germline(
        mut self,
        required_branches: u16,
        inherited_edges: usize,
        allocation: &mut NeuralAllocationV1,
    ) -> ContractResult<Self> {
        self.dendritic_branch_capacity = self.dendritic_branch_capacity.max(required_branches);
        let motor = crate::N2048FoundationLayoutV1::lobe_layout()
            .region(crate::LobeKind::ActionPlanning)
            .ok_or(PhenotypeCompile)?
            .len;
        self.motor_head_width = self.motor_head_width.min((motor / u32::from(self.motor_head_count)) as u16);
        let slots = crate::MAX_VNEXT_SPARSE_EDGES
            .checked_sub(inherited_edges)
            .ok_or(ContractError::InvalidSparseProjectionSchema)?;
        let cost = |sites: i16| if sites > 0 { 2 } else { 1 };
        let costs = [
            cost(allocation.sensory),
            cost(allocation.association),
            cost(allocation.working_context),
            1,
            2 * usize::from(self.motor_head_count),
        ];
        let req = [
            usize::from(allocation.sensory.unsigned_abs()),
            usize::from(allocation.association.unsigned_abs()),
            usize::from(allocation.working_context.unsigned_abs()),
            allocation.recurrent_edges.max(0) as usize,
            usize::from(self.motor_head_width.saturating_sub(8)),
        ];
        let total: usize = req.iter().zip(costs).map(|(n, c)| n * c).sum();
        if total > slots {
            let mut realized = req.map(|n| n * slots / total);
            let mut remaining = slots - realized.iter().zip(costs).map(|(n, c)| n * c).sum::<usize>();
            while let Some(i) = (0..costs.len())
                .filter(|&i| realized[i] < req[i] && costs[i] <= remaining)
                .max_by_key(|&i| (req[i] * slots).saturating_sub(realized[i] * total))
            {
                realized[i] += 1;
                remaining -= costs[i];
            }
            allocation.sensory = allocation.sensory.signum() * realized[0] as i16;
            allocation.association = allocation.association.signum() * realized[1] as i16;
            allocation.working_context = allocation.working_context.signum() * realized[2] as i16;
            if allocation.recurrent_edges > 0 {
                allocation.recurrent_edges = realized[3] as i16;
            }
            if self.motor_head_width > 8 {
                self.motor_head_width = 8 + realized[4] as u16;
            }
        }
        self.validate_for_brain_class(crate::BrainCapacityClass::N2048_ID)?;
        Ok(self)
    }
    pub(crate) fn with_sleep_trigger(mut self, threshold: f32) -> ContractResult<Self> {
        self.sleep_trigger_threshold = threshold;
        self.validated()
    }
    pub(crate) fn write_canonical(&self, d: &mut crate::CanonicalDigestBuilder) -> ContractResult<()> {
        self.validate_contract()?;
        d.write_u16(self.schema_version);
        d.write_u8(self.attention_capacity);
        d.write_u16(self.active_concept_limit);
        d.write_u8(self.active_gap_limit);
        d.write_u16(self.predictor_capacity);
        d.write_f32(self.predictor_learning_rate)?;
        d.write_u8(self.motor_head_count);
        d.write_u16(self.motor_head_width);
        d.write_u16(self.dendritic_branch_capacity);
        d.write_u16(self.structural_candidate_budget);
        d.write_u8(self.structural_edit_budget);
        d.write_f32s(&[
            self.sleep_trigger_threshold,
            self.sleep_replay_rate,
            self.sleep_consolidation_rate,
            self.attention_learning_rate,
            self.concept_learning_rate,
            self.motor_learning_rate,
            self.structural_learning_rate,
        ])?;
        if let Some(bound) = self.memory_candidate_bound {
            d.write_u16(self.motor_layout_schema_version());
            d.write_f32(bound)?;
        }
        if let Some(grip) = self.grip_proprioception {
            d.write_u8(u8::from(grip));
        }
        Ok(())
    }
    pub(crate) fn validate_for_brain_class(&self, brain_class_id: BrainClassId) -> ContractResult<()> {
        self.validate_contract()?;
        let n = crate::BrainCapacityClass::production_for_id(brain_class_id)?.execution().max_neurons();
        reject_if(
            u32::from(self.attention_capacity)
                > n.saturating_div(512).clamp(1, crate::attention::MAX_FOCAL_TARGETS as u32)
                || u32::from(self.predictor_capacity) > n.min(crate::predictive::MAX_SUCCESSOR_FEATURES as u32).max(8)
                || u32::from(self.dendritic_branch_capacity)
                    > n.saturating_mul(2).min(crate::dendritic::max_dendritic_branches(n) as u32)
                || u32::from(self.structural_candidate_budget)
                    > n.saturating_div(2).min(crate::structural_plasticity::MAX_EVIDENCE_PER_PHASE as u32),
            ScalarOutOfRange,
        )
    }
}

impl Validate for CognitiveArchitectureGenomeParameters {
    fn validate_contract(&self) -> ContractResult<()> {
        let bad = ScalarOutOfRange;
        let extended = matches!(self.schema_version, 4 | 5);
        bail_if!(
            (self.schema_version == COGNITIVE_ARCHITECTURE_GRIP_SCHEMA_VERSION
                && self.grip_proprioception != Some(true))
                || (self.schema_version != COGNITIVE_ARCHITECTURE_GRIP_SCHEMA_VERSION
                    && self.grip_proprioception.is_some())
                || (extended
                    && (!matches!(self.inherited_motor_layout, Some(1..=3))
                        || !self.memory_candidate_bound.is_some_and(|v| v.is_finite() && v >= 0.0)))
                || (!extended && (self.memory_candidate_bound.is_some() || self.inherited_motor_layout.is_some()))
                || !matches!(self.schema_version, 1..=5)
                || self.attention_capacity == 0
                || usize::from(self.attention_capacity) > crate::attention::MAX_FOCAL_TARGETS
                || self.active_concept_limit == 0
                || usize::from(self.active_concept_limit) > crate::cognitive_context::MAX_ACTIVE_CONCEPTS
                || self.active_gap_limit == 0
                || usize::from(self.active_gap_limit) > crate::cognitive_context::MAX_ACTIVE_GAPS
                || self.predictor_capacity < 8
                || usize::from(self.predictor_capacity) > crate::predictive::MAX_SUCCESSOR_FEATURES
                || self.motor_head_count == 0
                || usize::from(self.motor_head_count) > self.motor_head_bound()
                || self.motor_head_width == 0
                || self.motor_head_width > 256
                || self.dendritic_branch_capacity == 0
                || usize::from(self.dendritic_branch_capacity) > crate::dendritic::MAX_DENDRITIC_BRANCHES
                || self.structural_candidate_budget == 0
                || usize::from(self.structural_candidate_budget) > crate::structural_plasticity::MAX_EVIDENCE_PER_PHASE
                || self.structural_edit_budget == 0
                || usize::from(self.structural_edit_budget) > crate::structural_plasticity::MAX_ACCEPTED_PER_PHASE,
            bad,
        );
        for rate in [
            self.predictor_learning_rate,
            self.sleep_trigger_threshold,
            self.sleep_replay_rate,
            self.sleep_consolidation_rate,
            self.attention_learning_rate,
            self.concept_learning_rate,
            self.motor_learning_rate,
            self.structural_learning_rate,
        ] {
            bail_if!(!rate.is_finite() || !(0.0..=1.0).contains(&rate), bad);
        }
        Ok(())
    }
}

impl BrainGenome {
    pub const SCHEMA_VERSION: u16 = SchemaVersions::CURRENT.genome.0;
    pub fn scaffold(species_seed: u64, brain_class_id: BrainClassId) -> Self {
        let seeds = GenomeSeedSet::from_species_seed(species_seed, brain_class_id);
        let cognitive_architecture = CognitiveArchitectureGenomeParameters::canonical_default();
        cognitive_architecture
            .validate_for_brain_class(brain_class_id)
            .expect("canonical cognitive architecture must validate");
        let is_n2048 = brain_class_id == crate::BrainCapacityClass::N2048_ID;
        Self {
            schema_version: Self::SCHEMA_VERSION,
            id: GenomeId(seeds.genome_id_seed),
            parent_genome_ids: Vec::new(),
            lineage_id: None,
            species_seed,
            brain_class_id,
            genetic_prior_seed: seeds.genetic_prior_seed,
            innate_priority: InnatePriorityGenes::canonical_founder(),
            procedural_distance_gain: legacy_distance_gain(),
            seeds,
            lobe_ratios: LobeRatioPlan::ClassDefault,
            neural_allocation: NeuralAllocationV1::default(),
            inherited_wiring: None,
            macro_connectome_masks: if is_n2048 {
                MacroConnectomeMask::n2048_foundation_defaults()
            } else {
                MacroConnectomeMask::scaffold_defaults()
            },
            sparse_density_priors: if is_n2048 {
                SparseDensityPrior::n2048_foundation_defaults()
            } else {
                SparseDensityPrior::scaffold_defaults()
            },
            alpha_mask: AlphaMask::default_for_projection(NormalizedScalar(0.25)),
            plasticity_mask: PlasticityMask::scaffold_default(),
            plasticity_parameters: PlasticityGenomeParameters::canonical_default(),
            cognitive_architecture,
            sensor_layout: SensorLayoutGene::minimal_grounded(),
            motor_affordances: MotorAffordanceGene::minimal_grounded(),
            mutation_rates: MutationRates::conservative_defaults(),
            crossover: CrossoverPolicy::conservative_defaults(),
            developmental_schedule: DevelopmentalSchedule::standard(brain_class_id)
                .expect("canonical scaffold developmental schedule must validate"),
            inheritance: InheritancePolicy::default(),
        }
    }
    ref_getters! {
        plasticity_parameters: &PlasticityGenomeParameters,
        cognitive_architecture: &CognitiveArchitectureGenomeParameters,
    }
    pub fn with_plasticity_parameters(mut self, parameters: PlasticityGenomeParameters) -> ContractResult<Self> {
        parameters.validate_contract()?;
        self.plasticity_parameters = parameters;
        self.validated()
    }
    pub fn with_cognitive_architecture(
        mut self,
        parameters: CognitiveArchitectureGenomeParameters,
    ) -> ContractResult<Self> {
        parameters.validate_for_brain_class(self.brain_class_id)?;
        self.cognitive_architecture = parameters;
        self.validated()
    }
}

impl Validate for BrainGenome {
    fn validate_contract(&self) -> ContractResult<()> {
        ensure_current_version(SchemaKind::Genome, self.schema_version)?;
        self.id.validate()?;
        self.brain_class_id.validate()?;
        validate_known_brain_class(self.brain_class_id)?;
        self.parent_genome_ids.iter().try_for_each(|p| p.validate().map(|_| ()))?;
        if let Some(id) = self.lineage_id {
            id.validate()?;
        }
        self.seeds.validate_contract()?;
        self.innate_priority.validate_contract()?;
        validate_distance_gain(self.procedural_distance_gain)?;
        bail_if!(
            self.genetic_prior_seed == 0 || self.genetic_prior_seed != self.seeds.genetic_prior_seed,
            ContractError::InvalidId
        );
        self.lobe_ratios.validate_contract()?;
        self.neural_allocation.validate_for_class(self.brain_class_id)?;
        if let Some(wiring) = &self.inherited_wiring {
            wiring.validate(self.brain_class_id, self.cognitive_architecture.dendritic_branch_capacity())?;
        }
        validate_all(&self.macro_connectome_masks)?;
        validate_all(&self.sparse_density_priors)?;
        validate_connectome_density_contract(&self.macro_connectome_masks, &self.sparse_density_priors)?;
        self.alpha_mask.validate_contract()?;
        self.plasticity_mask.validate_contract()?;
        self.plasticity_parameters.validate_contract()?;
        self.cognitive_architecture.validate_for_brain_class(self.brain_class_id)?;
        self.sensor_layout.validate_contract()?;
        validate_all(&self.motor_affordances)?;
        self.mutation_rates.validate_contract()?;
        self.crossover.validate_contract()?;
        self.developmental_schedule.validate_contract()?;
        self.inheritance.validate_contract()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenomeSeedSet {
    pub species_seed: u64,
    pub genome_id_seed: u64,
    pub genetic_prior_seed: u64,
    pub mutation_seed: u64,
    pub crossover_seed: u64,
    pub development_seed: u64,
    pub sensor_layout_seed: u64,
}

impl GenomeSeedSet {
    pub fn from_species_seed(species_seed: u64, brain_class_id: BrainClassId) -> Self {
        Self {
            species_seed,
            genome_id_seed: derive_seed(species_seed, brain_class_id, 0xA11F_E001),
            genetic_prior_seed: derive_seed(species_seed, brain_class_id, 0xA11F_E002),
            mutation_seed: derive_seed(species_seed, brain_class_id, 0xA11F_E003),
            crossover_seed: derive_seed(species_seed, brain_class_id, 0xA11F_E004),
            development_seed: derive_seed(species_seed, brain_class_id, 0xA11F_E005),
            sensor_layout_seed: derive_seed(species_seed, brain_class_id, 0xA11F_E006),
        }
    }
}

impl Validate for GenomeSeedSet {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(
            [
                self.genome_id_seed,
                self.genetic_prior_seed,
                self.mutation_seed,
                self.crossover_seed,
                self.development_seed,
                self.sensor_layout_seed,
            ]
            .contains(&0),
            ContractError::InvalidId,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralAllocationV1 {
    pub sensory: i16,
    pub association: i16,
    pub working_context: i16,
    pub recurrent_edges: i16,
    pub episodic_capacity: u32,
}

impl Default for NeuralAllocationV1 {
    fn default() -> Self {
        Self { sensory: 0, association: 0, working_context: 0, recurrent_edges: 0, episodic_capacity: 256 }
    }
}

impl NeuralAllocationV1 {
    pub const SITES_PER_REGION: i16 = 16;
    pub const DENSITY_EDGES: i16 = 192;
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
    pub fn has_regional_changes(&self) -> bool {
        self.sensory != 0 || self.association != 0 || self.working_context != 0 || self.recurrent_edges != 0
    }
    pub(crate) fn validate_for_class(&self, class: BrainClassId) -> ContractResult<()> {
        reject_if(
            (class != crate::BrainCapacityClass::N2048_ID && self.has_regional_changes())
                || [self.sensory, self.association, self.working_context]
                    .iter()
                    .any(|n| n.unsigned_abs() > Self::SITES_PER_REGION as u16)
                || self.recurrent_edges.unsigned_abs() > Self::DENSITY_EDGES as u16
                || !(crate::MEMORY_RECALL_TOP_K..=crate::MEMORY_BANK_MAX_CAPACITY)
                    .contains(&(self.episodic_capacity as usize)),
            ContractError::InvalidGeneticBounds,
        )
    }
    pub(crate) fn write_canonical(&self, d: &mut crate::CanonicalDigestBuilder) {
        if !self.is_default() {
            d.write_utf8("alife.neural-allocation.v1");
            for c in [self.sensory, self.association, self.working_context, self.recurrent_edges] {
                d.write_i16(c);
            }
            d.write_u32(self.episodic_capacity);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LobeRatioPlan {
    ClassDefault,
    RegistryRef(LobeRatioRegistryRef),
    InlineOverrides(Vec<LobeRatioOverride>),
}

impl Validate for LobeRatioPlan {
    fn validate_contract(&self) -> ContractResult<()> {
        match self {
            Self::ClassDefault => Ok(()),
            Self::RegistryRef(r) => r.validate_contract(),
            Self::InlineOverrides(v) => validate_all(v),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LobeRatioRegistryRef {
    pub registry_id: u64,
    pub version: u16,
}

impl Validate for LobeRatioRegistryRef {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(self.registry_id == 0 || self.version == 0, ContractError::InvalidId)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LobeRatioOverride {
    pub lobe: LobeKind,
    pub ratio: NormalizedScalar,
}
impl Validate for LobeRatioOverride {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.ratio)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProjectionKey {
    pub source_lobe: LobeKind,
    pub target_lobe: LobeKind,
}
impl ProjectionKey {
    pub const fn new(source_lobe: LobeKind, target_lobe: LobeKind) -> Self {
        Self { source_lobe, target_lobe }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroConnectomeMask {
    pub projection: ProjectionKey,
    pub enabled: bool,
    pub structural_growth_allowed: bool,
}

impl MacroConnectomeMask {
    pub fn scaffold_defaults() -> Vec<Self> {
        [
            ProjectionKey::new(LobeKind::PerceptualIntegration, LobeKind::TemporalPredictive),
            ProjectionKey::new(LobeKind::InteroceptiveMotivational, LobeKind::FlexibleReserve),
            ProjectionKey::new(LobeKind::TemporalPredictive, LobeKind::ActionPlanning),
            ProjectionKey::new(LobeKind::ActionPlanning, LobeKind::ActionPlanning),
        ]
        .into_iter()
        .map(|projection| Self { projection, enabled: true, structural_growth_allowed: false })
        .collect()
    }
    pub fn n2048_foundation_defaults() -> Vec<Self> {
        crate::N2048FoundationLayoutV1::route_specs()
            .iter()
            .map(|r| Self {
                projection: ProjectionKey::new(r.source_lobe(), r.target_lobe()),
                enabled: true,
                structural_growth_allowed: false,
            })
            .collect()
    }
}

impl Validate for MacroConnectomeMask {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(self.structural_growth_allowed || !is_canonical_slice_a_projection(self.projection), PhenotypeCompile)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparseDensityPrior {
    pub projection: ProjectionKey,
    pub density: NormalizedScalar,
    pub max_active_synapse_share: NormalizedScalar,
}

impl SparseDensityPrior {
    pub fn scaffold_defaults() -> Vec<Self> {
        [
            (LobeKind::PerceptualIntegration, LobeKind::TemporalPredictive, 0.04, 0.35),
            (LobeKind::TemporalPredictive, LobeKind::ActionPlanning, 0.03, 0.25),
            (LobeKind::InteroceptiveMotivational, LobeKind::FlexibleReserve, 0.02, 0.15),
            (LobeKind::ActionPlanning, LobeKind::ActionPlanning, 0.05, 0.10),
        ]
        .into_iter()
        .map(|(s, t, d, m)| Self {
            projection: ProjectionKey::new(s, t),
            density: NormalizedScalar(d),
            max_active_synapse_share: NormalizedScalar(m),
        })
        .collect()
    }
    pub fn n2048_foundation_defaults() -> Vec<Self> {
        let layout = crate::N2048FoundationLayoutV1::lobe_layout();
        crate::N2048FoundationLayoutV1::route_specs()
            .iter()
            .map(|r| {
                let src = layout.region(r.source_lobe()).expect("frozen source lobe");
                let dst = layout.region(r.target_lobe()).expect("frozen target lobe");
                let possible = (u64::from(src.len) * u64::from(dst.len)) as f32;
                Self {
                    projection: ProjectionKey::new(r.source_lobe(), r.target_lobe()),
                    density: NormalizedScalar(r.synapse_count() as f32 / possible),
                    max_active_synapse_share: NormalizedScalar(
                        r.synapse_count() as f32 / crate::N2048FoundationLayoutV1::RECURRENT_SYNAPSE_COUNT as f32,
                    ),
                }
            })
            .collect()
    }
}

impl Validate for SparseDensityPrior {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.density)?;
        validate_normalized(self.max_active_synapse_share)
    }
}

fn validate_connectome_density_contract(
    masks: &[MacroConnectomeMask],
    densities: &[SparseDensityPrior],
) -> ContractResult<()> {
    for (i, m) in masks.iter().enumerate() {
        bail_if!(masks[i + 1..].iter().any(|o| o.projection == m.projection), ContractError::RoutingDuplicateMask);
        let c = densities.iter().filter(|d| d.projection == m.projection).count();
        bail_if!(c != usize::from(m.enabled), PhenotypeCompile);
    }
    for (i, d) in densities.iter().enumerate() {
        bail_if!(
            densities[i + 1..].iter().any(|o| o.projection == d.projection)
                || !masks.iter().any(|m| m.enabled && m.projection == d.projection),
            PhenotypeCompile,
        );
    }
    Ok(())
}

const fn is_canonical_slice_a_projection(key: ProjectionKey) -> bool {
    use LobeKind as L;
    matches!(
        (key.source_lobe, key.target_lobe),
        (
            L::PerceptualIntegration
                | L::SocialCommunication
                | L::FlexibleReserve
                | L::WorkingContextExecutive
                | L::MemoryInterface
                | L::MultimodalAssociation,
            L::TemporalPredictive
        ) | (
            L::TemporalPredictive,
            L::ActionPlanning | L::WorkingContextExecutive | L::MemoryInterface | L::MultimodalAssociation
        ) | (L::InteroceptiveMotivational, L::FlexibleReserve)
            | (L::ActionPlanning | L::FlexibleReserve, L::ActionPlanning)
            | (L::MultimodalAssociation, L::WorkingContextExecutive)
            | (L::WorkingContextExecutive, L::MultimodalAssociation)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlphaStoragePolicy {
    HierarchicalSparse,
    DenseDebugReference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlphaMask {
    pub storage_policy: AlphaStoragePolicy,
    pub default_alpha: NormalizedScalar,
    pub projection_overrides: Vec<ProjectionAlphaOverride>,
    pub lobe_overrides: Vec<LobeAlphaOverride>,
    pub tile_overrides: Vec<TileAlphaOverride>,
    pub per_synapse_overrides: Vec<SynapseAlphaOverride>,
    pub dense_reference_opt_in: bool,
}

impl AlphaMask {
    pub fn default_for_projection(default_alpha: NormalizedScalar) -> Self {
        Self {
            storage_policy: AlphaStoragePolicy::HierarchicalSparse,
            default_alpha,
            projection_overrides: Vec::new(),
            lobe_overrides: Vec::new(),
            tile_overrides: Vec::new(),
            per_synapse_overrides: Vec::new(),
            dense_reference_opt_in: false,
        }
    }
}

impl Validate for AlphaMask {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.storage_policy == AlphaStoragePolicy::DenseDebugReference && !self.dense_reference_opt_in,
            ContractError::DenseAlphaRequiresOptIn,
        );
        validate_normalized(self.default_alpha)?;
        validate_all(&self.projection_overrides)?;
        validate_all(&self.lobe_overrides)?;
        validate_all(&self.tile_overrides)?;
        validate_all(&self.per_synapse_overrides)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectionAlphaOverride {
    pub projection: ProjectionKey,
    pub alpha: NormalizedScalar,
}
impl Validate for ProjectionAlphaOverride {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.alpha)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LobeAlphaOverride {
    pub lobe: LobeKind,
    pub alpha: NormalizedScalar,
}
impl Validate for LobeAlphaOverride {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.alpha)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileAddress {
    pub lobe: LobeKind,
    pub tile_index: u32,
}
impl TileAddress {
    pub const fn new(lobe: LobeKind, tile_index: u32) -> Self {
        Self { lobe, tile_index }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TileAlphaOverride {
    pub tile: TileAddress,
    pub alpha: NormalizedScalar,
}
impl Validate for TileAlphaOverride {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.alpha)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SynapseAddress {
    pub source: NeuronIndex,
    pub target: NeuronIndex,
}
impl SynapseAddress {
    pub const fn new(source: u32, target: u32) -> Self {
        Self { source: NeuronIndex(source), target: NeuronIndex(target) }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynapseAlphaOverride {
    pub synapse: SynapseAddress,
    pub alpha: NormalizedScalar,
    #[serde(default)]
    pub exceptional_reason: String,
}
impl Validate for SynapseAlphaOverride {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.alpha)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlasticityMask {
    pub oja_enabled: bool,
    pub hebbian_enabled: bool,
    pub projection_masks: Vec<ProjectionPlasticityMask>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionCandidateCreditProfileV1 {
    SignedConsequences,
    SignedChoiceReadouts,
}

impl ActionCandidateCreditProfileV1 {
    pub const fn raw(self) -> u8 {
        match self {
            Self::SignedConsequences => 1,
            Self::SignedChoiceReadouts => 2,
        }
    }
    pub fn receptor_profile(self) -> crate::PlasticityReceptorProfile {
        crate::PlasticityReceptorProfile::try_new([0.0, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5])
            .expect("named action profile is bounded")
    }
}

validated_record! {
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct DecoderLifetimeRatePolicyV1 {
        action_candidate_scale: f32,
        memory_context_scale: f32,
        speech_payload_scale: f32,
        cognitive_context_scale: f32,
        action_candidate_family_scales: [Option<f32>; 8],
    } => validate_contract
}

impl Default for DecoderLifetimeRatePolicyV1 {
    fn default() -> Self {
        Self {
            action_candidate_scale: 1.0,
            memory_context_scale: 1.0,
            speech_payload_scale: 1.0,
            cognitive_context_scale: 1.0,
            action_candidate_family_scales: [None; 8],
        }
    }
}

impl DecoderLifetimeRatePolicyV1 {
    pub fn scale_for(&self, head: crate::DecoderHeadKind, family: crate::CandidateActionFamily) -> f32 {
        match head {
            crate::DecoderHeadKind::ActionCandidate => {
                self.action_candidate_family_scales[usize::from(family.raw())].unwrap_or(self.action_candidate_scale)
            }
            crate::DecoderHeadKind::MemoryContext => self.memory_context_scale,
            crate::DecoderHeadKind::SpeechPayload => self.speech_payload_scale,
            crate::DecoderHeadKind::CognitiveContext => self.cognitive_context_scale,
        }
    }
    pub(crate) fn write_canonical(&self, d: &mut crate::CanonicalDigestBuilder) -> ContractResult<()> {
        self.validate_contract()?;
        d.write_utf8("alife.decoder-lifetime-rates.v1");
        d.write_f32s(&[
            self.action_candidate_scale,
            self.memory_context_scale,
            self.speech_payload_scale,
            self.cognitive_context_scale,
        ])?;
        for scale in self.action_candidate_family_scales {
            d.write_bool(scale.is_some());
            if let Some(s) = scale {
                d.write_f32(s)?;
            }
        }
        Ok(())
    }
}

impl Validate for DecoderLifetimeRatePolicyV1 {
    fn validate_contract(&self) -> ContractResult<()> {
        for s in [
            self.action_candidate_scale,
            self.memory_context_scale,
            self.speech_payload_scale,
            self.cognitive_context_scale,
        ]
        .into_iter()
        .chain(self.action_candidate_family_scales.into_iter().flatten())
        {
            bail_if!(!s.is_finite(), ContractError::NonFiniteFloat);
            bail_if!(!(0.0..=1.0).contains(&s), ScalarOutOfRange);
        }
        Ok(())
    }
}

validated_record! {
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct PlasticityGenomeParameters {
        schema_version: u16,
        eligibility_decay: f32,
        base_learning_rate: f32,
        normalization_rate: f32,
        sleep_replay_rate: f32,
        receptor_profile: crate::PlasticityReceptorProfile,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action_candidate_credit_profile: Option<ActionCandidateCreditProfileV1>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decoder_lifetime_rate_policy: Option<DecoderLifetimeRatePolicyV1>,
        fast_min: f32,
        fast_max: f32,
        sleep_staging_rate: f32,
        sleep_weight_limit: f32,
        sleep_fast_decay_rate: f32,
    } => validate_contract
}

impl PlasticityGenomeParameters {
    pub(crate) fn map_inherited_parameters(
        &self,
        other: &Self,
        mut map: impl FnMut(u16, f32, f32, f32, f32) -> ContractResult<f32>,
    ) -> ContractResult<Self> {
        let mut child = *self;
        macro_rules! rate {
            ($i:expr, $f:ident, $lo:expr, $hi:expr) => {
                child.$f = map($i, self.$f, other.$f, $lo, $hi)?;
            };
        }
        rate!(81, eligibility_decay, 0.0, 1.0);
        let floor = |a: f32, b: f32| 0.000001_f32.min(a).min(b);
        rate!(82, base_learning_rate, floor(self.base_learning_rate, other.base_learning_rate), 1.0);
        rate!(83, normalization_rate, 0.0, 1.0);
        rate!(84, sleep_replay_rate, 0.0, 1.0);
        rate!(85, fast_min, -8.0, 8.0);
        rate!(86, fast_max, -8.0, 8.0);
        if child.fast_min > child.fast_max {
            std::mem::swap(&mut child.fast_min, &mut child.fast_max);
        } else if child.fast_min == child.fast_max {
            if child.fast_max < 8.0 {
                child.fast_max = (child.fast_max + 0.001).min(8.0);
            } else {
                child.fast_min = 7.999;
            }
        }
        rate!(87, sleep_staging_rate, 0.0, 1.0);
        rate!(88, sleep_weight_limit, floor(self.sleep_weight_limit, other.sleep_weight_limit), 8.0);
        rate!(89, sleep_fast_decay_rate, 0.0, 1.0);
        let mut weights = *self.receptor_profile.weights();
        for (i, (w, o)) in weights.iter_mut().zip(other.receptor_profile.weights()).enumerate() {
            *w = map(90 + i as u16, *w, *o, -2.0, 2.0)?;
        }
        child.receptor_profile = crate::PlasticityReceptorProfile::try_new(weights)?;
        child.validated()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        eligibility_decay: f32,
        base_learning_rate: f32,
        normalization_rate: f32,
        sleep_replay_rate: f32,
        receptor_profile: crate::PlasticityReceptorProfile,
        fast_min: f32,
        fast_max: f32,
        sleep_staging_rate: f32,
        sleep_weight_limit: f32,
        sleep_fast_decay_rate: f32,
    ) -> ContractResult<Self> {
        Self {
            schema_version: SchemaVersions::CURRENT.learning.raw(),
            eligibility_decay,
            base_learning_rate,
            normalization_rate,
            sleep_replay_rate,
            receptor_profile,
            action_candidate_credit_profile: None,
            decoder_lifetime_rate_policy: None,
            fast_min,
            fast_max,
            sleep_staging_rate,
            sleep_weight_limit,
            sleep_fast_decay_rate,
        }
        .validated()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_v1(
        eligibility_decay: f32,
        base_learning_rate: f32,
        normalization_rate: f32,
        sleep_replay_rate: f32,
        m: f32,
        fast_min: f32,
        fast_max: f32,
        sleep_staging_rate: f32,
        sleep_weight_limit: f32,
        sleep_fast_decay_rate: f32,
    ) -> ContractResult<Self> {
        Self::try_new(
            eligibility_decay,
            base_learning_rate,
            normalization_rate,
            sleep_replay_rate,
            crate::PlasticityReceptorProfile::try_new([
                0.2 * m,
                -m,
                1.0 * m,
                -0.5 * m,
                0.2 * m,
                0.0,
                0.5 * m,
                -0.5 * m,
            ])?,
            fast_min,
            fast_max,
            sleep_staging_rate,
            sleep_weight_limit,
            sleep_fast_decay_rate,
        )
    }
    pub(crate) fn canonical_default() -> Self {
        Self {
            schema_version: SchemaVersions::CURRENT.learning.raw(),
            eligibility_decay: 0.95,
            base_learning_rate: 0.01,
            normalization_rate: 0.001,
            sleep_replay_rate: 0.25,
            receptor_profile: crate::PlasticityReceptorProfile::try_new([0.2, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5])
                .expect("canonical receptor profile is bounded"),
            action_candidate_credit_profile: Some(ActionCandidateCreditProfileV1::SignedChoiceReadouts),
            decoder_lifetime_rate_policy: None,
            fast_min: -2.0,
            fast_max: 2.0,
            sleep_staging_rate: 0.5,
            sleep_weight_limit: 4.0,
            sleep_fast_decay_rate: 0.5,
        }
    }
    copy_getters! {
        schema_version: u16, eligibility_decay: f32, base_learning_rate: f32, normalization_rate: f32,
        sleep_replay_rate: f32, receptor_profile: crate::PlasticityReceptorProfile,
        action_candidate_credit_profile: Option<ActionCandidateCreditProfileV1>,
        decoder_lifetime_rate_policy: Option<DecoderLifetimeRatePolicyV1>,
        sleep_staging_rate: f32, sleep_weight_limit: f32, sleep_fast_decay_rate: f32,
    }
    pub(crate) fn with_inherited_decoder_policies_from(mut self, src: &Self) -> Self {
        self.action_candidate_credit_profile = src.action_candidate_credit_profile;
        self.decoder_lifetime_rate_policy = src.decoder_lifetime_rate_policy;
        self
    }
    pub fn with_action_candidate_credit_profile(
        mut self,
        profile: ActionCandidateCreditProfileV1,
    ) -> ContractResult<Self> {
        self.action_candidate_credit_profile = Some(profile);
        self.validated()
    }
    pub const fn fast_bounds(&self) -> (f32, f32) {
        (self.fast_min, self.fast_max)
    }
}

impl Validate for PlasticityGenomeParameters {
    fn validate_contract(&self) -> ContractResult<()> {
        ensure_current_version(SchemaKind::Learning, self.schema_version)?;
        if let Some(p) = self.decoder_lifetime_rate_policy {
            p.validate_contract()?;
        }
        let vals = [
            self.eligibility_decay,
            self.base_learning_rate,
            self.normalization_rate,
            self.sleep_replay_rate,
            self.fast_min,
            self.fast_max,
            self.sleep_staging_rate,
            self.sleep_weight_limit,
            self.sleep_fast_decay_rate,
        ];
        bail_if!(vals.into_iter().any(|v| !v.is_finite()), ContractError::NonFiniteFloat);
        reject_if(
            !(0.0..=1.0).contains(&self.eligibility_decay)
                || !(0.0..=1.0).contains(&self.base_learning_rate)
                || self.base_learning_rate == 0.0
                || !(0.0..=1.0).contains(&self.normalization_rate)
                || !(0.0..=1.0).contains(&self.sleep_replay_rate)
                || !(-8.0..=8.0).contains(&self.fast_min)
                || !(-8.0..=8.0).contains(&self.fast_max)
                || self.fast_min >= self.fast_max
                || !(0.0..=1.0).contains(&self.sleep_staging_rate)
                || !(0.0..=8.0).contains(&self.sleep_weight_limit)
                || self.sleep_weight_limit == 0.0
                || !(0.0..=1.0).contains(&self.sleep_fast_decay_rate),
            ScalarOutOfRange,
        )
    }
}

impl PlasticityMask {
    pub fn scaffold_default() -> Self {
        Self {
            oja_enabled: true,
            hebbian_enabled: true,
            projection_masks: vec![ProjectionPlasticityMask {
                projection: ProjectionKey::new(LobeKind::TemporalPredictive, LobeKind::ActionPlanning),
                learning_rate_scale: NormalizedScalar(0.5),
                plasticity_enabled: true,
            }],
        }
    }
}
impl Validate for PlasticityMask {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_all(&self.projection_masks)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectionPlasticityMask {
    pub projection: ProjectionKey,
    pub learning_rate_scale: NormalizedScalar,
    pub plasticity_enabled: bool,
}
impl Validate for ProjectionPlasticityMask {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.learning_rate_scale)
    }
}

macro_rules! define_u8_enum {
    ($name:ident { $($variant:ident = $code:literal),+ $(,)? }) => {
        #[repr(u8)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name { $($variant = $code),+ }
        impl $name {
            pub const fn raw(self) -> u8 { self as u8 }
            pub fn try_from_raw(raw: u8) -> Result<Self, ContractError> {
                match raw { $($code => Ok(Self::$variant),)+ _ => Err(PhenotypeCompile) }
            }
        }
    };
}

define_u8_enum!(SensorChannelKind {
    Vision = 0, Hearing = 1, Touch = 2, Smell = 3, Taste = 4, Proprioception = 5, Interoception = 6, GlyphVision = 7,
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorLayoutGene {
    pub channels: Vec<SensorChannelGene>,
}

impl SensorLayoutGene {
    pub fn minimal_grounded() -> Self {
        Self {
            channels: [
                (SensorChannelKind::Interoception, 16, LobeKind::InteroceptiveMotivational),
                (SensorChannelKind::Vision, 64, LobeKind::PerceptualIntegration),
                (SensorChannelKind::Touch, 24, LobeKind::PerceptualIntegration),
                (SensorChannelKind::Smell, 16, LobeKind::PerceptualIntegration),
                (SensorChannelKind::Proprioception, 26, LobeKind::PerceptualIntegration),
            ]
            .into_iter()
            .map(|(kind, receptor_count, target_lobe)| SensorChannelGene {
                kind,
                receptor_count,
                target_lobe,
                enabled_at_maturation: 0,
            })
            .collect(),
        }
    }
}
impl Validate for SensorLayoutGene {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_all(&self.channels)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorChannelGene {
    pub kind: SensorChannelKind,
    pub receptor_count: u16,
    pub target_lobe: LobeKind,
    pub enabled_at_maturation: u8,
}

impl Validate for SensorChannelGene {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(self.receptor_count == 0 || self.enabled_at_maturation > 100, ScalarOutOfRange)
    }
}

define_u8_enum!(MotorAffordanceKind {
    Move = 0, Turn = 1, Eat = 2, Rest = 3, Interact = 4, Vocalize = 5, Write = 6, Gesture = 7, Reproduce = 8,
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotorAffordanceGene {
    pub kind: MotorAffordanceKind,
    pub enabled: bool,
    pub motor_lobe_units: u16,
    pub enabled_at_maturation: u8,
}

impl MotorAffordanceGene {
    pub fn minimal_grounded() -> Vec<Self> {
        [
            (MotorAffordanceKind::Move, 16, 0),
            (MotorAffordanceKind::Eat, 8, 0),
            (MotorAffordanceKind::Rest, 8, 0),
            (MotorAffordanceKind::Interact, 8, 20),
        ]
        .into_iter()
        .map(|(kind, motor_lobe_units, enabled_at_maturation)| Self {
            kind,
            enabled: true,
            motor_lobe_units,
            enabled_at_maturation,
        })
        .collect()
    }
}

impl Validate for MotorAffordanceGene {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if((self.enabled && self.motor_lobe_units == 0) || self.enabled_at_maturation > 100, ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MutationRates {
    pub point: NormalizedScalar,
    pub structural: NormalizedScalar,
    pub lobe_ratio: NormalizedScalar,
    pub density: NormalizedScalar,
    pub alpha: NormalizedScalar,
    pub endocrine: NormalizedScalar,
    pub developmental_schedule: NormalizedScalar,
}

impl MutationRates {
    pub const fn conservative_defaults() -> Self {
        Self {
            point: NormalizedScalar(0.01),
            structural: NormalizedScalar(0.002),
            lobe_ratio: NormalizedScalar(0.01),
            density: NormalizedScalar(0.01),
            alpha: NormalizedScalar(0.01),
            endocrine: NormalizedScalar(0.005),
            developmental_schedule: NormalizedScalar(0.002),
        }
    }
}

impl Validate for MutationRates {
    fn validate_contract(&self) -> ContractResult<()> {
        [
            self.point,
            self.structural,
            self.lobe_ratio,
            self.density,
            self.alpha,
            self.endocrine,
            self.developmental_schedule,
        ]
        .into_iter()
        .try_for_each(validate_normalized)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrossoverPolicy {
    pub enabled: bool,
    pub max_segments: u8,
    pub parent_mix_bias: NormalizedScalar,
}

impl CrossoverPolicy {
    pub const fn conservative_defaults() -> Self {
        Self { enabled: true, max_segments: 4, parent_mix_bias: NormalizedScalar(0.5) }
    }
}

impl Validate for CrossoverPolicy {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.parent_mix_bias)?;
        reject_if(self.enabled && self.max_segments == 0, ScalarOutOfRange)
    }
}

define_u8_enum!(DevelopmentStage { Hatchling = 0, Juvenile = 1, Adolescent = 2, Adult = 3, Elder = 4 });

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentalSchedule {
    pub milestones: Vec<DevelopmentalMilestone>,
    pub critical_periods: Vec<CriticalPeriod>,
    pub consolidation_cadence_ticks: u32,
    pub sleep_pressure_maturation_gate: NormalizedScalar,
}

impl DevelopmentalSchedule {
    pub fn standard(brain_class_id: BrainClassId) -> ContractResult<Self> {
        validate_known_brain_class(brain_class_id)?;
        Self {
            milestones: vec![
                DevelopmentalMilestone {
                    stage: DevelopmentStage::Hatchling,
                    begins_at: Tick(0),
                    maturation: NormalizedScalar(0.0),
                    target_brain_class_id: Some(brain_class_id),
                },
                DevelopmentalMilestone {
                    stage: DevelopmentStage::Juvenile,
                    begins_at: Tick(600),
                    maturation: NormalizedScalar(0.35),
                    target_brain_class_id: None,
                },
                DevelopmentalMilestone {
                    stage: DevelopmentStage::Adult,
                    begins_at: Tick(1_800),
                    maturation: NormalizedScalar(1.0),
                    target_brain_class_id: None,
                },
            ],
            critical_periods: vec![CriticalPeriod {
                lobe: LobeKind::TemporalPredictive,
                opens_at: Tick(100),
                closes_at: Tick(1_200),
                plasticity_bias: NormalizedScalar(0.8),
            }],
            consolidation_cadence_ticks: 900,
            sleep_pressure_maturation_gate: NormalizedScalar(0.25),
        }
        .validated()
    }
}

impl Validate for DevelopmentalSchedule {
    fn validate_contract(&self) -> ContractResult<()> {
        let (mut prev_tick, mut prev_mat) = (Tick(0), 0.0);
        for (i, m) in self.milestones.iter().enumerate() {
            if i > 0 {
                Tick::validate_monotonic(prev_tick, m.begins_at)?;
            }
            m.validate_contract()?;
            bail_if!(m.maturation.raw() < prev_mat, ScalarOutOfRange);
            prev_tick = m.begins_at;
            prev_mat = m.maturation.raw();
        }
        validate_all(&self.critical_periods)?;
        bail_if!(self.consolidation_cadence_ticks == 0, ScalarOutOfRange);
        validate_normalized(self.sleep_pressure_maturation_gate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentalMilestone {
    pub stage: DevelopmentStage,
    pub begins_at: Tick,
    pub maturation: NormalizedScalar,
    pub target_brain_class_id: Option<BrainClassId>,
}

impl Validate for DevelopmentalMilestone {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_normalized(self.maturation)?;
        if let Some(id) = self.target_brain_class_id {
            id.validate()?;
            validate_known_brain_class(id)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CriticalPeriod {
    pub lobe: LobeKind,
    pub opens_at: Tick,
    pub closes_at: Tick,
    pub plasticity_bias: NormalizedScalar,
}

impl Validate for CriticalPeriod {
    fn validate_contract(&self) -> ContractResult<()> {
        Tick::validate_monotonic(self.opens_at, self.closes_at)?;
        validate_normalized(self.plasticity_bias)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentState {
    pub genome_id: GenomeId,
    pub age_ticks: Tick,
    pub maturation: NormalizedScalar,
    pub enabled_lobes: Vec<LobeKind>,
    pub active_sensor_channels: Vec<SensorChannelKind>,
    pub active_motor_affordances: Vec<MotorAffordanceKind>,
    pub open_critical_periods: Vec<CriticalPeriod>,
    pub sleep_cycle_count: u32,
    pub consolidation_cycle_count: u32,
    pub last_sleep_tick: Option<Tick>,
}

impl DevelopmentState {
    pub fn new(genome_id: GenomeId, age_ticks: Tick, maturation: NormalizedScalar) -> Self {
        Self {
            genome_id,
            age_ticks,
            maturation,
            enabled_lobes: Vec::new(),
            active_sensor_channels: Vec::new(),
            active_motor_affordances: Vec::new(),
            open_critical_periods: Vec::new(),
            sleep_cycle_count: 0,
            consolidation_cycle_count: 0,
            last_sleep_tick: None,
        }
    }
    pub fn with_enabled_lobes<I: IntoIterator<Item = LobeKind>>(mut self, lobes: I) -> Self {
        self.enabled_lobes = lobes.into_iter().collect();
        self
    }
}

impl Validate for DevelopmentState {
    fn validate_contract(&self) -> ContractResult<()> {
        self.genome_id.validate()?;
        validate_normalized(self.maturation)?;
        validate_all(&self.open_critical_periods)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InheritancePolicy {
    pub inherited_deja_vu_enabled: bool,
    pub species_culture_priors_enabled: bool,
    pub lamarckian_weights_enabled: bool,
    pub inherit_lifetime_consolidation: bool,
}

impl Validate for InheritancePolicy {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(
            self.inherit_lifetime_consolidation && !self.lamarckian_weights_enabled,
            ContractError::LamarckianInheritanceRequiresOptIn,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightLayerKind {
    WGeneticFixed,
    WLifetimeConsolidated,
    HOperational,
    HShadow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightStorageSemantics {
    SharedSparseSpeciesTemplate,
    PerCreatureSparseLifetime,
    PerCreatureOperationalTrace,
    PerCreatureShadowTrace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightLayerDescriptor {
    pub layer: WeightLayerKind,
    pub brain_class_id: BrainClassId,
    pub max_active_synapses: u32,
    pub storage: WeightStorageSemantics,
    pub mutable_during_lifetime: bool,
    pub shared_species_template: bool,
}

impl WeightLayerDescriptor {
    fn validate_contract(&self) -> ContractResult<()> {
        self.brain_class_id.validate()?;
        validate_known_brain_class(self.brain_class_id)?;
        reject_if(self.max_active_synapses == 0, ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WGeneticFixed {
    pub descriptor: WeightLayerDescriptor,
    pub template_seed: u64,
}

impl WGeneticFixed {
    pub fn new(brain_class_id: BrainClassId, max_active_synapses: u32, template_seed: u64) -> ContractResult<Self> {
        Self {
            descriptor: WeightLayerDescriptor {
                layer: WeightLayerKind::WGeneticFixed,
                brain_class_id,
                max_active_synapses,
                storage: WeightStorageSemantics::SharedSparseSpeciesTemplate,
                mutable_during_lifetime: false,
                shared_species_template: true,
            },
            template_seed,
        }
        .validated()
    }
    pub const fn mutable_during_lifetime(&self) -> bool {
        self.descriptor.mutable_during_lifetime
    }
}

impl Validate for WGeneticFixed {
    fn validate_contract(&self) -> ContractResult<()> {
        self.descriptor.validate_contract()?;
        reject_if(self.template_seed == 0 || self.descriptor.mutable_during_lifetime, ContractError::InvalidId)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WLifetimeConsolidated {
    pub descriptor: WeightLayerDescriptor,
    pub consolidation_events: u64,
    pub last_l2_norm_delta: f32,
}

impl WLifetimeConsolidated {
    pub fn new(brain_class_id: BrainClassId, max_active_synapses: u32) -> ContractResult<Self> {
        Self {
            descriptor: WeightLayerDescriptor {
                layer: WeightLayerKind::WLifetimeConsolidated,
                brain_class_id,
                max_active_synapses,
                storage: WeightStorageSemantics::PerCreatureSparseLifetime,
                mutable_during_lifetime: true,
                shared_species_template: false,
            },
            consolidation_events: 0,
            last_l2_norm_delta: 0.0,
        }
        .validated()
    }
    pub fn record_consolidation(&mut self, delta: LifetimeConsolidationDelta) -> ContractResult<()> {
        delta.validate_contract()?;
        self.consolidation_events = self.consolidation_events.saturating_add(1);
        self.last_l2_norm_delta = delta.l2_norm_delta;
        Ok(())
    }
}

impl Validate for WLifetimeConsolidated {
    fn validate_contract(&self) -> ContractResult<()> {
        self.descriptor.validate_contract()?;
        validate_finite(self.last_l2_norm_delta)?;
        reject_if(self.last_l2_norm_delta < 0.0, ScalarOutOfRange)
    }
}

macro_rules! define_trace_layer {
    ($name:ident, $layer:ident, $storage:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        pub struct $name {
            pub descriptor: WeightLayerDescriptor,
        }
        impl $name {
            pub fn new(brain_class_id: BrainClassId, max_active_synapses: u32) -> Result<Self, ContractError> {
                let v = Self {
                    descriptor: WeightLayerDescriptor {
                        layer: WeightLayerKind::$layer,
                        brain_class_id,
                        max_active_synapses,
                        storage: WeightStorageSemantics::$storage,
                        mutable_during_lifetime: true,
                        shared_species_template: false,
                    },
                };
                v.validate_contract()?;
                Ok(v)
            }
        }
        impl Validate for $name {
            fn validate_contract(&self) -> Result<(), ContractError> {
                self.descriptor.validate_contract()
            }
        }
    };
}
define_trace_layer!(HOperational, HOperational, PerCreatureOperationalTrace);
define_trace_layer!(HShadow, HShadow, PerCreatureShadowTrace);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightSplitContract {
    pub genetic_fixed: WGeneticFixed,
    pub lifetime_consolidated: WLifetimeConsolidated,
    pub alpha_mask: AlphaMask,
    pub h_operational: HOperational,
    pub h_shadow: HShadow,
    pub max_active_tiles: u32,
}

impl WeightSplitContract {
    pub fn for_brain_class(
        brain_class_id: BrainClassId,
        max_active_synapses: u32,
        max_active_tiles: u32,
        template_seed: u64,
    ) -> ContractResult<Self> {
        bail_if!(max_active_tiles == 0, ScalarOutOfRange);
        Self {
            genetic_fixed: WGeneticFixed::new(brain_class_id, max_active_synapses, template_seed)?,
            lifetime_consolidated: WLifetimeConsolidated::new(brain_class_id, max_active_synapses)?,
            alpha_mask: AlphaMask::default_for_projection(NormalizedScalar(0.25)),
            h_operational: HOperational::new(brain_class_id, max_active_synapses)?,
            h_shadow: HShadow::new(brain_class_id, max_active_synapses)?,
            max_active_tiles,
        }
        .validated()
    }
}

impl Validate for WeightSplitContract {
    fn validate_contract(&self) -> ContractResult<()> {
        self.genetic_fixed.validate_contract()?;
        self.lifetime_consolidated.validate_contract()?;
        self.alpha_mask.validate_contract()?;
        self.h_operational.validate_contract()?;
        self.h_shadow.validate_contract()?;
        reject_if(self.max_active_tiles == 0, ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LifetimeConsolidationDelta {
    pub consolidated_synapses: u32,
    pub l2_norm_delta: f32,
}

impl Validate for LifetimeConsolidationDelta {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_finite(self.l2_norm_delta)?;
        reject_if(self.l2_norm_delta < 0.0, ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EffectiveWeightSample {
    pub genetic_fixed: f32,
    pub lifetime_consolidated: f32,
    pub alpha: NormalizedScalar,
    pub h_operational: f32,
}

fn validate_all<T: Validate>(values: &[T]) -> ContractResult<()> {
    values.iter().try_for_each(Validate::validate_contract)
}
fn validate_normalized(v: NormalizedScalar) -> ContractResult<()> {
    NormalizedScalar::new(v.raw()).map(|_| ())
}
fn validate_known_brain_class(id: BrainClassId) -> ContractResult<()> {
    use crate::BrainScaleTier as T;
    let known = [
        T::Nano512,
        T::Small1024,
        T::Standard2048,
        T::Large4096,
        T::Cognitive32768,
        T::Student131k,
        T::Ascended1M,
        T::Ascended5M,
    ]
    .into_iter()
    .any(|t| t.default_class_id() == id);
    reject_if(!known, ContractError::UnknownBrainClass)
}
fn derive_seed(species_seed: u64, brain_class_id: BrainClassId, salt: u64) -> u64 {
    let mut v = species_seed ^ (u64::from(brain_class_id.0) << 32) ^ salt;
    v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^= v >> 31;
    if v == 0 {
        1
    } else {
        v
    }
}
