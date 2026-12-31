//! Bounded sparse biochemical graphs and typed neural coupling.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{
    reject_if, BodyEventDelta, BodyState, ContractError,
    ContractError::{InvalidDecisionEvidence, InvalidGeneticBounds, InvalidId, NonFiniteFloat, ScalarOutOfRange},
    ContractResult, DriveSnapshot, EndocrineProfile, EndocrineSnapshot, HomeostaticSnapshot, Tick, Validate,
    MAX_BIOCHEMISTRY_CATCH_UP_STEPS,
};

pub const BIOCHEMICAL_GRAPH_SCHEMA_VERSION: u16 = 3;
pub const MAX_ACTIVE_CHEMICAL_SPECIES: usize = 32;
pub const MAX_ACTIVE_REACTIONS: usize = 128;
pub const MAX_ACTIVE_EMITTERS: usize = 64;
pub const MAX_ACTIVE_RECEPTORS: usize = 64;
pub const MAX_ACTIVE_NEUROEMITTERS: usize = 32;
pub const MAX_NEURAL_RECEPTOR_ACTIVATIONS: usize = 32;
pub const MAX_NEURAL_EMISSIONS: usize = 16;

const CONCENTRATION_ROUNDING_TOLERANCE: f64 = 1.0e-6;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChemicalSpeciesId(pub u16);

impl ChemicalSpeciesId {
    pub fn validate(self) -> ContractResult<()> {
        reject_if(self.0 == 0, InvalidId)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChemicalSpeciesKind {
    Material,
    Regulatory,
    ConstitutiveSignal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChemicalCompartment {
    Circulation,
    Neural,
    Gut,
    Organ(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChemicalSpecies {
    pub id: ChemicalSpeciesId,
    pub kind: ChemicalSpeciesKind,
    pub compartment: ChemicalCompartment,
    pub baseline: f32,
    pub decay_retention: f32,
    pub minimum: f32,
    pub maximum: f32,
}

impl ChemicalSpecies {
    fn expressed_baseline(self, developmental_expression: f32) -> f32 {
        match self.kind {
            ChemicalSpeciesKind::Material | ChemicalSpeciesKind::ConstitutiveSignal => self.baseline,
            ChemicalSpeciesKind::Regulatory => self.minimum + (self.baseline - self.minimum) * developmental_expression,
        }
    }
}

impl Validate for ChemicalSpecies {
    fn validate_contract(&self) -> ContractResult<()> {
        self.id.validate()?;
        validate_finite_values(&[self.baseline, self.decay_retention, self.minimum, self.maximum])?;
        reject_if(
            !(0.0..=1.0).contains(&self.decay_retention)
                || self.minimum < 0.0
                || self.minimum >= self.maximum
                || !(self.minimum..=self.maximum).contains(&self.baseline),
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StoichiometricTerm {
    pub species: ChemicalSpeciesId,
    pub amount: f32,
}

impl Validate for StoichiometricTerm {
    fn validate_contract(&self) -> ContractResult<()> {
        self.species.validate()?;
        validate_finite_values(&[self.amount])?;
        reject_if(self.amount <= 0.0, ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseReaction {
    pub reactants: Vec<StoichiometricTerm>,
    pub products: Vec<StoichiometricTerm>,
    pub rate: f32,
    pub rate_control: Option<ChemicalSpeciesId>,
}

impl Validate for SparseReaction {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.reactants.is_empty()
                || self.reactants.len() > 2
                || self.products.is_empty()
                || self.products.len() > 2,
            ScalarOutOfRange,
        );
        validate_finite_values(&[self.rate])?;
        bail_if!(!(0.0..=1.0).contains(&self.rate), ScalarOutOfRange);
        self.reactants.iter().chain(&self.products).try_for_each(Validate::validate_contract)?;
        if let Some(c) = self.rate_control {
            c.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BiochemicalSourceLocus {
    Basal,
    EnergyDeficit,
    Damage,
    TemperatureStress,
    Nutrition,
    SocialContact,
    SleepRecovery,
    MatingOpportunity,
    Awake,
    Sleeping,
    PlayerReward,
    PlayStimulation,
    PerceivedNovelty,
    Investigation,
    HealthDeficit,
    AwakeRestRecoveryV1,
    SocialDisapprovalV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmitterResponse {
    Analogue,
    Digital,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiochemicalEmitter {
    pub source: BiochemicalSourceLocus,
    pub target: ChemicalSpeciesId,
    pub cadence_ticks: u32,
    pub threshold: f32,
    pub gain: f32,
    pub response: EmitterResponse,
    pub inverted: bool,
    #[serde(default, skip_serializing_if = "zero_expression_floor")]
    pub developmental_expression_floor: f32,
}

fn zero_expression_floor(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}

impl Validate for BiochemicalEmitter {
    fn validate_contract(&self) -> ContractResult<()> {
        self.target.validate()?;
        validate_finite_values(&[self.threshold, self.gain, self.developmental_expression_floor])?;
        reject_if(
            self.cadence_ticks == 0
                || !(0.0..=1.0).contains(&self.threshold)
                || !(-1.0..=1.0).contains(&self.gain)
                || !(0.0..=1.0).contains(&self.developmental_expression_floor),
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DriveChannel {
    Hunger,
    Fatigue,
    Fear,
    Pain,
    Loneliness,
    Curiosity,
    BrainAtp,
    TemperatureStress,
    Reproductive,
    Extension0,
    Extension1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EndocrineChannel {
    Adrenaline,
    Cortisol,
    Dopamine,
    Oxytocin,
    Serotonin,
    Acetylcholine,
    LearningModulator,
    DevelopmentalHormone,
    SleepPressure,
    Extension0,
    Extension1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NeuralReceptorClass {
    InteroceptiveInput,
    RegionalExcitability,
    ProjectionGain,
    LocalThreshold,
    AttentionGate,
    PlasticityAppetitive,
    PlasticityAversive,
    StructuralGrowth,
    Sleep,
    Consolidation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BiochemicalTargetLocus {
    Drive(DriveChannel),
    Endocrine(EndocrineChannel),
    Neural(NeuralReceptorClass),
    Development(u8),
    Autonomic(u8),
    OrganEnergyUse,
    OrganRepair,
    LocomotorCapacity,
    SleepMetabolicRate,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiochemicalReceptor {
    pub source: ChemicalSpeciesId,
    pub target: BiochemicalTargetLocus,
    pub threshold: f32,
    pub gain: f32,
    #[serde(default, skip_serializing_if = "zero_expression_floor")]
    pub nominal: f32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub digital: bool,
}

impl Validate for BiochemicalReceptor {
    fn validate_contract(&self) -> ContractResult<()> {
        self.source.validate()?;
        validate_finite_values(&[self.threshold, self.gain, self.nominal])?;
        reject_if(
            !(0.0..=1.0).contains(&self.nominal)
                || !(0.0..=1.0).contains(&self.threshold)
                || !(-2.0..=2.0).contains(&self.gain),
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NeuralEmissionClass {
    RegionalArousal,
    PredictionResidual,
    MotorCommitment,
    UnresolvedGap,
    SocialState,
    ExecutiveSustain,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Neuroemitter {
    pub source: NeuralEmissionClass,
    pub target: ChemicalSpeciesId,
    pub threshold: f32,
    pub gain: f32,
}

impl Validate for Neuroemitter {
    fn validate_contract(&self) -> ContractResult<()> {
        self.target.validate()?;
        validate_finite_values(&[self.threshold, self.gain])?;
        reject_if(!(0.0..=1.0).contains(&self.threshold) || !(-1.0..=1.0).contains(&self.gain), ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralEmission {
    pub class: NeuralEmissionClass,
    pub activity: f32,
    pub confidence: f32,
}

impl NeuralEmission {
    pub fn new(class: NeuralEmissionClass, activity: f32, confidence: f32) -> ContractResult<Self> {
        Self { class, activity, confidence }.validated()
    }
}

impl Validate for NeuralEmission {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_unit_values(&[self.activity, self.confidence])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralEmissionFrame {
    pub schema_version: u16,
    pub source_tick: Tick,
    pub graph_epoch: u64,
    pub emissions: Vec<NeuralEmission>,
}

impl NeuralEmissionFrame {
    pub fn new(source_tick: Tick, graph_epoch: u64, emissions: Vec<NeuralEmission>) -> ContractResult<Self> {
        Self { schema_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION, source_tick, graph_epoch, emissions }.validated()
    }
}

impl Validate for NeuralEmissionFrame {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != BIOCHEMICAL_GRAPH_SCHEMA_VERSION
                || self.graph_epoch == 0
                || self.emissions.len() > MAX_NEURAL_EMISSIONS,
            InvalidDecisionEvidence,
        );
        self.emissions.iter().try_for_each(Validate::validate_contract)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralReceptorActivation {
    pub class: NeuralReceptorClass,
    pub signal: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralReceptorFrame {
    pub schema_version: u16,
    pub source_chemistry_version: u16,
    pub source_tick: Tick,
    pub activations: Vec<NeuralReceptorActivation>,
}

impl NeuralReceptorFrame {
    pub fn activation_for(&self, class: NeuralReceptorClass) -> f32 {
        self.activations.iter().find(|a| a.class == class).map_or(0.0, |a| a.signal)
    }
}

impl Validate for NeuralReceptorFrame {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != BIOCHEMICAL_GRAPH_SCHEMA_VERSION
                || self.source_chemistry_version != BIOCHEMICAL_GRAPH_SCHEMA_VERSION
                || self.activations.len() > MAX_NEURAL_RECEPTOR_ACTIVATIONS,
            InvalidDecisionEvidence,
        );
        let mut classes: Vec<_> = self.activations.iter().map(|a| a.class).collect();
        classes.sort();
        bail_if!(classes.windows(2).any(|p| p[0] == p[1]), InvalidDecisionEvidence);
        validate_unit_values(&self.activations.iter().map(|a| a.signal).collect::<Vec<_>>())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "BiochemicalPhenotypeWire")]
pub struct BiochemicalPhenotype {
    #[serde(default, skip_serializing_if = "crate::chemistry::BiologicalValueProfile::is_default")]
    value_profile: crate::chemistry::BiologicalValueProfile,
    schema_version: u16,
    species_budget: usize,
    reaction_budget: usize,
    species: Vec<ChemicalSpecies>,
    reactions: Vec<SparseReaction>,
    emitters: Vec<BiochemicalEmitter>,
    receptors: Vec<BiochemicalReceptor>,
    neuroemitters: Vec<Neuroemitter>,
    #[serde(skip)]
    compiled: Arc<CompiledBiochemistry>,
}

#[derive(Deserialize)]
struct BiochemicalPhenotypeWire {
    #[serde(default)]
    value_profile: crate::chemistry::BiologicalValueProfile,
    schema_version: u16,
    species_budget: usize,
    reaction_budget: usize,
    species: Vec<ChemicalSpecies>,
    reactions: Vec<SparseReaction>,
    emitters: Vec<BiochemicalEmitter>,
    receptors: Vec<BiochemicalReceptor>,
    neuroemitters: Vec<Neuroemitter>,
}

impl TryFrom<BiochemicalPhenotypeWire> for BiochemicalPhenotype {
    type Error = ContractError;
    fn try_from(w: BiochemicalPhenotypeWire) -> Result<Self, Self::Error> {
        let mut value = Self {
            value_profile: w.value_profile,
            schema_version: w.schema_version,
            species_budget: w.species_budget,
            reaction_budget: w.reaction_budget,
            species: w.species,
            reactions: w.reactions,
            emitters: w.emitters,
            receptors: w.receptors,
            neuroemitters: w.neuroemitters,
            compiled: Arc::default(),
        };
        value.compile()?;
        Ok(value)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
struct CompiledBiochemistry {
    reactions: Vec<Vec<ReactionParticipant>>,
    rate_controls: Vec<Option<usize>>,
    emitter_targets: Vec<usize>,
    neuroemitter_targets: Vec<usize>,
    receptor_groups: Vec<ReceptorGroup>,
    organ_energy_group: Option<usize>,
    organ_repair_group: Option<usize>,
    locomotor_capacity_group: Option<usize>,
    sleep_metabolic_group: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ReactionParticipant {
    index: usize,
    gross: f64,
    net: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct ReceptorGroup {
    target: BiochemicalTargetLocus,
    inputs: Vec<(usize, usize)>,
}

impl BiochemicalPhenotype {
    pub(crate) fn map_homologous_parameters(
        &self,
        other: &Self,
        mut map: impl FnMut(f32, f32, f32, f32, Option<f32>) -> ContractResult<f32>,
    ) -> ContractResult<Self> {
        self.validate_contract()?;
        other.validate_contract()?;
        let homologous = self.species.len() == other.species.len()
            && self.species.iter().zip(&other.species).all(|(a, b)| {
                a.id == b.id
                    && a.kind == b.kind
                    && a.compartment == b.compartment
                    && a.minimum == b.minimum
                    && a.maximum == b.maximum
            })
            && self.reactions.len() == other.reactions.len()
            && self.reactions.iter().zip(&other.reactions).all(|(a, b)| {
                a.rate_control == b.rate_control && a.reactants == b.reactants && a.products == b.products
            })
            && self.emitters.len() == other.emitters.len()
            && self.emitters.iter().zip(&other.emitters).all(|(a, b)| {
                a.source == b.source
                    && a.target == b.target
                    && a.cadence_ticks == b.cadence_ticks
                    && a.response == b.response
                    && a.inverted == b.inverted
            })
            && self.receptors.len() == other.receptors.len()
            && self
                .receptors
                .iter()
                .zip(&other.receptors)
                .all(|(a, b)| a.source == b.source && a.target == b.target && a.digital == b.digital)
            && self.neuroemitters.len() == other.neuroemitters.len()
            && self
                .neuroemitters
                .iter()
                .zip(&other.neuroemitters)
                .all(|(a, b)| a.source == b.source && a.target == b.target);
        let other = if homologous { other } else { self };
        let mut child = self.clone();
        for (a, b) in child.species.iter_mut().zip(&other.species) {
            a.baseline = map(a.baseline, b.baseline, a.minimum, a.maximum, None)?;
            a.decay_retention = map(a.decay_retention, b.decay_retention, 0.0, 1.0, Some(1.0))?;
        }
        for (a, b) in child.reactions.iter_mut().zip(&other.reactions) {
            a.rate = map(a.rate, b.rate, 0.0, 1.0, Some(0.0))?;
        }
        for (a, b) in child.emitters.iter_mut().zip(&other.emitters) {
            a.threshold = map(a.threshold, b.threshold, 0.0, 1.0, None)?;
            a.gain = map(a.gain, b.gain, -1.0, 1.0, Some(0.0))?;
            a.developmental_expression_floor =
                map(a.developmental_expression_floor, b.developmental_expression_floor, 0.0, 1.0, None)?;
        }
        for (a, b) in child.receptors.iter_mut().zip(&other.receptors) {
            a.threshold = map(a.threshold, b.threshold, 0.0, 1.0, None)?;
            a.gain = map(a.gain, b.gain, -2.0, 2.0, None)?;
            a.nominal = map(a.nominal, b.nominal, 0.0, 1.0, None)?;
        }
        for (a, b) in child.neuroemitters.iter_mut().zip(&other.neuroemitters) {
            a.threshold = map(a.threshold, b.threshold, 0.0, 1.0, None)?;
            a.gain = map(a.gain, b.gain, -1.0, 1.0, Some(0.0))?;
        }
        for (a, b) in child.value_profile.drives.iter_mut().zip(other.value_profile.drives) {
            *a = map(*a, b, -2.0, 2.0, None)?;
        }
        for (a, b) in child.value_profile.hormones.iter_mut().zip(other.value_profile.hormones) {
            *a = map(*a, b, -2.0, 2.0, None)?;
        }
        child.value_profile.energy = map(child.value_profile.energy, other.value_profile.energy, -2.0, 2.0, None)?;
        child.value_profile.injury = map(child.value_profile.injury, other.value_profile.injury, 0.0, 2.0, None)?;
        child.value_profile.disappointment =
            map(child.value_profile.disappointment, other.value_profile.disappointment, 0.0, 1.0, None)?;
        child.compile()?;
        Ok(child)
    }
    pub(crate) fn with_chromosome_traits(
        &self,
        body: &crate::BodyPhenotype,
        chemistry: &crate::ChemistryPhenotype,
        temperament: &crate::PredispositionPhenotype,
    ) -> ContractResult<Self> {
        self.apply_traits(body, chemistry, temperament, f32::exp2)
    }
    fn apply_traits(
        &self,
        body: &crate::BodyPhenotype,
        chemistry: &crate::ChemistryPhenotype,
        temperament: &crate::PredispositionPhenotype,
        exp2: impl Fn(f32) -> f32,
    ) -> ContractResult<Self> {
        use ids::*;
        let center = crate::ContinuousLocus::midpoint_value;
        let scale = |v: f32, r: f32| exp2(v - r);
        let stress = scale(chemistry.stress_baseline, center(0.18, 0.24));
        let reward = scale(chemistry.reward_sensitivity, center(0.50, 0.58));
        let bond = scale(chemistry.bonding_sensitivity, center(0.46, 0.54));
        let production = scale(chemistry.hormone_production, center(0.45, 0.52));
        let decay = scale(chemistry.hormone_decay, center(0.50, 0.57));
        let repr_ref = center(0.62, 0.69);
        let repr_delta = chemistry.reproductive_threshold - repr_ref;
        let repr_sens = scale(repr_ref, chemistry.reproductive_threshold);
        let temp_ref = center(0.47, 0.54);
        let temp_delta = body.temperature_tolerance - temp_ref;
        let temp_sens = scale(temp_ref, body.temperature_tolerance);
        let is_hormone = |id| {
            matches!(
                id,
                ADRENALINE
                    | CORTISOL
                    | DOPAMINE
                    | OXYTOCIN
                    | SEROTONIN
                    | ACETYLCHOLINE
                    | LEARNING_SIGNAL
                    | DEVELOPMENT_SIGNAL
                    | SLEEP_PRESSURE
            )
        };
        let mut result = self.clone();
        for c in &mut result.species {
            if c.kind != ChemicalSpeciesKind::Material {
                let g = match c.id {
                    FEAR | ADRENALINE | CORTISOL => stress,
                    LONELINESS | OXYTOCIN | SEROTONIN => bond,
                    CURIOSITY => scale(temperament.novelty_bias, center(0.45, 0.53)),
                    REPRODUCTIVE => repr_sens,
                    _ => 1.0,
                } * if is_hormone(c.id) { production } else { 1.0 };
                c.baseline = (c.baseline * g).clamp(c.minimum, c.maximum);
                c.decay_retention = c.decay_retention.powf(decay);
            }
        }
        for e in &mut result.emitters {
            let mut g = if is_hormone(e.target) { production } else { 1.0 };
            if matches!(e.target, ADRENALINE | CORTISOL | FEAR) {
                g *= stress;
            }
            if e.source == BiochemicalSourceLocus::SocialContact {
                g *= bond * scale(temperament.social_attention, center(0.42, 0.50));
            }
            if e.target == FEAR {
                g *= scale(temperament.hazard_aversion, center(0.58, 0.66));
            }
            if e.target == REPRODUCTIVE {
                e.threshold = (e.threshold + repr_delta * 0.5).clamp(0.0, 1.0);
                g *= repr_sens;
            }
            if e.source == BiochemicalSourceLocus::TemperatureStress {
                e.threshold = (e.threshold + temp_delta * 0.5).clamp(0.0, 1.0);
                g *= temp_sens;
            }
            e.gain = (e.gain * g).clamp(-1.0, 1.0);
        }
        for e in &mut result.neuroemitters {
            if is_hormone(e.target) {
                e.gain = (e.gain * production).clamp(-1.0, 1.0);
            }
        }
        for r in &mut result.receptors {
            match r.target {
                BiochemicalTargetLocus::Drive(DriveChannel::Hunger) => {
                    r.threshold = (r.threshold + (chemistry.hunger_threshold - center(0.38, 0.44))).clamp(0.0, 1.0);
                    r.gain = (r.gain * scale(temperament.food_attraction, center(0.54, 0.62))).clamp(-2.0, 2.0);
                }
                BiochemicalTargetLocus::Drive(DriveChannel::Fatigue) => {
                    r.threshold = (r.threshold + (chemistry.fatigue_threshold - center(0.66, 0.72))).clamp(0.0, 1.0);
                }
                BiochemicalTargetLocus::Drive(DriveChannel::Fear) => {
                    r.gain = (r.gain * scale(temperament.hazard_aversion, center(0.58, 0.66))).clamp(-2.0, 2.0);
                }
                BiochemicalTargetLocus::Drive(DriveChannel::TemperatureStress) => {
                    r.threshold = (r.threshold + temp_delta * 0.5).clamp(0.0, 1.0);
                    r.gain = (r.gain * temp_sens).clamp(-2.0, 2.0);
                }
                BiochemicalTargetLocus::Drive(DriveChannel::Reproductive) => {
                    r.threshold = (r.threshold + repr_delta * 0.5).clamp(0.0, 1.0);
                    let gs = if repr_delta > 0.0 { 1.0 / (1.0 - (repr_delta * 0.5).min(0.45)) } else { repr_sens };
                    r.gain = (r.gain * gs).clamp(-2.0, 2.0);
                }
                BiochemicalTargetLocus::Neural(NeuralReceptorClass::PlasticityAppetitive) => {
                    r.gain = (r.gain * reward).clamp(-2.0, 2.0);
                }
                _ => {}
            }
        }
        result.compile()?;
        Ok(result)
    }
    pub fn matches_expressed(&self, other: &Self) -> bool {
        self.matches_graph(other, None)
    }
    pub(crate) fn matches_rounded_products(
        &self,
        inherited: &Self,
        expressed: &crate::CreaturePhenotype,
    ) -> ContractResult<bool> {
        let native = &expressed.chemistry.biochemical;
        if native.emitters.len() != inherited.emitters.len() || native.species.len() != inherited.species.len() {
            return Ok(false);
        }
        let bound = |step: fn(f32) -> f32| {
            inherited.apply_traits(&expressed.body, &expressed.chemistry, &expressed.predisposition, |d| {
                let nearest = f64::from(d).exp2() as f32;
                if d.fract() == 0.0 {
                    nearest
                } else {
                    step(nearest)
                }
            })
        };
        let (lower, upper) = (bound(f32::next_down)?, bound(f32::next_up)?);
        Ok(self.matches_graph(&expressed.chemistry.biochemical, Some((&lower, &upper))))
    }
    fn matches_graph(&self, other: &Self, bounds: Option<(&Self, &Self)>) -> bool {
        let within = |v: f32, a: f32, b: f32| (a.min(b)..=a.max(b)).contains(&v);
        let ulps = |a: f32, b: f32| {
            a == b
                || (a.is_finite()
                    && b.is_finite()
                    && a.is_sign_negative() == b.is_sign_negative()
                    && a.to_bits().abs_diff(b.to_bits()) <= 4)
        };
        self.value_profile == other.value_profile
            && self.schema_version == other.schema_version
            && self.species_budget == other.species_budget
            && self.reaction_budget == other.reaction_budget
            && self.reactions == other.reactions
            && self.compiled == other.compiled
            && self.species.len() == other.species.len()
            && self.species.iter().zip(&other.species).enumerate().all(|(i, (a, b))| {
                a.id == b.id
                    && a.kind == b.kind
                    && a.compartment == b.compartment
                    && a.minimum == b.minimum
                    && a.maximum == b.maximum
                    && (ulps(a.baseline, b.baseline)
                        || bounds
                            .is_some_and(|(lo, hi)| within(a.baseline, lo.species[i].baseline, hi.species[i].baseline)))
                    && ulps(a.decay_retention, b.decay_retention)
            })
            && self.emitters.len() == other.emitters.len()
            && self.emitters.iter().zip(&other.emitters).enumerate().all(|(i, (a, b))| {
                a.source == b.source
                    && a.target == b.target
                    && a.cadence_ticks == b.cadence_ticks
                    && a.threshold == b.threshold
                    && a.response == b.response
                    && a.inverted == b.inverted
                    && a.developmental_expression_floor == b.developmental_expression_floor
                    && (ulps(a.gain, b.gain)
                        || bounds.is_some_and(|(lo, hi)| within(a.gain, lo.emitters[i].gain, hi.emitters[i].gain)))
            })
            && self.receptors.len() == other.receptors.len()
            && self.receptors.iter().zip(&other.receptors).all(|(a, b)| {
                a.source == b.source
                    && a.target == b.target
                    && a.threshold == b.threshold
                    && a.nominal == b.nominal
                    && a.digital == b.digital
                    && ulps(a.gain, b.gain)
            })
            && self.neuroemitters.len() == other.neuroemitters.len()
            && self.neuroemitters.iter().zip(&other.neuroemitters).all(|(a, b)| {
                a.source == b.source && a.target == b.target && a.threshold == b.threshold && ulps(a.gain, b.gain)
            })
    }
    copy_getters! {
        value_profile: crate::chemistry::BiologicalValueProfile,
        species_budget: usize,
        reaction_budget: usize,
    }
    slice_getters! {
        species: &[ChemicalSpecies],
        reactions: &[SparseReaction],
        emitters: &[BiochemicalEmitter],
        receptors: &[BiochemicalReceptor],
        neuroemitters: &[Neuroemitter],
    }
    fn mutate_compile(&self, f: impl FnOnce(&mut Self) -> ContractResult<()>) -> ContractResult<Self> {
        let mut value = self.clone();
        f(&mut value)?;
        value.compile()?;
        Ok(value)
    }
    pub(crate) fn with_value_profile(&self, profile: crate::chemistry::BiologicalValueProfile) -> ContractResult<Self> {
        self.mutate_compile(|v| {
            v.value_profile = profile;
            Ok(())
        })
    }
    pub(crate) fn with_reaction_rate(&self, idx: usize, rate: f32) -> ContractResult<Self> {
        self.mutate_compile(|v| {
            v.reactions.get_mut(idx).ok_or(InvalidGeneticBounds)?.rate = rate;
            Ok(())
        })
    }
    pub(crate) fn with_emitter_expression_floor(&self, idx: usize, floor: f32) -> ContractResult<Self> {
        self.mutate_compile(|v| {
            v.emitters.get_mut(idx).ok_or(InvalidGeneticBounds)?.developmental_expression_floor = floor;
            Ok(())
        })
    }
    pub(crate) fn with_emitter_gain(&self, idx: usize, gain: f32) -> ContractResult<Self> {
        self.mutate_compile(|v| {
            v.emitters.get_mut(idx).ok_or(InvalidGeneticBounds)?.gain = gain;
            Ok(())
        })
    }
    pub(crate) fn with_receptor_nominal(&self, idx: usize, nominal: f32) -> ContractResult<Self> {
        self.mutate_compile(|v| {
            v.receptors.get_mut(idx).ok_or(InvalidGeneticBounds)?.nominal = nominal;
            Ok(())
        })
    }
    fn compile(&mut self) -> ContractResult<()> {
        self.validate_contract()?;
        let mut compiled = CompiledBiochemistry::default();
        for reaction in &self.reactions {
            let mut participants: Vec<ReactionParticipant> = Vec::with_capacity(4);
            for (terms, sign) in [(&reaction.reactants, -1.0), (&reaction.products, 1.0)] {
                for term in terms {
                    let index = self.species_index(term.species).ok_or(InvalidId)?;
                    let slot = participants.iter().position(|r| r.index == index).unwrap_or_else(|| {
                        participants.push(ReactionParticipant { index, gross: 0.0, net: 0.0 });
                        participants.len() - 1
                    });
                    participants[slot].net += sign * f64::from(term.amount);
                    if sign < 0.0 {
                        participants[slot].gross += f64::from(term.amount);
                    }
                }
            }
            participants.sort_by_key(|r| r.index);
            compiled.reactions.push(participants);
            compiled.rate_controls.push(reaction.rate_control.map(|id| self.species_index(id).unwrap()));
        }
        compiled.emitter_targets = self.emitters.iter().map(|r| self.species_index(r.target).unwrap()).collect();
        compiled.neuroemitter_targets =
            self.neuroemitters.iter().map(|r| self.species_index(r.target).unwrap()).collect();
        for (index, r) in self.receptors.iter().enumerate() {
            let slot = compiled.receptor_groups.iter().position(|g| g.target == r.target).unwrap_or_else(|| {
                compiled.receptor_groups.push(ReceptorGroup { target: r.target, inputs: Vec::new() });
                compiled.receptor_groups.len() - 1
            });
            compiled.receptor_groups[slot].inputs.push((index, self.species_index(r.source).unwrap()));
            match r.target {
                BiochemicalTargetLocus::OrganEnergyUse => compiled.organ_energy_group = Some(slot),
                BiochemicalTargetLocus::OrganRepair => compiled.organ_repair_group = Some(slot),
                BiochemicalTargetLocus::LocomotorCapacity => compiled.locomotor_capacity_group = Some(slot),
                BiochemicalTargetLocus::SleepMetabolicRate => compiled.sleep_metabolic_group = Some(slot),
                _ => {}
            }
        }
        self.compiled = Arc::new(compiled);
        Ok(())
    }
    pub(crate) fn with_waking_recovery(mut self) -> ContractResult<Self> {
        use ids::*;
        self.emitters.retain(|r| {
            r.target != SLEEP_STATE
                && !((r.target == FATIGUE && r.source == BiochemicalSourceLocus::EnergyDeficit)
                    || (r.source == BiochemicalSourceLocus::SleepRecovery && r.target == BRAIN_ATP)
                    || (r.source == BiochemicalSourceLocus::Awake && matches!(r.target, FATIGUE | SLEEP_PRESSURE)))
        });
        for r in &mut self.emitters {
            if r.source == BiochemicalSourceLocus::EnergyDeficit && r.target == BRAIN_ATP {
                r.gain = -0.02;
            }
        }
        self.species.retain(|r| r.id != SLEEP_STATE);
        self.species.push(regulatory(SLEEP_STATE, 0.0, 0.0));
        self.species.sort_by_key(|r| r.id);
        let mut sleeping = emitter(BiochemicalSourceLocus::Sleeping, SLEEP_STATE, 1.0);
        sleeping.developmental_expression_floor = 1.0;
        self.emitters.push(sleeping);
        for id in [FATIGUE, SLEEP_PRESSURE] {
            self.species.iter_mut().find(|r| r.id == id).ok_or(InvalidGeneticBounds)?.decay_retention = 0.99995;
            self.emitters.push(emitter(BiochemicalSourceLocus::Awake, id, 0.00007));
        }
        self.receptors.retain(|r| {
            !matches!(r.target, BiochemicalTargetLocus::LocomotorCapacity | BiochemicalTargetLocus::SleepMetabolicRate)
        });
        self.receptors.push(receptor(FATIGUE, BiochemicalTargetLocus::LocomotorCapacity, -1.0, 1.0));
        self.receptors.push(receptor(SLEEP_STATE, BiochemicalTargetLocus::SleepMetabolicRate, -0.9, 1.0));
        self.receptors.sort_by_key(|r| (target_order(r.target), r.source));
        self.compile()?;
        Ok(self)
    }
    pub(crate) fn with_recovery_timescale_v1(mut self) -> ContractResult<Self> {
        for (target, gain) in [(ids::FATIGUE, 0.0012), (ids::SLEEP_PRESSURE, 0.0006)] {
            let rows: Vec<_> = self
                .emitters
                .iter()
                .filter(|r| r.source == BiochemicalSourceLocus::Awake && r.target == target)
                .collect();
            let [row] = rows.as_slice() else {
                return Err(InvalidGeneticBounds);
            };
            bail_if!(
                row.cadence_ticks != 1
                    || row.threshold != 0.0
                    || row.response != EmitterResponse::Analogue
                    || row.inverted
                    || row.developmental_expression_floor != 0.0
                    || row.gain <= 0.0,
                InvalidGeneticBounds,
            );
            self.emitters
                .iter_mut()
                .find(|r| r.source == BiochemicalSourceLocus::Awake && r.target == target)
                .ok_or(InvalidGeneticBounds)?
                .gain = gain;
        }
        self.compile()?;
        Ok(self)
    }
    pub(crate) fn with_awake_rest_recovery_v1(mut self) -> ContractResult<Self> {
        bail_if!(
            self.emitters.iter().any(|r| r.source == BiochemicalSourceLocus::AwakeRestRecoveryV1),
            InvalidGeneticBounds
        );
        self.emitters.push(emitter(BiochemicalSourceLocus::AwakeRestRecoveryV1, ids::FATIGUE, -0.70));
        self.compile()?;
        Ok(self)
    }
    pub fn supports_awake_rest_recovery_v1(&self) -> bool {
        let mut rows = self.emitters.iter().filter(|r| r.source == BiochemicalSourceLocus::AwakeRestRecoveryV1);
        rows.next() == Some(&emitter(BiochemicalSourceLocus::AwakeRestRecoveryV1, ids::FATIGUE, -0.70))
            && rows.next().is_none()
    }
    pub(crate) fn with_health_distress(mut self) -> ContractResult<Self> {
        self.emitters.retain(|r| !(r.source == BiochemicalSourceLocus::HealthDeficit && r.target == ids::PAIN));
        let mut d = emitter(BiochemicalSourceLocus::HealthDeficit, ids::PAIN, 0.1);
        d.threshold = 0.4;
        d.developmental_expression_floor = 1.0;
        self.emitters.push(d);
        self.compile()?;
        Ok(self)
    }
    pub(crate) fn with_play_stimulation(mut self) -> ContractResult<Self> {
        let boredom = ids::BOREDOM;
        self.species.retain(|r| r.id != boredom);
        self.species.push(regulatory(boredom, 0.0, 1.0));
        self.species.sort_by_key(|r| r.id);
        self.emitters.retain(|r| r.target != boredom);
        for (src, gain) in [(BiochemicalSourceLocus::Awake, 0.0002), (BiochemicalSourceLocus::PlayStimulation, -0.2)] {
            self.emitters
                .push(BiochemicalEmitter { developmental_expression_floor: 1.0, ..emitter(src, boredom, gain) });
        }
        self.receptors.retain(|r| r.target != BiochemicalTargetLocus::Drive(DriveChannel::Extension0));
        self.receptors.push(drive_receptor(boredom, DriveChannel::Extension0));
        self.value_profile.drives[9] = -0.08;
        self.emitters.retain(|r| {
            !matches!(r.source, BiochemicalSourceLocus::PerceivedNovelty | BiochemicalSourceLocus::Investigation)
        });
        for (src, gain) in
            [(BiochemicalSourceLocus::PerceivedNovelty, 0.016), (BiochemicalSourceLocus::Investigation, -0.08)]
        {
            self.emitters
                .push(BiochemicalEmitter { developmental_expression_floor: 1.0, ..emitter(src, ids::CURIOSITY, gain) });
        }
        self.receptors.sort_by_key(|r| (target_order(r.target), r.source));
        self.compile()?;
        Ok(self)
    }
    fn norn_retention(codon: u8) -> f32 {
        if codon == 0 {
            return 0.0;
        }
        let seconds = 0.2 * 2.2_f64.powf(32.0 * f64::from(codon) / 255.0);
        0.5_f64.powf(1.0 / (seconds * f64::from(crate::WORLD_TICKS_PER_SECOND))) as f32
    }
    pub(crate) fn calibrate_continuous_signals(&mut self) -> ContractResult<()> {
        use ids::*;
        use BiochemicalSourceLocus as Source;
        let tick_rate = crate::WORLD_TICKS_PER_SECOND as f32;
        let dose =
            |amount: f32, interval: f32, clock: f32| (amount / 255.0) * (clock / 255.0) * 5.0 / (interval * tick_rate);
        for row in &mut self.species {
            let codon = match row.id {
                HUNGER => {
                    row.kind = ChemicalSpeciesKind::ConstitutiveSignal;
                    row.baseline = (33.0 + 13.0 + 33.0) / 255.0;
                    255
                }
                BOREDOM => {
                    row.kind = ChemicalSpeciesKind::ConstitutiveSignal;
                    row.baseline = 90.0 / 255.0;
                    255
                }
                FATIGUE | SLEEP_PRESSURE => 255,
                PAIN => 52,
                FEAR => 66,
                LONELINESS => 64,
                REPRODUCTIVE => 46,
                ADRENALINE => 54,
                CORTISOL => 79,
                DOPAMINE | LEARNING_SIGNAL | PRAISE => 4,
                _ => continue,
            };
            row.decay_retention = Self::norn_retention(codon);
        }
        let loss = |codon| 1.0 - Self::norn_retention(codon);
        if !self.species.iter().any(|s| s.id == MATING_INHIBITOR) {
            self.species.push(regulatory(MATING_INHIBITOR, 0.0, Self::norn_retention(32)));
            self.species.sort_by_key(|r| r.id);
            let contact_ticks = 3.0 * tick_rate / (5.0 * (128.0 / 255.0));
            self.reactions.push(SparseReaction {
                reactants: vec![term(MATING_INHIBITOR, 1.0), term(REPRODUCTIVE, contact_ticks)],
                products: vec![term(MATING_INHIBITOR, 1.0)],
                rate: 1.0,
                rate_control: None,
            });
        }
        for r in &mut self.emitters {
            match (r.source, r.target) {
                (Source::Nutrition, HUNGER | DOPAMINE) => r.developmental_expression_floor = 1.0,
                (Source::EnergyDeficit, HUNGER) => {
                    r.threshold = 0.20;
                    r.gain = dose(2.0, 12.0, 255.0) / (1.0 - r.threshold);
                }
                (Source::Awake, LONELINESS) => r.gain = dose(1.0, 10.0, 255.0) * r.cadence_ticks as f32,
                (Source::Awake, FATIGUE | SLEEP_PRESSURE) => r.gain = dose(4.0, 35.0, 128.0),
                (Source::Awake, BOREDOM) => r.gain = dose(1.0, 8.0, 128.0),
                (Source::SleepRecovery, FATIGUE | SLEEP_PRESSURE) => r.gain = -0.035,
                (Source::HealthDeficit, PAIN) => r.gain = 2.5 * loss(52),
                (Source::TemperatureStress, TEMPERATURE) => r.gain = 0.06,
                (Source::TemperatureStress, CORTISOL) => {
                    r.threshold = 0.15;
                    r.gain = 0.75 * loss(79);
                }
                _ => {}
            }
        }
        self.emitters.retain(|r| !(r.source == Source::Basal && r.target == HUNGER));
        self.emitters.push(emitter(Source::Basal, HUNGER, 2.0 * dose(2.0, 30.0, 128.0) + dose(2.0, 35.0, 128.0)));
        for r in &mut self.neuroemitters {
            match (r.source, r.target) {
                (NeuralEmissionClass::RegionalArousal, ADRENALINE) => r.gain = 0.25 * loss(54),
                (NeuralEmissionClass::PredictionResidual, ADRENALINE) => r.gain = 0.40 * loss(54),
                (NeuralEmissionClass::MotorCommitment, ACETYLCHOLINE) => r.gain = 0.01,
                (NeuralEmissionClass::ExecutiveSustain, ACETYLCHOLINE) => r.gain = 0.015,
                (NeuralEmissionClass::SocialState, OXYTOCIN) => r.gain = 0.012,
                _ => {}
            }
        }
        self.compile()
    }
    pub(crate) fn with_social_disapproval_v1(mut self) -> ContractResult<Self> {
        self.emitters.retain(|r| r.source != BiochemicalSourceLocus::SocialDisapprovalV1);
        for (target, gain) in [(ids::FEAR, 0.12), (ids::CORTISOL, 0.15)] {
            self.emitters.push(BiochemicalEmitter {
                developmental_expression_floor: 1.0,
                ..emitter(BiochemicalSourceLocus::SocialDisapprovalV1, target, gain)
            });
        }
        self.compile()?;
        Ok(self)
    }
    pub(crate) fn with_player_reward(mut self) -> ContractResult<Self> {
        for r in &mut self.emitters {
            if r.source == BiochemicalSourceLocus::SocialContact {
                r.developmental_expression_floor = 1.0;
            }
        }
        let praise = ids::PRAISE;
        self.species.retain(|r| r.id != praise);
        self.species.push(regulatory(praise, 0.0, 0.25));
        self.species.sort_by_key(|r| r.id);
        self.emitters.retain(|r| r.source != BiochemicalSourceLocus::PlayerReward || r.target != praise);
        self.emitters.push(BiochemicalEmitter {
            developmental_expression_floor: 1.0,
            ..emitter(BiochemicalSourceLocus::PlayerReward, praise, 0.6)
        });
        self.receptors.retain(|r| r.target != BiochemicalTargetLocus::Endocrine(EndocrineChannel::Extension0));
        self.receptors.push(endocrine_receptor(praise, EndocrineChannel::Extension0));
        self.value_profile.hormones[9] = 0.3;
        self.receptors.sort_by_key(|r| (target_order(r.target), r.source));
        self.compile()?;
        Ok(self)
    }
    pub(crate) fn early_mammal_reference(endocrine: EndocrineProfile, brain_atp_baseline: f32) -> ContractResult<Self> {
        use ids::*;
        use BiochemicalSourceLocus as S;
        let d = DriveSnapshot { brain_atp: brain_atp_baseline, ..DriveSnapshot::baseline() };
        let h = endocrine.baseline;
        let (dd, hd) =
            (1.0 - endocrine.parameters.drive_decay_per_update, 1.0 - endocrine.parameters.hormone_decay_per_update);
        let mut species = vec![
            regulatory(HUNGER, d.hunger, dd),
            regulatory(FATIGUE, d.fatigue, dd),
            regulatory(FEAR, d.fear, dd),
            regulatory(PAIN, d.pain, dd),
            regulatory(LONELINESS, d.loneliness, 0.99995),
            regulatory(CURIOSITY, d.curiosity, dd),
            material(BRAIN_ATP, d.brain_atp, dd),
            regulatory(TEMPERATURE, d.temperature_stress, dd),
            regulatory(REPRODUCTIVE, d.reproductive_drive, dd),
            regulatory(ADRENALINE, h.adrenaline, hd),
            regulatory(CORTISOL, h.cortisol, hd),
            regulatory(DOPAMINE, h.dopamine, hd),
            regulatory(OXYTOCIN, h.oxytocin, hd),
            regulatory(SEROTONIN, h.serotonin, hd),
            regulatory(ACETYLCHOLINE, h.acetylcholine, hd),
            regulatory(LEARNING_SIGNAL, h.learning_modulator, hd),
            regulatory(DEVELOPMENT_SIGNAL, h.developmental_hormone, hd),
            regulatory(SLEEP_PRESSURE, h.sleep_pressure, hd),
            material(NUTRIENT, 0.0, 0.5),
        ];
        species.sort_by_key(|r| r.id);
        let reactions = vec![SparseReaction {
            reactants: vec![term(NUTRIENT, 1.0)],
            products: vec![term(BRAIN_ATP, 1.0)],
            rate: 0.5,
            rate_control: None,
        }];
        let mut emitters: Vec<_> = [
            (S::EnergyDeficit, HUNGER, 0.18),
            (S::EnergyDeficit, FATIGUE, 0.12),
            (S::EnergyDeficit, BRAIN_ATP, -0.12),
            (S::Damage, PAIN, 0.80),
            (S::Damage, FEAR, 0.35),
            (S::Damage, ADRENALINE, 0.55),
            (S::Damage, CORTISOL, 0.65),
            (S::Nutrition, NUTRIENT, 0.80),
            (S::Nutrition, HUNGER, -0.30),
            (S::Nutrition, DOPAMINE, 0.12),
            (S::Nutrition, DEVELOPMENT_SIGNAL, 0.08),
            (S::PlayerReward, DOPAMINE, 0.18),
            (S::SocialContact, LONELINESS, -0.60),
            (S::SocialContact, OXYTOCIN, 0.45),
            (S::SocialContact, SEROTONIN, 0.12),
            (S::SleepRecovery, FATIGUE, -0.70),
            (S::SleepRecovery, PAIN, -0.45),
            (S::SleepRecovery, SLEEP_PRESSURE, -0.75),
            (S::SleepRecovery, BRAIN_ATP, 0.30),
            (S::TemperatureStress, TEMPERATURE, 0.30),
            (S::TemperatureStress, CORTISOL, 0.20),
            (S::MatingOpportunity, REPRODUCTIVE, 0.85),
        ]
        .into_iter()
        .map(|(s, t, g)| emitter(s, t, g))
        .collect();
        emitters.push(BiochemicalEmitter {
            cadence_ticks: crate::BiochemistryCadence::early_mammal().metabolism_ticks,
            ..emitter(S::Awake, LONELINESS, endocrine.parameters.loneliness_drift_per_update)
        });
        let mut receptors = vec![
            drive_receptor(HUNGER, DriveChannel::Hunger),
            drive_receptor(FATIGUE, DriveChannel::Fatigue),
            drive_receptor(FEAR, DriveChannel::Fear),
            drive_receptor(PAIN, DriveChannel::Pain),
            drive_receptor(LONELINESS, DriveChannel::Loneliness),
            drive_receptor(CURIOSITY, DriveChannel::Curiosity),
            drive_receptor(BRAIN_ATP, DriveChannel::BrainAtp),
            drive_receptor(TEMPERATURE, DriveChannel::TemperatureStress),
            drive_receptor(REPRODUCTIVE, DriveChannel::Reproductive),
            endocrine_receptor(ADRENALINE, EndocrineChannel::Adrenaline),
            endocrine_receptor(CORTISOL, EndocrineChannel::Cortisol),
            endocrine_receptor(DOPAMINE, EndocrineChannel::Dopamine),
            endocrine_receptor(OXYTOCIN, EndocrineChannel::Oxytocin),
            endocrine_receptor(SEROTONIN, EndocrineChannel::Serotonin),
            endocrine_receptor(ACETYLCHOLINE, EndocrineChannel::Acetylcholine),
            endocrine_receptor(LEARNING_SIGNAL, EndocrineChannel::LearningModulator),
            endocrine_receptor(DEVELOPMENT_SIGNAL, EndocrineChannel::DevelopmentalHormone),
            endocrine_receptor(SLEEP_PRESSURE, EndocrineChannel::SleepPressure),
            neural_receptor(ADRENALINE, NeuralReceptorClass::RegionalExcitability, 1.0),
            neural_receptor(CORTISOL, NeuralReceptorClass::PlasticityAversive, 1.0),
            neural_receptor(DOPAMINE, NeuralReceptorClass::PlasticityAppetitive, 1.0),
            neural_receptor(ACETYLCHOLINE, NeuralReceptorClass::AttentionGate, 1.0),
            neural_receptor(SLEEP_PRESSURE, NeuralReceptorClass::Sleep, 1.0),
            neural_receptor(SEROTONIN, NeuralReceptorClass::Consolidation, 1.0),
            receptor(BRAIN_ATP, BiochemicalTargetLocus::OrganEnergyUse, 0.75, 0.25),
            receptor(PAIN, BiochemicalTargetLocus::OrganRepair, 0.02, 0.0),
        ];
        receptors.sort_by_key(|r| (target_order(r.target), r.source));
        let neuroemitters = [
            (NeuralEmissionClass::RegionalArousal, ADRENALINE, 0.15),
            (NeuralEmissionClass::PredictionResidual, ADRENALINE, 0.25),
            (NeuralEmissionClass::PredictionResidual, LEARNING_SIGNAL, 0.20),
            (NeuralEmissionClass::MotorCommitment, ACETYLCHOLINE, 0.10),
            (NeuralEmissionClass::SocialState, OXYTOCIN, 0.20),
            (NeuralEmissionClass::ExecutiveSustain, ACETYLCHOLINE, 0.15),
        ]
        .into_iter()
        .map(|(source, target, gain)| Neuroemitter { source, target, threshold: 0.0, gain })
        .collect();
        let mut value = Self {
            schema_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
            species_budget: MAX_ACTIVE_CHEMICAL_SPECIES,
            reaction_budget: MAX_ACTIVE_REACTIONS,
            species,
            reactions,
            emitters,
            receptors,
            neuroemitters,
            value_profile: crate::chemistry::BiologicalValueProfile::default(),
            compiled: Arc::default(),
        };
        value.compile()?;
        Ok(value)
    }
    fn species_index(&self, id: ChemicalSpeciesId) -> Option<usize> {
        self.species.binary_search_by_key(&id, |r| r.id).ok()
    }
}

impl Validate for BiochemicalPhenotype {
    fn validate_contract(&self) -> ContractResult<()> {
        self.value_profile.validate_contract()?;
        bail_if!(
            self.schema_version != BIOCHEMICAL_GRAPH_SCHEMA_VERSION
                || self.species.is_empty()
                || self.species.len() > self.species_budget
                || self.species_budget > MAX_ACTIVE_CHEMICAL_SPECIES
                || self.reactions.len() > self.reaction_budget
                || self.reaction_budget > MAX_ACTIVE_REACTIONS
                || self.emitters.len() > MAX_ACTIVE_EMITTERS
                || self.receptors.len() > MAX_ACTIVE_RECEPTORS
                || self.neuroemitters.len() > MAX_ACTIVE_NEUROEMITTERS,
            ScalarOutOfRange,
        );
        self.species.iter().try_for_each(Validate::validate_contract)?;
        bail_if!(self.species.windows(2).any(|p| p[0].id >= p[1].id), InvalidId);
        for r in &self.reactions {
            r.validate_contract()?;
            validate_reaction_species(self, r)?;
        }
        for e in &self.emitters {
            e.validate_contract()?;
            require_species(self, e.target)?;
        }
        for r in &self.receptors {
            r.validate_contract()?;
            require_species(self, r.source)?;
        }
        for n in &self.neuroemitters {
            n.validate_contract()?;
            require_species(self, n.target)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiochemicalWorkReceipt {
    pub species_updates: u32,
    pub reaction_evaluations: u32,
    pub emitter_evaluations: u32,
    pub receptor_evaluations: u32,
    pub neural_emitter_evaluations: u32,
}

impl BiochemicalWorkReceipt {
    pub const fn total(self) -> u64 {
        self.species_updates as u64
            + self.reaction_evaluations as u64
            + self.emitter_evaluations as u64
            + self.receptor_evaluations as u64
            + self.neural_emitter_evaluations as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChemicalFlowOrigin {
    PassiveDecay,
    BodyEmitter { emitter_index: u16, source: BiochemicalSourceLocus },
    Neuroemitter { neuroemitter_index: u16, source: NeuralEmissionClass },
    Reaction { reaction_index: u16 },
    PubertyClamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChemicalFlowEvent {
    pub species: ChemicalSpeciesId,
    pub origin: ChemicalFlowOrigin,
    pub requested_delta: f32,
    pub applied_delta: f32,
    pub clamped_loss: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChemicalSpeciesStepAccounting {
    pub species: ChemicalSpeciesId,
    pub before: f32,
    pub after_decay: f32,
    pub after: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiochemicalGraphStepTrace {
    pub from_tick: Tick,
    pub to_tick: Tick,
    pub developmental_expression: f32,
    pub species: Vec<ChemicalSpeciesStepAccounting>,
    pub flows: Vec<ChemicalFlowEvent>,
}

impl BiochemicalGraphStepTrace {
    pub fn flows_for(&self, species: ChemicalSpeciesId) -> impl Iterator<Item = &ChemicalFlowEvent> {
        self.flows.iter().filter(move |f| f.species == species)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiochemicalGraphState {
    schema_version: u16,
    tick: Tick,
    active_species: u16,
    concentrations: [f32; MAX_ACTIVE_CHEMICAL_SPECIES],
}

impl BiochemicalGraphState {
    pub fn new(phenotype: &BiochemicalPhenotype, tick: Tick, developmental_expression: f32) -> ContractResult<Self> {
        phenotype.validate_contract()?;
        validate_developmental_expression(developmental_expression)?;
        let mut concentrations = [0.0; MAX_ACTIVE_CHEMICAL_SPECIES];
        for (i, s) in phenotype.species.iter().enumerate() {
            concentrations[i] = s.expressed_baseline(developmental_expression);
        }
        Ok(Self {
            schema_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
            tick,
            active_species: phenotype.species.len() as u16,
            concentrations,
        })
    }
    copy_getters! { tick: Tick }
    pub fn concentration(&self, phenotype: &BiochemicalPhenotype, species: ChemicalSpeciesId) -> ContractResult<f32> {
        Ok(self.concentrations[phenotype.species_index(species).ok_or(InvalidId)?])
    }
    pub fn advance(
        &self,
        next_tick: Tick,
        body: BodyState,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &BiochemicalPhenotype,
        developmental_expression: f32,
    ) -> ContractResult<(Self, BiochemicalWorkReceipt)> {
        self.advance_with_awake_rest_event_v1(
            next_tick,
            body,
            event,
            neural,
            phenotype,
            developmental_expression,
            crate::AwakeRestEventV1::NONE,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_awake_rest_event_v1(
        &self,
        next_tick: Tick,
        body: BodyState,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &BiochemicalPhenotype,
        developmental_expression: f32,
        awake_rest: crate::AwakeRestEventV1,
    ) -> ContractResult<(Self, BiochemicalWorkReceipt)> {
        self.advance_with_awake_rest_event_v1_traced(
            next_tick,
            body,
            event,
            neural,
            phenotype,
            developmental_expression,
            awake_rest,
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_trace(
        &self,
        next_tick: Tick,
        body: BodyState,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &BiochemicalPhenotype,
        developmental_expression: f32,
        awake_rest: crate::AwakeRestEventV1,
    ) -> ContractResult<(Self, BiochemicalWorkReceipt, BiochemicalGraphStepTrace)> {
        let mut trace = BiochemicalGraphStepTrace {
            from_tick: self.tick,
            to_tick: next_tick,
            developmental_expression,
            species: Vec::with_capacity(phenotype.species.len()),
            flows: Vec::new(),
        };
        let (next, receipt) = self.advance_with_awake_rest_event_v1_traced(
            next_tick,
            body,
            event,
            neural,
            phenotype,
            developmental_expression,
            awake_rest,
            Some(&mut trace),
        )?;
        Ok((next, receipt, trace))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_with_awake_rest_event_v1_traced(
        &self,
        next_tick: Tick,
        body: BodyState,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &BiochemicalPhenotype,
        developmental_expression: f32,
        awake_rest: crate::AwakeRestEventV1,
        mut trace: Option<&mut BiochemicalGraphStepTrace>,
    ) -> ContractResult<(Self, BiochemicalWorkReceipt)> {
        awake_rest.validate_for(event, phenotype)?;
        bail_if!(awake_rest.dose() > 0.0 && body.sleeping, InvalidDecisionEvidence);
        self.validate_against(phenotype)?;
        validate_developmental_expression(developmental_expression)?;
        Tick::validate_monotonic(self.tick, next_tick)?;
        if let Some(frame) = neural {
            frame.validate_contract()?;
            bail_if!(frame.source_tick != self.tick, ContractError::NonMonotonicTick);
        }
        let elapsed = next_tick.raw().saturating_sub(self.tick.raw()).min(64) as f32;
        let mut next = *self;
        next.tick = next_tick;
        if let Some(t) = trace.as_deref_mut() {
            t.from_tick = self.tick;
            t.to_tick = next_tick;
            t.developmental_expression = developmental_expression;
            t.species.clear();
            t.species.reserve(phenotype.species.len());
            t.flows.clear();
        }
        for (i, s) in phenotype.species.iter().enumerate() {
            let before = self.concentrations[i];
            let base = s.expressed_baseline(developmental_expression);
            let unclamped = base
                + (before - base) * if elapsed == 1.0 { s.decay_retention } else { s.decay_retention.powf(elapsed) };
            let after_decay = unclamped.clamp(s.minimum, s.maximum);
            next.concentrations[i] = after_decay;
            if let Some(t) = trace.as_deref_mut() {
                t.species.push(ChemicalSpeciesStepAccounting {
                    species: s.id,
                    before,
                    after_decay,
                    after: after_decay,
                });
                let (req, app) = (unclamped - before, after_decay - before);
                if req != 0.0 || app != 0.0 {
                    t.flows.push(ChemicalFlowEvent {
                        species: s.id,
                        origin: ChemicalFlowOrigin::PassiveDecay,
                        requested_delta: req,
                        applied_delta: app,
                        clamped_loss: unclamped - after_decay,
                    });
                }
            }
        }
        for (ei, (e, &ti)) in phenotype.emitters.iter().zip(&phenotype.compiled.emitter_targets).enumerate() {
            let crossings = crossed_cadence(self.tick, next_tick, e.cadence_ticks);
            if crossings > 0 {
                let mut src = source_value(e.source, body, event, awake_rest);
                if e.inverted {
                    src = 1.0 - src;
                }
                let resp = match e.response {
                    EmitterResponse::Analogue => (src - e.threshold).max(0.0),
                    EmitterResponse::Digital => f32::from(src >= e.threshold),
                };
                let count = emitter_release_count(e.source, crossings, awake_rest, event);
                let delta =
                    resp * e.gain * developmental_expression.max(e.developmental_expression_floor) * count as f32;
                apply_delta_traced(
                    phenotype,
                    &mut next,
                    ti,
                    delta,
                    ChemicalFlowOrigin::BodyEmitter { emitter_index: ei as u16, source: e.source },
                    trace.as_deref_mut().map(|t| &mut t.flows),
                );
            }
        }
        let neural_evaluations = if let Some(frame) = neural {
            for (ni, (n, &ti)) in
                phenotype.neuroemitters.iter().zip(&phenotype.compiled.neuroemitter_targets).enumerate()
            {
                let act = frame
                    .emissions
                    .iter()
                    .filter(|e| e.class == n.source)
                    .map(|e| e.activity * e.confidence)
                    .fold(0.0, f32::max);
                let delta = (act - n.threshold).max(0.0) * n.gain * developmental_expression;
                apply_delta_traced(
                    phenotype,
                    &mut next,
                    ti,
                    delta,
                    ChemicalFlowOrigin::Neuroemitter { neuroemitter_index: ni as u16, source: n.source },
                    trace.as_deref_mut().map(|t| &mut t.flows),
                );
            }
            phenotype.neuroemitters.len() as u32
        } else {
            0
        };
        for (i, r) in phenotype.reactions.iter().enumerate() {
            apply_reaction(
                phenotype,
                &mut next,
                r,
                &phenotype.compiled.reactions[i],
                phenotype.compiled.rate_controls[i],
                elapsed * developmental_expression,
                i,
                trace.as_deref_mut().map(|t| &mut t.flows),
            )?;
        }
        next.validate_against(phenotype)?;
        if let Some(t) = trace {
            for (i, row) in t.species.iter_mut().enumerate() {
                row.after = next.concentrations[i];
            }
        }
        Ok((
            next,
            BiochemicalWorkReceipt {
                species_updates: phenotype.species.len() as u32,
                reaction_evaluations: phenotype.reactions.len() as u32,
                emitter_evaluations: phenotype.emitters.len() as u32,
                receptor_evaluations: phenotype.receptors.len() as u32,
                neural_emitter_evaluations: neural_evaluations,
            },
        ))
    }
    pub(crate) fn mating_stimulus(&mut self, phenotype: &BiochemicalPhenotype) -> bool {
        use ids::*;
        let Some(index) = phenotype.species_index(MATING_INHIBITOR) else {
            return false;
        };
        apply_delta(phenotype, self, index, 0.5);
        for (id, dose) in [(REPRODUCTIVE, -50.0), (LONELINESS, -7.0), (FATIGUE, 7.0)] {
            if let Some(i) = phenotype.species_index(id) {
                apply_delta(phenotype, self, i, dose / 124.0);
            }
        }
        true
    }
    pub(crate) fn developmental_homeostasis(
        &mut self,
        phenotype: &BiochemicalPhenotype,
        puberty_reached: bool,
    ) -> ContractResult<HomeostaticSnapshot> {
        self.developmental_homeostasis_traced(phenotype, puberty_reached, None).map(|(s, _)| s)
    }
    pub(crate) fn developmental_homeostasis_traced(
        &mut self,
        phenotype: &BiochemicalPhenotype,
        puberty_reached: bool,
        trace: Option<&mut BiochemicalGraphStepTrace>,
    ) -> ContractResult<(HomeostaticSnapshot, bool)> {
        let mut clamped = false;
        if !puberty_reached {
            if let Some(i) = phenotype.species_index(ids::REPRODUCTIVE) {
                let before = self.concentrations[i];
                self.concentrations[i] = 0.0;
                if before != 0.0 {
                    clamped = true;
                    if let Some(t) = trace {
                        t.flows.push(ChemicalFlowEvent {
                            species: ids::REPRODUCTIVE,
                            origin: ChemicalFlowOrigin::PubertyClamp,
                            requested_delta: -before,
                            applied_delta: -before,
                            clamped_loss: 0.0,
                        });
                        if let Some(row) = t.species.get_mut(i) {
                            row.after = 0.0;
                        }
                    }
                }
            }
        }
        let mut snapshot = self.derive_homeostasis(phenotype)?;
        if !puberty_reached {
            snapshot.drives.reproductive_drive = 0.0;
        }
        Ok((snapshot, clamped))
    }
    pub fn derive_homeostasis(&self, phenotype: &BiochemicalPhenotype) -> ContractResult<HomeostaticSnapshot> {
        self.validate_against(phenotype)?;
        let mut drives = DriveSnapshot {
            hunger: 0.0,
            fatigue: 0.0,
            fear: 0.0,
            pain: 0.0,
            loneliness: 0.0,
            curiosity: 0.0,
            brain_atp: 0.0,
            temperature_stress: 0.0,
            reproductive_drive: 0.0,
            extension: [0.0; crate::DRIVE_EXTENSION_SLOTS],
        };
        let mut hormones = EndocrineSnapshot {
            adrenaline: 0.0,
            cortisol: 0.0,
            dopamine: 0.0,
            oxytocin: 0.0,
            serotonin: 0.0,
            acetylcholine: 0.0,
            learning_modulator: 0.0,
            developmental_hormone: 0.0,
            sleep_pressure: 0.0,
            extension: [0.0; crate::ENDOCRINE_EXTENSION_SLOTS],
        };
        for g in &phenotype.compiled.receptor_groups {
            match g.target {
                BiochemicalTargetLocus::Drive(ch) => {
                    set_drive(&mut drives, ch, receptor_group_signal(self, phenotype, g))
                }
                BiochemicalTargetLocus::Endocrine(ch) => {
                    set_endocrine(&mut hormones, ch, receptor_group_signal(self, phenotype, g))
                }
                _ => {}
            }
        }
        HomeostaticSnapshot::new(self.tick, drives, hormones)
    }
    fn eval_group(&self, phenotype: &BiochemicalPhenotype, idx: Option<usize>) -> Option<f32> {
        idx.map(|i| receptor_group_signal(self, phenotype, &phenotype.compiled.receptor_groups[i]))
    }
    pub fn organ_regulation(&self, phenotype: &BiochemicalPhenotype) -> ContractResult<(Option<f32>, Option<f32>)> {
        self.validate_against(phenotype)?;
        Ok((
            self.eval_group(phenotype, phenotype.compiled.organ_energy_group),
            self.eval_group(phenotype, phenotype.compiled.organ_repair_group),
        ))
    }
    pub fn locomotor_capacity(&self, phenotype: &BiochemicalPhenotype) -> ContractResult<Option<f32>> {
        self.validate_against(phenotype)?;
        Ok(self.eval_group(phenotype, phenotype.compiled.locomotor_capacity_group))
    }
    pub fn sleep_metabolic_rate(&self, phenotype: &BiochemicalPhenotype) -> ContractResult<Option<f32>> {
        self.validate_against(phenotype)?;
        Ok(self.eval_group(phenotype, phenotype.compiled.sleep_metabolic_group))
    }
    pub fn neural_receptor_frame(&self, phenotype: &BiochemicalPhenotype) -> ContractResult<NeuralReceptorFrame> {
        self.validate_against(phenotype)?;
        let mut activations: Vec<_> = phenotype
            .compiled
            .receptor_groups
            .iter()
            .filter_map(|g| {
                let BiochemicalTargetLocus::Neural(class) = g.target else {
                    return None;
                };
                Some(NeuralReceptorActivation { class, signal: receptor_group_signal(self, phenotype, g) })
            })
            .collect();
        activations.sort_by_key(|r| r.class);
        let frame = NeuralReceptorFrame {
            schema_version: BIOCHEMICAL_GRAPH_SCHEMA_VERSION,
            source_chemistry_version: phenotype.schema_version,
            source_tick: self.tick,
            activations,
        };
        frame.validated()
    }
    pub fn set_target_concentration(
        &mut self,
        phenotype: &BiochemicalPhenotype,
        target: BiochemicalTargetLocus,
        desired_signal: f32,
    ) -> ContractResult<bool> {
        self.validate_against(phenotype)?;
        bail_if!(!desired_signal.is_finite() || !(0.0..=1.0).contains(&desired_signal), ScalarOutOfRange);
        let Some(group) = phenotype.compiled.receptor_groups.iter().find(|g| g.target == target) else {
            return Ok(false);
        };
        let mut updated = false;
        for &(ri, si) in &group.inputs {
            let (r, s) = (phenotype.receptors[ri], phenotype.species[si]);
            if r.gain > 0.0 && !r.digital {
                let c = if desired_signal <= r.nominal {
                    r.threshold.min(s.minimum)
                } else {
                    r.threshold + (desired_signal - r.nominal) / r.gain
                };
                self.concentrations[si] = c.clamp(s.minimum, s.maximum);
                updated = true;
            }
        }
        Ok(updated)
    }
    pub fn validate_against(&self, phenotype: &BiochemicalPhenotype) -> ContractResult<()> {
        bail_if!(
            self.schema_version != BIOCHEMICAL_GRAPH_SCHEMA_VERSION
                || usize::from(self.active_species) != phenotype.species.len(),
            InvalidDecisionEvidence,
        );
        for (i, s) in phenotype.species.iter().enumerate() {
            let v = self.concentrations[i];
            bail_if!(!v.is_finite() || !(s.minimum..=s.maximum).contains(&v), ScalarOutOfRange);
        }
        Ok(())
    }
}

fn validate_developmental_expression(v: f32) -> ContractResult<()> {
    reject_if(!v.is_finite() || !(0.0..=1.0).contains(&v), ScalarOutOfRange)
}

impl Validate for BiochemicalGraphState {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != BIOCHEMICAL_GRAPH_SCHEMA_VERSION
                || self.active_species == 0
                || usize::from(self.active_species) > MAX_ACTIVE_CHEMICAL_SPECIES,
            InvalidDecisionEvidence,
        );
        validate_finite_values(&self.concentrations[..usize::from(self.active_species)])?;
        reject_if(self.concentrations[..usize::from(self.active_species)].iter().any(|&v| v < 0.0), ScalarOutOfRange)
    }
}

fn validate_reaction_species(phenotype: &BiochemicalPhenotype, r: &SparseReaction) -> ContractResult<()> {
    for t in r.reactants.iter().chain(&r.products) {
        require_species(phenotype, t.species)?;
    }
    if let Some(c) = r.rate_control {
        require_species(phenotype, c)?;
    }
    let mat_sum = |terms: &[StoichiometricTerm]| -> f64 {
        terms
            .iter()
            .filter(|t| species(phenotype, t.species).is_some_and(|s| s.kind == ChemicalSpeciesKind::Material))
            .map(|t| f64::from(t.amount))
            .sum()
    };
    reject_if((mat_sum(&r.reactants) - mat_sum(&r.products)).abs() > CONCENTRATION_ROUNDING_TOLERANCE, ScalarOutOfRange)
}

#[allow(clippy::too_many_arguments)]
fn apply_reaction(
    phenotype: &BiochemicalPhenotype,
    state: &mut BiochemicalGraphState,
    reaction: &SparseReaction,
    participants: &[ReactionParticipant],
    rate_control: Option<usize>,
    elapsed: f32,
    reaction_index: usize,
    trace: Option<&mut Vec<ChemicalFlowEvent>>,
) -> ContractResult<()> {
    if participants.iter().all(|r| r.net == 0.0) {
        return Ok(());
    }
    let mut available = f64::INFINITY;
    for p in participants.iter().filter(|r| r.gross > 0.0) {
        let row = phenotype.species[p.index];
        let conc = f64::from(state.concentrations[p.index]);
        let res = if p.net < 0.0 { conc - f64::from(row.minimum) } else { conc };
        bail_if!(!res.is_finite(), NonFiniteFloat);
        bail_if!(res < 0.0, ScalarOutOfRange);
        available = available.min(res / p.gross);
    }
    let control = rate_control.map_or(1.0, |i| state.concentrations[i]);
    let mut extent = f64::from(reaction.rate) * f64::from(elapsed) * f64::from(control) * available;
    bail_if!(!extent.is_finite(), NonFiniteFloat);
    extent = extent.max(0.0);
    if extent == 0.0 {
        return Ok(());
    }
    let unbounded_extent = extent;
    for p in participants {
        let row = phenotype.species[p.index];
        let (room, div) = if p.net < 0.0 {
            (f64::from(state.concentrations[p.index]) - f64::from(row.minimum), -p.net)
        } else if p.net > 0.0 {
            (f64::from(row.maximum) - f64::from(state.concentrations[p.index]), p.net)
        } else {
            continue;
        };
        bail_if!(room < 0.0, ScalarOutOfRange);
        let cand = room / div;
        bail_if!(!cand.is_finite(), NonFiniteFloat);
        extent = extent.min(cand);
    }
    if extent == 0.0 {
        if let Some(flows) = trace {
            for p in participants.iter().filter(|r| r.net != 0.0) {
                let req = (unbounded_extent * p.net) as f32;
                flows.push(ChemicalFlowEvent {
                    species: phenotype.species[p.index].id,
                    origin: ChemicalFlowOrigin::Reaction { reaction_index: reaction_index as u16 },
                    requested_delta: req,
                    applied_delta: 0.0,
                    clamped_loss: req,
                });
            }
        }
        return Ok(());
    }
    let mut updates = [(0usize, 0.0f32); 4];
    let mut count = 0;
    for p in participants.iter().filter(|r| r.net != 0.0) {
        let row = phenotype.species[p.index];
        let cand = f64::from(state.concentrations[p.index]) + extent * p.net;
        bail_if!(!cand.is_finite(), NonFiniteFloat);
        bail_if!(
            cand < f64::from(row.minimum) - CONCENTRATION_ROUNDING_TOLERANCE
                || cand > f64::from(row.maximum) + CONCENTRATION_ROUNDING_TOLERANCE,
            ScalarOutOfRange,
        );
        let value = cand as f32;
        bail_if!(!value.is_finite(), NonFiniteFloat);
        updates[count] = (p.index, value.clamp(row.minimum, row.maximum));
        count += 1;
    }
    if let Some(flows) = trace {
        for (slot, p) in participants.iter().filter(|r| r.net != 0.0).enumerate() {
            let (i, value) = updates[slot];
            let before = state.concentrations[i];
            state.concentrations[i] = value;
            let req_f64 = unbounded_extent * p.net;
            let clamped_loss = if extent == unbounded_extent && value == ((f64::from(before) + req_f64) as f32) {
                0.0
            } else {
                (req_f64 - (f64::from(value) - f64::from(before))) as f32
            };
            flows.push(ChemicalFlowEvent {
                species: phenotype.species[i].id,
                origin: ChemicalFlowOrigin::Reaction { reaction_index: reaction_index as u16 },
                requested_delta: req_f64 as f32,
                applied_delta: value - before,
                clamped_loss,
            });
        }
    } else {
        for &(i, value) in &updates[..count] {
            state.concentrations[i] = value;
        }
    }
    Ok(())
}

fn apply_delta(phenotype: &BiochemicalPhenotype, state: &mut BiochemicalGraphState, index: usize, delta: f32) {
    let row = phenotype.species[index];
    state.concentrations[index] = (state.concentrations[index] + delta).clamp(row.minimum, row.maximum);
}

fn apply_delta_traced(
    phenotype: &BiochemicalPhenotype,
    state: &mut BiochemicalGraphState,
    index: usize,
    delta: f32,
    origin: ChemicalFlowOrigin,
    trace: Option<&mut Vec<ChemicalFlowEvent>>,
) {
    let row = phenotype.species[index];
    let before = state.concentrations[index];
    let unclamped = before + delta;
    let after = unclamped.clamp(row.minimum, row.maximum);
    state.concentrations[index] = after;
    if let Some(flows) = trace {
        if delta != 0.0 || after != before {
            flows.push(ChemicalFlowEvent {
                species: row.id,
                origin,
                requested_delta: delta,
                applied_delta: after - before,
                clamped_loss: unclamped - after,
            });
        }
    }
}

fn receptor_group_signal(
    state: &BiochemicalGraphState,
    phenotype: &BiochemicalPhenotype,
    group: &ReceptorGroup,
) -> f32 {
    let (mut nominal, mut pos, mut neg, mut n_pos, mut n_neg) = (0.0, 0.0, 0.0, 0, 0);
    for &(ri, si) in &group.inputs {
        let r = phenotype.receptors[ri];
        nominal += r.nominal;
        let excess = (state.concentrations[si] - r.threshold).max(0.0);
        let resp = if r.digital {
            if excess > 0.0 {
                r.gain.abs()
            } else {
                0.0
            }
        } else {
            excess * r.gain.abs()
        };
        if r.gain.is_sign_negative() {
            neg += resp;
            n_neg += 1;
        } else {
            pos += resp;
            n_pos += 1;
        }
    }
    let mut res = nominal / group.inputs.len() as f32;
    if n_pos > 0 {
        res = (res + pos / n_pos as f32).clamp(0.0, 1.0);
    }
    if n_neg > 0 {
        res = (res - neg / n_neg as f32).clamp(0.0, 1.0);
    }
    res
}

fn source_value(
    source: BiochemicalSourceLocus,
    body: BodyState,
    event: BodyEventDelta,
    awake_rest: crate::AwakeRestEventV1,
) -> f32 {
    match source {
        BiochemicalSourceLocus::Basal => 1.0,
        BiochemicalSourceLocus::EnergyDeficit => 1.0 - body.energy,
        BiochemicalSourceLocus::Damage => event.damage,
        BiochemicalSourceLocus::HealthDeficit => 1.0 - body.health,
        BiochemicalSourceLocus::TemperatureStress => body.temperature_stress,
        BiochemicalSourceLocus::Nutrition => event.nutrition,
        BiochemicalSourceLocus::SocialContact => event.social_contact,
        BiochemicalSourceLocus::SleepRecovery => event.sleep_recovery,
        BiochemicalSourceLocus::MatingOpportunity => event.mating_opportunity,
        BiochemicalSourceLocus::Awake => f32::from(!body.sleeping),
        BiochemicalSourceLocus::Sleeping => f32::from(body.sleeping),
        BiochemicalSourceLocus::PlayerReward => event.player_reward,
        BiochemicalSourceLocus::SocialDisapprovalV1 => event.social_disapproval_v1,
        BiochemicalSourceLocus::PlayStimulation => event.play_stimulation,
        BiochemicalSourceLocus::PerceivedNovelty => event.perceived_novelty,
        BiochemicalSourceLocus::Investigation => event.investigation,
        BiochemicalSourceLocus::AwakeRestRecoveryV1 => awake_rest.dose(),
    }
    .clamp(0.0, 1.0)
}

fn crossed_cadence(from: Tick, to: Tick, cadence: u32) -> u32 {
    let c = u64::from(cadence);
    u32::try_from((to.raw() / c - from.raw() / c).min(u64::from(MAX_BIOCHEMISTRY_CATCH_UP_STEPS)))
        .unwrap_or(MAX_BIOCHEMISTRY_CATCH_UP_STEPS)
}

fn emitter_release_count(
    source: BiochemicalSourceLocus,
    crossings: u32,
    awake_rest: crate::AwakeRestEventV1,
    event: BodyEventDelta,
) -> u32 {
    use BiochemicalSourceLocus as S;
    match source {
        S::Damage
        | S::Nutrition
        | S::SocialContact
        | S::SleepRecovery
        | S::MatingOpportunity
        | S::PlayerReward
        | S::PlayStimulation
        | S::PerceivedNovelty
        | S::Investigation => 1,
        S::SocialDisapprovalV1 => u32::from(event.social_disapproval_v1 > 0.0),
        S::AwakeRestRecoveryV1 => u32::from(awake_rest.dose() > 0.0),
        S::Basal | S::Awake | S::Sleeping | S::EnergyDeficit | S::HealthDeficit | S::TemperatureStress => crossings,
    }
}

pub(crate) fn set_drive(d: &mut DriveSnapshot, ch: DriveChannel, s: f32) {
    match ch {
        DriveChannel::Hunger => d.hunger = s,
        DriveChannel::Fatigue => d.fatigue = s,
        DriveChannel::Fear => d.fear = s,
        DriveChannel::Pain => d.pain = s,
        DriveChannel::Loneliness => d.loneliness = s,
        DriveChannel::Curiosity => d.curiosity = s,
        DriveChannel::BrainAtp => d.brain_atp = s,
        DriveChannel::TemperatureStress => d.temperature_stress = s,
        DriveChannel::Reproductive => d.reproductive_drive = s,
        DriveChannel::Extension0 => d.extension[0] = s,
        DriveChannel::Extension1 => d.extension[1] = s,
    }
}

pub(crate) fn set_endocrine(h: &mut EndocrineSnapshot, ch: EndocrineChannel, s: f32) {
    match ch {
        EndocrineChannel::Adrenaline => h.adrenaline = s,
        EndocrineChannel::Cortisol => h.cortisol = s,
        EndocrineChannel::Dopamine => h.dopamine = s,
        EndocrineChannel::Oxytocin => h.oxytocin = s,
        EndocrineChannel::Serotonin => h.serotonin = s,
        EndocrineChannel::Acetylcholine => h.acetylcholine = s,
        EndocrineChannel::LearningModulator => h.learning_modulator = s,
        EndocrineChannel::DevelopmentalHormone => h.developmental_hormone = s,
        EndocrineChannel::SleepPressure => h.sleep_pressure = s,
        EndocrineChannel::Extension0 => h.extension[0] = s,
        EndocrineChannel::Extension1 => h.extension[1] = s,
    }
}

fn species(p: &BiochemicalPhenotype, id: ChemicalSpeciesId) -> Option<&ChemicalSpecies> {
    p.species_index(id).map(|i| &p.species[i])
}
fn require_species(p: &BiochemicalPhenotype, id: ChemicalSpeciesId) -> ContractResult<()> {
    species(p, id).map(|_| ()).ok_or(InvalidId)
}
fn validate_finite_values(values: &[f32]) -> ContractResult<()> {
    reject_if(values.iter().any(|v| !v.is_finite()), NonFiniteFloat)
}
fn validate_unit_values(values: &[f32]) -> ContractResult<()> {
    validate_finite_values(values)?;
    reject_if(values.iter().any(|v| !(0.0..=1.0).contains(v)), ScalarOutOfRange)
}
fn regulatory(id: ChemicalSpeciesId, baseline: f32, decay: f32) -> ChemicalSpecies {
    ChemicalSpecies {
        id,
        kind: ChemicalSpeciesKind::Regulatory,
        compartment: ChemicalCompartment::Circulation,
        baseline,
        decay_retention: decay.clamp(0.0, 1.0),
        minimum: 0.0,
        maximum: 1.0,
    }
}
fn material(id: ChemicalSpeciesId, baseline: f32, decay: f32) -> ChemicalSpecies {
    ChemicalSpecies { kind: ChemicalSpeciesKind::Material, ..regulatory(id, baseline, decay) }
}
const fn term(species: ChemicalSpeciesId, amount: f32) -> StoichiometricTerm {
    StoichiometricTerm { species, amount }
}
const fn emitter(source: BiochemicalSourceLocus, target: ChemicalSpeciesId, gain: f32) -> BiochemicalEmitter {
    BiochemicalEmitter {
        source,
        target,
        cadence_ticks: 1,
        threshold: 0.0,
        gain,
        response: EmitterResponse::Analogue,
        inverted: false,
        developmental_expression_floor: 0.0,
    }
}
const fn receptor(
    source: ChemicalSpeciesId,
    target: BiochemicalTargetLocus,
    gain: f32,
    nominal: f32,
) -> BiochemicalReceptor {
    BiochemicalReceptor { source, target, threshold: 0.0, gain, nominal, digital: false }
}
const fn drive_receptor(source: ChemicalSpeciesId, ch: DriveChannel) -> BiochemicalReceptor {
    receptor(source, BiochemicalTargetLocus::Drive(ch), 1.0, 0.0)
}
const fn endocrine_receptor(source: ChemicalSpeciesId, ch: EndocrineChannel) -> BiochemicalReceptor {
    receptor(source, BiochemicalTargetLocus::Endocrine(ch), 1.0, 0.0)
}
const fn neural_receptor(source: ChemicalSpeciesId, class: NeuralReceptorClass, gain: f32) -> BiochemicalReceptor {
    receptor(source, BiochemicalTargetLocus::Neural(class), gain, 0.0)
}
const fn target_order(target: BiochemicalTargetLocus) -> u8 {
    match target {
        BiochemicalTargetLocus::Drive(_) => 0,
        BiochemicalTargetLocus::Endocrine(_) => 1,
        BiochemicalTargetLocus::Neural(_) => 2,
        BiochemicalTargetLocus::Development(_) => 3,
        BiochemicalTargetLocus::Autonomic(_) => 4,
        BiochemicalTargetLocus::OrganEnergyUse => 5,
        BiochemicalTargetLocus::OrganRepair => 6,
        BiochemicalTargetLocus::LocomotorCapacity => 7,
        BiochemicalTargetLocus::SleepMetabolicRate => 8,
    }
}

mod ids {
    use super::ChemicalSpeciesId;
    pub const HUNGER: ChemicalSpeciesId = ChemicalSpeciesId(1);
    pub const FATIGUE: ChemicalSpeciesId = ChemicalSpeciesId(2);
    pub const FEAR: ChemicalSpeciesId = ChemicalSpeciesId(3);
    pub const PAIN: ChemicalSpeciesId = ChemicalSpeciesId(4);
    pub const LONELINESS: ChemicalSpeciesId = ChemicalSpeciesId(5);
    pub const CURIOSITY: ChemicalSpeciesId = ChemicalSpeciesId(6);
    pub const BRAIN_ATP: ChemicalSpeciesId = ChemicalSpeciesId(7);
    pub const TEMPERATURE: ChemicalSpeciesId = ChemicalSpeciesId(8);
    pub const REPRODUCTIVE: ChemicalSpeciesId = ChemicalSpeciesId(9);
    pub const ADRENALINE: ChemicalSpeciesId = ChemicalSpeciesId(10);
    pub const CORTISOL: ChemicalSpeciesId = ChemicalSpeciesId(11);
    pub const DOPAMINE: ChemicalSpeciesId = ChemicalSpeciesId(12);
    pub const OXYTOCIN: ChemicalSpeciesId = ChemicalSpeciesId(13);
    pub const SEROTONIN: ChemicalSpeciesId = ChemicalSpeciesId(14);
    pub const ACETYLCHOLINE: ChemicalSpeciesId = ChemicalSpeciesId(15);
    pub const LEARNING_SIGNAL: ChemicalSpeciesId = ChemicalSpeciesId(16);
    pub const DEVELOPMENT_SIGNAL: ChemicalSpeciesId = ChemicalSpeciesId(17);
    pub const SLEEP_PRESSURE: ChemicalSpeciesId = ChemicalSpeciesId(18);
    pub const NUTRIENT: ChemicalSpeciesId = ChemicalSpeciesId(19);
    pub const SLEEP_STATE: ChemicalSpeciesId = ChemicalSpeciesId(20);
    pub const PRAISE: ChemicalSpeciesId = ChemicalSpeciesId(21);
    pub const BOREDOM: ChemicalSpeciesId = ChemicalSpeciesId(22);
    pub const MATING_INHIBITOR: ChemicalSpeciesId = ChemicalSpeciesId(23);
}

#[cfg(test)]
mod portable_expression_tests {
    use super::{ids, BiochemicalSourceLocus};
    use crate::{
        AlleleSide, BiochemicalGraphChromosome, BrainCapacityClass, ContinuousLocus, CreatureGenome,
        FoundationCompatibilityFamilyId, FoundationGeneticIdentity, FoundationId,
    };

    #[test]
    fn restored_compound_gains_must_follow_the_inherited_factors() {
        let foundation = FoundationGeneticIdentity::new(
            FoundationId::N512_V1.raw(),
            1,
            FoundationCompatibilityFamilyId::N512_FOUNDATION.raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap();
        let mut genome = CreatureGenome::early_mammal_founder(7103, foundation).unwrap();
        genome.chemistry.stress_baseline = ContinuousLocus::mean(0.29, 0.29).unwrap();
        genome.chemistry.hormone_production = ContinuousLocus::mean(0.55, 0.55).unwrap();
        let mut graph = genome.chemistry.graph.expressed().clone();
        let adrenaline = graph.species_index(ids::ADRENALINE).unwrap();
        let cortisol = graph
            .emitters
            .iter()
            .position(|e| e.source == BiochemicalSourceLocus::TemperatureStress && e.target == ids::CORTISOL)
            .unwrap();
        graph.species[adrenaline].baseline = 0.18897639;
        graph.emitters[cortisol].gain = 0.000052392483;
        graph.compile().unwrap();
        genome.chemistry.graph = BiochemicalGraphChromosome::new(graph.clone(), graph, AlleleSide::Maternal).unwrap();
        let native = genome.express().unwrap();
        for (baseline, gain) in [(0.20895702, 0.000057931982), (0.20895694, 0.00005793196)] {
            let mut saved = native.clone();
            saved.chemistry.biochemical.species[adrenaline].baseline = baseline;
            saved.chemistry.biochemical.emitters[cortisol].gain = gain;
            let bytes = serde_json::to_vec(&saved).unwrap();
            let mut restored: crate::CreaturePhenotype = serde_json::from_slice(&bytes).unwrap();
            assert!(restored.matches_genome(&genome).unwrap());
            assert_eq!(serde_json::to_vec(&restored).unwrap(), bytes);
            restored.chemistry.biochemical.emitters[cortisol].threshold = 0.0001;
            assert!(!restored.matches_genome(&genome).unwrap());
        }
        let mut inv = native.clone();
        inv.chemistry.biochemical.emitters[cortisol].gain *= -1.0;
        assert!(!inv.matches_genome(&genome).unwrap());
        let mut inv = native.clone();
        let single = &mut inv.chemistry.biochemical.receptors[0].gain;
        *single = f32::from_bits(single.to_bits() + 5);
        assert!(!inv.matches_genome(&genome).unwrap());
        let mut inv = native.clone();
        inv.chemistry.biochemical.species[adrenaline].baseline = 0.20896;
        assert!(!inv.matches_genome(&genome).unwrap());
        let mut inv = native.clone();
        inv.chemistry.biochemical.emitters[cortisol].gain = 0.00005795;
        assert!(!inv.matches_genome(&genome).unwrap());
        let mut inv = native.clone();
        inv.body.temperature_tolerance = native.body.temperature_tolerance.next_up();
        assert!(!inv.matches_genome(&genome).unwrap());
        assert_eq!(genome.express().unwrap(), native);
    }
}

#[cfg(test)]
mod provenance_trace_tests {
    use super::*;
    use crate::{
        BrainCapacityClass, CreatureGenome, FoundationCompatibilityFamilyId, FoundationGeneticIdentity, FoundationId,
    };

    #[test]
    fn traced_graph_advance_matches_untraced_bit_for_bit_and_accounts_all_origins() {
        let genome = CreatureGenome::early_mammal_founder(
            0x0F10_CAFE,
            FoundationGeneticIdentity::new(
                FoundationId::N2048_V1.raw(),
                1,
                FoundationCompatibilityFamilyId::N2048_FOUNDATION.raw(),
                BrainCapacityClass::N2048_ID,
            )
            .unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let graph = &phenotype.chemistry.biochemical;
        let mut untraced = BiochemicalGraphState::new(graph, Tick::ZERO, 1.0).unwrap();
        let mut traced = untraced;
        let mut body = crate::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap().body;
        body.set_energy(0.35).unwrap();
        let event =
            BodyEventDelta { nutrition: 0.90, damage: 0.70, temperature_stress: 0.40, ..BodyEventDelta::zero() };
        let neural = NeuralEmissionFrame::new(
            Tick::ZERO,
            1,
            vec![
                NeuralEmission::new(NeuralEmissionClass::RegionalArousal, 0.85, 1.0).unwrap(),
                NeuralEmission::new(NeuralEmissionClass::PredictionResidual, 0.60, 1.0).unwrap(),
            ],
        )
        .unwrap();
        let (next_u, rec_u) = untraced
            .advance_with_awake_rest_event_v1(
                Tick(1),
                body,
                event,
                Some(&neural),
                graph,
                1.0,
                crate::AwakeRestEventV1::NONE,
            )
            .unwrap();
        let (next_t, rec_t, trace) = traced
            .advance_with_trace(Tick(1), body, event, Some(&neural), graph, 1.0, crate::AwakeRestEventV1::NONE)
            .unwrap();
        assert_eq!(rec_t, rec_u);
        assert_eq!(next_t.active_species, next_u.active_species);
        for i in 0..usize::from(next_u.active_species) {
            assert_eq!(next_t.concentrations[i].to_bits(), next_u.concentrations[i].to_bits());
        }
        assert_eq!(trace.species.len(), graph.species().len());
        for acc in &trace.species {
            let sum: f32 = trace.flows_for(acc.species).map(|f| f.applied_delta).sum();
            assert!(((acc.before + sum) - acc.after).abs() < 1e-5);
        }
        assert!(trace.flows.iter().any(|f| matches!(
            f.origin,
            ChemicalFlowOrigin::BodyEmitter { source: BiochemicalSourceLocus::Nutrition, .. }
        ) && f.species == ids::NUTRIENT
            && f.applied_delta > 0.0));
        assert!(trace.flows.iter().any(|f| matches!(
            f.origin,
            ChemicalFlowOrigin::Neuroemitter { source: NeuralEmissionClass::RegionalArousal, .. }
        ) && f.species == ids::ADRENALINE
            && f.applied_delta > 0.0));
        assert!(trace.flows.iter().any(|f| matches!(f.origin, ChemicalFlowOrigin::Reaction { reaction_index: 0 })
            && f.species == ids::BRAIN_ATP
            && f.applied_delta > 0.0));
        untraced = next_u;
        traced = next_t;
        let atp_idx = graph.species_index(ids::BRAIN_ATP).unwrap();
        let atp_max = graph.species()[atp_idx].maximum;
        untraced.concentrations[atp_idx] = atp_max;
        traced.concentrations[atp_idx] = atp_max;
        let feed = BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() };
        let (sat_u, _) = untraced
            .advance_with_awake_rest_event_v1(Tick(2), body, feed, None, graph, 1.0, crate::AwakeRestEventV1::NONE)
            .unwrap();
        let (sat_t, _, sat_trace) =
            traced.advance_with_trace(Tick(2), body, feed, None, graph, 1.0, crate::AwakeRestEventV1::NONE).unwrap();
        assert_eq!(sat_t.concentrations[atp_idx].to_bits(), sat_u.concentrations[atp_idx].to_bits());
        let atp_rxn = sat_trace
            .flows_for(ids::BRAIN_ATP)
            .find(|f| matches!(f.origin, ChemicalFlowOrigin::Reaction { reaction_index: 0 }))
            .unwrap();
        assert!(atp_rxn.requested_delta > 0.0 && atp_rxn.clamped_loss > 0.0);
    }
}
