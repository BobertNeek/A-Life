//! Bounded multi-rate body, chemistry, development, and reproduction integration.

use serde::{Deserialize, Serialize};

use crate::{
    reject_if, validate_finite, BiochemicalGraphState, BiochemicalWorkReceipt, ContractError,
    ContractError::ScalarOutOfRange, ContractResult, CreaturePhenotype, ExperienceSequenceId, GenomeId,
    HomeostaticSnapshot, NeuralEmission, NeuralEmissionClass, NeuralEmissionFrame, NeuralReceptorFrame, Tick, Validate,
};

pub const MAX_BIOCHEMISTRY_CATCH_UP_STEPS: u32 = 64;
pub const ORGAN_KIND_COUNT: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiochemistryCadence {
    pub fast_hormone_ticks: u32,
    pub metabolism_ticks: u32,
    pub development_ticks: u32,
    pub reproduction_ticks: u32,
    pub max_catch_up_steps: u32,
}

impl BiochemistryCadence {
    pub const fn early_mammal() -> Self {
        Self {
            fast_hormone_ticks: 1,
            metabolism_ticks: 6,
            development_ticks: 60,
            reproduction_ticks: 120,
            max_catch_up_steps: MAX_BIOCHEMISTRY_CATCH_UP_STEPS,
        }
    }
}

impl Validate for BiochemistryCadence {
    fn validate_contract(&self) -> ContractResult<()> {
        reject_if(
            self.fast_hormone_ticks == 0
                || self.metabolism_ticks < self.fast_hormone_ticks
                || self.development_ticks < self.metabolism_ticks
                || self.reproduction_ticks < self.development_ticks
                || self.max_catch_up_steps == 0
                || self.max_catch_up_steps > MAX_BIOCHEMISTRY_CATCH_UP_STEPS,
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyState {
    organs: [OrganPhysiology; ORGAN_KIND_COUNT],
    pub energy: f32,
    pub health: f32,
    pub injury: f32,
    pub temperature_stress: f32,
    pub sleeping: bool,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OrganKind {
    MetabolicReserve,
    Circulatory,
    NeuralSupport,
    Thermoregulatory,
    Locomotor,
    Digestive,
}

impl OrganKind {
    pub const ALL: [Self; ORGAN_KIND_COUNT] = [
        Self::MetabolicReserve,
        Self::Circulatory,
        Self::NeuralSupport,
        Self::Thermoregulatory,
        Self::Locomotor,
        Self::Digestive,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrganPhysiology {
    pub kind: OrganKind,
    pub energy: f32,
    pub integrity: f32,
    pub damage: f32,
    pub temperature_stress: f32,
    pub repair_capacity: f32,
    pub cadence_ticks: u32,
    pub energetic_cost: f32,
    pub exposed_locus: u16,
}

impl Validate for OrganPhysiology {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_unit_values(&[
            self.energy,
            self.integrity,
            self.damage,
            self.temperature_stress,
            self.repair_capacity,
            self.energetic_cost,
        ])?;
        reject_if(self.cadence_ticks == 0 || self.exposed_locus == 0, ContractError::InvalidGeneticBounds)
    }
}

impl BodyState {
    fn inherited_repair_capacity(p: &CreaturePhenotype) -> f32 {
        clamp01(0.35 + 0.55 * p.body.injury_resistance)
    }
    fn age_organs(&mut self, wear: f32) {
        if wear <= 0.0 {
            return;
        }
        for o in &mut self.organs {
            let loss = wear
                * (0.75
                    + 2.0 * o.energetic_cost
                    + 0.35 * (1.0 - o.energy)
                    + 0.4 * o.temperature_stress
                    + 0.3 * o.damage);
            o.integrity = clamp01(o.integrity - loss);
            o.damage = clamp01(o.damage + loss);
            o.repair_capacity = clamp01(o.repair_capacity - 0.65 * loss);
        }
        self.refresh_compatibility_projections();
    }
    fn baseline(p: &CreaturePhenotype) -> Self {
        let energy = clamp01(0.50 + 0.50 * p.body.metabolic_efficiency);
        let organs = OrganKind::ALL.map(|kind| OrganPhysiology {
            kind,
            energy,
            integrity: 1.0,
            damage: 0.0,
            temperature_stress: 0.0,
            repair_capacity: Self::inherited_repair_capacity(p),
            cadence_ticks: match kind {
                OrganKind::NeuralSupport | OrganKind::Circulatory => 1,
                OrganKind::Locomotor | OrganKind::Thermoregulatory => 6,
                OrganKind::MetabolicReserve | OrganKind::Digestive => 12,
            },
            energetic_cost: match kind {
                OrganKind::NeuralSupport => 0.18,
                OrganKind::Circulatory => 0.14,
                OrganKind::Locomotor => 0.12,
                _ => 0.08,
            },
            exposed_locus: kind as u16 + 1,
        });
        let mut v = Self { organs, energy, health: 1.0, injury: 0.0, temperature_stress: 0.0, sleeping: false };
        v.refresh_compatibility_projections();
        v
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit prior state and genetic physiology parameters at the body-event boundary"
    )]
    fn apply_event(
        self,
        previous_tick: Tick,
        next_tick: Tick,
        event: BodyEventDelta,
        phenotype: &CreaturePhenotype,
        max_catch_up_steps: u32,
        energy_use: Option<f32>,
        repair_signal: Option<f32>,
        sleep_metabolic_rate: f32,
        thermal_balance: ThermalBalanceCandidate,
    ) -> Self {
        let injury_gain = event.damage * (1.0 - phenotype.body.injury_resistance);
        let turnover = phenotype.body.metabolic_turnover;
        let digestion = self.organ(OrganKind::Digestive).integrity;
        let recovery = event.sleep_recovery * turnover;
        let base_temp =
            self.temperature_stress + event.temperature_stress * (1.0 - phenotype.body.temperature_tolerance);
        let temperature_stress =
            clamp01(if !thermal_balance.suppress_sleep_thermal_relief && thermal_balance.passive_relief == 0.0 {
                base_temp - recovery * 0.20
            } else if thermal_balance.suppress_sleep_thermal_relief {
                base_temp - thermal_balance.passive_relief
            } else {
                base_temp - recovery * 0.20 - thermal_balance.passive_relief
            });
        let mut organs = self.organs;
        for o in &mut organs {
            let local = match o.kind {
                OrganKind::Circulatory | OrganKind::Locomotor => injury_gain,
                OrganKind::NeuralSupport => injury_gain * 0.35,
                _ => injury_gain * 0.15,
            };
            o.damage = clamp01(o.damage + local);
            o.integrity = clamp01(o.integrity - local);
        }
        let can_repair = organs.iter().any(|o| o.integrity > 0.0);
        for o in &mut organs {
            let steps = crossed_boundaries(previous_tick, next_tick, o.cadence_ticks, max_catch_up_steps);
            let share = event.energy
                * match o.kind {
                    OrganKind::Locomotor => 0.35,
                    OrganKind::NeuralSupport => 0.25,
                    OrganKind::Circulatory => 0.20,
                    _ => 0.10,
                };
            let nut = event.nutrition
                * phenotype.body.metabolic_efficiency
                * match o.kind {
                    OrganKind::Digestive => 1.0,
                    OrganKind::MetabolicReserve => 0.75,
                    _ => 0.15,
                };
            let upkeep = o.energetic_cost
                * 0.01
                * steps as f32
                * energy_use.unwrap_or(1.0)
                * match o.kind {
                    OrganKind::NeuralSupport => (crate::ContinuousLocus::midpoint_value(0.52, 0.60)
                        - phenotype.chemistry.brain_atp_efficiency)
                        .exp2(),
                    OrganKind::Locomotor => {
                        (crate::ContinuousLocus::midpoint_value(0.50, 0.57) - phenotype.body.movement_efficiency).exp2()
                    }
                    _ => 1.0,
                }
                * turnover
                * sleep_metabolic_rate;
            o.energy = clamp01(o.energy + share + nut * digestion - upkeep);
            if can_repair {
                let mut repair = repair_signal
                    .map_or(recovery * o.repair_capacity, |s| s * o.repair_capacity * steps as f32 * turnover);
                if event.ingested_repair_v1 > 0.0 {
                    repair += event.ingested_repair_v1 * o.repair_capacity;
                }
                if thermal_balance.passive_organ_repair > 0.0 {
                    repair += thermal_balance.passive_organ_repair * o.repair_capacity * turnover;
                }
                let repair = repair.min(o.damage.max(1.0 - o.integrity)).min(o.energy);
                o.damage = clamp01(o.damage - repair);
                o.integrity = clamp01(o.integrity + repair);
                o.energy -= repair;
            }
            o.temperature_stress = if o.kind == OrganKind::Thermoregulatory {
                temperature_stress
            } else {
                clamp01(temperature_stress * 0.25)
            };
        }
        let mut v = Self {
            organs,
            energy: self.energy,
            health: self.health,
            injury: self.injury,
            temperature_stress,
            sleeping: recovery > 0.0,
        };
        v.refresh_compatibility_projections();
        v
    }
    ref_getters! { organs: &[OrganPhysiology; ORGAN_KIND_COUNT] }
    pub fn organ(&self, kind: OrganKind) -> &OrganPhysiology {
        &self.organs[kind as usize]
    }
    pub fn set_energy(&mut self, energy: f32) -> ContractResult<()> {
        bail_if!(!energy.is_finite() || !(0.0..=1.0).contains(&energy), ScalarOutOfRange);
        for o in &mut self.organs {
            o.energy = energy;
        }
        self.refresh_compatibility_projections();
        Ok(())
    }
    pub fn debit_energy_pro_rata(&mut self, requested_debit: f32) -> ContractResult<f32> {
        validate_finite(requested_debit)?;
        bail_if!(requested_debit < 0.0, ScalarOutOfRange);
        self.validate_contract()?;
        let applied = requested_debit.min(self.energy);
        if applied == 0.0 {
            return Ok(0.0);
        }
        let total_energy: f32 = self.organs.iter().map(|o| o.energy).sum();
        let scale = (1.0 - (applied * ORGAN_KIND_COUNT as f32) / total_energy).max(0.0);
        for o in &mut self.organs {
            o.energy = clamp01(o.energy * scale);
        }
        self.refresh_compatibility_projections();
        Ok(applied)
    }
    pub fn set_health(&mut self, health: f32) -> ContractResult<()> {
        bail_if!(!health.is_finite() || !(0.0..=1.0).contains(&health), ScalarOutOfRange);
        for o in &mut self.organs {
            o.integrity = health;
            o.damage = 1.0 - health;
        }
        self.refresh_compatibility_projections();
        Ok(())
    }
    fn projected_values(&self) -> (f32, f32, f32, f32) {
        let div = ORGAN_KIND_COUNT as f32;
        (
            self.organs.iter().map(|o| o.energy).sum::<f32>() / div,
            self.organs.iter().map(|o| o.integrity).sum::<f32>() / div,
            self.organs.iter().map(|o| o.damage).sum::<f32>() / div,
            self.organs.iter().map(|o| o.temperature_stress).fold(0.0, f32::max),
        )
    }
    fn refresh_compatibility_projections(&mut self) {
        (self.energy, self.health, self.injury, self.temperature_stress) = self.projected_values();
    }
}

impl Validate for BodyState {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_unit_values(&[self.energy, self.health, self.injury, self.temperature_stress])?;
        for (i, o) in self.organs.iter().enumerate() {
            o.validate_contract()?;
            bail_if!(o.kind != OrganKind::ALL[i], ContractError::InvalidGeneticBounds);
        }
        let p = self.projected_values();
        reject_if(
            self.energy.to_bits() != p.0.to_bits()
                || self.health.to_bits() != p.1.to_bits()
                || self.injury.to_bits() != p.2.to_bits()
                || self.temperature_stress.to_bits() != p.3.to_bits(),
            ContractError::InvalidDecisionEvidence,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ThermalBalanceCandidate {
    pub passive_relief: f32,
    pub suppress_sleep_thermal_relief: bool,
    pub passive_organ_repair: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AwakeRestEventV1 {
    dose: f32,
}

impl AwakeRestEventV1 {
    pub const NONE: Self = Self { dose: 0.0 };
    pub fn new(dose: f32) -> ContractResult<Self> {
        validate_unit_values(&[dose])?;
        Ok(Self { dose })
    }
    pub fn dose(self) -> f32 {
        self.dose
    }
    pub(crate) fn validate_for(self, event: BodyEventDelta, p: &crate::BiochemicalPhenotype) -> ContractResult<()> {
        validate_unit_values(&[self.dose])?;
        reject_if(
            self.dose > 0.0
                && (event.sleep_recovery != 0.0 || event.damage != 0.0 || !p.supports_awake_rest_recovery_v1()),
            ContractError::InvalidDecisionEvidence,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyEventDelta {
    pub energy: f32,
    pub damage: f32,
    pub temperature_stress: f32,
    pub nutrition: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub ingested_repair_v1: f32,
    pub social_contact: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub player_reward: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub social_disapproval_v1: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub play_stimulation: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub perceived_novelty: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub investigation: f32,
    pub sleep_recovery: f32,
    pub mating_opportunity: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub mate_scent: f32,
}

impl BodyEventDelta {
    pub const fn zero() -> Self {
        Self {
            energy: 0.0,
            damage: 0.0,
            temperature_stress: 0.0,
            nutrition: 0.0,
            ingested_repair_v1: 0.0,
            social_contact: 0.0,
            player_reward: 0.0,
            social_disapproval_v1: 0.0,
            play_stimulation: 0.0,
            perceived_novelty: 0.0,
            investigation: 0.0,
            sleep_recovery: 0.0,
            mating_opportunity: 0.0,
            mate_scent: 0.0,
        }
    }
}

impl Validate for BodyEventDelta {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_finite(self.energy)?;
        bail_if!(!(-1.0..=1.0).contains(&self.energy), ScalarOutOfRange);
        validate_unit_values(&[
            self.damage,
            self.temperature_stress,
            self.nutrition,
            self.ingested_repair_v1,
            self.social_contact,
            self.player_reward,
            self.social_disapproval_v1,
            self.play_stimulation,
            self.perceived_novelty,
            self.investigation,
            self.sleep_recovery,
            self.mating_opportunity,
            self.mate_scent,
        ])
    }
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassiveBodyUpkeepPolicy;

impl PassiveBodyUpkeepPolicy {
    pub const REFERENCE_LIFETIME_TICKS: u32 = 1_824;
    pub const ADULT_LIFETIME_BASE_MULTIPLIER: f32 = 2.0;
    pub const NO_FOOD_RESERVE_FRACTION: f32 = 0.55;
    pub const MATURATION_RESERVE_BUFFER: f32 = 1.25;
    pub const BODY_SIZE_LOAD_BASE: f32 = 0.90;
    pub const BODY_SIZE_LOAD_SPAN: f32 = 0.20;
    pub const EFFICIENCY_LOAD_BASE: f32 = 1.10;
    pub const EFFICIENCY_LOAD_SPAN: f32 = 0.20;
    pub fn reference_lifespan_ticks(p: &CreaturePhenotype) -> u64 {
        let minutes = 10.0 + 50.0 * f64::from(p.body.lifespan_scale.clamp(0.0, 1.0));
        rounded_ticks(minutes * 60.0 * f64::from(crate::WORLD_TICKS_PER_SECOND))
    }
    fn senescence_dose(previous: Tick, next: Tick, p: &CreaturePhenotype) -> f32 {
        let reference = Self::reference_lifespan_ticks(p) as f64;
        let onset = reference * 0.25;
        if next.raw() as f64 <= onset {
            return 0.0;
        }
        let (start, end) = ((previous.raw() as f64 - onset).max(0.0), (next.raw() as f64 - onset).max(0.0));
        ((end - start) * (end + start) / (reference - onset).powi(2)) as f32
    }
    pub fn body_has_failed(body: &BodyState) -> bool {
        body.health <= 0.0 || body.energy <= 0.0
    }
    pub fn maximum_lifespan_ticks(p: &CreaturePhenotype) -> u64 {
        Self::reference_lifespan_ticks(p)
    }
    pub fn is_terminal(body: &BodyState, _age: u64, _p: &CreaturePhenotype) -> bool {
        Self::body_has_failed(body)
    }
    pub fn body_load(p: &CreaturePhenotype) -> f32 {
        (Self::BODY_SIZE_LOAD_BASE + Self::BODY_SIZE_LOAD_SPAN * p.body.size_scale)
            * (Self::EFFICIENCY_LOAD_BASE - Self::EFFICIENCY_LOAD_SPAN * p.body.metabolic_efficiency)
    }
    pub fn reserve_horizon_ticks(p: &CreaturePhenotype) -> u64 {
        let ref_t = f64::from(Self::REFERENCE_LIFETIME_TICKS);
        let reserve_ref =
            rounded_ticks(ref_t * f64::from(Self::ADULT_LIFETIME_BASE_MULTIPLIER + p.body.lifespan_scale)) as f64;
        let load = f64::from(Self::body_load(p).max(f32::EPSILON));
        rounded_ticks(
            (f64::from(Self::MATURATION_RESERVE_BUFFER) * ref_t)
                .max(f64::from(Self::NO_FOOD_RESERVE_FRACTION) * reserve_ref / load),
        )
    }
    pub fn upkeep_event(p: &CreaturePhenotype, cadence: BiochemistryCadence, steps: u32) -> BodyEventDelta {
        if steps == 0 {
            return BodyEventDelta::zero();
        }
        let horizon = Self::reserve_horizon_ticks(p).max(1) as f32;
        let cost =
            (0.50 + 0.50 * p.body.metabolic_efficiency) * cadence.metabolism_ticks as f32 / horizon * steps as f32;
        BodyEventDelta { energy: -cost.clamp(0.0, 1.0), ..BodyEventDelta::zero() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentReadiness {
    pub last_update_tick: Tick,
    pub age_ticks: Tick,
    pub maturation: f32,
    pub puberty_reached: bool,
    pub critical_period_active: bool,
    pub critical_period_plasticity_bias: f32,
    pub biochemical_expression: f32,
    pub sleep_maturation_ready: bool,
    pub migration_ready: bool,
}

impl DevelopmentReadiness {
    fn derive(p: &CreaturePhenotype, age: Tick, last_update_tick: Tick) -> ContractResult<Self> {
        let s = p.development_state_at(age)?;
        let maturation = s.maturation.raw();
        let gate = p.development.biochemical_activation_maturation.raw();
        Self {
            last_update_tick,
            age_ticks: age,
            maturation,
            puberty_reached: age >= p.development.puberty_tick,
            critical_period_active: !s.open_critical_periods.is_empty(),
            critical_period_plasticity_bias: s.open_critical_periods.first().map_or(0.0, |c| c.plasticity_bias.raw()),
            biochemical_expression: if gate == 0.0 { 1.0 } else { (maturation / gate).clamp(0.0, 1.0) },
            sleep_maturation_ready: maturation
                >= p.brain_genome.developmental_schedule.sleep_pressure_maturation_gate.raw(),
            migration_ready: maturation >= p.development.migration_checkpoint.raw(),
        }
        .validated()
    }
}

impl Validate for DevelopmentReadiness {
    fn validate_contract(&self) -> ContractResult<()> {
        Tick::validate_monotonic(self.last_update_tick, self.age_ticks)?;
        validate_unit_values(&[self.maturation, self.critical_period_plasticity_bias, self.biochemical_expression])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReproductionReadiness {
    pub last_update_tick: Tick,
    pub puberty_reached: bool,
    pub healthy_enough: bool,
    pub energy_sufficient: bool,
    pub hormone_ready: bool,
    pub mating_opportunity: f32,
    pub ready: bool,
}

impl ReproductionReadiness {
    fn physiological_flags(body: BodyState, h: &HomeostaticSnapshot, p: &CreaturePhenotype) -> (bool, bool, bool) {
        (
            body.health >= 0.55 && body.injury <= 0.45,
            body.energy >= 0.35 && h.drives.brain_atp >= 0.25,
            h.drives.reproductive_drive >= p.chemistry.reproductive_threshold
                && h.hormones.developmental_hormone >= 0.20,
        )
    }
    fn is_fresh_at_age(&self, age: Tick, reproduction_ticks: u32) -> bool {
        reproduction_ticks > 0
            && age.raw() >= self.last_update_tick.raw()
            && age.raw() - self.last_update_tick.raw() < u64::from(reproduction_ticks)
    }
    fn derive(
        last_update_tick: Tick,
        body: BodyState,
        h: &HomeostaticSnapshot,
        dev: DevelopmentReadiness,
        mating_opportunity: f32,
        p: &CreaturePhenotype,
    ) -> ContractResult<Self> {
        let (healthy_enough, energy_sufficient, hormone_ready) = Self::physiological_flags(body, h, p);
        let ready = dev.puberty_reached
            && healthy_enough
            && energy_sufficient
            && hormone_ready
            && mating_opportunity >= 0.50
            && p.reproduction.fertility > 0.0;
        Self {
            last_update_tick,
            puberty_reached: dev.puberty_reached,
            healthy_enough,
            energy_sufficient,
            hormone_ready,
            mating_opportunity,
            ready,
        }
        .validated()
    }
}

impl Validate for ReproductionReadiness {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_unit_values(&[self.mating_opportunity])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct PendingPredictionResidualV1 {
    schema_version: u16,
    source_tick: Tick,
    source_sequence_id: ExperienceSequenceId,
    graph_epoch: u64,
    activity: f32,
    confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiochemistryState {
    #[serde(default, skip_serializing_if = "crate::chemistry::BiologicalValueProfile::is_default")]
    value_profile: crate::chemistry::BiologicalValueProfile,
    pub source_genome_id: GenomeId,
    pub tick: Tick,
    pub body: BodyState,
    pub homeostasis: HomeostaticSnapshot,
    graph_state: BiochemicalGraphState,
    biochemical_work: BiochemicalWorkReceipt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_prediction_residual: Option<PendingPredictionResidualV1>,
    pub development: DevelopmentReadiness,
    pub reproduction: ReproductionReadiness,
    pub cadence: BiochemistryCadence,
}

impl BiochemistryState {
    pub fn new(p: &CreaturePhenotype, tick: Tick) -> ContractResult<Self> {
        Self::new_with_age(p, tick, tick)
    }
    pub fn new_with_age(p: &CreaturePhenotype, tick: Tick, age: Tick) -> ContractResult<Self> {
        p.brain_genome.validate_contract()?;
        p.chemistry.endocrine.validate_contract()?;
        let cadence = BiochemistryCadence::early_mammal();
        cadence.validate_contract()?;
        let body = BodyState::baseline(p);
        let development = DevelopmentReadiness::derive(p, age, cadence_boundary(age, cadence.development_ticks))?;
        let mut graph_state =
            BiochemicalGraphState::new(&p.chemistry.biochemical, tick, development.biochemical_expression)?;
        let homeostasis =
            graph_state.developmental_homeostasis(&p.chemistry.biochemical, development.puberty_reached)?;
        let reproduction = ReproductionReadiness::derive(
            cadence_boundary(age, cadence.reproduction_ticks),
            body,
            &homeostasis,
            development,
            0.0,
            p,
        )?;
        let v = Self {
            source_genome_id: p.source_genome_id,
            value_profile: p.chemistry.biochemical.value_profile(),
            tick,
            body,
            homeostasis,
            graph_state,
            biochemical_work: BiochemicalWorkReceipt::default(),
            pending_prediction_residual: None,
            development,
            reproduction,
            cadence,
        };
        v.validate_against(p)?;
        Ok(v)
    }
    pub fn advance(&self, next_tick: Tick, event: BodyEventDelta, p: &CreaturePhenotype) -> ContractResult<Self> {
        Tick::validate_monotonic(self.tick, next_tick)?;
        let age = Tick(self.development.age_ticks.raw().saturating_add(next_tick.raw() - self.tick.raw()));
        self.advance_with_age(next_tick, age, event, p)
    }
    pub fn with_prediction_residual_pulse(
        &self,
        source_sequence_id: ExperienceSequenceId,
        graph_epoch: u64,
        activity: f32,
        confidence: f32,
    ) -> ContractResult<Self> {
        self.validate_contract()?;
        bail_if!(self.pending_prediction_residual.is_some(), ContractError::LearningEvidenceMismatch);
        Self {
            pending_prediction_residual: Some(PendingPredictionResidualV1 {
                schema_version: 1,
                source_tick: self.tick,
                source_sequence_id,
                graph_epoch,
                activity,
                confidence,
            }),
            ..*self
        }
        .validated()
    }
    pub fn advance_with_age(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        p: &CreaturePhenotype,
    ) -> ContractResult<Self> {
        self.advance_with_neural_emission(next_tick, next_age, event, None, p)
    }
    pub fn advance_with_neural_emission(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        p: &CreaturePhenotype,
    ) -> ContractResult<Self> {
        self.advance_with_organ_aging(
            next_tick,
            next_age,
            event,
            neural,
            p,
            ThermalBalanceCandidate::default(),
            AwakeRestEventV1::NONE,
            true,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_organ_aging(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        p: &CreaturePhenotype,
        thermal_balance: ThermalBalanceCandidate,
        awake_rest: AwakeRestEventV1,
        age_organs: bool,
    ) -> ContractResult<Self> {
        awake_rest.validate_for(event, &p.chemistry.biochemical)?;
        validate_unit_values(&[thermal_balance.passive_relief, thermal_balance.passive_organ_repair])?;
        self.validate_against(p)?;
        event.validate_contract()?;
        p.brain_genome.validate_contract()?;
        bail_if!(p.source_genome_id != self.source_genome_id, ContractError::InvalidId);
        Tick::validate_monotonic(self.tick, next_tick)?;
        Tick::validate_monotonic(self.development.age_ticks, next_age)?;
        Tick::validate_monotonic(next_age, next_tick)?;
        let cap = self.cadence.max_catch_up_steps;
        let metabolic_steps = crossed_boundaries(self.tick, next_tick, self.cadence.metabolism_ticks, cap);
        let dev_steps = crossed_boundaries(self.development.age_ticks, next_age, self.cadence.development_ticks, cap);
        let repro_steps =
            crossed_boundaries(self.development.age_ticks, next_age, self.cadence.reproduction_ticks, cap);
        let (energy_use, repair_signal) = self.graph_state.organ_regulation(&p.chemistry.biochemical)?;
        let upkeep = PassiveBodyUpkeepPolicy::upkeep_event(p, self.cadence, metabolic_steps);
        let sleep_rate = if event.sleep_recovery > 0.0 {
            self.graph_state.sleep_metabolic_rate(&p.chemistry.biochemical)?.unwrap_or(1.0)
        } else {
            1.0
        };
        let turnover = p.body.metabolic_turnover;
        let mut event = BodyEventDelta {
            energy: signed_clamp((event.energy + upkeep.energy * energy_use.unwrap_or(1.0) * sleep_rate) * turnover),
            ..event
        };
        let mut body = self.body.apply_event(
            self.tick,
            next_tick,
            event,
            p,
            cap,
            energy_use,
            repair_signal,
            sleep_rate,
            thermal_balance,
        );
        if age_organs {
            body.age_organs(PassiveBodyUpkeepPolicy::senescence_dose(self.development.age_ticks, next_age, p));
        }
        body.validate_contract()?;
        let development = if dev_steps > 0 {
            DevelopmentReadiness::derive(p, next_age, cadence_boundary(next_age, self.cadence.development_ticks))?
        } else {
            DevelopmentReadiness { age_ticks: next_age, ..self.development }
        };
        let expr = development.biochemical_expression;
        let pending_frame = self
            .pending_prediction_residual
            .map(|pulse| {
                if let Some(f) = neural {
                    f.validate_contract()?;
                }
                let mut emissions = neural.map_or_else(Vec::new, |f| f.emissions.clone());
                emissions.push(NeuralEmission::new(
                    NeuralEmissionClass::PredictionResidual,
                    pulse.activity,
                    pulse.confidence,
                )?);
                NeuralEmissionFrame::new(
                    neural.map_or(self.tick, |f| f.source_tick),
                    neural.map_or(pulse.graph_epoch, |f| f.graph_epoch),
                    emissions,
                )
            })
            .transpose()?;
        if !development.puberty_reached {
            event.mating_opportunity = 0.0;
            event.mate_scent = 0.0;
        }
        let mut chemical_input = event;
        if event.mate_scent > 0.0 {
            let (healthy, fueled, _) = ReproductionReadiness::physiological_flags(body, &self.homeostasis, p);
            if healthy && fueled {
                let rise = (event.mate_scent - self.homeostasis.drives.reproductive_drive).max(0.0);
                chemical_input.mating_opportunity = (event.mating_opportunity + rise * 0.08).min(1.0);
            }
        }
        let (mut graph_state, biochemical_work) = self.graph_state.advance_with_awake_rest_event_v1(
            next_tick,
            body,
            chemical_input,
            pending_frame.as_ref().or(neural),
            &p.chemistry.biochemical,
            expr,
            awake_rest,
        )?;
        let homeostasis =
            graph_state.developmental_homeostasis(&p.chemistry.biochemical, development.puberty_reached)?;
        let reproduction = if repro_steps > 0 {
            ReproductionReadiness::derive(
                cadence_boundary(next_age, self.cadence.reproduction_ticks),
                body,
                &homeostasis,
                development,
                event.mating_opportunity,
                p,
            )?
        } else if event.mating_opportunity > 0.0 || self.reproduction.mating_opportunity > 0.0 {
            ReproductionReadiness::derive(
                self.reproduction.last_update_tick,
                body,
                &homeostasis,
                development,
                event.mating_opportunity.max(self.reproduction.mating_opportunity),
                p,
            )?
        } else {
            self.reproduction
        };
        let value = Self {
            source_genome_id: self.source_genome_id,
            value_profile: self.value_profile,
            tick: next_tick,
            body,
            homeostasis,
            graph_state,
            biochemical_work,
            pending_prediction_residual: None,
            development,
            reproduction,
            cadence: self.cadence,
        };
        value.validate_against(p)?;
        Ok(value)
    }
    pub fn is_reproduction_ready_at(&self, current_tick: Tick, current_age: Tick, p: &CreaturePhenotype) -> bool {
        let (healthy, energy, hormone) = ReproductionReadiness::physiological_flags(self.body, &self.homeostasis, p);
        self.tick == current_tick
            && self.homeostasis.tick == current_tick
            && self.development.age_ticks == current_age
            && self.reproduction.is_fresh_at_age(current_age, self.cadence.reproduction_ticks)
            && self.reproduction.ready
            && self.reproduction.mating_opportunity >= 0.50
            && self.development.puberty_reached
            && healthy
            && energy
            && hormone
            && p.reproduction.fertility > 0.0
    }
    pub fn observe_same_tick_mating_opportunity(&mut self, opp: f32, p: &CreaturePhenotype) -> ContractResult<()> {
        validate_unit_values(&[opp])?;
        if !self.development.puberty_reached || opp <= self.reproduction.mating_opportunity {
            return Ok(());
        }
        self.reproduction = ReproductionReadiness::derive(
            self.reproduction.last_update_tick,
            self.body,
            &self.homeostasis,
            self.development,
            opp,
            p,
        )?;
        Ok(())
    }
    pub fn validate_against(&self, p: &CreaturePhenotype) -> ContractResult<()> {
        self.validate_contract()?;
        bail_if!(
            self.source_genome_id != p.source_genome_id
                || self.value_profile != p.chemistry.biochemical.value_profile(),
            ContractError::InvalidId,
        );
        self.graph_state.validate_against(&p.chemistry.biochemical)
    }
    pub fn pay_egg_cost(&mut self, p: &CreaturePhenotype) -> ContractResult<f32> {
        self.validate_against(p)?;
        bail_if!(!self.development.puberty_reached, ContractError::InvalidId);
        let mut next = *self;
        let inv = (0.20 + 0.30 * p.reproduction.parental_investment).min((next.body.energy - 0.20).max(0.0));
        let cost = next.body.debit_energy_pro_rata(0.10 * inv)?;
        let graph = &p.chemistry.biochemical;
        if next.graph_state.mating_stimulus(graph) {
            let d = next.graph_state.derive_homeostasis(graph)?.drives;
            next.homeostasis.drives.reproductive_drive = d.reproductive_drive;
            next.homeostasis.drives.loneliness = d.loneliness;
            next.homeostasis.drives.fatigue = d.fatigue;
        }
        next.reproduction = ReproductionReadiness::derive(
            next.reproduction.last_update_tick,
            next.body,
            &next.homeostasis,
            next.development,
            next.reproduction.mating_opportunity,
            p,
        )?;
        *self = next;
        Ok(cost)
    }
    ref_getters! { graph_state: &BiochemicalGraphState }
    copy_getters! { value_profile: crate::chemistry::BiologicalValueProfile, biochemical_work: BiochemicalWorkReceipt }
    pub fn neural_receptor_frame(&self, p: &CreaturePhenotype) -> ContractResult<NeuralReceptorFrame> {
        self.graph_state.neural_receptor_frame(&p.chemistry.biochemical)
    }
    pub fn apply_chemical_overrides(&mut self, p: &CreaturePhenotype, o: &ChemicalOverrides) -> ContractResult<()> {
        use crate::biochemical_graph::{set_drive, set_endocrine, DriveChannel};
        use crate::BiochemicalTargetLocus as T;
        o.validate_contract()?;
        self.validate_against(p)?;
        if o.is_empty() {
            return Ok(());
        }
        let mut next = *self;
        let graph = &p.chemistry.biochemical;
        for (locus, level) in o.channels() {
            next.graph_state.set_target_concentration(graph, locus, level)?;
        }
        let puberty = next.development.puberty_reached;
        next.homeostasis = next.graph_state.developmental_homeostasis(graph, puberty)?;
        for (locus, level) in o.channels() {
            match locus {
                T::Drive(DriveChannel::Reproductive) if !puberty => {}
                T::Drive(channel) => set_drive(&mut next.homeostasis.drives, channel, level),
                T::Endocrine(channel) => set_endocrine(&mut next.homeostasis.hormones, channel, level),
                _ => unreachable!("overrides only address drive and endocrine channels"),
            }
        }
        if let Some(energy) = o.energy {
            next.body.set_energy(energy)?;
        }
        next.validate_against(p)?;
        *self = next;
        Ok(())
    }
}

// The workbench merges named overrides before applying them to the graph and the live snapshot.
macro_rules! chemical_overrides {
    ($($field:ident => $kind:ident($channel:expr)),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct ChemicalOverrides {
            $(#[serde(default, skip_serializing_if = "Option::is_none")]
            pub $field: Option<f32>,)+
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub energy: Option<f32>,
        }

        impl ChemicalOverrides {
            fn channels(&self) -> impl Iterator<Item = (crate::BiochemicalTargetLocus, f32)> {
                use crate::biochemical_graph::DriveChannel;
                use crate::EndocrineChannel;
                [$(self.$field.map(|v| (crate::BiochemicalTargetLocus::$kind($channel), v))),+]
                    .into_iter().flatten()
            }
            pub fn merge_from(&mut self, other: &Self) {
                $(self.$field = other.$field.or(self.$field);)+
                self.energy = other.energy.or(self.energy);
            }
        }
    };
}

chemical_overrides! {
    hunger => Drive(DriveChannel::Hunger),
    fatigue => Drive(DriveChannel::Fatigue),
    fear => Drive(DriveChannel::Fear),
    pain => Drive(DriveChannel::Pain),
    loneliness => Drive(DriveChannel::Loneliness),
    curiosity => Drive(DriveChannel::Curiosity),
    brain_atp => Drive(DriveChannel::BrainAtp),
    temperature_stress => Drive(DriveChannel::TemperatureStress),
    reproductive_drive => Drive(DriveChannel::Reproductive),
    boredom => Drive(DriveChannel::Extension0),
    drive_ext1 => Drive(DriveChannel::Extension1),
    adrenaline => Endocrine(EndocrineChannel::Adrenaline),
    cortisol => Endocrine(EndocrineChannel::Cortisol),
    dopamine => Endocrine(EndocrineChannel::Dopamine),
    oxytocin => Endocrine(EndocrineChannel::Oxytocin),
    serotonin => Endocrine(EndocrineChannel::Serotonin),
    acetylcholine => Endocrine(EndocrineChannel::Acetylcholine),
    learning_modulator => Endocrine(EndocrineChannel::LearningModulator),
    developmental_hormone => Endocrine(EndocrineChannel::DevelopmentalHormone),
    sleep_pressure => Endocrine(EndocrineChannel::SleepPressure),
    praise => Endocrine(EndocrineChannel::Extension0),
    endo_ext1 => Endocrine(EndocrineChannel::Extension1),
}

impl ChemicalOverrides {
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }
}

impl Validate for ChemicalOverrides {
    fn validate_contract(&self) -> ContractResult<()> {
        for v in self.channels().map(|(_, v)| v).chain(self.energy) {
            bail_if!(!(0.0..=1.0).contains(&v), ScalarOutOfRange);
        }
        Ok(())
    }
}

impl Validate for BiochemistryState {
    fn validate_contract(&self) -> ContractResult<()> {
        self.value_profile.validate_contract()?;
        self.source_genome_id.validate()?;
        self.body.validate_contract()?;
        self.homeostasis.validate_contract()?;
        self.graph_state.validate_contract()?;
        self.development.validate_contract()?;
        self.reproduction.validate_contract()?;
        self.cadence.validate_contract()?;
        if let Some(pulse) = self.pending_prediction_residual {
            bail_if!(pulse.schema_version != 1 || pulse.graph_epoch == 0, ContractError::InvalidDecisionEvidence);
            pulse.source_sequence_id.validate()?;
            NeuralEmission::new(NeuralEmissionClass::PredictionResidual, pulse.activity, pulse.confidence)?;
            bail_if!(pulse.source_tick != self.tick, ContractError::NonMonotonicTick);
        }
        reject_if(
            self.homeostasis.tick != self.tick
                || self.graph_state.tick() != self.tick
                || self.development.age_ticks.raw() > self.tick.raw()
                || self.development.last_update_tick.raw() > self.tick.raw()
                || self.reproduction.last_update_tick.raw() > self.development.age_ticks.raw()
                || self.reproduction.last_update_tick.raw() > self.tick.raw(),
            ContractError::NonMonotonicTick,
        )
    }
}

fn crossed_boundaries(from: Tick, to: Tick, period: u32, cap: u32) -> u32 {
    let p = u64::from(period);
    u32::try_from((to.raw() / p - from.raw() / p).min(u64::from(cap))).unwrap_or(cap)
}
fn rounded_ticks(v: f64) -> u64 {
    let r = v.round();
    if !r.is_finite() || r <= 0.0 {
        0
    } else if r >= u64::MAX as f64 {
        u64::MAX
    } else {
        r as u64
    }
}
fn cadence_boundary(tick: Tick, period: u32) -> Tick {
    let p = u64::from(period);
    Tick(tick.raw() / p * p)
}
fn validate_unit_values(values: &[f32]) -> ContractResult<()> {
    for &v in values {
        validate_finite(v)?;
        bail_if!(!(0.0..=1.0).contains(&v), ScalarOutOfRange);
    }
    Ok(())
}
fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}
fn signed_clamp(v: f32) -> f32 {
    v.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, MeasuredPhysiologyTransition};

    #[test]
    fn food_relief_is_greater_when_biology_is_hungry_than_when_sated() {
        let phenotype = CreatureGenome::early_mammal_founder(
            0xE10_3201,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap(),
        )
        .unwrap()
        .express()
        .unwrap();
        let initial = BiochemistryState::new(&phenotype, Tick(600)).unwrap();
        let food = BodyEventDelta { energy: 0.3, nutrition: 0.6, ..BodyEventDelta::zero() };
        let (mut sated, mut hungry) = (initial, initial);
        hungry.body.set_energy(0.1).unwrap();
        for tick in 601..=603 {
            sated = sated.advance(Tick(tick), food, &phenotype).unwrap();
            hungry = hungry.advance(Tick(tick), BodyEventDelta::zero(), &phenotype).unwrap();
        }
        assert!(hungry.homeostasis.drives.hunger > 0.5 && sated.homeostasis.drives.hunger <= 0.05);
        let reward = |before: BiochemistryState, ev| {
            MeasuredPhysiologyTransition::new(before, before.advance(Tick(604), ev, &phenotype).unwrap())
                .unwrap()
                .homeostatic_improvement()
        };
        assert!(
            reward(hungry, food) - reward(hungry, BodyEventDelta::zero())
                > reward(sated, food) - reward(sated, BodyEventDelta::zero()) + 0.02
        );
        assert!(reward(hungry, food) > reward(sated, food));
    }

    #[test]
    fn globally_fatal_damage_cannot_be_repaired_before_terminal_check() {
        let phenotype = CreatureGenome::early_mammal_founder(
            0xE10_3202,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap()
        .express()
        .unwrap();
        let mut body = BodyState::baseline(&phenotype);
        body.set_health(0.01).unwrap();
        body.set_energy(0.8).unwrap();
        let event = BodyEventDelta { damage: 1.0, sleep_recovery: 1.0, ..BodyEventDelta::zero() };
        let run = |b: BodyState, ev, rep| {
            b.apply_event(
                Tick(0),
                Tick(12),
                ev,
                &phenotype,
                MAX_BIOCHEMISTRY_CATCH_UP_STEPS,
                Some(0.0),
                rep,
                1.0,
                ThermalBalanceCandidate::default(),
            )
        };
        let without_repair = run(body, event, Some(0.0));
        assert!(without_repair.health == 0.0 && without_repair.energy > 0.0);
        for repair in [Some(1.0), None] {
            let after = run(body, event, repair);
            assert_eq!(after, without_repair);
            assert!(PassiveBodyUpkeepPolicy::is_terminal(&after, 12, &phenotype));
            assert_eq!(
                run(without_repair, BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() }, repair).health,
                0.0
            );
        }
    }

    #[test]
    fn chemical_overrides_update_graph_homeostasis_receptors_and_reject_out_of_range() {
        let phenotype = CreatureGenome::early_mammal_founder(
            0xE10_3200,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap(),
        )
        .unwrap()
        .express()
        .unwrap();
        let mut state = BiochemistryState::new(&phenotype, Tick(10)).unwrap();
        let overrides = ChemicalOverrides {
            hunger: Some(0.85),
            pain: Some(0.10),
            temperature_stress: Some(0.75),
            drive_ext1: Some(0.80),
            adrenaline: Some(0.90),
            cortisol: Some(0.60),
            energy: Some(0.45),
            ..ChemicalOverrides::default()
        };
        state.apply_chemical_overrides(&phenotype, &overrides).unwrap();
        state.validate_against(&phenotype).unwrap();
        assert!((state.homeostasis.drives.hunger - 0.85).abs() < 1e-6);
        assert!((state.homeostasis.drives.pain - 0.10).abs() < 1e-6);
        assert!((state.homeostasis.drives.temperature_stress - 0.75).abs() < 1e-6);
        assert!((state.homeostasis.drives.extension[1] - 0.80).abs() < 1e-6);
        assert!((state.homeostasis.hormones.adrenaline - 0.90).abs() < 1e-6);
        assert!((state.homeostasis.hormones.cortisol - 0.60).abs() < 1e-6);
        assert!((state.body.energy - 0.45).abs() < 1e-6);
        assert!(
            state
                .neural_receptor_frame(&phenotype)
                .unwrap()
                .activation_for(crate::NeuralReceptorClass::RegionalExcitability)
                >= 0.85
        );
        assert_eq!(serde_json::from_str::<ChemicalOverrides>(r#"{"drive_ext1":0.65}"#).unwrap().drive_ext1, Some(0.65));
        assert!(serde_json::from_str::<ChemicalOverrides>(r#"{"thirst":0.65}"#).is_err());
        assert!(state
            .apply_chemical_overrides(
                &phenotype,
                &ChemicalOverrides { hunger: Some(1.2), ..ChemicalOverrides::default() }
            )
            .is_err());
    }
}
