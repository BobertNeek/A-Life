//! Bounded multi-rate body, chemistry, development, and reproduction integration.

use serde::{Deserialize, Serialize};

use crate::{
    validate_finite, BiochemicalGraphState, BiochemicalGraphStepTrace, BiochemicalWorkReceipt, CreaturePhenotype,
    DriveSnapshot, EndocrineSnapshot, ExperienceSequenceId, GenomeId, HomeostaticSnapshot, NeuralEmission,
    NeuralEmissionClass, NeuralEmissionFrame, NeuralReceptorFrame, ScaffoldContractError, Tick, Validate,
};

pub const MAX_BIOCHEMISTRY_CATCH_UP_STEPS: u32 = 64;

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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.fast_hormone_ticks == 0
            || self.metabolism_ticks < self.fast_hormone_ticks
            || self.development_ticks < self.metabolism_ticks
            || self.reproduction_ticks < self.development_ticks
            || self.max_catch_up_steps == 0
            || self.max_catch_up_steps > MAX_BIOCHEMISTRY_CATCH_UP_STEPS
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(())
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

pub const ORGAN_KIND_COUNT: usize = 6;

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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_unit_values(&[
            self.energy,
            self.integrity,
            self.damage,
            self.temperature_stress,
            self.repair_capacity,
            self.energetic_cost,
        ])?;
        if self.cadence_ticks == 0 || self.exposed_locus == 0 {
            return Err(ScaffoldContractError::InvalidGeneticBounds);
        }
        Ok(())
    }
}

impl BodyState {
    fn inherited_repair_capacity(phenotype: &CreaturePhenotype) -> f32 {
        clamp01(0.35 + 0.55 * phenotype.body.injury_resistance)
    }
    fn age_organs(&mut self, wear: f32) {
        if wear <= 0.0 {
            return;
        }
        for organ in &mut self.organs {
            let load = 0.75
                + 2.0 * organ.energetic_cost
                + 0.35 * (1.0 - organ.energy)
                + 0.4 * organ.temperature_stress
                + 0.3 * organ.damage;
            let loss = wear * load;
            organ.integrity = clamp01(organ.integrity - loss);
            organ.damage = clamp01(organ.damage + loss);
            organ.repair_capacity = clamp01(organ.repair_capacity - 0.65 * loss);
        }
        self.refresh_compatibility_projections();
    }
    fn baseline(phenotype: &CreaturePhenotype) -> Self {
        let energy = clamp01(0.50 + 0.50 * phenotype.body.metabolic_efficiency);
        let organs = OrganKind::ALL.map(|kind| OrganPhysiology {
            kind,
            energy,
            integrity: 1.0,
            damage: 0.0,
            temperature_stress: 0.0,
            repair_capacity: Self::inherited_repair_capacity(phenotype),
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
        let mut value = Self { organs, energy, health: 1.0, injury: 0.0, temperature_stress: 0.0, sleeping: false };
        value.refresh_compatibility_projections();
        value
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
        let temperature_stress =
            if !thermal_balance.suppress_sleep_thermal_relief && thermal_balance.passive_relief == 0.0 {
                // Keep the literal legacy arithmetic path, including signed zero.
                clamp01(
                    self.temperature_stress + event.temperature_stress * (1.0 - phenotype.body.temperature_tolerance)
                        - recovery * 0.20,
                )
            } else if thermal_balance.suppress_sleep_thermal_relief {
                // Candidate V2: continued measured external exposure is not erased
                // by the inherited sleep-cooling shortcut. Every other sleep effect
                // still uses `recovery` and the unmodified event below.
                clamp01(
                    self.temperature_stress + event.temperature_stress * (1.0 - phenotype.body.temperature_tolerance)
                        - thermal_balance.passive_relief,
                )
            } else {
                clamp01(
                    self.temperature_stress + event.temperature_stress * (1.0 - phenotype.body.temperature_tolerance)
                        - recovery * 0.20
                        - thermal_balance.passive_relief,
                )
            };
        let mut organs = self.organs;
        for organ in &mut organs {
            let local_damage = match organ.kind {
                OrganKind::Circulatory | OrganKind::Locomotor => injury_gain,
                OrganKind::NeuralSupport => injury_gain * 0.35,
                _ => injury_gain * 0.15,
            };
            organ.damage = clamp01(organ.damage + local_damage);
            organ.integrity = clamp01(organ.integrity - local_damage);
        }
        // Ordinary repair cannot revive a globally terminal body before the
        // world checks death. A locally exhausted organ can still recover when
        // another organ retains integrity.
        let can_repair = organs.iter().any(|organ| organ.integrity > 0.0);
        for organ in &mut organs {
            let cadence_steps = crossed_boundaries(previous_tick, next_tick, organ.cadence_ticks, max_catch_up_steps);
            let event_share = match organ.kind {
                OrganKind::Locomotor => event.energy * 0.35,
                OrganKind::NeuralSupport => event.energy * 0.25,
                OrganKind::Circulatory => event.energy * 0.20,
                _ => event.energy * 0.10,
            };
            let nutrition_gain = match organ.kind {
                OrganKind::Digestive => event.nutrition * phenotype.body.metabolic_efficiency,
                OrganKind::MetabolicReserve => event.nutrition * phenotype.body.metabolic_efficiency * 0.75,
                _ => event.nutrition * phenotype.body.metabolic_efficiency * 0.15,
            };
            let periodic_upkeep = organ.energetic_cost
                * 0.01
                * cadence_steps as f32
                * energy_use.unwrap_or(1.0)
                * match organ.kind {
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
            // Sleep is not nutrition, including for genomes without repair receptors.
            organ.energy = clamp01(organ.energy + event_share + nutrition_gain * digestion - periodic_upkeep);
            if can_repair {
                // Both chemical and legacy repair pay from local reserve.
                let repair = repair_signal.map_or(recovery * organ.repair_capacity, |signal| {
                    signal * organ.repair_capacity * cadence_steps as f32 * turnover
                });
                let repair = if event.ingested_repair_v1 > 0.0 {
                    repair + event.ingested_repair_v1 * organ.repair_capacity
                } else {
                    repair
                };
                let repair = if thermal_balance.passive_organ_repair > 0.0 {
                    repair + thermal_balance.passive_organ_repair * organ.repair_capacity * turnover
                } else {
                    repair
                };
                let repair = repair.min(organ.damage.max(1.0 - organ.integrity)).min(organ.energy);
                organ.damage = clamp01(organ.damage - repair);
                organ.integrity = clamp01(organ.integrity + repair);
                organ.energy -= repair;
            }
            organ.temperature_stress = if organ.kind == OrganKind::Thermoregulatory {
                temperature_stress
            } else {
                clamp01(temperature_stress * 0.25)
            };
        }
        let mut value = Self {
            organs,
            energy: self.energy,
            health: self.health,
            injury: self.injury,
            temperature_stress,
            sleeping: recovery > 0.0,
        };
        value.refresh_compatibility_projections();
        value
    }
    pub const fn organs(&self) -> &[OrganPhysiology; ORGAN_KIND_COUNT] {
        &self.organs
    }
    pub fn organ(&self, kind: OrganKind) -> &OrganPhysiology {
        &self.organs[kind as usize]
    }
    pub fn set_energy(&mut self, energy: f32) -> Result<(), ScaffoldContractError> {
        if !energy.is_finite() || !(0.0..=1.0).contains(&energy) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        for organ in &mut self.organs {
            organ.energy = energy;
        }
        self.refresh_compatibility_projections();
        Ok(())
    }

    /// Debit the current body-energy projection from local organ reserves in
    /// proportion to each organ's reserve. This preserves local heterogeneity
    /// while reducing the compatibility mean by the applied debit.
    pub fn debit_energy_pro_rata(&mut self, requested_debit: f32) -> Result<f32, ScaffoldContractError> {
        validate_finite(requested_debit)?;
        if requested_debit < 0.0 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.validate_contract()?;
        let applied_debit = requested_debit.min(self.energy);
        if applied_debit == 0.0 {
            return Ok(0.0);
        }
        let total_energy = self.organs.iter().map(|organ| organ.energy).sum::<f32>();
        let total_debit = applied_debit * ORGAN_KIND_COUNT as f32;
        let scale = (1.0 - total_debit / total_energy).max(0.0);
        for organ in &mut self.organs {
            organ.energy = clamp01(organ.energy * scale);
        }
        self.refresh_compatibility_projections();
        Ok(applied_debit)
    }
    pub fn set_health(&mut self, health: f32) -> Result<(), ScaffoldContractError> {
        if !health.is_finite() || !(0.0..=1.0).contains(&health) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        for organ in &mut self.organs {
            organ.integrity = health;
            organ.damage = 1.0 - health;
        }
        self.refresh_compatibility_projections();
        Ok(())
    }
    fn projected_values(&self) -> (f32, f32, f32, f32) {
        let divisor = ORGAN_KIND_COUNT as f32;
        let energy = self.organs.iter().map(|organ| organ.energy).sum::<f32>() / divisor;
        let health = self.organs.iter().map(|organ| organ.integrity).sum::<f32>() / divisor;
        let injury = self.organs.iter().map(|organ| organ.damage).sum::<f32>() / divisor;
        let temperature_stress = self.organs.iter().map(|organ| organ.temperature_stress).fold(0.0, f32::max);
        (energy, health, injury, temperature_stress)
    }
    fn refresh_compatibility_projections(&mut self) {
        let (energy, health, injury, temperature_stress) = self.projected_values();
        self.energy = energy;
        self.health = health;
        self.injury = injury;
        self.temperature_stress = temperature_stress;
    }
    pub fn migrate_legacy_v1(
        energy: f32,
        health: f32,
        injury: f32,
        temperature_stress: f32,
        sleeping: bool,
    ) -> Result<Self, ScaffoldContractError> {
        validate_unit_values(&[energy, health, injury, temperature_stress])?;
        let organs = OrganKind::ALL.map(|kind| OrganPhysiology {
            kind,
            energy,
            integrity: health,
            damage: injury,
            temperature_stress,
            repair_capacity: 0.5,
            cadence_ticks: 1,
            energetic_cost: 0.1,
            exposed_locus: kind as u16 + 1,
        });
        let mut value = Self { organs, energy, health, injury, temperature_stress, sleeping };
        value.refresh_compatibility_projections();
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for BodyState {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_unit_values(&[self.energy, self.health, self.injury, self.temperature_stress])?;
        for (index, organ) in self.organs.iter().enumerate() {
            organ.validate_contract()?;
            if organ.kind != OrganKind::ALL[index] {
                return Err(ScaffoldContractError::InvalidGeneticBounds);
            }
        }
        let projected = self.projected_values();
        if self.energy.to_bits() != projected.0.to_bits()
            || self.health.to_bits() != projected.1.to_bits()
            || self.injury.to_bits() != projected.2.to_bits()
            || self.temperature_stress.to_bits() != projected.3.to_bits()
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

/// Nonpersistent research input to one biological interval. Amounts are already
/// integrated over the actual interval, never multiplied by command duration.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ThermalBalanceCandidate {
    pub passive_relief: f32,
    /// Set only for positive explicitly configured external contact exposure.
    /// Does not suppress sleep's fatigue, ATP, repair, or metabolic effects.
    pub suppress_sleep_thermal_relief: bool,
    /// Nonpersistent reserve-paid soothing tissue-repair assist for stationary,
    /// thermally comfortable, undamaged intervals. Never manufactures sleep,
    /// sleep metabolism, or free energy.
    pub passive_organ_repair: f32,
}

/// Ephemeral V1 research body event, deliberately outside the legacy wire ABI.
/// It carries no energy, food, reward or sleep dose. The inherited emitter owns
/// its biochemical effect; ordinary biology entry points always supply NONE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AwakeRestEventV1 {
    dose: f32,
}

impl AwakeRestEventV1 {
    pub const NONE: Self = Self { dose: 0.0 };

    /// World-measured, integrated dose for one authorized biological interval.
    pub fn new(dose: f32) -> Result<Self, ScaffoldContractError> {
        validate_unit_values(&[dose])?;
        Ok(Self { dose })
    }
    pub fn dose(self) -> f32 {
        self.dose
    }
    pub(crate) fn validate_for(
        self,
        event: BodyEventDelta,
        phenotype: &crate::BiochemicalPhenotype,
    ) -> Result<(), ScaffoldContractError> {
        validate_unit_values(&[self.dose])?;
        if self.dose > 0.0
            && (event.sleep_recovery != 0.0 || event.damage != 0.0 || !phenotype.supports_awake_rest_recovery_v1())
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyEventDelta {
    pub energy: f32,
    pub damage: f32,
    pub temperature_stress: f32,
    pub nutrition: f32,
    /// Repair substrate from a consumed material. Organs still pay the repair
    /// cost from their own reserve and terminal bodies cannot use it.
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
    pub ingested_repair_v1: f32,
    pub social_contact: f32,
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
    pub player_reward: f32,
    /// One-shot social disapproval, not injury or absence of reward.
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
    pub social_disapproval_v1: f32,
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
    pub play_stimulation: f32,
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
    pub perceived_novelty: f32,
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
    pub investigation: f32,
    pub sleep_recovery: f32,
    pub mating_opportunity: f32,
    /// Local courtship cue. Only contact can grant a mating opportunity.
    #[serde(default, skip_serializing_if = "is_zero_player_reward")]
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
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_signed_unit_values(&[self.energy])?;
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

fn is_zero_player_reward(value: &f32) -> bool {
    *value == 0.0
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
    pub fn reference_lifespan_ticks(phenotype: &CreaturePhenotype) -> u64 {
        let minutes = 10.0 + 50.0 * f64::from(phenotype.body.lifespan_scale.clamp(0.0, 1.0));
        rounded_ticks(minutes * 60.0 * f64::from(crate::WORLD_TICKS_PER_SECOND))
    }

    /// Integral of an increasing adult wear rate over the elapsed biological age.
    /// A saved old creature accumulates only the wear experienced since that save.
    fn senescence_dose(previous: Tick, next: Tick, phenotype: &CreaturePhenotype) -> f32 {
        let reference = Self::reference_lifespan_ticks(phenotype) as f64;
        let onset = reference * 0.25;
        if next.raw() as f64 <= onset {
            return 0.0;
        }
        let start = (previous.raw() as f64 - onset).max(0.0);
        let end = (next.raw() as f64 - onset).max(0.0);
        ((end - start) * (end + start) / (reference - onset).powi(2)) as f32
    }
    pub fn body_has_failed(body: &BodyState) -> bool {
        body.health <= 0.0 || body.energy <= 0.0
    }

    /// Compatibility for callers that previously queried a hard maximum.
    pub fn maximum_lifespan_ticks(phenotype: &CreaturePhenotype) -> u64 {
        Self::reference_lifespan_ticks(phenotype)
    }
    pub fn is_terminal(body: &BodyState, _age_ticks: u64, _phenotype: &CreaturePhenotype) -> bool {
        Self::body_has_failed(body)
    }
    pub fn is_terminal_with_age_death(
        body: &BodyState,
        _age_ticks: u64,
        _phenotype: &CreaturePhenotype,
        _enabled: bool,
    ) -> bool {
        Self::body_has_failed(body)
    }
    pub fn body_load(phenotype: &CreaturePhenotype) -> f32 {
        (Self::BODY_SIZE_LOAD_BASE + Self::BODY_SIZE_LOAD_SPAN * phenotype.body.size_scale)
            * (Self::EFFICIENCY_LOAD_BASE - Self::EFFICIENCY_LOAD_SPAN * phenotype.body.metabolic_efficiency)
    }
    pub fn reserve_horizon_ticks(phenotype: &CreaturePhenotype) -> u64 {
        let reference_ticks = f64::from(Self::REFERENCE_LIFETIME_TICKS);
        // Food reserve and maturation use their own metabolic timescale.
        let reserve_reference = rounded_ticks(
            reference_ticks * f64::from(Self::ADULT_LIFETIME_BASE_MULTIPLIER + phenotype.body.lifespan_scale),
        ) as f64;
        let body_load = f64::from(Self::body_load(phenotype).max(f32::EPSILON));
        rounded_ticks(
            (f64::from(Self::MATURATION_RESERVE_BUFFER) * reference_ticks)
                .max(f64::from(Self::NO_FOOD_RESERVE_FRACTION) * reserve_reference / body_load),
        )
    }
    pub fn upkeep_event(
        phenotype: &CreaturePhenotype,
        cadence: BiochemistryCadence,
        crossed_metabolism_steps: u32,
    ) -> BodyEventDelta {
        if crossed_metabolism_steps == 0 {
            return BodyEventDelta::zero();
        }
        let reserve_horizon_ticks = Self::reserve_horizon_ticks(phenotype).max(1) as f32;
        let baseline_energy = 0.50 + 0.50 * phenotype.body.metabolic_efficiency;
        let cost =
            baseline_energy * cadence.metabolism_ticks as f32 / reserve_horizon_ticks * crossed_metabolism_steps as f32;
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
    fn derive(phenotype: &CreaturePhenotype, age: Tick, last_update_tick: Tick) -> Result<Self, ScaffoldContractError> {
        let state = phenotype.development_state_at(age)?;
        let critical_period_active = !state.open_critical_periods.is_empty();
        let critical_period_plasticity_bias =
            state.open_critical_periods.first().map_or(0.0, |period| period.plasticity_bias.raw());
        let maturation = state.maturation.raw();
        let biochemical_gate = phenotype.development.biochemical_activation_maturation.raw();
        let biochemical_expression =
            if biochemical_gate == 0.0 { 1.0 } else { (maturation / biochemical_gate).clamp(0.0, 1.0) };
        let value = Self {
            last_update_tick,
            age_ticks: age,
            maturation,
            puberty_reached: age >= phenotype.development.puberty_tick,
            critical_period_active,
            critical_period_plasticity_bias,
            biochemical_expression,
            sleep_maturation_ready: maturation
                >= phenotype.brain_genome.developmental_schedule.sleep_pressure_maturation_gate.raw(),
            migration_ready: maturation >= phenotype.development.migration_checkpoint.raw(),
        };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for DevelopmentReadiness {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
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
    fn physiological_flags(
        body: BodyState,
        homeostasis: &HomeostaticSnapshot,
        phenotype: &CreaturePhenotype,
    ) -> (bool, bool, bool) {
        let healthy_enough = body.health >= 0.55 && body.injury <= 0.45;
        let energy_sufficient = body.energy >= 0.35 && homeostasis.drives.brain_atp >= 0.25;
        let hormone_ready = homeostasis.drives.reproductive_drive >= phenotype.chemistry.reproductive_threshold
            && homeostasis.hormones.developmental_hormone >= 0.20;
        (healthy_enough, energy_sufficient, hormone_ready)
    }
    fn is_fresh_at_age(&self, age: Tick, reproduction_ticks: u32) -> bool {
        reproduction_ticks > 0
            && age.raw() >= self.last_update_tick.raw()
            && age.raw() - self.last_update_tick.raw() < u64::from(reproduction_ticks)
    }
    fn derive(
        last_update_tick: Tick,
        body: BodyState,
        homeostasis: &HomeostaticSnapshot,
        development: DevelopmentReadiness,
        mating_opportunity: f32,
        phenotype: &CreaturePhenotype,
    ) -> Result<Self, ScaffoldContractError> {
        let (healthy_enough, energy_sufficient, hormone_ready) =
            Self::physiological_flags(body, homeostasis, phenotype);
        let ready = development.puberty_reached
            && healthy_enough
            && energy_sufficient
            && hormone_ready
            && mating_opportunity >= 0.50
            && phenotype.reproduction.fertility > 0.0;
        let value = Self {
            last_update_tick,
            puberty_reached: development.puberty_reached,
            healthy_enough,
            energy_sufficient,
            hormone_ready,
            mating_opportunity,
            ready,
        };
        value.validate_contract()?;
        Ok(value)
    }
}

impl Validate for ReproductionReadiness {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        validate_unit_values(&[self.mating_opportunity])
    }
}

/// Opt-in observational trace for one `BiochemistryState` step.
///
/// Captures exact biological/chemical accounting without modifying arithmetic
/// ordering or runtime behavior. Causal neural attribution remains separate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiochemistryStepTrace {
    pub from_tick: Tick,
    pub to_tick: Tick,
    pub body_before: BodyState,
    pub body_after: BodyState,
    pub effective_event: BodyEventDelta,
    pub drives_before: DriveSnapshot,
    pub drives_after: DriveSnapshot,
    pub hormones_before: EndocrineSnapshot,
    pub hormones_after: EndocrineSnapshot,
    pub puberty_reproductive_clamped: bool,
    pub graph: BiochemicalGraphStepTrace,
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
    // A snapshot of inherited valuation makes sealed credit reproducible without
    // a registry lookup. It cannot drift independently of the phenotype.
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
    pub fn new(phenotype: &CreaturePhenotype, tick: Tick) -> Result<Self, ScaffoldContractError> {
        Self::new_with_age(phenotype, tick, tick)
    }
    pub fn new_with_age(phenotype: &CreaturePhenotype, tick: Tick, age: Tick) -> Result<Self, ScaffoldContractError> {
        phenotype.brain_genome.validate_contract()?;
        phenotype.chemistry.endocrine.validate_contract()?;
        let cadence = BiochemistryCadence::early_mammal();
        cadence.validate_contract()?;
        let body = BodyState::baseline(phenotype);
        let development_tick = cadence_boundary(age, cadence.development_ticks);
        let development = DevelopmentReadiness::derive(phenotype, age, development_tick)?;
        let biochemical_expression = development.biochemical_expression;
        let mut graph_state =
            BiochemicalGraphState::new(&phenotype.chemistry.biochemical, tick, biochemical_expression)?;
        let homeostasis =
            graph_state.developmental_homeostasis(&phenotype.chemistry.biochemical, development.puberty_reached)?;
        let reproduction_tick = cadence_boundary(age, cadence.reproduction_ticks);
        let reproduction =
            ReproductionReadiness::derive(reproduction_tick, body, &homeostasis, development, 0.0, phenotype)?;
        let value = Self {
            source_genome_id: phenotype.source_genome_id,
            value_profile: phenotype.chemistry.biochemical.value_profile(),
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
        value.validate_against(phenotype)?;
        Ok(value)
    }
    pub fn advance(
        &self,
        next_tick: Tick,
        event: BodyEventDelta,
        phenotype: &CreaturePhenotype,
    ) -> Result<Self, ScaffoldContractError> {
        Tick::validate_monotonic(self.tick, next_tick)?;
        let elapsed = next_tick.raw() - self.tick.raw();
        let age = Tick(self.development.age_ticks.raw().saturating_add(elapsed));
        self.advance_with_age(next_tick, age, event, phenotype)
    }

    /// Stage measured successor error for the next successful biology update.
    /// The enclosing world transaction seals the source experience or rolls back.
    pub fn with_prediction_residual_pulse(
        &self,
        source_sequence_id: ExperienceSequenceId,
        graph_epoch: u64,
        activity: f32,
        confidence: f32,
    ) -> Result<Self, ScaffoldContractError> {
        self.validate_contract()?;
        if self.pending_prediction_residual.is_some() {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        let value = Self {
            pending_prediction_residual: Some(PendingPredictionResidualV1 {
                schema_version: 1,
                source_tick: self.tick,
                source_sequence_id,
                graph_epoch,
                activity,
                confidence,
            }),
            ..*self
        };
        value.validate_contract()?;
        Ok(value)
    }
    pub fn advance_with_age(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        phenotype: &CreaturePhenotype,
    ) -> Result<Self, ScaffoldContractError> {
        self.advance_with_neural_emission(next_tick, next_age, event, None, phenotype)
    }
    pub fn advance_with_neural_emission(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
    ) -> Result<Self, ScaffoldContractError> {
        self.advance_with_thermal_relief_candidate(next_tick, next_age, event, neural, phenotype, 0.0)
    }

    /// Explicit research input: measured passive thermal-load relief, not sleep,
    /// nutrition or reward. The ordinary entry points always supply zero.
    pub fn advance_with_thermal_relief_candidate(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
        thermal_relief: f32,
    ) -> Result<Self, ScaffoldContractError> {
        self.advance_with_thermal_balance_candidate(
            next_tick,
            next_age,
            event,
            neural,
            phenotype,
            ThermalBalanceCandidate {
                passive_relief: thermal_relief,
                suppress_sleep_thermal_relief: false,
                passive_organ_repair: 0.0,
            },
        )
    }

    /// Candidate V2 explicit thermal balance. Ordinary and V1 entry points keep
    /// the inherited sleep-cooling term through the wrapper above.
    pub fn advance_with_thermal_balance_candidate(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
        thermal_balance: ThermalBalanceCandidate,
    ) -> Result<Self, ScaffoldContractError> {
        self.advance_with_body_research_events_v1(
            next_tick,
            next_age,
            event,
            neural,
            phenotype,
            thermal_balance,
            AwakeRestEventV1::NONE,
        )
    }

    /// Additive explicit research input. No persistent switch or phase rewrite.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_body_research_events_v1(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
        thermal_balance: ThermalBalanceCandidate,
        awake_rest: AwakeRestEventV1,
    ) -> Result<Self, ScaffoldContractError> {
        self.advance_with_organ_aging(next_tick, next_age, event, neural, phenotype, thermal_balance, awake_rest, true)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_organ_aging(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
        thermal_balance: ThermalBalanceCandidate,
        awake_rest: AwakeRestEventV1,
        age_organs: bool,
    ) -> Result<Self, ScaffoldContractError> {
        self.advance_with_organ_aging_traced(
            next_tick,
            next_age,
            event,
            neural,
            phenotype,
            thermal_balance,
            awake_rest,
            age_organs,
            None,
        )
    }

    /// Opt-in observational step returning exact per-origin chemical accounting
    /// alongside the bit-identical next `BiochemistryState`.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_with_trace(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
        thermal_balance: ThermalBalanceCandidate,
        awake_rest: AwakeRestEventV1,
        age_organs: bool,
    ) -> Result<(Self, BiochemistryStepTrace), ScaffoldContractError> {
        let mut captured = None;
        let next = self.advance_with_organ_aging_traced(
            next_tick,
            next_age,
            event,
            neural,
            phenotype,
            thermal_balance,
            awake_rest,
            age_organs,
            Some(&mut captured),
        )?;
        Ok((next, captured.expect("trace populated on success")))
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_with_organ_aging_traced(
        &self,
        next_tick: Tick,
        next_age: Tick,
        event: BodyEventDelta,
        neural: Option<&NeuralEmissionFrame>,
        phenotype: &CreaturePhenotype,
        thermal_balance: ThermalBalanceCandidate,
        awake_rest: AwakeRestEventV1,
        age_organs: bool,
        trace_out: Option<&mut Option<BiochemistryStepTrace>>,
    ) -> Result<Self, ScaffoldContractError> {
        awake_rest.validate_for(event, &phenotype.chemistry.biochemical)?;
        validate_unit_values(&[thermal_balance.passive_relief, thermal_balance.passive_organ_repair])?;
        self.validate_against(phenotype)?;
        event.validate_contract()?;
        phenotype.brain_genome.validate_contract()?;
        if phenotype.source_genome_id != self.source_genome_id {
            return Err(ScaffoldContractError::InvalidId);
        }
        Tick::validate_monotonic(self.tick, next_tick)?;
        Tick::validate_monotonic(self.development.age_ticks, next_age)?;
        Tick::validate_monotonic(next_age, next_tick)?;
        let metabolic_steps =
            crossed_boundaries(self.tick, next_tick, self.cadence.metabolism_ticks, self.cadence.max_catch_up_steps);
        let development_steps = crossed_boundaries(
            self.development.age_ticks,
            next_age,
            self.cadence.development_ticks,
            self.cadence.max_catch_up_steps,
        );
        let reproduction_steps = crossed_boundaries(
            self.development.age_ticks,
            next_age,
            self.cadence.reproduction_ticks,
            self.cadence.max_catch_up_steps,
        );
        // Read the previous chemical state once. Body events feed the next chemistry
        // update below, closing the feedback loop without another simulation pass.
        let (energy_use, repair_signal) = self.graph_state.organ_regulation(&phenotype.chemistry.biochemical)?;
        let upkeep = PassiveBodyUpkeepPolicy::upkeep_event(phenotype, self.cadence, metabolic_steps);
        // Chemical state from the preceding interval regulates basal/organ
        // expenditure. Wake resumes normal expenditure immediately. Actual
        // measured cognitive work is debited separately, never discounted here.
        let sleep_metabolic_rate = if event.sleep_recovery > 0.0 {
            self.graph_state.sleep_metabolic_rate(&phenotype.chemistry.biochemical)?.unwrap_or(1.0)
        } else {
            1.0
        };
        // Nutrition is the material food input (applied independently per organ).
        // Signed energy is metabolic effort/recovery, including composite world
        // events, and follows the same inherited clock as upkeep and repair.
        let turnover = phenotype.body.metabolic_turnover;
        let event = BodyEventDelta {
            energy: signed_clamp(
                (event.energy + upkeep.energy * energy_use.unwrap_or(1.0) * sleep_metabolic_rate) * turnover,
            ),
            ..event
        };
        let mut body = self.body.apply_event(
            self.tick,
            next_tick,
            event,
            phenotype,
            self.cadence.max_catch_up_steps,
            energy_use,
            repair_signal,
            sleep_metabolic_rate,
            thermal_balance,
        );
        if age_organs {
            body.age_organs(PassiveBodyUpkeepPolicy::senescence_dose(self.development.age_ticks, next_age, phenotype));
        }
        body.validate_contract()?;
        let development = if development_steps > 0 {
            DevelopmentReadiness::derive(
                phenotype,
                next_age,
                cadence_boundary(next_age, self.cadence.development_ticks),
            )?
        } else {
            DevelopmentReadiness { age_ticks: next_age, ..self.development }
        };
        let biochemical_expression = development.biochemical_expression;
        let pending_frame = self
            .pending_prediction_residual
            .map(|pulse| {
                if let Some(frame) = neural {
                    frame.validate_contract()?;
                }
                let mut emissions = neural.map_or_else(Vec::new, |frame| frame.emissions.clone());
                emissions.push(NeuralEmission::new(
                    NeuralEmissionClass::PredictionResidual,
                    pulse.activity,
                    pulse.confidence,
                )?);
                NeuralEmissionFrame::new(
                    neural.map_or(self.tick, |frame| frame.source_tick),
                    neural.map_or(pulse.graph_epoch, |frame| frame.graph_epoch),
                    emissions,
                )
            })
            .transpose()?;
        let mut event = event;
        if !development.puberty_reached {
            event.mating_opportunity = 0.0;
            event.mate_scent = 0.0;
        }
        // Nearby mates prime the inherited reproductive emitter. Limit the
        // rise to the strength of the scent so a faint cue cannot saturate it.
        // The readiness check below receives only actual physical encounters.
        let mut chemical_input = event;
        if event.mate_scent > 0.0 {
            let (healthy, fueled, _) = ReproductionReadiness::physiological_flags(body, &self.homeostasis, phenotype);
            if healthy && fueled {
                let rise = (event.mate_scent - self.homeostasis.drives.reproductive_drive).max(0.0);
                chemical_input.mating_opportunity = (event.mating_opportunity + rise * 0.08).min(1.0);
            }
        }
        let mut graph_trace = trace_out.as_ref().map(|_| BiochemicalGraphStepTrace {
            from_tick: self.graph_state.tick(),
            to_tick: next_tick,
            developmental_expression: biochemical_expression,
            species: Vec::with_capacity(phenotype.chemistry.biochemical.species().len()),
            flows: Vec::new(),
        });
        let (mut graph_state, biochemical_work) = self.graph_state.advance_with_awake_rest_event_v1_traced(
            next_tick,
            body,
            chemical_input,
            pending_frame.as_ref().or(neural),
            &phenotype.chemistry.biochemical,
            biochemical_expression,
            awake_rest,
            graph_trace.as_mut(),
        )?;
        let (homeostasis, puberty_reproductive_clamped) = graph_state.developmental_homeostasis_traced(
            &phenotype.chemistry.biochemical,
            development.puberty_reached,
            graph_trace.as_mut(),
        )?;
        let reproduction = if reproduction_steps > 0 {
            ReproductionReadiness::derive(
                cadence_boundary(next_age, self.cadence.reproduction_ticks),
                body,
                &homeostasis,
                development,
                event.mating_opportunity,
                phenotype,
            )?
        } else if event.mating_opportunity > 0.0 || self.reproduction.mating_opportunity > 0.0 {
            // A mate encountered between cadence boundaries must not be
            // discarded: partners born on different ticks never share a
            // boundary. Keep the strongest opportunity for this window, but
            // recheck changing physiology without moving the freshness tick.
            ReproductionReadiness::derive(
                self.reproduction.last_update_tick,
                body,
                &homeostasis,
                development,
                event.mating_opportunity.max(self.reproduction.mating_opportunity),
                phenotype,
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
        value.validate_against(phenotype)?;
        if let (Some(slot), Some(graph)) = (trace_out, graph_trace) {
            *slot = Some(BiochemistryStepTrace {
                from_tick: self.tick,
                to_tick: next_tick,
                body_before: self.body,
                body_after: body,
                effective_event: chemical_input,
                drives_before: self.homeostasis.drives,
                drives_after: value.homeostasis.drives,
                hormones_before: self.homeostasis.hormones,
                hormones_after: value.homeostasis.hormones,
                puberty_reproductive_clamped,
                graph,
            });
        }
        Ok(value)
    }

    /// Checks cached readiness against the current biology and its bounded
    /// reproduction-cadence interval.
    pub fn is_reproduction_ready_at(
        &self,
        current_tick: Tick,
        current_age: Tick,
        phenotype: &CreaturePhenotype,
    ) -> bool {
        let (healthy_enough, energy_sufficient, hormone_ready) =
            ReproductionReadiness::physiological_flags(self.body, &self.homeostasis, phenotype);
        self.tick == current_tick
            && self.homeostasis.tick == current_tick
            && self.development.age_ticks == current_age
            && self.reproduction.is_fresh_at_age(current_age, self.cadence.reproduction_ticks)
            && self.reproduction.ready
            && self.reproduction.mating_opportunity >= 0.50
            && self.development.puberty_reached
            && healthy_enough
            && energy_sufficient
            && hormone_ready
            && phenotype.reproduction.fertility > 0.0
    }
    pub fn observe_same_tick_mating_opportunity(
        &mut self,
        mating_opportunity: f32,
        phenotype: &CreaturePhenotype,
    ) -> Result<(), ScaffoldContractError> {
        validate_unit_values(&[mating_opportunity])?;
        if !self.development.puberty_reached || mating_opportunity <= self.reproduction.mating_opportunity {
            return Ok(());
        }
        self.reproduction = ReproductionReadiness::derive(
            self.reproduction.last_update_tick,
            self.body,
            &self.homeostasis,
            self.development,
            mating_opportunity,
            phenotype,
        )?;
        Ok(())
    }
    pub fn validate_against(&self, phenotype: &CreaturePhenotype) -> Result<(), ScaffoldContractError> {
        self.validate_contract()?;
        if self.source_genome_id != phenotype.source_genome_id
            || self.value_profile != phenotype.chemistry.biochemical.value_profile()
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.graph_state.validate_against(&phenotype.chemistry.biochemical)
    }

    /// Charge this parent once per successful conception, independently of hatchling energy.
    pub fn pay_egg_cost(&mut self, phenotype: &CreaturePhenotype) -> Result<f32, ScaffoldContractError> {
        self.validate_against(phenotype)?;
        if !self.development.puberty_reached {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut next = *self;
        let investment =
            (0.20 + 0.30 * phenotype.reproduction.parental_investment).min((next.body.energy - 0.20).max(0.0));
        let cost = next.body.debit_energy_pro_rata(0.10 * investment)?;
        let graph = &phenotype.chemistry.biochemical;
        if next.graph_state.mating_stimulus(graph) {
            let drives = next.graph_state.derive_homeostasis(graph)?.drives;
            next.homeostasis.drives.reproductive_drive = drives.reproductive_drive;
            next.homeostasis.drives.loneliness = drives.loneliness;
            next.homeostasis.drives.fatigue = drives.fatigue;
        }
        next.reproduction = ReproductionReadiness::derive(
            next.reproduction.last_update_tick,
            next.body,
            &next.homeostasis,
            next.development,
            next.reproduction.mating_opportunity,
            phenotype,
        )?;
        *self = next;
        Ok(cost)
    }
    pub const fn graph_state(&self) -> &BiochemicalGraphState {
        &self.graph_state
    }
    pub const fn value_profile(&self) -> crate::chemistry::BiologicalValueProfile {
        self.value_profile
    }
    pub const fn biochemical_work(&self) -> BiochemicalWorkReceipt {
        self.biochemical_work
    }
    pub fn neural_receptor_frame(
        &self,
        phenotype: &CreaturePhenotype,
    ) -> Result<NeuralReceptorFrame, ScaffoldContractError> {
        self.graph_state.neural_receptor_frame(&phenotype.chemistry.biochemical)
    }

    /// Applies explicit harness/training chemical overrides while keeping the
    /// underlying biochemical graph, derived homeostasis, and body state valid.
    pub fn apply_chemical_overrides(
        &mut self,
        phenotype: &CreaturePhenotype,
        overrides: &ChemicalOverrides,
    ) -> Result<(), ScaffoldContractError> {
        overrides.validate_contract()?;
        self.validate_against(phenotype)?;
        if overrides.is_empty() {
            return Ok(());
        }
        let mut next = *self;
        let graph = &phenotype.chemistry.biochemical;
        let drive_targets = [
            (crate::biochemical_graph::DriveChannel::Hunger, overrides.hunger),
            (crate::biochemical_graph::DriveChannel::Fatigue, overrides.fatigue),
            (crate::biochemical_graph::DriveChannel::Fear, overrides.fear),
            (crate::biochemical_graph::DriveChannel::Pain, overrides.pain),
            (crate::biochemical_graph::DriveChannel::Loneliness, overrides.loneliness),
            (crate::biochemical_graph::DriveChannel::Curiosity, overrides.curiosity),
            (crate::biochemical_graph::DriveChannel::BrainAtp, overrides.brain_atp),
            (crate::biochemical_graph::DriveChannel::TemperatureStress, overrides.temperature_stress),
            (crate::biochemical_graph::DriveChannel::Reproductive, overrides.reproductive_drive),
            (crate::biochemical_graph::DriveChannel::Extension0, overrides.boredom),
            (crate::biochemical_graph::DriveChannel::Extension1, overrides.drive_ext1),
        ];
        for (channel, value) in drive_targets {
            if let Some(level) = value {
                next.graph_state.set_target_concentration(
                    graph,
                    crate::BiochemicalTargetLocus::Drive(channel),
                    level,
                )?;
            }
        }
        let endocrine_targets = [
            (crate::EndocrineChannel::Adrenaline, overrides.adrenaline),
            (crate::EndocrineChannel::Cortisol, overrides.cortisol),
            (crate::EndocrineChannel::Dopamine, overrides.dopamine),
            (crate::EndocrineChannel::Oxytocin, overrides.oxytocin),
            (crate::EndocrineChannel::Serotonin, overrides.serotonin),
            (crate::EndocrineChannel::Acetylcholine, overrides.acetylcholine),
            (crate::EndocrineChannel::LearningModulator, overrides.learning_modulator),
            (crate::EndocrineChannel::DevelopmentalHormone, overrides.developmental_hormone),
            (crate::EndocrineChannel::SleepPressure, overrides.sleep_pressure),
            (crate::EndocrineChannel::Extension0, overrides.praise),
            (crate::EndocrineChannel::Extension1, overrides.endo_ext1),
        ];
        for (channel, value) in endocrine_targets {
            if let Some(level) = value {
                next.graph_state.set_target_concentration(
                    graph,
                    crate::BiochemicalTargetLocus::Endocrine(channel),
                    level,
                )?;
            }
        }
        next.homeostasis = next.graph_state.developmental_homeostasis(graph, next.development.puberty_reached)?;
        if let Some(v) = overrides.hunger {
            next.homeostasis.drives.hunger = v;
        }
        if let Some(v) = overrides.fatigue {
            next.homeostasis.drives.fatigue = v;
        }
        if let Some(v) = overrides.fear {
            next.homeostasis.drives.fear = v;
        }
        if let Some(v) = overrides.pain {
            next.homeostasis.drives.pain = v;
        }
        if let Some(v) = overrides.loneliness {
            next.homeostasis.drives.loneliness = v;
        }
        if let Some(v) = overrides.curiosity {
            next.homeostasis.drives.curiosity = v;
        }
        if let Some(v) = overrides.brain_atp {
            next.homeostasis.drives.brain_atp = v;
        }
        if let Some(v) = overrides.temperature_stress {
            next.homeostasis.drives.temperature_stress = v;
        }
        if let Some(v) = overrides.reproductive_drive.filter(|_| next.development.puberty_reached) {
            next.homeostasis.drives.reproductive_drive = v;
        }
        if let Some(v) = overrides.boredom {
            next.homeostasis.drives.extension[0] = v;
        }
        if let Some(v) = overrides.drive_ext1 {
            next.homeostasis.drives.extension[1] = v;
        }
        if let Some(v) = overrides.adrenaline {
            next.homeostasis.hormones.adrenaline = v;
        }
        if let Some(v) = overrides.cortisol {
            next.homeostasis.hormones.cortisol = v;
        }
        if let Some(v) = overrides.dopamine {
            next.homeostasis.hormones.dopamine = v;
        }
        if let Some(v) = overrides.oxytocin {
            next.homeostasis.hormones.oxytocin = v;
        }
        if let Some(v) = overrides.serotonin {
            next.homeostasis.hormones.serotonin = v;
        }
        if let Some(v) = overrides.acetylcholine {
            next.homeostasis.hormones.acetylcholine = v;
        }
        if let Some(v) = overrides.learning_modulator {
            next.homeostasis.hormones.learning_modulator = v;
        }
        if let Some(v) = overrides.developmental_hormone {
            next.homeostasis.hormones.developmental_hormone = v;
        }
        if let Some(v) = overrides.sleep_pressure {
            next.homeostasis.hormones.sleep_pressure = v;
        }
        if let Some(v) = overrides.praise {
            next.homeostasis.hormones.extension[0] = v;
        }
        if let Some(v) = overrides.endo_ext1 {
            next.homeostasis.hormones.extension[1] = v;
        }
        if let Some(energy) = overrides.energy {
            next.body.set_energy(energy)?;
        }
        next.validate_against(phenotype)?;
        *self = next;
        Ok(())
    }
}

/// Optional per-channel `[0.0, 1.0]` chemical overrides for harness dose-response
/// training and Bio-Steering benchmarks (never used in live gameplay).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChemicalOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hunger: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fatigue: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fear: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pain: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loneliness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curiosity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brain_atp: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_stress: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reproductive_drive: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boredom: Option<f32>,
    #[serde(default, alias = "thirst", skip_serializing_if = "Option::is_none")]
    pub drive_ext1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adrenaline: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cortisol: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dopamine: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oxytocin: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serotonin: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acetylcholine: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_modulator: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub developmental_hormone: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleep_pressure: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub praise: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endo_ext1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy: Option<f32>,
}

impl ChemicalOverrides {
    pub fn all_values(&self) -> [Option<f32>; 23] {
        [
            self.hunger,
            self.fatigue,
            self.fear,
            self.pain,
            self.loneliness,
            self.curiosity,
            self.brain_atp,
            self.temperature_stress,
            self.reproductive_drive,
            self.boredom,
            self.drive_ext1,
            self.adrenaline,
            self.cortisol,
            self.dopamine,
            self.oxytocin,
            self.serotonin,
            self.acetylcholine,
            self.learning_modulator,
            self.developmental_hormone,
            self.sleep_pressure,
            self.praise,
            self.endo_ext1,
            self.energy,
        ]
    }
    pub fn is_empty(&self) -> bool {
        self.all_values().iter().all(Option::is_none)
    }
    pub fn merge_from(&mut self, other: &Self) {
        macro_rules! merge {
            ($($field:ident),* $(,)?) => {
                $(if let Some(v) = other.$field { self.$field = Some(v); })*
            };
        }
        merge!(
            hunger,
            fatigue,
            fear,
            pain,
            loneliness,
            curiosity,
            brain_atp,
            temperature_stress,
            reproductive_drive,
            boredom,
            drive_ext1,
            adrenaline,
            cortisol,
            dopamine,
            oxytocin,
            serotonin,
            acetylcholine,
            learning_modulator,
            developmental_hormone,
            sleep_pressure,
            praise,
            endo_ext1,
            energy,
        );
    }
}

impl Validate for ChemicalOverrides {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        for value in self.all_values().into_iter().flatten() {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ScaffoldContractError::ScalarOutOfRange);
            }
        }
        Ok(())
    }
}

impl Validate for BiochemistryState {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        self.value_profile.validate_contract()?;
        self.source_genome_id.validate()?;
        self.body.validate_contract()?;
        self.homeostasis.validate_contract()?;
        self.graph_state.validate_contract()?;
        self.development.validate_contract()?;
        self.reproduction.validate_contract()?;
        self.cadence.validate_contract()?;
        if let Some(pulse) = self.pending_prediction_residual {
            if pulse.schema_version != 1 || pulse.graph_epoch == 0 {
                return Err(ScaffoldContractError::InvalidDecisionEvidence);
            }
            pulse.source_sequence_id.validate()?;
            NeuralEmission::new(NeuralEmissionClass::PredictionResidual, pulse.activity, pulse.confidence)?;
            if pulse.source_tick != self.tick {
                return Err(ScaffoldContractError::NonMonotonicTick);
            }
        }
        if self.homeostasis.tick != self.tick
            || self.graph_state.tick() != self.tick
            || self.development.age_ticks.raw() > self.tick.raw()
            || self.development.last_update_tick.raw() > self.tick.raw()
            || self.reproduction.last_update_tick.raw() > self.development.age_ticks.raw()
            || self.reproduction.last_update_tick.raw() > self.tick.raw()
        {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        Ok(())
    }
}

fn crossed_boundaries(from: Tick, to: Tick, period: u32, cap: u32) -> u32 {
    let period = u64::from(period);
    let crossed = to.raw() / period - from.raw() / period;
    u32::try_from(crossed.min(u64::from(cap))).unwrap_or(cap)
}

fn rounded_ticks(value: f64) -> u64 {
    let rounded = value.round();
    if !rounded.is_finite() || rounded <= 0.0 {
        0
    } else if rounded >= u64::MAX as f64 {
        u64::MAX
    } else {
        rounded as u64
    }
}

fn cadence_boundary(tick: Tick, period: u32) -> Tick {
    let period = u64::from(period);
    Tick(tick.raw() / period * period)
}

fn validate_unit_values(values: &[f32]) -> Result<(), ScaffoldContractError> {
    for value in values {
        validate_finite(*value)?;
        if !(0.0..=1.0).contains(value) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
    }
    Ok(())
}

fn validate_signed_unit_values(values: &[f32]) -> Result<(), ScaffoldContractError> {
    for value in values {
        validate_finite(*value)?;
        if !(-1.0..=1.0).contains(value) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
    }
    Ok(())
}

fn clamp01(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

fn signed_clamp(value: f32) -> f32 {
    value.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, MeasuredPhysiologyTransition};

    #[test]
    fn food_relief_is_greater_when_biology_is_hungry_than_when_sated() {
        let genome = CreatureGenome::early_mammal_founder(
            0xE10_3201,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let initial = BiochemistryState::new(&phenotype, Tick(600)).unwrap();
        let food = BodyEventDelta { energy: 0.3, nutrition: 0.6, ..BodyEventDelta::zero() };
        // Both states emerge through the ordinary chemistry and metabolism.
        // The same food is then compared with doing nothing from each state.
        let mut sated = initial;
        let mut hungry = initial;
        hungry.body.set_energy(0.1).unwrap();
        for tick in 601..=603 {
            sated = sated.advance(Tick(tick), food, &phenotype).unwrap();
            hungry = hungry.advance(Tick(tick), BodyEventDelta::zero(), &phenotype).unwrap();
        }
        assert!(hungry.homeostasis.drives.hunger > 0.5);
        assert!(sated.homeostasis.drives.hunger <= 0.05);
        let reward = |before: BiochemistryState, event: BodyEventDelta| {
            let after = before.advance(Tick(604), event, &phenotype).unwrap();
            MeasuredPhysiologyTransition::new(before, after).unwrap().homeostatic_improvement()
        };
        let sated_food_relief = reward(sated, food) - reward(sated, BodyEventDelta::zero());
        let hungry_food_relief = reward(hungry, food) - reward(hungry, BodyEventDelta::zero());
        assert!(
            hungry_food_relief > sated_food_relief + 0.02,
            "hungry relief {hungry_food_relief} should exceed sated relief {sated_food_relief}"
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
        let run = |body: BodyState, event, repair| {
            body.apply_event(
                Tick(0),
                Tick(12),
                event,
                &phenotype,
                MAX_BIOCHEMISTRY_CATCH_UP_STEPS,
                Some(0.0),
                repair,
                1.0,
                ThermalBalanceCandidate::default(),
            )
        };
        let without_repair = run(body, event, Some(0.0));
        assert_eq!(without_repair.health, 0.0);
        assert!(without_repair.energy > 0.0);
        for repair in [Some(1.0), None] {
            let after = run(body, event, repair);
            assert_eq!(after, without_repair);
            assert!(PassiveBodyUpkeepPolicy::is_terminal(&after, 12, &phenotype));
            // Loading or advancing an already terminal body cannot revive it.
            let after = run(without_repair, BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() }, repair);
            assert_eq!(after.health, 0.0);
        }
    }

    #[test]
    fn chemical_overrides_update_graph_homeostasis_receptors_and_reject_out_of_range() {
        let genome = CreatureGenome::early_mammal_founder(
            0xE10_3200,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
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
        let receptors = state.neural_receptor_frame(&phenotype).unwrap();
        assert!(
            receptors.activation_for(crate::NeuralReceptorClass::RegionalExcitability) >= 0.85,
            "adrenaline override should update underlying species concentration and neural receptors"
        );
        let legacy: ChemicalOverrides = serde_json::from_str(r#"{"thirst":0.65}"#).expect("legacy thirst alias");
        assert_eq!(legacy.drive_ext1, Some(0.65));
        let bad = ChemicalOverrides { hunger: Some(1.2), ..ChemicalOverrides::default() };
        assert!(state.apply_chemical_overrides(&phenotype, &bad).is_err());
    }

    #[test]
    fn biochemistry_advance_with_trace_matches_untraced_and_records_puberty_clamp() {
        let genome = CreatureGenome::early_mammal_founder(
            0xE10_3211,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let initial = BiochemistryState::new_with_age(&phenotype, Tick(5), Tick(5)).unwrap();
        assert!(!initial.development.puberty_reached);
        let event = BodyEventDelta {
            nutrition: 0.45,
            damage: 0.25,
            mate_scent: 0.90,
            ..BodyEventDelta::zero()
        };
        let untraced = initial
            .advance_with_organ_aging(
                Tick(6),
                Tick(6),
                event,
                None,
                &phenotype,
                ThermalBalanceCandidate::default(),
                AwakeRestEventV1::NONE,
                true,
            )
            .unwrap();
        let (traced, trace) = initial
            .advance_with_trace(
                Tick(6),
                Tick(6),
                event,
                None,
                &phenotype,
                ThermalBalanceCandidate::default(),
                AwakeRestEventV1::NONE,
                true,
            )
            .unwrap();
        assert_eq!(traced, untraced);
        assert_eq!(trace.from_tick, Tick(5));
        assert_eq!(trace.to_tick, Tick(6));
        assert_eq!(trace.drives_before, initial.homeostasis.drives);
        assert_eq!(trace.drives_after, traced.homeostasis.drives);
        assert_eq!(trace.effective_event.mate_scent, 0.0, "pre-puberty mate scent must be cleared");
        assert!(trace.drives_after.pain > trace.drives_before.pain);
        assert!(trace.graph.flows.iter().any(|flow| matches!(
            flow.origin,
            crate::ChemicalFlowOrigin::BodyEmitter { source: crate::BiochemicalSourceLocus::Damage, .. }
        )));

        // Also verify pre-puberty reproductive clamping is surfaced cleanly and preserves exact conservation.
        let mut primed_reproductive = initial.clone();
        assert!(primed_reproductive
            .graph_state
            .set_target_concentration(
                &phenotype.chemistry.biochemical,
                crate::BiochemicalTargetLocus::Drive(crate::biochemical_graph::DriveChannel::Reproductive),
                0.35,
            )
            .unwrap());
        let untraced_clamped = primed_reproductive
            .advance_with_organ_aging(
                Tick(6),
                Tick(6),
                BodyEventDelta::zero(),
                None,
                &phenotype,
                ThermalBalanceCandidate::default(),
                AwakeRestEventV1::NONE,
                true,
            )
            .unwrap();
        let (traced_clamped, clamp_trace) = primed_reproductive
            .advance_with_trace(
                Tick(6),
                Tick(6),
                BodyEventDelta::zero(),
                None,
                &phenotype,
                ThermalBalanceCandidate::default(),
                AwakeRestEventV1::NONE,
                true,
            )
            .unwrap();
        assert_eq!(traced_clamped, untraced_clamped);
        assert!(clamp_trace.puberty_reproductive_clamped);
        assert_eq!(traced_clamped.homeostasis.drives.reproductive_drive, 0.0);
        assert!(clamp_trace
            .graph
            .flows
            .iter()
            .any(|flow| matches!(flow.origin, crate::ChemicalFlowOrigin::PubertyClamp) && flow.applied_delta < 0.0));
        for accounting in &clamp_trace.graph.species {
            let flow_sum: f32 = clamp_trace.graph.flows_for(accounting.species).map(|flow| flow.applied_delta).sum();
            assert!(
                ((accounting.before + flow_sum) - accounting.after).abs() < 1e-5,
                "species {:?}: before {} + flows {} != after {}",
                accounting.species,
                accounting.before,
                flow_sum,
                accounting.after
            );
        }
    }
}
