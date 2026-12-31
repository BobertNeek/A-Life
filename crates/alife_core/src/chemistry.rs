//! Bounded endocrine and drive dynamics.

use serde::{Deserialize, Serialize};

use crate::{
    math::{validate_finite, validate_finite_slice},
    require_current_version, ContractError, ContractResult, SchemaKind, SchemaVersions, Tick, Validate,
};

pub const DRIVE_EXTENSION_SLOTS: usize = 2;
pub const ENDOCRINE_EXTENSION_SLOTS: usize = 2;

/// Inherited valuation of measured changes, separate from chemical dynamics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiologicalValueProfile {
    pub drives: [f32; DriveSnapshot::CHANNEL_COUNT],
    pub hormones: [f32; EndocrineSnapshot::CHANNEL_COUNT],
    pub energy: f32,
    pub injury: f32,
    pub disappointment: f32,
}

impl Default for BiologicalValueProfile {
    fn default() -> Self {
        Self {
            drives: [
                -1.0 / 7.0,
                -1.0 / 7.0,
                -1.0 / 7.0,
                -1.0 / 7.0,
                -1.0 / 7.0,
                0.0,
                1.0 / 7.0,
                -1.0 / 7.0,
                0.0,
                0.0,
                0.0,
            ],
            hormones: [0.0; EndocrineSnapshot::CHANNEL_COUNT],
            energy: 1.0 / 7.0,
            injury: 1.0,
            disappointment: 0.03,
        }
    }
}

impl BiologicalValueProfile {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
    pub fn value_change(&self, delta: HomeostaticDelta) -> f32 {
        let mut drives = delta.drives.to_array();
        drives[3] = drives[3].min(0.0);
        let feeding_relief = (-delta.drives.hunger).min(delta.hormones.dopamine).max(0.0);
        let mut hormones = delta.hormones.to_array();
        hormones[9] = hormones[9].max(0.0);
        let value = self.drives.iter().zip(drives).map(|(w, d)| w * d).sum::<f32>()
            + self.hormones.iter().zip(hormones).map(|(w, d)| w * d).sum::<f32>()
            + self.energy * feeding_relief;
        value.clamp(-1.0, 1.0)
    }
}

impl Validate for BiologicalValueProfile {
    fn validate_contract(&self) -> ContractResult<()> {
        for v in
            self.drives.iter().chain(&self.hormones).copied().chain([self.energy, self.injury, self.disappointment])
        {
            validate_finite(v)?;
            bail_if!(!(-2.0..=2.0).contains(&v), ContractError::ScalarOutOfRange);
        }
        crate::reject_if(
            self.injury < 0.0 || !(0.0..=1.0).contains(&self.disappointment),
            ContractError::ScalarOutOfRange,
        )
    }
}

// Keep the wire order, the GPU lane order and the delta fields in one declaration.
macro_rules! chemical_channels {
    ($snapshot:ident, $delta:ident, $slots:ident, $($field:ident: $base:expr),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
        pub struct $snapshot {
            $(pub $field: f32,)+
            pub extension: [f32; $slots],
        }
        #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
        pub struct $delta {
            $(pub $field: f32,)+
            pub extension: [f32; $slots],
        }
        impl $snapshot {
            pub const CHANNEL_COUNT: usize = [$(stringify!($field)),+].len() + $slots;
            pub const fn baseline() -> Self {
                Self { $($field: $base,)+ extension: [0.0; $slots] }
            }
            pub fn to_array(self) -> [f32; Self::CHANNEL_COUNT] {
                [$(self.$field,)+ self.extension[0], self.extension[1]]
            }
            pub(crate) fn delta_from(self, before: Self) -> $delta {
                $delta {
                    $($field: self.$field - before.$field,)+
                    extension: std::array::from_fn(|i| self.extension[i] - before.extension[i]),
                }
            }
            pub(crate) fn write_canonical(&self, digest: &mut crate::CanonicalDigestBuilder) -> ContractResult<()> {
                digest.write_f32s(&[$(self.$field,)+])?;
                digest.write_f32_seq(&self.extension)
            }
            fn from_clamped_array(values: [f32; Self::CHANNEL_COUNT]) -> Self {
                let [$($field,)+ ext0, ext1] = values.map(|x| x.clamp(0.0, 1.0));
                Self { $($field,)+ extension: [ext0, ext1] }
            }
            fn apply_delta(self, delta: $delta) -> Self {
                let (a, b) = (self.to_array(), delta.to_array());
                Self::from_clamped_array(std::array::from_fn(|i| a[i] + b[i]))
            }
        }
        impl $delta {
            pub const CHANNEL_COUNT: usize = $snapshot::CHANNEL_COUNT;
            pub const fn zero() -> Self {
                Self { $($field: 0.0,)+ extension: [0.0; $slots] }
            }
            pub fn to_array(self) -> [f32; Self::CHANNEL_COUNT] {
                [$(self.$field,)+ self.extension[0], self.extension[1]]
            }
        }
        impl Validate for $snapshot {
            fn validate_contract(&self) -> Result<(), ContractError> {
                validate_range(&self.to_array(), 0.0, 1.0)
            }
        }
        impl Validate for $delta {
            fn validate_contract(&self) -> Result<(), ContractError> {
                validate_range(&self.to_array(), -1.0, 1.0)
            }
        }
    };
}

chemical_channels!(
    DriveSnapshot, DriveDelta, DRIVE_EXTENSION_SLOTS,
    hunger: 0.25, fatigue: 0.2, fear: 0.1, pain: 0.0, loneliness: 0.15, curiosity: 0.45,
    brain_atp: 0.75, temperature_stress: 0.0, reproductive_drive: 0.1,
);
chemical_channels!(
    EndocrineSnapshot, EndocrineDelta, ENDOCRINE_EXTENSION_SLOTS,
    adrenaline: 0.2, cortisol: 0.2, dopamine: 0.5, oxytocin: 0.5, serotonin: 0.6,
    acetylcholine: 0.5, learning_modulator: 0.5, developmental_hormone: 0.5, sleep_pressure: 0.2,
);

impl DriveSnapshot {
    fn apply_drift(self, p: HomeostaticParameters, steps: f32) -> Self {
        let d = p.drive_decay_per_update * steps;
        Self::from_clamped_array([
            self.hunger + p.hunger_drift_per_update * steps,
            self.fatigue + p.fatigue_drift_per_update * steps,
            decay_toward(self.fear, 0.0, d),
            decay_toward(self.pain, 0.0, d),
            self.loneliness + p.loneliness_drift_per_update * steps,
            self.curiosity + p.curiosity_drift_per_update * steps,
            self.brain_atp - p.brain_atp_drain_per_update * steps,
            decay_toward(self.temperature_stress, 0.0, d),
            self.reproductive_drive + p.reproductive_drift_per_update * steps,
            decay_toward(self.extension[0], 0.0, d),
            decay_toward(self.extension[1], 0.0, d),
        ])
    }
}

impl EndocrineSnapshot {
    fn apply_decay(self, p: HomeostaticParameters, steps: f32) -> Self {
        let base = Self::baseline().to_array();
        let cur = self.to_array();
        let d = p.hormone_decay_per_update * steps;
        let mut next = std::array::from_fn(|i| decay_toward(cur[i], base[i], d));
        if cur[8] <= base[8] {
            next[8] = cur[8] + p.sleep_pressure_drift_per_update * steps;
        }
        Self::from_clamped_array(next)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HomeostaticSnapshot {
    pub schema_version: u16,
    pub tick: Tick,
    pub drives: DriveSnapshot,
    pub hormones: EndocrineSnapshot,
}

impl HomeostaticSnapshot {
    pub const SCHEMA_VERSION: u16 = SchemaVersions::CURRENT.chemistry.0;
    pub fn new(tick: Tick, drives: DriveSnapshot, hormones: EndocrineSnapshot) -> ContractResult<Self> {
        Self { schema_version: Self::SCHEMA_VERSION, tick, drives, hormones }.validated()
    }
    pub fn baseline(tick: Tick) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            tick,
            drives: DriveSnapshot::baseline(),
            hormones: EndocrineSnapshot::baseline(),
        }
    }
    pub fn advance(
        self,
        next_tick: Tick,
        delta: HomeostaticDelta,
        parameters: HomeostaticParameters,
    ) -> ContractResult<Self> {
        self.validate_contract()?;
        delta.validate_contract()?;
        parameters.validate_contract()?;
        Tick::validate_monotonic(self.tick, next_tick)?;
        let steps = next_tick.raw().saturating_sub(self.tick.raw()).min(u64::from(u32::MAX)) as f32;
        Self::new(
            next_tick,
            self.drives.apply_drift(parameters, steps).apply_delta(delta.drives),
            self.hormones.apply_decay(parameters, steps).apply_delta(delta.hormones),
        )
    }
}

impl Validate for HomeostaticSnapshot {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::Chemistry, self.schema_version)?;
        self.drives.validate_contract()?;
        self.hormones.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HomeostaticDelta {
    pub drives: DriveDelta,
    pub hormones: EndocrineDelta,
}

impl HomeostaticDelta {
    pub const fn zero() -> Self {
        Self { drives: DriveDelta::zero(), hormones: EndocrineDelta::zero() }
    }
    pub fn pain_frustration_spike(pain: f32, cortisol: f32, adrenaline: f32) -> ContractResult<Self> {
        validate_range(&[pain, cortisol, adrenaline], 0.0, 1.0)?;
        Ok(Self {
            drives: DriveDelta { pain, ..DriveDelta::zero() },
            hormones: EndocrineDelta { cortisol, adrenaline, ..EndocrineDelta::zero() },
        })
    }
}

impl Validate for HomeostaticDelta {
    fn validate_contract(&self) -> ContractResult<()> {
        self.drives.validate_contract()?;
        self.hormones.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HomeostaticParameters {
    pub hunger_drift_per_update: f32,
    pub fatigue_drift_per_update: f32,
    pub loneliness_drift_per_update: f32,
    pub curiosity_drift_per_update: f32,
    pub reproductive_drift_per_update: f32,
    pub brain_atp_drain_per_update: f32,
    pub drive_decay_per_update: f32,
    pub hormone_decay_per_update: f32,
    pub sleep_pressure_drift_per_update: f32,
    pub seizure_adrenaline_threshold: f32,
    pub seizure_cortisol_threshold: f32,
    pub catatonia_brain_atp_threshold: f32,
    pub fatigue_sleep_threshold: f32,
    pub sleep_pressure_threshold: f32,
    pub pain_frustration_threshold: f32,
    pub safe_idle_brain_atp_threshold: f32,
    pub safe_idle_pain_threshold: f32,
}

impl HomeostaticParameters {
    pub const fn reference() -> Self {
        Self {
            hunger_drift_per_update: 0.01,
            fatigue_drift_per_update: 0.01,
            loneliness_drift_per_update: 0.003,
            curiosity_drift_per_update: 0.002,
            reproductive_drift_per_update: 0.001,
            brain_atp_drain_per_update: 0.01,
            drive_decay_per_update: 0.04,
            hormone_decay_per_update: 0.06,
            sleep_pressure_drift_per_update: 0.01,
            seizure_adrenaline_threshold: 0.95,
            seizure_cortisol_threshold: 0.9,
            catatonia_brain_atp_threshold: 0.05,
            fatigue_sleep_threshold: 0.9,
            sleep_pressure_threshold: 0.85,
            pain_frustration_threshold: 0.85,
            safe_idle_brain_atp_threshold: 0.08,
            safe_idle_pain_threshold: 0.95,
        }
    }
}

impl Validate for HomeostaticParameters {
    fn validate_contract(&self) -> ContractResult<()> {
        validate_range(
            &[
                self.hunger_drift_per_update,
                self.fatigue_drift_per_update,
                self.loneliness_drift_per_update,
                self.curiosity_drift_per_update,
                self.reproductive_drift_per_update,
                self.brain_atp_drain_per_update,
                self.drive_decay_per_update,
                self.hormone_decay_per_update,
                self.sleep_pressure_drift_per_update,
                self.seizure_adrenaline_threshold,
                self.seizure_cortisol_threshold,
                self.catatonia_brain_atp_threshold,
                self.fatigue_sleep_threshold,
                self.sleep_pressure_threshold,
                self.pain_frustration_threshold,
                self.safe_idle_brain_atp_threshold,
                self.safe_idle_pain_threshold,
            ],
            0.0,
            1.0,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EndocrineProfile {
    pub baseline: EndocrineSnapshot,
    pub parameters: HomeostaticParameters,
}

impl EndocrineProfile {
    pub const fn baseline() -> Self {
        Self { baseline: EndocrineSnapshot::baseline(), parameters: HomeostaticParameters::reference() }
    }
}

impl Validate for EndocrineProfile {
    fn validate_contract(&self) -> ContractResult<()> {
        self.baseline.validate_contract()?;
        self.parameters.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecoveryTrigger {
    SeizureHyperactivity,
    CatatoniaEnergyHypoplasia,
    FatigueSleepEntry,
    PainFrustrationSpike,
    SafeIdleFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryAssessment {
    pub seizure_hyperactivity: bool,
    pub catatonia_energy_hypoplasia: bool,
    pub fatigue_sleep_entry: bool,
    pub pain_frustration_spike: bool,
    pub safe_idle_fallback: bool,
}

impl RecoveryAssessment {
    pub const fn none() -> Self {
        Self {
            seizure_hyperactivity: false,
            catatonia_energy_hypoplasia: false,
            fatigue_sleep_entry: false,
            pain_frustration_spike: false,
            safe_idle_fallback: false,
        }
    }
    pub const fn contains(self, trigger: RecoveryTrigger) -> bool {
        match trigger {
            RecoveryTrigger::SeizureHyperactivity => self.seizure_hyperactivity,
            RecoveryTrigger::CatatoniaEnergyHypoplasia => self.catatonia_energy_hypoplasia,
            RecoveryTrigger::FatigueSleepEntry => self.fatigue_sleep_entry,
            RecoveryTrigger::PainFrustrationSpike => self.pain_frustration_spike,
            RecoveryTrigger::SafeIdleFallback => self.safe_idle_fallback,
        }
    }
    pub const fn any(self) -> bool {
        self.seizure_hyperactivity
            || self.catatonia_energy_hypoplasia
            || self.fatigue_sleep_entry
            || self.pain_frustration_spike
            || self.safe_idle_fallback
    }
}

pub struct ChemistryModulation;

impl ChemistryModulation {
    pub fn learning_rate_scale(state: &HomeostaticSnapshot) -> ContractResult<f32> {
        state.validate_contract()?;
        let scale = state.hormones.learning_modulator
            * (1.0 - 0.55 * state.hormones.cortisol)
            * (0.5 + 0.5 * state.hormones.dopamine)
            * (0.25 + 0.75 * state.drives.brain_atp);
        validate_finite(scale.clamp(0.0, 1.0))
    }
    pub fn recovery_triggers(
        state: &HomeostaticSnapshot,
        p: HomeostaticParameters,
    ) -> ContractResult<RecoveryAssessment> {
        state.validate_contract()?;
        p.validate_contract()?;
        let seizure_hyperactivity = state.hormones.adrenaline >= p.seizure_adrenaline_threshold
            && state.hormones.cortisol >= p.seizure_cortisol_threshold;
        let catatonia_energy_hypoplasia = state.drives.brain_atp <= p.catatonia_brain_atp_threshold;
        let fatigue_sleep_entry = state.drives.fatigue >= p.fatigue_sleep_threshold
            || state.hormones.sleep_pressure >= p.sleep_pressure_threshold;
        let pain_frustration_spike = state.drives.pain >= p.pain_frustration_threshold;
        let safe_idle_fallback = seizure_hyperactivity
            || catatonia_energy_hypoplasia
            || state.drives.brain_atp <= p.safe_idle_brain_atp_threshold
            || state.drives.pain >= p.safe_idle_pain_threshold;
        Ok(RecoveryAssessment {
            seizure_hyperactivity,
            catatonia_energy_hypoplasia,
            fatigue_sleep_entry,
            pain_frustration_spike,
            safe_idle_fallback,
        })
    }
}

fn validate_range(values: &[f32], min: f32, max: f32) -> ContractResult<()> {
    validate_finite_slice(values)?;
    crate::reject_if(!values.iter().all(|v| (min..=max).contains(v)), ContractError::OutOfRangeDriveHormone)
}

fn decay_toward(value: f32, target: f32, amount: f32) -> f32 {
    if value > target {
        (value - amount).max(target)
    } else if value < target {
        (value + amount).min(target)
    } else {
        value
    }
}
