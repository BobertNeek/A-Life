//! Engine-neutral passive life statistics.

use serde::{Deserialize, Serialize};

use crate::{
    ActionKind, ContractError, ContractError::ScalarOutOfRange, ContractResult, ExperiencePatch, MotorChannel,
    OrganismId, PhysicalContactKind, Tick, Validate,
};

const PASSIVE_LIFE_STATISTICS_SCHEMA_VERSION: u16 = 1;
const Q16_ONE: u32 = 65_535;
const ENVIRONMENTAL_REGIME_COUNT: usize = 6;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EnvironmentalRegime {
    Temperate = 0,
    Scarcity = 1,
    Abundance = 2,
    Hazardous = 3,
    Social = 4,
    Novel = 5,
    /// No authoritative regime classification was available for the exposure.
    /// This deliberately does not occupy a serialized statistics bin.
    Unknown = 6,
}

impl EnvironmentalRegime {
    const fn index(self) -> Option<usize> {
        let raw = self as u8 as usize;
        if raw < ENVIRONMENTAL_REGIME_COUNT {
            Some(raw)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
struct BoundedMean {
    samples: u64,
    sum_q16: u128,
}

impl BoundedMean {
    fn observe(&mut self, value_q16: u32) -> ContractResult<()> {
        bail_if!(value_q16 > Q16_ONE, ScalarOutOfRange);
        self.samples = self.samples.checked_add(1).ok_or(ScalarOutOfRange)?;
        self.sum_q16 = self.sum_q16.checked_add(u128::from(value_q16)).ok_or(ScalarOutOfRange)?;
        Ok(())
    }
    fn validate(self) -> ContractResult<()> {
        crate::reject_if(self.sum_q16 > u128::from(self.samples).saturating_mul(u128::from(Q16_ONE)), ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassiveLifeEvent {
    SurvivalTick {
        tick: Tick,
        regime: EnvironmentalRegime,
        energy_q16: u32,
        movement_distance_q16: u32,
        gpu_dispatched: bool,
        gpu_throttled: bool,
    },
    FoodOutcome {
        beneficial: bool,
    },
    PoisonEncounter {
        avoided: bool,
    },
    HazardEncounter {
        avoided: bool,
    },
    Reproduction {
        successful: bool,
    },
    SleepRetention {
        retained: bool,
    },
    LearningProbe {
        improvement_q16: u32,
    },
    ReversalRecovery {
        ticks_to_recover: u32,
    },
    VocabularyGrounding {
        correct: bool,
    },
    Comprehension {
        assisted: bool,
        correct: bool,
    },
    NarrationUtterance,
    Narration {
        faithful: bool,
    },
    PeerCommunication {
        successful: bool,
    },
    DialectTransfer {
        successful: bool,
    },
    DialectDivergence {
        distance_q16: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassiveLifeStatistics {
    schema_version: u16,
    organism_id: OrganismId,
    birth_tick: Tick,
    last_tick: Tick,
    death_tick: Option<Tick>,
    death_reason: Option<String>,
    survival_ticks: u64,
    environmental_regime_ticks: [u64; ENVIRONMENTAL_REGIME_COUNT],
    heard_token_exposures: u64,
    gpu_dispatches: u64,
    gpu_throttled_dispatches: u64,
    narration_utterances: u64,
    food_success: BoundedMean,
    poison_avoidance: BoundedMean,
    hazard_avoidance: BoundedMean,
    /// Mean brain ATP availability across survival ticks. Serializes as `energy_stability`.
    #[serde(rename = "energy_stability")]
    mean_brain_atp: BoundedMean,
    movement: BoundedMean,
    reproduction: BoundedMean,
    sleep_retention: BoundedMean,
    learning_slope: BoundedMean,
    reversal_recovery: BoundedMean,
    vocabulary_grounding: BoundedMean,
    unaided_comprehension: BoundedMean,
    slm_assisted_comprehension: BoundedMean,
    narration_fidelity: BoundedMean,
    peer_communication: BoundedMean,
    dialect_transfer: BoundedMean,
    dialect_divergence: BoundedMean,
}

impl PassiveLifeStatistics {
    pub fn new(organism_id: OrganismId, birth_tick: Tick) -> ContractResult<Self> {
        organism_id.validate()?;
        let zero = BoundedMean::default();
        Ok(Self {
            schema_version: PASSIVE_LIFE_STATISTICS_SCHEMA_VERSION,
            organism_id,
            birth_tick,
            last_tick: birth_tick,
            death_tick: None,
            death_reason: None,
            survival_ticks: 0,
            environmental_regime_ticks: [0; ENVIRONMENTAL_REGIME_COUNT],
            heard_token_exposures: 0,
            gpu_dispatches: 0,
            gpu_throttled_dispatches: 0,
            narration_utterances: 0,
            food_success: zero,
            poison_avoidance: zero,
            hazard_avoidance: zero,
            mean_brain_atp: zero,
            movement: zero,
            reproduction: zero,
            sleep_retention: zero,
            learning_slope: zero,
            reversal_recovery: zero,
            vocabulary_grounding: zero,
            unaided_comprehension: zero,
            slm_assisted_comprehension: zero,
            narration_fidelity: zero,
            peer_communication: zero,
            dialect_transfer: zero,
            dialect_divergence: zero,
        })
    }
    copy_getters! {
        organism_id: OrganismId,
        survival_ticks: u64,
        gpu_dispatches: u64,
        gpu_throttled_dispatches: u64,
        heard_token_exposures: u64,
        narration_utterances: u64,
        death_tick: Option<Tick>,
    }
    ref_getters! { environmental_regime_ticks: &[u64; ENVIRONMENTAL_REGIME_COUNT] }
    pub fn observe(&mut self, event: PassiveLifeEvent) -> ContractResult<()> {
        bail_if!(self.death_tick.is_some(), ContractError::InvalidId);
        let err = ScalarOutOfRange;
        match event {
            PassiveLifeEvent::SurvivalTick {
                tick,
                regime,
                energy_q16,
                movement_distance_q16,
                gpu_dispatched,
                gpu_throttled,
            } => {
                bail_if!(
                    tick.raw() <= self.last_tick.raw()
                        || energy_q16 > Q16_ONE
                        || movement_distance_q16 > Q16_ONE
                        || (gpu_throttled && !gpu_dispatched),
                    err
                );
                let survival_ticks = self.survival_ticks.checked_add(1).ok_or(err)?;
                let mut environmental_regime_ticks = self.environmental_regime_ticks;
                if let Some(index) = regime.index() {
                    environmental_regime_ticks[index] = environmental_regime_ticks[index].checked_add(1).ok_or(err)?;
                }
                let (mut mean_brain_atp, mut movement) = (self.mean_brain_atp, self.movement);
                mean_brain_atp.observe(energy_q16)?;
                movement.observe(movement_distance_q16)?;
                let gpu_dispatches = self.gpu_dispatches.checked_add(u64::from(gpu_dispatched)).ok_or(err)?;
                let gpu_throttled_dispatches =
                    self.gpu_throttled_dispatches.checked_add(u64::from(gpu_throttled)).ok_or(err)?;
                self.last_tick = tick;
                self.survival_ticks = survival_ticks;
                self.environmental_regime_ticks = environmental_regime_ticks;
                self.mean_brain_atp = mean_brain_atp;
                self.movement = movement;
                self.gpu_dispatches = gpu_dispatches;
                self.gpu_throttled_dispatches = gpu_throttled_dispatches;
            }
            PassiveLifeEvent::FoodOutcome { beneficial } => self.food_success.observe(bool_q16(beneficial))?,
            PassiveLifeEvent::PoisonEncounter { avoided } => self.poison_avoidance.observe(bool_q16(avoided))?,
            PassiveLifeEvent::HazardEncounter { avoided } => self.hazard_avoidance.observe(bool_q16(avoided))?,
            PassiveLifeEvent::Reproduction { successful } => self.reproduction.observe(bool_q16(successful))?,
            PassiveLifeEvent::SleepRetention { retained } => self.sleep_retention.observe(bool_q16(retained))?,
            PassiveLifeEvent::LearningProbe { improvement_q16 } => self.learning_slope.observe(improvement_q16)?,
            PassiveLifeEvent::ReversalRecovery { ticks_to_recover } => {
                self.reversal_recovery.observe(Q16_ONE / ticks_to_recover.saturating_add(1))?
            }
            PassiveLifeEvent::VocabularyGrounding { correct } => {
                self.vocabulary_grounding.observe(bool_q16(correct))?
            }
            PassiveLifeEvent::Comprehension { assisted, correct } => {
                let target =
                    if assisted { &mut self.slm_assisted_comprehension } else { &mut self.unaided_comprehension };
                target.observe(bool_q16(correct))?;
            }
            PassiveLifeEvent::NarrationUtterance => {
                self.narration_utterances = self.narration_utterances.checked_add(1).ok_or(err)?;
            }
            PassiveLifeEvent::Narration { faithful } => self.narration_fidelity.observe(bool_q16(faithful))?,
            PassiveLifeEvent::PeerCommunication { successful } => {
                self.peer_communication.observe(bool_q16(successful))?
            }
            PassiveLifeEvent::DialectTransfer { successful } => self.dialect_transfer.observe(bool_q16(successful))?,
            PassiveLifeEvent::DialectDivergence { distance_q16 } => self.dialect_divergence.observe(distance_q16)?,
        }
        Ok(())
    }
    pub fn observe_sealed_patch(&mut self, patch: &ExperiencePatch) -> ContractResult<()> {
        patch.validate_contract()?;
        self.observe_sealed_patch_runtime(patch)
    }

    /// Updates passive life statistics in-place from an already-validated sealed
    /// patch without cloning `self` or re-running full patch validation.
    pub fn observe_sealed_patch_runtime(&mut self, patch: &ExperiencePatch) -> ContractResult<()> {
        bail_if!(patch.header().organism_id != self.organism_id, ContractError::BrainOwnershipMismatch);
        bail_if!(self.death_tick.is_some(), ContractError::InvalidId);
        let heard =
            patch.pre_action().perception().sensory().language_context.heard_tokens.iter().flatten().count() as u64;
        let next_heard = self.heard_token_exposures.checked_add(heard).ok_or(ScalarOutOfRange)?;
        let outcome = patch.outcome();
        let consumed = outcome.physical.contact == PhysicalContactKind::Consumed;
        let beneficial = !(outcome.pain_delta.raw() > 0.0 || outcome.reward_valence.raw() < 0.0);
        // Speech may accompany another action, and cooldown can reject a
        // selected vocalization. A joint result without execution evidence
        // cannot establish that the world actually emitted speech.
        let vocalized = if let Some(joint) = &outcome.joint {
            joint.channel_outcomes.iter().any(|entry| {
                entry.channel == MotorChannel::Vocal && entry.execution_evidence.is_some_and(|ev| ev.succeeded)
            })
        } else {
            outcome.success && patch.decision().selected_action.kind == ActionKind::Vocalize
        };
        bail_if!(
            consumed
                && (self.food_success.samples == u64::MAX
                    || self.food_success.sum_q16.checked_add(u128::from(bool_q16(beneficial))).is_none()),
            ScalarOutOfRange
        );
        bail_if!(vocalized && self.narration_utterances == u64::MAX, ScalarOutOfRange);
        self.heard_token_exposures = next_heard;
        if consumed {
            self.observe(PassiveLifeEvent::FoodOutcome { beneficial })?;
        }
        if vocalized {
            self.observe(PassiveLifeEvent::NarrationUtterance)?;
        }
        Ok(())
    }
    pub fn finalize(&mut self, death_tick: Tick, death_reason: impl Into<String>) -> ContractResult<()> {
        let death_reason = death_reason.into();
        bail_if!(
            self.death_tick.is_some()
                || death_tick.raw() < self.last_tick.raw()
                || death_reason.trim().is_empty()
                || death_reason.chars().count() > 160,
            ContractError::InvalidId
        );
        self.death_tick = Some(death_tick);
        self.death_reason = Some(death_reason);
        self.validate_contract()
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        <Self as Validate>::validate_contract(self)
    }
}

impl Validate for PassiveLifeStatistics {
    fn validate_contract(&self) -> ContractResult<()> {
        let regime_ticks = self
            .environmental_regime_ticks
            .iter()
            .try_fold(0_u64, |sum, value| sum.checked_add(*value))
            .ok_or(ScalarOutOfRange)?;
        bail_if!(
            self.schema_version != PASSIVE_LIFE_STATISTICS_SCHEMA_VERSION
                || self.last_tick.raw() < self.birth_tick.raw()
                || regime_ticks > self.survival_ticks
                || self.gpu_throttled_dispatches > self.gpu_dispatches,
            ScalarOutOfRange
        );
        self.organism_id.validate()?;
        bail_if!(
            self.death_tick.is_some() != self.death_reason.is_some()
                || self.death_tick.is_some_and(|tick| tick.raw() < self.last_tick.raw())
                || self.death_reason.as_ref().is_some_and(|r| r.trim().is_empty() || r.chars().count() > 160),
            ContractError::InvalidId
        );
        for metric in [
            self.food_success,
            self.poison_avoidance,
            self.hazard_avoidance,
            self.mean_brain_atp,
            self.movement,
            self.reproduction,
            self.sleep_retention,
            self.learning_slope,
            self.reversal_recovery,
            self.vocabulary_grounding,
            self.unaided_comprehension,
            self.slm_assisted_comprehension,
            self.narration_fidelity,
            self.peer_communication,
            self.dialect_transfer,
            self.dialect_divergence,
        ] {
            metric.validate()?;
        }
        Ok(())
    }
}

const fn bool_q16(value: bool) -> u32 {
    if value {
        Q16_ONE
    } else {
        0
    }
}
