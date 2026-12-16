use alife_core::{
    ScaffoldContractError, SemanticPriorPacket, SemanticPriorRequest, Tick, Validate, SEMANTIC_PRIOR_MAX_GAIN,
    SEMANTIC_PRIOR_MAX_LEXICON_BIAS_SLOTS, SEMANTIC_PRIOR_MAX_PACKET_TICKS,
};
use serde::{Deserialize, Serialize};

pub const UNAIDED_PROBE_INTERVAL_EXPOSURES: u32 = 64;
pub const FADE_START_UNAIDED_EXPOSURES: u32 = 128;
pub const PASSING_PROBE_LOWER_CONFIDENCE: f32 = 0.75;
pub const PASSING_PROBES_TO_ZERO: u8 = 3;
pub const NOVELTY_REACTIVATION_GAIN: f32 = 0.05;
pub const NOVELTY_REACTIVATION_TICKS: u64 = 128;
pub const NOVELTY_REACTIVATION_COOLDOWN_TICKS: u64 = 1_024;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DevelopmentalPriorController {
    unaided_exposures: u32,
    last_probe_exposure: u32,
    consecutive_passing_probes: u8,
    last_reactivation_tick: Option<Tick>,
    active_reactivation_until: Option<Tick>,
}

impl DevelopmentalPriorController {
    pub fn validate_resume(&self, tick: Tick) -> Result<(), ScaffoldContractError> {
        if self.last_probe_exposure > self.unaided_exposures
            || self.consecutive_passing_probes > PASSING_PROBES_TO_ZERO
            || self.last_reactivation_tick.is_some_and(|t| t.raw() > tick.raw())
            || self.active_reactivation_until.is_some_and(|until| {
                self.last_reactivation_tick
                    .is_none_or(|at| until.raw() != at.raw().saturating_add(NOVELTY_REACTIVATION_TICKS))
            })
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(())
    }

    pub const fn unaided_exposures(&self) -> u32 {
        self.unaided_exposures
    }
    pub const fn consecutive_passing_probes(&self) -> u8 {
        self.consecutive_passing_probes
    }
    pub const fn active_reactivation_until(&self) -> Option<Tick> {
        self.active_reactivation_until
    }

    pub fn record_relevant_exposure(&mut self, assisted: bool) {
        if !assisted {
            self.unaided_exposures = self.unaided_exposures.saturating_add(1);
        }
    }

    pub fn probe_due(&self) -> bool {
        self.unaided_exposures.saturating_sub(self.last_probe_exposure) >= UNAIDED_PROBE_INTERVAL_EXPOSURES
    }

    pub fn record_unaided_probe(&mut self, lcb: f32) -> Result<(), ScaffoldContractError> {
        if !lcb.is_finite() || !(0.0..=1.0).contains(&lcb) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        self.last_probe_exposure = self.unaided_exposures;
        self.consecutive_passing_probes = if lcb >= PASSING_PROBE_LOWER_CONFIDENCE {
            self.consecutive_passing_probes.saturating_add(1).min(PASSING_PROBES_TO_ZERO)
        } else {
            0
        };
        Ok(())
    }

    pub fn developmental_gain(&self) -> f32 {
        if self.unaided_exposures < FADE_START_UNAIDED_EXPOSURES {
            return SEMANTIC_PRIOR_MAX_GAIN;
        }
        let rem = PASSING_PROBES_TO_ZERO.saturating_sub(self.consecutive_passing_probes);
        SEMANTIC_PRIOR_MAX_GAIN * f32::from(rem) / f32::from(PASSING_PROBES_TO_ZERO)
    }

    pub fn issue_packet(
        &mut self,
        request: SemanticPriorRequest,
        tick: Tick,
        mut lexicon_bias_slots: Vec<u16>,
        novelty: bool,
    ) -> Result<SemanticPriorPacket, ScaffoldContractError> {
        request.validate_contract()?;
        lexicon_bias_slots.sort_unstable();
        lexicon_bias_slots.dedup();
        lexicon_bias_slots.truncate(SEMANTIC_PRIOR_MAX_LEXICON_BIAS_SLOTS);
        if lexicon_bias_slots.iter().any(|&s| s >= 256) {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        let gain = self.developmental_gain();
        let cooldown_ok = self
            .last_reactivation_tick
            .is_none_or(|last| tick.raw() >= last.raw().saturating_add(NOVELTY_REACTIVATION_COOLDOWN_TICKS));
        if gain == 0.0 && novelty && cooldown_ok {
            self.last_reactivation_tick = Some(tick);
            self.active_reactivation_until = Some(Tick(tick.raw().saturating_add(NOVELTY_REACTIVATION_TICKS)));
        }
        let reactivating = gain == 0.0 && self.active_reactivation_until.is_some_and(|u| tick.raw() < u.raw());
        let packet = SemanticPriorPacket {
            request,
            lexicon_bias_slots,
            plasticity_modulation: if reactivating { NOVELTY_REACTIVATION_GAIN } else { gain },
            issued_at_tick: tick,
            expires_at_tick: Tick(tick.raw().saturating_add(SEMANTIC_PRIOR_MAX_PACKET_TICKS)),
            assisted: true,
        };
        packet.validate_contract()?;
        Ok(packet)
    }
}
