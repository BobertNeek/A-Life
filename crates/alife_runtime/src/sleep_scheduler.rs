//! Automatic GPU sleep scheduling.

use alife_core::sleep::SleepWorkReceipt;
use alife_core::{
    BodyEventDelta, ConsolidationDriverEvent, ConsolidationIntent, ConsolidationState, HomeostaticParameters,
    HomeostaticSnapshot, OrganismId, ScaffoldContractError, SleepConsolidationConfig, SleepController, SleepPhase,
    SleepState, SleepTransition, SleepTrigger, Tick, Validate,
};
use alife_world::{OrganismSleepInput, WorldOrganismRecord};
use serde::{Deserialize, Serialize};

const SLEEP_WORK_FLAGS: [SleepWorkDue; 5] = [
    SleepWorkDue::REPLAY,
    SleepWorkDue::FAST_TO_LIFETIME,
    SleepWorkDue::PREDICTOR,
    SleepWorkDue::CONCEPT_GAP,
    SleepWorkDue::STRUCTURAL_GROWTH_PRUNING,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepWorkDue(u8);

impl SleepWorkDue {
    pub const REPLAY: Self = Self(1 << 0);
    pub const FAST_TO_LIFETIME: Self = Self(1 << 1);
    pub const PREDICTOR: Self = Self(1 << 2);
    pub const CONCEPT_GAP: Self = Self(1 << 3);
    pub const STRUCTURAL_GROWTH_PRUNING: Self = Self(1 << 4);

    pub const fn empty() -> Self {
        Self(0)
    }
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub const fn bits(self) -> u8 {
        self.0
    }
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepSubsystemCadence {
    pub replay_ticks: u64,
    pub fast_to_lifetime_ticks: u64,
    pub predictor_ticks: u64,
    pub concept_gap_ticks: u64,
    pub structural_growth_pruning_ticks: u64,
}

impl SleepSubsystemCadence {
    pub const fn reference() -> Self {
        Self {
            replay_ticks: 1,
            fast_to_lifetime_ticks: 2,
            predictor_ticks: 2,
            concept_gap_ticks: 4,
            structural_growth_pruning_ticks: 4,
        }
    }

    pub fn validate(self) -> Result<(), ScaffoldContractError> {
        if self.periods().contains(&0) {
            Err(ScaffoldContractError::ScalarOutOfRange)
        } else {
            Ok(())
        }
    }

    const fn periods(self) -> [u64; 5] {
        [
            self.replay_ticks,
            self.fast_to_lifetime_ticks,
            self.predictor_ticks,
            self.concept_gap_ticks,
            self.structural_growth_pruning_ticks,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepPhaseReceipt {
    pub phase: SleepPhase,
    pub cycle_id: u64,
    pub tick: Tick,
    pub due_work: SleepWorkDue,
    pub work_units: u64,
    pub cumulative_work_units: u64,
    pub sealed: bool,
}

pub trait GpuSleepConsolidationDriver {
    fn progress(
        &mut self,
        organism_id: OrganismId,
        state: SleepState,
        intent: Option<ConsolidationIntent>,
    ) -> Result<Option<ConsolidationDriverEvent>, ScaffoldContractError>;

    fn run_bounded_sleep_transaction(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
        _homeostasis: &HomeostaticSnapshot,
        _tick: Tick,
        _due_work: SleepWorkDue,
    ) -> Result<Option<SleepWorkReceipt>, ScaffoldContractError> {
        Ok(None)
    }

    fn has_bounded_sleep_phase_data(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
    ) -> Result<bool, ScaffoldContractError> {
        Ok(true)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSleepScheduleEvent {
    pub tick: Tick,
    pub phase: SleepPhase,
    pub cycle_id: u64,
    pub transition: Option<SleepTransition>,
    pub consolidation_kind_raw: u16,
    pub motor_eligible: bool,
    pub sleep_work_units: u64,
    pub phase_receipt: SleepPhaseReceipt,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuSleepScheduler {
    controller: SleepController,
    cadence: SleepSubsystemCadence,
    last_emitted_intent_cycle: Option<u64>,
    last_sleep_work_cycle: Option<u64>,
    last_sleep_work_ticks: [Option<Tick>; 5],
}

impl GpuSleepScheduler {
    pub fn new(config: SleepConsolidationConfig) -> Result<Self, ScaffoldContractError> {
        Self::with_cadence(config, SleepSubsystemCadence::reference())
    }

    pub fn with_cadence(
        config: SleepConsolidationConfig,
        cadence: SleepSubsystemCadence,
    ) -> Result<Self, ScaffoldContractError> {
        cadence.validate()?;
        Ok(Self {
            controller: SleepController::new(config)?,
            cadence,
            last_emitted_intent_cycle: None,
            last_sleep_work_cycle: None,
            last_sleep_work_ticks: [None; 5],
        })
    }

    pub fn restore(config: SleepConsolidationConfig, state: SleepState) -> Result<Self, ScaffoldContractError> {
        Self::restore_with_cadence(config, state, SleepSubsystemCadence::reference())
    }

    pub fn restore_with_cadence(
        config: SleepConsolidationConfig,
        state: SleepState,
        cadence: SleepSubsystemCadence,
    ) -> Result<Self, ScaffoldContractError> {
        cadence.validate()?;
        let controller = SleepController::restore(config, state)?;
        let last_emitted_intent_cycle = (state.phase == SleepPhase::Consolidating
            && state.consolidation != ConsolidationState::None)
            .then_some(state.active_cycle_id);
        Ok(Self {
            controller,
            cadence,
            last_emitted_intent_cycle,
            last_sleep_work_cycle: None,
            last_sleep_work_ticks: [None; 5],
        })
    }

    pub const fn state(&self) -> SleepState {
        self.controller.state()
    }
    pub const fn cadence(&self) -> SleepSubsystemCadence {
        self.cadence
    }

    pub fn force_recovery_sleep(&mut self, tick: Tick) -> Result<SleepTransition, ScaffoldContractError> {
        self.controller.force_sleep(tick, SleepTrigger::RecoveryProtocol)
    }

    pub fn scheduled_tick<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism_id: OrganismId,
        homeostasis: &HomeostaticSnapshot,
        parameters: HomeostaticParameters,
        tick: Tick,
        driver: &mut D,
    ) -> Result<GpuSleepScheduleEvent, ScaffoldContractError> {
        let transition = if self.controller.state().phase == SleepPhase::Awake {
            self.controller.evaluate_homeostasis(homeostasis, parameters, tick)?
        } else {
            self.controller.advance(tick)?
        };
        let state = self.progress_and_finalize(organism_id, driver)?;
        Ok(Self::event(tick, transition, state, state.phase == SleepPhase::Awake, SleepWorkDue::empty(), 0, 0, false))
    }

    pub fn scheduled_tick_with_organism<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism: &mut WorldOrganismRecord,
        parameters: HomeostaticParameters,
        tick: Tick,
        driver: &mut D,
        explicit_sleep_behavior: bool,
    ) -> Result<GpuSleepScheduleEvent, ScaffoldContractError> {
        self.scheduled_tick_with_rest_onset_v1(organism, parameters, tick, driver, explicit_sleep_behavior, None)
    }

    /// An optional, already sealed outcome from the preceding world interval
    /// can qualify a new voluntary sleep bout. No patch means ordinary entry.
    pub fn scheduled_tick_with_rest_onset_v1<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism: &mut WorldOrganismRecord,
        parameters: HomeostaticParameters,
        tick: Tick,
        driver: &mut D,
        explicit_sleep_behavior: bool,
        rest_onset: Option<&alife_core::ExperiencePatch>,
    ) -> Result<GpuSleepScheduleEvent, ScaffoldContractError> {
        let before = organism.authoritative_sleep_input()?;
        if !before.lifecycle.is_alive() {
            return Err(ScaffoldContractError::InvalidId);
        }
        let recovering = self.controller.state().phase != SleepPhase::Awake;
        organism.advance_biology_once(
            tick,
            BodyEventDelta { sleep_recovery: if recovering { 1.0 } else { 0.0 }, ..BodyEventDelta::zero() },
        )?;
        let input = organism.authoritative_sleep_input()?;
        if input.biological_tick != tick {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }

        let transition = if let Some(patch) = rest_onset.filter(|_| !recovering && input.body_sleeping) {
            // Qualify voluntary entry without mutating the live controller
            // until replay is available. Ordinary and emergency entry never
            // depend on this extra query.
            let mut candidate = self.controller;
            let edge = candidate.evaluate_rest_onset_v1(
                input.organism_id,
                organism.biochemistry(),
                organism.phenotype(),
                parameters,
                patch,
            )?;
            if edge.is_some_and(|e| e.trigger == SleepTrigger::RestOnsetV1)
                && !driver.has_bounded_sleep_phase_data(input.organism_id, self.controller.state())?
            {
                None
            } else {
                self.controller = candidate;
                edge
            }
        } else {
            self.advance_authoritative(&input, parameters, tick)?
        };
        let st_before = self.controller.state();
        let (mut due_work, mut work_units) = (SleepWorkDue::empty(), 0);
        if st_before.phase == SleepPhase::Consolidating
            && st_before.consolidation == ConsolidationState::None
            && driver.has_bounded_sleep_phase_data(input.organism_id, st_before)?
        {
            due_work = self.sleep_work_due_for_cycle(st_before.active_cycle_id, tick);
            work_units =
                self.run_due_sleep_work(driver, input.organism_id, st_before, &input.homeostasis, tick, due_work)?;
        }

        let state = self.progress_and_finalize(input.organism_id, driver)?;
        organism.seal_sleep_phase(state.phase, Self::cycle_id(state), tick, work_units)?;
        let seal = organism.sleep_seal();
        Ok(Self::event(
            tick,
            transition,
            state,
            state.phase == SleepPhase::Awake || explicit_sleep_behavior,
            due_work,
            work_units,
            seal.work_units,
            true,
        ))
    }

    fn run_due_sleep_work<D: GpuSleepConsolidationDriver>(
        &mut self,
        driver: &mut D,
        organism_id: OrganismId,
        state: SleepState,
        homeostasis: &HomeostaticSnapshot,
        tick: Tick,
        due_work: SleepWorkDue,
    ) -> Result<u64, ScaffoldContractError> {
        if due_work.is_empty() {
            return Ok(0);
        }
        let cfg = self.controller.config();
        let mut eff = *homeostasis;
        if state.last_trigger != Some(SleepTrigger::RestOnsetV1) {
            // Preserve the existing driver input for all legacy triggers.
            eff.drives.fatigue = eff.drives.fatigue.max(cfg.fatigue_threshold.raw());
            eff.hormones.sleep_pressure = eff.hormones.sleep_pressure.max(cfg.sleep_pressure_threshold.raw());
        }
        let receipt = driver
            .run_bounded_sleep_transaction(organism_id, state, &eff, tick, due_work)?
            .ok_or(ScaffoldContractError::MissingPhaseData)?;
        receipt.validate_contract()?;
        if receipt.tick != tick {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        if self.last_sleep_work_cycle != Some(state.active_cycle_id) {
            self.last_sleep_work_cycle = Some(state.active_cycle_id);
            self.last_sleep_work_ticks = [None; 5];
        }
        for (i, flag) in SLEEP_WORK_FLAGS.into_iter().enumerate() {
            if due_work.contains(flag) {
                self.last_sleep_work_ticks[i] = Some(tick);
            }
        }
        Ok(receipt.work_units)
    }

    fn advance_authoritative(
        &mut self,
        input: &OrganismSleepInput,
        parameters: HomeostaticParameters,
        tick: Tick,
    ) -> Result<Option<SleepTransition>, ScaffoldContractError> {
        match self.controller.state().phase {
            SleepPhase::Awake => self.controller.evaluate_homeostasis(&input.homeostasis, parameters, tick),
            SleepPhase::Waking => {
                let cfg = self.controller.config();
                if input.homeostasis.drives.fatigue < cfg.fatigue_threshold.raw()
                    && input.homeostasis.hormones.sleep_pressure < cfg.sleep_pressure_threshold.raw()
                {
                    self.controller.advance(tick)
                } else {
                    Ok(None)
                }
            }
            _ => self.controller.advance(tick),
        }
    }

    fn progress_and_finalize<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism_id: OrganismId,
        driver: &mut D,
    ) -> Result<SleepState, ScaffoldContractError> {
        let before = self.controller.state();
        if before.phase == SleepPhase::Consolidating {
            let intent = (before.consolidation == ConsolidationState::None
                && self.last_emitted_intent_cycle != Some(before.active_cycle_id))
            .then_some(ConsolidationIntent { cycle_id: before.active_cycle_id });
            let progress = driver.progress(organism_id, before, intent)?;
            if intent.is_some() && progress.is_none() {
                return Err(ScaffoldContractError::MissingPhaseData);
            }
            if let Some(p) = progress {
                self.controller.apply_consolidation_driver_event(p)?;
                if let Some(i) = intent {
                    self.last_emitted_intent_cycle = Some(i.cycle_id);
                }
            }
        }
        let state = self.controller.state();
        if state.phase == SleepPhase::Awake {
            self.last_emitted_intent_cycle = None;
            self.last_sleep_work_cycle = None;
            self.last_sleep_work_ticks = [None; 5];
        }
        Ok(state)
    }

    fn sleep_work_due_for_cycle(&self, cycle_id: u64, tick: Tick) -> SleepWorkDue {
        let previous =
            if self.last_sleep_work_cycle == Some(cycle_id) { self.last_sleep_work_ticks } else { [None; 5] };
        let periods = self.cadence.periods();
        let mut due = SleepWorkDue::empty();
        for i in 0..5 {
            if previous[i].is_none_or(|last| tick.raw().saturating_sub(last.raw()) >= periods[i]) {
                due.insert(SLEEP_WORK_FLAGS[i]);
            }
        }
        due
    }

    #[allow(clippy::too_many_arguments)]
    fn event(
        tick: Tick,
        transition: Option<SleepTransition>,
        state: SleepState,
        motor_eligible: bool,
        due_work: SleepWorkDue,
        work_units: u64,
        cumulative_work_units: u64,
        sealed: bool,
    ) -> GpuSleepScheduleEvent {
        let cycle_id = Self::cycle_id(state);
        GpuSleepScheduleEvent {
            tick,
            phase: state.phase,
            cycle_id,
            transition,
            consolidation_kind_raw: state.consolidation.kind_raw(),
            motor_eligible,
            sleep_work_units: work_units,
            phase_receipt: SleepPhaseReceipt {
                phase: state.phase,
                cycle_id,
                tick,
                due_work,
                work_units,
                cumulative_work_units,
                sealed,
            },
        }
    }

    const fn cycle_id(s: SleepState) -> u64 {
        if s.active_cycle_id == 0 {
            s.last_consolidated_cycle_id
        } else {
            s.active_cycle_id
        }
    }
}
