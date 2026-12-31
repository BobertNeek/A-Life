//! Automatic GPU sleep scheduling.

use alife_core::sleep::SleepWorkReceipt;
use alife_core::{
    BodyEventDelta, ConsolidationDriverEvent, ConsolidationIntent, ConsolidationState, ContractError, ContractResult,
    HomeostaticParameters, HomeostaticSnapshot, OrganismId, SleepConsolidationConfig, SleepController, SleepPhase,
    SleepState, SleepTransition, SleepTrigger, Tick, Validate,
};
use alife_world::WorldOrganismRecord;
use serde::{Deserialize, Serialize};

use crate::bail_if;

type Sce = ContractError;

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
    pub fn validate(self) -> ContractResult<()> {
        bail_if!(self.periods().contains(&0), Sce::ScalarOutOfRange);
        Ok(())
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
    ) -> ContractResult<Option<ConsolidationDriverEvent>>;

    fn run_bounded_sleep_transaction(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
        _homeostasis: &HomeostaticSnapshot,
        _tick: Tick,
        _due_work: SleepWorkDue,
    ) -> ContractResult<Option<SleepWorkReceipt>> {
        Ok(None)
    }

    fn has_bounded_sleep_phase_data(&mut self, _organism_id: OrganismId, _state: SleepState) -> ContractResult<bool> {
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
    pub fn new(config: SleepConsolidationConfig) -> ContractResult<Self> {
        Self::with_cadence(config, SleepSubsystemCadence::reference())
    }
    pub fn with_cadence(config: SleepConsolidationConfig, cadence: SleepSubsystemCadence) -> ContractResult<Self> {
        cadence.validate()?;
        Ok(Self {
            controller: SleepController::new(config)?,
            cadence,
            last_emitted_intent_cycle: None,
            last_sleep_work_cycle: None,
            last_sleep_work_ticks: [None; 5],
        })
    }
    pub fn restore(config: SleepConsolidationConfig, state: SleepState) -> ContractResult<Self> {
        Self::restore_with_cadence(config, state, SleepSubsystemCadence::reference())
    }
    pub fn restore_with_cadence(
        config: SleepConsolidationConfig,
        state: SleepState,
        cadence: SleepSubsystemCadence,
    ) -> ContractResult<Self> {
        cadence.validate()?;
        Ok(Self {
            controller: SleepController::restore(config, state)?,
            cadence,
            last_emitted_intent_cycle: (state.phase == SleepPhase::Consolidating
                && state.consolidation != ConsolidationState::None)
                .then_some(state.active_cycle_id),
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
    pub fn force_recovery_sleep(&mut self, tick: Tick) -> ContractResult<SleepTransition> {
        self.controller.force_sleep(tick, SleepTrigger::RecoveryProtocol)
    }

    pub fn scheduled_tick<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism_id: OrganismId,
        homeostasis: &HomeostaticSnapshot,
        parameters: HomeostaticParameters,
        tick: Tick,
        driver: &mut D,
    ) -> ContractResult<GpuSleepScheduleEvent> {
        let transition = if self.controller.state().phase == SleepPhase::Awake {
            self.controller.evaluate_homeostasis(homeostasis, parameters, tick)?
        } else {
            self.controller.advance(tick)?
        };
        let state = self.progress_and_finalize(organism_id, driver)?;
        Ok(Self::event(tick, transition, state, state.phase == SleepPhase::Awake, SleepWorkDue::empty(), (0, 0, false)))
    }

    pub fn scheduled_tick_with_organism<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism: &mut WorldOrganismRecord,
        parameters: HomeostaticParameters,
        tick: Tick,
        driver: &mut D,
        explicit_sleep_behavior: bool,
    ) -> ContractResult<GpuSleepScheduleEvent> {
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
    ) -> ContractResult<GpuSleepScheduleEvent> {
        bail_if!(!organism.authoritative_sleep_input()?.lifecycle.is_alive(), Sce::InvalidId);
        let recovering = self.controller.state().phase != SleepPhase::Awake;
        let sleep_recovery = if recovering { 1.0 } else { 0.0 };
        organism.advance_biology_once(tick, BodyEventDelta { sleep_recovery, ..BodyEventDelta::zero() })?;
        let input = organism.authoritative_sleep_input()?;
        bail_if!(input.biological_tick != tick, Sce::NonMonotonicTick);

        let transition = if let Some(patch) = rest_onset.filter(|_| !recovering && input.body_sleeping) {
            // Qualify voluntary entry without mutating the live controller
            // until replay is available. Ordinary and emergency entry never
            // depend on this extra query.
            let mut cand = self.controller;
            let edge = cand.evaluate_rest_onset_v1(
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
                self.controller = cand;
                edge
            }
        } else {
            let cfg = self.controller.config();
            match self.controller.state().phase {
                SleepPhase::Awake => self.controller.evaluate_homeostasis(&input.homeostasis, parameters, tick)?,
                SleepPhase::Waking
                    if input.homeostasis.drives.fatigue >= cfg.fatigue_threshold.raw()
                        || input.homeostasis.hormones.sleep_pressure >= cfg.sleep_pressure_threshold.raw() =>
                {
                    None
                }
                _ => self.controller.advance(tick)?,
            }
        };
        let st = self.controller.state();
        let (mut due_work, mut work_units) = (SleepWorkDue::empty(), 0);
        if st.phase == SleepPhase::Consolidating
            && st.consolidation == ConsolidationState::None
            && driver.has_bounded_sleep_phase_data(input.organism_id, st)?
        {
            let prev = if self.last_sleep_work_cycle == Some(st.active_cycle_id) {
                self.last_sleep_work_ticks
            } else {
                [None; 5]
            };
            for ((last, period), flag) in prev.into_iter().zip(self.cadence.periods()).zip(SLEEP_WORK_FLAGS) {
                if last.is_none_or(|t| tick.raw().saturating_sub(t.raw()) >= period) {
                    due_work.insert(flag);
                }
            }
            work_units = self.run_due_sleep_work(driver, input.organism_id, st, &input.homeostasis, tick, due_work)?;
        }

        let state = self.progress_and_finalize(input.organism_id, driver)?;
        organism.seal_sleep_phase(state.phase, Self::cycle_id(state), tick, work_units)?;
        let motor_eligible = state.phase == SleepPhase::Awake || explicit_sleep_behavior;
        Ok(Self::event(
            tick,
            transition,
            state,
            motor_eligible,
            due_work,
            (work_units, organism.sleep_seal().work_units, true),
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
    ) -> Result<u64, Sce> {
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
            .ok_or(Sce::MissingPhaseData)?;
        receipt.validate_contract()?;
        bail_if!(receipt.tick != tick, Sce::NonMonotonicTick);
        if self.last_sleep_work_cycle != Some(state.active_cycle_id) {
            self.last_sleep_work_cycle = Some(state.active_cycle_id);
            self.last_sleep_work_ticks = [None; 5];
        }
        for (slot, flag) in self.last_sleep_work_ticks.iter_mut().zip(SLEEP_WORK_FLAGS) {
            if due_work.contains(flag) {
                *slot = Some(tick);
            }
        }
        Ok(receipt.work_units)
    }

    fn progress_and_finalize<D: GpuSleepConsolidationDriver>(
        &mut self,
        organism_id: OrganismId,
        driver: &mut D,
    ) -> Result<SleepState, Sce> {
        let before = self.controller.state();
        if before.phase == SleepPhase::Consolidating {
            let intent = (before.consolidation == ConsolidationState::None
                && self.last_emitted_intent_cycle != Some(before.active_cycle_id))
            .then_some(ConsolidationIntent { cycle_id: before.active_cycle_id });
            let progress = driver.progress(organism_id, before, intent)?;
            bail_if!(intent.is_some() && progress.is_none(), Sce::MissingPhaseData);
            if let Some(p) = progress {
                self.controller.apply_consolidation_driver_event(p)?;
                if let Some(i) = intent {
                    self.last_emitted_intent_cycle = Some(i.cycle_id);
                }
            }
        }
        let state = self.controller.state();
        if state.phase == SleepPhase::Awake {
            (self.last_emitted_intent_cycle, self.last_sleep_work_cycle, self.last_sleep_work_ticks) =
                (None, None, [None; 5]);
        }
        Ok(state)
    }

    fn event(
        tick: Tick,
        transition: Option<SleepTransition>,
        state: SleepState,
        motor_eligible: bool,
        due_work: SleepWorkDue,
        (work_units, cumulative_work_units, sealed): (u64, u64, bool),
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
