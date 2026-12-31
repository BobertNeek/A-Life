//! Sleep scheduling, durable GPU consolidation, and bounded memory, predictor,
//! and topology replay.

use std::collections::BTreeSet;

use serde::{de::Error as _, Deserialize, Deserializer, Serialize};

mod gpu_contracts;
pub use gpu_contracts::*;
mod replay;
pub use replay::*;

use crate::{
    predictive::GroundedSuccessorPredictor,
    require_current_version, validate_finite, CanonicalDigestBuilder, ChemistryModulation, Confidence, ContractError,
    ContractError::{ConsolidationGenerationMismatch, ScalarOutOfRange},
    ContractResult, DurationTicks, HomeostaticParameters, HomeostaticSnapshot, MemoryBank, MemoryId, NormalizedScalar,
    ProjectionRoutingRef, RecoveryTrigger, SchemaKind, SchemaVersions, Tick, TopologicalMap, TopologySidecar, Validate,
};

pub const SLEEP_CONSOLIDATION_SCHEMA_VERSION: u16 = SchemaVersions::CURRENT.sleep_consolidation.0;

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepPhase {
    Awake = 1,
    EnteringSleep = 2,
    Consolidating = 3,
    Waking = 4,
    ForcedRecoverySleep = 5,
}

impl SleepPhase {
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub fn try_from_raw(raw: u16) -> ContractResult<Self> {
        match raw {
            1 => Ok(Self::Awake),
            2 => Ok(Self::EnteringSleep),
            3 => Ok(Self::Consolidating),
            4 => Ok(Self::Waking),
            5 => Ok(Self::ForcedRecoverySleep),
            _ => Err(ScalarOutOfRange),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepTrigger {
    FatigueThreshold,
    ForcedRequest,
    RecoveryProtocol,
    SeizureHyperactivity,
    CatatoniaEnergyHypoplasia,
    ExtremeFatigue,
    UnsafeActiveState,
    /// Experimental voluntary entry. One validated Rest interval left
    /// measurable sleep pressure in a developmentally ready organism.
    RestOnsetV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepTransition {
    pub from: SleepPhase,
    pub to: SleepPhase,
    pub tick: Tick,
    pub trigger: SleepTrigger,
}

validated_record! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
    pub struct SleepState {
        pub schema_version: u16,
        pub phase: SleepPhase,
        pub phase_started_tick: Tick,
        pub entered_sleep_tick: Option<Tick>,
        pub cycles_completed: u32,
        pub last_trigger: Option<SleepTrigger>,
        pub active_cycle_id: u64,
        pub last_consolidated_cycle_id: u64,
        pub consolidation: ConsolidationState,
    } => validate_contract
}

impl SleepState {
    pub const fn awake_at(tick: Tick) -> Self {
        Self {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            phase: SleepPhase::Awake,
            phase_started_tick: tick,
            entered_sleep_tick: None,
            cycles_completed: 0,
            last_trigger: None,
            active_cycle_id: 0,
            last_consolidated_cycle_id: 0,
            consolidation: ConsolidationState::None,
        }
    }
}

impl Validate for SleepState {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::SleepConsolidation, self.schema_version)?;
        if let Some(entered) = self.entered_sleep_tick {
            Tick::validate_monotonic(entered, self.phase_started_tick)?;
        }
        bail_if!(
            self.last_consolidated_cycle_id > u64::from(self.cycles_completed)
                || (self.last_trigger == Some(SleepTrigger::RestOnsetV1)
                    && (self.phase == SleepPhase::ForcedRecoverySleep
                        || (self.phase == SleepPhase::Awake && self.cycles_completed == 0)
                        || (self.phase != SleepPhase::Awake && self.entered_sleep_tick.is_none())))
                || (self.phase == SleepPhase::Awake
                    && (self.active_cycle_id != 0 || self.consolidation != ConsolidationState::None))
                || (self.phase != SleepPhase::Awake && self.active_cycle_id == 0)
                || (!matches!(self.phase, SleepPhase::Consolidating | SleepPhase::Waking)
                    && self.consolidation != ConsolidationState::None)
                || (self.phase == SleepPhase::Waking
                    && !matches!(self.consolidation, ConsolidationState::Committed { .. })),
            ConsolidationGenerationMismatch,
        );
        if matches!(self.phase, SleepPhase::Consolidating | SleepPhase::Waking) {
            self.consolidation.validate_for_cycle(self.active_cycle_id)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SleepConsolidationConfig {
    pub schema_version: u16,
    pub fatigue_threshold: NormalizedScalar,
    pub sleep_pressure_threshold: NormalizedScalar,
    pub entering_duration: DurationTicks,
    pub waking_duration: DurationTicks,
    pub forced_recovery_min_duration: DurationTicks,
    pub memory_max_records_after: usize,
    pub concept_simplex_consolidation_limit: usize,
}

impl SleepConsolidationConfig {
    pub const fn reference() -> Self {
        Self {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            fatigue_threshold: NormalizedScalar(0.9),
            sleep_pressure_threshold: NormalizedScalar(0.85),
            entering_duration: DurationTicks(3),
            waking_duration: DurationTicks(3),
            forced_recovery_min_duration: DurationTicks(8),
            memory_max_records_after: 64,
            concept_simplex_consolidation_limit: 64,
        }
    }
}

impl Validate for SleepConsolidationConfig {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::SleepConsolidation, self.schema_version)?;
        NormalizedScalar::new(self.fatigue_threshold.raw())?;
        NormalizedScalar::new(self.sleep_pressure_threshold.raw())?;
        crate::reject_if(
            self.entering_duration.raw() == 0
                || self.waking_duration.raw() == 0
                || self.forced_recovery_min_duration.raw() == 0
                || self.memory_max_records_after == 0
                || self.concept_simplex_consolidation_limit == 0,
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SleepController {
    config: SleepConsolidationConfig,
    state: SleepState,
}

impl SleepController {
    pub fn new(config: SleepConsolidationConfig) -> ContractResult<Self> {
        config.validate_contract()?;
        Ok(Self { config, state: SleepState::awake_at(Tick::ZERO) })
    }
    /// Restores an already validated durable sleep transaction without replaying phase transitions.
    pub fn restore(config: SleepConsolidationConfig, state: SleepState) -> ContractResult<Self> {
        config.validate_contract()?;
        state.validate_contract()?;
        Ok(Self { config, state })
    }
    copy_getters! { config: SleepConsolidationConfig, state: SleepState }
    pub fn evaluate_homeostasis(
        &mut self,
        homeostasis: &HomeostaticSnapshot,
        parameters: HomeostaticParameters,
        tick: Tick,
    ) -> ContractResult<Option<SleepTransition>> {
        homeostasis.validate_contract()?;
        parameters.validate_contract()?;
        Tick::validate_monotonic(self.state.phase_started_tick, tick)?;
        if self.state.phase != SleepPhase::Awake {
            return Ok(None);
        }
        let recovery = ChemistryModulation::recovery_triggers(homeostasis, parameters)?;
        let (phase, trigger) = if recovery.contains(RecoveryTrigger::SeizureHyperactivity) {
            (SleepPhase::ForcedRecoverySleep, SleepTrigger::SeizureHyperactivity)
        } else if recovery.contains(RecoveryTrigger::CatatoniaEnergyHypoplasia) {
            (SleepPhase::ForcedRecoverySleep, SleepTrigger::CatatoniaEnergyHypoplasia)
        } else if homeostasis.drives.fatigue >= self.config.fatigue_threshold.raw()
            || homeostasis.hormones.sleep_pressure >= self.config.sleep_pressure_threshold.raw()
        {
            (SleepPhase::EnteringSleep, SleepTrigger::FatigueThreshold)
        } else {
            return Ok(None);
        };
        Ok(Some(self.transition_to(phase, tick, trigger)?))
    }

    /// Opt in for this evaluation only. Standard threshold and emergency transitions take precedence.
    pub fn evaluate_rest_onset_v1(
        &mut self,
        organism_id: crate::OrganismId,
        biology: &crate::BiochemistryState,
        phenotype: &crate::CreaturePhenotype,
        parameters: HomeostaticParameters,
        patch: &crate::ExperiencePatch,
    ) -> ContractResult<Option<SleepTransition>> {
        let tick = biology.tick;
        let ordinary = self.evaluate_homeostasis(&biology.homeostasis, parameters, tick)?;
        if ordinary.is_some() || self.state.phase != SleepPhase::Awake {
            return Ok(ordinary);
        }
        let schedule = &phenotype.brain_genome.developmental_schedule;
        let cadence = u64::from(schedule.consolidation_cadence_ticks);
        let dev = &biology.development;
        if !biology.body.sleeping
            || !dev.sleep_maturation_ready
            || dev.maturation < schedule.sleep_pressure_maturation_gate.raw()
            || dev.age_ticks.raw() < cadence
            || tick.raw().saturating_sub(self.state.phase_started_tick.raw()) < cadence
            || biology.homeostasis.hormones.sleep_pressure <= 0.0
        {
            return Ok(None);
        }
        let (header, outcome) = (patch.header(), patch.outcome());
        let Some(measured) = &outcome.measured_physiology else { return Ok(None) };
        if header.organism_id != organism_id
            || header.phase != crate::ExperiencePatchPhase::Sealed
            || header.world_tick.raw().checked_add(1) != Some(tick.raw())
            || outcome.outcome_tick != tick
            || measured.before.tick != header.world_tick
            || measured.before.body.sleeping
            || measured.after != *biology
            || measured.before.homeostasis.hormones.sleep_pressure <= biology.homeostasis.hormones.sleep_pressure
            || !outcome.joint.as_ref().is_some_and(|j| {
                j.channel_outcomes.iter().any(|c| {
                    c.channel == crate::MotorChannel::Posture
                        && c.execution_evidence.is_some_and(|e| {
                            e.primitive == crate::ActionKind::Rest.canonical_id()
                                && e.succeeded
                                && e.body_inputs.sleep_recovery > 0.0
                        })
                })
            })
        {
            return Ok(None);
        }
        patch.validate_contract()?;
        biology.validate_against(phenotype)?;
        Ok(Some(self.transition_to(SleepPhase::EnteringSleep, tick, SleepTrigger::RestOnsetV1)?))
    }

    pub fn force_sleep(&mut self, tick: Tick, trigger: SleepTrigger) -> ContractResult<SleepTransition> {
        Tick::validate_monotonic(self.state.phase_started_tick, tick)?;
        let trigger = match trigger {
            SleepTrigger::FatigueThreshold | SleepTrigger::RestOnsetV1 => SleepTrigger::ForcedRequest,
            other => other,
        };
        self.transition_to(SleepPhase::ForcedRecoverySleep, tick, trigger)
    }
    pub fn advance(&mut self, tick: Tick) -> ContractResult<Option<SleepTransition>> {
        Tick::validate_monotonic(self.state.phase_started_tick, tick)?;
        let elapsed = tick.raw().saturating_sub(self.state.phase_started_tick.raw()).min(u64::from(u32::MAX)) as u32;
        let next_phase = match self.state.phase {
            SleepPhase::EnteringSleep if elapsed >= self.config.entering_duration.raw() => {
                Some(SleepPhase::Consolidating)
            }
            SleepPhase::Consolidating if matches!(self.state.consolidation, ConsolidationState::Committed { .. }) => {
                Some(SleepPhase::Waking)
            }
            SleepPhase::Waking if elapsed >= self.config.waking_duration.raw() => Some(SleepPhase::Awake),
            SleepPhase::ForcedRecoverySleep if elapsed >= self.config.forced_recovery_min_duration.raw() => {
                Some(SleepPhase::Consolidating)
            }
            _ => None,
        };
        let Some(next_phase) = next_phase else { return Ok(None) };
        let trigger = self.state.last_trigger.unwrap_or(SleepTrigger::RecoveryProtocol);
        Ok(Some(self.transition_to(next_phase, tick, trigger)?))
    }
    pub fn apply_consolidation_driver_event(&mut self, event: ConsolidationDriverEvent) -> ContractResult<()> {
        bail_if!(
            self.state.phase != SleepPhase::Consolidating || self.state.active_cycle_id == 0,
            ConsolidationGenerationMismatch,
        );
        let active_cycle_id = self.state.active_cycle_id;
        let next = match (self.state.consolidation, event) {
            (
                ConsolidationState::None,
                ConsolidationDriverEvent::ReplayAssetPersisted {
                    intent,
                    replay_digest,
                    replay_event_count,
                    replay_eligibility_sample_count,
                },
            ) if intent.cycle_id == active_cycle_id => ConsolidationState::Pending {
                intent,
                replay_digest,
                replay_event_count,
                replay_eligibility_sample_count,
            },
            (
                ConsolidationState::Pending {
                    intent,
                    replay_digest,
                    replay_event_count,
                    replay_eligibility_sample_count,
                },
                ConsolidationDriverEvent::Prepared { request },
            ) if request.cycle_id == intent.cycle_id
                && request.replay_digest == replay_digest
                && replay_event_count <= request.max_replay_events
                && replay_eligibility_sample_count <= request.max_replay_eligibility_samples =>
            {
                request.validate_contract()?;
                ConsolidationState::Prepared { request }
            }
            (
                ConsolidationState::Prepared { request: expected },
                ConsolidationDriverEvent::Submitted { request, job_id },
            ) if request == expected => ConsolidationState::Submitted { request, job_id },
            (
                ConsolidationState::Submitted { request: expected, job_id: expected_lost },
                ConsolidationDriverEvent::RecoveredSubmitted { request, lost_job_id, recovered_job_id },
            ) if request == expected && lost_job_id == expected_lost && recovered_job_id != lost_job_id => {
                ConsolidationState::Submitted { request, job_id: recovered_job_id }
            }
            (
                ConsolidationState::Submitted { request: expected, job_id },
                ConsolidationDriverEvent::Completed { request, staged },
            ) if request == expected && staged.job_id == job_id => {
                staged.validate_against(&request, 1, 1)?;
                ConsolidationState::Completed { request, staged }
            }
            (
                ConsolidationState::Completed { request, staged },
                ConsolidationDriverEvent::Committed { cycle_id, output_generation, output_digest },
            ) if cycle_id == request.cycle_id
                && output_generation == staged.output_generation
                && output_digest == staged.output_digest =>
            {
                ConsolidationState::Committed { cycle_id, output_generation, output_digest }
            }
            _ => return Err(ConsolidationGenerationMismatch),
        };
        next.validate_for_cycle(active_cycle_id)?;
        self.state.consolidation = next;
        self.state.validate_contract()
    }
    fn transition_to(
        &mut self,
        phase: SleepPhase,
        tick: Tick,
        trigger: SleepTrigger,
    ) -> ContractResult<SleepTransition> {
        let from = self.state.phase;
        let entered_sleep_tick = match (from, phase, self.state.entered_sleep_tick) {
            (SleepPhase::Awake, SleepPhase::Awake, _) | (_, SleepPhase::Awake, _) => None,
            (SleepPhase::Awake, _, _) => Some(tick),
            (_, _, existing) => existing,
        };
        let cycles_completed = if phase == SleepPhase::Awake && from != SleepPhase::Awake {
            self.state.cycles_completed.saturating_add(1)
        } else {
            self.state.cycles_completed
        };
        let (active_cycle_id, last_consolidated_cycle_id, consolidation) = match (from, phase) {
            (SleepPhase::Awake, SleepPhase::Awake) => {
                (0, self.state.last_consolidated_cycle_id, ConsolidationState::None)
            }
            (SleepPhase::Awake, _) => (
                self.state.last_consolidated_cycle_id.checked_add(1).ok_or(ContractError::InvalidId)?,
                self.state.last_consolidated_cycle_id,
                ConsolidationState::None,
            ),
            (_, SleepPhase::Awake) => {
                bail_if!(
                    !matches!(self.state.consolidation, ConsolidationState::Committed { .. }),
                    ConsolidationGenerationMismatch,
                );
                (0, self.state.active_cycle_id, ConsolidationState::None)
            }
            (_, SleepPhase::Consolidating | SleepPhase::Waking) => {
                (self.state.active_cycle_id, self.state.last_consolidated_cycle_id, self.state.consolidation)
            }
            _ => (self.state.active_cycle_id, self.state.last_consolidated_cycle_id, ConsolidationState::None),
        };
        self.state = SleepState {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            phase,
            phase_started_tick: tick,
            entered_sleep_tick,
            cycles_completed,
            last_trigger: Some(trigger),
            active_cycle_id,
            last_consolidated_cycle_id,
            consolidation,
        };
        self.state.validate_contract()?;
        Ok(SleepTransition { from, to: phase, tick, trigger })
    }
}

impl Validate for SleepController {
    fn validate_contract(&self) -> ContractResult<()> {
        self.config.validate_contract()?;
        self.state.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraitPromotionReport {
    pub promoted_count: u32,
    pub insufficient_evidence_count: u32,
    pub rejected_variance_count: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HTraceDrainReport {
    pub schema_version: u16,
    pub active_tiles: u32,
    pub active_synapses: u32,
    pub h_operational_delta_l1: f32,
    pub h_shadow_decay_l1: f32,
    pub lifetime_delta_l1: f32,
    pub alpha_reset_count: u32,
    pub promoted_trait_count: u32,
    pub genetic_layer_unchanged: bool,
}

impl Validate for HTraceDrainReport {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::SleepConsolidation, self.schema_version)?;
        for v in [self.h_operational_delta_l1, self.h_shadow_decay_l1, self.lifetime_delta_l1] {
            validate_finite(v)?;
            bail_if!(v < 0.0, ScalarOutOfRange);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCompressionReport {
    pub input_records: usize,
    pub output_records: usize,
    pub retained_source_memory_ids: Vec<MemoryId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConceptConsolidationReport {
    pub concepts_considered: u32,
    pub simplexes_considered: u32,
    pub preserved_gap_count: u32,
    pub decayed_gap_count: u32,
    pub curiosity_bias_count: u32,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepWorkStatus {
    SkippedLowPressure = 1,
    Consolidated = 2,
    NoRetainedMemories = 3,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepWorkReceipt {
    pub schema_version: u16,
    pub tick: Tick,
    pub status: SleepWorkStatus,
    pub fatigue: NormalizedScalar,
    pub sleep_pressure: NormalizedScalar,
    pub replay_digest: [u64; 4],
    pub replay_event_count: u32,
    pub replay_eligibility_sample_count: u32,
    pub promoted_memory_ids: Vec<MemoryId>,
    pub predictor_update_count: u32,
    pub concept: Option<ConceptConsolidationReport>,
    pub work_units: u64,
    pub canonical_digest: [u64; 4],
}

impl SleepWorkReceipt {
    #[expect(clippy::too_many_arguments, reason = "sleep work receipt validates each independently measured counter")]
    fn new(
        tick: Tick,
        status: SleepWorkStatus,
        fatigue: NormalizedScalar,
        sleep_pressure: NormalizedScalar,
        replay_digest: [u64; 4],
        replay_event_count: u32,
        replay_eligibility_sample_count: u32,
        promoted_memory_ids: Vec<MemoryId>,
        predictor_update_count: u32,
        concept: Option<ConceptConsolidationReport>,
        work_units: u64,
    ) -> ContractResult<Self> {
        let mut receipt = Self {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            tick,
            status,
            fatigue,
            sleep_pressure,
            replay_digest,
            replay_event_count,
            replay_eligibility_sample_count,
            promoted_memory_ids,
            predictor_update_count,
            concept,
            work_units,
            canonical_digest: [0; 4],
        };
        receipt.canonical_digest = receipt.recompute_canonical_digest()?;
        receipt.validated()
    }
    pub fn recompute_canonical_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(b"ALIFE-SLEEP-WORK-RECEIPT-V1");
        d.write_u16(self.schema_version);
        d.write_u64(self.tick.raw());
        d.write_u8(self.status as u8);
        d.write_f32s(&[self.fatigue.raw(), self.sleep_pressure.raw()])?;
        d.write_u64_seq(&self.replay_digest);
        d.write_u32s(&[self.replay_event_count, self.replay_eligibility_sample_count]);
        d.write_seq(&self.promoted_memory_ids, |d, id| d.write_u64(id.raw()));
        d.write_u32(self.predictor_update_count);
        if let Some(c) = self.concept {
            d.write_u8(1);
            d.write_u32s(&[
                c.concepts_considered,
                c.simplexes_considered,
                c.preserved_gap_count,
                c.decayed_gap_count,
                c.curiosity_bias_count,
            ]);
        } else {
            d.write_u8(0);
        }
        d.write_u64(self.work_units);
        Ok(d.finish256())
    }
}

impl Validate for SleepWorkReceipt {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::SleepConsolidation, self.schema_version)?;
        NormalizedScalar::new(self.fatigue.raw())?;
        NormalizedScalar::new(self.sleep_pressure.raw())?;
        let mut seen = BTreeSet::new();
        for id in &self.promoted_memory_ids {
            id.validate()?;
            bail_if!(!seen.insert(id.raw()), ConsolidationGenerationMismatch);
        }
        match self.status {
            SleepWorkStatus::SkippedLowPressure | SleepWorkStatus::NoRetainedMemories => {
                let needs_replay = self.status == SleepWorkStatus::NoRetainedMemories;
                bail_if!(
                    (self.replay_digest != [0; 4]) != needs_replay
                        || self.replay_event_count != 0
                        || self.replay_eligibility_sample_count != 0
                        || !self.promoted_memory_ids.is_empty()
                        || self.predictor_update_count != 0
                        || self.concept.is_some()
                        || self.work_units != 0,
                    ConsolidationGenerationMismatch,
                );
            }
            SleepWorkStatus::Consolidated => {
                bail_if!(
                    self.replay_digest == [0; 4]
                        || self.replay_event_count == 0
                        || self.replay_eligibility_sample_count == 0
                        || self.promoted_memory_ids.is_empty()
                        || self.promoted_memory_ids.len() > self.replay_event_count as usize
                        || self.predictor_update_count != self.replay_event_count
                        || self.concept.is_none()
                        || self.work_units == 0,
                    ConsolidationGenerationMismatch,
                );
            }
        }
        crate::reject_if(self.canonical_digest != self.recompute_canonical_digest()?, ConsolidationGenerationMismatch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StructuralEditKind {
    PruneMarker,
    Strengthen,
    Weaken,
    SynaptogenesisCandidate,
    Consolidate,
    RecompactionHint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StructuralEditReason {
    MemoryCorrelation,
    TopologyCorrelation,
    LowSalience,
    Recovery,
    Fatigue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructuralEditApplicationStatus {
    DeferredForSleepCompilation,
    DeferredForOfflineCompilation,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StructuralEditCandidate {
    pub candidate_id: u64,
    pub projection: ProjectionRoutingRef,
    pub kind: StructuralEditKind,
    pub reason: StructuralEditReason,
    pub salience: NormalizedScalar,
    pub confidence: Confidence,
    pub estimated_synapses: u32,
}

impl StructuralEditCandidate {
    pub fn new(
        candidate_id: u64,
        projection: ProjectionRoutingRef,
        kind: StructuralEditKind,
        reason: StructuralEditReason,
        salience: NormalizedScalar,
        confidence: Confidence,
        estimated_synapses: u32,
    ) -> ContractResult<Self> {
        Self { candidate_id, projection, kind, reason, salience, confidence, estimated_synapses }.validated()
    }
}

impl Validate for StructuralEditCandidate {
    fn validate_contract(&self) -> ContractResult<()> {
        bail_if!(self.candidate_id == 0 || self.estimated_synapses == 0, ContractError::InvalidId);
        NormalizedScalar::new(self.salience.raw())?;
        Confidence::new(self.confidence.raw())?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralEditBatch {
    pub schema_version: u16,
    pub tick: Tick,
    candidates: Vec<StructuralEditCandidate>,
    pub application_status: StructuralEditApplicationStatus,
}

impl StructuralEditBatch {
    pub fn new(
        tick: Tick,
        mut candidates: Vec<StructuralEditCandidate>,
        max_candidates: usize,
    ) -> ContractResult<Self> {
        bail_if!(max_candidates == 0 || candidates.len() > max_candidates, ScalarOutOfRange);
        candidates.sort_by_key(|c| {
            (c.candidate_id, c.kind, c.reason, c.projection.source_lobe.raw(), c.projection.target_lobe.raw())
        });
        Self {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            tick,
            candidates,
            application_status: StructuralEditApplicationStatus::DeferredForSleepCompilation,
        }
        .validated()
    }
    slice_getters! { candidates: &[StructuralEditCandidate] }
}

impl Validate for StructuralEditBatch {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::SleepConsolidation, self.schema_version)?;
        let mut seen = BTreeSet::new();
        for c in &self.candidates {
            c.validate_contract()?;
            bail_if!(!seen.insert(c.candidate_id), ContractError::InvalidId);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepConsolidationReport {
    pub schema_version: u16,
    pub tick: Tick,
    pub sleep_phase: SleepPhase,
    pub neural: HTraceDrainReport,
    pub memory: MemoryCompressionReport,
    pub topology: ConceptConsolidationReport,
    pub structural_edits: StructuralEditBatch,
    pub traits: TraitPromotionReport,
}

impl Validate for SleepConsolidationReport {
    fn validate_contract(&self) -> ContractResult<()> {
        require_current_version(SchemaKind::SleepConsolidation, self.schema_version)?;
        self.neural.validate_contract()?;
        self.structural_edits.validate_contract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SleepConsolidator {
    config: SleepConsolidationConfig,
    // Re-derived from the sealed phase. Never persist permission for a later tick.
    #[serde(skip)]
    admitted_rest_tick: Option<Tick>,
}

impl SleepConsolidator {
    pub fn new(config: SleepConsolidationConfig) -> ContractResult<Self> {
        config.validate_contract()?;
        Ok(Self { config, admitted_rest_tick: None })
    }
    /// A voluntary cycle has already qualified at entry. Keep actual concentrations in the receipt.
    pub fn for_scheduled_work(config: SleepConsolidationConfig, state: SleepState, tick: Tick) -> ContractResult<Self> {
        let mut value = Self::new(config)?;
        if state.last_trigger == Some(SleepTrigger::RestOnsetV1) {
            state.validate_contract()?;
            bail_if!(
                state.phase != SleepPhase::Consolidating
                    || state.consolidation != ConsolidationState::None
                    || state.phase_started_tick != tick
                    || !state.entered_sleep_tick.is_some_and(
                        |e| tick.raw().saturating_sub(e.raw()) >= u64::from(config.entering_duration.raw())
                    ),
                ConsolidationGenerationMismatch,
            );
            value.admitted_rest_tick = Some(tick);
        }
        Ok(value)
    }
    copy_getters! { config: SleepConsolidationConfig }
    pub fn run_bounded_transaction(
        &self,
        homeostasis: &HomeostaticSnapshot,
        tick: Tick,
        evidence: &SleepReplayEvidence,
        memory: &mut MemoryBank,
        predictor: &mut GroundedSuccessorPredictor,
        topology: &mut TopologySidecar,
    ) -> ContractResult<SleepWorkReceipt> {
        homeostasis.validate_contract()?;
        let fatigue = NormalizedScalar::new(homeostasis.drives.fatigue)?;
        let sleep_pressure = NormalizedScalar::new(homeostasis.hormones.sleep_pressure)?;
        let sleep_due = match self.admitted_rest_tick {
            Some(admitted) if admitted != tick || homeostasis.tick != tick => {
                return Err(ContractError::NonMonotonicTick)
            }
            Some(_) => true,
            None => {
                fatigue.raw() >= self.config.fatigue_threshold.raw()
                    || sleep_pressure.raw() >= self.config.sleep_pressure_threshold.raw()
            }
        };
        if !sleep_due {
            return SleepWorkReceipt::new(
                tick,
                SleepWorkStatus::SkippedLowPressure,
                fatigue,
                sleep_pressure,
                [0; 4],
                0,
                0,
                Vec::new(),
                0,
                None,
                0,
            );
        }
        evidence.validate_contract()?;
        bail_if!(evidence.batch.events.is_empty(), ContractError::MissingPhaseData);
        let mut eligible_events = Vec::with_capacity(evidence.batch.events.len());
        let mut eligible_event_indices = BTreeSet::new();
        let mut eligible_memory_ids = Vec::with_capacity(evidence.batch.events.len());
        for (idx, (event, target)) in evidence.batch.events.iter().zip(&evidence.prediction_targets).enumerate() {
            let Some(memory_id) = memory.memory_id_for_sleep_sequence(
                event.sequence_id,
                target.organism_id,
                event.action_id,
                event.family,
                event.originating_tick,
            )?
            else {
                continue;
            };
            eligible_event_indices.insert(idx);
            eligible_events.push((event, target));
            eligible_memory_ids.push(memory_id);
        }
        if eligible_events.is_empty() {
            return SleepWorkReceipt::new(
                tick,
                SleepWorkStatus::NoRetainedMemories,
                fatigue,
                sleep_pressure,
                evidence.canonical_digest,
                0,
                0,
                Vec::new(),
                0,
                None,
                0,
            );
        }
        let source_sequences = eligible_events.iter().map(|(e, _)| e.sequence_id).collect::<Vec<_>>();
        let (mut next_memory, mut next_predictor, mut next_topology) =
            (memory.clone(), predictor.clone(), topology.clone());
        let promoted_memory_ids = next_memory.memory_ids_for_sleep(
            &source_sequences,
            &eligible_memory_ids,
            self.config.memory_max_records_after,
        )?;
        let mut predictor_update_count = 0_u32;
        for (_, target) in eligible_events.iter().copied() {
            next_predictor.observe(target)?;
            predictor_update_count = predictor_update_count.saturating_add(1);
        }
        let concept = self.consolidate_topology_sidecar(&mut next_topology, 1)?;
        let replay_event_count = u32::try_from(eligible_events.len()).map_err(|_| ScalarOutOfRange)?;
        let replay_eligibility_sample_count = u32::try_from(
            evidence
                .batch
                .eligibility_samples
                .iter()
                .filter(|s| eligible_event_indices.contains(&usize::from(s.event_index)))
                .count(),
        )
        .map_err(|_| ScalarOutOfRange)?;
        let work_units = [
            u64::from(replay_event_count),
            u64::from(replay_eligibility_sample_count),
            u64::try_from(promoted_memory_ids.len()).unwrap_or(u64::MAX),
            u64::from(predictor_update_count),
            u64::from(concept.concepts_considered),
            u64::from(concept.simplexes_considered),
            u64::from(concept.preserved_gap_count),
            u64::from(concept.decayed_gap_count),
        ]
        .into_iter()
        .fold(0_u64, u64::saturating_add);
        let receipt = SleepWorkReceipt::new(
            tick,
            SleepWorkStatus::Consolidated,
            fatigue,
            sleep_pressure,
            evidence.canonical_digest,
            replay_event_count,
            replay_eligibility_sample_count,
            promoted_memory_ids,
            predictor_update_count,
            Some(concept),
            work_units,
        )?;
        *memory = next_memory;
        *predictor = next_predictor;
        *topology = next_topology;
        Ok(receipt)
    }
    pub fn consolidate_topology(
        &self,
        topology: &mut TopologicalMap,
        elapsed_ticks: u64,
    ) -> ContractResult<ConceptConsolidationReport> {
        topology.validate_contract()?;
        topology.decay_edges(elapsed_ticks)?;
        let limit = self.config.concept_simplex_consolidation_limit;
        Ok(ConceptConsolidationReport {
            concepts_considered: topology.concepts().len().min(limit) as u32,
            simplexes_considered: topology.simplexes().len().min(limit) as u32,
            preserved_gap_count: topology.unresolved_gaps().len() as u32,
            decayed_gap_count: 0,
            curiosity_bias_count: topology.curiosity_biases().len() as u32,
        })
    }
    pub fn consolidate_topology_sidecar(
        &self,
        topology: &mut TopologySidecar,
        elapsed_ticks: u64,
    ) -> ContractResult<ConceptConsolidationReport> {
        let report = self.consolidate_topology(topology.map_mut(), elapsed_ticks)?;
        topology.refresh_diagnostics_after_map_mutation()?;
        Ok(report)
    }
}

impl Validate for SleepConsolidator {
    fn validate_contract(&self) -> ContractResult<()> {
        self.config.validate_contract()
    }
}
