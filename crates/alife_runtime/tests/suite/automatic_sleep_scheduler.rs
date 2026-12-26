//! Automatic sleep scheduling and recovery with a deterministic consolidation driver.
use alife_core::sleep::{SleepWorkReceipt, SleepWorkStatus};
use alife_core::{
    BiochemistryState, BrainCapacityClass, ConsolidationDriverEvent, ConsolidationIntent, ConsolidationJobId,
    ConsolidationStagedOutput, CreatureGenome, FoundationGeneticIdentity, GpuConsolidationRequest,
    HomeostaticParameters, HomeostaticSnapshot, NormalizedScalar, OrganismId, PhenotypeHash, ScaffoldContractError,
    SleepConsolidationConfig, SleepPhase, SleepState, Tick, Validate, WorldEntityId,
    GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION, SLEEP_CONSOLIDATION_SCHEMA_VERSION,
};
use alife_runtime::{GpuSleepConsolidationDriver, GpuSleepScheduler, SleepWorkDue};
use alife_world::WorldOrganismRecord;

/// Each tuple is an unmodified resident phenotype and sealed replay patch
/// from seed 21419. These are entry decisions only. The game runtime test
/// separately replays the unscripted world through consolidation on device.
#[test]
#[ignore = "requires recorded Epoch 1 (CreaturePhenotype, ExperiencePatch) pairs"]
fn rest_onset_checks_observed_first_intervals_and_rejects_continuing_bouts() {
    use alife_core::{CreaturePhenotype, ExperiencePatch, SleepController, SleepTrigger};

    let path = std::env::var_os("ALIFE_REST_ONSET_EPOCH_21419_EXAMPLES").expect("recorded examples");
    let samples: Vec<(CreaturePhenotype, ExperiencePatch)> =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let expected = [
        (4, 3001, false), // awake
        (4, 3002, true),
        (4, 3003, false), // still sleeping, still has pressure
        (4, 3004, false),
        (4, 3050, false),  // new bout, pressure cleared
        (10, 5424, false), // positive residual but immature
        (10, 5427, false),
        (2, 14935, true),
        (10, 14913, true), // same organism, now mature
        (13, 17986, true),
        (13, 17987, false),
        (13, 17991, true), // considered alone with the real untreated history
    ];
    assert_eq!(samples.len(), expected.len());
    for ((phenotype, patch), (id, tick, qualifies)) in samples.iter().zip(expected) {
        patch.validate_contract().unwrap();
        let biology = &patch.outcome().measured_physiology.as_ref().unwrap().after;
        biology.validate_against(phenotype).unwrap();
        assert_eq!((patch.header().organism_id, biology.tick), (OrganismId(id), Tick::new(tick)));
        let architecture = serde_json::to_value(phenotype.brain_genome.cognitive_architecture()).unwrap();
        let config = SleepConsolidationConfig {
            sleep_pressure_threshold: serde_json::from_value(architecture["sleep_trigger_threshold"].clone()).unwrap(),
            ..SleepConsolidationConfig::reference()
        };
        let parameters = HomeostaticParameters::reference();
        let mut ordinary = SleepController::new(config).unwrap();
        assert!(ordinary.evaluate_homeostasis(&biology.homeostasis, parameters, biology.tick).unwrap().is_none());
        let evaluate = |owner, awake_since| {
            let mut controller = SleepController::restore(config, SleepState::awake_at(awake_since)).unwrap();
            controller.evaluate_rest_onset_v1(owner, biology, phenotype, parameters, patch).unwrap();
            controller.state().last_trigger
        };
        assert_eq!(
            evaluate(OrganismId(id), Tick::ZERO),
            qualifies.then_some(SleepTrigger::RestOnsetV1),
            "id={id} tick={tick}"
        );
        assert_eq!(evaluate(OrganismId(id + 1), Tick::ZERO), None);
        assert_eq!(evaluate(OrganismId(id), Tick::new(tick - 1)), None);
    }
}

#[test]
fn only_an_admitted_voluntary_cycle_can_use_its_own_replay_tick() {
    use alife_core::{SleepConsolidator, SleepController, SleepTrigger};

    let config = SleepConsolidationConfig::reference();
    let mut forced = SleepController::new(config).unwrap();
    forced.force_sleep(Tick::new(1), SleepTrigger::RestOnsetV1).unwrap();
    assert_eq!(forced.state().last_trigger, Some(SleepTrigger::ForcedRequest));
    assert_eq!(forced.state().phase, SleepPhase::ForcedRecoverySleep);

    let entry_tick = Tick::new(2);
    let entering = SleepState {
        phase: SleepPhase::EnteringSleep,
        entered_sleep_tick: Some(entry_tick),
        active_cycle_id: 1,
        last_trigger: Some(SleepTrigger::RestOnsetV1),
        ..SleepState::awake_at(entry_tick)
    };
    let mut controller = SleepController::restore(config, entering).unwrap();
    let replay_tick = Tick::new(entry_tick.raw() + u64::from(config.entering_duration.raw()));
    let early = Tick::new(replay_tick.raw() - 1);
    assert!(controller.advance(early).unwrap().is_none());
    assert!(SleepConsolidator::for_scheduled_work(config, controller.state(), early).is_err());
    let premature = SleepState { phase: SleepPhase::Consolidating, phase_started_tick: early, ..entering };
    assert!(SleepConsolidator::for_scheduled_work(config, premature, early).is_err());
    controller.advance(replay_tick).unwrap().unwrap();
    let state = controller.state();
    assert_eq!(state.phase, SleepPhase::Consolidating);
    assert!(SleepConsolidator::for_scheduled_work(config, state, Tick::new(replay_tick.raw() + 1)).is_err());
    let admitted = SleepConsolidator::for_scheduled_work(config, state, replay_tick).unwrap();
    let ordinary = SleepConsolidator::new(config).unwrap();
    assert_ne!(admitted, ordinary);
    // An object saved in isolation must never transfer permission to a later tick.
    let saved = serde_json::to_vec(&admitted).unwrap();
    assert_eq!(saved, serde_json::to_vec(&ordinary).unwrap());
    assert_eq!(serde_json::from_slice::<SleepConsolidator>(&saved).unwrap(), ordinary);
    let legacy = SleepState { last_trigger: Some(SleepTrigger::FatigueThreshold), ..state };
    assert_eq!(SleepConsolidator::for_scheduled_work(config, legacy, replay_tick).unwrap(), ordinary);
}

#[test]
fn rest_onset_appends_a_natural_journal_tag_without_changing_existing_v2_digests() {
    use alife_core::SleepTrigger::*;
    use alife_runtime::GpuSleepTransactionJournalEntryV2;

    // V2 field order and trigger codes 1..=7 predate RestOnsetV1. Pin the
    // actual entry digest, including the untriggered Awake source (code 0).
    let cases = [
        (FatigueThreshold, [0x7d0b649006675471, 0xd4b95221ce55aa6e, 0x22c00601056b0689, 0x8399bc871230a807]),
        (ForcedRequest, [0xf86ab9e7833fbff3, 0xcb2bb2fd6c23c5ae, 0x089034699c460bb3, 0xbe7ec1892435990d]),
        (RecoveryProtocol, [0xaa37a550b0feccdf, 0x63880979e1d3bae6, 0xed6ed47ce9ca8143, 0x8540d69b3ea625f0]),
        (SeizureHyperactivity, [0x45356893cfe9820f, 0x8d34ffc0de57c111, 0x5bdaa553b25ba0c6, 0x2486187b63d4fab7]),
        (CatatoniaEnergyHypoplasia, [0x759a7f33ee7ac27d, 0xbe0f785f2f436bc4, 0xd44566207c45a996, 0x41a197487093fcbf]),
        (ExtremeFatigue, [0x107e00ae0940b8c0, 0xedd4873aad3df1a3, 0xf3e05d294d08a1c9, 0x46fbcef833e2009c]),
        (UnsafeActiveState, [0x8ce5d5178928a225, 0x685738efc58093f6, 0x70e99d43761919ad, 0x43980a01f6699768]),
        (RestOnsetV1, [0x2790660e683b70bf, 0x77a717eaf0779c5b, 0x431f63e855c6c2b0, 0xc6f93f601ef24888]),
    ];
    let awake = SleepState::awake_at(Tick::ZERO);
    for (trigger, digest) in cases {
        let natural = matches!(trigger, FatigueThreshold | RestOnsetV1);
        let target = SleepState {
            phase: if natural { SleepPhase::EnteringSleep } else { SleepPhase::ForcedRecoverySleep },
            phase_started_tick: Tick::new(1),
            entered_sleep_tick: Some(Tick::new(1)),
            active_cycle_id: 1,
            last_trigger: Some(trigger),
            ..awake
        };
        let edge = |state| GpuSleepTransactionJournalEntryV2::try_new(OrganismId(1), Tick::new(2), awake, state);
        let entry = edge(target).unwrap();
        assert_eq!(entry.entry_digest, digest, "{trigger:?}");
        let decoded: GpuSleepTransactionJournalEntryV2 =
            serde_json::from_slice(&serde_json::to_vec(&entry).unwrap()).unwrap();
        decoded.validate().unwrap();
        assert_eq!(entry, decoded);
        let other = if natural { SleepPhase::ForcedRecoverySleep } else { SleepPhase::EnteringSleep };
        assert!(edge(SleepState { phase: other, ..target }).is_err());
    }
}

struct RecordingConsolidationDriver {
    intents: Vec<ConsolidationIntent>,
    fail_first: bool,
    expected_organism_id: OrganismId,
    has_phase_data: bool,
    phase_data_queries: u32,
    bounded_calls: u32,
    persisted_replay_event_count: Option<u32>,
}

struct StructuralBeforePendingDriver {
    calls: Vec<&'static str>,
    replay_digest: [u64; 4],
}

impl StructuralBeforePendingDriver {
    fn new() -> Self {
        Self { calls: Vec::new(), replay_digest: [1, 2, 3, 4] }
    }

    fn skipped_receipt(tick: Tick) -> SleepWorkReceipt {
        let mut receipt = SleepWorkReceipt {
            schema_version: SLEEP_CONSOLIDATION_SCHEMA_VERSION,
            tick,
            status: SleepWorkStatus::SkippedLowPressure,
            fatigue: NormalizedScalar::new(0.0).unwrap(),
            sleep_pressure: NormalizedScalar::new(0.0).unwrap(),
            replay_digest: [0; 4],
            replay_event_count: 0,
            replay_eligibility_sample_count: 0,
            promoted_memory_ids: Vec::new(),
            predictor_update_count: 0,
            concept: None,
            work_units: 0,
            canonical_digest: [0; 4],
        };
        receipt.canonical_digest = receipt.recompute_canonical_digest().unwrap();
        receipt.validate_contract().unwrap();
        receipt
    }
}

impl GpuSleepConsolidationDriver for StructuralBeforePendingDriver {
    fn progress(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
        intent: Option<ConsolidationIntent>,
    ) -> Result<Option<ConsolidationDriverEvent>, ScaffoldContractError> {
        let Some(intent) = intent else {
            return Ok(None);
        };
        self.calls.push("ReplayAssetPersisted");
        Ok(Some(ConsolidationDriverEvent::ReplayAssetPersisted {
            intent,
            replay_digest: self.replay_digest,
            replay_event_count: 1,
            replay_eligibility_sample_count: 1,
        }))
    }

    fn run_bounded_sleep_transaction(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
        _homeostasis: &HomeostaticSnapshot,
        tick: Tick,
        due_work: SleepWorkDue,
    ) -> Result<Option<SleepWorkReceipt>, ScaffoldContractError> {
        assert!(due_work.contains(SleepWorkDue::STRUCTURAL_GROWTH_PRUNING));
        self.calls.push("bounded-structural-work");
        self.replay_digest = [11, 12, 13, 14];
        Ok(Some(Self::skipped_receipt(tick)))
    }
}

impl Default for RecordingConsolidationDriver {
    fn default() -> Self {
        Self::with_phase_data(OrganismId(1), true)
    }
}

impl RecordingConsolidationDriver {
    fn with_phase_data(expected_organism_id: OrganismId, has_phase_data: bool) -> Self {
        Self {
            intents: Vec::new(),
            fail_first: false,
            expected_organism_id,
            has_phase_data,
            phase_data_queries: 0,
            bounded_calls: 0,
            persisted_replay_event_count: None,
        }
    }

    fn intents(&self) -> &[ConsolidationIntent] {
        &self.intents
    }
}

impl GpuSleepConsolidationDriver for RecordingConsolidationDriver {
    fn progress(
        &mut self,
        organism_id: alife_core::OrganismId,
        state: alife_core::SleepState,
        intent: Option<ConsolidationIntent>,
    ) -> Result<Option<ConsolidationDriverEvent>, alife_core::ScaffoldContractError> {
        assert_eq!(organism_id, self.expected_organism_id);
        if let Some(intent) = intent {
            self.intents.push(intent);
            if self.fail_first && self.intents.len() == 1 {
                return Err(ScaffoldContractError::NeuralBackendUnavailable);
            }
            let replay_event_count = u32::from(self.has_phase_data);
            self.persisted_replay_event_count = Some(replay_event_count);
            return Ok(Some(ConsolidationDriverEvent::ReplayAssetPersisted {
                intent,
                replay_digest: [11, 12, 13, 14],
                replay_event_count,
                replay_eligibility_sample_count: replay_event_count,
            }));
        }
        let event = match state.consolidation {
            alife_core::ConsolidationState::Pending {
                intent,
                replay_digest,
                replay_event_count,
                replay_eligibility_sample_count,
            } => {
                let mut request = GpuConsolidationRequest {
                    schema_version: GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
                    request_flags: 0,
                    cycle_id: intent.cycle_id,
                    phenotype_hash: PhenotypeHash([21, 22, 23, 24]),
                    input_generation: 1,
                    expected_output_generation: 2,
                    input_digest: [31, 32, 33, 34],
                    replay_digest,
                    max_replay_events: replay_event_count.max(1),
                    max_replay_eligibility_samples: replay_eligibility_sample_count.max(1),
                    request_digest: [0; 4],
                };
                request.request_digest = request.recompute_request_digest()?;
                ConsolidationDriverEvent::Prepared { request }
            }
            alife_core::ConsolidationState::Prepared { request } => {
                ConsolidationDriverEvent::Submitted { request, job_id: ConsolidationJobId::try_from_raw(1)? }
            }
            alife_core::ConsolidationState::Submitted { request, job_id } => {
                let mut staged = ConsolidationStagedOutput {
                    job_id,
                    output_generation: request.expected_output_generation,
                    output_weight_bank: 1,
                    output_digest: [41, 42, 43, 44],
                    eligibility_reset_generation: 2,
                    output_eligibility_bank: 0,
                    eligibility_output_digest: [51, 52, 53, 54],
                    replay_journal_generation: 2,
                    replay_journal_cursor: 0,
                    replay_journal_event_count: 0,
                    replay_journal_output_digest: [61, 62, 63, 64],
                    staging_digest: [0; 4],
                    promoted_fast_l1_bits: 0.25_f32.to_bits(),
                    replay_induced_fast_l1_bits: 0.125_f32.to_bits(),
                };
                staged.staging_digest = staged.recompute_staging_digest(&request, 1, 1)?;
                ConsolidationDriverEvent::Completed { request, staged }
            }
            alife_core::ConsolidationState::Completed { request, staged } => ConsolidationDriverEvent::Committed {
                cycle_id: request.cycle_id,
                output_generation: staged.output_generation,
                output_digest: staged.output_digest,
            },
            _ => return Ok(None),
        };
        Ok(Some(event))
    }

    fn run_bounded_sleep_transaction(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
        _homeostasis: &HomeostaticSnapshot,
        _tick: Tick,
        _due_work: SleepWorkDue,
    ) -> Result<Option<SleepWorkReceipt>, ScaffoldContractError> {
        self.bounded_calls += 1;
        Ok(None)
    }

    fn has_bounded_sleep_phase_data(
        &mut self,
        _organism_id: OrganismId,
        _state: SleepState,
    ) -> Result<bool, ScaffoldContractError> {
        self.phase_data_queries += 1;
        Ok(self.has_phase_data)
    }
}

fn fatigued_homeostasis(tick: Tick) -> HomeostaticSnapshot {
    let mut drives = alife_core::DriveSnapshot::baseline();
    drives.fatigue = 0.99;
    let mut hormones = alife_core::EndocrineSnapshot::baseline();
    hormones.sleep_pressure = 0.99;
    HomeostaticSnapshot::new(tick, drives, hormones).unwrap()
}

fn newborn_record(organism_id: u64) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xE11_0000 + organism_id,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    WorldOrganismRecord::newborn(
        OrganismId(organism_id),
        WorldEntityId(100 + organism_id),
        genome,
        phenotype,
        Tick::ZERO,
    )
    .unwrap()
}

fn awake_record_with_energy(organism_id: u64, energy: f32) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xE12_0000 + organism_id,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let adult_tick = Tick::new(u64::from(phenotype.development.maturation_duration_ticks));
    let mut biochemistry = BiochemistryState::new_with_age(&phenotype, adult_tick, adult_tick).unwrap();
    biochemistry.body.set_energy(energy).unwrap();
    WorldOrganismRecord::new(
        OrganismId(organism_id),
        WorldEntityId(200 + organism_id),
        genome,
        phenotype,
        biochemistry,
        Tick::ZERO,
    )
    .unwrap()
}

#[test]
fn hungry_creature_wakes_after_recovery_and_stays_available_to_feed() {
    let mut organism = awake_record_with_energy(14, 0.1);
    let start = organism.authoritative_sleep_input().unwrap().biological_tick.raw();
    let config = SleepConsolidationConfig {
        forced_recovery_min_duration: alife_core::DurationTicks::new(1),
        waking_duration: alife_core::DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    };
    let mut scheduler = GpuSleepScheduler::new(config).unwrap();
    let mut driver = RecordingConsolidationDriver::with_phase_data(OrganismId(14), false);
    scheduler.force_recovery_sleep(Tick::new(start)).unwrap();
    let mut awake_ticks = 0;
    let mut first_awake_run = 0;
    let mut woke = false;
    // Keep the window within the starving creature's waking ATP budget (10+
    // genuine awake ticks with `body.sleeping == false`) before unfed
    // catatonia hypoplasia legitimately forces a second recovery cycle.
    for raw in start + 1..=start + 15 {
        let event = scheduler
            .scheduled_tick_with_organism(
                &mut organism,
                HomeostaticParameters::reference(),
                Tick::new(raw),
                &mut driver,
                false,
            )
            .unwrap();
        assert!(organism.authoritative_sleep_input().unwrap().energy < 0.20);
        if event.phase == SleepPhase::Awake {
            woke = true;
            awake_ticks += 1;
            first_awake_run += 1;
            if awake_ticks >= 2 {
                assert!(
                    !organism.authoritative_sleep_input().unwrap().body_sleeping,
                    "waking to Awake must clear body.sleeping on subsequent awake ticks"
                );
            }
        } else {
            assert!(!woke, "hunger must not immediately force sleep again (woke for {first_awake_run} ticks)");
        }
    }
    assert!(awake_ticks >= 8, "completed recovery must let a hungry creature wake and feed");
    assert_eq!(driver.intents().len(), 1);
}

#[test]
fn bounded_structural_work_precedes_first_pending_replay_identity() {
    let config = SleepConsolidationConfig {
        entering_duration: alife_core::DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    };
    let mut scheduler = GpuSleepScheduler::new(config).unwrap();
    let mut organism = newborn_record(13);
    let mut driver = StructuralBeforePendingDriver::new();
    scheduler.force_recovery_sleep(Tick::ZERO).unwrap();

    let mut event = None;
    for raw_tick in 1..=64 {
        let next = scheduler
            .scheduled_tick_with_organism(
                &mut organism,
                HomeostaticParameters::reference(),
                Tick::new(raw_tick),
                &mut driver,
                false,
            )
            .unwrap();
        event = Some(next);
        if !driver.calls.is_empty() {
            break;
        }
    }
    let event = event.unwrap();

    assert_eq!(driver.calls, vec!["bounded-structural-work", "ReplayAssetPersisted"]);
    assert!(event.phase_receipt.due_work.contains(SleepWorkDue::STRUCTURAL_GROWTH_PRUNING));
    assert!(matches!(
        scheduler.state().consolidation,
        alife_core::ConsolidationState::Pending { replay_digest: [11, 12, 13, 14], .. }
    ));
}

#[test]
fn sleep_holds_motor_actions_and_completes_with_or_without_an_initial_driver_failure() {
    let config = SleepConsolidationConfig {
        fatigue_threshold: NormalizedScalar::new(0.8).unwrap(),
        sleep_pressure_threshold: NormalizedScalar::new(0.8).unwrap(),
        entering_duration: alife_core::DurationTicks::new(1),
        waking_duration: alife_core::DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    };
    for fail_first in [false, true] {
        let mut scheduler = GpuSleepScheduler::new(config).unwrap();
        let mut driver = RecordingConsolidationDriver { fail_first, ..Default::default() };
        let mut events = Vec::new();
        let first = if fail_first { 0 } else { 1 };
        for raw_tick in first..=64 {
            let tick = Tick::new(raw_tick);
            let result = scheduler.scheduled_tick(
                OrganismId(1),
                &fatigued_homeostasis(tick),
                HomeostaticParameters::reference(),
                tick,
                &mut driver,
            );
            if fail_first && raw_tick == 1 {
                assert_eq!(result, Err(ScaffoldContractError::NeuralBackendUnavailable));
                assert_eq!(scheduler.state().phase, SleepPhase::Consolidating);
                assert_eq!(scheduler.state().consolidation, alife_core::ConsolidationState::None);
                continue;
            }
            let event = result.unwrap();
            if fail_first && raw_tick == 2 {
                assert_eq!(driver.intents.len(), 2);
                assert!(matches!(scheduler.state().consolidation, alife_core::ConsolidationState::Pending { .. }));
            }
            let completed = event.phase == SleepPhase::Awake && event.cycle_id > 0;
            events.push(event);
            if completed {
                break;
            }
        }
        assert!(events.iter().any(|event| event.phase == SleepPhase::EnteringSleep));
        assert_eq!(driver.intents.len(), 1 + usize::from(fail_first));
        let consolidating = events.iter().find(|event| event.phase == SleepPhase::Consolidating).unwrap();
        assert!(driver.intents.iter().all(|intent| intent.cycle_id == consolidating.cycle_id));
        assert_eq!(events.last().unwrap().phase, SleepPhase::Awake);
        assert!(events.iter().filter(|event| event.phase != SleepPhase::Awake).all(|event| !event.motor_eligible));
    }
}
