//! Automatic sleep scheduling and recovery with a deterministic consolidation driver.
use alife_core::*;
use alife_runtime::{GpuSleepConsolidationDriver, GpuSleepScheduler};
use alife_world::WorldOrganismRecord;

struct RecordingConsolidationDriver {
    intents: Vec<ConsolidationIntent>,
    fail_first: bool,
    expected_organism_id: OrganismId,
    has_phase_data: bool,
}

impl RecordingConsolidationDriver {
    fn new(expected_organism_id: OrganismId, has_phase_data: bool, fail_first: bool) -> Self {
        Self { intents: Vec::new(), fail_first, expected_organism_id, has_phase_data }
    }
}

impl GpuSleepConsolidationDriver for RecordingConsolidationDriver {
    fn progress(
        &mut self,
        organism_id: OrganismId,
        state: SleepState,
        intent: Option<ConsolidationIntent>,
    ) -> Result<Option<ConsolidationDriverEvent>, ContractError> {
        use ConsolidationDriverEvent as Ev;
        use ConsolidationState as Cs;
        assert_eq!(organism_id, self.expected_organism_id);
        if let Some(intent) = intent {
            self.intents.push(intent);
            if self.fail_first && self.intents.len() == 1 {
                return Err(ContractError::NeuralBackendUnavailable);
            }
            let n = u32::from(self.has_phase_data);
            return Ok(Some(Ev::ReplayAssetPersisted {
                intent,
                replay_digest: [11, 12, 13, 14],
                replay_event_count: n,
                replay_eligibility_sample_count: n,
            }));
        }
        let event = match state.consolidation {
            Cs::Pending { intent, replay_digest, replay_event_count, replay_eligibility_sample_count } => {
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
                Ev::Prepared { request }
            }
            Cs::Prepared { request } => Ev::Submitted { request, job_id: ConsolidationJobId::try_from_raw(1)? },
            Cs::Submitted { request, job_id } => {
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
                Ev::Completed { request, staged }
            }
            Cs::Completed { request, staged } => Ev::Committed {
                cycle_id: request.cycle_id,
                output_generation: staged.output_generation,
                output_digest: staged.output_digest,
            },
            _ => return Ok(None),
        };
        Ok(Some(event))
    }

    fn has_bounded_sleep_phase_data(&mut self, _: OrganismId, _: SleepState) -> Result<bool, ContractError> {
        Ok(self.has_phase_data)
    }
}

fn fatigued_homeostasis(tick: Tick) -> HomeostaticSnapshot {
    let drives = DriveSnapshot { fatigue: 0.99, ..DriveSnapshot::baseline() };
    let hormones = EndocrineSnapshot { sleep_pressure: 0.99, ..EndocrineSnapshot::baseline() };
    HomeostaticSnapshot::new(tick, drives, hormones).unwrap()
}

fn awake_record_with_energy(id: u64, energy: f32) -> WorldOrganismRecord {
    let (genome, phenotype) = super::founder_genome_and_phenotype(0xE12_0000 + id);
    let adult = Tick::new(u64::from(phenotype.development.maturation_duration_ticks));
    let mut bio = BiochemistryState::new_with_age(&phenotype, adult, adult).unwrap();
    bio.body.set_energy(energy).unwrap();
    WorldOrganismRecord::new(OrganismId(id), WorldEntityId(200 + id), genome, phenotype, bio, Tick::ZERO).unwrap()
}

#[test]
fn hungry_creature_wakes_after_recovery_and_stays_available_to_feed() {
    let mut organism = awake_record_with_energy(14, 0.1);
    let start = organism.authoritative_sleep_input().unwrap().biological_tick.raw();
    let config = SleepConsolidationConfig {
        forced_recovery_min_duration: DurationTicks::new(1),
        waking_duration: DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    };
    let mut scheduler = GpuSleepScheduler::new(config).unwrap();
    let mut driver = RecordingConsolidationDriver::new(OrganismId(14), false, false);
    scheduler.force_recovery_sleep(Tick::new(start)).unwrap();
    let (mut awake_ticks, mut woke) = (0, false);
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
        let input = organism.authoritative_sleep_input().unwrap();
        assert!(input.energy < 0.20);
        if event.phase == SleepPhase::Awake {
            woke = true;
            awake_ticks += 1;
            if awake_ticks >= 2 {
                assert!(!input.body_sleeping, "waking to Awake must clear body.sleeping on subsequent awake ticks");
            }
        } else {
            assert!(!woke, "hunger must not immediately force sleep again (woke for {awake_ticks} ticks)");
        }
    }
    assert!(awake_ticks >= 8, "completed recovery must let a hungry creature wake and feed");
    assert_eq!(driver.intents.len(), 1);
}

#[test]
fn sleep_holds_motor_actions_and_completes_with_or_without_an_initial_driver_failure() {
    let config = SleepConsolidationConfig {
        fatigue_threshold: NormalizedScalar::new(0.8).unwrap(),
        sleep_pressure_threshold: NormalizedScalar::new(0.8).unwrap(),
        entering_duration: DurationTicks::new(1),
        waking_duration: DurationTicks::new(1),
        ..SleepConsolidationConfig::reference()
    };
    for fail_first in [false, true] {
        let mut scheduler = GpuSleepScheduler::new(config).unwrap();
        let mut driver = RecordingConsolidationDriver::new(OrganismId(1), true, fail_first);
        let mut events = Vec::new();
        for raw_tick in u64::from(!fail_first)..=64 {
            let tick = Tick::new(raw_tick);
            let result = scheduler.scheduled_tick(
                OrganismId(1),
                &fatigued_homeostasis(tick),
                HomeostaticParameters::reference(),
                tick,
                &mut driver,
            );
            if fail_first && raw_tick == 1 {
                assert_eq!(result, Err(ContractError::NeuralBackendUnavailable));
                assert_eq!(scheduler.state().phase, SleepPhase::Consolidating);
                assert_eq!(scheduler.state().consolidation, ConsolidationState::None);
                continue;
            }
            let event = result.unwrap();
            if fail_first && raw_tick == 2 {
                assert_eq!(driver.intents.len(), 2);
                assert!(matches!(scheduler.state().consolidation, ConsolidationState::Pending { .. }));
            }
            let completed = event.phase == SleepPhase::Awake && event.cycle_id > 0;
            events.push(event);
            if completed {
                break;
            }
        }
        assert!(events.iter().any(|e| e.phase == SleepPhase::EnteringSleep));
        assert_eq!(driver.intents.len(), 1 + usize::from(fail_first));
        let consolidating = events.iter().find(|e| e.phase == SleepPhase::Consolidating).unwrap();
        assert!(driver.intents.iter().all(|i| i.cycle_id == consolidating.cycle_id));
        assert_eq!(events.last().unwrap().phase, SleepPhase::Awake);
        assert!(events.iter().filter(|e| e.phase != SleepPhase::Awake).all(|e| !e.motor_eligible));
    }
}
