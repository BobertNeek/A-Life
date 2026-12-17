//! Bounded journals must pause before a cognitive tick, then resume after drain.
use super::*;
use std::time::Duration;

fn two_edge_population(population: usize) -> Vec<GpuSleepTransactionJournalEntryV2> {
    let source = SleepState {
        schema_version: alife_core::SLEEP_CONSOLIDATION_SCHEMA_VERSION,
        phase: SleepPhase::ForcedRecoverySleep,
        phase_started_tick: Tick::new(1),
        entered_sleep_tick: Some(Tick::new(1)),
        cycles_completed: 0,
        last_trigger: Some(alife_core::SleepTrigger::RecoveryProtocol),
        active_cycle_id: 1,
        last_consolidated_cycle_id: 0,
        consolidation: ConsolidationState::None,
    };
    let intermediate = SleepState { phase: SleepPhase::Consolidating, phase_started_tick: Tick::new(2), ..source };
    let target = SleepState {
        consolidation: ConsolidationState::Pending {
            intent: ConsolidationIntent { cycle_id: 1 },
            replay_digest: [9; 4],
            replay_event_count: 1,
            replay_eligibility_sample_count: 0,
        },
        ..intermediate
    };
    let mut entries = Vec::with_capacity(population * 2);
    for raw in 1..=population as u64 {
        entries.push(
            GpuSleepTransactionJournalEntryV2::try_new_with_ordinal(
                OrganismId(raw),
                Tick::new(2),
                0,
                source,
                intermediate,
            )
            .unwrap(),
        );
        entries.push(
            GpuSleepTransactionJournalEntryV2::try_new_with_ordinal(
                OrganismId(raw),
                Tick::new(2),
                1,
                intermediate,
                target,
            )
            .unwrap(),
        );
    }
    entries
}

#[test]
fn durable_journal_accepts_4096_entries_and_rejects_one_more() {
    let entries = two_edge_population(2048);
    let mut oversized = entries.clone();
    oversized.push(
        GpuSleepTransactionJournalEntryV2::try_new(
            OrganismId(2049),
            entries[0].transition_tick,
            entries[0].source,
            entries[0].target,
        )
        .unwrap(),
    );
    let digest = "fnv1a64:0123456789abcdef".to_string();
    GpuSleepTransactionJournalV2::try_new(digest.clone(), Tick::new(0), entries).unwrap();
    assert!(GpuSleepTransactionJournalV2::try_new(digest, Tick::new(0), oversized).is_err());
}

struct WorkerHold(Option<SyncSender<()>>);
impl Drop for WorkerHold {
    fn drop(&mut self) {
        self.0.take();
    }
}

#[derive(Debug, PartialEq)]
struct BudgetSnapshot {
    host: sleep_atomicity_tests::HostSleepSnapshot,
    gpu_activity: Vec<(u64, String)>,
    readbacks: String,
    captures: String,
    available: bool,
}

impl BudgetSnapshot {
    fn capture(runtime: &GpuLiveBrainRuntime) -> Self {
        Self {
            host: sleep_atomicity_tests::HostSleepSnapshot::capture(runtime),
            gpu_activity: runtime
                .handles
                .keys()
                .map(|raw| (*raw, format!("{:?}", runtime.evidence_activity_snapshot(OrganismId(*raw)).unwrap())))
                .collect(),
            readbacks: format!("{:?}", runtime.backend.mutable_slot_readback_metrics()),
            captures: format!("{:?}", runtime.backend.backend().exact_population_capture_metrics()),
            available: runtime.backend.ensure_neural_actions_available().is_ok(),
        }
    }
}

fn drain(runtime: &mut GpuLiveBrainRuntime) -> Result<(), GameAppShellError> {
    let deadline = Instant::now() + Duration::from_secs(90);
    while !runtime.persistence_idle_for_shutdown() {
        if Instant::now() >= deadline {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: format!("journal test drain timed out: {}", runtime.persistence_shutdown_diagnostics()),
            });
        }
        runtime.poll_persistence_for_shutdown()?;
        thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

#[test]
fn scaled_exact_journal_backpressure_preserves_state_then_real_drain_allows_progress() {
    let mut runtime = sleep_atomicity_tests::recovery_fixture("capacity-exact");
    // Reserve exactly one overlapping tick plus one finalization tick,
    // regardless of the minimum population chosen by the new-game fixture.
    runtime.sleep_journal_capacity_override = Some(2 * sleep_journal_tick_reserve(runtime.handles.len()).unwrap());
    assert!(runtime.next_checkpoint_worker_start_gate.is_none());
    let (sender, receiver) = mpsc::sync_channel(1);
    runtime.next_checkpoint_worker_start_gate = Some(receiver);
    let mut hold = WorkerHold(Some(sender));
    runtime.request_exact_population_checkpoint().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !matches!(runtime.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Worker { .. }) {
        assert!(Instant::now() < deadline, "exact worker was not admitted");
        runtime.poll_exact_population_checkpoint().unwrap();
        thread::sleep(Duration::from_millis(1));
    }
    assert!(runtime.next_checkpoint_worker_start_gate.is_none());
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    assert!(matches!(runtime.tick_outcome().unwrap(), GpuLiveTickOutcome::Progressed(_)));
    assert_eq!(runtime.pending_exact_sleep_journal_entries.len(), 1);
    let before = BudgetSnapshot::capture(&runtime);
    let tick_before = runtime.world.tick();
    let outcome = runtime.tick_outcome();
    let after = BudgetSnapshot::capture(&runtime);
    hold.0.take();
    let drained = drain(&mut runtime);
    assert!(matches!(
        outcome,
        Ok(GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending))
    ));
    assert_eq!(after, before);
    drained.unwrap();
    runtime.backend.ensure_neural_actions_available().unwrap();
    assert!(matches!(runtime.tick_outcome().unwrap(), GpuLiveTickOutcome::Progressed(_)));
    assert!(runtime.world.tick() > tick_before);
}
