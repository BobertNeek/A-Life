//! Bounded journals must pause before a cognitive tick, then resume after drain.
use super::*;
use std::time::Duration;

fn two_edge_population(population: usize) -> Vec<GpuSleepTransactionJournalEntryV2> {
    let mut entries = Vec::with_capacity(population * 2);
    for raw in 1..=population as u64 {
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
        let intermediate = SleepState {
            phase: SleepPhase::Consolidating,
            phase_started_tick: Tick::new(2),
            ..source
        };
        let target = SleepState {
            consolidation: ConsolidationState::Pending {
                intent: ConsolidationIntent { cycle_id: 1 },
                replay_digest: [9; 4],
                replay_event_count: 1,
                replay_eligibility_sample_count: 0,
            },
            ..intermediate
        };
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
    GpuSleepTransactionJournalV2::try_new(
        "fnv1a64:0123456789abcdef".to_string(),
        Tick::new(0),
        entries,
    )
    .unwrap();
    assert!(GpuSleepTransactionJournalV2::try_new(
        "fnv1a64:0123456789abcdef".to_string(),
        Tick::new(0),
        oversized,
    )
    .is_err());
}

#[test]
fn pending_journal_rejects_duplicate_and_disconnected_edges_atomically() {
    let entries = two_edge_population(1);
    let mut pending = vec![entries[0].clone()];
    let before = pending.clone();
    assert!(
        append_bounded_sleep_journal_entries(&mut pending, vec![entries[0].clone()], 64).is_err()
    );
    assert_eq!(pending, before);

    let source = SleepState::awake_at(Tick::new(3));
    let target = SleepState {
        phase: SleepPhase::ForcedRecoverySleep,
        phase_started_tick: Tick::new(4),
        entered_sleep_tick: Some(Tick::new(4)),
        last_trigger: Some(alife_core::SleepTrigger::RecoveryProtocol),
        active_cycle_id: 1,
        ..source
    };
    let disconnected =
        GpuSleepTransactionJournalEntryV2::try_new(OrganismId(1), Tick::new(4), source, target)
            .unwrap();
    assert!(append_bounded_sleep_journal_entries(&mut pending, vec![disconnected], 64).is_err());
    assert_eq!(pending, before);
}

struct WorkerHold(Option<SyncSender<()>>);

impl WorkerHold {
    fn release(&mut self) {
        self.0.take();
    }
}

impl Drop for WorkerHold {
    fn drop(&mut self) {
        self.release();
    }
}

fn hold_next_worker(runtime: &mut GpuLiveBrainRuntime) -> WorkerHold {
    assert!(runtime.next_checkpoint_worker_start_gate.is_none());
    let (sender, receiver) = mpsc::sync_channel(1);
    runtime.next_checkpoint_worker_start_gate = Some(receiver);
    WorkerHold(Some(sender))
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
                .map(|raw| {
                    (
                        *raw,
                        format!(
                            "{:?}",
                            runtime
                                .evidence_activity_snapshot(OrganismId(*raw))
                                .unwrap()
                        ),
                    )
                })
                .collect(),
            readbacks: format!("{:?}", runtime.backend.mutable_slot_readback_metrics()),
            captures: format!(
                "{:?}",
                runtime.backend.backend().exact_population_capture_metrics()
            ),
            available: runtime.backend.ensure_neural_actions_available().is_ok(),
        }
    }
}

fn drain(runtime: &mut GpuLiveBrainRuntime) -> Result<(), GameAppShellError> {
    let deadline = Instant::now() + Duration::from_secs(90);
    while !runtime.persistence_idle_for_shutdown() {
        if Instant::now() >= deadline {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "journal test drain timed out: {}",
                    runtime.persistence_shutdown_diagnostics()
                ),
            });
        }
        runtime.poll_persistence_for_shutdown()?;
        thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

fn assert_pause_then_drain_and_retry(
    runtime: &mut GpuLiveBrainRuntime,
    hold: &mut WorkerHold,
    kind: &str,
) {
    let before = BudgetSnapshot::capture(runtime);
    let tick_before = runtime.world.tick();
    let outcome = runtime.tick_outcome();
    let after = BudgetSnapshot::capture(runtime);
    println!("SCALED_JOURNAL_CAPACITY kind={kind} population={} capacity=16 reserve=8 tick_before={} tick_after={}",
        runtime.handles.len(), tick_before.raw(), runtime.world.tick().raw());
    // Release before assertions and perform the real publication cleanup even on RED.
    hold.release();
    let drained = drain(runtime);
    assert!(
        matches!(
            outcome,
            Ok(GpuLiveTickOutcome::NoProgress(
                GpuLiveNoProgressReason::CheckpointPublicationPending
            ))
        ),
        "capacity pressure must pause before cognitive mutation"
    );
    assert_eq!(after, before);
    drained.unwrap();
    runtime.backend.ensure_neural_actions_available().unwrap();
    assert!(matches!(
        runtime.tick_outcome().unwrap(),
        GpuLiveTickOutcome::Progressed(_)
    ));
    assert!(runtime.world.tick() > tick_before);
}

#[test]
fn scaled_exact_journal_backpressure_preserves_state_then_real_drain_allows_progress() {
    let mut runtime = recovery_sleep_tests::fixture("capacity-exact");
    runtime.sleep_journal_capacity_override = Some(16);
    let mut hold = hold_next_worker(&mut runtime);
    runtime.request_exact_population_checkpoint().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !matches!(
        runtime.exact_checkpoint_work,
        ExactPopulationCheckpointRuntimeWorkV1::Worker { .. }
    ) {
        assert!(Instant::now() < deadline, "exact worker was not admitted");
        runtime.poll_exact_population_checkpoint().unwrap();
        thread::sleep(Duration::from_millis(1));
    }
    assert!(runtime.next_checkpoint_worker_start_gate.is_none());
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    assert!(matches!(
        runtime.tick_outcome().unwrap(),
        GpuLiveTickOutcome::Progressed(_)
    ));
    assert_eq!(runtime.pending_exact_sleep_journal_entries.len(), 1);
    // Four founders reserve eight entries. Eight more remain for finalization,
    // so the existing one entry prevents another ordinary overlapping tick.
    assert_pause_then_drain_and_retry(&mut runtime, &mut hold, "exact");
}

fn assert_durable_journal_count(runtime: &GpuLiveBrainRuntime, expected: usize) {
    let durability = runtime.checkpoint_durability.as_ref().unwrap();
    let journal = durability
        .durable_manifest
        .load_sleep_transaction_journal(&durability.published)
        .unwrap();
    assert_eq!(journal.entries.len(), expected);
    assert_eq!(durability.sleep_journal_entry_count, journal.entries.len());
}

#[test]
fn preflight_rollover_preserves_cognition_and_refreshes_cached_count() {
    let mut runtime = recovery_sleep_tests::fixture("capacity-durable-cache");
    assert_durable_journal_count(&runtime, 0);
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    runtime.tick_outcome().unwrap();
    runtime.flush_sleep_journal_publication_blocking().unwrap();
    assert_durable_journal_count(&runtime, 1);

    let checkpoint_tick = runtime.world.tick();
    assert!(!runtime.exact_checkpoint_coordinator.is_active());
    // Scale only the admission budget. The actual journal and cached count
    // come from the real publication above; the storage limit remains 4096.
    runtime.sleep_journal_durable_capacity_override = Some(8);
    let before = BudgetSnapshot::capture(&runtime);
    assert!(matches!(
        runtime.tick_outcome().unwrap(),
        GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending)
    ));
    let after = BudgetSnapshot::capture(&runtime);
    before.host.assert_cognition_matches(&after.host);
    assert_eq!(before.gpu_activity, after.gpu_activity);
    assert_eq!(before.available, after.available);
    assert_eq!(runtime.world.tick(), checkpoint_tick);
    assert!(matches!(
        runtime.exact_checkpoint_work,
        ExactPopulationCheckpointRuntimeWorkV1::Capture { .. }
    ));
    assert_eq!(
        runtime
            .exact_checkpoint_coordinator
            .active_identity()
            .unwrap()
            .checkpoint_tick,
        checkpoint_tick
    );
    drain(&mut runtime).unwrap();
    assert_eq!(runtime.world.tick(), checkpoint_tick);
    assert_durable_journal_count(&runtime, 0);

    runtime.request_recovery_sleep(OrganismId(2)).unwrap();
    runtime.tick_outcome().unwrap();
    runtime.flush_sleep_journal_publication_blocking().unwrap();
    assert!(runtime.world.tick() > checkpoint_tick);
    assert_durable_journal_count(&runtime, 1);
    runtime.backend.ensure_neural_actions_available().unwrap();
    println!("JOURNAL_CAPACITY_ROLLOVER durable_limit=8 real_publication=1 preflight_rollover=0 new_publication=1 checkpoint_tick={} retry_tick={}", checkpoint_tick.raw(), runtime.world.tick().raw());
}
