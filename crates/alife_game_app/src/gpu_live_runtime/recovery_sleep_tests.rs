//! Recovery requests must retain the transition across durable checkpoint boundaries.
use super::*;

pub(super) fn fixture(label: &str) -> GpuLiveBrainRuntime {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../target/founder-training-evidence/recovery-journal-{}-{label}",
        std::process::id()
    ));
    assert!(!root.exists(), "preserve regression evidence");
    std::fs::create_dir_all(root.join("assets")).unwrap();
    let mut config =
        alife_world::RuntimeConfig::deterministic_default(31_117, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    let mut runtime =
        crate::create_canonical_new_game_runtime(crate::CanonicalNewGameLaunchRequest {
            world_seed: 31_117,
            population: alife_world::PHASE3_MIN_POPULATION,
            disable_age_death: false,
            save_path: root.join("save.json"),
            asset_root: root.join("assets"),
            config,
            assets: alife_world::AssetManifest::empty(),
        })
        .unwrap()
        .runtime;
    println!(
        "RECOVERY_GPU_ADAPTER={} BACKEND=vulkan EVIDENCE={}",
        runtime.authority_telemetry().adapter,
        root.display()
    );
    runtime.tick().unwrap();
    assert_eq!(runtime.world.tick(), Tick::new(1));
    assert!(!runtime.last_learning_receipts().is_empty());
    assert_eq!(
        runtime.residents[&1].sleep_scheduler.state().phase,
        SleepPhase::Awake
    );
    runtime
}

fn read_journal(runtime: &GpuLiveBrainRuntime) -> GpuSleepTransactionJournalV2 {
    let durability = runtime.checkpoint_durability.as_ref().unwrap();
    durability
        .durable_manifest
        .load_sleep_transaction_journal(&durability.published)
        .unwrap()
}

fn drain(runtime: &mut GpuLiveBrainRuntime) {
    let deadline = Instant::now() + std::time::Duration::from_secs(30);
    while !runtime.persistence_idle_for_shutdown() {
        assert!(
            Instant::now() < deadline,
            "{}",
            runtime.persistence_shutdown_diagnostics()
        );
        runtime.poll_persistence_for_shutdown().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn recovery_after_exact_capture_preserves_the_frozen_awake_source() {
    let mut runtime = fixture("capture-before");
    runtime.request_exact_population_checkpoint().unwrap();
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    assert_eq!(
        runtime.pending_recovery_sleep_edges[&1].source.phase,
        SleepPhase::Awake
    );
    assert!(matches!(
        runtime.exact_checkpoint_work,
        ExactPopulationCheckpointRuntimeWorkV1::Capture { .. }
    ));
    let edge = runtime.pending_recovery_sleep_edges[&1];
    let entry = GpuSleepTransactionJournalEntryV2::try_new(
        OrganismId(1),
        Tick::new(2),
        edge.source,
        edge.target,
    )
    .unwrap();
    assert!(runtime
        .queue_exact_checkpoint_journal_entries(vec![entry.clone(), entry])
        .is_err());
    assert!(runtime.pending_exact_sleep_journal_entries.is_empty());
    assert!(runtime.pending_recovery_sleep_edges.contains_key(&1));
    // Each tick polls only one work-state arm, so this capture cannot finish
    // before both ticks. No worker timing assumption or artificial pause is needed.
    for _ in 0..2 {
        assert!(runtime.exact_checkpoint_coordinator.is_active());
        assert!(matches!(
            runtime.tick_outcome().unwrap(),
            GpuLiveTickOutcome::Progressed(_)
        ));
        assert!(runtime.exact_checkpoint_coordinator.is_active());
        assert_eq!(runtime.pending_exact_sleep_journal_entries.len(), 1);
        assert_eq!(
            runtime.pending_exact_sleep_journal_entries[0].source,
            edge.source
        );
        assert_eq!(
            runtime.pending_exact_sleep_journal_entries[0].target,
            edge.target
        );
        assert!(runtime.pending_recovery_sleep_edges.is_empty());
    }
    drain(&mut runtime);
    assert!(runtime.pending_exact_sleep_journal_entries.is_empty());
    assert!(runtime.pending_recovery_sleep_edges.is_empty());
    let durability = runtime.checkpoint_durability.as_ref().unwrap();
    assert_eq!(durability.published.save.world.tick, runtime.world.tick());
    assert_eq!(
        durability.published.save.creatures[0]
            .gpu_brain
            .as_ref()
            .unwrap()
            .sleep,
        edge.target
    );
    assert!(
        read_journal(&runtime).entries.is_empty(),
        "the bounded follow-up exact capture owns the queued edge"
    );
}

#[cfg(feature = "foundation-training")]
#[test]
fn survivor_does_not_spend_world_ticks_waiting_for_a_sleep_save() {
    let mut runtime = fixture("survivor-save");
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    let deadline = Instant::now() + std::time::Duration::from_secs(90);
    while Instant::now() < deadline {
        let before = runtime.world.tick();
        let sleep = runtime.residents[&1].sleep_scheduler.state();
        match runtime.survivor_tick_outcome().unwrap() {
            GpuLiveTickOutcome::NoProgress(
                GpuLiveNoProgressReason::CheckpointPublicationPending,
            ) => {
                assert_eq!(runtime.world.tick(), before);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuLiveTickOutcome::NoProgress(reason) => panic!("{reason:?}"),
            GpuLiveTickOutcome::Progressed(_) => {
                if matches!(sleep.consolidation, ConsolidationState::Completed { .. }) {
                    assert!(matches!(
                        runtime.residents[&1].sleep_scheduler.state().consolidation,
                        ConsolidationState::Committed { .. }
                    ));
                    drain(&mut runtime);
                    return;
                }
            }
        }
    }
    panic!("sleep save did not commit");
}

#[test]
fn durable_recovery_completes_one_sleep_cycle_after_learning() {
    let mut runtime = fixture("cycle");
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    let deadline = Instant::now() + std::time::Duration::from_secs(90);
    let mut progressed = 0;
    let mut saw_submitted = false;
    let mut saw_completed = false;
    let mut compactions = 0;
    while progressed < 96 && Instant::now() < deadline {
        if matches!(
            runtime.tick_outcome().unwrap(),
            GpuLiveTickOutcome::Progressed(_)
        ) {
            progressed += 1;
            compactions += runtime
                .last_memory_compaction_receipts()
                .iter()
                .filter(|receipt| receipt.identity.organism_id_raw == 1)
                .count();
        }
        let state = runtime.residents[&1].sleep_scheduler.state();
        saw_submitted |= matches!(state.consolidation, ConsolidationState::Submitted { .. });
        saw_completed |= matches!(state.consolidation, ConsolidationState::Completed { .. });
        if state.phase == SleepPhase::Awake && state.last_consolidated_cycle_id == 1 {
            assert_eq!(state.cycles_completed, 1);
            assert!(saw_submitted && saw_completed);
            assert_eq!(compactions, 1);
            drain(&mut runtime);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("recovery did not complete one cycle after {progressed} progressed ticks");
}
