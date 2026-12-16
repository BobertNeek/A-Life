//! Failures inside one population tick cannot publish partial sleep authority.
use super::*;

#[derive(Debug, PartialEq)]
pub(super) struct HostSleepSnapshot {
    world: String,
    residents: String,
    memories: BTreeMap<u64, MemorySidecarState>,
    topologies: BTreeMap<u64, std::sync::Arc<TopologySidecar>>,
    restored_replay: std::sync::Arc<Vec<ExperiencePatch>>,
    sealed: Vec<ExperiencePatch>,
    last_sealed: Vec<ExperiencePatch>,
    sealed_count: usize,
    journal_authorities: BTreeMap<u64, SleepJournalNeuralAuthority>,
    exact_queue: Vec<GpuSleepTransactionJournalEntryV2>,
    pending_queue: Vec<GpuSleepTransactionJournalEntryV2>,
    recovery_edges: Vec<(u64, SleepState, SleepState)>,
}

impl HostSleepSnapshot {
    pub(super) fn capture(runtime: &GpuLiveBrainRuntime) -> Self {
        Self {
            world: format!("{:?}", runtime.world),
            residents: format!("{:?}", runtime.residents),
            memories: runtime.memories.clone(),
            topologies: runtime.topologies.clone(),
            restored_replay: runtime.restored_replay_patches.clone(),
            sealed: runtime.sealed_patches.clone(),
            last_sealed: runtime.last_sealed_patches.clone(),
            sealed_count: runtime.sealed_patch_count,
            journal_authorities: runtime.sleep_journal_neural_authorities.clone(),
            exact_queue: runtime.pending_exact_sleep_journal_entries.clone(),
            pending_queue: runtime.pending_sleep_journal_entries.clone(),
            recovery_edges: runtime
                .pending_recovery_sleep_edges
                .iter()
                .map(|(raw, edge)| (*raw, edge.source, edge.target))
                .collect(),
        }
    }
}

pub(super) fn recovery_fixture(label: &str) -> GpuLiveBrainRuntime {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../target/founder-training-evidence/recovery-journal-{}-{label}", std::process::id()));
    assert!(!root.exists(), "preserve regression evidence");
    std::fs::create_dir_all(root.join("assets")).unwrap();
    let mut config = alife_world::RuntimeConfig::deterministic_default(31_117, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    let mut runtime = crate::create_canonical_new_game_runtime(crate::CanonicalNewGameLaunchRequest {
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
    runtime.tick().unwrap();
    assert_eq!(runtime.world.tick(), Tick::new(1));
    assert!(!runtime.last_learning_receipts().is_empty());
    assert_eq!(runtime.residents[&1].sleep_scheduler.state().phase, SleepPhase::Awake);
    runtime
}

fn assert_stopped_operations_are_refused(runtime: &mut GpuLiveBrainRuntime) {
    let before = HostSleepSnapshot::capture(runtime);
    assert!(runtime.backend.ensure_neural_actions_available().is_err());
    assert!(runtime.tick_outcome().is_err());
    assert!(matches!(
        runtime.capture_portable_checkpoint(),
        Err(GameAppShellError::Core(ScaffoldContractError::NeuralBackendUnavailable))
    ));
    let dest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../target/founder-training-evidence/refused-sleep-save-{}.json", std::process::id()));
    assert!(runtime.request_manual_checkpoint(dest.clone()).is_err());
    assert!(!dest.exists());
    assert_eq!(HostSleepSnapshot::capture(runtime), before);
}

fn production_progress(
    backend: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    organism_id: OrganismId,
    state: SleepState,
    intent: Option<ConsolidationIntent>,
) -> SleepProgressResult {
    AuthoritativeGpuSleepDriver {
        backend,
        handle,
        sleep_config: None,
        context: None,
        replay_evidence_before_commit: None,
        last_sleep_work: None,
        fail_stop_armed: None,
    }
    .progress(organism_id, state, intent)
}

type SleepFaultProgress<'a> = dyn FnMut(
        &mut GpuClosedLoopBackend,
        GpuBrainHandle,
        OrganismId,
        SleepState,
        Option<ConsolidationIntent>,
    ) -> SleepProgressResult
    + 'a;

fn tick_with_fault(
    runtime: &mut GpuLiveBrainRuntime,
    progress: &mut SleepFaultProgress<'_>,
) -> Result<GpuLiveTickOutcome, GameAppShellError> {
    runtime.tick_with_sleep_progress_outcome(progress)
}

fn at_completed_sleep_boundary(label: &str) -> GpuLiveBrainRuntime {
    let mut runtime = recovery_fixture(label);
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    let deadline = Instant::now() + std::time::Duration::from_secs(120);
    loop {
        assert!(Instant::now() < deadline, "sleep boundary: {}", runtime.persistence_shutdown_diagnostics());
        let state = runtime.residents[&1].sleep_scheduler.state();
        if matches!(state.consolidation, ConsolidationState::Completed { .. }) {
            runtime.poll_sleep_journal_publication().unwrap();
            runtime.poll_exact_population_checkpoint().unwrap();
            if let ExactPopulationCheckpointRuntimeWorkV1::AwaitingJournal { permit, .. } =
                &runtime.exact_checkpoint_work
            {
                if permit
                    .published()
                    .save
                    .creatures
                    .iter()
                    .any(|c| c.organism_id == OrganismId(1) && c.gpu_brain.as_ref().is_some_and(|b| b.sleep == state))
                {
                    return runtime;
                }
            }
        } else {
            runtime.tick_outcome().unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn sleep_sidecar_commit_rolls_back_when_replay_preparation_fails() {
    let mut runtime = recovery_fixture("atomic-sidecars");
    runtime.request_recovery_sleep(OrganismId(1)).unwrap();
    for _ in 0..64 {
        runtime.flush_sleep_journal_publication_blocking().unwrap();
        let before = HostSleepSnapshot::capture(&runtime);
        let mut injected = false;
        let result = tick_with_fault(&mut runtime, &mut |backend, handle, id, state, intent| {
            if id == OrganismId(1) && intent.is_some() {
                injected = true;
                return Err(ScaffoldContractError::InvalidMemoryQuery);
            }
            production_progress(backend, handle, id, state, intent)
        });
        if injected {
            assert!(result.is_err());
            assert_eq!(HostSleepSnapshot::capture(&runtime), before);
            assert_stopped_operations_are_refused(&mut runtime);
            return;
        }
        result.unwrap();
    }
    panic!("did not reach the first bounded sleep transaction");
}

#[test]
fn sleep_commit_error_after_device_mutation_fail_stops() {
    let mut runtime = at_completed_sleep_boundary("atomic-commit");
    let before = HostSleepSnapshot::capture(&runtime);
    let mut transitioned = false;
    let result = tick_with_fault(&mut runtime, &mut |backend, handle, id, state, intent| {
        let event = production_progress(backend, handle, id, state, intent)?;
        if id == OrganismId(1) {
            assert!(matches!(
                event,
                Some(ConsolidationDriverEvent::Submitted { .. } | ConsolidationDriverEvent::Committed { .. })
            ));
            transitioned = true;
            return Err(ScaffoldContractError::InvalidMemoryQuery);
        }
        Ok(event)
    });
    assert!(transitioned, "native device operation must precede the injected error");
    assert!(result.is_err());
    assert_eq!(HostSleepSnapshot::capture(&runtime), before);
    assert!(runtime.backend.ensure_neural_actions_available().is_err());
    assert_stopped_operations_are_refused(&mut runtime);
}
