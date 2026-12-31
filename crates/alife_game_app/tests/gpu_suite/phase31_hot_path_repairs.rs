#![cfg(feature = "gpu-tests")]

use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

use alife_core::{ConsolidationState, ContractError, OrganismId, Tick};
use alife_game_app::{GameAppShellError, GpuDurableSaveManifest, GpuLiveBrainRuntime, GpuManualCheckpointStatus};
use alife_world::AssetManifest;

use super::support::CanonicalRuntimeFixture;

mod paused_restore;

fn canonical_runtime(seed: u64, population: u16) -> CanonicalRuntimeFixture {
    let fixture = super::support::canonical_runtime("phase31-hot-path", seed, population);
    println!(
        "PHASE31_GPU_ADAPTER={} BACKEND_API=vulkan PROFILE=production_v1",
        fixture.runtime.authority_telemetry().adapter
    );
    fixture
}

fn authority_journal_artifact_path(save_path: &Path) -> std::path::PathBuf {
    save_path.with_file_name(format!(".{}.sleep-journal-v2.json", save_path.file_name().unwrap().to_str().unwrap()))
}

fn wait_for_manual_save_while_paused(
    runtime: &mut GpuLiveBrainRuntime,
    asset_root: &Path,
    destination: &Path,
    requested_tick: Tick,
) -> Tick {
    let paused_world = runtime.world_snapshot().canonical_signature_digest().unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    let completed_tick = loop {
        assert!(Instant::now() < deadline, "manual save must finish while simulation stays paused");
        runtime.poll_persistence_for_shutdown_for_test().unwrap();
        assert_eq!(runtime.world_tick_for_test(), requested_tick);
        match runtime.manual_checkpoint_status() {
            GpuManualCheckpointStatus::Complete { destination: actual, checkpoint_tick } => {
                assert_eq!(actual, destination);
                assert!(*checkpoint_tick >= requested_tick);
                break *checkpoint_tick;
            }
            GpuManualCheckpointStatus::Queued { destination: actual, checkpoint_tick } => {
                assert_eq!(actual, destination);
                assert!(*checkpoint_tick >= requested_tick);
            }
            status => panic!("manual save failed: {status:?}"),
        }
        std::thread::park_timeout(Duration::from_millis(1));
    };
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(destination, asset_root).unwrap();
    assert_eq!(loaded.save.world.tick, completed_tick);
    assert_eq!(runtime.world_snapshot().canonical_signature_digest().unwrap(), paused_world);
    completed_tick
}

#[test]
fn phase31_save_continue_and_quit_to_the_live_island() {
    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, .. } =
        canonical_runtime(31_090_902, alife_world::PHASE3_MIN_POPULATION);
    for _ in 0..2 {
        runtime.tick().unwrap();
        let tick = runtime.world_tick_for_test();
        runtime.request_manual_checkpoint(save_path.clone()).unwrap();
        assert_eq!(wait_for_manual_save_while_paused(&mut runtime, &asset_root, &save_path, tick), tick);
        assert!(!runtime.exact_checkpoint_failed_for_test());
        let (authority, saved) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
        authority.load_sleep_transaction_journal(&saved).unwrap();
        assert_eq!(saved.save.restore_headless_world().unwrap().tick(), tick);
    }
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

fn drive_to_durable_completed(runtime: &mut GpuLiveBrainRuntime, organisms: &[OrganismId]) -> Vec<OrganismId> {
    let deadline = Instant::now() + Duration::from_secs(90);
    while Instant::now() < deadline && runtime.world_tick_for_test().raw() < 256 {
        runtime.poll_exact_checkpoint_for_test().unwrap();
        let permitted = runtime.durable_completed_sleep_permitted_ids_for_test();
        if !permitted.is_empty() {
            assert!(permitted.iter().all(|id| organisms.contains(id)));
            return permitted;
        }
        if runtime.exact_checkpoint_active_tick_for_test().is_some() {
            std::thread::sleep(Duration::from_millis(1));
        } else {
            runtime.tick().unwrap();
        }
    }
    panic!(
        "durable Completed boundary timed out at {:?}: {:?} {:?}",
        runtime.world_tick_for_test(),
        runtime.exact_checkpoint_state_for_test(),
        runtime.sleep_state_for_test(organisms[0])
    );
}

fn wait_for_exact_publication(runtime: &mut GpuLiveBrainRuntime) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while runtime.exact_checkpoint_active_tick_for_test().is_some() {
        runtime.poll_exact_checkpoint_for_test().unwrap();
        assert!(Instant::now() < deadline, "checkpoint coordinator must return the durability lease");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn enter_recovery_sleep(runtime: &mut GpuLiveBrainRuntime, organisms: &[OrganismId]) {
    for _ in 0..8 {
        runtime.tick().unwrap();
    }
    for &id in organisms {
        runtime.request_recovery_sleep(id).unwrap();
    }
}

fn drain_completed_sleep_while_paused(runtime: &mut GpuLiveBrainRuntime) {
    let paused_tick = runtime.world_tick_for_test();
    let paused_world = runtime.world_snapshot().canonical_signature_digest().unwrap();
    let before = runtime.performance_metrics();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !runtime.persistence_idle_for_shutdown_for_test() {
        assert!(Instant::now() < deadline, "paused persistence must release the writer for close");
        runtime.poll_persistence_for_shutdown_for_test().unwrap();
        assert_eq!(runtime.world_tick_for_test(), paused_tick);
        std::thread::park_timeout(Duration::from_millis(1));
    }
    runtime.poll_persistence_for_shutdown_for_test().unwrap();
    assert!(runtime.persistence_idle_for_shutdown_for_test());
    assert_eq!(runtime.world_snapshot().canonical_signature_digest().unwrap(), paused_world);
    let after = runtime.performance_metrics();
    assert_eq!(
        (after.sleep_checkpoint_capture_calls, after.sleep_promotion_calls, after.sleep_promotion_publish_calls),
        (before.sleep_checkpoint_capture_calls, before.sleep_promotion_calls, before.sleep_promotion_publish_calls)
    );
    assert!(runtime.last_memory_compaction_receipts().is_empty());
}

fn sleep_states(runtime: &GpuLiveBrainRuntime, ids: &[OrganismId]) -> Vec<alife_core::SleepState> {
    ids.iter().map(|id| runtime.sleep_state_for_test(*id).unwrap()).collect()
}

#[test]
fn phase31_one_sleep_cycle_has_one_exact_capture_and_journaled_promotion() {
    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms, .. } =
        canonical_runtime(31_104, 4);
    enter_recovery_sleep(&mut runtime, &organisms);
    let metrics_before = runtime.performance_metrics();
    let durable_completed = drive_to_durable_completed(&mut runtime, &organisms);
    let completed_metrics = runtime.performance_metrics();
    assert_eq!(
        completed_metrics.sleep_checkpoint_capture_calls.saturating_sub(metrics_before.sleep_checkpoint_capture_calls),
        1
    );
    assert_eq!(
        completed_metrics
            .sleep_exact_neural_capture_organisms
            .saturating_sub(metrics_before.sleep_exact_neural_capture_organisms),
        u64::try_from(organisms.len()).unwrap()
    );

    let (durable, exact_base) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let exact_anchor = exact_base.exact_save_anchor_digest().unwrap();
    assert!(durable_completed.iter().all(|id| matches!(
        exact_base
            .save
            .creatures
            .iter()
            .find(|c| c.organism_id == *id)
            .and_then(|c| c.gpu_brain.as_ref())
            .map(|b| b.sleep.consolidation),
        Some(ConsolidationState::Completed { .. })
    )));

    let promotion_before = runtime.performance_metrics();
    runtime.tick().unwrap();
    assert_eq!(
        runtime.performance_metrics().sleep_promotion_publish_calls,
        promotion_before.sleep_promotion_publish_calls
    );
    let committed_states = sleep_states(&runtime, &durable_completed);
    assert!(committed_states.iter().all(|s| matches!(s.consolidation, ConsolidationState::Committed { .. })));

    wait_for_exact_publication(&mut runtime);
    let exact_base = durable.load().unwrap();
    assert_eq!(exact_base.exact_save_anchor_digest().unwrap(), exact_anchor);
    let journal = durable.load_sleep_transaction_journal(&exact_base).unwrap();
    assert!(journal.entries.iter().any(|e| matches!(
        (e.source.consolidation, e.target.consolidation),
        (ConsolidationState::Completed { .. }, ConsolidationState::Committed { .. })
    )));
    let journal_path = authority_journal_artifact_path(&save_path);
    let (journal_bytes, auth_before) = (fs::read(&journal_path).unwrap(), fs::read(&save_path).unwrap());
    let mut tampered = journal.clone();
    tampered.entries[0].organism_id = OrganismId(999);
    fs::write(&journal_path, serde_json::to_vec_pretty(&tampered).unwrap()).unwrap();
    assert!(durable.load_sleep_transaction_journal(&exact_base).is_err());
    assert!(runtime.restored_clone_from_durability_for_test().is_err());
    assert_eq!(fs::read(&save_path).unwrap(), auth_before);
    fs::write(&journal_path, &journal_bytes).unwrap();

    let mut restored = runtime.restored_clone_from_durability_for_test().unwrap();
    let rm_before = restored.performance_metrics();
    let cap_before = restored.exact_population_capture_metrics_for_test();
    assert_eq!(
        (
            cap_before.gpu_copy_submissions,
            cap_before.map_operations,
            cap_before.bytes_copied,
            cap_before.completed_captures
        ),
        (0, 0, 0, 0)
    );
    let paused_base = durable.load().unwrap();
    assert_eq!(paused_base.digest, exact_base.digest);
    assert_eq!(durable.load_sleep_transaction_journal(&paused_base).unwrap(), journal);
    assert!(!restored.persistence_idle_for_shutdown_for_test());
    drain_completed_sleep_while_paused(&mut restored);
    assert_eq!(durable.load().unwrap(), paused_base);
    for &id in &durable_completed {
        let ConsolidationState::Completed { request, .. } = restored.sleep_state_for_test(id).unwrap().consolidation
        else {
            panic!("expected restored Completed state");
        };
        assert_eq!(restored.sleep_replay_for_test(id).unwrap().canonical_digest, request.replay_digest);
    }
    restored.tick().unwrap();
    assert_eq!(restored.world_tick_for_test().raw(), paused_base.save.world.tick.raw() + 1);
    assert_eq!(restored.last_memory_compaction_receipts().len(), durable_completed.len());
    let rm_after = restored.performance_metrics();
    assert_eq!(
        (
            rm_after.sleep_checkpoint_capture_calls,
            rm_after.sleep_checkpoint_readback_calls,
            rm_after.sleep_checkpoint_readback_bytes,
            rm_after.checkpoint_snapshot_calls,
            rm_after.checkpoint_snapshot_bytes,
            restored.exact_population_capture_metrics_for_test(),
        ),
        (
            rm_before.sleep_checkpoint_capture_calls,
            rm_before.sleep_checkpoint_readback_calls,
            rm_before.sleep_checkpoint_readback_bytes,
            rm_before.checkpoint_snapshot_calls,
            rm_before.checkpoint_snapshot_bytes,
            cap_before,
        )
    );
    assert_eq!(durable.load().unwrap().exact_save_anchor_digest().unwrap(), exact_anchor);
    assert_eq!(sleep_states(&restored, &durable_completed), committed_states);

    wait_for_exact_publication(&mut restored);
    assert_eq!(durable.load_sleep_transaction_journal(&durable.load().unwrap()).unwrap().entries, journal.entries);
    let manual = root.join("after-recommit.json");
    let req_tick = restored.world_tick_for_test();
    restored.request_manual_checkpoint(manual.clone()).unwrap();
    assert!(
        wait_for_manual_save_while_paused(&mut restored, &asset_root, &manual, req_tick) > exact_base.save.world.tick
    );
    drop((restored, runtime));
    fs::remove_dir_all(root).unwrap();

    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms, .. } =
        canonical_runtime(31_105, 4);
    enter_recovery_sleep(&mut runtime, &organisms);
    let durable_completed = drive_to_durable_completed(&mut runtime, &organisms);
    let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let mut external = loaded.into_save();
    let expected_committed: Vec<_> = durable_completed
        .iter()
        .map(|id| {
            external
                .creatures
                .iter()
                .find(|c| c.organism_id == *id)
                .and_then(|c| c.gpu_brain.as_ref())
                .unwrap()
                .promoted_completed_sleep_state()
                .unwrap()
                .sleep
        })
        .collect();

    let paused_tick = runtime.world_tick_for_test();
    runtime.poll_persistence_for_shutdown_for_test().unwrap();
    assert!(matches!(
        runtime.tick_outcome().unwrap(),
        alife_game_app::GpuLiveTickOutcome::NoProgress(
            alife_game_app::GpuLiveNoProgressReason::CheckpointPublicationPending
        )
    ));
    assert_eq!(runtime.world_tick_for_test(), paused_tick);
    drain_completed_sleep_while_paused(&mut runtime);
    let recovery_staging = runtime.new_staging_like_live().unwrap();
    external.save_id = "phase31-valid-external-completed-base".into();
    GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &external).unwrap();
    let save_before = fs::read(&save_path).unwrap();
    let durable_before = durable.load().unwrap();
    let journal_before = durable.load_sleep_transaction_journal(&durable_before).unwrap();
    runtime.tick().unwrap();
    let blocked_manual = root.join("blocked-by-promotion-conflict.json");
    runtime.request_manual_checkpoint(blocked_manual.clone()).unwrap();
    assert_eq!(sleep_states(&runtime, &durable_completed), expected_committed);
    let deadline = Instant::now() + Duration::from_secs(30);
    let publication_error = loop {
        match runtime.poll_exact_checkpoint_for_test() {
            Ok(()) => {
                assert!(Instant::now() < deadline, "journal CAS conflict must reach the runtime");
                std::thread::yield_now();
            }
            Err(error) => break error,
        }
    };
    assert!(
        matches!(
            publication_error,
            GameAppShellError::GpuRuntime(alife_game_app::GpuRuntimeError::GpuCheckpointManifestConflict { .. })
        ),
        "{publication_error:?}"
    );
    assert!(matches!(
        runtime.manual_checkpoint_status(),
        GpuManualCheckpointStatus::Failed { destination, message }
            if destination == &blocked_manual && message.contains("compare-and-swap conflict")
    ));
    assert!(!blocked_manual.exists());
    assert_eq!(fs::read(&save_path).unwrap(), save_before);
    let durable_after = durable.load().unwrap();
    assert_eq!(durable_after, durable_before);
    assert_eq!(durable.load_sleep_transaction_journal(&durable_after).unwrap(), journal_before);
    assert!(matches!(runtime.tick(), Err(GameAppShellError::Core(ContractError::NeuralBackendUnavailable))));

    runtime.replace_from_durable_save(recovery_staging, durable).unwrap();
    assert!(sleep_states(&runtime, &durable_completed)
        .iter()
        .all(|s| matches!(s.consolidation, ConsolidationState::Completed { .. })));
    runtime.tick().unwrap();
    assert_eq!(sleep_states(&runtime, &durable_completed), expected_committed);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn live_gpu_sleep_submits_commits_wakes_and_retains_learning() {
    use alife_core::{BrainTickStatus, SleepPhase};

    let CanonicalRuntimeFixture { root, mut runtime, organisms, .. } = canonical_runtime(7_701, 1);
    let organism_id = organisms[0];
    let learned = runtime.tick().unwrap();
    assert!(learned.len() == 1 && learned[0].patch_sealed);
    assert!(runtime.last_learning_receipts().iter().any(|r| r.fast_weights_changed > 0));
    let learning_before = runtime.learning_state_for_test(organism_id).unwrap();
    assert!(runtime.active_fast_weights_for_test(organism_id).unwrap().iter().any(|&v| v != 0.0));

    let mut sleepy = runtime.homeostasis_for_test(organism_id).unwrap();
    sleepy.drives.fatigue = 0.99;
    sleepy.hormones.sleep_pressure = 0.99;
    runtime.set_homeostasis_for_test(organism_id, sleepy).unwrap();

    let dispatches_before = runtime.completed_dispatch_count_for_test();
    let (mut saw_submitted, mut saw_completed, mut woke) = (false, false, false);
    let mut memory_compactions = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(90);
    while runtime.world_tick_for_test().raw() < 65 && Instant::now() < deadline {
        if saw_completed
            && runtime.exact_checkpoint_active_tick_for_test().is_some()
            && runtime.durable_completed_sleep_permitted_ids_for_test().is_empty()
        {
            runtime.poll_exact_checkpoint_for_test().unwrap();
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        let before = runtime.world_tick_for_test();
        let summaries = runtime.tick().unwrap();
        if summaries.is_empty() {
            assert_eq!(runtime.world_tick_for_test(), before, "pending checkpoint advanced time");
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        memory_compactions.extend_from_slice(runtime.last_memory_compaction_receipts());
        let state = runtime.sleep_state_for_test(organism_id).unwrap();
        saw_submitted |= matches!(state.consolidation, ConsolidationState::Submitted { .. });
        saw_completed |= matches!(state.consolidation, ConsolidationState::Completed { .. });
        if state.phase != SleepPhase::Awake || state.last_consolidated_cycle_id == 1 {
            assert_eq!(
                (summaries[0].status, summaries[0].selected_action_id, summaries[0].patch_sealed),
                (BrainTickStatus::SafeIdle, None, false)
            );
        }
        if state.phase == SleepPhase::Awake && state.last_consolidated_cycle_id == 1 {
            woke = true;
            break;
        }
    }

    assert!(saw_submitted && saw_completed);
    assert!(
        woke,
        "failed to wake at {:?}: {:?} {:?}",
        runtime.world_tick_for_test(),
        runtime.exact_checkpoint_state_for_test(),
        runtime.sleep_state_for_test(organism_id)
    );
    assert_eq!(memory_compactions.len(), 1);
    assert_eq!(
        (memory_compactions[0].identity.organism_id_raw, memory_compactions[0].identity.cycle_id),
        (organism_id.raw(), 1)
    );
    let mem_ckpt = runtime.memory_compaction_checkpoint(organism_id).unwrap();
    assert_eq!(mem_ckpt.last_committed_cycle_id, Some(1));
    assert!(matches!(mem_ckpt.phase, alife_core::MemoryCompactionPhase::Committed { cycle_id: 1, .. }));
    assert_eq!(runtime.completed_dispatch_count_for_test(), dispatches_before);
    let learning_after = runtime.learning_state_for_test(organism_id).unwrap();
    assert_eq!(learning_after.active_weight_generation, learning_before.active_weight_generation + 1);
    assert_ne!(learning_after.active_weight_bank, learning_before.active_weight_bank);
    assert!(runtime.active_lifetime_weights_for_test(organism_id).unwrap().iter().any(|&v| v != 0.0));

    let resumed = loop {
        let result = runtime.tick().unwrap();
        if !result.is_empty() {
            break result;
        }
        assert!(Instant::now() < deadline, "awake dispatch did not resume");
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!((resumed[0].status, resumed[0].patch_sealed), (BrainTickStatus::Normal, true));
    assert_eq!(runtime.completed_dispatch_count_for_test(), dispatches_before + 1);
    assert!(runtime.world_tick_for_test().raw() > Tick::ZERO.raw());
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}
