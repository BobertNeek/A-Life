#![cfg(feature = "gpu-tests")]

use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use alife_core::{BrainScaleTier, ConsolidationState, OrganismId, ScaffoldContractError, Tick};
use alife_game_app::{
    create_canonical_new_game_runtime, CanonicalNewGameLaunchRequest, GameAppShellError, GpuDurableSaveManifest,
    GpuLiveBrainRuntime, GpuManualCheckpointRequestDisposition, GpuManualCheckpointStatus,
};
use alife_world::{AssetManifest, RuntimeConfig};

mod paused_restore;
mod rejected_load;
mod submitted_restore;

fn isolated_root() -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("alife-phase31-hot-path-{}-{nonce}", std::process::id()))
}

struct CanonicalRuntimeFixture {
    root: PathBuf,
    asset_root: PathBuf,
    save_path: PathBuf,
    runtime: GpuLiveBrainRuntime,
    organisms: Vec<OrganismId>,
}

fn canonical_runtime(seed: u64, population: u16) -> CanonicalRuntimeFixture {
    let root = isolated_root();
    let asset_root = root.join("assets");
    let save_path = root.join("save.json");
    fs::create_dir_all(&asset_root).unwrap();
    let mut config = RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    let created = create_canonical_new_game_runtime(CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population,
        disable_age_death: false,
        save_path: save_path.clone(),
        asset_root: asset_root.clone(),
        config,
        assets: AssetManifest::empty(),
    })
    .unwrap();
    println!(
        "PHASE31_GPU_ADAPTER={} BACKEND_API=vulkan PROFILE=production_v1",
        created.runtime.authority_telemetry().adapter
    );
    let mut organisms = created
        .runtime
        .world_snapshot()
        .organism_registry()
        .iter()
        .map(|record| record.organism_id())
        .collect::<Vec<_>>();
    organisms.sort_by_key(|organism_id| organism_id.raw());
    assert_eq!(organisms.len(), usize::from(population));
    CanonicalRuntimeFixture { root, asset_root, save_path, runtime: created.runtime, organisms }
}

fn authority_journal_artifact_path(save_path: &Path) -> std::path::PathBuf {
    let pointer: serde_json::Value = serde_json::from_slice(&fs::read(save_path).unwrap()).unwrap();
    let file_name = pointer["gpu_checkpoint_authority"]["journal"]["file_name"].as_str().unwrap();
    save_path.parent().unwrap().join(file_name)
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
                assert_eq!(actual, destination, "an older destination cannot complete this request");
                assert!(*checkpoint_tick >= requested_tick, "an older capture cannot complete this request");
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

#[test]
fn phase31_quit_includes_an_edit_made_during_a_paused_manual_save() {
    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms } =
        canonical_runtime(31_090_903, alife_world::PHASE3_MIN_POPULATION);
    runtime.tick().unwrap();
    let tick = runtime.world_tick_for_test();
    let entity = runtime.world_snapshot().organism_registry().get(organisms[0]).unwrap().world_entity_id();
    runtime.request_manual_checkpoint(save_path.clone()).unwrap();
    runtime.rename_player_creature(entity, "Juniper").unwrap();
    runtime.request_manual_checkpoint(save_path.clone()).unwrap();
    assert_eq!(runtime.world_tick_for_test(), tick);
    assert_eq!(wait_for_manual_save_while_paused(&mut runtime, &asset_root, &save_path, tick), tick);
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let world = loaded.save.restore_headless_world().unwrap();
    assert_eq!(world.tick(), tick);
    assert_eq!(world.entity(entity).unwrap().label, "Juniper");
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn phase31_manual_save_while_paused_waits_for_the_request_tick() {
    let mut fixture = canonical_runtime(31_090_901, alife_world::PHASE3_MIN_POPULATION);
    fixture.runtime.tick().unwrap();
    let capture_tick = fixture.runtime.world_tick_for_test();
    fixture.runtime.request_exact_checkpoint_for_test().unwrap();
    fixture.runtime.tick().unwrap();
    let requested_tick = fixture.runtime.world_tick_for_test();
    assert!(requested_tick > capture_tick);
    assert_eq!(fixture.runtime.exact_checkpoint_active_tick_for_test(), Some(capture_tick));
    let destination = fixture.root.join("manual-fresh.json");
    assert_eq!(
        fixture.runtime.request_manual_checkpoint(destination.clone()).unwrap(),
        GpuManualCheckpointRequestDisposition::Queued
    );
    assert_eq!(
        fixture.runtime.manual_checkpoint_status(),
        &GpuManualCheckpointStatus::Queued { destination: destination.clone(), checkpoint_tick: requested_tick }
    );
    let completed_tick =
        wait_for_manual_save_while_paused(&mut fixture.runtime, &fixture.asset_root, &destination, requested_tick);
    println!(
        "MANUAL_FRESHNESS capture={} request={} complete={} simulation_ticks_after_request=0",
        capture_tick.raw(),
        requested_tick.raw(),
        completed_tick.raw()
    );
    drop(fixture.runtime);
    fs::remove_dir_all(fixture.root).unwrap();
}

fn drive_to_durable_completed(runtime: &mut GpuLiveBrainRuntime, organisms: &[OrganismId]) -> Vec<OrganismId> {
    let deadline = Instant::now() + Duration::from_secs(90);
    while Instant::now() < deadline && runtime.world_tick_for_test().raw() < 256 {
        runtime.poll_exact_checkpoint_for_test().unwrap();
        let permitted = runtime.durable_completed_sleep_permitted_ids_for_test();
        if !permitted.is_empty() {
            assert!(permitted.iter().all(|organism_id| organisms.contains(organism_id)));
            return permitted;
        }
        // Let the checkpoint worker finish without advancing past the
        // Completed permit in the tick's own preflight poll.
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

fn wait_for_checkpoint_work(runtime: &mut GpuLiveBrainRuntime, target: &str) {
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        let (_, work) = runtime.exact_checkpoint_state_for_test();
        if work == target {
            return;
        }
        assert!(
            Instant::now() < deadline && !matches!(work, "Idle" | "AwaitingJournal"),
            "expected {target}, stranded at {work}"
        );
        runtime.poll_exact_checkpoint_for_test().unwrap();
        std::thread::park_timeout(Duration::from_millis(1));
    }
}

fn assert_manual_fails_with_persistence(runtime: &mut GpuLiveBrainRuntime, destination: &Path) {
    let tick = runtime.world_tick_for_test();
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        assert!(Instant::now() < deadline, "manual request remained queued");
        let outcome = runtime.poll_persistence_for_shutdown_for_test();
        assert_eq!(runtime.world_tick_for_test(), tick);
        if outcome.is_err() || runtime.exact_checkpoint_failed_for_test() {
            assert!(runtime.exact_checkpoint_failed_for_test());
            let failed = runtime.manual_checkpoint_status().clone();
            assert!(
                matches!(
                    &failed,
                    GpuManualCheckpointStatus::Failed { destination: actual, message }
                        if actual == destination && !message.is_empty()
                ),
                "terminal poll left manual status {failed:?}"
            );
            assert!(!destination.exists());
            assert!(runtime.request_manual_checkpoint(destination.with_extension("retry")).is_err());
            assert_eq!(runtime.manual_checkpoint_status(), &failed);
            return;
        }
        assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Queued { .. }));
        std::thread::park_timeout(Duration::from_millis(1));
    }
}

#[test]
fn phase31_irreversible_tick_failure_settles_a_queued_manual_save() {
    let CanonicalRuntimeFixture { root, mut runtime, .. } = canonical_runtime(31_119, 1);
    runtime.tick().unwrap();
    let tick = runtime.world_tick_for_test();
    let destination = root.join("pending-manual.json");
    runtime.request_manual_checkpoint(destination.clone()).unwrap();
    assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Queued { .. }));
    runtime.force_late_advance_failure_for_test();
    assert!(matches!(runtime.tick(), Err(GameAppShellError::Core(ScaffoldContractError::NonMonotonicTick))));
    assert_eq!(runtime.world_tick_for_test(), tick);
    assert!(runtime.session_authority().ensure_neural_actions_available().is_err());
    let failure = runtime.manual_checkpoint_status().clone();
    assert!(matches!(&failure, GpuManualCheckpointStatus::Failed { destination: actual, message }
        if actual == &destination && !message.is_empty()));
    assert!(runtime.request_manual_checkpoint(root.join("cannot-retry.json")).is_err());
    assert_eq!(runtime.manual_checkpoint_status(), &failure);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn phase31_failed_capture_decode_immediately_reports_the_manual_destination() {
    let CanonicalRuntimeFixture { root, save_path, mut runtime, .. } = canonical_runtime(31_111, 1);
    runtime.tick().unwrap();
    let before = fs::read(&save_path).unwrap();
    let destination = root.join("bad-readback.json");
    runtime.request_manual_checkpoint(destination.clone()).unwrap();
    runtime.force_pending_capture_decode_failure_for_test();
    assert_manual_fails_with_persistence(&mut runtime, &destination);
    assert!(matches!(
        runtime.manual_checkpoint_status(),
        GpuManualCheckpointStatus::Failed { message, .. } if message.contains("DecodeIdentity")
    ));
    assert_eq!(fs::read(&save_path).unwrap(), before);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn phase31_terminal_capture_fails_both_current_and_deferred_manual_requests() {
    for deferred in [false, true] {
        let CanonicalRuntimeFixture { root, save_path, mut runtime, .. } = canonical_runtime(31_108, 1);
        runtime.tick().unwrap();
        let before = fs::read(&save_path).unwrap();
        let destination = root.join("unpublished.json");
        if deferred {
            runtime.force_exact_checkpoint_permit_prevalidation_failure_for_test().unwrap();
            runtime.request_manual_checkpoint(destination.clone()).unwrap();
            assert!(runtime.exact_checkpoint_follow_up_queued_for_test());
        } else {
            runtime.request_manual_checkpoint(destination.clone()).unwrap();
            runtime.force_exact_checkpoint_pre_worker_transition_failure_for_test().unwrap();
        }
        assert_manual_fails_with_persistence(&mut runtime, &destination);
        assert_eq!(fs::read(&save_path).unwrap(), before);
        drop(runtime);
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn phase31_terminal_sleep_journal_conflict_fails_the_manual_waiting_behind_it() {
    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms } = canonical_runtime(31_109, 1);
    enter_recovery_sleep(&mut runtime, &organisms);
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let mut replacement = loaded.into_save();
    replacement.save_id = "phase31-external-journal-writer".to_string();
    GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &replacement).unwrap();
    let external = fs::read(&save_path).unwrap();
    let starts = runtime.performance_metrics().sleep_journal_worker_starts;
    runtime.tick().unwrap();
    assert_eq!(runtime.performance_metrics().sleep_journal_worker_starts, starts + 1);
    let destination = root.join("after-journal.json");
    runtime.request_manual_checkpoint(destination.clone()).unwrap();
    assert!(runtime.exact_checkpoint_active_tick_for_test().is_none());
    assert_manual_fails_with_persistence(&mut runtime, &destination);
    assert_eq!(fs::read(&save_path).unwrap(), external);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn phase31_bad_manual_copy_can_retry_and_cannot_fail_a_newer_request() {
    let CanonicalRuntimeFixture { root, asset_root, mut runtime, .. } = canonical_runtime(31_110, 1);
    runtime.tick().unwrap();
    let tick = runtime.world_tick_for_test();
    let file = root.join("file");
    fs::write(&file, b"keep").unwrap();
    let invalid = file.join("manual.json");
    runtime.request_manual_checkpoint(invalid.clone()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    while !runtime.persistence_idle_for_shutdown_for_test() {
        assert!(Instant::now() < deadline);
        runtime.poll_persistence_for_shutdown_for_test().unwrap();
        std::thread::park_timeout(Duration::from_millis(1));
    }
    assert!(matches!(
        runtime.manual_checkpoint_status(),
        GpuManualCheckpointStatus::Failed { destination, message } if destination == &invalid && !message.is_empty()
    ));
    assert!(!runtime.exact_checkpoint_failed_for_test());
    assert_eq!(fs::read(&file).unwrap(), b"keep");

    // The first command is already owned by the worker when a newer save
    // arrives. Its delayed copy failure must not settle that newer request.
    runtime.request_manual_checkpoint(invalid).unwrap();
    wait_for_checkpoint_work(&mut runtime, "JournalWorker");
    let retry = root.join("retry.json");
    runtime.request_manual_checkpoint(retry.clone()).unwrap();
    assert_eq!(wait_for_manual_save_while_paused(&mut runtime, &asset_root, &retry, tick), tick);
    assert!(runtime.persistence_idle_for_shutdown_for_test());
    assert_eq!(runtime.tick().unwrap().len(), 1);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

fn enter_recovery_sleep(runtime: &mut GpuLiveBrainRuntime, organisms: &[OrganismId]) {
    // Accumulate real replay before requesting the ordinary recovery path.
    for _ in 0..8 {
        runtime.tick().unwrap();
    }
    for &organism_id in organisms {
        runtime.request_recovery_sleep(organism_id).unwrap();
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
    // More menu frames may drain again before Play.
    runtime.poll_persistence_for_shutdown_for_test().unwrap();
    assert!(runtime.persistence_idle_for_shutdown_for_test());
    assert_eq!(runtime.world_snapshot().canonical_signature_digest().unwrap(), paused_world);
    let after = runtime.performance_metrics();
    assert_eq!(after.sleep_checkpoint_capture_calls, before.sleep_checkpoint_capture_calls);
    assert_eq!(after.sleep_promotion_calls, before.sleep_promotion_calls);
    assert_eq!(after.sleep_promotion_publish_calls, before.sleep_promotion_publish_calls);
    assert!(runtime.last_memory_compaction_receipts().is_empty());
}

#[test]
fn phase31_retired_completed_sleeper_releases_writer_for_awake_peer_and_newer_save() {
    let CanonicalRuntimeFixture { root, asset_root, mut runtime, organisms, .. } = canonical_runtime(31_107, 2);
    let (sleeper, peer) = (organisms[0], organisms[1]);
    enter_recovery_sleep(&mut runtime, &[sleeper]);
    let deadline = Instant::now() + Duration::from_secs(90);
    while !matches!(runtime.sleep_state_for_test(sleeper).unwrap().consolidation, ConsolidationState::Completed { .. })
    {
        assert!(Instant::now() < deadline && runtime.world_tick_for_test().raw() < 256);
        runtime.tick().unwrap();
        std::thread::park_timeout(Duration::from_millis(1));
    }
    while runtime.exact_checkpoint_active_tick_for_test().is_none() {
        assert!(Instant::now() < deadline);
        runtime.poll_persistence_for_shutdown_for_test().unwrap();
        std::thread::park_timeout(Duration::from_millis(1));
    }
    wait_for_checkpoint_work(&mut runtime, "Worker");
    let captured_tick = runtime.exact_checkpoint_active_tick_for_test().unwrap();
    // One gameplay poll can at most authorize publication. It cannot also
    // consume its result, so retirement below always precedes admission.
    runtime.tick().unwrap();
    let tick = runtime.world_tick_for_test();
    assert!(tick > captured_tick);
    assert_eq!(runtime.sleep_state_for_test(peer).unwrap().phase, alife_core::SleepPhase::Awake);
    runtime.retire_completed_sleeper_for_test(sleeper).unwrap();
    let receipt = runtime.archive_retirement_receipt(sleeper).unwrap();
    assert_eq!(receipt.organism_id, sleeper);
    assert_eq!(receipt.death_tick, tick);
    assert!(runtime.exact_checkpoint_follow_up_queued_for_test());
    let entity = runtime.world_snapshot().organism_registry().get(peer).unwrap().world_entity_id();
    runtime.rename_player_creature(entity, "Willow").unwrap();
    let peer_learning = runtime.learning_state_for_test(peer).unwrap();
    let peer_memory = runtime.memory_compaction_checkpoint(peer).unwrap();
    let destination = root.join("survivor.json");
    runtime.request_manual_checkpoint(destination.clone()).unwrap();

    // Use the ordinary poll first. A shutdown drain alone would hide the stall.
    wait_for_checkpoint_work(&mut runtime, "JournalWorker");
    assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Queued { .. }));
    assert_eq!(wait_for_manual_save_while_paused(&mut runtime, &asset_root, &destination, tick), tick);
    assert_eq!(runtime.learning_state_for_test(peer).unwrap(), peer_learning);
    assert_eq!(runtime.memory_compaction_checkpoint(peer), Some(peer_memory));
    assert_eq!(runtime.performance_metrics().sleep_promotion_calls, 0);
    let (manifest, saved) = GpuDurableSaveManifest::open_loaded(&destination, &asset_root).unwrap();
    assert_eq!(saved.save.creatures.len(), 1);
    assert_eq!(saved.save.creatures[0].organism_id, peer);
    let world = saved.save.restore_headless_world().unwrap();
    assert!(world.organism_registry().get(sleeper).is_none());
    assert_eq!(world.entity(entity).unwrap().label, "Willow");
    assert!(manifest.load_sleep_transaction_journal(&saved).unwrap().entries.is_empty());
    assert_eq!(runtime.tick().unwrap().len(), 1);
    assert_eq!(runtime.world_tick_for_test().raw(), tick.raw() + 1);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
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
        1,
        "one sleep cycle must capture the exact population only at Submitted -> Completed"
    );
    assert_eq!(
        completed_metrics
            .sleep_exact_neural_capture_organisms
            .saturating_sub(metrics_before.sleep_exact_neural_capture_organisms),
        u64::try_from(organisms.len()).unwrap(),
        "the single exact boundary must capture each resident once"
    );

    let (durable, exact_base) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let exact_anchor = exact_base.exact_save_anchor_digest().unwrap();
    assert!(durable_completed.iter().all(|organism_id| matches!(
        exact_base
            .save
            .creatures
            .iter()
            .find(|creature| creature.organism_id == *organism_id)
            .and_then(|creature| creature.gpu_brain.as_ref())
            .map(|brain| brain.sleep.consolidation),
        Some(ConsolidationState::Completed { .. })
    )));

    let promotion_before = runtime.performance_metrics();
    runtime.tick().unwrap();
    let promotion_after = runtime.performance_metrics();
    assert_eq!(
        promotion_after.sleep_promotion_publish_calls, promotion_before.sleep_promotion_publish_calls,
        "Completed -> Committed must publish only the rollback journal"
    );
    let committed_states = durable_completed
        .iter()
        .map(|organism_id| runtime.sleep_state_for_test(*organism_id).unwrap())
        .collect::<Vec<_>>();
    assert!(committed_states.iter().all(|sleep| matches!(sleep.consolidation, ConsolidationState::Committed { .. })));

    wait_for_exact_publication(&mut runtime);
    let exact_base = durable.load().unwrap();
    assert_eq!(exact_base.exact_save_anchor_digest().unwrap(), exact_anchor);
    let journal = durable.load_sleep_transaction_journal(&exact_base).unwrap();
    assert!(journal.entries.iter().any(|entry| matches!(
        (entry.source.consolidation, entry.target.consolidation),
        (ConsolidationState::Completed { .. }, ConsolidationState::Committed { .. })
    )));
    let journal_path = authority_journal_artifact_path(&save_path);
    let journal_bytes = fs::read(&journal_path).unwrap();
    let authority_bytes_before_tamper = fs::read(&save_path).unwrap();
    let mut tampered = journal.clone();
    tampered.entries[0].organism_id = OrganismId(999);
    fs::write(&journal_path, serde_json::to_vec_pretty(&tampered).unwrap()).unwrap();
    assert!(durable.load_sleep_transaction_journal(&exact_base).is_err());
    assert!(
        runtime.restored_clone_from_durability_for_test().is_err(),
        "malformed rollback journal provenance must fail closed at restore admission"
    );
    assert_eq!(
        fs::read(&save_path).unwrap(),
        authority_bytes_before_tamper,
        "rejected rollback provenance must not move the exact-save authority pointer"
    );
    fs::write(&journal_path, &journal_bytes).unwrap();

    let mut restored = runtime.restored_clone_from_durability_for_test().unwrap();
    let recommit_metrics_before = restored.performance_metrics();
    let batch_capture_before = restored.exact_population_capture_metrics_for_test();
    assert_eq!(batch_capture_before.gpu_copy_submissions, 0);
    assert_eq!(batch_capture_before.map_operations, 0);
    assert_eq!(batch_capture_before.bytes_copied, 0);
    assert_eq!(batch_capture_before.completed_captures, 0);
    // The opening menu drains persistence before the first gameplay tick.
    let paused_base = durable.load().unwrap();
    assert_eq!(paused_base.digest, exact_base.digest);
    assert_eq!(durable.load_sleep_transaction_journal(&paused_base).unwrap(), journal);
    assert!(!restored.persistence_idle_for_shutdown_for_test());
    drain_completed_sleep_while_paused(&mut restored);
    assert_eq!(durable.load().unwrap(), paused_base);
    assert!(durable_completed.iter().all(|organism_id| matches!(
        restored.sleep_state_for_test(*organism_id).unwrap().consolidation,
        ConsolidationState::Completed { .. }
    )));
    for &organism_id in &durable_completed {
        let ConsolidationState::Completed { request, .. } =
            restored.sleep_state_for_test(organism_id).unwrap().consolidation
        else {
            unreachable!("restored Completed state was checked above");
        };
        assert_eq!(
            restored.sleep_replay_for_test(organism_id).unwrap().canonical_digest,
            request.replay_digest,
            "reopen must retain the input replay until the ordinary commit"
        );
    }
    restored.tick().unwrap();
    assert_eq!(restored.world_tick_for_test().raw(), paused_base.save.world.tick.raw() + 1);
    assert_eq!(restored.last_memory_compaction_receipts().len(), durable_completed.len());
    let recommit_metrics_after = restored.performance_metrics();
    let batch_capture_after = restored.exact_population_capture_metrics_for_test();
    assert_eq!(
        recommit_metrics_after.sleep_checkpoint_capture_calls,
        recommit_metrics_before.sleep_checkpoint_capture_calls
    );
    assert_eq!(
        recommit_metrics_after.sleep_checkpoint_readback_calls,
        recommit_metrics_before.sleep_checkpoint_readback_calls
    );
    assert_eq!(
        recommit_metrics_after.sleep_checkpoint_readback_bytes,
        recommit_metrics_before.sleep_checkpoint_readback_bytes
    );
    assert_eq!(recommit_metrics_after.checkpoint_snapshot_calls, recommit_metrics_before.checkpoint_snapshot_calls);
    assert_eq!(recommit_metrics_after.checkpoint_snapshot_bytes, recommit_metrics_before.checkpoint_snapshot_bytes);
    assert_eq!(batch_capture_after, batch_capture_before);
    assert_eq!(
        durable.load().unwrap().exact_save_anchor_digest().unwrap(),
        exact_base.exact_save_anchor_digest().unwrap(),
        "journal-only restart recommit must not replace the exact Completed save"
    );
    assert_eq!(
        durable_completed
            .iter()
            .map(|organism_id| restored.sleep_state_for_test(*organism_id).unwrap())
            .collect::<Vec<_>>(),
        committed_states,
        "restore must deterministically recommit from the exact Completed checkpoint"
    );

    wait_for_exact_publication(&mut restored);
    let recommitted = durable.load_sleep_transaction_journal(&durable.load().unwrap()).unwrap();
    assert_eq!(recommitted.entries, journal.entries, "delaying Play must produce the same journal exactly once");
    let manual = root.join("after-recommit.json");
    let requested_tick = restored.world_tick_for_test();
    restored.request_manual_checkpoint(manual.clone()).unwrap();
    let recovered_tick = wait_for_manual_save_while_paused(&mut restored, &asset_root, &manual, requested_tick);
    assert!(recovered_tick > exact_base.save.world.tick);
    drop(restored);

    drop(runtime);
    fs::remove_dir_all(root).unwrap();

    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms } = canonical_runtime(31_105, 4);
    enter_recovery_sleep(&mut runtime, &organisms);
    let durable_completed = drive_to_durable_completed(&mut runtime, &organisms);
    let (durable, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let mut external = loaded.into_save();
    let expected_committed = durable_completed
        .iter()
        .map(|organism_id| {
            external
                .creatures
                .iter()
                .find(|creature| creature.organism_id == *organism_id)
                .and_then(|creature| creature.gpu_brain.as_ref())
                .unwrap()
                .promoted_completed_sleep_state()
                .unwrap()
                .sleep
        })
        .collect::<Vec<_>>();

    // Resume before the empty finalizer has returned its lease. The first
    // gameplay attempt must wait in place, then retain normal CAS protection.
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
    external.save_id = "phase31-valid-external-completed-base".to_string();
    GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &external).unwrap();
    let save_before_failure = fs::read(&save_path).unwrap();
    let durable_before_failure = durable.load().unwrap();
    let journal_before_failure = durable.load_sleep_transaction_journal(&durable_before_failure).unwrap();
    runtime.tick().unwrap();
    let blocked_manual = root.join("blocked-by-promotion-conflict.json");
    runtime.request_manual_checkpoint(blocked_manual.clone()).unwrap();
    assert_eq!(
        durable_completed
            .iter()
            .map(|organism_id| runtime.sleep_state_for_test(*organism_id).unwrap())
            .collect::<Vec<_>>(),
        expected_committed,
        "runtime promotion may become visible only before the sole worker reports its CAS failure"
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    let publication_error = loop {
        match runtime.poll_exact_checkpoint_for_test() {
            Ok(()) => {
                assert!(
                    Instant::now() < deadline,
                    "journal CAS conflict must reach the runtime through the retained worker"
                );
                std::thread::yield_now();
            }
            Err(error) => break error,
        }
    };
    assert!(matches!(
        publication_error,
        GameAppShellError::GpuRuntime(alife_game_app::GpuRuntimeError::GpuCheckpointManifestConflict { .. })
    ));
    assert!(matches!(
        runtime.manual_checkpoint_status(),
        GpuManualCheckpointStatus::Failed { destination, message }
            if destination == &blocked_manual && message.contains("compare-and-swap conflict")
    ));
    assert!(!blocked_manual.exists());
    assert_eq!(fs::read(&save_path).unwrap(), save_before_failure);
    let durable_after_failure = durable.load().unwrap();
    assert_eq!(durable_after_failure, durable_before_failure);
    assert_eq!(durable.load_sleep_transaction_journal(&durable_after_failure).unwrap(), journal_before_failure);
    assert!(matches!(runtime.tick(), Err(GameAppShellError::Core(ScaffoldContractError::NeuralBackendUnavailable))));

    runtime.replace_from_durable_save(recovery_staging, durable).unwrap();
    assert!(durable_completed.iter().all(|organism_id| matches!(
        runtime.sleep_state_for_test(*organism_id).unwrap().consolidation,
        ConsolidationState::Completed { .. }
    )));
    runtime.tick().unwrap();
    assert_eq!(
        durable_completed
            .iter()
            .map(|organism_id| runtime.sleep_state_for_test(*organism_id).unwrap())
            .collect::<Vec<_>>(),
        expected_committed
    );
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn phase31_completed_sleep_survives_canceled_quit_and_another_save_at_the_same_tick() {
    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms } = canonical_runtime(31_106, 1);
    let id = organisms[0];
    enter_recovery_sleep(&mut runtime, &organisms);
    assert_eq!(drive_to_durable_completed(&mut runtime, &organisms), organisms);
    let tick = runtime.world_tick_for_test();
    let completed = runtime.sleep_state_for_test(id).unwrap();
    let replay = runtime.sleep_replay_for_test(id).unwrap().canonical_digest;
    let memory = runtime.memory_compaction_checkpoint(id).unwrap();
    runtime.poll_persistence_for_shutdown_for_test().unwrap();
    assert!(!runtime.persistence_idle_for_shutdown_for_test());

    // Request close during the drain, cancel after its save, then save again.
    // Each new capture must supersede the parked permission even at this tick.
    for destination in [save_path.clone(), root.join("after-cancel.json")] {
        let before = runtime.performance_metrics();
        runtime.request_manual_checkpoint(destination.clone()).unwrap();
        assert_eq!(wait_for_manual_save_while_paused(&mut runtime, &asset_root, &destination, tick), tick);
        assert!(runtime.persistence_idle_for_shutdown_for_test());
        assert_eq!(
            runtime.performance_metrics().sleep_checkpoint_capture_calls,
            before.sleep_checkpoint_capture_calls + 1
        );
        assert_eq!(runtime.performance_metrics().sleep_promotion_calls, before.sleep_promotion_calls);
        assert_eq!(runtime.sleep_state_for_test(id).unwrap(), completed);
        assert_eq!(runtime.sleep_replay_for_test(id).unwrap().canonical_digest, replay);
        assert_eq!(runtime.memory_compaction_checkpoint(id), Some(memory));
        let (saved, loaded) = GpuDurableSaveManifest::open_loaded(&destination, &asset_root).unwrap();
        assert_eq!(loaded.save.creatures[0].gpu_brain.as_ref().unwrap().sleep, completed);
        assert!(saved.load_sleep_transaction_journal(&loaded).unwrap().entries.is_empty());
    }

    let (durable, base) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let committed = base.save.creatures[0].gpu_brain.as_ref().unwrap().promoted_completed_sleep_state().unwrap().sleep;
    let captures = runtime.exact_population_capture_metrics_for_test();
    runtime.tick().unwrap();
    assert_eq!(runtime.world_tick_for_test().raw(), tick.raw() + 1);
    assert_eq!(runtime.sleep_state_for_test(id).unwrap(), committed);
    assert_eq!(runtime.last_memory_compaction_receipts().len(), 1);
    wait_for_exact_publication(&mut runtime);
    assert_eq!(runtime.exact_population_capture_metrics_for_test(), captures);
    let published = durable.load().unwrap();
    assert!(published.same_exact_save(&base));
    let journal = durable.load_sleep_transaction_journal(&published).unwrap();
    assert_eq!(journal.entries.len(), 1);
    assert_eq!(journal.entries[0].organism_id, id);
    assert_eq!(journal.entries[0].source, completed);
    assert_eq!(journal.entries[0].target, committed);

    // A later real close must be able to capture the committed state at once.
    let close_tick = runtime.world_tick_for_test();
    runtime.request_manual_checkpoint(save_path.clone()).unwrap();
    assert_eq!(wait_for_manual_save_while_paused(&mut runtime, &asset_root, &save_path, close_tick), close_tick);
    assert!(runtime.persistence_idle_for_shutdown_for_test());
    drop(runtime);
    let closed = durable.load().unwrap();
    assert_eq!(closed.save.world.tick, close_tick);
    assert_eq!(closed.save.creatures[0].gpu_brain.as_ref().unwrap().sleep, committed);
    assert!(durable.load_sleep_transaction_journal(&closed).unwrap().entries.is_empty());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn live_gpu_sleep_submits_commits_wakes_and_retains_learning() {
    use alife_core::{BrainTickStatus, SleepPhase};

    let CanonicalRuntimeFixture { root, mut runtime, organisms, .. } = canonical_runtime(7_701, 1);
    let organism_id = organisms[0];
    let learned = runtime.tick().unwrap();
    assert_eq!(learned.len(), 1);
    assert!(learned[0].patch_sealed);
    assert!(runtime.last_learning_receipts().iter().any(|receipt| receipt.fast_weights_changed > 0));
    let learning_before_sleep = runtime.learning_state_for_test(organism_id).unwrap();
    let fast_before_sleep = runtime.active_fast_weights_for_test(organism_id).unwrap();
    assert!(fast_before_sleep.iter().any(|value| *value != 0.0));

    let mut sleepy = runtime.homeostasis_for_test(organism_id).unwrap();
    sleepy.drives.fatigue = 0.99;
    sleepy.hormones.sleep_pressure = 0.99;
    runtime.set_homeostasis_for_test(organism_id, sleepy).unwrap();

    let dispatches_before_sleep = runtime.completed_dispatch_count_for_test();
    let mut saw_submitted = false;
    let mut saw_completed = false;
    let mut woke = false;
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
            assert_eq!(summaries[0].status, BrainTickStatus::SafeIdle);
            assert_eq!(summaries[0].selected_action_id, None);
            assert!(!summaries[0].patch_sealed);
        }
        if state.phase == SleepPhase::Awake && state.last_consolidated_cycle_id == 1 {
            woke = true;
            break;
        }
    }

    assert!(saw_submitted);
    assert!(saw_completed);
    assert!(
        woke,
        "failed to wake at {:?}: {:?} {:?}",
        runtime.world_tick_for_test(),
        runtime.exact_checkpoint_state_for_test(),
        runtime.sleep_state_for_test(organism_id)
    );
    assert_eq!(memory_compactions.len(), 1);
    assert_eq!(memory_compactions[0].identity.organism_id_raw, organism_id.raw());
    assert_eq!(memory_compactions[0].identity.cycle_id, 1);
    let memory_checkpoint =
        runtime.memory_compaction_checkpoint(organism_id).expect("organism-owned memory checkpoint");
    assert_eq!(memory_checkpoint.last_committed_cycle_id, Some(1));
    assert!(matches!(memory_checkpoint.phase, alife_core::MemoryCompactionPhase::Committed { cycle_id: 1, .. }));
    assert_eq!(runtime.completed_dispatch_count_for_test(), dispatches_before_sleep);
    let learning_after_sleep = runtime.learning_state_for_test(organism_id).unwrap();
    assert_eq!(learning_after_sleep.active_weight_generation, learning_before_sleep.active_weight_generation + 1);
    assert_ne!(learning_after_sleep.active_weight_bank, learning_before_sleep.active_weight_bank);
    assert!(runtime.active_lifetime_weights_for_test(organism_id).unwrap().iter().any(|value| *value != 0.0));

    let resumed = loop {
        let result = runtime.tick().unwrap();
        if !result.is_empty() {
            break result;
        }
        assert!(Instant::now() < deadline, "awake dispatch did not resume");
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(resumed[0].status, BrainTickStatus::Normal);
    assert!(resumed[0].patch_sealed);
    assert_eq!(runtime.completed_dispatch_count_for_test(), dispatches_before_sleep + 1);
    assert!(runtime.world_tick_for_test().raw() > Tick::ZERO.raw());
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
}
