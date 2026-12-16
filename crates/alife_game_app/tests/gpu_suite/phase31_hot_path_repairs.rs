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
    fixture: &mut CanonicalRuntimeFixture,
    destination: &Path,
    requested_tick: Tick,
) -> Tick {
    let paused_world = fixture.runtime.world_snapshot().canonical_signature_digest().unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    let completed_tick = loop {
        assert!(Instant::now() < deadline, "manual save must finish while simulation stays paused");
        fixture.runtime.poll_persistence_for_shutdown_for_test().unwrap();
        assert_eq!(fixture.runtime.world_tick_for_test(), requested_tick);
        match fixture.runtime.manual_checkpoint_status() {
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
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(destination, &fixture.asset_root).unwrap();
    assert_eq!(loaded.save.world.tick, completed_tick);
    assert_eq!(fixture.runtime.world_snapshot().canonical_signature_digest().unwrap(), paused_world);
    completed_tick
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
    let completed_tick = wait_for_manual_save_while_paused(&mut fixture, &destination, requested_tick);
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
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline && runtime.world_tick_for_test().raw() < 256 {
        runtime.poll_exact_checkpoint_for_test().unwrap();
        let permitted = runtime.durable_completed_sleep_permitted_ids_for_test();
        if !permitted.is_empty() {
            assert!(permitted.iter().all(|organism_id| organisms.contains(organism_id)));
            return permitted;
        }
        runtime.tick().unwrap();
        if runtime.exact_checkpoint_active_tick_for_test().is_some() {
            let poll_deadline = Instant::now() + Duration::from_millis(50);
            while Instant::now() < poll_deadline {
                std::thread::yield_now();
            }
        }
    }
    panic!("a canonical organism must reach an exact durable Completed boundary");
}

#[test]
fn phase31_one_sleep_cycle_has_one_exact_capture_and_journaled_promotion() {
    let enter_recovery_sleep = |runtime: &mut GpuLiveBrainRuntime, organisms: &[OrganismId]| {
        // Accumulate real replay before requesting the ordinary recovery path.
        for _ in 0..8 {
            runtime.tick().unwrap();
        }
        for &organism_id in organisms {
            runtime.request_recovery_sleep(organism_id).unwrap();
        }
    };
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

    let durable = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap();
    let exact_base = durable.load().unwrap();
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

    let deadline = Instant::now() + Duration::from_secs(30);
    let exact_base = loop {
        runtime.poll_exact_checkpoint_for_test().unwrap();
        let loaded = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap().load().unwrap();
        let journal = GpuDurableSaveManifest::open(&save_path, &asset_root)
            .unwrap()
            .load_sleep_transaction_journal(&loaded)
            .unwrap();
        if journal.entries.iter().any(|entry| {
            matches!(
                (entry.source.consolidation, entry.target.consolidation),
                (ConsolidationState::Completed { .. }, ConsolidationState::Committed { .. })
            )
        }) {
            break loaded;
        }
        assert!(Instant::now() < deadline, "promotion journal must publish");
        std::thread::yield_now();
    };
    assert_eq!(exact_base.exact_save_anchor_digest().unwrap(), exact_anchor);
    let durable = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap();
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

    let deadline = Instant::now() + Duration::from_secs(30);
    while runtime.exact_checkpoint_active_tick_for_test().is_some() {
        runtime.poll_exact_checkpoint_for_test().unwrap();
        assert!(
            Instant::now() < deadline,
            "checkpoint coordinator must return the durability lease after journal publication"
        );
        std::thread::yield_now();
    }

    let mut restored = runtime.restored_clone_from_durability_for_test().unwrap();
    let recommit_metrics_before = restored.performance_metrics();
    let batch_capture_before = restored.exact_population_capture_metrics_for_test();
    assert_eq!(batch_capture_before.gpu_copy_submissions, 0);
    assert_eq!(batch_capture_before.map_operations, 0);
    assert_eq!(batch_capture_before.bytes_copied, 0);
    assert_eq!(batch_capture_before.completed_captures, 0);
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
        GpuDurableSaveManifest::open(&save_path, &asset_root)
            .unwrap()
            .load()
            .unwrap()
            .exact_save_anchor_digest()
            .unwrap(),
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

    let deadline = Instant::now() + Duration::from_secs(30);
    while restored.exact_checkpoint_active_tick_for_test().is_some() {
        restored.poll_exact_checkpoint_for_test().unwrap();
        assert!(Instant::now() < deadline, "restored recommit did not finish");
        std::thread::yield_now();
    }
    let manual = root.join("after-recommit.json");
    restored.request_manual_checkpoint(manual.clone()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !manual.exists() || restored.exact_checkpoint_active_tick_for_test().is_some() {
        restored.tick().unwrap();
        assert!(Instant::now() < deadline, "follow-up capture did not finish");
        std::thread::yield_now();
    }
    let recovered = GpuDurableSaveManifest::open(&manual, &asset_root).unwrap().load().unwrap();
    assert!(recovered.save.world.tick > exact_base.save.world.tick);
    drop(restored);

    drop(runtime);
    fs::remove_dir_all(root).unwrap();

    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms } = canonical_runtime(31_105, 4);
    enter_recovery_sleep(&mut runtime, &organisms);
    let durable_completed = drive_to_durable_completed(&mut runtime, &organisms);
    let exact_completed = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap().load().unwrap().save;
    let expected_committed = durable_completed
        .iter()
        .map(|organism_id| {
            exact_completed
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
    let durable = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap();
    let mut external = durable.load().unwrap().save;
    let recovery_staging = runtime.new_staging_like_live().unwrap();
    external.save_id = "phase31-valid-external-completed-base".to_string();
    GpuDurableSaveManifest::publish_snapshot(&save_path, &asset_root, &external).unwrap();
    let save_before_failure = fs::read(&save_path).unwrap();
    let durable_before_failure = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap().load().unwrap();
    let journal_before_failure = GpuDurableSaveManifest::open(&save_path, &asset_root)
        .unwrap()
        .load_sleep_transaction_journal(&durable_before_failure)
        .unwrap();
    runtime.tick().unwrap();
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
    assert_eq!(fs::read(&save_path).unwrap(), save_before_failure);
    let durable_after_failure = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap().load().unwrap();
    assert_eq!(durable_after_failure, durable_before_failure);
    assert_eq!(
        GpuDurableSaveManifest::open(&save_path, &asset_root)
            .unwrap()
            .load_sleep_transaction_journal(&durable_after_failure)
            .unwrap(),
        journal_before_failure
    );
    assert!(matches!(runtime.tick(), Err(GameAppShellError::Core(ScaffoldContractError::NeuralBackendUnavailable))));

    let durable = GpuDurableSaveManifest::open(&save_path, &asset_root).unwrap();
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
