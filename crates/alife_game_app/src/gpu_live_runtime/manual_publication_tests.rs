//! Real GPU publication worker regressions using a disposable canonical game.
//! Only Windows can deny opening the lock file with FileShare.None.
use super::*;
use crate::{create_canonical_new_game_runtime_with_founder, CanonicalNewGameLaunchRequest, NewGameFounderSelection};
use std::{
    fs::{self, File, OpenOptions},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct Session {
    root: PathBuf,
    launch: AppShellLaunchConfig,
}

impl Session {
    fn new(seed: u64, population: u16) -> (Self, GpuLiveBrainRuntime) {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("qualia-manual-lock-{}-{nonce}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let mut launch = AppShellLaunchConfig::from_p34_fixture_root(&root)
            .with_brain_policy(alife_core::PolicyBackend::NeuralClosedLoopGpu);
        launch.start_paused = true;
        launch.asset_root = root.join("assets");
        fs::create_dir(&launch.asset_root).unwrap();
        let assets = AssetManifest::empty();
        fs::write(&launch.asset_manifest_path, serde_json::to_vec(&assets).unwrap()).unwrap();
        let request = CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population,
            disable_age_death: false,
            save_path: launch.save_path.clone(),
            asset_root: launch.asset_root.clone(),
            config: crate::new_game_lifecycle::gpu_new_game_config(seed),
            assets,
        };
        // Only an explicit offline fault-injection run uses software Vulkan.
        // Production and the hidden native-close playthrough require hardware.
        let software = cfg!(target_os = "linux")
            && std::env::var_os("QUALIA_TEST_MANUAL_SAVE_SOFTWARE_VULKAN").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        let runtime = if software {
            crate::new_game_lifecycle::create_canonical_new_game_software_runtime_test(request)
        } else {
            create_canonical_new_game_runtime_with_founder(request, NewGameFounderSelection::CertifiedStandard2048)
        }
        .unwrap()
        .runtime;
        assert_eq!(runtime.backend.is_software_runtime_test(), software);
        assert_eq!(runtime.handles.len(), usize::from(population));
        assert_eq!(runtime.brain_class, BrainScaleTier::Standard2048);
        println!("R86 checkpoint adapter (software={software}): {}", runtime.authority_telemetry().adapter);
        (Self { root, launch }, runtime)
    }

    fn head(&self) -> (GpuDurableSaveManifest, GpuLoadedSaveManifest) {
        GpuDurableSaveManifest::open_loaded(&self.launch.save_path, &self.launch.asset_root).unwrap()
    }

    fn lock(&self) -> File {
        let path = self.root.join(".gpu-checkpoint-publish.lock");
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0);
        }
        let file = options.open(&path).unwrap();
        #[cfg(target_os = "linux")]
        {
            // The disk-full recovery pin uses try_lock on an independent open.
            file.try_lock().unwrap();
            let contender = OpenOptions::new().read(true).write(true).open(&path).unwrap();
            assert!(matches!(contender.try_lock(), Err(fs::TryLockError::WouldBlock)));
        }
        file
    }

    fn load(&self, live: &GpuLiveBrainRuntime, expected: &GpuLoadedSaveManifest) -> GpuLiveBrainRuntime {
        assert!(live.persistence_idle_for_shutdown());
        GpuLiveBrainRuntime::from_validated_launch_config_at(
            live.new_staging_like_live().unwrap(),
            &self.launch,
            &expected.save.config,
            Some(&expected.digest),
        )
        .unwrap()
    }

    fn save(&self, runtime: &mut GpuLiveBrainRuntime) -> GpuLoadedSaveManifest {
        let destination = self.launch.save_path.clone();
        let checkpoint_tick = runtime.world.tick();
        runtime.request_manual_checkpoint(destination.clone()).unwrap();
        drain(runtime);
        assert_eq!(
            runtime.manual_checkpoint_status(),
            &GpuManualCheckpointStatus::Complete { destination, checkpoint_tick }
        );
        let (_, saved) = self.head();
        assert_eq!(saved.save.world.tick, checkpoint_tick);
        saved
    }

    #[cfg(windows)]
    fn blocked_save(
        &self,
        runtime: &mut GpuLiveBrainRuntime,
        edit_during_capture: impl FnOnce(&mut GpuLiveBrainRuntime),
    ) {
        let (manifest, before) = self.head();
        let journal = manifest.load_sleep_transaction_journal(&before).unwrap();
        let bytes = fs::read(&self.launch.save_path).unwrap();
        let durable = runtime.session_authority().latest_durable_checkpoint().cloned();
        let completed = runtime.performance_metrics().exact_checkpoint_transactions_completed;
        let lock = self.lock();
        runtime.request_manual_checkpoint(self.launch.save_path.clone()).unwrap();
        edit_during_capture(runtime);
        let expected_world = runtime.world.canonical_signature_digest().unwrap();
        drain(runtime);
        assert!(matches!(
            runtime.manual_checkpoint_status(),
            GpuManualCheckpointStatus::Failed { destination, message }
                if destination == &self.launch.save_path && message.contains("lock")
        ));
        assert_eq!(runtime.world.canonical_signature_digest().unwrap(), expected_world);
        assert_eq!(runtime.session_authority().latest_durable_checkpoint(), durable.as_ref());
        assert_eq!(runtime.performance_metrics().exact_checkpoint_transactions_completed, completed);
        assert_eq!(fs::read(&self.launch.save_path).unwrap(), bytes);
        assert_eq!(manifest.load().unwrap(), before);
        assert_eq!(manifest.load_sleep_transaction_journal(&before).unwrap(), journal);
        assert!(runtime.manual_checkpoint_precommit.is_none());
        assert!(!runtime.exact_checkpoint_coordinator.manual_pending());
        assert!(!runtime.exact_checkpoint_follow_up_queued_for_test());
        drop(lock);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn drain(runtime: &mut GpuLiveBrainRuntime) {
    let tick = runtime.world.tick();
    runtime.finish_checkpoint_publication(Duration::from_secs(90)).unwrap();
    assert_eq!(runtime.world.tick(), tick);
    assert!(runtime.persistence_idle_for_shutdown());
    assert!(!runtime.persistence_failed_for_shutdown());
    runtime.session_authority().ensure_neural_actions_available().unwrap();
}

#[cfg(windows)]
#[test]
fn manual_lock_failure_keeps_later_edits_and_allows_load_and_a_fresh_exact_retry() {
    let (session, mut runtime) = Session::new(31_170, 4);
    runtime.tick().unwrap();
    let base = session.save(&mut runtime);
    runtime.tick().unwrap();
    assert!(!runtime.last_learning_receipts().is_empty());
    let id = OrganismId(1);
    let entity = runtime.world.organism_registry().get(id).unwrap().world_entity_id();
    let weights = runtime.active_fast_weights_for_test(id).unwrap();
    let lifetime = runtime.active_lifetime_weights_for_test(id).unwrap();
    let memory = runtime.memory_compaction_checkpoint(id);
    let captures = runtime.exact_population_capture_metrics_for_test().completed_captures;
    runtime.rename_player_creature(entity, "Ash").unwrap();
    session.blocked_save(&mut runtime, |live| {
        live.rename_player_creature(entity, "Juniper").unwrap();
        assert_eq!(
            live.request_manual_checkpoint(session.launch.save_path.clone()).unwrap(),
            GpuManualCheckpointRequestDisposition::Coalesced
        );
    });
    assert_eq!(runtime.world.entity(entity).unwrap().label, "Juniper");
    assert_eq!(runtime.active_fast_weights_for_test(id).unwrap(), weights);
    assert_eq!(runtime.active_lifetime_weights_for_test(id).unwrap(), lifetime);
    assert_eq!(runtime.memory_compaction_checkpoint(id), memory);
    let prior = session.load(&runtime, &base);
    assert_eq!(prior.world.tick(), base.save.world.tick);
    assert_ne!(prior.world.entity(entity).unwrap().label, "Juniper");
    drop(prior);
    let retried = session.save(&mut runtime);
    assert_ne!(retried.digest, base.digest);
    assert_eq!(runtime.exact_population_capture_metrics_for_test().completed_captures, captures + 2);
    let mut reopened = session.load(&runtime, &retried);
    assert_eq!(reopened.world.entity(entity).unwrap().label, "Juniper");
    assert_eq!(reopened.active_fast_weights_for_test(id).unwrap(), weights);
    assert_eq!(reopened.active_lifetime_weights_for_test(id).unwrap(), lifetime);
    assert_eq!(reopened.memory_compaction_checkpoint(id), memory);
    assert_eq!(reopened.tick().unwrap().len(), 4);
}

#[cfg(windows)]
#[test]
fn manual_refusal_preserves_parked_sleep_and_the_restored_nonempty_journal() {
    let (session, mut runtime) = Session::new(31_106, 1);
    let id = OrganismId(1);
    for _ in 0..8 {
        runtime.tick().unwrap();
    }
    runtime.request_recovery_sleep(id).unwrap();
    let edge = runtime.pending_recovery_sleep_edges[&id.raw()];
    session.blocked_save(&mut runtime, |_| {});
    let recovered = runtime.pending_recovery_sleep_edges[&id.raw()];
    assert_eq!((recovered.source, recovered.target), (edge.source, edge.target));
    for _ in 0..128 {
        runtime.tick().unwrap();
        drain(&mut runtime);
        if runtime.paused_completed_sleep_permit.is_some() {
            break;
        }
    }
    assert!(runtime.paused_completed_sleep_permit.is_some());
    let completed = runtime.sleep_state_for_test(id).unwrap();
    let replay = runtime.sleep_replay_for_test(id).unwrap().canonical_digest;
    let entity = runtime.world.organism_registry().get(id).unwrap().world_entity_id();
    runtime.rename_player_creature(entity, "Birch").unwrap();
    session.blocked_save(&mut runtime, |_| {});
    assert!(runtime.paused_completed_sleep_permit.is_some());
    assert_eq!(runtime.sleep_state_for_test(id).unwrap(), completed);
    assert_eq!(runtime.sleep_replay_for_test(id).unwrap().canonical_digest, replay);
    runtime.tick().unwrap();
    assert_eq!(runtime.last_memory_compaction_receipts().len(), 1);
    drain(&mut runtime);
    let (manifest, base) = session.head();
    let journal = manifest.load_sleep_transaction_journal(&base).unwrap();
    assert_eq!(journal.entries.len(), 1);
    assert_eq!(journal.entries[0].source, completed);
    check_legacy_retirement(&session, &base, &journal);
    check_legacy_rename_retry(&session, &runtime, &base, &journal);
    let mut restored = session.load(&runtime, &base);
    drop(runtime);
    drain(&mut restored);
    assert_eq!(manifest.load().unwrap(), base, "a passive restore must retain the journal generation");
    restored.rename_player_creature(entity, "Alder").unwrap();
    session.blocked_save(&mut restored, |_| {});
    assert_eq!(restored.sleep_state_for_test(id).unwrap(), completed);
    assert_eq!(restored.sleep_replay_for_test(id).unwrap().canonical_digest, replay);
    let retried = session.save(&mut restored);
    assert_eq!(retried.save.restore_headless_world().unwrap().entity(entity).unwrap().label, "Alder");
    assert_eq!(retried.save.creatures[0].gpu_brain.as_ref().unwrap().sleep, completed);
    restored.tick().unwrap();
    assert_eq!(restored.last_memory_compaction_receipts().len(), 1);
    drain(&mut restored);

    // This second restore starts from the just-captured paused bytes. The
    // only change to publish is retirement of the previous run's commit edge.
    let (_, selected) = session.head();
    assert_eq!(manifest.published_journal_len(&selected).unwrap(), 1);
    let mut unchanged = session.load(&restored, &selected);
    drop(restored);
    drain(&mut unchanged);
    session.blocked_save(&mut unchanged, |_| {});
    let retired = session.save(&mut unchanged);
    assert_eq!(retired.digest.as_str(), selected.digest.as_str());
    assert_eq!(retired.authority_generation(), selected.authority_generation().map(|g| g + 1));
    assert!(manifest.load_sleep_transaction_journal(&retired).unwrap().entries.is_empty());
    // Any later lock denial on this exact destination can affect recency
    // only. The verified publication already includes the empty journal.
    let lock = session.lock();
    let warning = manifest.complete_manual_save_for_checkpoint(manifest.save_path(), &retired).unwrap().unwrap();
    assert_eq!(warning.raw_os_error(), Some(32));
    drop(lock);
    assert_eq!(session.save(&mut unchanged), retired);
    check_stale_completed_writer(&session, unchanged, &retired);
}

#[cfg(windows)]
fn check_stale_completed_writer(
    session: &Session,
    mut unchanged: GpuLiveBrainRuntime,
    retired: &GpuLoadedSaveManifest,
) {
    // A second session commits the sleep edge while the first stays paused
    // at the identical Completed bytes with no pending rollback tail.
    let mut peer = session.load(&unchanged, retired);
    drain(&mut peer);
    peer.tick().unwrap();
    drain(&mut peer);
    let (manifest, advanced) = session.head();
    assert_eq!(advanced.digest.as_str(), retired.digest.as_str());
    assert_ne!(advanced.digest, retired.digest);
    let peer_tail = manifest.load_sleep_transaction_journal(&advanced).unwrap();
    assert_eq!(peer_tail.entries.len(), 1);
    unchanged.request_manual_checkpoint(session.launch.save_path.clone()).unwrap();
    assert!(unchanged.finish_checkpoint_publication(Duration::from_secs(90)).is_err());
    assert!(unchanged.persistence_failed_for_shutdown());
    assert!(matches!(unchanged.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { .. }));
    assert!(unchanged.request_manual_checkpoint(session.launch.save_path.clone()).is_err());
    assert_eq!(manifest.load().unwrap(), advanced);
    assert_eq!(manifest.load_sleep_transaction_journal(&advanced).unwrap(), peer_tail);
}

#[cfg(windows)]
fn check_legacy_rename_retry(
    session: &Session,
    live: &GpuLiveBrainRuntime,
    base: &GpuLoadedSaveManifest,
    journal: &GpuSleepTransactionJournalV2,
) {
    let root = session.root.join("legacy-retry");
    fs::create_dir(&root).unwrap();
    let mut launch = session.launch.clone();
    launch.save_path = root.join("legacy.json");
    fs::write(&launch.save_path, serde_json::to_vec(&base.save).unwrap()).unwrap();
    fs::write(root.join(".legacy.json.sleep-journal-v2.json"), serde_json::to_vec(journal).unwrap()).unwrap();
    let legacy = Session { root, launch };
    let (manifest, selected) = legacy.head();
    assert_eq!(selected.authority_generation(), None);
    assert_eq!(manifest.load_sleep_transaction_journal(&selected).unwrap(), *journal);
    let mut restored = legacy.load(live, &selected);
    drain(&mut restored);
    let entity = restored.world.organism_registry().get(OrganismId(1)).unwrap().world_entity_id();
    restored.rename_player_creature(entity, "Maple").unwrap();
    legacy.blocked_save(&mut restored, |_| {});
    let saved = legacy.save(&mut restored);
    assert_eq!(saved.authority_generation(), Some(1));
    assert_eq!(saved.save.restore_headless_world().unwrap().entity(entity).unwrap().label, "Maple");
    assert!(manifest.load_sleep_transaction_journal(&saved).unwrap().entries.is_empty());
}

#[cfg(windows)]
fn check_legacy_retirement(session: &Session, base: &GpuLoadedSaveManifest, journal: &GpuSleepTransactionJournalV2) {
    let path = session.root.join("legacy.json");
    let sidecar = session.root.join(".legacy.json.sleep-journal-v2.json");
    let bytes = serde_json::to_vec_pretty(&base.save).unwrap();
    fs::write(&path, &bytes).unwrap();
    fs::write(&sidecar, serde_json::to_vec(journal).unwrap()).unwrap();
    let (legacy, loaded) = GpuDurableSaveManifest::open_loaded(&path, &session.launch.asset_root).unwrap();
    let original = legacy.load_sleep_transaction_journal(&loaded).unwrap();
    let identity = Some((original.entries.len(), original.journal_digest));
    let edge = &original.entries[0];
    let later = GpuSleepTransactionJournalEntryV2::try_new(
        edge.organism_id,
        Tick::new(edge.transition_tick.raw() + 1),
        edge.source,
        edge.target,
    )
    .unwrap();
    let other = GpuSleepTransactionJournalV2::try_new(
        original.exact_base_manifest_digest.clone(),
        original.exact_base_checkpoint_tick,
        vec![later],
    )
    .unwrap();
    fs::write(&sidecar, serde_json::to_vec(&other).unwrap()).unwrap();
    let mut edited = loaded.save.clone();
    edited.save_id = "legacy-edit".into();
    for blocked in [false, true] {
        let _held = blocked.then(|| session.lock());
        for candidate in [&loaded.save, &edited] {
            for pin in [None, identity] {
                assert!(legacy.compare_and_swap_checkpoint_with_restore(&loaded.digest, candidate, pin).is_err());
            }
        }
    }
    assert_eq!(fs::read(&path).unwrap(), bytes);
    assert_eq!(legacy.load_sleep_transaction_journal(&loaded).unwrap(), other);
    fs::write(sidecar, serde_json::to_vec(&original).unwrap()).unwrap();
    let (_, promoted) =
        legacy.compare_and_swap_checkpoint_with_restore(&loaded.digest, &loaded.save, identity).unwrap().unwrap();
    assert_eq!(promoted.authority_generation(), Some(1));
    assert!(promoted.same_exact_save(&loaded));
    assert!(legacy.load_sleep_transaction_journal(&promoted).unwrap().entries.is_empty());
}

#[cfg(windows)]
#[test]
fn automatic_obligation_or_changed_head_still_fail_stops_under_lock_contention() {
    enum Obstacle {
        Automatic,
        AutomaticAfterReport,
        ChangedHead,
    }
    for obstacle in [Obstacle::Automatic, Obstacle::AutomaticAfterReport, Obstacle::ChangedHead] {
        let (session, mut runtime) = Session::new(31_171, 1);
        runtime.tick().unwrap();
        runtime.request_manual_checkpoint(session.launch.save_path.clone()).unwrap();
        if matches!(obstacle, Obstacle::ChangedHead) {
            // Before the first capture poll, a competing writer wins the CAS.
            let (manifest, current) = session.head();
            let mut other = current.save.clone();
            other.save_id = "another-writer".into();
            manifest.compare_and_swap(&current.digest, &other).unwrap();
        } else if matches!(obstacle, Obstacle::Automatic) {
            runtime.request_exact_population_checkpoint().unwrap();
        }
        let before = fs::read(&session.launch.save_path).unwrap();
        let lock = session.lock();
        if matches!(obstacle, Obstacle::AutomaticAfterReport) {
            let deadline = Instant::now() + Duration::from_secs(90);
            while !matches!(
                runtime.exact_checkpoint_work,
                ExactPopulationCheckpointRuntimeWorkV1::Finalizing {
                    report: ExactCheckpointJoinReport::LockBlockedBeforeCommit(_),
                    ..
                }
            ) {
                assert!(Instant::now() < deadline && !runtime.persistence_terminal_for_shutdown());
                runtime.poll_persistence_for_shutdown().unwrap();
                std::thread::park_timeout(Duration::from_millis(1));
            }
            runtime.request_exact_population_checkpoint().unwrap();
        }
        assert!(runtime.finish_checkpoint_publication(Duration::from_secs(90)).is_err());
        drop(lock);
        assert!(runtime.persistence_failed_for_shutdown());
        assert!(runtime.session_authority().ensure_neural_actions_available().is_err());
        assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { .. }));
        assert!(runtime.request_manual_checkpoint(session.launch.save_path.clone()).is_err());
        assert_eq!(fs::read(&session.launch.save_path).unwrap(), before);
    }
}

// ERROR_DISK_FULL on Windows, ENOSPC on Linux. The non-full control uses
// code 5 on both systems (ERROR_ACCESS_DENIED and EIO respectively).
const DISK_FULL: i32 = if cfg!(windows) { 112 } else { 28 };

fn fail_asset(runtime: &mut GpuLiveBrainRuntime, on_sync: bool, code: i32) {
    runtime.checkpoint_durability.as_mut().unwrap().store.fail_next_private_asset_stage_for_test(on_sync, code);
}

#[cfg(feature = "production-voxel-frontend")]
impl GpuLiveBrainRuntime {
    pub(crate) fn fail_next_private_write_for_quit_test(&mut self) -> GpuCheckpointAssetStore {
        fail_asset(self, false, DISK_FULL);
        self.checkpoint_durability.as_ref().unwrap().store.clone()
    }
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_keeps_later_edits_and_learning_until_a_fresh_player_save() {
    let (session, mut runtime) = Session::new(31_172, 2);
    runtime.tick().unwrap();
    let base = session.save(&mut runtime);
    runtime.tick().unwrap();
    let id = OrganismId(1);
    let entity = runtime.world.organism_registry().get(id).unwrap().world_entity_id();
    let memory = runtime.memory_compaction_checkpoint(id);
    let fast = runtime.active_fast_weights_for_test(id).unwrap();
    let lifetime = runtime.active_lifetime_weights_for_test(id).unwrap();
    let checkpoint = runtime.session_authority().latest_durable_checkpoint().cloned();
    let captures = runtime.exact_population_capture_metrics_for_test().completed_captures;
    let completed = runtime.performance_metrics().exact_checkpoint_transactions_completed;
    let bytes = fs::read(&session.launch.save_path).unwrap();
    let (manifest, _) = session.head();
    let journal = manifest.load_sleep_transaction_journal(&base).unwrap();
    for (i, name) in ["Ash", "Birch"].into_iter().enumerate() {
        fail_asset(&mut runtime, i == 1, DISK_FULL);
        runtime.request_manual_checkpoint(session.launch.save_path.clone()).unwrap();
        runtime.rename_player_creature(entity, name).unwrap();
        let live = runtime.world.canonical_signature_digest().unwrap();
        drain(&mut runtime);
        assert!(
            matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { destination, message }
            if destination == &session.launch.save_path && message.contains("Free space"))
        );
        assert_eq!(runtime.world.canonical_signature_digest().unwrap(), live);
        assert_eq!(runtime.session_authority().latest_durable_checkpoint(), checkpoint.as_ref());
        assert_eq!(runtime.exact_population_capture_metrics_for_test().completed_captures, captures + i as u64 + 1);
        assert_eq!(runtime.performance_metrics().exact_checkpoint_transactions_completed, completed);
        assert_eq!(fs::read(&session.launch.save_path).unwrap(), bytes);
        assert_eq!(manifest.load().unwrap(), base);
        assert_eq!(manifest.load_sleep_transaction_journal(&base).unwrap(), journal);
        assert!(!runtime.exact_checkpoint_coordinator.manual_pending());
        assert!(runtime.manual_checkpoint_precommit.is_none());
    }
    let prior = session.load(&runtime, &base);
    assert_eq!(prior.world.tick(), base.save.world.tick);
    drop(prior);
    let saved = session.save(&mut runtime);
    assert_eq!(runtime.exact_population_capture_metrics_for_test().completed_captures, captures + 3);
    let mut reopened = session.load(&runtime, &saved);
    assert_eq!(reopened.world.entity(entity).unwrap().label, "Birch");
    assert_eq!(reopened.active_fast_weights_for_test(id).unwrap(), fast);
    assert_eq!(reopened.active_lifetime_weights_for_test(id).unwrap(), lifetime);
    assert_eq!(reopened.memory_compaction_checkpoint(id), memory);
    assert_eq!(reopened.tick().unwrap().len(), 2);
}

fn wait_for_stage_refusal(runtime: &mut GpuLiveBrainRuntime) {
    let deadline = Instant::now() + Duration::from_secs(90);
    while !matches!(
        runtime.exact_checkpoint_work,
        ExactPopulationCheckpointRuntimeWorkV1::Finalizing { report: ExactCheckpointJoinReport::AssetStageFull(_), .. }
    ) {
        assert!(Instant::now() < deadline && !runtime.persistence_terminal_for_shutdown());
        runtime.poll_persistence_for_shutdown().unwrap();
        std::thread::park_timeout(Duration::from_millis(1));
    }
}

enum LateFault {
    LossAfterRefusal,
    LossAfterRetryMap,
    MissingResident,
}

fn check_late_checkpoint_fault(fault: LateFault) {
    use ExactPopulationCheckpointRuntimeWorkV1 as Work;

    let (session, mut runtime) = Session::new(31_176, 1);
    runtime.tick().unwrap();
    let base = session.save(&mut runtime);
    runtime.tick().unwrap();
    let tick = runtime.world.tick();
    let destination = session.launch.save_path.clone();
    let bytes = fs::read(&destination).unwrap();
    let (manifest, _) = session.head();
    let journal = manifest.load_sleep_transaction_journal(&base).unwrap();
    let authority = runtime.session_authority().latest_durable_checkpoint().cloned();
    let completed = runtime.performance_metrics().exact_checkpoint_transactions_completed;
    fail_asset(&mut runtime, false, DISK_FULL);
    runtime.request_manual_checkpoint(destination.clone()).unwrap();
    wait_for_stage_refusal(&mut runtime);

    if matches!(fault, LateFault::LossAfterRetryMap) {
        drain(&mut runtime);
        assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { message, .. }
            if message.contains("Free space")));
        let captures = runtime.exact_population_capture_metrics_for_test().completed_captures;
        runtime.request_manual_checkpoint(destination.clone()).unwrap();
        // Stop at the first poll that transfers mapped rows to the encoder.
        // Only the next owner poll can receive ManifestPrepared and authorize it.
        let deadline = Instant::now() + Duration::from_secs(90);
        while !matches!(runtime.exact_checkpoint_work, Work::Worker { .. }) {
            assert!(Instant::now() < deadline && matches!(runtime.exact_checkpoint_work, Work::Capture { .. }));
            runtime.poll_persistence_for_shutdown().unwrap();
            std::thread::park_timeout(Duration::from_millis(1));
        }
        assert_eq!(runtime.exact_population_capture_metrics_for_test().completed_captures, captures + 1);
    }

    let expected = match fault {
        LateFault::MissingResident => {
            let handle = runtime.handles[&1];
            runtime.backend.remove_brain(handle).unwrap();
            assert!(runtime.residents.contains_key(&1));
            assert_eq!(runtime.handles[&1], handle);
            ScaffoldContractError::BrainOwnershipMismatch
        }
        LateFault::LossAfterRefusal | LateFault::LossAfterRetryMap => {
            runtime.backend.signal_device_loss_for_test();
            assert_eq!(runtime.backend.backend().state(), &alife_gpu_backend::GpuBackendState::Ready);
            ScaffoldContractError::NeuralBackendUnavailable
        }
    };
    runtime.session_authority().ensure_neural_actions_available().unwrap();
    let error = runtime.finish_checkpoint_publication(Duration::from_secs(90)).unwrap_err();
    assert!(matches!(&error, GameAppShellError::Core(cause) if cause == &expected), "{error:?}");
    assert!(runtime.persistence_failed_for_shutdown());
    assert!(runtime.session_authority().ensure_neural_actions_available().is_err());
    assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { message, .. }
        if !message.contains("Free space")));
    assert!(runtime.request_manual_checkpoint(destination.clone()).is_err());

    if matches!(fault, LateFault::LossAfterRetryMap) {
        assert!(matches!(&runtime.exact_checkpoint_work, Work::FailedJoining { failed, .. }
            if failed.abort_delivery() == ExactPopulationCheckpointAbortDeliveryV1::Enqueued));
        let deadline = Instant::now() + Duration::from_secs(90);
        while runtime.poll_persistence_for_shutdown().is_ok() {
            assert!(Instant::now() < deadline);
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }
    assert!(matches!(runtime.exact_checkpoint_work, Work::Failed));
    assert_eq!(runtime.world.tick(), tick);
    assert_eq!(runtime.performance_metrics().exact_checkpoint_transactions_completed, completed);
    assert_eq!(runtime.session_authority().latest_durable_checkpoint(), authority.as_ref());
    assert_eq!(fs::read(&destination).unwrap(), bytes);
    assert_eq!(manifest.load().unwrap(), base);
    assert_eq!(manifest.load_sleep_transaction_journal(&base).unwrap(), journal);
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_rejects_device_loss_after_stage_refusal() {
    check_late_checkpoint_fault(LateFault::LossAfterRefusal);
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_retry_rejects_device_loss_after_mapping_before_commit() {
    check_late_checkpoint_fault(LateFault::LossAfterRetryMap);
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_rejects_missing_backend_resident_after_stage_refusal() {
    check_late_checkpoint_fault(LateFault::MissingResident);
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_preserves_a_second_same_tick_manual_request() {
    let (session, mut runtime) = Session::new(31_173, 1);
    runtime.tick().unwrap();
    let tick = runtime.world.tick();
    let entity = runtime.world.organism_registry().get(OrganismId(1)).unwrap().world_entity_id();
    let captures = runtime.exact_population_capture_metrics_for_test().completed_captures;
    let destination = session.launch.save_path.clone();
    fail_asset(&mut runtime, false, DISK_FULL);
    runtime.request_manual_checkpoint(destination.clone()).unwrap();
    wait_for_stage_refusal(&mut runtime);
    runtime.rename_player_creature(entity, "Willow").unwrap();
    assert_eq!(
        runtime.request_manual_checkpoint(destination.clone()).unwrap(),
        GpuManualCheckpointRequestDisposition::Coalesced
    );
    drain(&mut runtime);
    assert_eq!(runtime.exact_population_capture_metrics_for_test().completed_captures, captures + 2);
    assert_eq!(
        runtime.manual_checkpoint_status(),
        &GpuManualCheckpointStatus::Complete { destination, checkpoint_tick: tick }
    );
    assert_eq!(session.head().1.save.restore_headless_world().unwrap().entity(entity).unwrap().label, "Willow");
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn manual_encoding_rejects_stale_world_and_wrong_lifetime_kind_with_or_without_full_disk() {
    use alife_world::persistence::CreatureLifetimeStateSaveRef;
    for stale in [true, false] {
        for inject in [false, true] {
            let (session, mut runtime) = Session::new(31_175, 2);
            runtime.tick().unwrap();
            let base = session.save(&mut runtime);
            runtime.tick().unwrap();
            let before = fs::read(&session.launch.save_path).unwrap();
            if inject {
                fail_asset(&mut runtime, false, DISK_FULL);
            }
            let observer = runtime.checkpoint_durability.as_ref().unwrap().store.clone();
            runtime.request_manual_checkpoint(session.launch.save_path.clone()).unwrap();
            let ExactPopulationCheckpointRuntimeWorkV1::Capture { host, .. } = &mut runtime.exact_checkpoint_work
            else {
                panic!()
            };
            if stale {
                // Same population, valid prior world, but the wrong authority tick.
                assert!(base.save.world.tick.raw() < host.checkpoint_tick.raw());
                host.replacement = base.save.clone();
                host.replacement.validate_with_asset_root(observer.root()).unwrap();
            } else {
                let creature = &mut host.replacement.creatures[0];
                let asset_id = base.save.creatures[0].gpu_brain.as_ref().unwrap().immutable_phenotype.asset_id.clone();
                creature.lifetime_state_asset = Some(CreatureLifetimeStateSaveRef { schema_version: 1, asset_id });
                host.replacement.validate_in_memory_contract().unwrap();
            }
            let error = runtime.finish_checkpoint_publication(Duration::from_secs(90)).unwrap_err();
            if stale {
                assert!(
                    matches!(
                        error,
                        GameAppShellError::GpuRuntime(alife_runtime::GpuRuntimeError::Core(
                            ScaffoldContractError::ConsolidationGenerationMismatch
                        ))
                    ),
                    "{error:?}"
                );
            } else {
                assert!(
                    matches!(
                        error,
                        GameAppShellError::GpuRuntime(alife_runtime::GpuRuntimeError::Persistence(
                            alife_world::persistence::PersistenceError::InvalidConfig {
                                field: "creature.lifetime_state_asset",
                                ..
                            }
                        ))
                    ),
                    "{error:?}"
                );
            }
            assert!(matches!(runtime.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Failed));
            // Staleness must stop before any stage. The kind mismatch must
            // still win after writing fails on a genuinely new asset.
            assert_eq!(observer.private_asset_stage_fault_pending_for_test(), inject && stale);
            assert!(runtime.persistence_failed_for_shutdown());
            assert!(runtime.session_authority().ensure_neural_actions_available().is_err());
            assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { .. }));
            assert_eq!(fs::read(&session.launch.save_path).unwrap(), before);
            assert_eq!(session.head().1, base);
        }
    }
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_cannot_hide_an_invalid_capture_or_lost_ownership() {
    enum Fault {
        Io,
        LaterRow,
        Mandatory,
        Writer,
        Head,
        Identity,
        Backend,
    }
    for fault in
        [Fault::Io, Fault::LaterRow, Fault::Mandatory, Fault::Writer, Fault::Head, Fault::Identity, Fault::Backend]
    {
        let (session, mut runtime) = Session::new(31_174, 2);
        runtime.tick().unwrap();
        fail_asset(&mut runtime, false, if matches!(fault, Fault::Io) { 5 } else { DISK_FULL });
        runtime.request_manual_checkpoint(session.launch.save_path.clone()).unwrap();
        if !matches!(fault, Fault::Io | Fault::LaterRow) {
            wait_for_stage_refusal(&mut runtime);
        }
        let _lock = matches!(fault, Fault::Writer).then(|| session.lock());
        match fault {
            Fault::Io | Fault::Writer => {}
            Fault::LaterRow => {
                let ExactPopulationCheckpointRuntimeWorkV1::Capture { host, .. } = &mut runtime.exact_checkpoint_work
                else {
                    panic!()
                };
                host.brains[1].exact_cognitive_state.checkpoint_tick = Tick::new(99999);
            }
            Fault::Mandatory => runtime.request_exact_population_checkpoint().unwrap(),
            Fault::Head => {
                let (manifest, base) = session.head();
                let mut other = base.save.clone();
                other.save_id = "peer".into();
                manifest.compare_and_swap(&base.digest, &other).unwrap();
            }
            Fault::Identity => {
                let ExactPopulationCheckpointRuntimeWorkV1::Finalizing {
                    report: ExactCheckpointJoinReport::AssetStageFull(failure),
                    ..
                } = &mut runtime.exact_checkpoint_work
                else {
                    panic!()
                };
                failure.population_set_digest[0] ^= 1;
            }
            Fault::Backend => runtime.backend.fail_stop(GpuSessionFailStopCause::DeviceLost),
        }
        let before = fs::read(&session.launch.save_path).unwrap();
        assert!(runtime.finish_checkpoint_publication(Duration::from_secs(90)).is_err());
        assert!(runtime.persistence_failed_for_shutdown());
        assert!(runtime.session_authority().ensure_neural_actions_available().is_err());
        assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { .. }));
        assert!(runtime.request_manual_checkpoint(session.launch.save_path.clone()).is_err());
        assert_eq!(fs::read(&session.launch.save_path).unwrap(), before);
    }
}

#[test]
#[ignore = "requires the isolated silent Vulkan harness"]
fn disk_full_returns_the_captured_recovery_sleep_edge_once() {
    let (session, mut runtime) = Session::new(31_106, 1);
    let id = OrganismId(1);
    for _ in 0..8 {
        runtime.tick().unwrap();
    }
    runtime.request_recovery_sleep(id).unwrap();
    let edge = runtime.pending_recovery_sleep_edges[&id.raw()];
    let prior = session.head().1;
    fail_asset(&mut runtime, true, DISK_FULL);
    runtime.request_manual_checkpoint(session.launch.save_path.clone()).unwrap();
    assert!(!runtime.pending_recovery_sleep_edges.contains_key(&id.raw()));
    drain(&mut runtime);
    assert!(matches!(runtime.manual_checkpoint_status(), GpuManualCheckpointStatus::Failed { .. }));
    assert_eq!(session.head().1, prior);
    let recovered = runtime.pending_recovery_sleep_edges[&id.raw()];
    assert_eq!((recovered.source, recovered.target), (edge.source, edge.target));
    let saved = session.save(&mut runtime);
    assert_eq!(saved.save.creatures[0].gpu_brain.as_ref().unwrap().sleep, edge.target);
    assert!(!runtime.pending_recovery_sleep_edges.contains_key(&id.raw()));
}
