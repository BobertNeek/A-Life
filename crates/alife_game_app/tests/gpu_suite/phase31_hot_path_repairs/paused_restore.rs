//! Reload and resave an unconsumed sleep result without advancing the world.
use super::*;
use alife_core::PolicyBackend;
use alife_game_app::AppShellLaunchConfig;
use alife_gpu_backend::GpuClosedLoopBackend;

#[test]
fn phase31_reloaded_completed_sleeper_can_save_edits_before_play() {
    let CanonicalRuntimeFixture { root, asset_root, save_path, mut runtime, organisms, .. } =
        canonical_runtime(31_109, 1);
    let id = organisms[0];
    enter_recovery_sleep(&mut runtime, &organisms);
    assert_eq!(drive_to_durable_completed(&mut runtime, &organisms), organisms);
    // A journal drain can submit the exact capture in tick preflight. The
    // live world can then advance while the captured sleeper waits. A cold
    // load must resume the capture's tick, including every paused edit.
    let tick = runtime.exact_checkpoint_active_tick_for_test().expect("durable Completed permit");
    assert!(tick <= runtime.world_tick_for_test());
    drain_completed_sleep_while_paused(&mut runtime);
    let completed = runtime.sleep_state_for_test(id).unwrap();
    let replay = runtime.sleep_replay_for_test(id).unwrap().canonical_digest;
    let before = runtime.active_fast_weights_for_test(id).unwrap();
    let entity = runtime.world_snapshot().organism_registry().get(id).unwrap().world_entity_id();
    drop(runtime);

    let mut launch =
        AppShellLaunchConfig::from_p34_fixture_root(&root).with_brain_policy(PolicyBackend::NeuralClosedLoopGpu);
    launch.asset_root = asset_root.clone();
    launch.save_path = save_path.clone();
    launch.start_paused = true;
    let (staging, committed) = {
        let (_, base) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
        assert_eq!(base.save.world.tick, tick);
        fs::write(&launch.config_path, serde_json::to_vec(&base.save.config).unwrap()).unwrap();
        fs::write(&launch.asset_manifest_path, serde_json::to_vec(&AssetManifest::empty()).unwrap()).unwrap();
        let brain = base.save.creatures[0].gpu_brain.as_ref().unwrap();
        assert_eq!(brain.sleep, completed);
        assert!(brain.sleep_assets.lifetime_staging.is_some());
        (brain.sleep_assets.clone(), brain.promoted_completed_sleep_state().unwrap().sleep)
    };
    let load =
        || GpuLiveBrainRuntime::from_p34_launch(GpuClosedLoopBackend::new_test_session().unwrap(), &launch).unwrap();

    // First request while the restored writer still owns the lease. Then
    // repeat with the permit parked after a full opening-menu drain.
    for (drain, name) in [(false, "Clover"), (true, "Hazel")] {
        let mut paused = load();
        assert_eq!(paused.world_tick_for_test(), tick);
        assert_eq!(paused.sleep_state_for_test(id).unwrap(), completed);
        assert!(!paused.persistence_idle_for_shutdown_for_test());
        if drain {
            assert_eq!(paused.world_snapshot().entity(entity).unwrap().label, "Clover");
            drain_completed_sleep_while_paused(&mut paused);
        }
        paused.rename_player_creature(entity, name).unwrap();
        paused.request_manual_checkpoint(save_path.clone()).unwrap();
        assert_eq!(wait_for_manual_save_while_paused(&mut paused, &asset_root, &save_path, tick), tick);
        assert!(paused.persistence_idle_for_shutdown_for_test());
        assert_eq!(paused.sleep_state_for_test(id).unwrap(), completed);
        assert_eq!(paused.active_fast_weights_for_test(id).unwrap(), before);
        assert_eq!(paused.sleep_replay_for_test(id).unwrap().canonical_digest, replay);
        assert_eq!(paused.exact_population_capture_metrics_for_test().completed_captures, 1);
        drop(paused);
        let (manifest, saved) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
        assert_eq!(saved.save.restore_headless_world().unwrap().entity(entity).unwrap().label, name);
        let brain = saved.save.creatures[0].gpu_brain.as_ref().unwrap();
        assert_eq!(brain.sleep_assets, staging);
        assert_eq!(brain.sleep, completed);
        assert!(manifest.load_sleep_transaction_journal(&saved).unwrap().entries.is_empty());
    }

    let mut resumed = load();
    assert_eq!(resumed.world_snapshot().entity(entity).unwrap().label, "Hazel");
    assert_eq!(resumed.world_tick_for_test(), tick);
    assert_eq!(resumed.sleep_replay_for_test(id).unwrap().canonical_digest, replay);
    resumed.tick().unwrap();
    assert_eq!(resumed.world_tick_for_test().raw(), tick.raw() + 1);
    assert_eq!(resumed.sleep_state_for_test(id).unwrap(), committed);
    assert_eq!(resumed.last_memory_compaction_receipts().len(), 1);
    wait_for_exact_publication(&mut resumed);
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &asset_root).unwrap();
    let journal = manifest.load_sleep_transaction_journal(&loaded).unwrap();
    assert_eq!(journal.entries.len(), 1);
    assert_eq!(journal.entries[0].source, completed);
    assert_eq!(journal.entries[0].target, committed);
    let (_, same) = manifest.compare_and_swap_loaded(&loaded.digest, &loaded.save).unwrap();
    assert_eq!(same.digest, loaded.digest);
    assert_eq!(manifest.published_journal_len(&same).unwrap(), 1);
    drop(same);
    drop(loaded);
    drop(resumed);
    fs::remove_dir_all(root).unwrap();
}
