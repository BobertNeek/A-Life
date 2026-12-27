//! A paused Submitted save retains replay and the input banks. Only Play
//! may replace the lost device job, then publish and promote its output.
use super::*;
use alife_core::{ConsolidationJobId, PolicyBackend, SleepPhase, SleepState};
use alife_game_app::{AppShellLaunchConfig, GpuCheckpointAssetStore};
use alife_runtime::{
    GpuAuthoritativeSession, GpuSessionConsumerKind, GpuSleepTransactionJournalEntryV2, GpuSleepTransactionJournalV2,
};
use std::collections::BTreeSet;

fn play_tick(runtime: &mut GpuLiveBrainRuntime) {
    let before = runtime.world_tick_for_test();
    let deadline = Instant::now() + Duration::from_secs(90);
    while runtime.tick().unwrap().is_empty() {
        assert_eq!(runtime.world_tick_for_test(), before);
        assert!(Instant::now() < deadline, "Play stalled at {:?}", runtime.exact_checkpoint_state_for_test());
        std::thread::park_timeout(Duration::from_millis(1));
    }
    assert_eq!(runtime.world_tick_for_test().raw(), before.raw() + 1);
}

fn stop_at_submission(runtime: &mut GpuLiveBrainRuntime, id: OrganismId) {
    for _ in 0..32 {
        play_tick(runtime);
        if matches!(runtime.sleep_state_for_test(id).unwrap().consolidation, ConsolidationState::Submitted { .. }) {
            return;
        }
    }
    panic!("missing submission for {id:?}");
}

fn states(f: &CanonicalRuntimeFixture) -> Vec<SleepState> {
    f.organisms.iter().map(|&id| f.runtime.sleep_state_for_test(id).unwrap()).collect()
}

fn pause_save_reload(f: &mut CanonicalRuntimeFixture) -> Vec<SleepState> {
    let before = states(f);
    let tick = f.runtime.world_tick_for_test();
    f.runtime.request_manual_checkpoint(f.save_path.clone()).unwrap();
    assert_eq!(wait_for_manual_save_while_paused(&mut f.runtime, &f.asset_root, &f.save_path, tick), tick);
    assert!(f.runtime.persistence_idle_for_shutdown_for_test());
    let mut launch =
        AppShellLaunchConfig::from_p34_fixture_root(&f.root).with_brain_policy(PolicyBackend::NeuralClosedLoopGpu);
    launch.start_paused = true;
    launch.asset_root = f.asset_root.clone();
    launch.save_path = f.save_path.clone();
    {
        let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
        assert!(manifest.load_sleep_transaction_journal(&loaded).unwrap().entries.is_empty());
        fs::write(&launch.config_path, serde_json::to_vec(&loaded.save.config).unwrap()).unwrap();
        fs::write(&launch.asset_manifest_path, serde_json::to_vec(&AssetManifest::empty()).unwrap()).unwrap();
        for (&id, state) in f.organisms.iter().zip(&before) {
            let creature = loaded.save.creatures.iter().find(|c| c.organism_id == id).unwrap();
            let brain = creature.gpu_brain.as_ref().unwrap();
            assert_eq!(brain.sleep, *state);
            assert_eq!(
                brain.sleep_assets.lifetime_staging.is_some(),
                matches!(state.consolidation, ConsolidationState::Completed { .. })
            );
            assert_eq!(
                brain.sleep_assets.replay_batch.is_some(),
                !matches!(state.consolidation, ConsolidationState::None | ConsolidationState::Committed { .. })
            );
        }
    }
    f.runtime = GpuLiveBrainRuntime::from_p34_launch(f.runtime.new_staging_like_live().unwrap(), &launch).unwrap();
    drain_completed_sleep_while_paused(&mut f.runtime);
    assert_eq!(f.runtime.world_tick_for_test(), tick);
    assert_eq!(states(f), before);
    for (&id, state) in f.organisms.iter().zip(&before) {
        let request = match state.consolidation {
            ConsolidationState::Prepared { request }
            | ConsolidationState::Submitted { request, .. }
            | ConsolidationState::Completed { request, .. } => request,
            _ => continue,
        };
        assert_eq!(f.runtime.sleep_replay_for_test(id).unwrap().canonical_digest, request.replay_digest);
        assert_eq!(f.runtime.learning_state_for_test(id).unwrap().active_weight_generation, request.input_generation);
    }
    before
}

fn assert_promotions(f: &mut CanonicalRuntimeFixture, before: &[SleepState]) {
    let mut expected = Vec::new();
    for (&id, state) in f.organisms.iter().zip(before) {
        let ConsolidationState::Completed { request, staged } = state.consolidation else { continue };
        expected.push((id.raw(), request.cycle_id));
        assert_eq!(
            f.runtime.sleep_state_for_test(id).unwrap().consolidation,
            ConsolidationState::Committed {
                cycle_id: request.cycle_id,
                output_generation: staged.output_generation,
                output_digest: staged.output_digest,
            }
        );
        assert_eq!(f.runtime.learning_state_for_test(id).unwrap().active_weight_generation, staged.output_generation);
    }
    let mut actual = f
        .runtime
        .last_memory_compaction_receipts()
        .iter()
        .map(|r| (r.identity.organism_id_raw, r.identity.cycle_id))
        .collect::<Vec<_>>();
    actual.sort_unstable();
    assert_eq!(actual, expected);
}

fn recover(f: &mut CanonicalRuntimeFixture) {
    let before = pause_save_reload(f);
    let mut ids = BTreeSet::new();
    for state in &before {
        match state.consolidation {
            ConsolidationState::Submitted { job_id, .. } => assert!(ids.insert(job_id.raw())),
            ConsolidationState::Completed { staged, .. } => assert!(ids.insert(staged.job_id.raw())),
            _ => {}
        }
    }
    let highest = *ids.last().unwrap();
    play_tick(&mut f.runtime);
    assert_promotions(f, &before);
    let after = states(f);
    for ((&id, old), new) in f.organisms.iter().zip(&before).zip(&after) {
        let request = match old.consolidation {
            ConsolidationState::Submitted { request, .. } | ConsolidationState::Prepared { request } => request,
            ConsolidationState::Completed { .. } => continue,
            _ => panic!("unexpected state at reload: {old:?}"),
        };
        let ConsolidationState::Submitted { job_id, .. } = new.consolidation else { panic!("{new:?}") };
        assert!(job_id.raw() > highest && ids.insert(job_id.raw()), "job ID reused: {job_id:?}");
        assert_eq!(*new, SleepState { consolidation: ConsolidationState::Submitted { request, job_id }, ..*old });
        assert_eq!(f.runtime.sleep_replay_for_test(id).unwrap().canonical_digest, request.replay_digest);
        assert_eq!(f.runtime.learning_state_for_test(id).unwrap().active_weight_generation, request.input_generation);
    }
    if !f.runtime.last_memory_compaction_receipts().is_empty() {
        // The mixed batch publishes the promotion and a follow-up exact cut.
        wait_for_exact_publication(&mut f.runtime);
        let (_, base) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
        assert_eq!(base.save.world.tick, f.runtime.world_tick_for_test());
        for (&id, state) in f.organisms.iter().zip(after) {
            let creature = base.save.creatures.iter().find(|c| c.organism_id == id).unwrap();
            assert_eq!(creature.gpu_brain.as_ref().unwrap().sleep, state);
        }
        return;
    }
    drain_completed_sleep_while_paused(&mut f.runtime);
    assert_recovery_journal(f, &before, &after);
}

fn assert_recovery_journal(f: &CanonicalRuntimeFixture, before: &[SleepState], after: &[SleepState]) {
    let (manifest, base) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
    let journal = manifest.load_sleep_transaction_journal(&base).unwrap();
    assert_eq!(journal.entries.len(), before.len());
    for (i, entry) in journal.entries.iter().enumerate() {
        assert_eq!((entry.organism_id, entry.source, entry.target), (f.organisms[i], before[i], after[i]));
        assert_eq!(entry.transition_tick, f.runtime.world_tick_for_test());
        assert!(entry.rollback_to_exact_base);
    }
    let first = &journal.entries[0];
    let edge = |target| {
        GpuSleepTransactionJournalEntryV2::try_new(first.organism_id, first.transition_tick, first.source, target)
    };
    assert!(edge(first.source).is_err());
    assert!(edge(SleepState { last_trigger: None, ..first.target }).is_err());
    let ConsolidationState::Submitted { mut request, job_id } = first.target.consolidation else { unreachable!() };
    request.input_digest[0] ^= 1;
    request.request_digest = request.recompute_request_digest().unwrap();
    assert!(
        edge(SleepState { consolidation: ConsolidationState::Submitted { request, job_id }, ..first.target }).is_err()
    );
    if let Some(peer) = journal.entries.get(1) {
        // Recompute both digests. The peer's old ID and its new ID must each
        // be rejected even if the transitions are individually well formed.
        for peer_state in [peer.source, peer.target] {
            let ConsolidationState::Submitted { job_id, .. } = peer_state.consolidation else { unreachable!() };
            let ConsolidationState::Submitted { request, .. } = first.target.consolidation else { unreachable!() };
            let mut entries = journal.entries.clone();
            entries[0] =
                edge(SleepState { consolidation: ConsolidationState::Submitted { request, job_id }, ..first.target })
                    .unwrap();
            let bad = GpuSleepTransactionJournalV2::try_new(
                journal.exact_base_manifest_digest.clone(),
                journal.exact_base_checkpoint_tick,
                entries,
            )
            .unwrap();
            assert!(manifest.publish_sleep_transaction_journal(&base, &bad).is_err());
            assert_eq!(manifest.load().unwrap().digest, base.digest);
        }
    }
}

fn check_submission_ownership(f: &CanonicalRuntimeFixture) {
    // Restore the real saved pair in reverse order into a disposable session.
    let (_, base) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
    let store = GpuCheckpointAssetStore::new(&f.asset_root).unwrap();
    let mut session =
        GpuAuthoritativeSession::new(f.runtime.new_staging_like_live().unwrap(), GpuSessionConsumerKind::Gameplay);
    let a = base.save.creatures[0].gpu_brain.as_ref().unwrap();
    let b = base.save.creatures[1].gpu_brain.as_ref().unwrap();
    let ConsolidationState::Submitted { request, job_id } = a.sleep.consolidation else { unreachable!() };
    let ConsolidationState::Submitted { job_id: peer_id, .. } = b.sleep.consolidation else { unreachable!() };
    let assets = &base.save.assets;
    let peer = store.restore_brain(&mut session, assets, b).unwrap().receipt.handle;
    for invalid_id in [peer_id, ConsolidationJobId::try_from_raw(u64::MAX).unwrap()] {
        let mut bad = a.clone();
        bad.sleep.consolidation = ConsolidationState::Submitted { request, job_id: invalid_id };
        assert!(store.restore_brain(&mut session, assets, &bad).is_err());
        assert!(!session.contains_organism_for_test(a.organism_id));
    }
    let owner = store.restore_brain(&mut session, assets, a).unwrap().receipt.handle;
    let replay = session.build_sleep_replay_batch(owner).unwrap();
    assert!(session.submit_sleep_consolidation(owner, &request, &replay).is_err());
    assert!(session.recover_submitted_sleep_consolidation(peer, &request, &replay, job_id).is_err());
    assert!(session.recover_submitted_sleep_consolidation(owner, &request, &replay, peer_id).is_err());
    let mut changed = request;
    changed.replay_digest[0] ^= 1;
    changed.request_digest = changed.recompute_request_digest().unwrap();
    assert!(session.recover_submitted_sleep_consolidation(owner, &changed, &replay, job_id).is_err());
    let mut stale = replay.clone();
    stale.canonical_digest[0] ^= 1;
    assert!(session.recover_submitted_sleep_consolidation(owner, &request, &stale, job_id).is_err());
    assert!(session.is_restored_sleep_submission(owner, &request, job_id));
    let fresh = session.recover_submitted_sleep_consolidation(owner, &request, &replay, job_id).unwrap();
    assert!(fresh.raw() > job_id.raw().max(peer_id.raw()));
    assert!(session.recover_submitted_sleep_consolidation(owner, &request, &replay, job_id).is_err());
    assert!(session.poll_sleep_consolidation(peer, fresh).is_err());
    assert!(session.poll_sleep_consolidation(owner, job_id).is_err());
    assert!(session.poll_sleep_consolidation(owner, fresh).unwrap().is_some());
    session.remove_brain(owner).unwrap();
    assert!(session.poll_sleep_consolidation(owner, fresh).is_err());
}

fn complete_wake_and_save(mut f: CanonicalRuntimeFixture) {
    let submitted = states(&f);
    let permitted = drive_to_durable_completed(&mut f.runtime, &f.organisms);
    let completed = states(&f);
    for ((&id, before), after) in f.organisms.iter().zip(&submitted).zip(&completed) {
        let ConsolidationState::Submitted { request, job_id } = before.consolidation else {
            assert!(!permitted.contains(&id));
            continue;
        };
        assert!(permitted.contains(&id));
        let ConsolidationState::Completed { request: current, staged } = after.consolidation else {
            panic!("{after:?}")
        };
        assert_eq!((current, staged.job_id), (request, job_id));
        staged.validate_against(&request, 1, 1).unwrap();
    }
    play_tick(&mut f.runtime);
    assert_promotions(&mut f, &completed);
    wait_for_exact_publication(&mut f.runtime);
    for _ in 0..32 {
        play_tick(&mut f.runtime);
        assert!(f.runtime.last_memory_compaction_receipts().is_empty());
        if states(&f).iter().all(|s| s.phase == SleepPhase::Awake) {
            break;
        }
    }
    assert!(states(&f).iter().all(|s| s.phase == SleepPhase::Awake && s.cycles_completed == 1));
    let lifetime =
        f.organisms.iter().map(|&id| f.runtime.active_lifetime_weights_for_test(id).unwrap()).collect::<Vec<_>>();
    let awake = pause_save_reload(&mut f);
    for ((&id, state), weights) in f.organisms.iter().zip(awake).zip(lifetime) {
        assert_eq!(state.last_consolidated_cycle_id, 1);
        assert_eq!(f.runtime.memory_compaction_checkpoint(id).unwrap().last_committed_cycle_id, Some(1));
        assert!(f.runtime.active_lifetime_weights_for_test(id).unwrap() == weights, "lost lifetime bank for {id:?}");
    }
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

#[test]
fn single_submitted_reloads_promotes_once_and_wakes() {
    let mut f = canonical_runtime(31_110, 1);
    enter_recovery_sleep(&mut f.runtime, &f.organisms);
    stop_at_submission(&mut f.runtime, f.organisms[0]);
    recover(&mut f);
    complete_wake_and_save(f);
}

#[test]
fn simultaneous_submissions_recover_twice_with_later_job_ids() {
    let mut f = canonical_runtime(31_111, 2);
    enter_recovery_sleep(&mut f.runtime, &f.organisms);
    stop_at_submission(&mut f.runtime, f.organisms[0]);
    assert!(states(&f).iter().all(|s| matches!(s.consolidation, ConsolidationState::Submitted { .. })));
    recover(&mut f);
    check_submission_ownership(&f);
    // Save the replacements before their first poll. This time both lost
    // jobs have IDs greater than one.
    recover(&mut f);
    complete_wake_and_save(f);
}

#[test]
fn ordinary_submission_and_completed_promotion_share_the_recovery_tick() {
    let mut f = canonical_runtime(31_112, 3);
    // Reverse entry order so the ordinary submission runs before recovery.
    enter_recovery_sleep(&mut f.runtime, &f.organisms[2..]);
    play_tick(&mut f.runtime);
    f.runtime.request_recovery_sleep(f.organisms[1]).unwrap();
    play_tick(&mut f.runtime);
    f.runtime.request_recovery_sleep(f.organisms[0]).unwrap();
    stop_at_submission(&mut f.runtime, f.organisms[1]);
    let before = states(&f);
    assert!(matches!(before[0].consolidation, ConsolidationState::Prepared { .. }));
    assert!(matches!(before[2].consolidation, ConsolidationState::Completed { .. }));
    recover(&mut f);
    complete_wake_and_save(f);
}
