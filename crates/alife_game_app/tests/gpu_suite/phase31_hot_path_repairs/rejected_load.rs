//! Exercise the same staged replacement, lineage check and paused save used by
//! the live game. Every save and archive here belongs to a disposable fixture.
use super::*;
use alife_runtime::GpuLoadedSaveManifest;

fn reload(runtime: &mut GpuLiveBrainRuntime, manifest: &GpuDurableSaveManifest) -> Result<(), GameAppShellError> {
    let staging = runtime.new_staging_like_live()?;
    runtime.replace_from_durable_save(staging, manifest.clone())
}

fn reject_without_indexed_birth(f: &mut CanonicalRuntimeFixture, manifest: &GpuDurableSaveManifest) {
    let birth = f.runtime.archive_birth_manifest(f.organisms[0]).unwrap();
    let path = f.root.join(".save.lineage").join("manifests").join(format!("{birth}.json"));
    let held = f.root.join("held-birth.json");
    fs::rename(&path, &held).unwrap();
    let result = reload(&mut f.runtime, manifest);
    fs::rename(held, path).unwrap();
    assert!(matches!(result, Err(GameAppShellError::Archive(_))), "expected failed indexed birth lookup: {result:?}");
    assert_eq!(f.runtime.archive_birth_manifest(f.organisms[0]), Some(birth));
}

fn save_paused(f: &mut CanonicalRuntimeFixture) {
    let tick = f.runtime.world_tick_for_test();
    f.runtime.request_manual_checkpoint(f.save_path.clone()).unwrap();
    assert_eq!(wait_for_manual_save_while_paused(&mut f.runtime, &f.asset_root, &f.save_path, tick), tick);
}

fn committed_fixture(seed: u64) -> (CanonicalRuntimeFixture, GpuDurableSaveManifest) {
    let mut f = canonical_runtime(seed, 1);
    enter_recovery_sleep(&mut f.runtime, &f.organisms);
    assert_eq!(drive_to_durable_completed(&mut f.runtime, &f.organisms), f.organisms);
    f.runtime.tick().unwrap();
    wait_for_exact_publication(&mut f.runtime);
    assert_eq!(f.runtime.last_memory_compaction_receipts().len(), 1);
    let (manifest, base) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
    let journal = manifest.load_sleep_transaction_journal(&base).unwrap();
    assert_eq!(journal.entries.len(), 1);
    assert!(matches!(journal.entries[0].source.consolidation, ConsolidationState::Completed { .. }));
    assert!(matches!(journal.entries[0].target.consolidation, ConsolidationState::Committed { .. }));
    (f, manifest)
}

#[test]
fn rejected_lineage_keeps_the_running_writer_and_the_next_paused_rename() {
    let (mut f, manifest) = committed_fixture(31_121);
    let id = f.organisms[0];
    let entity = f.runtime.world_snapshot().organism_registry().get(id).unwrap().world_entity_id();
    let tick = f.runtime.world_tick_for_test();
    let world = f.runtime.world_snapshot().canonical_signature_digest().unwrap();
    let sleep = f.runtime.sleep_state_for_test(id).unwrap();
    let learning = f.runtime.learning_state_for_test(id).unwrap();
    let memory = f.runtime.memory_compaction_checkpoint(id).unwrap();
    let receipts = f.runtime.last_memory_compaction_receipts().to_vec();
    let fast = f.runtime.active_fast_weights_for_test(id).unwrap();
    let lifetime = f.runtime.active_lifetime_weights_for_test(id).unwrap();
    let original = manifest.load().unwrap();
    let pointer = fs::read(&f.save_path).unwrap();
    let journal_path = authority_journal_artifact_path(&f.save_path);
    let journal = fs::read(&journal_path).unwrap();

    reject_without_indexed_birth(&mut f, &manifest);
    assert_eq!(fs::read(&f.save_path).unwrap(), pointer);
    assert_eq!(fs::read(journal_path).unwrap(), journal);
    assert_eq!(manifest.load().unwrap(), original);
    assert_eq!(f.runtime.world_tick_for_test(), tick);
    assert_eq!(f.runtime.world_snapshot().canonical_signature_digest().unwrap(), world);
    assert_eq!(f.runtime.sleep_state_for_test(id).unwrap(), sleep);
    assert_eq!(f.runtime.learning_state_for_test(id).unwrap(), learning);
    assert_eq!(f.runtime.memory_compaction_checkpoint(id), Some(memory));
    assert_eq!(f.runtime.last_memory_compaction_receipts(), receipts);
    assert!(f.runtime.active_fast_weights_for_test(id).unwrap() == fast);
    assert!(f.runtime.active_lifetime_weights_for_test(id).unwrap() == lifetime);

    f.runtime.rename_player_creature(entity, "Clover").unwrap();
    save_paused(&mut f);
    let saved = manifest.load().unwrap();
    assert_eq!(saved.authority_generation(), original.authority_generation().map(|n| n + 1));
    assert_eq!(saved.save.world.tick, tick);
    assert_eq!(saved.save.restore_headless_world().unwrap().entity(entity).unwrap().label, "Clover");
    assert_eq!(saved.save.creatures[0].gpu_brain.as_ref().unwrap().sleep, sleep);
    assert!(manifest.load_sleep_transaction_journal(&saved).unwrap().entries.is_empty());
    reload(&mut f.runtime, &manifest).unwrap();
    assert_eq!(f.runtime.memory_compaction_checkpoint(id), Some(memory));
    assert!(f.runtime.active_fast_weights_for_test(id).unwrap() == fast);
    assert!(f.runtime.active_lifetime_weights_for_test(id).unwrap() == lifetime);
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

#[test]
fn repeated_completed_loads_and_same_tick_saves_retire_only_the_restored_tail() {
    let (mut f, manifest) = committed_fixture(31_122);
    let id = f.organisms[0];
    let receipts = f.runtime.last_memory_compaction_receipts().to_vec();
    let original = manifest.load().unwrap();
    let journal = manifest.load_sleep_transaction_journal(&original).unwrap();
    let pointer = fs::read(&f.save_path).unwrap();
    for _ in 0..2 {
        reload(&mut f.runtime, &manifest).unwrap();
        drain_completed_sleep_while_paused(&mut f.runtime);
        assert_eq!(fs::read(&f.save_path).unwrap(), pointer);
        assert_eq!(manifest.load().unwrap(), original);
        assert_eq!(f.runtime.sleep_state_for_test(id).unwrap(), journal.entries[0].source);
    }

    save_paused(&mut f);
    let folded = manifest.load().unwrap();
    assert_eq!(folded.authority_generation(), original.authority_generation().map(|n| n + 1));
    assert!(manifest.load_sleep_transaction_journal(&folded).unwrap().entries.is_empty());
    assert_eq!(folded.save.creatures[0].gpu_brain.as_ref().unwrap().sleep, journal.entries[0].source);
    save_paused(&mut f);
    assert_eq!(manifest.load().unwrap(), folded, "an identical retry must not advance the generation");
    f.runtime.tick().unwrap();
    assert_eq!(f.runtime.last_memory_compaction_receipts(), receipts);
    assert_eq!(f.runtime.sleep_state_for_test(id).unwrap(), journal.entries[0].target);
    wait_for_exact_publication(&mut f.runtime);
    let resumed = manifest.load().unwrap();
    assert_eq!(manifest.load_sleep_transaction_journal(&resumed).unwrap().entries, journal.entries);
    // The base is now the just-captured paused payload, even for saves that
    // needed normalization on the very first restore. Exercise AlreadyApplied
    // with a nonempty tail against those exact bytes.
    reload(&mut f.runtime, &manifest).unwrap();
    drain_completed_sleep_while_paused(&mut f.runtime);
    save_paused(&mut f);
    let identical = manifest.load().unwrap();
    assert_eq!(identical.digest.as_str(), resumed.digest.as_str());
    assert_eq!(identical.authority_generation(), resumed.authority_generation().map(|n| n + 1));
    assert!(manifest.load_sleep_transaction_journal(&identical).unwrap().entries.is_empty());
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

#[test]
fn identical_content_cannot_authorize_folding_another_writers_journal() {
    let (mut f, manifest) = committed_fixture(31_127);
    let selected = manifest.load().unwrap();
    let tail = manifest.load_sleep_transaction_journal(&selected).unwrap();
    reload(&mut f.runtime, &manifest).unwrap();
    drain_completed_sleep_while_paused(&mut f.runtime);
    manifest.publish_sleep_transaction_journal(&selected, &tail).unwrap();
    let other = manifest.load().unwrap();
    assert_eq!(other.digest.as_str(), selected.digest.as_str());
    assert_ne!(other.digest, selected.digest);
    let pointer = fs::read(&f.save_path).unwrap();
    let copy = f.root.join("stale-copy.json");
    f.runtime.request_manual_checkpoint(copy.clone()).unwrap();
    assert_manual_fails_with_persistence(&mut f.runtime, &copy);
    assert_eq!(fs::read(&f.save_path).unwrap(), pointer);
    assert_eq!(manifest.load_sleep_transaction_journal(&other).unwrap(), tail);
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

fn stop_at_submission(f: &mut CanonicalRuntimeFixture) {
    for _ in 0..32 {
        f.runtime.tick().unwrap();
        if matches!(
            f.runtime.sleep_state_for_test(f.organisms[0]).unwrap().consolidation,
            ConsolidationState::Submitted { .. }
        ) {
            drain_completed_sleep_while_paused(&mut f.runtime);
            return;
        }
    }
    panic!("no Submitted boundary");
}

#[test]
fn repeated_crashes_before_completion_replace_the_lost_job_edge_once_per_run() {
    let mut f = canonical_runtime(31_123, 1);
    let id = f.organisms[0];
    enter_recovery_sleep(&mut f.runtime, &f.organisms);
    stop_at_submission(&mut f);
    save_paused(&mut f);
    let submitted = f.runtime.sleep_state_for_test(id).unwrap();
    let ConsolidationState::Submitted { request, job_id } = submitted.consolidation else { unreachable!() };
    let (manifest, exact) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
    for _ in 0..3 {
        let before = manifest.load().unwrap();
        reload(&mut f.runtime, &manifest).unwrap();
        drain_completed_sleep_while_paused(&mut f.runtime);
        assert_eq!(manifest.load().unwrap(), before);
        assert_eq!(f.runtime.sleep_state_for_test(id).unwrap(), submitted);
        assert_eq!(f.runtime.sleep_replay_for_test(id).unwrap().canonical_digest, request.replay_digest);
        f.runtime.tick().unwrap();
        drain_completed_sleep_while_paused(&mut f.runtime);
        let after = manifest.load().unwrap();
        assert!(after.same_exact_save(&exact));
        assert_eq!(after.authority_generation(), before.authority_generation().map(|n| n + 1));
        let chain = manifest.load_sleep_transaction_journal(&after).unwrap();
        assert_eq!(chain.entries.len(), 1);
        assert_eq!(chain.entries[0].source, submitted);
        assert_eq!(chain.entries[0].target, f.runtime.sleep_state_for_test(id).unwrap());
        assert!(matches!(
            chain.entries[0].target.consolidation,
            ConsolidationState::Submitted { request: current, job_id: fresh }
                if current == request && fresh.raw() > job_id.raw()
        ));
    }
    assert_eq!(drive_to_durable_completed(&mut f.runtime, &f.organisms), f.organisms);
    f.runtime.tick().unwrap();
    assert_eq!(f.runtime.last_memory_compaction_receipts().len(), 1);
    assert_eq!(f.runtime.last_memory_compaction_receipts()[0].identity.cycle_id, request.cycle_id);
    wait_for_exact_publication(&mut f.runtime);
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

fn load_legacy_copy(f: &mut CanonicalRuntimeFixture, source: &GpuDurableSaveManifest) -> GpuDurableSaveManifest {
    let original = source.load().unwrap();
    let old = source.load_sleep_transaction_journal(&original).unwrap();
    assert!(!old.entries.is_empty());
    // The old direct format stores the exact payload and its journal apart.
    // Use compact JSON so the first pointer also changes the raw save digest.
    let direct = f.root.join("legacy.json");
    let legacy_tail = f.root.join(".legacy.json.sleep-journal-v2.json");
    let bytes = serde_json::to_vec(&original.save).unwrap();
    fs::write(&direct, &bytes).unwrap();
    fs::write(&legacy_tail, serde_json::to_vec(&old).unwrap()).unwrap();
    let (manifest, legacy) = GpuDurableSaveManifest::open_loaded(&direct, &f.asset_root).unwrap();
    assert_eq!(legacy.authority_generation(), None);
    assert_ne!(legacy.digest.as_str(), original.digest.as_str());
    assert_eq!(manifest.load_sleep_transaction_journal(&legacy).unwrap(), old);
    reload(&mut f.runtime, &manifest).unwrap();
    drain_completed_sleep_while_paused(&mut f.runtime);
    assert_eq!(fs::read(&direct).unwrap(), bytes);
    assert_session_reference(&f.runtime, &legacy);
    f.save_path = direct;
    manifest
}

fn assert_session_reference(runtime: &GpuLiveBrainRuntime, saved: &GpuLoadedSaveManifest) {
    let reference = runtime.session_authority().latest_durable_checkpoint().unwrap();
    assert_eq!(reference.checkpoint_tick, saved.save.world.tick);
    assert_eq!(reference.manifest_digest, saved.digest.as_str());
}

#[test]
fn legacy_tail_is_replaced_on_the_first_new_edge_then_appended_normally() {
    let mut f = canonical_runtime(31_124, 1);
    let id = f.organisms[0];
    for _ in 0..8 {
        f.runtime.tick().unwrap();
    }
    save_paused(&mut f);
    f.runtime.request_recovery_sleep(id).unwrap();
    stop_at_submission(&mut f);
    let (source, original) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
    let old = source.load_sleep_transaction_journal(&original).unwrap();
    assert!(old.entries.len() > 1);
    let manifest = load_legacy_copy(&mut f, &source);
    f.runtime.request_recovery_sleep(id).unwrap();
    f.runtime.tick().unwrap();
    drain_completed_sleep_while_paused(&mut f.runtime);
    let first = manifest.load().unwrap();
    assert_eq!(first.authority_generation(), Some(1));
    assert!(first.same_exact_save(&original));
    assert_session_reference(&f.runtime, &first);
    let fresh = manifest.load_sleep_transaction_journal(&first).unwrap();
    assert!(!fresh.entries.is_empty() && fresh.entries.len() < old.entries.len());
    assert!(old.entries.starts_with(&fresh.entries));

    stop_at_submission(&mut f);
    let appended = manifest.load().unwrap();
    assert!(appended.authority_generation() > first.authority_generation());
    assert_eq!(manifest.load_sleep_transaction_journal(&appended).unwrap(), old);
    save_paused(&mut f);
    assert!(manifest.load_sleep_transaction_journal(&manifest.load().unwrap()).unwrap().entries.is_empty());
    assert_eq!(source.load().unwrap(), original);
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

#[test]
fn legacy_completed_recommit_rebinds_only_after_the_real_journal_write() {
    let (mut f, source) = committed_fixture(31_126);
    let original = source.load().unwrap();
    let old = source.load_sleep_transaction_journal(&original).unwrap();
    let receipts = f.runtime.last_memory_compaction_receipts().to_vec();
    let manifest = load_legacy_copy(&mut f, &source);
    f.runtime.tick().unwrap();
    assert_eq!(f.runtime.last_memory_compaction_receipts(), receipts);
    wait_for_exact_publication(&mut f.runtime);
    let first = manifest.load().unwrap();
    assert_eq!(first.authority_generation(), Some(1));
    assert!(first.same_exact_save(&original));
    assert_session_reference(&f.runtime, &first);
    assert_eq!(manifest.load_sleep_transaction_journal(&first).unwrap(), old);
    assert_eq!(source.load().unwrap(), original);
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}

#[test]
fn newborn_reconciliation_waits_for_play_and_survives_rejected_lineage() {
    let mut f = canonical_runtime(31_125, 2);
    let (source, original) = GpuDurableSaveManifest::open_loaded(&f.save_path, &f.asset_root).unwrap();
    // A birth-tick body with no actions may predate its first checkpoint.
    // Keep an exact peer to bind the actual sensor profile of this world.
    let mut birth = original.save.clone();
    assert_eq!(birth.world.tick, Tick::ZERO);
    birth.creatures[1].gpu_brain = None;
    alife_runtime::retain_current_gpu_checkpoint_manifest_entries(&mut birth);
    let path = f.root.join("newborn.json");
    let bytes = serde_json::to_vec_pretty(&birth).unwrap();
    fs::write(&path, &bytes).unwrap();
    let (candidate, initial) = GpuDurableSaveManifest::open_loaded(&path, &f.asset_root).unwrap();
    reject_without_indexed_birth(&mut f, &candidate);
    assert_eq!(fs::read(&path).unwrap(), bytes);
    assert_eq!(source.load().unwrap(), original);
    reload(&mut f.runtime, &candidate).unwrap();
    drain_completed_sleep_while_paused(&mut f.runtime);
    assert_eq!(candidate.load().unwrap(), initial);
    assert!(f.runtime.tick().unwrap().is_empty(), "Play first reserves the missing exact boundary");
    assert_eq!(f.runtime.world_tick_for_test(), Tick::ZERO);
    wait_for_exact_publication(&mut f.runtime);
    let reconciled = candidate.load().unwrap();
    assert_eq!(reconciled.authority_generation(), Some(1));
    assert_eq!(reconciled.save.world.tick, Tick::ZERO);
    assert_eq!(reconciled.save.creatures.len(), 2);
    assert!(reconciled.save.creatures.iter().all(|c| c.gpu_brain.is_some()));
    assert!(candidate.load_sleep_transaction_journal(&reconciled).unwrap().entries.is_empty());
    assert_eq!(f.runtime.exact_population_capture_metrics_for_test().completed_captures, 1);
    f.runtime.tick().unwrap();
    assert_eq!(f.runtime.world_tick_for_test().raw(), 1);
    assert_eq!(source.load().unwrap(), original);
    drop(f.runtime);
    fs::remove_dir_all(f.root).unwrap();
}
