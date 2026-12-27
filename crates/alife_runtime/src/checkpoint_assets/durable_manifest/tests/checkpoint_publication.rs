//! Checkpoint contention is recoverable only before commit. Recency is
//! secondary only after the live head has been published and verified.
use super::*;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn backdate(path: &Path) -> SystemTime {
    let then = UNIX_EPOCH + Duration::from_secs(1_600_000_000);
    OpenOptions::new().write(true).open(path).unwrap().set_modified(then).unwrap();
    fs::metadata(path).unwrap().modified().unwrap()
}

#[test]
fn checkpoint_cas_keeps_ordinary_validation_retry_and_rollback() {
    let (root, durable, first) = publication_fixture("checkpoint-cas");
    let edit = current_authority_save("checkpoint-edit");
    let (outcome, published) = durable.compare_and_swap_loaded_for_checkpoint(&first.digest, &edit).unwrap().unwrap();
    assert!(matches!(outcome, GpuSaveManifestCasOutcome::Replaced { .. }));
    assert_eq!(durable.load().unwrap(), published);
    let older = backdate(durable.save_path());
    let (outcome, retry) = durable.compare_and_swap_loaded_for_checkpoint(&first.digest, &edit).unwrap().unwrap();
    assert!(matches!(outcome, GpuSaveManifestCasOutcome::AlreadyApplied { .. }));
    assert_eq!(retry, published);
    assert_eq!(fs::metadata(durable.save_path()).unwrap().modified().unwrap(), older);
    let prior = fs::read(durable.save_path()).unwrap();
    assert!(durable.complete_manual_save_for_checkpoint(durable.save_path(), &retry).unwrap().is_none());
    assert!(fs::metadata(durable.save_path()).unwrap().modified().unwrap() > older);
    assert_eq!(fs::read(durable.save_path()).unwrap(), prior);

    let next = current_authority_save("checkpoint-next");
    assert!(matches!(
        durable.compare_and_swap_loaded_for_checkpoint(&first.digest, &next),
        Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
    ));
    set_authority_test_failure(AuthorityTestFailureStage::Reopen);
    assert!(matches!(
        durable.compare_and_swap_loaded_for_checkpoint(&published.digest, &next),
        Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation { rollback_verified: true, .. })
    ));
    assert_eq!(durable.load().unwrap(), published);
    alife_storage::remove_dir_all(root).unwrap();
}

#[test]
fn restored_retirement_requires_the_selected_generation_and_a_nonempty_verified_tail() {
    let (root, durable, first) = publication_fixture("checkpoint-retirement");
    let empty = GpuSleepTransactionJournalV2::empty(&first).unwrap();
    let newer = durable.publish_sleep_transaction_journal_profiled(&first, &empty, false).unwrap().published;
    let prior = fs::read(durable.save_path()).unwrap();
    let pending = Some((1, empty.journal_digest));
    let edit = current_authority_save("checkpoint-retirement-edit");
    for replacement in [&first.save, &edit] {
        // Even a writer that started with an empty journal must reject a
        // newer authority over the same exact bytes.
        for tail in [None, pending] {
            assert!(matches!(
                durable.compare_and_swap_checkpoint_with_restore(&first.digest, replacement, tail),
                Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
            ));
        }
        for missing in [pending, Some((0, empty.journal_digest))] {
            assert!(durable.compare_and_swap_checkpoint_with_restore(&newer.digest, replacement, missing).is_err());
        }
    }
    assert_eq!(fs::read(durable.save_path()).unwrap(), prior);
    let (outcome, live) =
        durable.compare_and_swap_checkpoint_with_restore(&newer.digest, &newer.save, None).unwrap().unwrap();
    assert!(matches!(outcome, GpuSaveManifestCasOutcome::AlreadyApplied { .. }));
    assert_eq!(live, newer);
    // Ordinary idempotent retries still return the actual head, without
    // rewriting it or acquiring authority over a rollback journal.
    let (outcome, retry) = durable.compare_and_swap_loaded_for_checkpoint(&first.digest, &newer.save).unwrap().unwrap();
    assert!(matches!(outcome, GpuSaveManifestCasOutcome::AlreadyApplied { .. }));
    assert_eq!(retry, newer);
    assert_eq!(durable.load().unwrap(), newer);
    alife_storage::remove_dir_all(root).unwrap();
}

#[test]
fn journal_commit_reuses_the_checkpoint_guard_through_reopen_and_rollback() {
    let (root, durable, first) = publication_fixture("checkpoint-guarded-retirement");
    let contender = OpenOptions::new().read(true).write(true).open(root.join(PUBLISH_LOCK)).unwrap();
    let guard = lock_cas(durable.save_path()).unwrap();
    let current = durable.load().unwrap();
    let empty = GpuSleepTransactionJournalV2::empty(&current).unwrap();
    let commit = || durable.publish_validated_journal_under_lock(&guard, &current, &empty, false, Default::default());
    set_authority_test_failure(AuthorityTestFailureStage::Reopen);
    assert!(matches!(
        commit(),
        Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation { rollback_verified: true, .. })
    ));
    assert!(contender.try_lock().is_err());
    assert_eq!(durable.load().unwrap(), first);
    let retired = commit().unwrap().published;
    assert!(contender.try_lock().is_err());
    assert_eq!(retired.authority_generation(), Some(2));
    assert_eq!(retired.authority.generation().unwrap().save, first.authority.generation().unwrap().save);
    assert_eq!(retired, durable.load().unwrap());
    drop(guard);
    contender.try_lock().unwrap();
    drop(contender);
    alife_storage::remove_dir_all(root).unwrap();
}

#[test]
fn checkpoint_completion_rejects_damage_newer_journals_and_uncommitted_copies() {
    let (root, durable, first) = publication_fixture("checkpoint-guard");
    let journal = GpuSleepTransactionJournalV2::empty(&first).unwrap();
    let newer = durable.publish_sleep_transaction_journal_profiled(&first, &journal, false).unwrap().published;
    assert_eq!(first.digest.as_str(), newer.digest.as_str());
    assert_ne!(first.digest, newer.digest);
    let path = durable.save_path();
    let older = backdate(path);
    assert!(matches!(
        durable.complete_manual_save_for_checkpoint(path, &first),
        Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
    ));
    let independent = root.join("independent.json");
    assert!(durable.complete_manual_save_for_checkpoint(&independent, &newer).unwrap().is_none());
    let (_, copy) = GpuDurableSaveManifest::open_loaded(&independent, &root).unwrap();
    assert_eq!(copy.save, newer.save);
    assert_eq!(durable.load().unwrap(), newer);
    assert_eq!(fs::metadata(path).unwrap().modified().unwrap(), older);
    let copy = root.join("copy.json");
    fs::write(&copy, b"broken").unwrap();
    assert!(durable.complete_manual_save_for_checkpoint(&copy, &newer).is_err());
    assert_eq!(fs::read(&copy).unwrap(), b"broken");
    assert!(durable.complete_manual_save_for_checkpoint(&root.join(PUBLISH_LOCK), &newer).is_err());

    let journal = root.join(&newer.authority.generation().unwrap().journal.file_name);
    let bytes = fs::read(&journal).unwrap();
    fs::write(&journal, b"damaged").unwrap();
    assert!(durable.complete_manual_save_for_checkpoint(path, &newer).is_err());
    fs::write(journal, bytes).unwrap();
    assert_eq!(durable.load().unwrap(), newer);
    fs::write(path, b"corrupt public pointer").unwrap();
    assert!(durable.complete_manual_save_for_checkpoint(path, &newer).is_err());
    alife_storage::remove_file(path).unwrap();
    assert!(durable.complete_manual_save_for_checkpoint(path, &newer).is_err());
    assert!(!path.exists());
    alife_storage::remove_dir_all(root).unwrap();
}

#[test]
fn only_windows_sharing_and_lock_violations_qualify() {
    for code in [2, 5, 32, 33, 112, 123] {
        let error = std::io::Error::from_raw_os_error(code);
        assert_eq!(windows_lock_contention(&error), cfg!(windows) && (code == 32 || code == 33));
    }
}

#[cfg(windows)]
fn hold(path: &Path, sharing: u32) -> fs::File {
    use std::os::windows::fs::OpenOptionsExt;
    OpenOptions::new().read(true).share_mode(sharing).open(path).unwrap()
}

#[cfg(windows)]
#[test]
fn denied_publication_lock_defers_only_a_verified_unchanged_base() {
    let (root, durable, first) = publication_fixture("checkpoint-contention");
    let journal = GpuSleepTransactionJournalV2::empty(&first).unwrap();
    let base = durable.publish_sleep_transaction_journal_profiled(&first, &journal, false).unwrap().published;
    let edit = current_authority_save("checkpoint-contention-edit");
    let prior = fs::read(durable.save_path()).unwrap();
    let held = hold(&root.join(PUBLISH_LOCK), 0);
    let warning = durable.complete_manual_save_for_checkpoint(durable.save_path(), &base).unwrap().unwrap();
    assert!(windows_lock_contention(&warning));
    assert!(durable.compare_and_swap_loaded_for_checkpoint(&base.digest, &edit).unwrap().is_none());
    let mut invalid = edit.clone();
    invalid.save_id.clear();
    assert!(durable.compare_and_swap_loaded_for_checkpoint(&base.digest, &invalid).is_err());
    assert!(durable.compare_and_swap_loaded(&base.digest, &edit).is_err());
    assert!(durable.compare_and_swap(&base.digest, &edit).is_err());
    assert!(matches!(
        durable.compare_and_swap_loaded_for_checkpoint(&first.digest, &base.save),
        Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
    ));
    assert!(matches!(
        durable.complete_manual_save_for_checkpoint(durable.save_path(), &first),
        Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
    ));
    assert!(durable.complete_manual_save_for_checkpoint(&root.join("copy.json"), &base).is_err());
    assert!(!root.join("copy.json").exists());
    let journal_file = root.join(&base.authority.generation().unwrap().journal.file_name);
    let unreadable = hold(&journal_file, 0);
    assert!(durable.compare_and_swap_loaded_for_checkpoint(&base.digest, &edit).is_err());
    // The public pointer proves a conflict even if its journal cannot open.
    assert!(matches!(
        durable.complete_manual_save_for_checkpoint(durable.save_path(), &first),
        Err(GameAppShellError::GpuCheckpointManifestConflict { .. })
    ));
    drop(unreadable);
    let bytes = fs::read(&journal_file).unwrap();
    fs::write(&journal_file, b"damaged").unwrap();
    assert!(durable.compare_and_swap_loaded_for_checkpoint(&base.digest, &edit).is_err());
    assert!(durable.complete_manual_save_for_checkpoint(durable.save_path(), &base).is_err());
    fs::write(journal_file, bytes).unwrap();
    assert_eq!(fs::read(durable.save_path()).unwrap(), prior);
    drop(held);
    let (_, published) = durable.compare_and_swap_loaded_for_checkpoint(&base.digest, &edit).unwrap().unwrap();
    assert_eq!(durable.load().unwrap(), published);
    assert_eq!(published.save, edit);
    alife_storage::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn checkpoint_deferral_checks_legacy_journal_and_cannot_mask_a_blocked_copy() {
    let (root, live, published) = publication_fixture("checkpoint-legacy");
    let dest = root.join("legacy.json");
    fs::write(&dest, serde_json::to_vec_pretty(&published.save).unwrap()).unwrap();
    let (legacy, loaded) = GpuDurableSaveManifest::open_loaded(&dest, &root).unwrap();
    let edit = current_authority_save("legacy-edit");
    let held = hold(&root.join(PUBLISH_LOCK), 0);
    assert!(legacy.compare_and_swap_loaded_for_checkpoint(&loaded.digest, &edit).unwrap().is_none());
    assert!(legacy.compare_and_swap_checkpoint_with_restore(&loaded.digest, &edit, None).unwrap().is_none());
    fs::write(legacy.sleep_journal_path().unwrap(), b"damaged").unwrap();
    assert!(legacy.compare_and_swap_loaded_for_checkpoint(&loaded.digest, &edit).is_err());
    assert!(legacy.compare_and_swap_checkpoint_with_restore(&loaded.digest, &edit, None).is_err());
    drop(held);
    for replacement in [&loaded.save, &edit] {
        assert!(legacy.compare_and_swap_checkpoint_with_restore(&loaded.digest, replacement, None).is_err());
    }
    let blocked = hold(&dest, 0);
    assert!(live.complete_manual_save_for_checkpoint(&dest, &published).is_err());
    drop(blocked);
    assert_eq!(legacy.load().unwrap(), loaded);
    assert_eq!(live.load().unwrap(), published);
    alife_storage::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn blocked_live_pointer_read_or_timestamp_is_only_a_postcommit_warning() {
    use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;
    let (root, durable, published) = publication_fixture("checkpoint-recency");
    let path = durable.save_path();
    let older = backdate(path);
    let next = current_authority_save("checkpoint-next");
    for sharing in [0, FILE_SHARE_READ] {
        let held = hold(path, sharing);
        let warning = durable.complete_manual_save_for_checkpoint(path, &published).unwrap().unwrap();
        assert!(windows_lock_contention(&warning));
        assert!(durable.complete_manual_save(path, &published).is_err());
        if sharing == 0 {
            // A sharing denial on the pointer cannot be classified as a
            // precommit lock denial.
            assert!(durable.compare_and_swap_loaded_for_checkpoint(&published.digest, &next).is_err());
        }
        drop(held);
        assert_eq!(fs::metadata(path).unwrap().modified().unwrap(), older);
        assert_eq!(durable.load().unwrap(), published);
    }
    assert!(durable.complete_manual_save_for_checkpoint(path, &published).unwrap().is_none());
    assert!(fs::metadata(path).unwrap().modified().unwrap() > older);
    alife_storage::remove_dir_all(root).unwrap();
}
