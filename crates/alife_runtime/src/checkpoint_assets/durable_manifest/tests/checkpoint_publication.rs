//! Checkpoint contention is recoverable only before commit. Recency is
//! secondary only after the live head has been published and verified.
use super::*;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[test]
fn prepared_snapshot_matches_independent_cold_load_and_canonical_anchor() {
    use alife_core::{FoundationWeightAsset, SensorProfile};
    use alife_world::{
        create_canonical_new_game,
        persistence::{persist_creature_lifetime_state_asset, CreatureLifetimeStateAsset},
        CanonicalNewGameConfig,
    };
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let path = root.join("staged.json");
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let game = create_canonical_new_game(&CanonicalNewGameConfig::phase3(73_131, 4).unwrap(), &foundation).unwrap();
    let mut save = PortableSaveFile::from_headless_world(
        "staged-residents",
        &game.world,
        RuntimeConfig::deterministic_default(game.world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        game.creatures,
    )
    .unwrap();
    let state = CreatureLifetimeStateAsset {
        schema_version: 1,
        organism_id: save.creatures[0].organism_id,
        memory_records: Vec::new(),
        lifetime_weight_values: Vec::new(),
    };
    let (reference, entry) = persist_creature_lifetime_state_asset(root, &state).unwrap();
    save.assets.entries.push(entry);
    save.creatures[0].lifetime_state_asset = Some(reference);
    for generation in 1..=2 {
        let (durable, published) = GpuDurableSaveManifest::publish_snapshot_loaded(&path, root, &save).unwrap();
        let cold = durable.load().unwrap();
        assert_eq!(published, cold);
        assert_eq!(published.authority_generation(), Some(generation));
        assert_eq!(published.save, save);
        assert_eq!(PortableSaveFile::from_json_file(&path).unwrap(), save);
        assert_eq!(published.exact_save_anchor_digest().unwrap(), PortableAssetDigest::for_pretty_json(&save).unwrap());
        let pointer = published.authority.generation().unwrap();
        assert_eq!(fs::read(root.join(&pointer.save.file_name)).unwrap(), serde_json::to_vec_pretty(&save).unwrap());
        assert_eq!(
            durable.load_sleep_transaction_journal(&published).unwrap(),
            GpuSleepTransactionJournalV2::empty(&cold).unwrap()
        );
    }
}

#[test]
fn prepared_snapshot_reopen_rolls_back_same_length_save_journal_or_asset_damage() {
    use alife_world::persistence::{AssetKind, AssetManifestEntry, AssetPresence};
    let (root, durable, base) = publication_fixture("prepared-damage");
    let prior = fs::read(durable.save_path()).unwrap();
    let asset = root.join("required.bin");
    let padded_id = format!("prepared-replacement-{}", "a".repeat(70 * 1024));
    let mut next = current_authority_save(&padded_id);
    next.assets.entries.push(AssetManifestEntry {
        asset_id: "required".into(),
        kind: AssetKind::Other,
        relative_path: "required.bin".into(),
        digest: PortableAssetDigest::for_bytes(b"good"),
        presence: AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(4),
        provenance: None,
    });
    fs::write(&asset, b"good").unwrap();
    let (encoded, lease) = durable.encode_replacement(&next).unwrap();
    assert!(encoded.bytes.len() > 64 * 1024, "must span multiple comparison chunks");
    let guard = lock_cas(durable.save_path()).unwrap();
    let journal = GpuSleepTransactionJournalV2::try_new(encoded.digest.0.clone(), next.world.tick, vec![]).unwrap();
    let pointer = durable
        .prepare_authority_generation_profiled(
            &next,
            base.authority.generation(),
            Some(&encoded),
            &journal,
            false,
            &mut Default::default(),
        )
        .unwrap();
    durable.verify_prepared_save(&pointer, &encoded).unwrap();
    let mut bad_size = pointer.clone();
    bad_size.save.size_bytes -= 1;
    assert!(durable.verify_prepared_save(&bad_size, &encoded).is_err());
    let mut bad_digest = pointer.clone();
    bad_digest.save.digest = PortableAssetDigest::for_bytes(b"other");
    assert!(durable.verify_prepared_save(&bad_digest, &encoded).is_err());
    let exact = Arc::new(
        GpuExactSave::new(GpuDurableSaveManifest::decode_authority_save(&pointer, &encoded.bytes).unwrap()).unwrap(),
    );
    exact.save.validate_with_asset_root(durable.asset_root()).unwrap();
    durable.read_authority_journal(&pointer, &exact).unwrap();
    let save_artifact = root.join(&pointer.save.file_name);
    let journal_artifact = root.join(&pointer.journal.file_name);
    let save_original = fs::read(&save_artifact).unwrap();
    let mut save_chunk2_valid_json = save_original.clone();
    // Change a valid byte past the first read, independent of the save's field order.
    let chunk2_idx = save_chunk2_valid_json
        .windows(32)
        .enumerate()
        .skip(64 * 1024)
        .find_map(|(at, bytes)| (bytes == [b'a'; 32]).then_some(at))
        .unwrap();
    save_chunk2_valid_json[chunk2_idx] = b'b';
    assert!(PortableSaveFile::from_json_str(std::str::from_utf8(&save_chunk2_valid_json).unwrap()).is_ok());
    let mut save_eof_trailing = save_original;
    save_eof_trailing.push(b' ');
    assert_eq!(PortableSaveFile::from_json_str(std::str::from_utf8(&save_eof_trailing).unwrap()).unwrap(), next);
    let mut journal_damaged = fs::read(&journal_artifact).unwrap();
    journal_damaged[0] ^= 1;
    let mut asset_damaged = fs::read(&asset).unwrap();
    asset_damaged[0] ^= 1;
    // Damage one independently stored input after preparation. Both precommit
    // and the rollback boundary must report the specific damaged artifact.
    let cases = [
        (&save_artifact, save_chunk2_valid_json, "GPU checkpoint authority save artifact mismatch"),
        (&save_artifact, save_eof_trailing, "GPU checkpoint authority save artifact mismatch"),
        (&journal_artifact, journal_damaged, "GPU checkpoint authority journal artifact mismatch"),
        (&asset, asset_damaged, "digest mismatch"),
    ];
    for (file, damaged, expected_reason) in cases {
        let original = fs::read(file).unwrap();
        fs::write(file, damaged).unwrap();
        let rejected = durable.commit_authority_pointer(&next, &pointer, &encoded).unwrap_err();
        assert!(!matches!(rejected, GameAppShellError::GpuCheckpointAuthorityPostCommitValidation { .. }));
        assert!(rejected.to_string().contains(expected_reason), "unexpected precommit error: {rejected}");
        assert_eq!(fs::read(durable.save_path()).unwrap(), prior);
        let result = durable.commit_prevalidated_authority_pointer_profiled(
            &exact,
            &pointer,
            false,
            &mut Default::default(),
            AuthorityReopen::PreparedSave(&encoded),
        );
        match result {
            Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation {
                committed_generation: 2,
                last_known_good_generation: 1,
                rollback_verified: true,
                message,
            }) => assert!(message.contains(expected_reason), "unexpected reopen error: {message}"),
            other => panic!("expected verified gen-2->gen-1 rollback for {expected_reason}, got {other:?}"),
        }
        assert_eq!(fs::read(durable.save_path()).unwrap(), prior);
        assert_eq!(durable.load().unwrap(), base);
        fs::write(file, original).unwrap();
    }
    let committed = durable
        .commit_prevalidated_authority_pointer_profiled(
            &exact,
            &pointer,
            false,
            &mut Default::default(),
            AuthorityReopen::PreparedSave(&encoded),
        )
        .unwrap();
    assert_eq!(committed.authority_generation(), Some(2));
    assert_eq!(durable.load().unwrap(), committed);
    drop(committed);
    drop(guard);
    drop(lease);
    drop(base);
    alife_storage::remove_dir_all(root).unwrap();
}

#[test]
fn prepared_snapshot_fresh_and_legacy_promotion_rollback_and_commit() {
    // A failed first publication must remove the newly created public manifest.
    {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = fs::canonicalize(scratch.path()).unwrap();
        let save_path = root.join("fresh.json");
        let fresh = current_authority_save("fresh-gen1");
        let durable = GpuDurableSaveManifest {
            _output_budget: alife_storage::budget_for(&save_path).unwrap(),
            save_path: save_path.clone(),
            asset_root: root.clone(),
            requested_reparse_free: true,
            owned_reclaim: None,
        };
        let (encoded, lease) = durable.encode_replacement(&fresh).unwrap();
        let guard = lock_cas(&save_path).unwrap();
        let journal =
            GpuSleepTransactionJournalV2::try_new(encoded.digest.0.clone(), fresh.world.tick, vec![]).unwrap();
        let pointer = durable
            .prepare_authority_generation_profiled(
                &fresh,
                None,
                Some(&encoded),
                &journal,
                false,
                &mut Default::default(),
            )
            .unwrap();
        let exact = Arc::new(
            GpuExactSave::new(GpuDurableSaveManifest::decode_authority_save(&pointer, &encoded.bytes).unwrap())
                .unwrap(),
        );
        let save_artifact = root.join(&pointer.save.file_name);
        let mut damaged = fs::read(&save_artifact).unwrap();
        damaged.push(b' ');
        fs::write(&save_artifact, damaged).unwrap();
        let result = durable.commit_prevalidated_authority_pointer_profiled(
            &exact,
            &pointer,
            false,
            &mut Default::default(),
            AuthorityReopen::PreparedSave(&encoded),
        );
        match result {
            Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation {
                committed_generation: 1,
                last_known_good_generation: 0,
                rollback_verified: true,
                message,
            }) => assert!(
                message.contains("GPU checkpoint authority save artifact mismatch"),
                "unexpected reopen error: {message}"
            ),
            other => panic!("expected verified gen-1->gen-0 rollback, got {other:?}"),
        }
        assert!(!save_path.exists());
        drop(guard);
        drop(lease);
    }

    // A failed upgrade must restore the compact legacy file byte for byte.
    // A clean journal publication can then promote it.
    {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = fs::canonicalize(scratch.path()).unwrap();
        let legacy_path = root.join("legacy.json");
        let legacy_save = current_authority_save("legacy-compact-promo");
        let legacy_bytes = serde_json::to_vec(&legacy_save).unwrap();
        assert_ne!(legacy_bytes, serde_json::to_vec_pretty(&legacy_save).unwrap());
        fs::write(&legacy_path, &legacy_bytes).unwrap();
        let (durable, base) = GpuDurableSaveManifest::open_loaded(&legacy_path, &root).unwrap();
        assert_eq!(base.authority_generation(), None);
        let journal = GpuSleepTransactionJournalV2::empty(&base).unwrap();
        {
            let encoded = EncodedArtifact::new(&base.save).unwrap();
            let guard = lock_cas(&legacy_path).unwrap();
            let pointer = durable
                .prepare_authority_generation_profiled(
                    &base.save,
                    None,
                    Some(&encoded),
                    &journal,
                    false,
                    &mut Default::default(),
                )
                .unwrap();
            let exact = Arc::new(
                GpuExactSave::new(GpuDurableSaveManifest::decode_authority_save(&pointer, &encoded.bytes).unwrap())
                    .unwrap(),
            );
            let save_artifact = root.join(&pointer.save.file_name);
            let original = fs::read(&save_artifact).unwrap();
            let mut damaged = original.clone();
            damaged[0] ^= 1;
            fs::write(&save_artifact, damaged).unwrap();
            let result = durable.commit_prevalidated_authority_pointer_profiled(
                &exact,
                &pointer,
                false,
                &mut Default::default(),
                AuthorityReopen::PreparedSave(&encoded),
            );
            match result {
                Err(GameAppShellError::GpuCheckpointAuthorityPostCommitValidation {
                    committed_generation: 1,
                    last_known_good_generation: 0,
                    rollback_verified: true,
                    message,
                }) => assert!(
                    message.contains("GPU checkpoint authority save artifact mismatch"),
                    "unexpected reopen error: {message}"
                ),
                other => panic!("expected verified legacy->gen-1 rollback, got {other:?}"),
            }
            assert_eq!(fs::read(&legacy_path).unwrap(), legacy_bytes);
            assert_eq!(durable.load().unwrap(), base);
            fs::write(&save_artifact, original).unwrap();
            drop(guard);
        }
        let promoted = durable.publish_sleep_transaction_journal_profiled(&base, &journal, false).unwrap().published;
        assert_eq!(promoted.authority_generation(), Some(1));
        assert_eq!(promoted.save, legacy_save);
        assert_eq!(durable.load().unwrap(), promoted);
    }
}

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
