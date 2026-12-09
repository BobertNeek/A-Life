//! Durable GPU checkpoint publication and compare-and-swap tests.
use std::{fs, path::Path};

use alife_core::{
    BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity, OrganismId,
    Tick, Vec3f,
};
use alife_runtime::{
    GpuDurableSaveManifest, GpuRuntimeError, GpuSaveManifestCasOutcome,
    GpuSleepTransactionJournalV2,
};
use alife_world::{
    persistence::{AssetManifest, PortableAssetDigest, PortableSaveFile, RuntimeConfig},
    HeadlessScenarioBuilder, WorldOrganismRecord,
};

fn current_save(save_id: &str) -> PortableSaveFile {
    let world = HeadlessScenarioBuilder::new(73_127)
        .food("authority-fixture-food", alife_core::Vec3f::ZERO, 0.25)
        .build()
        .unwrap();
    PortableSaveFile::from_headless_world(
        save_id,
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap()
}

fn current_organism_save(save_id: &str) -> PortableSaveFile {
    let organism_id = OrganismId(1);
    let mut world = HeadlessScenarioBuilder::new(73_127)
        .agent("authority-fixture-agent", organism_id, Vec3f::ZERO)
        .food("authority-fixture-food", Vec3f::new(1.0, 0.0, 0.0), 0.25)
        .build()
        .unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        73_128,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    assert!(!phenotype.chemistry.biochemical.reactions().is_empty());
    let record = WorldOrganismRecord::newborn(
        organism_id,
        world.entity_id("authority-fixture-agent").unwrap(),
        genome,
        phenotype,
        Tick::ZERO,
    )
    .unwrap();
    world.register_organism_record(record).unwrap();
    let save = PortableSaveFile::from_headless_world(
        save_id,
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(save.world.organism_records.as_ref().unwrap().len(), 1);
    save
}

fn authority_artifact_names(save_path: &Path) -> (String, String, u64) {
    let value: serde_json::Value = serde_json::from_slice(&fs::read(save_path).unwrap()).unwrap();
    let authority = &value["gpu_checkpoint_authority"];
    (
        authority["save"]["file_name"].as_str().unwrap().to_string(),
        authority["journal"]["file_name"]
            .as_str()
            .unwrap()
            .to_string(),
        authority["generation"].as_u64().unwrap(),
    )
}

#[test]
fn save_manifest_compare_and_swap_is_atomic_idempotent_and_conflict_typed() {
    let root = std::env::temp_dir().join(format!("alife-gpu-save-cas-{}", std::process::id()));
    if root.exists() {
        fs::remove_dir_all(&root).unwrap();
    }
    fs::create_dir_all(&root).unwrap();
    // Exercise legacy direct-manifest admission with a current valid world,
    // then require CAS to publish the replacement through generation authority.
    fs::write(
        root.join("tiny_save.json"),
        serde_json::to_vec_pretty(&current_organism_save("gpu-cas-base")).unwrap(),
    )
    .unwrap();
    let durable = GpuDurableSaveManifest::open(root.join("tiny_save.json"), &root).unwrap();
    let loaded = durable.load().unwrap();
    assert_eq!(loaded.authority_generation(), None);
    let mut replacement = loaded.save.clone();
    replacement.save_id = "gpu-cas-replacement".to_string();

    let first = durable
        .compare_and_swap(&loaded.digest, &replacement)
        .unwrap();
    let replacement_digest = match first {
        GpuSaveManifestCasOutcome::Replaced { replacement_digest } => replacement_digest,
        other => panic!("first CAS must replace, got {other:?}"),
    };
    let published = durable.load().unwrap();
    assert_eq!(published.save, replacement);
    assert_eq!(published.authority_generation(), Some(1));

    assert_eq!(
        durable
            .compare_and_swap(&loaded.digest, &replacement)
            .unwrap(),
        GpuSaveManifestCasOutcome::AlreadyApplied {
            replacement_digest: replacement_digest.clone(),
        }
    );

    let mut conflicting = replacement.clone();
    conflicting.save_id = "gpu-cas-conflict".to_string();
    assert!(matches!(
        durable.compare_and_swap(&loaded.digest, &conflicting),
        Err(GpuRuntimeError::GpuCheckpointManifestConflict { .. })
    ));

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn exact_save_and_reset_journal_have_one_authority_commit_point() {
    let root = std::env::temp_dir().join(format!(
        "alife-gpu-save-journal-authority-{}",
        std::process::id()
    ));
    if root.exists() {
        fs::remove_dir_all(&root).unwrap();
    }
    fs::create_dir_all(&root).unwrap();
    let save_path = root.join("tiny_save.json");
    GpuDurableSaveManifest::publish_snapshot(&save_path, &root, &current_save("base")).unwrap();
    let durable = GpuDurableSaveManifest::open(&save_path, &root).unwrap();
    let loaded = durable.load().unwrap();
    let mut replacement = loaded.save.clone();
    replacement.save_id = "generation-backed-replacement".to_string();

    // A legacy sidecar destination that cannot be replaced models the old
    // save-first/journal-second crash seam. A generation-backed publication
    // must make a self-consistent pair authoritative through one pointer and
    // must not depend on this independently visible legacy path.
    let legacy_journal = root.join(".tiny_save.json.sleep-journal-v2.json");
    if legacy_journal.exists() {
        if legacy_journal.is_dir() {
            fs::remove_dir_all(&legacy_journal).unwrap();
        } else {
            fs::remove_file(&legacy_journal).unwrap();
        }
    }
    fs::create_dir(&legacy_journal).unwrap();

    durable
        .compare_and_swap(&loaded.digest, &replacement)
        .unwrap();
    let published = durable.load().unwrap();
    assert_eq!(published.save, replacement);
    let reset = durable.load_sleep_transaction_journal(&published).unwrap();
    assert!(reset.entries.is_empty());
    assert_eq!(
        reset.exact_base_manifest_digest,
        published.exact_save_anchor_digest().unwrap().0
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn journal_generations_advance_while_the_exact_save_anchor_stays_stable() {
    let root = std::env::temp_dir().join(format!(
        "alife-gpu-journal-generation-anchor-{}",
        std::process::id()
    ));
    if root.exists() {
        fs::remove_dir_all(&root).unwrap();
    }
    fs::create_dir_all(&root).unwrap();
    let save_path = root.join("current.json");
    let mut historical_save = current_organism_save("journal-generation-anchor");
    // Complete registries from before the external-actor seal must retain their
    // exact serialized anchor when loading and publishing journal generations.
    historical_save.world.external_actor_ids = None;
    let historical_anchor =
        PortableAssetDigest::for_bytes(&serde_json::to_vec_pretty(&historical_save).unwrap());
    let first =
        GpuDurableSaveManifest::publish_snapshot(&save_path, &root, &historical_save).unwrap();
    let durable = GpuDurableSaveManifest::open(&save_path, &root).unwrap();
    let anchor = first.exact_save_anchor_digest().unwrap().0;
    assert_eq!(first.save.world.external_actor_ids, None);
    assert_eq!(anchor, historical_anchor.0);
    let save_artifact_count = || {
        fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".current.json.save-g")
            })
            .count()
    };
    let exact_save_artifacts_before = save_artifact_count();

    let journal_one = GpuSleepTransactionJournalV2::empty(&first).unwrap();
    durable
        .publish_sleep_transaction_journal(&first, &journal_one)
        .unwrap();
    let second = durable.load().unwrap();
    assert_eq!(first.authority_generation(), Some(1));
    assert_eq!(second.authority_generation(), Some(2));
    assert_eq!(second.save, first.save);
    assert_ne!(second.digest, first.digest);
    assert!(matches!(
        durable.publish_sleep_transaction_journal(&first, &journal_one),
        Err(GpuRuntimeError::GpuCheckpointManifestConflict { .. })
    ));
    assert_eq!(
        save_artifact_count(),
        exact_save_artifacts_before,
        "a journal-only generation must reuse the immutable exact-save artifact"
    );
    assert_eq!(second.exact_save_anchor_digest().unwrap().0, anchor);
    assert_eq!(
        durable
            .load_sleep_transaction_journal(&second)
            .unwrap()
            .exact_base_manifest_digest,
        anchor
    );

    let journal_two = GpuSleepTransactionJournalV2::empty(&second).unwrap();
    durable
        .publish_sleep_transaction_journal(&second, &journal_two)
        .unwrap();
    let third = durable.load().unwrap();
    assert_eq!(third.authority_generation(), Some(3));
    assert_eq!(
        save_artifact_count(),
        exact_save_artifacts_before,
        "later journal-only generations must keep reusing the exact-save artifact"
    );
    assert_eq!(third.exact_save_anchor_digest().unwrap().0, anchor);
    assert_eq!(
        durable
            .load_sleep_transaction_journal(&third)
            .unwrap()
            .exact_base_manifest_digest,
        anchor
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn authority_missing_or_tampered_named_artifacts_fail_closed() {
    for (case, tamper_save, remove) in [
        ("missing-save", true, true),
        ("missing-journal", false, true),
        ("tampered-save", true, false),
        ("tampered-journal", false, false),
    ] {
        let root = std::env::temp_dir().join(format!(
            "alife-gpu-authority-tamper-{case}-{}",
            std::process::id()
        ));
        if root.exists() {
            fs::remove_dir_all(&root).unwrap();
        }
        fs::create_dir_all(&root).unwrap();
        let save_path = root.join("current.json");
        GpuDurableSaveManifest::publish_snapshot(
            &save_path,
            &root,
            &current_save("authority-tamper"),
        )
        .unwrap();
        let (save_artifact, journal_artifact, _) = authority_artifact_names(&save_path);
        let target = root.join(if tamper_save {
            save_artifact
        } else {
            journal_artifact
        });
        if remove {
            fs::remove_file(target).unwrap();
        } else {
            fs::write(target, b"tampered authority artifact").unwrap();
        }
        assert!(GpuDurableSaveManifest::open(&save_path, &root).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
