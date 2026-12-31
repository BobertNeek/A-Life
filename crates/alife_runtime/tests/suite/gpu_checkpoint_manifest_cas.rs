//! Durable GPU checkpoint publication and compare-and-swap tests.
use std::fs;

use alife_core::{
    BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity, OrganismId, Tick, Vec3f,
};
use alife_runtime::{GpuDurableSaveManifest, GpuRuntimeError, GpuSaveManifestCasOutcome, GpuSleepTransactionJournalV2};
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
    let record = WorldOrganismRecord::newborn(
        organism_id,
        world.entity_id("authority-fixture-agent").unwrap(),
        genome,
        phenotype,
        Tick::ZERO,
    )
    .unwrap();
    world.register_organism_record(record).unwrap();
    PortableSaveFile::from_headless_world(
        save_id,
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn save_manifest_compare_and_swap_is_atomic_idempotent_and_conflict_typed() {
    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let save_path = root.path().join("tiny_save.json");
    fs::write(&save_path, serde_json::to_vec_pretty(&current_organism_save("gpu-cas-base")).unwrap()).unwrap();
    let durable = GpuDurableSaveManifest::open(&save_path, root.path()).unwrap();
    let loaded = durable.load().unwrap();
    assert_eq!(loaded.authority_generation(), None);
    let mut replacement = loaded.save.clone();
    replacement.save_id = "gpu-cas-replacement".to_string();

    let (first, committed) = durable.compare_and_swap_loaded(&loaded.digest, &replacement).unwrap();
    let replacement_digest = match first {
        GpuSaveManifestCasOutcome::Replaced { replacement_digest } => replacement_digest,
        other => panic!("first CAS must replace, got {other:?}"),
    };
    let published = durable.load().unwrap();
    assert_eq!(published, committed);
    assert_eq!(published.save, replacement);
    assert_eq!(published.authority_generation(), Some(1));

    let (retry, existing) = durable.compare_and_swap_loaded(&loaded.digest, &replacement).unwrap();
    assert_eq!(existing, published);
    assert_eq!(retry, GpuSaveManifestCasOutcome::AlreadyApplied { replacement_digest });

    let mut conflicting = replacement.clone();
    conflicting.save_id = "gpu-cas-conflict".to_string();
    assert!(matches!(
        durable.compare_and_swap(&loaded.digest, &conflicting),
        Err(GpuRuntimeError::GpuCheckpointManifestConflict { .. })
    ));
}

#[test]
fn journal_generations_advance_while_exact_save_stays_stable_and_tampering_fails() {
    let root = alife_storage::TemporaryDirectory::new().unwrap();
    let save_path = root.path().join("current.json");
    let save = current_organism_save("journal-generation-anchor");
    let expected_anchor = PortableAssetDigest::for_bytes(&serde_json::to_vec_pretty(&save).unwrap());
    let first = GpuDurableSaveManifest::publish_snapshot(&save_path, root.path(), &save).unwrap();
    let durable = GpuDurableSaveManifest::open(&save_path, root.path()).unwrap();
    let anchor = first.exact_save_anchor_digest().unwrap().0;
    assert_eq!(anchor, expected_anchor.0);
    let save_bytes_before = fs::read(&save_path).unwrap();

    let journal_one = GpuSleepTransactionJournalV2::empty(&first).unwrap();
    durable.publish_sleep_transaction_journal(&first, &journal_one).unwrap();
    let second = durable.load().unwrap();
    assert_eq!(first.authority_generation(), Some(1));
    assert_eq!(second.authority_generation(), Some(2));
    assert_eq!(second.save, first.save);
    assert_ne!(second.digest, first.digest);
    assert_eq!(fs::read(&save_path).unwrap(), save_bytes_before);
    assert!(matches!(
        durable.publish_sleep_transaction_journal(&first, &journal_one),
        Err(GpuRuntimeError::GpuCheckpointManifestConflict { .. })
    ));

    let journal_two = GpuSleepTransactionJournalV2::empty(&second).unwrap();
    durable.publish_sleep_transaction_journal(&second, &journal_two).unwrap();
    let third = durable.load().unwrap();
    assert_eq!(third.authority_generation(), Some(3));
    assert_eq!(durable.load_sleep_transaction_journal(&third).unwrap().exact_base_manifest_digest, anchor);

    // Tampered journal or save must fail closed.
    let journal_path = save_path.with_file_name(".current.json.sleep-journal-v2.json");
    let orig_journal = fs::read(&journal_path).unwrap();
    fs::write(&journal_path, b"tampered journal").unwrap();
    assert!(GpuDurableSaveManifest::open(&save_path, root.path()).is_err());
    fs::write(&journal_path, &orig_journal).unwrap();
    assert!(GpuDurableSaveManifest::open(&save_path, root.path()).is_ok());

    fs::write(&save_path, b"tampered save").unwrap();
    assert!(GpuDurableSaveManifest::open(&save_path, root.path()).is_err());
    let _ = current_save("unused-helper-smoke");
}
