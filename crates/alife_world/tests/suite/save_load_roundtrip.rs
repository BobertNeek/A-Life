use std::fs;

use alife_core::*;
use alife_world::persistence::{
    persist_composite_genetic_birth_assets, persist_creature_lifetime_state_asset, AssetKind, AssetManifest,
    AssetManifestEntry, AssetPresence, CreatureLifetimeMemoryRecord, CreatureLifetimeStateAsset,
    CreatureLifetimeWeightValue, CreatureSaveState, PersistenceError, PortableAssetDigest, PortableSaveFile,
    RuntimeConfig, SavedMind, SavedWeights, P34_ASSET_MANIFEST_SCHEMA, P34_ASSET_MANIFEST_SCHEMA_VERSION,
    P34_SAVE_FILE_SCHEMA, P34_SAVE_FILE_SCHEMA_VERSION,
};
use alife_world::{CreatureAppearanceGenome, HeadlessScenarioBuilder, HeadlessWorld};

use crate::fx;

fn fixture_world() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(4242)
        .agent("agent", OrganismId(1), Vec3f::ZERO)
        .food("berry", Vec3f::new(1.0, 0.0, 0.0), 0.75)
        .hazard("thorn", Vec3f::new(3.0, 0.0, 0.0), 0.4)
        .token("word-food", Vec3f::new(0.0, 2.0, 0.0), 99)
        .build()
        .unwrap()
}

fn fixture_creature() -> CreatureSaveState {
    CreatureSaveState {
        organism_id: OrganismId(1),
        genome_id: GenomeId(17),
        brain_class: BrainScaleTier::Nano512,
        development_tick: Tick::new(3),
        appearance: CreatureAppearanceGenome::default(),
        mind: SavedMind { homeostasis: HomeostaticSnapshot::baseline(Tick::new(3)) },
        weights: SavedWeights { generated_weight_asset_id: Some("tiny-generated-weights".into()) },
        composite_genetics: None,
        lifetime_state_asset: None,
        gpu_brain: None,
    }
}

fn manifest_entry(
    asset_id: &str,
    kind: AssetKind,
    relative_path: &str,
    digest: PortableAssetDigest,
    presence: AssetPresence,
    size_bytes: Option<u64>,
    provenance: Option<&str>,
) -> AssetManifestEntry {
    AssetManifestEntry {
        asset_id: asset_id.into(),
        kind,
        relative_path: relative_path.into(),
        digest,
        presence,
        schema_version: 1,
        size_bytes,
        provenance: provenance.map(str::to_string),
    }
}

fn fixture_manifest() -> AssetManifest {
    AssetManifest {
        schema: P34_ASSET_MANIFEST_SCHEMA.into(),
        schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
        entries: vec![manifest_entry(
            "tiny-generated-weights",
            AssetKind::GeneratedWeights,
            "assets/optional_tiny_weights.json",
            PortableAssetDigest("fnv1a64:0000000000000001".into()),
            AssetPresence::Optional,
            None,
            Some("optional fixture reference only"),
        )],
    }
}

#[test]
fn composite_genome_foundation_and_nonzero_lifetime_state_survive_portable_restore() {
    let profile = SensorProfile::GroundedObjectSlotsV1;
    let root = fx::temp_root("alife_p34_tests", &format!("composite-genetic-restore-{}", profile.raw()));
    let id =
        FoundationGeneticIdentity::new(0x4E32_3034_385F_5631, 1, 0x4E32_3034_385F_FA11, BrainCapacityClass::N2048_ID)
            .unwrap();
    let genome = CreatureGenome::early_mammal_founder(0xE10_501, id).unwrap();
    let foundation = FoundationWeightAsset::builtin_n2048_v1(profile).unwrap();
    let expressed = genome.express().unwrap();
    let dev =
        expressed.development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks))).unwrap();
    let expected = PhenotypeCompiler::compile_from_foundation_asset(
        &expressed.brain_genome,
        &BrainCapacityClass::n2048(),
        &dev,
        profile,
        &foundation,
    )
    .unwrap();
    let (composite_ref, mut entries) =
        persist_composite_genetic_birth_assets(&root, &genome, &foundation, expected.phenotype_hash()).unwrap();
    let lifetime_state = CreatureLifetimeStateAsset {
        schema_version: 1,
        organism_id: OrganismId(1),
        memory_records: vec![CreatureLifetimeMemoryRecord {
            memory_id: MemoryId(41),
            source_organism_id: OrganismId(1),
            value_q16: 41_001,
        }],
        lifetime_weight_values: vec![
            CreatureLifetimeWeightValue { synapse_index: 17, value: 0.125 },
            CreatureLifetimeWeightValue { synapse_index: 29, value: -0.25 },
        ],
    };
    let (lifetime_ref, lifetime_entry) = persist_creature_lifetime_state_asset(&root, &lifetime_state).unwrap();
    entries.push(lifetime_entry);
    let mut creature = fixture_creature();
    creature.genome_id = genome.id;
    creature.brain_class = BrainScaleTier::Standard2048;
    creature.composite_genetics = Some(composite_ref);
    creature.lifetime_state_asset = Some(lifetime_ref);
    creature.weights.generated_weight_asset_id = None;
    let mut world = fixture_world();
    world.enable_island_for_new_game().unwrap();
    let save = PortableSaveFile::from_headless_world(
        "composite-genetic-restore",
        &world,
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Standard2048),
        AssetManifest {
            schema: P34_ASSET_MANIFEST_SCHEMA.into(),
            schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
            entries,
        },
        vec![creature],
    )
    .unwrap();
    let path = root.join("population.alife.json");
    save.to_json_file(&path).unwrap();
    let restored = PortableSaveFile::from_json_file(&path).unwrap();
    restored.validate_with_asset_root(&root).unwrap();
    assert_eq!((&restored.world, &restored.creatures), (&save.world, &save.creatures));
    let restored_world = restored.restore_headless_world().unwrap();
    assert_eq!(restored_world.terrain_binding(), world.terrain_binding());
    assert_eq!(
        restored_world.canonical_signature_digest().unwrap(),
        save.restore_headless_world().unwrap().canonical_signature_digest().unwrap()
    );
    let birth = restored.load_composite_genetic_birth(OrganismId(1), &root).unwrap();
    let lifetime = restored.load_creature_lifetime_state(OrganismId(1), &root).unwrap();
    assert_eq!(
        (birth.creature_genome, birth.phenotype_hash, birth.foundation.digest()),
        (genome, expected.phenotype_hash(), foundation.digest())
    );
    assert_eq!(lifetime, lifetime_state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn tiny_save_load_round_trip_restores_stable_world_and_summaries() {
    let mut world = fixture_world();
    world.advance_tick();
    world.advance_tick();
    let save = PortableSaveFile::from_headless_world(
        "tiny-p34-save",
        &world,
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512),
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .unwrap();
    save.validate_with_asset_root(fx::temp_root("alife_p34_tests", "round_trip")).unwrap();
    let loaded = PortableSaveFile::from_json_str(&save.to_json_string_pretty().unwrap()).unwrap();
    loaded.validate_with_asset_root(fx::temp_root("alife_p34_tests", "round_trip_load")).unwrap();
    let restored = loaded.restore_headless_world().unwrap();
    assert_eq!(
        (restored.seed(), restored.tick(), restored.stable_signature()),
        (world.seed(), world.tick(), world.stable_signature())
    );
    assert_eq!(loaded.creatures, [fixture_creature()]);
    let json = loaded.to_json_string_pretty().unwrap();
    assert!(!json.contains("genetic_fixed_digest") && !json.contains("memory_record_count"));
}

#[test]
fn incompatible_schemas_reject_without_silent_migration() {
    let world = fixture_world();
    let mut save = PortableSaveFile::from_headless_world(
        "schema-reject",
        &world,
        RuntimeConfig::deterministic_default(7, BrainScaleTier::Nano512),
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .unwrap();
    save.schema_version = P34_SAVE_FILE_SCHEMA_VERSION + 1;
    assert!(matches!(
        save.validate_with_asset_root(fx::temp_root("alife_p34_tests", "future_save")),
        Err(PersistenceError::SchemaVersion { .. })
    ));
    let future_json =
        serde_json::json!({"schema": P34_SAVE_FILE_SCHEMA, "schema_version": P34_SAVE_FILE_SCHEMA_VERSION + 99})
            .to_string();
    assert!(matches!(PortableSaveFile::from_json_str(&future_json), Err(PersistenceError::SchemaVersion { .. })));
    let mut config = RuntimeConfig::deterministic_default(8, BrainScaleTier::Nano512);
    config.schema_version += 1;
    assert!(matches!(config.validate(), Err(PersistenceError::SchemaVersion { .. })));
    let mut manifest = fixture_manifest();
    manifest.schema_version += 1;
    assert!(matches!(
        manifest.validate_with_root(fx::temp_root("alife_p34_tests", "future_manifest")),
        Err(PersistenceError::SchemaVersion { .. })
    ));
}

#[test]
fn asset_manifest_validates_required_optional_and_digest_mismatch() {
    let root = fx::temp_root("alife_p34_tests", "assets");
    let asset_path = root.join("assets/tiny_weights.json");
    fs::create_dir_all(asset_path.parent().unwrap()).unwrap();
    let binary = root.join("raw.bin");
    for split in [64 * 1024, 256 * 1024, 2 * 256 * 1024] {
        for (suffix, normalized) in [
            (&b"\r\n\r\r\nend\r"[..], &b"\n\r\nend\r"[..]),
            (b"\rplain\n", b"\rplain\n"),
            (b"\r", b"\r"),
            (b"x\n", b"x\n"),
        ] {
            let mut payload = vec![b'x'; split - 1];
            payload.extend_from_slice(suffix);
            fs::write(&asset_path, &payload).unwrap();
            fs::write(&binary, &payload).unwrap();
            assert_eq!(PortableAssetDigest::for_file(&binary).unwrap(), PortableAssetDigest::for_bytes(&payload));
            payload.truncate(split - 1);
            payload.extend_from_slice(normalized);
            assert_eq!(PortableAssetDigest::for_file(&asset_path).unwrap(), PortableAssetDigest::for_bytes(&payload));
        }
    }
    let payload = br#"{"tiny":true}"#;
    fs::write(&asset_path, payload).unwrap();
    let digest = PortableAssetDigest::for_bytes(payload);
    let manifest = AssetManifest {
        schema: P34_ASSET_MANIFEST_SCHEMA.into(),
        schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
        entries: vec![
            manifest_entry(
                "tiny-generated-weights",
                AssetKind::GeneratedWeights,
                "assets/tiny_weights.json",
                digest.clone(),
                AssetPresence::Required,
                Some(payload.len() as u64),
                Some("test fixture"),
            ),
            manifest_entry(
                "optional-etf",
                AssetKind::EtfPrototypes,
                "assets/missing_optional.json",
                digest,
                AssetPresence::Optional,
                None,
                None,
            ),
        ],
    };
    manifest.validate_with_root(&root).unwrap();
    assert_eq!(
        PortableAssetDigest::for_pretty_json(&manifest).unwrap(),
        PortableAssetDigest::for_bytes(&serde_json::to_vec_pretty(&manifest).unwrap())
    );
    let mut wrong_size = manifest.clone();
    wrong_size.entries[0].size_bytes = Some(payload.len() as u64 + 1);
    assert!(matches!(wrong_size.validate_with_root(&root), Err(PersistenceError::InvalidAssetManifest { .. })));
    let optional = root.join(&manifest.entries[1].relative_path);
    fs::write(&optional, br#"{"tiny":null}"#).unwrap();
    assert!(matches!(manifest.validate_with_root(&root), Err(PersistenceError::DigestMismatch { .. })));
    fs::write(&optional, payload).unwrap();
    manifest.validate_with_root(&root).unwrap();
    let mut missing = manifest.clone();
    missing.entries[0].relative_path = "assets/missing_required.json".into();
    assert!(matches!(missing.validate_with_root(&root), Err(PersistenceError::MissingRequiredAsset { .. })));
    let mut mismatch = manifest;
    mismatch.entries[0].digest = PortableAssetDigest("fnv1a64:ffffffffffffffff".into());
    assert!(matches!(mismatch.validate_with_root(&root), Err(PersistenceError::DigestMismatch { .. })));
}
