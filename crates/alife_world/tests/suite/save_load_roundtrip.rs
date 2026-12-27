use std::{fs, path::PathBuf};

use alife_core::{
    BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity, FoundationId, FoundationWeightAsset,
    GenomeId, HomeostaticSnapshot, MemoryId, OrganismId, PhenotypeCompiler, PolicyBackend, SensorProfile, Tick, Vec3f,
};
use alife_world::{
    persistence::{
        persist_composite_genetic_birth_assets, persist_creature_lifetime_state_asset, AssetKind, AssetManifest,
        AssetManifestEntry, AssetPresence, CreatureLifetimeMemoryRecord, CreatureLifetimeStateAsset,
        CreatureLifetimeWeightValue, CreatureMindSaveSummary, CreatureSaveState, FeatureFlagConfig,
        LearningTraceSaveSummary, PersistenceError, PortableAssetDigest, PortableSaveFile, RuntimeConfig, SchoolConfig,
        WeightLayerSaveSummary, P34_ASSET_MANIFEST_SCHEMA, P34_ASSET_MANIFEST_SCHEMA_VERSION, P34_SAVE_FILE_SCHEMA,
        P34_SAVE_FILE_SCHEMA_VERSION,
    },
    AssistanceProvenance, FoundationProvenance, Habitat, HabitatActor, HabitatAuthority, HabitatAuthorityKind,
    HabitatId, HabitatMode, HabitatTransferProvenance, HabitatTransferRequest, HeadlessScenarioBuilder,
    PossessionProvenance, QuarantineProvenance, SelectionExposureProvenance,
};

fn fixture_world() -> alife_world::HeadlessWorld {
    HeadlessScenarioBuilder::new(4242)
        .agent("agent", OrganismId(1), Vec3f::ZERO)
        .food("berry", Vec3f::new(1.0, 0.0, 0.0), 0.75)
        .hazard("thorn", Vec3f::new(3.0, 0.0, 0.0), 0.4)
        .token("word-food", Vec3f::new(0.0, 2.0, 0.0), 99)
        .build()
        .expect("fixture world builds")
}

fn fixture_creature() -> CreatureSaveState {
    CreatureSaveState {
        organism_id: OrganismId(1),
        genome_id: GenomeId(17),
        brain_class: BrainScaleTier::Nano512,
        development_tick: Tick::new(3),
        appearance: alife_world::CreatureAppearanceGenome::default(),
        mind: CreatureMindSaveSummary {
            tick: Tick::new(3),
            homeostasis: HomeostaticSnapshot::baseline(Tick::new(3)),
            memory_record_count: 2,
            memory_source_ids: vec![],
            concept_count: 1,
            edge_count: 0,
            simplex_count: 0,
            unresolved_gap_count: 0,
            sleep_state_label: "awake".to_string(),
            diagnostics: vec!["fixture".to_string()],
        },
        weights: WeightLayerSaveSummary {
            generated_weight_asset_id: Some("tiny-generated-weights".to_string()),
            genetic_fixed_digest: "fnv1a64:0000000000000001".to_string(),
            genetic_layer_mutable: false,
            lifetime_consolidated_entries: 3,
            h_operational_entries: 1,
            h_shadow_entries: 1,
        },
        learning: LearningTraceSaveSummary {
            lifetime_learning_enabled: true,
            lamarckian_mode_enabled: false,
            last_consolidated_tick: Some(Tick::new(2)),
        },
        composite_genetics: None,
        lifetime_state_asset: None,
        gpu_brain: None,
    }
}

fn fixture_manifest() -> AssetManifest {
    AssetManifest {
        schema: P34_ASSET_MANIFEST_SCHEMA.to_string(),
        schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
        entries: vec![AssetManifestEntry {
            asset_id: "tiny-generated-weights".to_string(),
            kind: AssetKind::GeneratedWeights,
            relative_path: "assets/optional_tiny_weights.json".to_string(),
            digest: PortableAssetDigest("fnv1a64:0000000000000001".to_string()),
            presence: AssetPresence::Optional,
            schema_version: 1,
            size_bytes: None,
            provenance: Some("optional fixture reference only".to_string()),
        }],
    }
}

fn temp_root(test_name: &str) -> PathBuf {
    let root = std::env::temp_dir().join("alife_p34_tests").join(format!("{}_{}", test_name, std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    root
}

#[test]
fn composite_genome_foundation_and_nonzero_lifetime_state_survive_portable_restore() {
    check_composite_restore(SensorProfile::GroundedObjectSlotsV1);
}

#[test]
fn motion_composite_restores_exact_genetics_and_acquired_state() {
    check_composite_restore(SensorProfile::GroundedTerrainMotionV3);
}

fn check_composite_restore(profile: SensorProfile) {
    let root = temp_root(&format!("composite-genetic-restore-{}", profile.raw()));
    let foundation_identity =
        FoundationGeneticIdentity::new(0x4E32_3034_385F_5631, 1, 0x4E32_3034_385F_FA11, BrainCapacityClass::N2048_ID)
            .unwrap();
    let mut genome = CreatureGenome::early_mammal_founder(0xE10_501, foundation_identity).unwrap();
    let slots = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let foundation = if profile.uses_gaze_motion() {
        let expressed = genome.express().unwrap();
        let age = Tick::new(u64::from(expressed.development.maturation_duration_ticks));
        let native = PhenotypeCompiler::compile_testing_procedural_baseline(
            &expressed.brain_genome,
            &BrainCapacityClass::n2048(),
            &expressed.development_state_at(age).unwrap(),
            profile,
        )
        .unwrap();
        let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
        assert!(persist_composite_genetic_birth_assets(&root, &genome, &asset, native.phenotype_hash()).is_err());
        genome = genome.with_n2048_foundation_candidate(asset.clone()).unwrap();
        assert!(persist_composite_genetic_birth_assets(&root, &genome, &slots, native.phenotype_hash()).is_err());
        asset
    } else {
        slots
    };
    let expressed = genome.express().unwrap();
    let development =
        expressed.development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks))).unwrap();
    let expected = PhenotypeCompiler::compile_from_foundation_asset(
        &expressed.brain_genome,
        &BrainCapacityClass::n2048(),
        &development,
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
    creature.mind.memory_record_count = 1;
    creature.mind.memory_source_ids = vec![MemoryId(41)];
    creature.weights.lifetime_consolidated_entries = 2;
    creature.weights.generated_weight_asset_id = None;
    let mut world = fixture_world();
    world.enable_island_for_new_game().unwrap();
    let save = PortableSaveFile::from_headless_world(
        "composite-genetic-restore",
        &world,
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Standard2048),
        AssetManifest {
            schema: P34_ASSET_MANIFEST_SCHEMA.to_string(),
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
    assert_eq!(restored.world, save.world);
    assert_eq!(restored.creatures, save.creatures);
    let restored_world = restored.restore_headless_world().unwrap();
    assert_eq!(restored_world.terrain_binding(), world.terrain_binding());
    // Fixture agents normalize their allocator when saved; compare that exact snapshot.
    let expected_world = save.restore_headless_world().unwrap();
    assert_eq!(
        restored_world.canonical_signature_digest().unwrap(),
        expected_world.canonical_signature_digest().unwrap()
    );
    let genetic_birth = restored.load_composite_genetic_birth(OrganismId(1), &root).unwrap();
    let restored_lifetime = restored.load_creature_lifetime_state(OrganismId(1), &root).unwrap();
    assert_eq!(genetic_birth.creature_genome, genome);
    assert_eq!(genetic_birth.phenotype_hash, expected.phenotype_hash());
    assert_eq!(genetic_birth.foundation.digest(), foundation.digest());
    assert_eq!(restored_lifetime, lifetime_state);
    assert!(!restored_lifetime.memory_records.is_empty());
    assert!(!restored_lifetime.lifetime_weight_values.is_empty());
    fs::remove_dir_all(root).unwrap();
}

fn habitat_id(raw: u64) -> HabitatId {
    HabitatId::new(raw).unwrap()
}

fn four_habitat_authority() -> HabitatAuthority {
    HabitatAuthority::new(vec![
        Habitat::new(habitat_id(1), "Wild", HabitatMode::Wild).unwrap(),
        Habitat::new(habitat_id(2), "Reserve", HabitatMode::Reserve).unwrap(),
        Habitat::new(habitat_id(3), "Managed", HabitatMode::Managed).unwrap(),
        Habitat::new(habitat_id(4), "School", HabitatMode::School).unwrap(),
    ])
    .unwrap()
}

#[test]
fn tiny_save_load_round_trip_restores_stable_world_and_summaries() {
    let mut world = fixture_world();
    world.advance_tick();
    world.advance_tick();
    let config = RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512);
    let save = PortableSaveFile::from_headless_world(
        "tiny-p34-save",
        &world,
        config,
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .expect("create portable save");
    save.validate_with_asset_root(temp_root("round_trip")).unwrap();
    let json = save.to_json_string_pretty().unwrap();
    let loaded = PortableSaveFile::from_json_str(&json).unwrap();
    loaded.validate_with_asset_root(temp_root("round_trip_load")).unwrap();
    let restored = loaded.restore_headless_world().unwrap();
    assert_eq!(restored.seed(), world.seed());
    assert_eq!(restored.tick(), world.tick());
    assert_eq!(restored.stable_signature(), world.stable_signature());
    assert_eq!(loaded.creatures[0].mind.memory_record_count, 2);
    assert!(loaded.creatures[0].gpu_brain.is_none());
    assert_eq!(loaded.creatures[0].weights.generated_weight_asset_id.as_deref(), Some("tiny-generated-weights"));
}

#[test]
fn habitat_authority_round_trips_with_membership_and_transfer_provenance() {
    let mut world = fixture_world();
    let mut habitats = four_habitat_authority();
    habitats.register_creature(OrganismId(1), habitat_id(1), Tick::ZERO).unwrap();
    habitats
        .transfer(HabitatTransferRequest {
            organism_id: OrganismId(1),
            expected_prior_habitat_id: habitat_id(1),
            new_habitat_id: habitat_id(3),
            tick: Tick::ZERO,
            provenance: HabitatTransferProvenance {
                actor: Some(HabitatActor::Player),
                authority: Some(HabitatAuthorityKind::ManagedController),
                quarantine: Some(QuarantineProvenance::NotRequired),
                assistance: Some(AssistanceProvenance::Unassisted),
                foundation: Some(FoundationProvenance::Known(FoundationId::N2048_V1)),
                possession: Some(PossessionProvenance::NotPossessed),
                selection_exposure: Some(SelectionExposureProvenance::Unexposed),
            },
        })
        .unwrap();
    world.replace_habitat_authority(habitats.clone()).unwrap();
    let save = PortableSaveFile::from_headless_world(
        "habitat-roundtrip",
        &world,
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512),
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .unwrap();
    save.validate_with_asset_root(temp_root("habitat_roundtrip")).unwrap();
    let json = save.to_json_string_pretty().unwrap();
    let loaded = PortableSaveFile::from_json_str(&json).unwrap();
    loaded.validate_with_asset_root(temp_root("habitat_roundtrip_load")).unwrap();
    assert_eq!(loaded.world.habitats, habitats);
    assert_eq!(loaded.world.habitats.habitats().len(), 4);
    assert_eq!(loaded.world.habitats.transfers().len(), 1);
    let restored = loaded.restore_headless_world().unwrap();
    assert_eq!(restored.habitat_authority(), &habitats);
}

#[test]
fn legacy_save_without_habitats_defaults_every_creature_to_wild() {
    let save = PortableSaveFile::from_headless_world(
        "legacy-habitat-default",
        &fixture_world(),
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512),
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .unwrap();
    let mut legacy = serde_json::to_value(save).unwrap();
    legacy["world"].as_object_mut().unwrap().remove("habitats");
    let loaded = PortableSaveFile::from_json_str(&legacy.to_string()).unwrap();
    loaded.validate_with_asset_root(temp_root("legacy_habitat_default")).unwrap();
    let membership = loaded.world.habitats.membership(OrganismId(1)).unwrap();
    assert_eq!(membership.habitat_id, HabitatId::DEFAULT_WILD);
    assert_eq!(membership.origin_tick, Tick::ZERO);
    assert!(loaded.world.habitats.transfers().is_empty());
    assert!(serde_json::to_value(&loaded).unwrap()["world"].get("habitats").is_some());
}

#[test]
fn current_world_objects_reject_tampered_or_partial_tracking_identity() {
    let save = PortableSaveFile::from_headless_world(
        "grounded-tamper-rejection",
        &fixture_world(),
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512),
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .unwrap();
    let current = serde_json::to_value(&save).unwrap();
    let mut tampered = current.clone();
    tampered["world"]["objects"][0]["tracking_key"][0] = serde_json::json!(0);
    assert!(PortableSaveFile::from_json_str(&tampered.to_string()).is_err());
    // Current saves require all gaze and opacity fields; legacy defaults must
    // not conceal missing current-schema state.
    for field in ["body_yaw", "head_yaw", "optical_opacity"] {
        let mut partial_gaze = current.clone();
        partial_gaze["world"]["objects"][0].as_object_mut().unwrap().remove(field);
        assert!(
            PortableSaveFile::from_json_str(&partial_gaze.to_string()).is_err(),
            "current save accepted missing {field}"
        );
    }
    let mut partial = current;
    partial["world"]["objects"][0].as_object_mut().unwrap().remove("tracking_key");
    assert!(PortableSaveFile::from_json_str(&partial.to_string()).is_err());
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
        save.validate_with_asset_root(temp_root("future_save")),
        Err(PersistenceError::SchemaVersion { .. })
    ));
    let future_save_json = serde_json::json!({
        "schema": P34_SAVE_FILE_SCHEMA, "schema_version": P34_SAVE_FILE_SCHEMA_VERSION + 99
    })
    .to_string();
    assert!(matches!(PortableSaveFile::from_json_str(&future_save_json), Err(PersistenceError::SchemaVersion { .. })));
    let mut config = RuntimeConfig::deterministic_default(8, BrainScaleTier::Nano512);
    config.schema_version += 1;
    assert!(matches!(config.validate(), Err(PersistenceError::SchemaVersion { .. })));
    let mut manifest = fixture_manifest();
    manifest.schema_version += 1;
    assert!(matches!(
        manifest.validate_with_root(temp_root("future_manifest")),
        Err(PersistenceError::SchemaVersion { .. })
    ));
}

#[test]
fn runtime_config_defaults_are_deterministic_and_invalid_combinations_reject() {
    let left = RuntimeConfig::deterministic_default(99, BrainScaleTier::Nano512);
    let right = RuntimeConfig::deterministic_default(99, BrainScaleTier::Nano512);
    assert_eq!(left, right);
    left.validate().unwrap();
    assert_eq!(left.brain_policy.policy, PolicyBackend::NeuralClosedLoopGpu);
    assert!(left.brain_policy.policy.requires_gpu());
    let mut invalid_brain = left.clone();
    invalid_brain.brain_class = BrainScaleTier::ResearchCustom;
    assert!(matches!(invalid_brain.validate(), Err(PersistenceError::InvalidConfig { .. })));
    let mut invalid_school = left;
    invalid_school.features = FeatureFlagConfig { school_enabled: false, ..invalid_school.features };
    invalid_school.school = SchoolConfig { teacher_enabled: true, ..invalid_school.school };
    assert!(matches!(invalid_school.validate(), Err(PersistenceError::InvalidConfig { .. })));
}

#[test]
fn asset_manifest_validates_required_optional_and_digest_mismatch() {
    let root = temp_root("assets");
    let asset_path = root.join("assets/tiny_weights.json");
    fs::create_dir_all(asset_path.parent().unwrap()).unwrap();
    let binary = root.join("raw.bin");
    for split in [64 * 1024, 256 * 1024, 2 * 256 * 1024] {
        // A CR immediately before a buffer boundary must survive unless
        // the next byte is LF. Also cover the final unpaired CR at EOF.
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
        schema: P34_ASSET_MANIFEST_SCHEMA.to_string(),
        schema_version: P34_ASSET_MANIFEST_SCHEMA_VERSION,
        entries: vec![
            AssetManifestEntry {
                asset_id: "tiny-generated-weights".to_string(),
                kind: AssetKind::GeneratedWeights,
                relative_path: "assets/tiny_weights.json".to_string(),
                digest: digest.clone(),
                presence: AssetPresence::Required,
                schema_version: 1,
                size_bytes: Some(payload.len() as u64),
                provenance: Some("test fixture".to_string()),
            },
            AssetManifestEntry {
                asset_id: "optional-etf".to_string(),
                kind: AssetKind::EtfPrototypes,
                relative_path: "assets/missing_optional.json".to_string(),
                digest,
                presence: AssetPresence::Optional,
                schema_version: 1,
                size_bytes: None,
                provenance: None,
            },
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
    let mut missing_required = manifest.clone();
    missing_required.entries[0].relative_path = "assets/missing_required.json".to_string();
    assert!(matches!(missing_required.validate_with_root(&root), Err(PersistenceError::MissingRequiredAsset { .. })));
    let mut mismatch = manifest;
    mismatch.entries[0].digest = PortableAssetDigest("fnv1a64:ffffffffffffffff".to_string());
    assert!(matches!(mismatch.validate_with_root(&root), Err(PersistenceError::DigestMismatch { .. })));
}

#[test]
fn learning_values_and_genetic_lifetime_boundaries_validate() {
    let world = fixture_world();
    let mut save = PortableSaveFile::from_headless_world(
        "learning-boundaries",
        &world,
        RuntimeConfig::deterministic_default(4242, BrainScaleTier::Nano512),
        fixture_manifest(),
        vec![fixture_creature()],
    )
    .unwrap();
    save.validate_with_asset_root(temp_root("learning_ok")).unwrap();
    assert!(!save.creatures[0].weights.genetic_layer_mutable);
    assert!(!save.creatures[0].learning.lamarckian_mode_enabled);
    save.creatures[0].mind.homeostasis.drives.hunger = f32::NAN;
    assert!(matches!(save.validate_with_asset_root(temp_root("learning_nan")), Err(PersistenceError::Contract(_))));
    save.creatures[0].mind.homeostasis.drives.hunger = 0.25;
    save.creatures[0].weights.genetic_layer_mutable = true;
    assert!(matches!(
        save.validate_with_asset_root(temp_root("genetic_mutable")),
        Err(PersistenceError::GeneticLayerMutable)
    ));
}
