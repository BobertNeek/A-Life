use super::*;
use std::path::PathBuf;

fn current_seeds() -> alife_training::CheckpointSeedsV1 {
    alife_training::CheckpointSeedsV1 {
        historical_freshness: "unknown".into(),
        excluded_ranges: vec![[1, u64::MAX]],
        pending_range: None,
    }
}

pub(crate) struct Fixture {
    pub root: PathBuf,
    pub source: PathBuf,
    pub target: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn fixture_write_json(path: &Path, data: &serde_json::Value) {
    std::fs::write(path, serde_json::to_vec(data).unwrap()).unwrap();
}

fn fixture_edit(path: &Path, change: impl FnOnce(&mut serde_json::Value)) {
    let mut data = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    change(&mut data);
    fixture_write_json(path, &data);
}

fn fixture_snapshot(root: &Path) -> BTreeMap<String, String> {
    fn visit(root: &Path, path: &Path, map: &mut BTreeMap<String, String>) {
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                visit(root, &entry.path(), map);
            } else if kind.is_file() {
                let name = entry
                    .path()
                    .strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace('\\', "/");
                let bytes = std::fs::read(entry.path()).unwrap();
                map.insert(name, sha(&bytes));
            }
        }
    }
    let mut map = BTreeMap::new();
    visit(root, root, &mut map);
    map
}

fn selected_source_fixture() -> PathBuf {
    use crate::foundation_archived_success_replay::{
        compile_source, ArchivedSuccessEntry, ArchivedSuccessManifest,
    };
    use alife_core::{Blake3Digest, BrainScaleTier, FoundationWeightAsset};

    let founder = 539363617;
    let provisional = crate::initial_n2048_care_asset(founder).unwrap();
    let mut config = alife_world::CanonicalNewGameConfig::phase3(founder, 1).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config.founder_seed_base = founder;
    config.sensor_profile = provisional.manifest().sensor_profile();
    let game =
        alife_world::create_canonical_new_game_with_n2048_candidate(&config, &provisional).unwrap();
    let organism = game.world.organism_registry().iter().next().unwrap();
    let genome = &organism.phenotype().brain_genome;
    let capacity = alife_core::BrainCapacityClass::n2048();
    let development = crate::gpu_live_runtime::foundation_construction_development(
        genome,
        &capacity,
        &organism
            .phenotype()
            .development_state_at(alife_core::Tick::ZERO)
            .unwrap(),
    )
    .unwrap();
    let native = alife_core::PhenotypeCompiler::compile_testing_procedural_baseline(
        genome,
        &capacity,
        &development,
        config.sensor_profile,
    )
    .unwrap();
    let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
    let current = compile_source(asset.clone(), founder, founder).unwrap();
    let n = current.synapses().len();
    let actor = alife_training::FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: current.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: 1,
        config: alife_training::AdamWConfig::default(),
        stage_mask: alife_training::StageTrainableMask::from_synapse_indices(&current, &[17])
            .unwrap(),
        weights: asset.weights().to_vec(),
        first_moment: vec![0.0; n],
        second_moment: vec![0.0; n],
        update_ages: vec![0; n],
    };
    let value = alife_training::PpoValueHeadCheckpoint {
        feature_count: current.neuron_count(),
        optimizer_step: 1,
        parameters: vec![0.0; (current.neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(2),
    };
    let directory = std::env::temp_dir().join(format!(
        "alife-inspection-checkpoints-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let asset_digest: String = asset
        .digest()
        .bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    fixture_write_json(
        &directory.join("cycle.json"),
        &serde_json::json!({
            "biological_objective_version": 2, "seed": founder,
            "founder_seed_base": founder, "policy_version": 2,
            "training_ticks": 1, "collection_seconds": 0.0, "update_seconds": 0.0,
            "old_asset_digest": asset_digest, "new_asset_digest": asset_digest,
            "actor_optimizer_step": 1, "value_optimizer_step": 1, "completed_epochs": 1,
            "next_cohort_tick_captured": true, "next_cohort_optimizer_rebound": true
        }),
    );
    std::fs::write(
        directory.join("trained.alife-foundation"),
        asset.encode_canonical().unwrap(),
    )
    .unwrap();
    fixture_write_json(
        &directory.join("actor-checkpoint.json"),
        &serde_json::to_value(&actor).unwrap(),
    );
    fixture_write_json(
        &directory.join("value-checkpoint.json"),
        &serde_json::to_value(&value).unwrap(),
    );
    let archive = ArchivedSuccessManifest {
        schema: 1,
        founder_seed_base: founder,
        entries: vec![ArchivedSuccessEntry {
            episode: directory.join("missing-archive-entry"),
            previous: "parent".into(),
            row: 0,
            action: 211,
            source: crate::FoundationReplaySource {
                source_revision: "old".into(),
                policy_version: 1,
                actor_checkpoint_digest: Blake3Digest::default(),
                foundation_asset_digest: Blake3Digest::default(),
                phenotype_hash: alife_core::PhenotypeHash([0; 4]),
                compiler_inputs_digest: [0; 4],
            },
            record_digest: [1; 32],
        }],
    };
    fixture_write_json(
        &directory.join("manifest.json"),
        &serde_json::to_value(&archive).unwrap(),
    );
    directory
}

fn checkpoint_fixture(policy: u64) -> PathBuf {
    let directory = selected_source_fixture();
    for (name, field) in [
        ("cycle.json", "policy_version"),
        ("value-checkpoint.json", "last_updated_policy_version"),
    ] {
        let path = directory.join(name);
        let mut data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        data[field] = serde_json::json!(policy);
        std::fs::write(path, serde_json::to_vec(&data).unwrap()).unwrap();
    }
    directory
}

pub(crate) fn full_residual_correction_fixture_with_source(prepare: impl FnOnce(&Path)) -> Fixture {
    use crate::foundation_critic_correction::RESIDUAL_UPDATE;

    let source = checkpoint_fixture(5124);
    let root = source.with_file_name(format!(
        "{}-correction",
        source.file_name().unwrap().to_str().unwrap()
    ));
    std::fs::create_dir(&root).unwrap();
    let preserved = root.join("source");
    std::fs::rename(source, &preserved).unwrap();
    let source = preserved;
    fixture_edit(&source.join("cycle.json"), |data| {
        data["critic_objective_version"] = 1.into();
    });
    let residual: &[u8] = b"{\"optimizer_updates\":2}";
    std::fs::write(source.join(RESIDUAL_UPDATE), residual).unwrap();
    fixture_edit(&source.join("cycle.json"), |data| {
        data["critic_residual_update_sha256"] = sha(residual).into();
    });
    std::fs::create_dir(source.join("nested")).unwrap();
    std::fs::write(source.join("nested/preserved.bin"), b"exact acquired state").unwrap();
    prepare(&source);
    let target = root.join("target");
    std::fs::create_dir(&target).unwrap();
    std::fs::create_dir(target.join("nested")).unwrap();
    let source_files = fixture_snapshot(&source);
    for name in source_files.keys() {
        std::fs::create_dir_all(target.join(name).parent().unwrap()).unwrap();
        std::fs::copy(source.join(name), target.join(name)).unwrap();
    }
    fixture_edit(&target.join("value-checkpoint.json"), |data| {
        data["optimizer_step"] = 6.into();
        data["parameters"][0] = 0.25.into();
        let width = data["feature_count"].as_u64().unwrap() as usize + 1;
        data["parameters"][width] = 0.125.into();
        data["parameters"][2 * width] = 0.015625.into();
    });
    let manifest_path = root.join("RECOVERY-PRESERVED.json");
    fixture_write_json(
        &manifest_path,
        &serde_json::json!({
            "latest_clone": source, "latest_all_file_sha256": source_files,
        }),
    );
    let evidence = root.join("historical.json");
    fixture_write_json(&evidence, &serde_json::json!({"live_qualified": false}));
    let marker = serde_json::json!({
        "schema_version": 1, "purpose": "critic_only_correction_candidate_clone_validation",
        "created_utc": "2026-10-17T12:00:00Z", "source_directory": source,
        "source_file_sha256": source_files,
        "target_value_checkpoint_sha256": sha(&std::fs::read(target.join("value-checkpoint.json")).unwrap()),
        "source_policy_version": 5124, "actor_optimizer_step": 1,
        "source_value_optimizer_step": 1, "value_optimizer_step": 6,
        "critic_only_updates": 5, "optimizer_reset": false, "value_state_reset": false,
        "biological_objective_version": 2, "cycle_receipt_unchanged": true,
        "no_PPO_cycles_claimed": true, "live_qualified": false,
        "qualification_evidence_sha256": {evidence.to_str().unwrap(): sha(&std::fs::read(&evidence).unwrap())},
        "correction_objective": "full sampled Bellman residual, not Monte Carlo",
        "source_recovery_manifest_sha256": sha(&std::fs::read(manifest_path).unwrap()),
    });
    fixture_write_json(&target.join("critic-correction.json"), &marker);
    Fixture {
        root,
        source,
        target,
    }
}

#[test]
fn resident_full_head_json_and_current_roundtrip_preserve_f32_bits() {
    let f = full_residual_correction_fixture_with_source(private_fixture);
    let mut current = migrate_current_training_checkpoint(&f.target, current_seeds()).unwrap();
    let samples = [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(1.0_f32.to_bits() + 1),
        f32::from_bits(1.0_f32.to_bits() - 1),
    ];
    // Serialization stress only, not a claim that these extreme moments form
    // a useful optimizer trajectory. All values satisfy native restore bounds.
    let width = current.handoff.value.feature_count as usize + 1;
    for (i, value) in samples.iter().copied().enumerate() {
        current.handoff.actor.first_moment[i] = value;
        current.handoff.actor.second_moment[i] = if value == 0.0 { value } else { value.abs() };
        current.handoff.actor.update_ages[i] = 1;
        current.handoff.value.parameters[i] = value;
        current.handoff.value.parameters[width + i] = value;
        current.handoff.value.parameters[2 * width + i] =
            if value == 0.0 { value } else { value.abs() };
    }
    current.handoff.validate().unwrap();
    let actor_json = serde_json::to_vec(&current.handoff.actor).unwrap();
    let actor: alife_training::FoundationTrainerCheckpoint =
        serde_json::from_slice(&actor_json).unwrap();
    let value_json = serde_json::to_vec(&current.handoff.value).unwrap();
    let value: alife_training::PpoValueHeadCheckpoint =
        serde_json::from_slice(&value_json).unwrap();
    let path = f.root.join("bit-roundtrip.alife-checkpoint");
    std::fs::write(&path, current.encode().unwrap()).unwrap();
    let restored = read_current_training_checkpoint(&path).unwrap();
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    for decoded in [&actor, &restored.handoff.actor] {
        assert_eq!(bits(&decoded.weights), bits(&current.handoff.actor.weights));
        assert_eq!(
            bits(&decoded.first_moment),
            bits(&current.handoff.actor.first_moment)
        );
        assert_eq!(
            bits(&decoded.second_moment),
            bits(&current.handoff.actor.second_moment)
        );
        assert_eq!(decoded.update_ages, current.handoff.actor.update_ages);
        assert_eq!(decoded.config, current.handoff.actor.config);
        assert_eq!(decoded.stage_mask, current.handoff.actor.stage_mask);
        assert_eq!(decoded.optimizer_step, current.handoff.actor.optimizer_step);
    }
    assert_eq!(
        bits(&value.parameters),
        bits(&current.handoff.value.parameters)
    );
    assert_eq!(
        bits(&restored.handoff.value.parameters),
        bits(&current.handoff.value.parameters)
    );
    assert_eq!(
        restored.handoff.value.last_updated_policy_version,
        current.handoff.value.last_updated_policy_version
    );
    assert_eq!(
        restored.handoff.value.optimizer_step,
        current.handoff.value.optimizer_step
    );
    assert_eq!(restored.life, current.life);
    assert_eq!(
        restored.handoff.compiler_inputs,
        current.handoff.compiler_inputs
    );
}

pub(crate) fn private_fixture(source: &Path) {
    let actor_path = source.join("actor-checkpoint.json");
    let mut actor: alife_training::FoundationTrainerCheckpoint =
        serde_json::from_slice(&std::fs::read(&actor_path).unwrap()).unwrap();
    actor.first_moment[17] = 0.125;
    actor.second_moment[17] = 0.03125;
    actor.update_ages[17] = 1;
    std::fs::write(actor_path, serde_json::to_vec(&actor).unwrap()).unwrap();
    use alife_core::{
        BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity, OrganismId,
        Tick, Vec3f,
    };
    use alife_world::{
        AssetKind, AssetManifest, AssetManifestEntry, AssetPresence, HeadlessScenarioBuilder,
        PortableAssetDigest, PortableSaveFile, RuntimeConfig, WorldOrganismRecord,
    };
    let receipt: FoundationCycleReceipt =
        serde_json::from_slice(&std::fs::read(source.join("cycle.json")).unwrap()).unwrap();
    let mut world = HeadlessScenarioBuilder::new(receipt.seed)
        .agent("private-life", OrganismId(1), Vec3f::ZERO)
        .build()
        .unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        73128,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let record = WorldOrganismRecord::newborn(
        OrganismId(1),
        world.entity_id("private-life").unwrap(),
        genome,
        phenotype,
        Tick::ZERO,
    )
    .unwrap();
    world.register_organism_record(record).unwrap();
    let assets = source.join("world-assets");
    std::fs::create_dir(&assets).unwrap();
    let bytes = [0, 128, 255, 42, 0, 3];
    std::fs::write(assets.join("private-sidecar.bin"), bytes).unwrap();
    let mut manifest = AssetManifest::empty();
    manifest.entries.push(AssetManifestEntry {
        asset_id: "private-sidecar".into(),
        kind: AssetKind::Other,
        relative_path: "private-sidecar.bin".into(),
        digest: PortableAssetDigest::for_bytes(&bytes),
        presence: AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(bytes.len() as u64),
        provenance: None,
    });
    let save = PortableSaveFile::from_headless_world(
        "private-current-fixture",
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Nano512),
        manifest,
        vec![],
    )
    .unwrap();
    GpuDurableSaveManifest::publish_snapshot(source.join("world.json"), &assets, &save).unwrap();
}

#[test]
fn current_checkpoint_migration_relocates_without_any_legacy_dependencies() {
    let f = full_residual_correction_fixture_with_source(private_fixture);
    let legacy = load_cycle_continuation(&f.target, None).unwrap();
    let current = migrate_current_training_checkpoint(&f.target, current_seeds()).unwrap();
    assert_eq!(current.handoff.actor, legacy.actor);
    assert_eq!(current.handoff.value, legacy.value);
    assert_eq!(current.handoff.value.optimizer_step, 6); // Corrected age, not old receipt's 1.
    let compiler_bytes = serde_json::to_vec(&current.handoff.compiler_inputs).unwrap();
    let bytes = current.encode().unwrap();
    let first = f.root.join("current.alife-checkpoint");
    std::fs::write(&first, &bytes).unwrap();
    let relocated = f.root.join("relocated");
    std::fs::create_dir(&relocated).unwrap();
    let copy = relocated.join("current.alife-checkpoint");
    std::fs::copy(&first, &copy).unwrap();
    std::fs::remove_file(&first).unwrap();
    std::fs::remove_dir_all(&f.target).unwrap();
    std::fs::remove_dir_all(&f.source).unwrap();
    let restored = read_current_training_checkpoint(&copy).unwrap();
    assert_eq!(
        serde_json::to_vec(&restored.handoff.compiler_inputs).unwrap(),
        compiler_bytes
    );
    assert_eq!(restored, current);
    let report = inspect_current_training_checkpoint(&copy).unwrap();
    assert_eq!(
        report["seeds"]["excluded_ranges"],
        serde_json::to_value(&current.seeds.excluded_ranges).unwrap()
    );
    assert_eq!(
        report["seeds"]["excluded_range_count"],
        current.seeds.excluded_ranges.len()
    );
    assert_eq!(
        report["seeds"]["pending_range"],
        serde_json::to_value(current.seeds.pending_range).unwrap()
    );
    assert_eq!(
        report["seeds"]["historical_freshness"],
        current.seeds.historical_freshness
    );
    assert_eq!(std::fs::read(&copy).unwrap(), bytes);
    let admitted = load_cycle_continuation(&copy, None).unwrap();
    assert_eq!(admitted.actor, legacy.actor);
    assert_eq!(admitted.value, legacy.value);
    assert_eq!(
        admitted.asset.encode_canonical().unwrap(),
        legacy.asset.encode_canonical().unwrap()
    );
    assert_eq!(admitted.policy_version, legacy.policy_version);
    assert_eq!(admitted.founder_seed_base, legacy.founder_seed_base);
    assert!(load_cycle_continuation(&copy, Some(1)).is_err());
    assert_eq!(std::fs::read_dir(&relocated).unwrap().count(), 1);
    let extracted = relocated.join("extracted-private");
    extract_current_training_life(&copy, &extracted).unwrap();
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(
        extracted.join("world.json"),
        extracted.join("world-assets"),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&loaded.save).unwrap(),
        current.life.as_ref().unwrap().world_json
    );
    assert_eq!(
        loaded.save.world.organism_records.as_ref().unwrap().len(),
        1
    );
    assert_eq!(
        std::fs::read(extracted.join("world-assets/private-sidecar.bin")).unwrap(),
        [0, 128, 255, 42, 0, 3]
    );
    if let Some(output) = std::env::var_os("ALIFE_CURRENT_FIXTURE_OUTPUT") {
        use std::io::Write;
        let mut exported = current.clone();
        exported.seeds.excluded_ranges = vec![[exported.seed, exported.seed]];
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)
            .unwrap();
        file.write_all(&exported.encode().unwrap()).unwrap();
        file.sync_all().unwrap();
    }
    // A fully checksummed outer file cannot conceal a missing/corrupt private asset.
    let mut corrupt = current;
    corrupt.life.as_mut().unwrap().assets_base64.clear();
    std::fs::write(&copy, corrupt.encode().unwrap()).unwrap();
    assert!(read_current_training_checkpoint(&copy).is_err());
}

#[test]
fn current_checkpoint_rejects_corrupt_or_truncated_state_and_legacy_tampering() {
    let f = full_residual_correction_fixture_with_source(private_fixture);
    let checkpoint = migrate_current_training_checkpoint(&f.target, current_seeds()).unwrap();
    let bytes = checkpoint.encode().unwrap();
    for length in [0, 16, 24, 55, 56, bytes.len() - 1] {
        assert!(alife_training::CurrentTrainingCheckpointV1::decode(&bytes[..length]).is_err());
    }
    for index in [0, 17, 25, 60, bytes.len() - 1] {
        let mut corrupt = bytes.clone();
        corrupt[index] ^= 1;
        assert!(alife_training::CurrentTrainingCheckpointV1::decode(&corrupt).is_err());
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(alife_training::CurrentTrainingCheckpointV1::decode(&trailing).is_err());
    // A correctly checksummed but inconsistent semantic checkpoint still rejects.
    let mut wrong = checkpoint;
    wrong.handoff.actor.first_moment[0] = f32::NAN;
    assert!(wrong.encode().is_err());
    let path = f.target.join("actor-checkpoint.json");
    let mut actor: alife_training::FoundationTrainerCheckpoint =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    actor.first_moment[0] = 0.25;
    std::fs::write(path, serde_json::to_vec(&actor).unwrap()).unwrap();
    assert!(migrate_current_training_checkpoint(&f.target, current_seeds()).is_err());
}
