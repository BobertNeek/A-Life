use super::*;
use crate::foundation_archived_success_replay::{compile_source, ArchivedSuccessEntry, ArchivedSuccessManifest};
use alife_core::{
    Blake3Digest, BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity, FoundationWeightAsset,
    OrganismId, PhenotypeHash, Tick, Vec3f,
};
use alife_world::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetPresence, HeadlessScenarioBuilder, PortableAssetDigest,
    PortableSaveFile, RuntimeConfig, WorldOrganismRecord,
};
use serde_json::{json, Value};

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
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn write_json(path: &Path, data: &impl serde::Serialize) {
    fs::write(path, serde_json::to_vec(data).unwrap()).unwrap();
}
fn edit_json(path: &Path, change: impl FnOnce(&mut Value)) {
    let mut data = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    change(&mut data);
    write_json(path, &data);
}
fn snapshot(root: &Path) -> BTreeMap<String, String> {
    fn visit(root: &Path, path: &Path, map: &mut BTreeMap<String, String>) {
        for e in fs::read_dir(path).unwrap() {
            let e = e.unwrap();
            let ft = e.file_type().unwrap();
            if ft.is_dir() {
                visit(root, &e.path(), map);
            } else if ft.is_file() {
                let name = e.path().strip_prefix(root).unwrap().to_str().unwrap().replace('\\', "/");
                map.insert(name, sha(&fs::read(e.path()).unwrap()));
            }
        }
    }
    let mut map = BTreeMap::new();
    visit(root, root, &mut map);
    map
}

fn selected_source_fixture(policy: u64) -> PathBuf {
    let founder = 539_363_617;
    let prov = crate::initial_n2048_care_asset(founder).unwrap();
    let mut cfg = alife_world::CanonicalNewGameConfig::phase3(founder, 1).unwrap();
    cfg.brain_class = BrainScaleTier::Standard2048;
    cfg.founder_seed_base = founder;
    cfg.sensor_profile = prov.manifest().sensor_profile();
    let game = alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, &prov).unwrap();
    let org = game.world.organism_registry().iter().next().unwrap();
    let genome = &org.phenotype().brain_genome;
    let cap = BrainCapacityClass::n2048();
    let dev = crate::gpu_live_runtime::foundation_construction_development(
        genome,
        &cap,
        &org.phenotype().development_state_at(Tick::ZERO).unwrap(),
    )
    .unwrap();
    let native =
        alife_core::PhenotypeCompiler::compile_testing_procedural_baseline(genome, &cap, &dev, cfg.sensor_profile)
            .unwrap();
    let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
    let cur = compile_source(asset.clone(), founder, founder).unwrap();
    let n = cur.synapses().len();
    let actor = FoundationTrainerCheckpoint {
        schema_version: 2,
        phenotype_hash: cur.phenotype_hash(),
        source_foundation_digest: asset.digest(),
        optimizer_step: 1,
        config: alife_training::AdamWConfig::default(),
        stage_mask: alife_training::StageTrainableMask::from_synapse_indices(&cur, &[17]).unwrap(),
        weights: asset.weights().to_vec(),
        first_moment: vec![0.0; n],
        second_moment: vec![0.0; n],
        update_ages: vec![0; n],
    };
    let value = PpoValueHeadCheckpoint {
        feature_count: cur.neuron_count(),
        optimizer_step: 1,
        parameters: vec![0.0; (cur.neuron_count() as usize + 1) * 3],
        last_updated_policy_version: Some(policy),
    };
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("alife-inspection-checkpoints-{}-{nanos}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let adig: String = asset.digest().bytes().iter().map(|b| format!("{b:02x}")).collect();
    write_json(
        &dir.join("cycle.json"),
        &json!({
            "biological_objective_version":2,"seed":founder,"founder_seed_base":founder,"policy_version":policy,
            "training_ticks":1,"collection_seconds":0.0,"update_seconds":0.0,"old_asset_digest":adig,
            "new_asset_digest":adig,"actor_optimizer_step":1,"value_optimizer_step":1,"completed_epochs":1,
            "next_cohort_tick_captured":true,"next_cohort_optimizer_rebound":true
        }),
    );
    fs::write(dir.join("trained.alife-foundation"), asset.encode_canonical().unwrap()).unwrap();
    write_json(&dir.join("actor-checkpoint.json"), &actor);
    write_json(&dir.join("value-checkpoint.json"), &value);
    write_json(
        &dir.join("manifest.json"),
        &ArchivedSuccessManifest {
            schema: 1,
            founder_seed_base: founder,
            entries: vec![ArchivedSuccessEntry {
                episode: dir.join("missing-archive-entry"),
                previous: "parent".into(),
                row: 0,
                action: 211,
                source: crate::FoundationReplaySource {
                    source_revision: "old".into(),
                    policy_version: 1,
                    actor_checkpoint_digest: Blake3Digest::default(),
                    foundation_asset_digest: Blake3Digest::default(),
                    phenotype_hash: PhenotypeHash([0; 4]),
                    compiler_inputs_digest: [0; 4],
                },
                record_digest: [1; 32],
            }],
        },
    );
    dir
}

pub(crate) fn full_residual_correction_fixture_with_source(prepare: impl FnOnce(&Path)) -> Fixture {
    let raw = selected_source_fixture(5124);
    let root = raw.with_file_name(format!("{}-correction", raw.file_name().unwrap().to_str().unwrap()));
    fs::create_dir(&root).unwrap();
    let source = root.join("source");
    fs::rename(raw, &source).unwrap();
    let residual: &[u8] = b"{\"optimizer_updates\":2}";
    fs::write(source.join(crate::foundation_critic_correction::RESIDUAL_UPDATE), residual).unwrap();
    edit_json(&source.join("cycle.json"), |d| {
        d["critic_objective_version"] = 1.into();
        d["critic_residual_update_sha256"] = sha(residual).into();
    });
    fs::create_dir(source.join("nested")).unwrap();
    fs::write(source.join("nested/preserved.bin"), b"exact acquired state").unwrap();
    prepare(&source);
    let target = root.join("target");
    let source_files = snapshot(&source);
    for name in source_files.keys() {
        fs::create_dir_all(target.join(name).parent().unwrap()).unwrap();
        fs::copy(source.join(name), target.join(name)).unwrap();
    }
    edit_json(&target.join("value-checkpoint.json"), |d| {
        let w = d["feature_count"].as_u64().unwrap() as usize + 1;
        d["optimizer_step"] = 6.into();
        d["parameters"][0] = 0.25.into();
        d["parameters"][w] = 0.125.into();
        d["parameters"][2 * w] = 0.015625.into();
    });
    let manifest_path = root.join("RECOVERY-PRESERVED.json");
    write_json(&manifest_path, &json!({"latest_clone": source, "latest_all_file_sha256": source_files}));
    let evidence = root.join("historical.json");
    write_json(&evidence, &json!({"live_qualified": false}));
    write_json(
        &target.join("critic-correction.json"),
        &json!({
            "schema_version":1,"purpose":"critic_only_correction_candidate_clone_validation",
            "created_utc":"2026-10-17T12:00:00Z","source_directory":source,"source_file_sha256":source_files,
            "target_value_checkpoint_sha256":sha(&fs::read(target.join("value-checkpoint.json")).unwrap()),
            "source_policy_version":5124,"actor_optimizer_step":1,"source_value_optimizer_step":1,
            "value_optimizer_step":6,"critic_only_updates":5,"optimizer_reset":false,"value_state_reset":false,
            "biological_objective_version":2,"cycle_receipt_unchanged":true,"no_PPO_cycles_claimed":true,
            "live_qualified":false,
            "qualification_evidence_sha256":{evidence.to_str().unwrap(): sha(&fs::read(&evidence).unwrap())},
            "correction_objective":"full sampled Bellman residual, not Monte Carlo",
            "source_recovery_manifest_sha256":sha(&fs::read(manifest_path).unwrap())
        }),
    );
    Fixture { root, source, target }
}

pub(crate) fn private_fixture(source: &Path) {
    let ap = source.join("actor-checkpoint.json");
    let mut actor: FoundationTrainerCheckpoint = serde_json::from_slice(&fs::read(&ap).unwrap()).unwrap();
    (actor.first_moment[17], actor.second_moment[17], actor.update_ages[17]) = (0.125, 0.03125, 1);
    write_json(&ap, &actor);
    let receipt: FoundationCycleReceipt =
        serde_json::from_slice(&fs::read(source.join("cycle.json")).unwrap()).unwrap();
    let mut world =
        HeadlessScenarioBuilder::new(receipt.seed).agent("private-life", OrganismId(1), Vec3f::ZERO).build().unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        73128,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let pheno = genome.express().unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::newborn(
                OrganismId(1),
                world.entity_id("private-life").unwrap(),
                genome,
                pheno,
                Tick::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    let assets = source.join("world-assets");
    fs::create_dir(&assets).unwrap();
    let bytes = [0, 128, 255, 42, 0, 3];
    fs::write(assets.join("private-sidecar.bin"), bytes).unwrap();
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
fn resident_full_head_json_and_current_roundtrip_preserve_f32_bits() {
    let f = full_residual_correction_fixture_with_source(private_fixture);
    let mut cur = migrate_current_training_checkpoint(&f.target, current_seeds()).unwrap();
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
    let w = cur.handoff.value.feature_count as usize + 1;
    for (i, v) in samples.into_iter().enumerate() {
        let nonneg = if v == 0.0 { v } else { v.abs() };
        cur.handoff.actor.first_moment[i] = v;
        cur.handoff.actor.second_moment[i] = nonneg;
        cur.handoff.actor.update_ages[i] = 1;
        cur.handoff.value.parameters[i] = v;
        cur.handoff.value.parameters[w + i] = v;
        cur.handoff.value.parameters[2 * w + i] = nonneg;
    }
    cur.handoff.validate().unwrap();
    let actor: FoundationTrainerCheckpoint =
        serde_json::from_slice(&serde_json::to_vec(&cur.handoff.actor).unwrap()).unwrap();
    let value: PpoValueHeadCheckpoint =
        serde_json::from_slice(&serde_json::to_vec(&cur.handoff.value).unwrap()).unwrap();
    let path = f.root.join("bit-roundtrip.alife-checkpoint");
    fs::write(&path, cur.encode().unwrap()).unwrap();
    let restored = read_current_training_checkpoint(&path).unwrap();
    let bits = |vs: &[f32]| vs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for dec in [&actor, &restored.handoff.actor] {
        assert_eq!(bits(&dec.weights), bits(&cur.handoff.actor.weights));
        assert_eq!(bits(&dec.first_moment), bits(&cur.handoff.actor.first_moment));
        assert_eq!(bits(&dec.second_moment), bits(&cur.handoff.actor.second_moment));
        assert_eq!(
            (&dec.update_ages, dec.config, &dec.stage_mask, dec.optimizer_step),
            (
                &cur.handoff.actor.update_ages,
                cur.handoff.actor.config,
                &cur.handoff.actor.stage_mask,
                cur.handoff.actor.optimizer_step
            )
        );
    }
    assert_eq!(bits(&value.parameters), bits(&cur.handoff.value.parameters));
    assert_eq!(bits(&restored.handoff.value.parameters), bits(&cur.handoff.value.parameters));
    assert_eq!(restored.handoff.value.last_updated_policy_version, cur.handoff.value.last_updated_policy_version);
    assert_eq!(restored.handoff.value.optimizer_step, cur.handoff.value.optimizer_step);
    assert_eq!((&restored.life, &restored.handoff.compiler_inputs), (&cur.life, &cur.handoff.compiler_inputs));
}

#[test]
fn current_checkpoint_migration_relocates_without_any_legacy_dependencies() {
    let f = full_residual_correction_fixture_with_source(private_fixture);
    let legacy = load_cycle_continuation(&f.target, None).unwrap();
    let cur = migrate_current_training_checkpoint(&f.target, current_seeds()).unwrap();
    assert_eq!(
        (&cur.handoff.actor, &cur.handoff.value, cur.handoff.value.optimizer_step),
        (&legacy.actor, &legacy.value, 6)
    );
    let comp_bytes = serde_json::to_vec(&cur.handoff.compiler_inputs).unwrap();
    let bytes = cur.encode().unwrap();
    let first = f.root.join("current.alife-checkpoint");
    fs::write(&first, &bytes).unwrap();
    let reloc = f.root.join("relocated");
    fs::create_dir(&reloc).unwrap();
    let copy = reloc.join("current.alife-checkpoint");
    fs::copy(&first, &copy).unwrap();
    fs::remove_file(&first).unwrap();
    fs::remove_dir_all(&f.target).unwrap();
    fs::remove_dir_all(&f.source).unwrap();
    let restored = read_current_training_checkpoint(&copy).unwrap();
    assert_eq!(serde_json::to_vec(&restored.handoff.compiler_inputs).unwrap(), comp_bytes);
    assert_eq!(restored, cur);
    let rep = inspect_current_training_checkpoint(&copy).unwrap();
    assert_eq!(rep["seeds"]["excluded_ranges"], serde_json::to_value(&cur.seeds.excluded_ranges).unwrap());
    assert_eq!(rep["seeds"]["excluded_range_count"], cur.seeds.excluded_ranges.len());
    assert_eq!(rep["seeds"]["pending_range"], serde_json::to_value(cur.seeds.pending_range).unwrap());
    assert_eq!(rep["seeds"]["historical_freshness"], cur.seeds.historical_freshness);
    assert_eq!(fs::read(&copy).unwrap(), bytes);
    let adm = load_cycle_continuation(&copy, None).unwrap();
    assert_eq!(
        (&adm.actor, &adm.value, adm.policy_version, adm.founder_seed_base),
        (&legacy.actor, &legacy.value, legacy.policy_version, legacy.founder_seed_base)
    );
    assert_eq!(adm.asset.encode_canonical().unwrap(), legacy.asset.encode_canonical().unwrap());
    assert!(load_cycle_continuation(&copy, Some(1)).is_err());
    assert_eq!(fs::read_dir(&reloc).unwrap().count(), 1);
    let ext = reloc.join("extracted-private");
    extract_current_training_life(&copy, &ext).unwrap();
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(ext.join("world.json"), ext.join("world-assets")).unwrap();
    assert_eq!(serde_json::to_string(&loaded.save).unwrap(), cur.life.as_ref().unwrap().world_json);
    assert_eq!(loaded.save.world.organism_records.as_ref().unwrap().len(), 1);
    assert_eq!(fs::read(ext.join("world-assets/private-sidecar.bin")).unwrap(), [0, 128, 255, 42, 0, 3]);
    if let Some(output) = std::env::var_os("ALIFE_CURRENT_FIXTURE_OUTPUT") {
        use std::io::Write;
        let mut exp = cur.clone();
        exp.seeds.excluded_ranges = vec![[exp.seed, exp.seed]];
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(output).unwrap();
        file.write_all(&exp.encode().unwrap()).unwrap();
        file.sync_all().unwrap();
    }
    let mut corrupt = cur;
    corrupt.life.as_mut().unwrap().assets_base64.clear();
    fs::write(&copy, corrupt.encode().unwrap()).unwrap();
    assert!(read_current_training_checkpoint(&copy).is_err());
}

#[test]
fn current_checkpoint_rejects_corrupt_or_truncated_state_and_legacy_tampering() {
    let f = full_residual_correction_fixture_with_source(private_fixture);
    let ckpt = migrate_current_training_checkpoint(&f.target, current_seeds()).unwrap();
    let bytes = ckpt.encode().unwrap();
    for len in [0, 16, 24, 55, 56, bytes.len() - 1] {
        assert!(alife_training::CurrentTrainingCheckpointV1::decode(&bytes[..len]).is_err());
    }
    for idx in [0, 17, 25, 60, bytes.len() - 1] {
        let mut c = bytes.clone();
        c[idx] ^= 1;
        assert!(alife_training::CurrentTrainingCheckpointV1::decode(&c).is_err());
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(alife_training::CurrentTrainingCheckpointV1::decode(&trailing).is_err());
    let mut wrong = ckpt;
    wrong.handoff.actor.first_moment[0] = f32::NAN;
    assert!(wrong.encode().is_err());
    let p = f.target.join("actor-checkpoint.json");
    let mut actor: FoundationTrainerCheckpoint = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    actor.first_moment[0] = 0.25;
    write_json(&p, &actor);
    assert!(migrate_current_training_checkpoint(&f.target, current_seeds()).is_err());
}
