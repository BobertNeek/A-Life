#![cfg(feature = "cpu-backend")]
//! Disposable synthetic native hosts prove coordinator boundaries and optimizer
//! continuity. They do not measure learned competence or cooperative synergy.

use alife_core::*;
use alife_runtime::canonical_preparation::foundation_construction_development;
use alife_training::{cpu::*, *};
use alife_world::*;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const VERSION: u64 = 7400;
const WORLD_SEED: u64 = 0x7A_1123;

struct FixtureDirectory(PathBuf);
impl FixtureDirectory {
    fn new() -> Self {
        static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "alife-cooperative-round-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn config() -> PpoConfig {
    PpoConfig {
        temperature: 0.9,
        epochs: 1,
        ..Default::default()
    }
}
fn write_json(path: impl AsRef<Path>, value: &impl serde::Serialize) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}
fn file_hash(path: impl AsRef<Path>) -> [u8; 32] {
    Sha256::digest(fs::read(path).unwrap()).into()
}
fn tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(root: &Path, directory: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_owned(),
                    fs::read(path).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    visit(root, root, &mut files);
    files
}

fn fixture_source() -> FoundationTrainingHandoffV1 {
    let builtin =
        FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let game = create_canonical_new_game_with_n2048_candidate(&game_config(), &builtin).unwrap();
    let record = game.world.organism_registry().iter().next().unwrap();
    let genome = record.phenotype().brain_genome.clone();
    let capacity = BrainCapacityClass::n2048();
    let development = foundation_construction_development(
        &genome,
        &capacity,
        &record.phenotype().development_state_at(Tick::ZERO).unwrap(),
    )
    .unwrap();
    let base = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let asset = FoundationWeightAsset::from_trained_weights(
        &base,
        base.synapses().iter().map(|s| s.genetic_weight()).collect(),
        TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let (phenotype, inputs) =
        PhenotypeCompiler::compile_n2048_foundation_candidate(genome, development, asset.clone())
            .unwrap();
    // Keep one frozen coordinate with its own retained history as well as a
    // complete nonzero trainable Adam history. No checkpoint is loaded privately.
    let count = phenotype.synapses().len();
    let mut trainer = CpuFoundationTrainer::new(
        phenotype.clone(),
        asset,
        StageTrainableMask::from_synapse_indices(
            &phenotype,
            &(0..count as u32 - 1).collect::<Vec<_>>(),
        )
        .unwrap(),
        AdamWConfig::default(),
    )
    .unwrap();
    let mut actor = trainer.checkpoint();
    actor.optimizer_step = 16_684;
    actor.update_ages = (0..count)
        .map(|index| 16_684 - (index % 3) as u32)
        .collect();
    actor.first_moment.fill(0.001);
    actor.second_moment.fill(0.002);
    trainer.restore_checkpoint(actor.clone()).unwrap();
    let n = phenotype.neuron_count() as usize + 1;
    let mut parameters = vec![0.; 3 * n];
    parameters[..n].fill(0.001);
    parameters[n..2 * n].fill(0.002);
    parameters[2 * n..].fill(0.003);
    FoundationTrainingHandoffV1::new(
        FoundationTrainingBackendV1::NativeCpu,
        VERSION - 1,
        inputs,
        actor,
        PpoValueHeadCheckpoint {
            feature_count: phenotype.neuron_count(),
            optimizer_step: 19_800,
            parameters,
            last_updated_policy_version: Some(VERSION - 1),
        },
    )
    .unwrap()
}
fn game_config() -> CanonicalNewGameConfig {
    let mut config = CanonicalNewGameConfig::phase3(WORLD_SEED, 1).unwrap();
    config.brain_class = BrainScaleTier::Standard2048;
    config
}
fn learner(source: &FoundationTrainingHandoffV1) -> (CpuFoundationTrainer, CpuValueHead) {
    let admitted = source.clone().admit().unwrap();
    (
        CpuFoundationTrainer::from_checkpoint(
            admitted.phenotype,
            admitted.foundation,
            admitted.actor,
        )
        .unwrap(),
        CpuValueHead::from_checkpoint(admitted.value).unwrap(),
    )
}

struct RoundFixture {
    root: FixtureDirectory,
    source_path: PathBuf,
    source: FoundationTrainingHandoffV1,
    snapshot: CpuCollectionSnapshotV1,
    collectors: Vec<CpuCooperativeRoundInput>,
    members: Vec<CpuCooperativeRoundMemberV1>,
}
impl RoundFixture {
    fn new() -> Self {
        let root = FixtureDirectory::new();
        let source_path = root.join("explicit-synthetic-source.json");
        let source = fixture_source();
        write_json(&source_path, &source);
        let (trainer, value) = learner(&source);
        let snapshot = CpuCollectionSnapshotV1::capture(
            &trainer,
            &value,
            &source.compiler_inputs,
            config(),
            VERSION,
        )
        .unwrap();
        let mut collectors = Vec::new();
        let mut members = Vec::new();
        for (run, seed) in [("a-complementary", 42), ("b-integration", 43)] {
            let directory = root.join(run);
            fs::create_dir(&directory).unwrap();
            let game = create_canonical_new_game_with_n2048_candidate(
                &game_config(),
                source.compiler_inputs.n2048_candidate_asset().unwrap(),
            )
            .unwrap();
            let mut host = CpuCanonicalHost::new_cohort(game, &trainer, seed).unwrap();
            let mut decisions = Vec::new();
            for _ in 0..4 {
                decisions.extend(host.step(&trainer, config().temperature).unwrap().decisions);
            }
            assert_eq!(decisions.len(), 4);
            let checkpoint = host.checkpoint(&trainer).unwrap();
            let record = host
                .world()
                .organism_registry()
                .get(decisions[0].organism_id)
                .unwrap()
                .clone();
            let shard = CpuCollectorShardV1::seal(
                snapshot.clone(),
                CpuCollectorAssignmentV1 {
                    collector_run_id: run.into(),
                    backend: FoundationTrainingBackendV1::NativeCpu,
                    producer_revision: "synthetic-coordinator-fixture-v1".into(),
                    world_seed: WORLD_SEED,
                    sampling_seed: seed,
                    sampling_counter_start: 0,
                    sampling_counter_end: checkpoint.sampling_counter,
                    lesson: format!("synthetic-{run}"),
                    episode_config_sha256: [1; 32],
                },
                vec![CpuCollectorTrajectoryV1 {
                    final_record: record,
                    decisions,
                }],
            )
            .unwrap();
            fs::write(
                directory.join("collection-policy.alife-foundation"),
                source
                    .compiler_inputs
                    .n2048_candidate_asset()
                    .unwrap()
                    .encode_canonical()
                    .unwrap(),
            )
            .unwrap();
            write_json(
                directory.join("collection-compiler-inputs.json"),
                &source.compiler_inputs,
            );
            write_json(
                directory.join("collection-actor-checkpoint.json"),
                &source.actor,
            );
            write_json(
                directory.join("initial-value-checkpoint.json"),
                &source.value,
            );
            write_json(directory.join("collector-checkpoint.json"), &checkpoint);
            write_cpu_collector_output(&directory, &shard).unwrap();
            members.push(CpuCooperativeRoundMemberV1 {
                assignment: shard.assignment,
                collector_commit_sha256: file_hash(directory.join(CPU_COLLECTOR_COMMIT_FILE)),
            });
            collectors.push(CpuCooperativeRoundInput {
                collector_run_id: run.into(),
                directory,
            });
        }
        Self {
            root,
            source_path,
            source,
            snapshot,
            collectors,
            members,
        }
    }
    fn plan(&self, round_id: &str) -> CpuCooperativeRoundPlanV1 {
        self.plan_with(round_id, self.snapshot.clone(), self.members.clone())
    }
    fn plan_with(
        &self,
        round_id: &str,
        snapshot: CpuCollectionSnapshotV1,
        members: Vec<CpuCooperativeRoundMemberV1>,
    ) -> CpuCooperativeRoundPlanV1 {
        CpuCooperativeRoundPlanV1::seal(
            round_id.into(),
            file_hash(&self.source_path),
            snapshot,
            config(),
            2,
            1,
            4,
            members,
        )
        .unwrap()
    }
    fn protected_bytes(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut bytes = BTreeMap::new();
        bytes.insert(
            self.source_path.clone(),
            fs::read(&self.source_path).unwrap(),
        );
        for collector in &self.collectors {
            for (path, data) in tree(&collector.directory) {
                bytes.insert(collector.directory.join(path), data);
            }
        }
        bytes
    }
    fn assert_protected(&self, expected: &BTreeMap<PathBuf, Vec<u8>>) {
        assert_eq!(&self.protected_bytes(), expected);
    }
}

#[test]
fn two_collectors_update_one_history_and_retry_preserves_the_completed_round() {
    let fixture = RoundFixture::new();
    let plan = fixture.plan("synthetic-two-collector-proof");
    let protected = fixture.protected_bytes();
    let shards = fixture
        .collectors
        .iter()
        .map(|input| read_cpu_collector_output(&input.directory).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        shards[0].trajectories[0].final_record.organism_id(),
        shards[1].trajectories[0].final_record.organism_id()
    );
    let (mut expected_actor, mut expected_value) = learner(&fixture.source);
    let cohort = admit_cpu_collector_shards(
        &expected_actor,
        &expected_value,
        &fixture.source.compiler_inputs,
        config(),
        VERSION,
        &fixture
            .members
            .iter()
            .map(|member| member.assignment.clone())
            .collect::<Vec<_>>(),
        shards,
        2,
        1,
    )
    .unwrap();
    let expected_ids = cohort.window_trajectories().to_vec();
    let expected_update = cohort
        .train(
            &mut expected_actor,
            &mut expected_value,
            &fixture.source.compiler_inputs,
            config(),
            4,
        )
        .unwrap();
    let before_rebind = expected_actor.checkpoint();
    let output = fixture.root.join("central-result");
    let result =
        run_cpu_cooperative_round(&fixture.source_path, &plan, &fixture.collectors, &output)
            .unwrap();
    assert_eq!(result.plan, plan);
    assert_eq!(result.source_handoff, fixture.source);
    assert_eq!(result.update, expected_update);
    assert_eq!(result.windows, 4);
    assert_eq!(result.training_rows, 6);
    assert_eq!(result.window_trajectories, expected_ids);
    assert_eq!(
        result.window_trajectories[0].collector_run_id,
        "a-complementary"
    );
    assert_eq!(
        result.window_trajectories[2].collector_run_id,
        "b-integration"
    );
    assert_eq!(result.output_handoff.policy_version, VERSION);
    assert_eq!(
        result.output_handoff.origin,
        FoundationTrainingBackendV1::NativeCpu
    );
    result.output_handoff.validate().unwrap();
    assert_eq!(result.output_handoff.actor.optimizer_step, 16_685);
    assert_eq!(result.output_handoff.value.optimizer_step, 19_801);
    assert_eq!(result.output_handoff.value, expected_value.checkpoint());
    let next_inputs = &result.output_handoff.compiler_inputs;
    let next =
        PhenotypeCompiler::compile_validated(next_inputs, &BrainCapacityClass::n2048()).unwrap();
    expected_actor
        .rebind_for_next_cohort(next, next_inputs.n2048_candidate_asset().unwrap().clone())
        .unwrap();
    assert_eq!(result.output_handoff.actor, expected_actor.checkpoint());
    assert_eq!(
        result.output_handoff.actor.first_moment,
        before_rebind.first_moment
    );
    assert_eq!(
        result.output_handoff.actor.second_moment,
        before_rebind.second_moment
    );
    assert_eq!(
        result.output_handoff.actor.update_ages,
        before_rebind.update_ages
    );
    assert_eq!(
        result.output_handoff.actor.stage_mask,
        fixture.source.actor.stage_mask
    );
    let frozen = fixture.source.actor.weights.len() - 1;
    assert_eq!(
        result.output_handoff.actor.weights[frozen],
        fixture.source.actor.weights[frozen]
    );
    assert_eq!(
        result.output_handoff.actor.update_ages[frozen],
        fixture.source.actor.update_ages[frozen]
    );
    assert_ne!(
        result.output_handoff.actor.first_moment,
        fixture.source.actor.first_moment
    );
    assert_ne!(
        result.output_handoff.value.parameters,
        fixture.source.value.parameters
    );
    let completed = tree(&output);
    let read = read_cpu_cooperative_round(&output).unwrap();
    let retried =
        run_cpu_cooperative_round(&fixture.source_path, &plan, &fixture.collectors, &output)
            .unwrap();
    assert_eq!(read.payload_sha256, result.payload_sha256);
    assert_eq!(retried.output_handoff, result.output_handoff);
    assert_eq!(retried.update, result.update);
    assert_eq!(tree(&output), completed);
    fixture.assert_protected(&protected);
}

// Deliberately repair transport integrity after synthetic corruption: a valid
// content hash must not bypass the reader's optimizer-continuity checks.
fn reseal_result(result: &mut CpuCooperativeRoundResultV1) {
    let mut digest = Sha256::new();
    digest.update(b"ALIFE-CPU-COOPERATIVE-ROUND-RESULT-V1");
    serde_json::to_writer(
        &mut digest,
        &(
            result.schema_version,
            &result.mode,
            &result.plan,
            &result.source_handoff,
            &result.output_handoff,
            &result.update,
            result.windows,
            result.training_rows,
            &result.window_trajectories,
        ),
    )
    .unwrap();
    result.payload_sha256 = digest.finalize().into();
}

#[test]
fn recomputed_result_seals_cannot_authorize_age_frozen_history_or_compiler_changes() {
    let fixture = RoundFixture::new();
    let plan = fixture.plan("semantic-result-validation");
    let output = fixture.root.join("resealed-invalid-result");
    let original =
        run_cpu_cooperative_round(&fixture.source_path, &plan, &fixture.collectors, &output)
            .unwrap();
    let protected = fixture.protected_bytes();
    for corruption in [
        "trainable-age-reset",
        "frozen-moment-change",
        "inherited-parent-change",
    ] {
        let mut changed = original.clone();
        match corruption {
            "trainable-age-reset" => {
                changed.output_handoff.actor.update_ages[0] = fixture.source.actor.update_ages[0];
            }
            "frozen-moment-change" => {
                *changed
                    .output_handoff
                    .actor
                    .first_moment
                    .last_mut()
                    .unwrap() += 0.001;
            }
            "inherited-parent-change" => {
                let mut genome = fixture.source.compiler_inputs.genome().clone();
                genome.parent_genome_ids.push(GenomeId(0xFEED_1234));
                let (phenotype, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(
                    genome,
                    fixture.source.compiler_inputs.development().clone(),
                    changed
                        .output_handoff
                        .compiler_inputs
                        .n2048_candidate_asset()
                        .unwrap()
                        .clone(),
                )
                .unwrap();
                changed.output_handoff.actor.phenotype_hash = phenotype.phenotype_hash();
                changed.output_handoff.compiler_inputs = inputs;
            }
            _ => unreachable!(),
        }
        changed.output_handoff.validate().unwrap();
        reseal_result(&mut changed);
        write_json(output.join(CPU_COOPERATIVE_ROUND_RESULT_FILE), &changed);
        let before = tree(&output);
        assert!(read_cpu_cooperative_round(&output).is_err(), "{corruption}");
        assert!(
            run_cpu_cooperative_round(&fixture.source_path, &plan, &fixture.collectors, &output,)
                .is_err(),
            "{corruption}"
        );
        assert_eq!(tree(&output), before);
    }
    fixture.assert_protected(&protected);
}
