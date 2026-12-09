#![cfg(feature = "cpu-backend")]
//! Disposable native fixtures only. These tests exercise collection and recovery,
//! not a retained brain, live training run, or evidence of learned competence.

use alife_core::{BrainCapacityClass, PhenotypeCompiler, PhenotypeCompilerInputs};
use alife_training::{cpu::*, FoundationTrainerCheckpoint, FoundationTrainingBackendV1};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct FixtureDirectory(PathBuf);
impl FixtureDirectory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "alife-collect-only-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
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

fn fixture_config(output: PathBuf, seed: u64) -> CpuContinuationConfig {
    CpuContinuationConfig {
        previous: None,
        output,
        seed,
        ticks: 6,
        temperature: 0.9,
        fixture: true,
    }
}
fn source_config(previous: PathBuf, output: PathBuf, seed: u64) -> CpuContinuationConfig {
    CpuContinuationConfig {
        previous: Some(previous),
        output,
        seed,
        ticks: 6,
        temperature: 0.9,
        fixture: false,
    }
}
fn load<T: serde::de::DeserializeOwned>(path: impl AsRef<Path>) -> T {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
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
fn assert_no_training_output(output: &Path) {
    for name in [
        "cpu-cycle.json",
        "trained.alife-foundation",
        "training-handoff.json",
        "actor-checkpoint.json",
        "value-checkpoint.json",
    ] {
        assert!(!output.join(name).exists(), "collection published {name}");
    }
}
fn assert_zero_offline_updates(output: &Path) {
    let metadata: serde_json::Value = load(output.join("collection-metadata.json"));
    assert_eq!(
        metadata["offline_actor_optimizer_updates"].as_u64(),
        Some(0)
    );
    assert_eq!(
        metadata["offline_value_optimizer_updates"].as_u64(),
        Some(0)
    );
}
fn assignment(collection: &CpuCollectedEpisode, seed: u64) -> CpuCollectorAssignmentV1 {
    let checkpoint = collection.host_checkpoint().unwrap();
    CpuCollectorAssignmentV1 {
        collector_run_id: "synthetic-collect-only".into(),
        backend: FoundationTrainingBackendV1::NativeCpu,
        producer_revision: "synthetic-fixture-v1".into(),
        world_seed: seed,
        sampling_seed: (seed as u32) ^ ((seed >> 32) as u32),
        sampling_counter_start: 0,
        sampling_counter_end: checkpoint.sampling_counter,
        lesson: "native-default-fixture".into(),
        episode_config_sha256: [1; 32],
    }
}
fn restore_trainer(
    inputs: &PhenotypeCompilerInputs,
    actor: FoundationTrainerCheckpoint,
) -> CpuFoundationTrainer {
    let phenotype =
        PhenotypeCompiler::compile_validated(inputs, &BrainCapacityClass::n2048()).unwrap();
    CpuFoundationTrainer::from_checkpoint(
        phenotype,
        inputs.n2048_candidate_asset().unwrap().clone(),
        actor,
    )
    .unwrap()
}

#[test]
fn fixture_collection_roundtrips_private_recovery_and_admits_without_optimizer_updates() {
    let root = FixtureDirectory::new();
    let seed = 0x62_1101;
    let output = root.join("collection");
    let collection =
        collect_cpu_episode(fixture_config(output.clone(), seed), &mut DefaultCpuEpisode).unwrap();
    let actor = collection.actor_checkpoint();
    let critic = collection.value_checkpoint();
    assert_eq!(actor.optimizer_step, 0);
    assert_eq!(critic.optimizer_step, 0);
    assert!(actor.update_ages.iter().all(|age| *age == 0));
    assert!(actor
        .first_moment
        .iter()
        .chain(&actor.second_moment)
        .all(|moment| *moment == 0.));
    assert!(critic.parameters.iter().all(|parameter| *parameter == 0.));
    assert_eq!(actor, load(output.join("collection-actor-checkpoint.json")));
    assert_eq!(critic, load(output.join("initial-value-checkpoint.json")));
    assert_zero_offline_updates(&output);
    assert_no_training_output(&output);

    let checkpoint = collection.host_checkpoint().unwrap();
    assert!(checkpoint.sampling_counter >= 2);
    assert!(checkpoint.residents.iter().any(|resident| resident
        .neural
        .eligibility
        .iter()
        .any(|value| *value != 0.)));
    let inputs = collection.compiler_inputs().clone();
    let trainer = restore_trainer(&inputs, actor.clone());
    let value = CpuValueHead::from_checkpoint(critic.clone()).unwrap();
    let restored = CpuCanonicalHost::from_checkpoint(checkpoint.clone(), &trainer).unwrap();
    assert_eq!(
        serde_json::to_vec(&restored.checkpoint(&trainer).unwrap()).unwrap(),
        serde_json::to_vec(&checkpoint).unwrap()
    );
    let private_bytes = fs::read(cpu_private_checkpoint_path(&output).unwrap()).unwrap();
    assert_eq!(
        read_cpu_private_checkpoint_bytes(&output, u64::MAX).unwrap(),
        serde_json::to_vec(&checkpoint).unwrap()
    );
    let config = collection.config();
    let version = collection.policy_version();
    let planned = assignment(&collection, seed);
    let _commit = collection.seal(planned.clone()).unwrap();
    let shard = read_cpu_collector_output(&output).unwrap();
    assert_eq!(shard.assignment, planned);
    assert_eq!(
        fs::read(cpu_private_checkpoint_path(&output).unwrap()).unwrap(),
        private_bytes
    );
    let admitted = admit_cpu_collector_shards(
        &trainer,
        &value,
        &inputs,
        config,
        version,
        std::slice::from_ref(&planned),
        vec![shard],
        3,
        2,
    )
    .unwrap();
    assert!(!admitted.windows().is_empty());
    assert_eq!(trainer.checkpoint(), actor);
    assert_eq!(value.checkpoint(), critic);
    assert_no_training_output(&output);
    let sealed_before = snapshot(&output);
    let implicit_continuation = root.join("must-not-promote-collection");
    assert!(run_cpu_continuation(
        source_config(output.clone(), implicit_continuation.clone(), seed + 1),
        &mut DefaultCpuEpisode,
    )
    .is_err());
    assert!(!implicit_continuation.exists());
    assert_eq!(snapshot(&output), sealed_before);
}
