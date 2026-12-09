//! Exact, reusable handoff for this runner. Native cycles keep their existing
//! admission path; simulator continuation never impersonates a native cycle.
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct Continuation {
    schema_version: u16,
    complete: bool,
    receipt_file: String,
    execution_domain: ExecutionDomain,
    seed: u64,
    historical_freshness: String,
    policy_version: u64,
    founder_seed_base: u64,
    biological_objective_version: u16,
    critic_objective_version: u16,
    actor_optimizer_step: u32,
    value_optimizer_step: u32,
    next_cohort_optimizer_rebound: bool,
    next_cohort_decision_checked: bool,
    optimizer_reset: bool,
    source: SourceIdentity,
    files: BTreeMap<String, [u8; 32]>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
enum ExecutionDomain {
    GpuWgsl,
}

/// Exact parent bytes, including its manifest when the parent is rehearsal.
/// This records ancestry without claiming a native cycle took place.
#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct SourceIdentity {
    policy_version: u64,
    founder_seed_base: u64,
    foundation_digest: alife_core::Blake3Digest,
    actor_optimizer_step: u32,
    value_optimizer_step: u32,
    file_digests: Vec<SourceFileIdentity>,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct SourceFileIdentity {
    file_name: String,
    encoded_bytes: usize,
    digest: alife_core::Blake3Digest,
}

impl SourceIdentity {
    fn from_inspection(source: &crate::FoundationCheckpointInspection) -> Result<Self> {
        // Decode only this typed subset; admission-only flags and SHA-256 display
        // fields remain in the complete rehearsal receipt.
        Ok(serde_json::from_value(serde_json::to_value(source)?)?)
    }

    fn valid_for(&self, manifest: &Continuation) -> bool {
        let expected: Vec<_> = if self
            .file_digests
            .iter()
            .any(|file| file.file_name == "cycle.json")
        {
            vec![
                "cycle.json",
                "trained.alife-foundation",
                "actor-checkpoint.json",
                "value-checkpoint.json",
            ]
        } else {
            FILES
                .into_iter()
                .chain(["rehearsal-continuation.json"])
                .collect()
        };
        self.policy_version.checked_add(1) == Some(manifest.policy_version)
            && self.founder_seed_base == manifest.founder_seed_base
            && self.actor_optimizer_step.checked_add(1) == Some(manifest.actor_optimizer_step)
            && self.value_optimizer_step.checked_add(1) == Some(manifest.value_optimizer_step)
            && self.file_digests.len() == expected.len()
            && expected.iter().all(|name| {
                self.file_digests
                    .iter()
                    .filter(|file| file.file_name == *name)
                    .count()
                    == 1
            })
    }
}

#[derive(serde::Deserialize)]
struct ReceiptIdentity {
    schema: String,
    source: SourceIdentity,
    config: ReceiptConfig,
    collection_policy: u64,
    actor_optimizer_before: u32,
    actor_optimizer_after: u32,
    value_optimizer_before: u32,
    value_optimizer_after: u32,
    trained_decisions: usize,
    first_update_covers_all_trainable_attempts: bool,
    historical_freshness: String,
    #[serde(default)]
    decisions: usize,
    #[serde(default)]
    holdout_decisions: usize,
}

#[derive(serde::Deserialize)]
struct ReceiptConfig {
    seed: u64,
    expected_source_policy: u64,
    #[serde(default)]
    collection_wall_limit_seconds: Option<u64>,
    #[serde(default)]
    qualification_wall_limit_seconds: Option<u64>,
}

#[derive(serde::Deserialize)]
struct ResidualIdentity {
    objective_version: u16,
    initial_age: u32,
    final_age: u32,
    #[serde(rename = "Adam_reset")]
    adam_reset: bool,
}

const FILES: [&str; 5] = [
    "trained.alife-foundation",
    "actor-checkpoint.json",
    "value-checkpoint.json",
    "critic-residual-update.json",
    "rehearsal.json",
];
fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(64 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > 64 * 1024 * 1024 {
        return Err("continuation file exceeds 64 MiB".into());
    }
    Ok(bytes)
}

pub(super) fn inspect(
    source: &Path,
    expected: u64,
) -> Result<crate::FoundationCheckpointInspection> {
    if !source.join("rehearsal-continuation.json").try_exists()? {
        return crate::inspect_foundation_checkpoint(source, expected);
    }
    let manifest_bytes = read_bounded(&source.join("rehearsal-continuation.json"))?;
    inspect_package(source, expected, &manifest_bytes, true)
}

// Candidate verification happens before marker publication. Only this private
// pre-publication path can omit the final timing check; source admission cannot.
fn inspect_package(
    source: &Path,
    expected: u64,
    manifest_bytes: &[u8],
    require_completion: bool,
) -> Result<crate::FoundationCheckpointInspection> {
    let manifest: Continuation = serde_json::from_slice(manifest_bytes)?;
    if manifest.schema_version != 2
        || !manifest.complete
        || manifest.receipt_file != "rehearsal.json"
        || manifest.seed == 0
        || manifest.historical_freshness != "unknown"
        || manifest.policy_version != expected
        || manifest.founder_seed_base == 0
        || manifest.biological_objective_version != 2
        || manifest.critic_objective_version != 1
        || !manifest.next_cohort_optimizer_rebound
        || !manifest.next_cohort_decision_checked
        || manifest.optimizer_reset
        || manifest.files.len() != FILES.len()
        || !manifest.source.valid_for(&manifest)
    {
        return Err("invalid simulator continuation contract".into());
    }
    let mut bytes = BTreeMap::new();
    for name in FILES {
        let payload = read_bounded(&source.join(name))?;
        if manifest.files.get(name) != Some(blake3::hash(&payload).as_bytes()) {
            return Err("simulator continuation file digest mismatch".into());
        }
        bytes.insert(name, payload);
    }
    let receipt: ReceiptIdentity = serde_json::from_slice(&bytes["rehearsal.json"])?;
    let residual: ResidualIdentity = serde_json::from_slice(&bytes["critic-residual-update.json"])?;
    if receipt.schema != "alife.simulator-rehearsal.v1"
        || receipt.source != manifest.source
        || receipt.config.seed != manifest.seed
        || receipt.config.expected_source_policy != manifest.source.policy_version
        || receipt.historical_freshness != manifest.historical_freshness
        || receipt.collection_policy != expected
        || receipt.actor_optimizer_before != manifest.source.actor_optimizer_step
        || receipt.actor_optimizer_after != manifest.actor_optimizer_step
        || receipt.value_optimizer_before != manifest.source.value_optimizer_step
        || receipt.value_optimizer_after != manifest.value_optimizer_step
        || receipt.trained_decisions == 0
        || !receipt.first_update_covers_all_trainable_attempts
        || residual.objective_version != manifest.critic_objective_version
        || residual.initial_age != manifest.source.value_optimizer_step
        || residual.final_age != manifest.value_optimizer_step
        || residual.adam_reset
    {
        return Err(
            "simulator receipt disagrees with source ancestry or optimizer continuation".into(),
        );
    }
    if require_completion && receipt.config.qualification_wall_limit_seconds.is_some() {
        require_qualification_completion(source, &receipt)?;
    }
    let asset = FoundationWeightAsset::decode_canonical(&bytes["trained.alife-foundation"])?;
    let actor: alife_training::FoundationTrainerCheckpoint =
        serde_json::from_slice(&bytes["actor-checkpoint.json"])?;
    let value: alife_training::PpoValueHeadCheckpoint =
        serde_json::from_slice(&bytes["value-checkpoint.json"])?;
    let phenotype = crate::foundation_archived_success_replay::compile_source(
        asset.clone(),
        1,
        manifest.founder_seed_base,
    )?;
    actor.validate_for(&phenotype, asset.digest())?;
    if actor.optimizer_step != manifest.actor_optimizer_step
        || value.optimizer_step != manifest.value_optimizer_step
        || value.last_updated_policy_version != Some(expected)
        || value.feature_count != phenotype.neuron_count()
        || actor
            .weights
            .iter()
            .zip(asset.weights())
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("simulator optimizer handoff disagrees with exported policy".into());
    }
    PpoTrainingState::from_checkpoint(value)?;
    bytes.insert("rehearsal-continuation.json", manifest_bytes.to_vec());
    Ok(crate::FoundationCheckpointInspection {
        expected_policy_version: expected,
        policy_version: expected,
        founder_seed_base: manifest.founder_seed_base,
        foundation_digest: asset.digest(),
        actor_optimizer_step: actor.optimizer_step,
        value_optimizer_step: manifest.value_optimizer_step,
        file_digests: FILES
            .into_iter()
            .chain(["rehearsal-continuation.json"])
            .map(|name| {
                use sha2::{Digest, Sha256};
                crate::FoundationCheckpointFileDigest {
                    file_name: name,
                    encoded_bytes: bytes[name].len(),
                    digest: alife_core::Blake3Digest::from_bytes(
                        *blake3::hash(&bytes[name]).as_bytes(),
                    ),
                    sha256: format!("{:x}", Sha256::digest(&bytes[name])),
                }
            })
            .collect(),
        neural_execution: false,
        weights_modified: false,
        archive_checked: false,
    })
}

#[derive(serde::Deserialize)]
struct CompletionTiming {
    schema: String,
    status: String,
    error: Option<String>,
    collection_allowance_seconds: u64,
    qualification_allowance_seconds: Option<u64>,
    elapsed_seconds: f64,
    training_decisions: usize,
    holdout_decisions: usize,
    stages: Vec<CompletionStage>,
}
#[derive(serde::Deserialize)]
struct CompletionStage {
    name: String,
    status: String,
    error: Option<String>,
    started_seconds: f64,
    elapsed_seconds: Option<f64>,
}

fn require_qualification_completion(source: &Path, receipt: &ReceiptIdentity) -> Result<()> {
    let timing: CompletionTiming =
        serde_json::from_slice(&read_bounded(&source.join("stage-timing.json"))?)?;
    let completed_stage = |name: &str| {
        timing
            .stages
            .iter()
            .filter(|stage| stage.name == name)
            .count()
            == 1
    };
    let allowance = receipt
        .config
        .qualification_wall_limit_seconds
        .filter(|seconds| *seconds > 0)
        .ok_or("invalid total rehearsal allowance")?;
    if timing.schema != "alife.simulator-rehearsal-timing.v1"
        || timing.status != "completed"
        || timing.error.is_some()
        || receipt.config.collection_wall_limit_seconds != Some(timing.collection_allowance_seconds)
        || timing.qualification_allowance_seconds != Some(allowance)
        || !timing.elapsed_seconds.is_finite()
        || !(0.0..allowance as f64).contains(&timing.elapsed_seconds)
        || timing.training_decisions != receipt.decisions
        || timing.holdout_decisions != receipt.holdout_decisions
        || timing.training_decisions == 0
        || timing.holdout_decisions == 0
        || !completed_stage("execution_and_resource_release")
        || !completed_stage("completion_publication")
        || timing.stages.iter().any(|stage| {
            stage.status != "completed"
                || stage.error.is_some()
                || !stage.started_seconds.is_finite()
                || stage.started_seconds < 0.0
                || stage.elapsed_seconds.is_none_or(|elapsed| {
                    !elapsed.is_finite()
                        || elapsed < 0.0
                        || stage.started_seconds + elapsed > timing.elapsed_seconds
                })
        })
    {
        return Err(
            "qualification continuation lacks completed in-budget finalization timing".into(),
        );
    }
    Ok(())
}

pub(super) fn read_verified(
    source: &Path,
    name: &str,
    inspection: &crate::FoundationCheckpointInspection,
) -> Result<Vec<u8>> {
    let bytes = read_bounded(&source.join(name))?;
    let expected = inspection
        .file_digests
        .iter()
        .find(|file| file.file_name == name)
        .ok_or("source inspection omitted required file")?;
    if bytes.len() != expected.encoded_bytes
        || blake3::hash(&bytes).as_bytes() != expected.digest.bytes()
    {
        return Err("source changed after checkpoint admission".into());
    }
    Ok(bytes)
}

pub(super) fn publish(
    output: &Path,
    policy: u64,
    source: &crate::FoundationCheckpointInspection,
    actor_age: u32,
    value_age: u32,
) -> Result<()> {
    let files = FILES
        .into_iter()
        .map(|name| {
            Ok((
                name.to_owned(),
                *blake3::hash(&read_bounded(&output.join(name))?).as_bytes(),
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let receipt: ReceiptIdentity =
        serde_json::from_slice(&read_bounded(&output.join("rehearsal.json"))?)?;
    let manifest = Continuation {
        schema_version: 2,
        complete: true,
        receipt_file: "rehearsal.json".into(),
        execution_domain: ExecutionDomain::GpuWgsl,
        seed: receipt.config.seed,
        historical_freshness: "unknown".into(),
        policy_version: policy,
        founder_seed_base: source.founder_seed_base,
        biological_objective_version: 2,
        critic_objective_version: 1,
        actor_optimizer_step: actor_age,
        value_optimizer_step: value_age,
        next_cohort_optimizer_rebound: true,
        next_cohort_decision_checked: true,
        optimizer_reset: false,
        source: SourceIdentity::from_inspection(source)?,
        files,
    };
    let encoded = serde_json::to_vec_pretty(&manifest)?;
    inspect_package(output, policy, &encoded, false)?;
    std::fs::write(output.join("rehearsal-continuation.json"), encoded)?;
    Ok(())
}
