//! Offline imitation of immutable successful learner records from older actors.
use std::{
    collections::HashSet,
    io::Read,
    path::{Path, PathBuf},
};

use crate::{
    FoundationCycleReceipt, FoundationReplayBudget, FoundationReplayRecordRef,
    FoundationReplaySource,
};
use alife_core::{
    Blake3Digest, BrainPhenotype, BrainScaleTier, FoundationWeightAsset, MotorChannel,
    PhysicalContactKind, ScaffoldContractError,
};
use alife_training::{
    train_recurrent_imitation, FoundationTrainer, FoundationTrainerCheckpoint, ImitationExample,
    ImitationTarget, ImitationTrainingWindow, PpoTrainingState,
};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAX_EXAMPLES: usize = 128;
const MAX_EPOCHS: u32 = 128;
const BATCH_SIZE: usize = 8;

pub(crate) fn read_archive_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("archived success manifest exceeds 1 MiB".into());
    }
    Ok(bytes)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchivedSuccessEntry {
    pub episode: PathBuf,
    pub previous: PathBuf,
    pub row: usize,
    pub action: u32,
    pub source: FoundationReplaySource,
    pub record_digest: [u8; 32],
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchivedSuccessManifest {
    pub schema: u32,
    pub founder_seed_base: u64,
    pub entries: Vec<ArchivedSuccessEntry>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchivedSuccessReplayReceipt {
    pub manifest_digest: Blake3Digest,
    pub requested_epochs: u32,
    pub completed_epochs: u32,
    pub grab_examples: usize,
    pub eating_examples: usize,
    pub effective_batch_size: usize,
    pub imitation_temperature: f32,
    pub actor_optimizer_step_before: u32,
    pub actor_optimizer_step_after: u32,
    pub value_checkpoint_unchanged: bool,
    pub original_rewards_preserved: bool,
    pub action_losses: Vec<f32>,
    pub examples: Vec<ArchivedSuccessEntry>,
}

/// Read-only native validation of an archive against one sealed trained source.
/// No GPU device, trainer, forward pass, or optimizer update is created.
#[derive(Debug, serde::Serialize)]
pub struct ArchivedSuccessInspection {
    pub manifest_digest: Blake3Digest,
    pub source_policy_version: u64,
    pub founder_seed_base: u64,
    pub checked_examples: usize,
    pub grab_examples: usize,
    pub eating_examples: usize,
    pub neural_execution: bool,
    pub weights_modified: bool,
}

/// Exact-file evidence from read-only checkpoint admission, not a promotion or
/// behavioral receipt. File digests bind the bytes that were actually checked.
#[derive(Debug, serde::Serialize)]
pub struct FoundationCheckpointInspection {
    pub expected_policy_version: u64,
    pub policy_version: u64,
    pub founder_seed_base: u64,
    pub foundation_digest: Blake3Digest,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
    pub file_digests: Vec<FoundationCheckpointFileDigest>,
    pub neural_execution: bool,
    pub weights_modified: bool,
    pub archive_checked: bool,
}

#[derive(Debug, serde::Serialize)]
pub struct FoundationCheckpointFileDigest {
    pub file_name: &'static str,
    pub encoded_bytes: usize,
    pub digest: Blake3Digest,
    /// Portable binding for report consumers using the standard SHA-256 API.
    pub sha256: String,
}

fn read_checkpoint_file(directory: &Path, file_name: &str) -> Result<Vec<u8>> {
    Ok(std::fs::read(directory.join(file_name)).map_err(|error| {
        std::io::Error::new(error.kind(), format!("cannot read {file_name}: {error}"))
    })?)
}

/// Validate one exact sealed-cycle checkpoint without an archive, GPU session,
/// neural execution, optimizer updates, runtime stepping or input writes.
/// Founder construction below compiles CPU metadata only, as in archive inspection.
pub fn inspect_foundation_checkpoint(
    source_cycle: &Path,
    expected_policy_version: u64,
) -> Result<FoundationCheckpointInspection> {
    for marker in ["adaptation.json", "warmup.json"] {
        match std::fs::symlink_metadata(source_cycle.join(marker)) {
            Ok(_) => {
                return Err(format!("checkpoint inspection rejects route marker {marker}").into())
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    let cycle_bytes = read_checkpoint_file(source_cycle, "cycle.json")?;
    let cycle: FoundationCycleReceipt = serde_json::from_slice(&cycle_bytes)?;
    if cycle.policy_version != expected_policy_version {
        return Err(format!(
            "checkpoint policy mismatch: expected {expected_policy_version}, found {}",
            cycle.policy_version
        )
        .into());
    }
    cycle
        .policy_version
        .checked_add(1)
        .ok_or("policy version overflow")?;
    if cycle.biological_objective_version != 2
        || cycle.objective_state_reset
        || cycle.founder_seed_base == 0
    {
        return Err("checkpoint inspection requires an objective2 source with a nonzero founder and no state reset".into());
    }
    let asset_bytes = read_checkpoint_file(source_cycle, "trained.alife-foundation")?;
    let asset = FoundationWeightAsset::decode_canonical(&asset_bytes)?;
    let asset_digest = asset.digest();
    let digest_hex: String = asset_digest
        .bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if digest_hex != cycle.new_asset_digest {
        return Err("checkpoint export digest disagrees with its cycle".into());
    }
    let actor_bytes = read_checkpoint_file(source_cycle, "actor-checkpoint.json")?;
    let actor: FoundationTrainerCheckpoint = serde_json::from_slice(&actor_bytes)?;
    let value_bytes = read_checkpoint_file(source_cycle, "value-checkpoint.json")?;
    let value: alife_training::PpoValueHeadCheckpoint = serde_json::from_slice(&value_bytes)?;
    crate::foundation_critic_correction::validate_cycle_optimizer_handoff_at(
        source_cycle,
        &cycle,
        &asset,
        &actor,
        &value,
    )?;
    let current = compile_source(asset, cycle.seed, cycle.founder_seed_base)?;
    actor.validate_for(&current, asset_digest)?;
    if value.feature_count != current.neuron_count() {
        return Err("checkpoint value head is bound to a different feature count".into());
    }
    let value_optimizer_step = value.optimizer_step;
    PpoTrainingState::from_checkpoint(value)?;
    let file_digests = [
        ("cycle.json", cycle_bytes),
        ("trained.alife-foundation", asset_bytes),
        ("actor-checkpoint.json", actor_bytes),
        ("value-checkpoint.json", value_bytes),
    ]
    .into_iter()
    .map(|(file_name, bytes)| FoundationCheckpointFileDigest {
        file_name,
        encoded_bytes: bytes.len(),
        digest: Blake3Digest::from_bytes(*blake3::hash(&bytes).as_bytes()),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
    })
    .collect();
    Ok(FoundationCheckpointInspection {
        expected_policy_version,
        policy_version: cycle.policy_version,
        founder_seed_base: cycle.founder_seed_base,
        foundation_digest: asset_digest,
        actor_optimizer_step: actor.optimizer_step,
        value_optimizer_step,
        file_digests,
        neural_execution: false,
        weights_modified: false,
        archive_checked: false,
    })
}

/// Validate the same native source, graph, replay and action-label contracts
/// used by archived rehearsal, without allocating its GPU training state.
pub fn inspect_archived_successes(
    source_cycle: &Path,
    manifest_path: &Path,
) -> Result<ArchivedSuccessInspection> {
    let progress = std::env::var_os("ALIFE_ARCHIVE_INSPECT_PROGRESS").is_some();
    let started = std::time::Instant::now();
    if progress {
        eprintln!("archive inspection: reading selected source");
    }
    let bytes = read_archive_bytes(manifest_path)?;
    let manifest: ArchivedSuccessManifest = serde_json::from_slice(&bytes)?;
    validate_archive_request(&manifest, 1)?;
    let cycle: FoundationCycleReceipt =
        serde_json::from_slice(&std::fs::read(source_cycle.join("cycle.json"))?)?;
    if cycle.biological_objective_version != 2
        || cycle.objective_state_reset
        || cycle.founder_seed_base == 0
        || manifest.founder_seed_base != cycle.founder_seed_base
    {
        return Err(
            "archive inspection requires a compatible sealed objective2 source of the same founder"
                .into(),
        );
    }
    // The sealed source P resumes as P+1. Match rehearsal's episode ordering,
    // while keeping each archived record bound to its original collection P.
    let continuation_policy_version = cycle
        .policy_version
        .checked_add(1)
        .ok_or("policy version overflow")?;
    let asset = FoundationWeightAsset::decode_canonical(&std::fs::read(
        source_cycle.join("trained.alife-foundation"),
    )?)?;
    let asset_digest: String = asset
        .digest()
        .bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if asset_digest != cycle.new_asset_digest {
        return Err("inspection source export digest disagrees with its cycle".into());
    }
    let actor: FoundationTrainerCheckpoint =
        serde_json::from_slice(&std::fs::read(source_cycle.join("actor-checkpoint.json"))?)?;
    let value: alife_training::PpoValueHeadCheckpoint =
        serde_json::from_slice(&std::fs::read(source_cycle.join("value-checkpoint.json"))?)?;
    crate::foundation_critic_correction::validate_cycle_optimizer_handoff_at(
        source_cycle,
        &cycle,
        &asset,
        &actor,
        &value,
    )?;
    if progress {
        eprintln!(
            "archive inspection: source handoff checked at {:.3}s; compiling source graph",
            started.elapsed().as_secs_f64()
        );
    }
    let source_foundation_digest = asset.digest();
    let current = compile_source(asset, cycle.seed, cycle.founder_seed_base)?;
    actor.validate_for(&current, source_foundation_digest)?;
    if value.feature_count != current.neuron_count() {
        return Err("inspection source value head is bound to a different feature count".into());
    }
    // This validates the value payload and holds a pending restore only. No
    // replay buffers or GPU objective are created by this constructor.
    PpoTrainingState::from_checkpoint(value)?;
    let mut grabs = 0;
    for (index, entry) in manifest.entries.iter().enumerate() {
        if progress {
            eprintln!(
                "archive inspection: preparing example {}/{} at {:.3}s",
                index + 1,
                manifest.entries.len(),
                started.elapsed().as_secs_f64()
            );
        }
        let prepared = prepare(
            entry,
            cycle.founder_seed_base,
            &current,
            continuation_policy_version,
        )?;
        if progress {
            eprintln!(
                "archive inspection: loading example {} at {:.3}s",
                index + 1,
                started.elapsed().as_secs_f64()
            );
        }
        load(entry, &prepared, &current)?;
        grabs += usize::from(entry.action == 211);
    }
    Ok(ArchivedSuccessInspection {
        manifest_digest: Blake3Digest::from_bytes(*blake3::hash(&bytes).as_bytes()),
        source_policy_version: cycle.policy_version,
        founder_seed_base: cycle.founder_seed_base,
        checked_examples: manifest.entries.len(),
        grab_examples: grabs,
        eating_examples: manifest.entries.len() - grabs,
        neural_execution: false,
        weights_modified: false,
    })
}

pub(crate) fn validate_archive_request(
    manifest: &ArchivedSuccessManifest,
    epochs: u32,
) -> Result<()> {
    if manifest.schema != 1
        || manifest.founder_seed_base == 0
        || manifest.entries.is_empty()
        || manifest.entries.len() > MAX_EXAMPLES
        || !(1..=MAX_EPOCHS).contains(&epochs)
    {
        return Err(
            "archived success replay requires schema1, 1..128 examples and 1..128 epochs".into(),
        );
    }
    let mut identities = HashSet::new();
    for entry in &manifest.entries {
        if !matches!(entry.action, 210 | 211) || !identities.insert(entry.record_digest) {
            return Err("archived replay requires distinct genuine Grab/Eat records".into());
        }
    }
    Ok(())
}

fn graph_without_weights(phenotype: &BrainPhenotype) -> Result<serde_json::Value> {
    let mut value: serde_json::Value = serde_json::from_slice(&serde_json::to_vec(phenotype)?)?;
    let object = value.as_object_mut().ok_or("phenotype is not an object")?;
    object.remove("phenotype_hash");
    object.remove("compiler_inputs_digest");
    let abi = object
        .get_mut("foundation_abi_selection")
        .ok_or("foundation ABI missing")?;
    if abi["abi_selection"] != "CanonicalV2" {
        return Err("archived replay requires the native canonical foundation ABI".into());
    }
    // Payload identity changes with weights/training provenance. Its actual
    // original asset is checked separately; keep weight count and every ABI field.
    abi["contract"]["weight_asset"]
        .as_object_mut()
        .ok_or("foundation weight asset binding missing")?
        .remove("digest");
    for synapse in object
        .get_mut("synapses")
        .and_then(serde_json::Value::as_array_mut)
        .ok_or("synapses missing")?
    {
        synapse
            .as_object_mut()
            .ok_or("synapse is not an object")?
            .remove("genetic_weight");
    }
    Ok(value)
}

struct PreparedExample {
    phenotype: BrainPhenotype,
    references: Vec<FoundationReplayRecordRef>,
    cycle: FoundationCycleReceipt,
    burn_start: usize,
    end: usize,
    weight: f32,
}

pub(crate) fn compile_source(
    asset: FoundationWeightAsset,
    seed: u64,
    founder: u64,
) -> Result<BrainPhenotype> {
    Ok(compile_source_with_inputs(asset, seed, founder)?.0)
}

pub(crate) fn compile_source_with_inputs(
    asset: FoundationWeightAsset,
    seed: u64,
    founder: u64,
) -> Result<(BrainPhenotype, alife_core::PhenotypeCompilerInputs)> {
    use std::collections::VecDeque;
    use std::sync::{Mutex, OnceLock};

    type CachedSourceEntry = (
        u64,
        u64,
        alife_core::Blake3Digest,
        FoundationWeightAsset,
        BrainPhenotype,
        alife_core::PhenotypeCompilerInputs,
    );
    static CACHE: OnceLock<Mutex<VecDeque<CachedSourceEntry>>> = OnceLock::new();
    let digest = asset.digest();
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(8)));
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(s, f, d, a, _, _)| {
            *s == seed && *f == founder && *d == digest && *a == asset
        }) {
            let entry = guard.remove(pos).expect("checked cache index");
            let result = (entry.4.clone(), entry.5.clone());
            guard.push_back(entry);
            return Ok(result);
        }
    }

    let mut config = alife_world::CanonicalNewGameConfig::phase3(seed, 1)?;
    config.brain_class = BrainScaleTier::Standard2048;
    config.founder_seed_base = founder;
    config.sensor_profile = asset.manifest().sensor_profile();
    let game = alife_world::create_canonical_new_game_with_n2048_candidate(&config, &asset)?;
    let organism = game
        .world
        .organism_registry()
        .iter()
        .next()
        .ok_or("archived founder missing")?;
    let genome = organism.phenotype().brain_genome.clone();
    let development = crate::gpu_live_runtime::foundation_construction_development(
        &genome,
        &alife_core::BrainCapacityClass::n2048(),
        &organism
            .phenotype()
            .development_state_at(alife_core::Tick::ZERO)?,
    )?;
    let compiled = alife_core::PhenotypeCompiler::compile_n2048_foundation_candidate(
        genome,
        development,
        asset.clone(),
    )?;
    if let Ok(mut guard) = cache.lock() {
        if !guard
            .iter()
            .any(|(s, f, d, a, _, _)| *s == seed && *f == founder && *d == digest && *a == asset)
        {
            if guard.len() >= 8 {
                guard.pop_front();
            }
            guard.push_back((
                seed,
                founder,
                digest,
                asset,
                compiled.0.clone(),
                compiled.1.clone(),
            ));
        }
    }
    Ok(compiled)
}

fn prepare(
    entry: &ArchivedSuccessEntry,
    founder: u64,
    current: &BrainPhenotype,
    current_policy: u64,
) -> Result<PreparedExample> {
    let cycle: FoundationCycleReceipt =
        serde_json::from_slice(&std::fs::read(entry.episode.join("cycle.json"))?)?;
    let parent: FoundationCycleReceipt =
        serde_json::from_slice(&std::fs::read(entry.previous.join("cycle.json"))?)?;
    if cycle.biological_objective_version != 2
        || cycle.objective_state_reset
        || cycle.founder_seed_base != founder
        || !cycle.next_cohort_tick_captured
        || !cycle.next_cohort_optimizer_rebound
        || cycle.policy_version >= current_policy
        || entry.source.policy_version != cycle.policy_version
        || parent.policy_version.checked_add(1) != Some(cycle.policy_version)
    {
        return Err("archived episode is not a sealed older continuation of this founder".into());
    }
    let asset = FoundationWeightAsset::decode_canonical(&std::fs::read(
        entry.episode.join("initial.alife-foundation"),
    )?)?;
    let parent_asset = FoundationWeightAsset::decode_canonical(&std::fs::read(
        entry.previous.join("trained.alife-foundation"),
    )?)?;
    let actor: FoundationTrainerCheckpoint = serde_json::from_slice(&std::fs::read(
        entry.previous.join("actor-checkpoint.json"),
    )?)?;
    if parent_asset.digest() != asset.digest()
        || entry.source.foundation_asset_digest != asset.digest()
        || entry.source.actor_checkpoint_digest.bytes()
            != blake3::hash(&serde_json::to_vec(&actor)?).as_bytes()
    {
        return Err("archived replay source disagrees with its actual frozen parent actor".into());
    }
    let phenotype = compile_source(asset, cycle.seed, founder)?;
    if entry.source.phenotype_hash != phenotype.phenotype_hash()
        || entry.source.compiler_inputs_digest != phenotype.compiler_inputs_digest()
        || graph_without_weights(&phenotype)? != graph_without_weights(current)?
    {
        return Err("archived replay requires the same complete graph, encoder and decoder, allowing only changed genetic weights".into());
    }
    let references: Vec<FoundationReplayRecordRef> =
        serde_json::from_slice(&std::fs::read(entry.episode.join("replay-manifest.json"))?)?;
    if references
        .get(entry.row)
        .is_none_or(|row| row.digest != entry.record_digest)
    {
        return Err("archived selection disagrees with the sealed replay manifest".into());
    }
    let (burn_start, end) = crate::foundation_acquisition_rehearsal::rehearsal_window(
        &references,
        cycle.trained_replay_rows,
        entry.row,
    )?;
    Ok(PreparedExample {
        phenotype,
        references,
        cycle,
        burn_start,
        end,
        weight: 1.0,
    })
}

fn load(
    entry: &ArchivedSuccessEntry,
    prepared: &PreparedExample,
    current: &BrainPhenotype,
) -> Result<ImitationTrainingWindow> {
    let replay = crate::load_foundation_replay_window(
        &entry.episode.join("replay"),
        &prepared.references[prepared.burn_start..prepared.end],
        entry.row - prepared.burn_start,
        &entry.source,
        &prepared.phenotype,
        FoundationReplayBudget::default(),
    )?;
    let behavior = replay.behavior.last().ok_or("archived behavior missing")?;
    let patch = replay.patches.last().ok_or("archived patch missing")?;
    let example = if entry.action == 211 {
        let event = prepared
            .cycle
            .grab_food_acquisitions
            .iter()
            .find(|event| event.row == entry.row)
            .ok_or("selected row is not a genuine acquisition")?;
        if patch.header().sequence_id.raw() != event.sequence_id
            || patch.outcome().outcome_tick.raw() != event.outcome_tick
            || !patch.selected_bundle().is_some_and(|bundle| {
                bundle
                    .channels
                    .iter()
                    .any(|command| command == &event.selected_command)
            })
            || !patch.outcome().joint.as_ref().is_some_and(|joint| {
                joint.channel_outcomes.iter().any(|outcome| {
                    outcome.channel == MotorChannel::Manipulation
                        && outcome.physical == event.physical
                })
            })
        {
            return Err("archived Grab label disagrees with the original sealed outcome".into());
        }
        crate::foundation_acquisition_rehearsal::acquisition_target(behavior, event)?
    } else {
        behavior.on_policy_log_probability()?; // authenticates original collection; never used as current PPO data.
        let target = prepared
            .cycle
            .grab_food_setup
            .as_ref()
            .ok_or("archived eating has no acquisition setup")?
            .target;
        if !prepared
            .cycle
            .grab_food_acquisitions
            .iter()
            .any(|event| event.row < entry.row && event.target == target)
            || !patch.selected_bundle().is_some_and(|bundle| {
                bundle.channels.iter().any(|command| {
                    command.channel == MotorChannel::Manipulation
                        && command.primitive == alife_world::HeadlessActionIds::EAT
                        && command.target.and_then(|target| target.entity) == Some(target)
                })
            })
            || !patch.outcome().joint.as_ref().is_some_and(|joint| {
                joint.channel_outcomes.iter().any(|outcome| {
                    outcome.channel == MotorChannel::Manipulation
                        && outcome.physical.contact == PhysicalContactKind::Consumed
                        && outcome.physical.target_entity == Some(target)
                })
            })
        {
            return Err("archived eating label lacks a real acquisition followed by consumption of the same target".into());
        }
        let index = usize::from(behavior.motor_indices[2]);
        if index >= 32 || behavior.forced_motor_slots.get(index) != Some(&2) {
            return Err("archived meal has no corresponding manipulation action".into());
        }
        let mut motors = [None; 6];
        motors[2] = Some(1u32 << index);
        let example = ImitationExample {
            candidate_count: u16::try_from(behavior.forced_motor_slots.len())?,
            representative_mask: behavior.representative_mask,
            motor_masks: behavior.motor_masks,
            forced_slots: behavior
                .forced_motor_slots
                .iter()
                .copied()
                .map(Some)
                .collect(),
            target: ImitationTarget {
                representative: None,
                motors,
            },
        };
        example.validate()?;
        example
    };
    // Typed validation above uses the original phenotype and immutable source.
    // Only this in-memory training view is rebound after complete graph equality.
    let mut sequence = replay.sequence;
    sequence.phenotype_hash = current.phenotype_hash();
    sequence.validate_for(current)?;
    Ok(ImitationTrainingWindow {
        speech_targets: vec![None; replay.behavior.len()],
        sequence,
        examples: vec![example],
        episode_weight: prepared.weight,
    })
}

pub(crate) fn rehearse_archived_successes(
    trainer: &mut FoundationTrainer,
    value: &mut PpoTrainingState,
    manifest_path: &Path,
    epochs: u32,
    founder: u64,
    current: &BrainPhenotype,
    current_policy: u64,
) -> Result<ArchivedSuccessReplayReceipt> {
    let bytes = read_archive_bytes(manifest_path)?;
    let manifest: ArchivedSuccessManifest = serde_json::from_slice(&bytes)?;
    validate_archive_request(&manifest, epochs)?;
    if manifest.founder_seed_base != founder {
        return Err("archived manifest belongs to another founder".into());
    }
    let mut prepared = manifest
        .entries
        .iter()
        .map(|entry| prepare(entry, founder, current, current_policy))
        .collect::<Result<Vec<_>>>()?;
    let grabs = manifest
        .entries
        .iter()
        .filter(|entry| entry.action == 211)
        .count();
    let eating = manifest.entries.len() - grabs;
    for (entry, prepared) in manifest.entries.iter().zip(&mut prepared) {
        // Equal aggregate weight for acquisition and eating when both exist.
        prepared.weight = if grabs > 0 && eating > 0 {
            manifest.entries.len() as f32
                / (2 * if entry.action == 211 { grabs } else { eating }) as f32
        } else {
            1.0
        };
        load(entry, prepared, current)?; // reject false labels before any extra actor update.
    }
    let before = trainer.optimizer_step();
    let value_before = serde_json::to_vec(&value.checkpoint(trainer.session())?)?;
    let batch = BATCH_SIZE.min(manifest.entries.len());
    let losses = train_recurrent_imitation(
        trainer,
        value,
        manifest.entries.len(),
        batch,
        epochs,
        1.0,
        1.0,
        |index| {
            load(&manifest.entries[index], &prepared[index], current).map_err(|_| {
                alife_training::TrainingError::from(ScaffoldContractError::InvalidDecisionEvidence)
            })
        },
    )?;
    let expected = epochs
        .checked_mul(u32::try_from(manifest.entries.len().div_ceil(batch))?)
        .ok_or("archive update overflow")?;
    let after = trainer.optimizer_step();
    if after.checked_sub(before) != Some(expected)
        || losses.len() != expected as usize
        || losses.iter().any(|loss| !loss.is_finite())
        || serde_json::to_vec(&value.checkpoint(trainer.session())?)? != value_before
    {
        return Err(
            "archived replay did not preserve value state or complete its reported actor dose"
                .into(),
        );
    }
    Ok(ArchivedSuccessReplayReceipt {
        manifest_digest: Blake3Digest::from_bytes(*blake3::hash(&bytes).as_bytes()),
        requested_epochs: epochs,
        completed_epochs: epochs,
        grab_examples: grabs,
        eating_examples: eating,
        effective_batch_size: batch,
        imitation_temperature: 1.0,
        actor_optimizer_step_before: before,
        actor_optimizer_step_after: after,
        value_checkpoint_unchanged: true,
        original_rewards_preserved: true,
        action_losses: losses,
        examples: manifest.entries,
    })
}
