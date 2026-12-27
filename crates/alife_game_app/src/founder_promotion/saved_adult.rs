//! A read-only selection boundary for standard production saves. An authority
//! pointer and a standalone portable save both go through the native loader.
use super::*;
use crate::{CanonicalNewGameLaunchRequest, GpuDurableSaveManifest, NewGameFounderSelection};
use alife_gpu_backend::GpuRuntimeProfile;
use alife_world::PortableSaveFile;
use serde_json::{json, Value};

#[cfg(feature = "hot-weight-workbench")]
mod recovery;
#[cfg(feature = "hot-weight-workbench")]
pub use recovery::diagnose_recovery_sleep;

#[cfg(any(feature = "gpu-tests", feature = "hot-weight-workbench"))]
pub(super) fn advance_sleep_tick(runtime: &mut GpuLiveBrainRuntime) -> Result<(), GameAppShellError> {
    use crate::{GpuLiveNoProgressReason, GpuLiveTickOutcome};
    use std::time::{Duration, Instant};
    let started = Instant::now();
    loop {
        match runtime.tick_outcome()? {
            GpuLiveTickOutcome::Progressed(_) => return Ok(()),
            // A pending sleep commit must reach an ordinary tick. Only drain
            // for a final publication once the sleeper is awake again.
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending)
                if started.elapsed() < Duration::from_secs(900) =>
            {
                std::thread::sleep(Duration::from_millis(2))
            }
            GpuLiveTickOutcome::NoProgress(_) => {
                return Err(invalid(runtime.persistence_shutdown_diagnostics()));
            }
        }
    }
}

#[cfg(any(feature = "gpu-tests", feature = "hot-weight-workbench"))]
pub(super) fn publish_after_sleep(
    runtime: &mut GpuLiveBrainRuntime,
    path: &Path,
    assets: &Path,
) -> Result<PortableSaveFile, GameAppShellError> {
    let tick = runtime.world().tick();
    let timeout = std::time::Duration::from_secs(900);
    runtime.finish_checkpoint_publication(timeout)?;
    runtime.request_manual_checkpoint(path.to_owned())?;
    runtime.finish_checkpoint_publication(timeout)?;
    match runtime.manual_checkpoint_status() {
        crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick }
            if destination == path && *checkpoint_tick == tick => {}
        status => return Err(invalid(format!("No exact post-sleep checkpoint at {tick:?}: {status:?}"))),
    }
    let (authority, loaded) = GpuDurableSaveManifest::open_loaded(path, assets)?;
    if loaded.save.world.tick != tick
        || loaded.save.deterministic_seed != runtime.world().seed()
        || !authority.load_sleep_transaction_journal(&loaded)?.entries.is_empty()
    {
        return Err(invalid("Post-sleep save did not publish the selected world boundary"));
    }
    Ok(loaded.into_save())
}

pub(super) fn inspect_brain(
    record: &WorldOrganismRecord,
    brain: &GpuBrainSaveState,
    tick: Tick,
) -> Result<(), GameAppShellError> {
    if !record.lifecycle().is_alive() || !adult(record) {
        return Err(invalid("A living adult or elder is required"));
    }
    if record.biochemistry().tick != tick
        || brain.checkpoint_tick != tick
        || brain.organism_id != record.organism_id()
        || brain.exact_cognitive_state.is_none()
        || brain.live_structural_topology.is_none()
        || brain.capacity_class_id != record.genome().foundation.brain_class_id
        || !supported_capacity_class_id(brain.capacity_class_id)
    {
        return Err(invalid("Missing or mismatched adult GPU checkpoint"));
    }
    if !matches!(brain.sleep.phase, alife_core::SleepPhase::Awake | alife_core::SleepPhase::Waking)
        || brain.pending_eligibility.is_some()
        || brain.pending_experience_transaction.is_some()
        || brain.memory.retained_learning.is_some()
    {
        return Err(invalid("Wait for a sealed awake checkpoint after pending learning and sleep have finished"));
    }
    Ok(())
}

fn gpu() -> Result<GpuClosedLoopBackend, GameAppShellError> {
    Ok(GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?)
}

fn nonzero(bits: &[u32]) -> usize {
    bits.iter().filter(|b| f32::from_bits(**b) != 0.).count()
}

pub(super) fn require_consolidation(brain: &GpuBrainSaveState, bits: &[u32]) -> Result<(), GameAppShellError> {
    use alife_core::sleep::SleepTrigger;
    if brain.sleep.last_consolidated_cycle_id == 0 || brain.sleep.cycles_completed == 0 || nonzero(bits) == 0 {
        return Err(invalid("This adult needs a completed sleep cycle that retains learning."));
    }
    if matches!(brain.sleep.last_trigger, Some(SleepTrigger::ForcedRequest | SleepTrigger::RecoveryProtocol)) {
        return Err(invalid("A requested recovery cycle is diagnostic only"));
    }
    Ok(())
}

/// List eligible and ineligible residents without advancing the save or
/// initializing a GPU. A journal is recoverable relative to its sealed base,
/// never evidence of later, uncommitted learning.
pub fn inspect_breeding_save(save: &Path, assets: &Path) -> Result<Value, GameAppShellError> {
    let (authority, loaded) = GpuDurableSaveManifest::open_loaded(save, assets)?;
    let journal = authority.load_sleep_transaction_journal(&loaded)?;
    let world = loaded.save.restore_headless_world()?;
    let store = GpuCheckpointAssetStore::new(authority.asset_root())?;
    let mut residents = Vec::new();
    for creature in &loaded.save.creatures {
        let id = creature.organism_id;
        let record = world.organism_registry().get(id).ok_or_else(|| invalid("Missing organism record"))?;
        let brain = creature.gpu_brain.as_ref();
        let learned = brain.map(|cp| store.active_lifetime_bits(&loaded.save.assets, cp)).transpose()?;
        let fast = brain.map(|cp| store.active_fast_bits(&loaded.save.assets, cp)).transpose()?;
        let fast_count = fast.as_deref().map(nonzero);
        let lifetime_count = learned.as_deref().map(nonzero);
        let status = brain.ok_or_else(|| invalid("Missing GPU brain")).and_then(|cp| {
            inspect_brain(record, cp, world.tick())?;
            require_consolidation(cp, learned.as_deref().unwrap_or_default())
        });
        residents.push(json!({
            "organism_id": id.raw(),
            "age_ticks": record.age_at(world.tick())?.raw(),
            "alive": record.lifecycle().is_alive(),
            "adult": adult(record),
            "lineage_id": record.genome().lineage_id,
            "genome_id": record.genome().id,
            "genome_blake3": digest(record.genome())?,
            "birth_tick": record.birth_tick().raw(),
            "birth_manifest": record.archive().birth_manifest_digest().map(|d| d.to_string()),
            "ordinary_birth": record.genome().provenance.ordinary_birth,
            "parent_genome_ids": record.genome().parent_genome_ids,
            "mutation_records": record.genome().provenance.mutations.len(),
            "sleep": brain.map(|cp| cp.sleep.phase),
            "gpu_cycles_completed": brain.map(|cp| cp.sleep.cycles_completed),
            "gpu_last_trigger": brain.and_then(|cp| cp.sleep.last_trigger),
            "last_consolidated_cycle_id": brain.map(|cp| cp.sleep.last_consolidated_cycle_id),
            "checkpoint_blake3": brain.map(digest).transpose()?,
            "active_weight_generation": brain.map(|cp| cp.active_weight_generation),
            "native_sleep": brain.map(|cp| cp.sleep),
            "fast_weights": brain.map(|cp| &cp.fast_weights),
            "lifetime_weights": brain.map(|cp| &cp.lifetime_weights),
            "exact_cognitive_state": brain.and_then(|cp| cp.exact_cognitive_state.as_ref()),
            "lifetime_blake3": learned.as_ref().map(digest).transpose()?,
            "fast_blake3": fast.as_ref().map(digest).transpose()?,
            "nonzero_lifetime_weights": lifetime_count,
            "nonzero_fast_weights": fast_count,
            "fast_only": lifetime_count == Some(0) && fast_count.is_some_and(|n| n > 0),
            "eligible": status.is_ok(),
            "reason": status.err().map(|e| e.to_string()),
        }));
    }
    Ok(json!({
        "schema": "qualia.breed.candidates.v1",
        "world_seed": world.seed(),
        "tick": world.tick().raw(),
        "test_fixture": loaded.save.save_id == "breed-fixture",
        "save_blake3": blake3::hash(&fs::read(save)?).to_hex().to_string(),
        "journal_blake3": digest(&journal)?,
        "authority_generation": loaded.authority_generation(),
        "source_anchor": loaded.exact_save_anchor_digest()?.0,
        "journal_entries_after_base": journal.entries.len(),
        "residents": residents,
    }))
}

/// Publish just the sanitized assets after a separate New Game and cold GPU
/// restore have proved the selected genome and committed bank survived.
pub fn promote_saved_adult(
    save: &Path,
    assets: &Path,
    organism: OrganismId,
    name: &str,
    output: &Path,
    verification_seed: u64,
) -> Result<Value, GameAppShellError> {
    checked_name(name)?;
    if output.try_exists()? || output.file_name().is_none() {
        return Err(invalid("Choose a new breed directory"));
    }
    let save_digest = blake3::hash(&fs::read(save)?);
    let (authority, loaded) = GpuDurableSaveManifest::open_loaded(save, assets)?;
    let journal = authority.load_sleep_transaction_journal(&loaded)?;
    let world = loaded.save.restore_headless_world()?;
    if verification_seed == 0 || verification_seed == world.seed() {
        return Err(invalid("Choose a different, nonzero verification world seed"));
    }
    let record = world.organism_registry().get(organism).ok_or_else(|| invalid("Selected organism is missing"))?;
    let brain = loaded
        .save
        .creatures
        .iter()
        .find(|c| c.organism_id == organism && c.genome_id == record.genome().id)
        .and_then(|c| c.gpu_brain.as_ref())
        .ok_or_else(|| invalid("Missing selected genome or GPU brain"))?;
    inspect_brain(record, brain, world.tick())?;
    let store = GpuCheckpointAssetStore::new(authority.asset_root())?;
    let source_bits = store.active_lifetime_bits(&loaded.save.assets, brain)?;
    let source_fast = store.active_fast_bits(&loaded.save.assets, brain)?;
    require_consolidation(brain, &source_bits)?;
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let pending = alife_storage::TemporaryDirectory::new_in(parent)?;
    write_breed(name, pending.path(), record.genome().clone(), &store, &loaded.save.assets, brain, gpu()?)?;
    let manifest = pending.path().join("breed.json");
    let breed = read(&manifest)?;
    let source_cognition = store.read_exact_cognitive_state(
        &loaded.save.assets,
        brain.exact_cognitive_state.as_ref().ok_or_else(|| invalid("Missing source mind"))?,
    )?;
    let catalog = GpuCheckpointAssetStore::new(pending.path())?;
    let promoted = catalog.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let graph = store.promoted_topology(&loaded.save.assets, brain)?;
    if breed.genome != *record.genome()
        || promoted.source_organism_id != organism
        || promoted.source_checkpoint_tick != world.tick()
        || promoted != source_cognition.to_durable_founder()?
        || graph != catalog.promoted_topology(&breed.assets, &breed.checkpoint)?
    {
        return Err(invalid("The published genome or learned circuits differ from the selected adult"));
    }
    let restored = verify_birth(&manifest, &breed, verification_seed, &source_bits)?;
    let current = authority.load()?;
    if save_digest != blake3::hash(&fs::read(save)?)
        || loaded.digest != current.digest
        || loaded.authority_generation() != current.authority_generation()
        || authority.load_sleep_transaction_journal(&current)? != journal
    {
        return Err(invalid("Source save changed during selection"));
    }
    let result = json!({
        "schema": "qualia.breed.selection.v1",
        "mode": breed.mode.slug(),
        "source_kind": if loaded.save.save_id == "breed-fixture" { "test-fixture" } else { "standalone-save" },
        "uninterrupted_history_verified": false,
        "source_seed": world.seed(),
        "test_fixture": loaded.save.save_id == "breed-fixture",
        "source_save_blake3": save_digest.to_hex().to_string(),
        "source_authority_generation": loaded.authority_generation(),
        "journal_blake3": digest(&journal)?,
        "source_anchor": loaded.exact_save_anchor_digest()?.0,
        "source_tick": world.tick().raw(),
        "journal_entries_after_base": journal.entries.len(),
        "last_sleep_lifetime_delta_l1": source_cognition.last_sleep_report.as_ref().map(|r| r.neural.lifetime_delta_l1),
        "last_sleep_work": source_cognition.last_sleep_work.as_ref().map(|w| json!({
            "tick": w.tick.raw(), "status": w.status, "replay_events": w.replay_event_count,
            "predictor_updates": w.predictor_update_count,
        })),
        "source_weight_generation": brain.active_weight_generation,
        "gpu_cycles_completed": brain.sleep.cycles_completed,
        "gpu_last_trigger": brain.sleep.last_trigger,
        "discarded_nonzero_fast_weights": nonzero(&source_fast),
        "fast_blake3": digest(&source_fast)?,
        "organism_id": organism.raw(),
        "genome_id": record.genome().id,
        "genome_blake3": digest(record.genome())?,
        "breed_manifest_blake3": blake3::hash(&fs::read(&manifest)?).to_hex().to_string(),
        "origin": breed.origin,
        "lifetime_blake3": digest(&source_bits)?,
        "topology_blake3": digest(&graph)?,
        "nonzero_lifetime_weights": nonzero(&source_bits),
        "verified_birth": restored,
        "gate_status": "unevaluated",
    });
    if output.try_exists()? {
        return Err(invalid("Breed destination appeared during selection"));
    }
    fs::rename(pending.path(), output)?;
    Ok(result)
}

fn verify_birth(manifest: &Path, breed: &Breed, seed: u64, source_bits: &[u32]) -> Result<Value, GameAppShellError> {
    let scratch = alife_storage::TemporaryDirectory::new()?;
    let save_path = scratch.path().join("world.json");
    let tier = breed.brain_scale_tier()?;
    let request = CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population: 1,
        disable_age_death: false,
        save_path: save_path.clone(),
        asset_root: scratch.path().into(),
        config: crate::new_game_lifecycle::gpu_new_game_config_for_tier(seed, tier),
        assets: AssetManifest::empty(),
    };
    let target = crate::create_canonical_new_game_runtime_with_founder(
        request,
        NewGameFounderSelection::DurableLearnedFounder { manifest_path: manifest.to_path_buf() },
    )?;
    drop(target);
    let (_, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, scratch.path())?;
    let save = &loaded.save;
    if save.creatures.len() != 1 || save.deterministic_seed != seed {
        return Err(invalid("Expected one founder in the verification world"));
    }
    verify_newborn(breed, manifest, save, scratch.path(), source_bits)?;
    let id = save.creatures[0].organism_id;
    // Use the game loader on the newly published slot. A bare neural restore
    // skips save policy, appearance admission and durable journal reconciliation.
    let launch = crate::AppShellLaunchConfig {
        fixture_root: scratch.path().into(),
        config_path: scratch.path().join("config.json"),
        asset_manifest_path: scratch.path().join("assets.json"),
        save_path,
        asset_root: scratch.path().into(),
        start_paused: false,
        brain_policy: alife_core::PolicyBackend::NeuralClosedLoopGpu,
    };
    fs::write(&launch.config_path, serde_json::to_vec(&save.config)?)?;
    fs::write(&launch.asset_manifest_path, serde_json::to_vec(&save.assets)?)?;
    let mut runtime = GpuLiveBrainRuntime::from_p34_launch(gpu()?, &launch)?;
    let cold = runtime.capture_portable_checkpoint()?;
    if cold.deterministic_seed != seed || cold.creatures.len() != 1 || cold.creatures[0].organism_id != id {
        return Err(invalid("Cold restore changed the verification world or founder"));
    }
    verify_newborn(breed, manifest, &cold, scratch.path(), source_bits)?;
    let admitted = cold.creatures[0].gpu_brain.as_ref().ok_or_else(|| invalid("Missing cold founder"))?;
    let bank = GpuCheckpointAssetStore::new(scratch.path())?.active_lifetime_bits(&cold.assets, admitted)?;
    let genome =
        digest(runtime.world().organism_registry().get(id).ok_or_else(|| invalid("Missing cold genome"))?.genome())?;
    let rows = runtime.tick()?;
    if rows.len() != 1 || rows[0].organism_id != id || !rows[0].patch_sealed || runtime.world().tick() != Tick::new(1) {
        return Err(invalid("Cold readmission did not complete a sealed GPU tick"));
    }
    Ok(json!({
        "world_seed":cold.deterministic_seed, "birth_tick":cold.world.tick.raw(),
        "sealed_tick":runtime.world().tick().raw(), "organism_id":id.raw(),
        "cold_admission_verified":true,
        "genome_blake3":genome, "lifetime_blake3":digest(&bank)?,
        "genetic_rebuild_nonzero_lifetime":0,
        "nonzero_lifetime_after_durable_admission": nonzero(&bank),
    }))
}

pub(super) fn verify_newborn(
    breed: &Breed,
    manifest: &Path,
    save: &PortableSaveFile,
    assets: &Path,
    expected_bits: &[u32],
) -> Result<(), GameAppShellError> {
    let world = save.restore_headless_world()?;
    let store = GpuCheckpointAssetStore::new(assets)?;
    let catalog = GpuCheckpointAssetStore::new(manifest.parent().ok_or_else(|| invalid("Missing catalog root"))?)?;
    let learned = catalog.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let graph = catalog.promoted_topology(&breed.assets, &breed.checkpoint)?;
    if save.creatures.is_empty()
        || world.tick() != Tick::ZERO
        || save.creatures.len() != world.organism_registry().len()
    {
        return Err(invalid("Expected a fresh founder population"));
    }
    for founder in &save.creatures {
        let record = world.organism_registry().get(founder.organism_id).ok_or_else(|| invalid("Missing founder"))?;
        let brain = founder.gpu_brain.as_ref().ok_or_else(|| invalid("Missing founder GPU state"))?;
        store.validate_promoted_banks(&save.assets, brain, &learned)?;
        let state = store.read_exact_cognitive_state(
            &save.assets,
            brain.exact_cognitive_state.as_ref().ok_or_else(|| invalid("Missing exact founder state"))?,
        )?;
        if !record.lifecycle().is_alive()
            || world.habitat_authority().membership(founder.organism_id).is_none()
            || record.genome() != &breed.genome
            || record.birth_tick() != Tick::ZERO
            || record.birth_appearance() != Some(founder.appearance)
            || brain.organism_id != founder.organism_id
            || brain.organism_id == breed.checkpoint.organism_id
            || brain.checkpoint_tick != Tick::ZERO
            || brain.tracked_objects.world_seed != world.seed()
            || brain.phenotype_hash != breed.checkpoint.phenotype_hash
            || store.active_lifetime_bits(&save.assets, brain)? != expected_bits
            || store.promoted_topology(&save.assets, brain)? != graph
            || founder.weights.lifetime_consolidated_entries as usize != expected_bits.len()
            || state.predictor != learned.predictor.for_promoted_founder()
            || state.dendritic_branches != learned.dendritic_branches
            || state.structural_plasticity != learned.structural_plasticity.for_promoted_founder()
            || state.private_training_sampling.is_some()
            || state.private_semantic_prior.is_some()
            || state.selected_motor_bundle.is_some()
            || state.last_sleep_work.is_some()
            || state.last_sleep_report.is_some()
            || !state.structural_edit_receipts.is_empty()
            || brain.pending_eligibility.is_some()
            || brain.pending_experience_transaction.is_some()
            || brain.memory.retained_learning.is_some()
            || brain.last_learning_replay_key.is_some()
            || brain.life_statistics != Some(alife_core::PassiveLifeStatistics::new(founder.organism_id, Tick::ZERO)?)
            || brain.throttle_replay.last_checkpoint.is_some()
            || brain.sleep != alife_core::SleepState::awake_at(Tick::ZERO)
            || brain.memory.summary.record_count != 0
            || brain.topology.counts.concepts != 0
            || brain.language_grounding != Default::default()
            || !brain.tracked_objects.records.is_empty()
            || brain.replay_journal_event_count != 0
        {
            return Err(invalid("Newborn did not preserve the selected learned foundation or reset personal state"));
        }
    }
    Ok(())
}
