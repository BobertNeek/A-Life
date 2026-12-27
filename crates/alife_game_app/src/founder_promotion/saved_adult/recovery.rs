//! The diagnostic has no catalog path and returns only measurements.
//! Its entire exact continuation is destroyed before the caller gets a result.
use super::*;
use alife_core::{ArchiveLearnedCapturePolicy, BrainCapacityClass, PhenotypeCompiler, SleepPhase, SleepState};
use alife_world::persistence::AssetPresence;
use std::time::{Duration, Instant};

pub fn diagnose_recovery_sleep(save: &Path, assets: &Path, id: OrganismId) -> Result<Value, GameAppShellError> {
    let (authority, loaded) = GpuDurableSaveManifest::open_loaded(save, assets)?;
    let original = &loaded.save;
    if !authority.load_sleep_transaction_journal(&loaded)?.entries.is_empty()
        || original.config.brain_class != BrainScaleTier::Standard2048
    {
        return Err(invalid("Expected a quiescent Standard2048 production snapshot"));
    }
    let brain = original
        .creatures
        .iter()
        .find(|c| c.organism_id == id)
        .and_then(|c| c.gpu_brain.as_ref())
        .ok_or_else(|| invalid("Missing source GPU resident"))?;
    let world = original.restore_headless_world()?;
    let record = world.organism_registry().get(id).ok_or_else(|| invalid("Missing source organism"))?;
    inspect_brain(record, brain, world.tick())?;
    let original_store = GpuCheckpointAssetStore::new(assets)?;
    let lifetime = original_store.active_lifetime_bits(&original.assets, brain)?;
    let fast = original_store.active_fast_bits(&original.assets, brain)?;
    if brain.sleep.phase != SleepPhase::Awake
        || nonzero(&fast) == 0
        || nonzero(&lifetime) != 0
        || brain.sleep.cycles_completed != 0
    {
        return Err(invalid("Recovery diagnosis requires an awake, fast-only adult with no completed GPU cycle"));
    }

    let scratch = alife_storage::TemporaryDirectory::new()?;
    let path = scratch.path().join("world.json");
    let copy = scratch.path().join("world-assets");
    fs::create_dir(&copy)?;
    for entry in &original.assets.entries {
        let from = authority.asset_root().join(&entry.relative_path);
        if !from.try_exists()? && entry.presence != AssetPresence::Required {
            continue;
        }
        let to = copy.join(&entry.relative_path);
        fs::create_dir_all(to.parent().ok_or_else(|| invalid("Invalid asset path"))?)?;
        fs::copy(&from, to)?;
    }
    GpuDurableSaveManifest::publish_snapshot(&path, &copy, original)?;
    let (publication, fork) = GpuDurableSaveManifest::open_loaded(&path, &copy)?;
    if fork.save != *original {
        return Err(invalid("Diagnostic fork differs from the exact source life"));
    }
    let backend = gpu()?;
    let control_backend = backend.new_staging_like_live()?;
    let mut runtime = GpuLiveBrainRuntime::restore_qualia_population(backend, publication, fork)?;
    runtime.disable_semantic_prior();
    runtime.attach_lineage_archive(
        alife_archive::LineageLibraryConfig::profile_default(scratch.path().join("lineage")),
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    let store = GpuCheckpointAssetStore::new(&copy)?;
    let opening = runtime.checkpoint_brain(id, &store)?;
    let mut manifest = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut manifest, opening.manifest_entries)?;
    if opening.save_state.sleep != brain.sleep
        || store.active_lifetime_bits(&manifest, &opening.save_state)? != lifetime
        || store.active_fast_bits(&manifest, &opening.save_state)? != fast
        || runtime.world().tick() != world.tick()
    {
        return Err(invalid("The exact restore changed the observed banks or clock"));
    }
    // For descendants whose birth lies between snapshots, distinguish a
    // measured genetic rebuild from an observation at the actual birth.
    let inputs = runtime.live_foundation_compiler_inputs(id)?;
    let phenotype = PhenotypeCompiler::compile_validated(inputs, &BrainCapacityClass::n2048())?;
    if inputs.genome() != &record.phenotype().brain_genome
        || inputs.live_policy().is_some()
        || phenotype.phenotype_hash() != brain.phenotype_hash
    {
        return Err(invalid("Rebuilt compiler inputs differ from the saved biological brain"));
    }
    let mut session = GpuAuthoritativeSession::new(control_backend, GpuSessionConsumerKind::Gameplay);
    let handle = session.insert_brain(id, phenotype)?;
    let genetic = session.snapshot_brain(handle, Tick::ZERO)?.into_parts();
    session.remove_brain(handle)?;
    drop(session);
    if [
        &genetic.fast_bank_0_bits,
        &genetic.fast_bank_1_bits,
        &genetic.lifetime_bank_0_bits,
        &genetic.lifetime_bank_1_bits,
    ]
    .iter()
    .any(|bank| nonzero(bank) != 0)
    {
        return Err(invalid("Genetic rebuild has acquired weights"));
    }
    runtime.request_recovery_sleep(id)?;
    let mut phase = SleepPhase::Awake;
    let mut progress = Instant::now();
    loop {
        advance_sleep_tick(&mut runtime)?;
        let observed = runtime.observe_sleep_structure(id).ok_or_else(|| invalid("Lost the selected resident"))?;
        let state: SleepState =
            serde_json::from_value(observed["state"].clone()).map_err(|e| invalid(e.to_string()))?;
        if state.phase == SleepPhase::Awake && state.last_consolidated_cycle_id > 0 {
            break;
        }
        if state.phase != phase {
            phase = state.phase;
            progress = Instant::now();
        } else if progress.elapsed() > Duration::from_secs(900) {
            return Err(invalid(format!("Diagnostic sleep stalled in {phase:?} at {:?}", runtime.world().tick())));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let after = publish_after_sleep(&mut runtime, &path, &copy)?;
    let hardware = serde_json::to_value(runtime.live_hardware_receipt()).map_err(|e| invalid(e.to_string()))?;
    drop(runtime);
    let awake = after
        .creatures
        .iter()
        .find(|c| c.organism_id == id)
        .and_then(|c| c.gpu_brain.as_ref())
        .ok_or_else(|| invalid("The selected resident did not survive"))?;
    let final_world = after.restore_headless_world()?;
    let same = final_world.organism_registry().get(id).ok_or_else(|| invalid("Missing diagnostic resident"))?;
    inspect_brain(same, awake, final_world.tick())?;
    if same.genome() != record.genome()
        || same.birth_tick() != record.birth_tick()
        || awake.sleep.cycles_completed != 1
        || awake.sleep.last_consolidated_cycle_id != 1
    {
        return Err(invalid("Recovery did not preserve the same life through a single committed cycle"));
    }
    let committed = store.active_lifetime_bits(&after.assets, awake)?;
    let transient = store.active_fast_bits(&after.assets, awake)?;
    let current = authority.load()?;
    if loaded.digest != current.digest
        || loaded.authority_generation() != current.authority_generation()
        || !authority.load_sleep_transaction_journal(&current)?.entries.is_empty()
    {
        return Err(invalid("Original save changed during recovery diagnosis"));
    }
    Ok(json!({
        "schema":"qualia.breed.recovery-diagnostic.v1", "assisted":true,
        "promotable":false, "exported":false, "hardware":hardware,
        "organism_id":id.raw(), "genome_blake3":digest(record.genome())?,
        "source_anchor":loaded.exact_save_anchor_digest()?.0,
        "source_tick":world.tick().raw(), "assisted_tick":final_world.tick().raw(),
        "genetic_rebuild":{"observed_birth":false, "phenotype_identical":true,
            "nonzero_fast":nonzero(&genetic.fast_bank_0_bits),
            "nonzero_lifetime":nonzero(&genetic.lifetime_bank_0_bits)},
        "before":{"sleep":brain.sleep, "nonzero_fast":nonzero(&fast),
                  "nonzero_lifetime":nonzero(&lifetime), "lifetime_blake3":digest(&lifetime)?},
        "after":{"sleep":awake.sleep, "nonzero_fast":nonzero(&transient),
                 "nonzero_lifetime":nonzero(&committed), "lifetime_blake3":digest(&committed)?},
    }))
}
