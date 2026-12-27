//! Explicit player promotion through the existing durable-founder checkpoint
//! transform. The catalog owns its assets independently of world save slots.
use crate::{GameAppShellError, GpuLiveBrainRuntime, StagedCanonicalNewGame};
#[cfg(feature = "bevy-app")]
use alife_core::{ArchiveCheckpointDisposition, Blake3Digest};
use alife_core::{BrainCheckpointMode, BrainClassId, BrainScaleTier, CreatureGenome, OrganismId, Tick, Validate};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_runtime::{
    merge_gpu_checkpoint_manifest_entries, GpuAuthoritativeSession, GpuCheckpointAssetStore, GpuSessionConsumerKind,
};
use alife_world::{AssetManifest, GpuBrainAssetRef, GpuBrainSaveState, WorldOrganismRecord};
use serde::{Deserialize, Serialize};
#[cfg(feature = "bevy-app")]
use std::path::PathBuf;
use std::{fs, path::Path};

mod saved_adult;
#[cfg(feature = "hot-weight-workbench")]
pub use saved_adult::diagnose_recovery_sleep;
pub use saved_adult::{inspect_breeding_save, promote_saved_adult};
#[cfg(feature = "gpu-tests")]
mod fixture;
#[cfg(feature = "hot-weight-workbench")]
pub(crate) mod matched;
#[cfg(feature = "gpu-tests")]
pub use fixture::create_breeding_fixture;

const RESET_POLICY: &str = "qualia.breed.fresh-life.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Origin {
    reset_policy: String,
    source_checkpoint_blake3: String,
    completed_sleep_cycles: u32,
    last_consolidated_cycle_id: u64,
    payload_blake3: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Breed {
    pub(crate) name: String,
    mode: BrainCheckpointMode,
    genome: CreatureGenome,
    assets: AssetManifest,
    checkpoint: GpuBrainSaveState,
    learned: GpuBrainAssetRef,
    #[serde(default)]
    origin: Option<Origin>,
}

#[cfg(feature = "bevy-app")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BreedChoice {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) tier: BrainScaleTier,
    pub(crate) badge: &'static str,
}

pub(crate) fn supported_capacity_class_id(class_id: BrainClassId) -> bool {
    brain_scale_tier_for_class_id(class_id).is_some()
}

pub(crate) fn brain_scale_tier_for_class_id(class_id: BrainClassId) -> Option<BrainScaleTier> {
    if class_id == BrainScaleTier::Nano512.default_class_id() {
        Some(BrainScaleTier::Nano512)
    } else if class_id == BrainScaleTier::Standard2048.default_class_id() {
        Some(BrainScaleTier::Standard2048)
    } else {
        None
    }
}

impl Breed {
    fn payload_digest(&self, origin: &Origin) -> Result<String, GameAppShellError> {
        digest(&(
            &self.name,
            self.mode,
            &self.genome,
            &self.assets,
            &self.checkpoint,
            &self.learned,
            &origin.reset_policy,
            &origin.source_checkpoint_blake3,
            origin.completed_sleep_cycles,
            origin.last_consolidated_cycle_id,
        ))
    }

    pub(crate) fn brain_scale_tier(&self) -> Result<BrainScaleTier, GameAppShellError> {
        let cp = brain_scale_tier_for_class_id(self.checkpoint.capacity_class_id)
            .ok_or_else(|| invalid("Unsupported durable founder capacity"))?;
        let gen = brain_scale_tier_for_class_id(self.genome.foundation.brain_class_id)
            .ok_or_else(|| invalid("Unsupported durable founder genome capacity"))?;
        if cp != gen {
            return Err(invalid("Durable founder capacity mismatch between checkpoint and genome"));
        }
        Ok(cp)
    }

    pub(crate) fn sensor_profile(&self) -> Result<alife_core::SensorProfile, GameAppShellError> {
        Ok(self.checkpoint.sensor_profile.profile()?)
    }
}

fn invalid(message: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: message.into() }
}

fn digest(value: &impl Serialize) -> Result<String, GameAppShellError> {
    let bytes = serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn checked_name(name: &str) -> Result<&str, GameAppShellError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 26 || name.chars().any(char::is_control) {
        return Err(invalid("Invalid breed name"));
    }
    Ok(name)
}

pub(crate) fn read(path: &Path) -> Result<Breed, GameAppShellError> {
    let file = fs::File::open(path)?;
    if file.metadata()?.len() > 16 * 1024 * 1024 {
        return Err(invalid("Breed manifest exceeds its size limit"));
    }
    let breed: Breed = serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| invalid(e.to_string()))?;
    if breed.mode != BrainCheckpointMode::DurableLearnedFounder
        || !supported_capacity_class_id(breed.checkpoint.capacity_class_id)
    {
        return Err(invalid("Unsupported durable founder"));
    }
    breed.brain_scale_tier()?;
    checked_name(&breed.name)?;
    breed.genome.validate_contract()?;
    breed.checkpoint.validate()?;
    breed.checkpoint.validate_asset_manifest(&breed.assets)?;
    let root = path.parent().ok_or_else(|| invalid("Missing breed directory"))?;
    breed.assets.validate_with_root(root)?;
    let store = GpuCheckpointAssetStore::new(root)?;
    let learned = store.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let cp = &breed.checkpoint;
    if cp.checkpoint_tick != Tick::ZERO
        || cp.exact_cognitive_state.is_some()
        || cp.sleep != alife_core::SleepState::awake_at(Tick::ZERO)
        || cp.pending_eligibility.is_some()
        || cp.pending_experience_transaction.is_some()
        || cp.memory.retained_learning.is_some()
        || cp.replay_journal_event_count != 0
        || !cp.tracked_objects.records.is_empty()
        || learned.source_organism_id == cp.organism_id
    {
        return Err(invalid("Breed checkpoint contains individual continuation state"));
    }
    if let Some(origin) = &breed.origin {
        store.validate_promoted_banks(&breed.assets, cp, &learned)?;
        let referenced = cp.asset_references();
        if origin.reset_policy != RESET_POLICY
            || origin.payload_blake3 != breed.payload_digest(origin)?
            || origin.last_consolidated_cycle_id == 0
            || origin.last_consolidated_cycle_id > u64::from(origin.completed_sleep_cycles)
            || cp.tracked_objects.world_seed != 1
            || cp.last_learning_replay_key.is_some()
            || cp.throttle_replay.last_checkpoint.is_some()
            || cp.life_statistics != Some(alife_core::PassiveLifeStatistics::new(cp.organism_id, Tick::ZERO)?)
            || breed.assets.entries.iter().any(|entry| {
                entry.asset_id != breed.learned.asset_id
                    && !referenced.iter().any(|asset| asset.asset_id == entry.asset_id)
            })
            || cp.memory.summary.record_count != 0
            || cp.topology.counts.concepts != 0
            || cp.language_grounding != Default::default()
            || learned.predictor.last_update().is_some()
        {
            return Err(invalid("Breed reset policy or payload mismatch"));
        }
    }
    Ok(breed)
}

#[cfg(feature = "bevy-app")]
pub(crate) fn choices(root: &Path) -> Vec<BreedChoice> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut breeds: Vec<_> = entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|k| k.is_dir()) && e.file_name().to_string_lossy().starts_with("breed-"))
        .filter_map(|e| {
            let path = e.path().join("breed.json");
            let breed = read(&path).ok()?;
            Some(BreedChoice {
                tier: breed.brain_scale_tier().ok()?,
                badge: crate::production_voxel_renderer::ui_kit::tier_badge(breed.checkpoint.capacity_class_id),
                name: breed.name,
                path,
            })
        })
        .collect();
    breeds.sort_by(|l, r| l.name.cmp(&r.name).then_with(|| l.path.cmp(&r.path)));
    breeds
}

#[cfg(feature = "bevy-app")]
pub(crate) fn promote(
    runtime: &mut GpuLiveBrainRuntime,
    organism: OrganismId,
    name: &str,
    directory: &Path,
    archived: Option<Blake3Digest>,
) -> Result<(), GameAppShellError> {
    checked_name(name)?;
    if !runtime.persistence_idle_for_shutdown() {
        return Err(invalid("Checkpoint publication is in progress"));
    }
    // The live and archived source captures contain exact private state. They
    // must never enter the directory eventually published to the catalog.
    let scratch = alife_storage::TemporaryDirectory::new()?;
    let store = GpuCheckpointAssetStore::new(scratch.path())?;
    let (genome, source) = if let Some(digest) = archived {
        archived_checkpoint(runtime, digest, scratch.path())?
    } else {
        let record = runtime
            .world()
            .organism_registry()
            .get(organism)
            .filter(|r| r.lifecycle().is_alive() && adult(r))
            .ok_or_else(|| invalid("A living adult is required"))?;
        if !supported_capacity_class_id(record.genome().foundation.brain_class_id) {
            return Err(invalid("Unsupported founder capacity"));
        }
        let checkpoint = runtime.checkpoint_brain(organism, &store)?;
        let record =
            runtime.world().organism_registry().get(organism).ok_or_else(|| invalid("Missing living adult"))?;
        saved_adult::inspect_brain(record, &checkpoint.save_state, runtime.world().tick())?;
        (record.genome().clone(), checkpoint)
    };
    if source.save_state.organism_id != organism {
        return Err(invalid("The selected individual differs from the checkpoint owner"));
    }
    let mut assets = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut assets, source.manifest_entries)?;
    saved_adult::require_consolidation(&source.save_state, &store.active_lifetime_bits(&assets, &source.save_state)?)?;
    let backend = runtime.new_staging_like_live()?;
    write_breed(name, directory, genome, &store, &assets, &source.save_state, backend)
}

fn write_breed(
    name: &str,
    directory: &Path,
    genome: CreatureGenome,
    store: &GpuCheckpointAssetStore,
    assets: &AssetManifest,
    source: &GpuBrainSaveState,
    backend: GpuClosedLoopBackend,
) -> Result<(), GameAppShellError> {
    let name = checked_name(name)?;
    if source.exact_cognitive_state.is_none()
        || !supported_capacity_class_id(source.capacity_class_id)
        || source.capacity_class_id != genome.foundation.brain_class_id
    {
        return Err(invalid("A compatible sealed GPU checkpoint is required"));
    }
    let destination = GpuCheckpointAssetStore::new(directory)?;
    let persistent_id = OrganismId(if source.organism_id.raw() == 16_777_213 { 16_777_212 } else { 16_777_213 });
    let mut session = GpuAuthoritativeSession::new(backend, GpuSessionConsumerKind::Gameplay);
    let durable = store.promote_breed_into(&destination, &mut session, assets, source, persistent_id, 1, Tick::ZERO)?;
    let learned =
        durable.durable_cognitive_state.ok_or_else(|| invalid("Checkpoint has no durable cognitive state"))?;
    let mut assets = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut assets, durable.checkpoint.manifest_entries)?;
    let mut breed = Breed {
        name: name.into(),
        mode: BrainCheckpointMode::DurableLearnedFounder,
        genome,
        assets,
        checkpoint: durable.checkpoint.save_state,
        learned,
        origin: None,
    };
    let mut origin = Origin {
        reset_policy: RESET_POLICY.into(),
        source_checkpoint_blake3: digest(source)?,
        completed_sleep_cycles: source.sleep.cycles_completed,
        last_consolidated_cycle_id: source.sleep.last_consolidated_cycle_id,
        payload_blake3: String::new(),
    };
    origin.payload_blake3 = breed.payload_digest(&origin)?;
    breed.origin = Some(origin);
    breed.assets.validate_with_root(directory)?;
    let file = fs::OpenOptions::new().create_new(true).write(true).open(directory.join("breed.json"))?;
    serde_json::to_writer(&file, &breed).map_err(|e| invalid(e.to_string()))?;
    file.sync_all()?;
    read(&directory.join("breed.json"))?;
    Ok(())
}

fn is_adult_at(phenotype: &alife_core::CreaturePhenotype, age: Tick) -> bool {
    use alife_core::DevelopmentStage::{Adult, Elder};
    phenotype
        .brain_genome
        .developmental_schedule
        .milestones
        .iter()
        .rev()
        .find(|m| m.begins_at <= age)
        .is_some_and(|m| matches!(m.stage, Adult | Elder))
}

pub(crate) fn adult(record: &WorldOrganismRecord) -> bool {
    record.age_at(record.biochemistry().tick).is_ok_and(|age| is_adult_at(record.phenotype(), age))
}

#[cfg(feature = "bevy-app")]
fn archived_checkpoint(
    runtime: &GpuLiveBrainRuntime,
    manifest_digest: Blake3Digest,
    directory: &Path,
) -> Result<(CreatureGenome, alife_runtime::GpuBrainCheckpointWrite), GameAppShellError> {
    let (library, run) = runtime.player_lineage_archive().ok_or_else(|| invalid("Lineage archive unavailable"))?;
    let manifest = library.load_manifest(manifest_digest)?;
    let (genome, digest) = archived_genome(library, run, &manifest)
        .ok_or_else(|| invalid("No eligible learned checkpoint was retained"))?;
    let resolved = library.resolve_founder_cohort(
        "promoted-breed",
        runtime.world().seed(),
        &[alife_core::FounderSelection {
            source_manifest_digest: manifest_digest,
            mode: alife_core::FounderMode::MindStateClone { checkpoint_digest: digest },
        }],
    )?;
    let source = resolved
        .founders
        .into_iter()
        .next()
        .and_then(|f| f.gpu_checkpoint)
        .ok_or_else(|| invalid("The archive has no durable GPU checkpoint"))?;
    if source.manifest_entries.len() != source.assets.len() {
        return Err(invalid("Archived checkpoint asset list is incomplete"));
    }
    for (entry, bytes) in source.manifest_entries.iter().zip(source.assets) {
        let path = directory.join(&entry.relative_path);
        fs::create_dir_all(path.parent().ok_or_else(|| invalid("Invalid archived asset path"))?)?;
        fs::write(path, bytes)?;
    }
    Ok((
        genome,
        alife_runtime::GpuBrainCheckpointWrite {
            save_state: source.save_state,
            manifest_entries: source.manifest_entries,
            checkpoint_digest: source.checkpoint_digest,
        },
    ))
}

#[cfg(feature = "bevy-app")]
fn archived_genome(
    library: &alife_archive::LineageLibrary,
    run: &str,
    manifest: &alife_core::CreatureArchiveManifest,
) -> Option<(CreatureGenome, Blake3Digest)> {
    let life = manifest.life.as_ref()?;
    let ArchiveCheckpointDisposition::Stored(cp) = &life.checkpoint else {
        return None;
    };
    if manifest.genetic.source_run_id != run || !supported_capacity_class_id(manifest.genetic.brain_class_id) {
        return None;
    }
    let genome = library.load_creature_genome(manifest).ok()?;
    let phenotype = genome.express().ok()?;
    let age = Tick::new(life.death_tick.raw().checked_sub(manifest.genetic.birth_tick.raw())?);
    is_adult_at(&phenotype, age).then_some((genome, cp.digest))
}

#[cfg(feature = "bevy-app")]
pub(crate) struct ArchivedMember {
    pub(crate) digest: Blake3Digest,
    pub(crate) organism: OrganismId,
    pub(crate) genome: CreatureGenome,
    pub(crate) born: Tick,
}

#[cfg(feature = "bevy-app")]
pub(crate) fn archived(runtime: &GpuLiveBrainRuntime) -> Vec<ArchivedMember> {
    let Some((library, run)) = runtime.player_lineage_archive() else {
        return Vec::new();
    };
    library
        .life_manifest_digests()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|digest| {
            let manifest = library.load_manifest(digest).ok()?;
            let (genome, _) = archived_genome(library, run, &manifest)?;
            Some(ArchivedMember {
                digest,
                genome,
                organism: manifest.genetic.organism_id,
                born: manifest.genetic.birth_tick,
            })
        })
        .collect()
}

pub(crate) fn stage(staged: &mut StagedCanonicalNewGame, breed: &Breed) -> Result<(), GameAppShellError> {
    let tier = breed.brain_scale_tier()?;
    let phenotype = breed.genome.express()?;
    if staged.save.creatures.len() != staged.receipt.founders.len()
        || staged.save.creatures.len() != staged.world.organism_registry().len()
    {
        return Err(invalid("Incomplete New Game founder roster"));
    }
    for summary in &mut staged.save.creatures {
        let receipt = staged
            .receipt
            .founders
            .iter_mut()
            .find(|r| r.organism_id == summary.organism_id)
            .ok_or_else(|| invalid("Missing New Game founder receipt"))?;
        summary.appearance = summary.appearance.with_body_phenotype(&phenotype.body);
        summary.weights.genetic_fixed_digest = alife_world::persistence::PortableAssetDigest::for_bytes(
            &serde_json::to_vec(&breed.genome).map_err(|e| invalid(e.to_string()))?,
        )
        .0;
        let record = WorldOrganismRecord::newborn(
            summary.organism_id,
            receipt.world_entity_id,
            breed.genome.clone(),
            phenotype.clone(),
            Tick::ZERO,
        )
        .map_err(|e| invalid(e.to_string()))?
        .with_missing_birth_appearance(summary.appearance);
        summary.genome_id = record.genome().id;
        summary.brain_class = tier;
        summary.mind.homeostasis = record.biochemistry().homeostasis;
        summary.development_tick = record.biochemistry().development.last_update_tick;
        receipt.genome_id = record.genome().id;
        receipt.lineage_id = record.genome().lineage_id;
        staged.world.replace_organism_record_exact(record)?;
    }
    staged.save.config.brain_class = tier;
    staged.save.replace_headless_world_snapshot(&staged.world)?;
    staged.save.validate_with_asset_root(&staged.asset_root)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn restore(
    world: alife_world::HeadlessWorld,
    save: &mut alife_world::PortableSaveFile,
    newborn: &alife_world::PortableSaveFile,
    asset_root: &Path,
    breed_path: &Path,
    breed: &Breed,
    clone_backend: GpuClosedLoopBackend,
    restore_backend: GpuClosedLoopBackend,
) -> Result<GpuLiveBrainRuntime, GameAppShellError> {
    if world.tick() != Tick::ZERO {
        return Err(invalid("A breed can only found a new game"));
    }
    let store = GpuCheckpointAssetStore::new(asset_root)?;
    let mut session = GpuAuthoritativeSession::new(clone_backend, GpuSessionConsumerKind::Gameplay);
    let mut checkpoints = Vec::with_capacity(save.creatures.len());
    for creature in &mut save.creatures {
        let birth = newborn
            .creatures
            .iter()
            .find(|r| r.organism_id == creature.organism_id)
            .and_then(|r| r.gpu_brain.as_ref())
            .ok_or_else(|| invalid("New founder is missing its GPU checkpoint"))?;
        let cloned =
            birth_checkpoint(breed_path, breed, &store, &mut session, &newborn.assets, birth, save.deterministic_seed)?;
        merge_gpu_checkpoint_manifest_entries(&mut save.assets, cloned.manifest_entries)?;
        creature.weights.lifetime_consolidated_entries =
            u32::try_from(store.active_lifetime_bits(&save.assets, &cloned.save_state)?.len())
                .map_err(|_| invalid("Invalid lifetime weight count"))?;
        checkpoints.push(cloned.save_state);
    }
    save.assets.validate_with_root(asset_root)?;
    GpuLiveBrainRuntime::restore_with_checkpoints(
        restore_backend,
        world,
        save.deterministic_seed,
        breed.brain_scale_tier()?,
        &store,
        &save.assets,
        &checkpoints,
    )
}

/// Both New Game and disposable test rooms must start from a newly
/// initialized body. Only the durable fields below cross this boundary.
fn birth_checkpoint(
    path: &Path,
    breed: &Breed,
    store: &GpuCheckpointAssetStore,
    session: &mut GpuAuthoritativeSession,
    birth_assets: &AssetManifest,
    birth: &GpuBrainSaveState,
    seed: u64,
) -> Result<alife_runtime::GpuBrainCheckpointWrite, GameAppShellError> {
    let source = GpuCheckpointAssetStore::new(path.parent().ok_or_else(|| invalid("Missing breed directory"))?)?;
    let learned = source.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let fresh = birth
        .exact_cognitive_state
        .as_ref()
        .ok_or_else(|| invalid("New founder is missing its canonical birth state"))?;
    let mut exact = store.read_exact_cognitive_state(birth_assets, fresh)?;
    if birth.phenotype_hash != breed.checkpoint.phenotype_hash
        || birth.sensor_profile != breed.checkpoint.sensor_profile
        || birth.sleep != alife_core::SleepState::awake_at(birth.checkpoint_tick)
        || store.active_lifetime_bits(birth_assets, birth)?.iter().any(|&b| f32::from_bits(b) != 0.)
    {
        return Err(invalid("Promoted brain does not match the selected founder genome at birth"));
    }
    let mut cloned = source
        .promote_breed_into(
            store,
            session,
            &breed.assets,
            &breed.checkpoint,
            birth.organism_id,
            seed,
            birth.checkpoint_tick,
        )?
        .checkpoint;
    if cloned.save_state.neuron_homeostasis.digest != birth.neuron_homeostasis.digest
        || cloned.save_state.active_weight_generation != birth.active_weight_generation
        || cloned.save_state.learning_transaction_generation != birth.learning_transaction_generation
        || cloned.save_state.replay_journal_cursor != birth.replay_journal_cursor
        || cloned.save_state.life_statistics != birth.life_statistics
    {
        return Err(invalid("Founder inherited non-newborn neural or life history"));
    }
    exact.predictor = learned.predictor.for_promoted_founder();
    exact.dendritic_branches = learned.dendritic_branches;
    exact.structural_plasticity = learned.structural_plasticity.for_promoted_founder();
    exact.private_semantic_prior = None;
    exact.private_training_sampling = None;
    cloned.attach_exact_cognitive_state(store, &exact)?;
    Ok(cloned)
}

#[cfg(all(test, feature = "gpu-tests", feature = "bevy-app", debug_assertions))]
mod tests {
    use super::*;
    use crate::{CanonicalNewGameLaunchRequest, NewGameFounderSelection};
    use alife_core::{BodyEventDelta, PassiveBodyUpkeepPolicy};

    // Give the elder terminal organ wear. The normal world tick must detect
    // the death, archive the life and remove the resident from the habitat.
    fn retire_elder(runtime: &mut GpuLiveBrainRuntime) {
        let id = OrganismId(3);
        let mut registry = runtime.world().organism_registry().clone();
        let elder = registry.get(id).unwrap();
        let age = Tick::new(PassiveBodyUpkeepPolicy::reference_lifespan_ticks(elder.phenotype()) * 2);
        let terminal = elder
            .biochemistry()
            .advance_with_age(
                Tick::new(elder.birth_tick().raw() + age.raw()),
                age,
                BodyEventDelta::zero(),
                elder.phenotype(),
            )
            .unwrap()
            .body;
        assert_eq!(terminal.health, 0.);
        registry
            .with_biology_mut(id, |bio| {
                bio.body = terminal;
                Ok(())
            })
            .unwrap();
        runtime.world_mut().replace_organism_record_exact(registry.get(id).unwrap().clone()).unwrap();
        saved_adult::advance_sleep_tick(runtime).unwrap();
        assert!(runtime.archive_retirement_receipt(id).is_some());
        assert!(runtime.world().organism_registry().get(id).is_none());
        assert!(runtime.world().habitat_authority().membership(id).is_none());
    }

    fn catalog_snapshot(root: &Path) -> std::collections::BTreeMap<PathBuf, blake3::Hash> {
        let mut files = std::collections::BTreeMap::new();
        for entry in fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files.extend(catalog_snapshot(&path));
            } else {
                files.insert(path.clone(), blake3::hash(&fs::read(path).unwrap()));
            }
        }
        files
    }

    fn assert_promoted_adult_founds_world(
        label: &str,
        tier: BrainScaleTier,
        source_founder: NewGameFounderSelection,
        seed: u64,
        breed_name: &str,
        expected_badge: &str,
        tick_after_restore: bool,
    ) {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let root = scratch.path();
        let request = |s, pop, file| CanonicalNewGameLaunchRequest {
            world_seed: s,
            population: pop,
            disable_age_death: false,
            save_path: root.join(file),
            asset_root: root.to_path_buf(),
            config: crate::new_game_lifecycle::gpu_new_game_config_for_tier(s, tier),
            assets: AssetManifest::empty(),
        };
        let mut source =
            crate::stage_phase3_new_game_with_founder(request(seed, 3, "source.json"), source_founder).unwrap();
        assert_eq!(source.save.config.brain_class, tier);
        source.world.prepare_island_family_capture().unwrap();
        let source = fixture::admit_aged_game(source).unwrap();
        let mut runtime = source.runtime;
        assert_eq!(source.exact_save.creatures.len(), 3);
        retire_elder(&mut runtime);
        fixture::exercise_fatigue_sleep(&mut runtime, OrganismId(2)).unwrap();
        let saved = saved_adult::publish_after_sleep(&mut runtime, &source.save_path, &source.asset_root).unwrap();
        let reloaded = saved.restore_headless_world().unwrap();
        assert_eq!(reloaded.organism_registry().len(), saved.creatures.len());
        assert!(saved.creatures.iter().all(|c| reloaded.habitat_authority().membership(c.organism_id).is_some()));
        assert!(!saved.creatures.iter().any(|c| c.organism_id == OrganismId(3)));
        assert!(reloaded.habitat_authority().membership(OrganismId(3)).is_none());
        let weights = runtime.active_lifetime_weights_for_test(OrganismId(2)).unwrap();
        assert!(weights.iter().any(|w| *w != 0.));
        let catalog = root.join("founder-breeds");
        let directory = catalog.join(format!("breed-{label}"));
        fs::create_dir_all(&directory).unwrap();
        assert!(promote(&mut runtime, OrganismId(3), breed_name, &directory, None).is_err());
        assert!(directory.read_dir().unwrap().next().is_none());
        let manifest_path = directory.join("breed.json");
        let mut app = bevy::prelude::App::new();
        app.insert_non_send(crate::bevy_shell::ProductionGpuBrainRuntimeResource::new(runtime));
        crate::bevy_shell::enable_authoritative_worker_for_test(&mut app);
        let name_owned = breed_name.to_string();
        crate::bevy_shell::run_authoritative_command(app.world_mut(), move |rt| {
            assert_eq!(std::thread::current().name(), Some("alife-authoritative-tick"));
            promote(rt, OrganismId(2), &name_owned, &directory, None)
        })
        .unwrap();
        let breed = read(&manifest_path).unwrap();
        assert_eq!(breed.name, breed_name);
        assert_eq!(breed.brain_scale_tier().unwrap(), tier);
        assert_eq!(breed.checkpoint.capacity_class_id, tier.default_class_id());
        let catalog_choices = choices(&catalog);
        assert_eq!(catalog_choices.len(), 1);
        assert_eq!(catalog_choices[0].badge, expected_badge);
        drop(app);

        let original = catalog_snapshot(&catalog);
        let mut target = crate::create_canonical_new_game_runtime_with_founder(
            request(seed + 1, 1, "target.json"),
            NewGameFounderSelection::DurableLearnedFounder { manifest_path },
        )
        .unwrap();
        let restored = alife_world::PortableSaveFile::from_json_file(&target.save_path).unwrap();
        assert_eq!(restored, target.exact_save);
        assert_eq!(restored.world.tick, Tick::ZERO);
        assert_eq!(restored.config.brain_class, tier);
        assert_eq!(restored.creatures.len(), 1);
        assert_eq!(restored.creatures[0].brain_class, tier);
        assert_eq!(restored.creatures[0].genome_id, breed.genome.id);
        let gpu_brain = restored.creatures[0].gpu_brain.as_ref().unwrap();
        assert_ne!(gpu_brain.organism_id, OrganismId(2));
        assert_eq!(
            GpuCheckpointAssetStore::new(root).unwrap().active_lifetime_bits(&restored.assets, gpu_brain).unwrap(),
            weights.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        );
        assert_eq!(gpu_brain.capacity_class_id, tier.default_class_id());
        assert!(gpu_brain.exact_cognitive_state.is_some());
        if tick_after_restore {
            target.runtime.tick().unwrap();
            assert_eq!(target.runtime.world().tick(), Tick::new(1));
        }
        drop(target);
        assert_eq!(catalog_snapshot(&catalog), original);
    }

    #[test]
    fn promoted_adult_becomes_an_exact_healthy_founder_in_another_world() {
        assert_promoted_adult_founds_world(
            "nano",
            BrainScaleTier::Nano512,
            NewGameFounderSelection::BuiltinNano512,
            60731,
            "Meadow Line",
            "N512",
            false,
        );
    }

    #[test]
    fn promoted_standard2048_adult_founds_and_reloads_standard2048_world() {
        assert_promoted_adult_founds_world(
            "n2048",
            BrainScaleTier::Standard2048,
            NewGameFounderSelection::BuiltinStandard2048,
            60831,
            "Cinder Line",
            "N2048",
            true,
        );
    }
}
