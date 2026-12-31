//! Explicit player promotion through the existing durable-founder checkpoint
//! transform. The catalog owns its assets independently of world save slots.
use crate::{AppResult, GameAppShellError, GpuLiveBrainRuntime, StagedCanonicalNewGame};
#[cfg(feature = "bevy-app")]
use alife_core::{ArchiveCheckpointDisposition, Blake3Digest, OrganismId};
use alife_core::{BrainCheckpointMode, BrainClassId, BrainScaleTier, CreatureGenome, Tick, Validate};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_runtime::{
    merge_gpu_checkpoint_manifest_entries, GpuAuthoritativeSession, GpuCheckpointAssetStore, GpuSessionConsumerKind,
};
use alife_world::{AssetManifest, GpuBrainAssetRef, GpuBrainSaveState, WorldOrganismRecord};
use serde::{Deserialize, Serialize};
#[cfg(feature = "bevy-app")]
use std::path::PathBuf;
use std::{fs, path::Path};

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
pub struct Breed {
    pub name: String,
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
pub struct BreedChoice {
    pub name: String,
    pub path: PathBuf,
    pub tier: BrainScaleTier,
    pub badge: &'static str,
}

pub fn supported_capacity_class_id(class_id: BrainClassId) -> bool {
    brain_scale_tier_for_class_id(class_id).is_some()
}

pub fn brain_scale_tier_for_class_id(class_id: BrainClassId) -> Option<BrainScaleTier> {
    if class_id == BrainScaleTier::Nano512.default_class_id() {
        Some(BrainScaleTier::Nano512)
    } else if class_id == BrainScaleTier::Standard2048.default_class_id() {
        Some(BrainScaleTier::Standard2048)
    } else {
        None
    }
}

impl Breed {
    fn payload_digest(&self, origin: &Origin) -> AppResult<String> {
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

    pub fn brain_scale_tier(&self) -> AppResult<BrainScaleTier> {
        let cp = brain_scale_tier_for_class_id(self.checkpoint.capacity_class_id)
            .ok_or_else(|| GameAppShellError::frontend("Unsupported durable founder capacity"))?;
        let gen = brain_scale_tier_for_class_id(self.genome.foundation.brain_class_id)
            .ok_or_else(|| GameAppShellError::frontend("Unsupported durable founder genome capacity"))?;
        bail_if!(
            cp != gen,
            GameAppShellError::frontend("Durable founder capacity mismatch between checkpoint and genome")
        );
        Ok(cp)
    }

    pub fn sensor_profile(&self) -> AppResult<alife_core::SensorProfile> {
        Ok(self.checkpoint.sensor_profile.profile()?)
    }
}

fn digest(value: &impl Serialize) -> AppResult<String> {
    let bytes = serde_json::to_vec(value).map_err(|e| GameAppShellError::frontend(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn checked_name(name: &str) -> AppResult<&str> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 26 || name.chars().any(char::is_control) {
        return Err(GameAppShellError::frontend("Invalid breed name"));
    }
    Ok(name)
}

pub fn read(path: &Path) -> AppResult<Breed> {
    let file = fs::File::open(path)?;
    bail_if!(
        file.metadata()?.len() > 16 * 1024 * 1024,
        GameAppShellError::frontend("Breed manifest exceeds its size limit")
    );
    let breed: Breed = serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| GameAppShellError::frontend(e.to_string()))?;
    bail_if!(
        breed.mode != BrainCheckpointMode::DurableLearnedFounder
            || !supported_capacity_class_id(breed.checkpoint.capacity_class_id),
        GameAppShellError::frontend("Unsupported durable founder")
    );
    breed.brain_scale_tier()?;
    checked_name(&breed.name)?;
    breed.genome.validate_contract()?;
    breed.checkpoint.validate()?;
    breed.checkpoint.validate_asset_manifest(&breed.assets)?;
    let root = path.parent().ok_or_else(|| GameAppShellError::frontend("Missing breed directory"))?;
    breed.assets.validate_with_root(root)?;
    let store = GpuCheckpointAssetStore::new(root)?;
    let learned = store.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let cp = &breed.checkpoint;
    bail_if!(
        cp.checkpoint_tick != Tick::ZERO
            || cp.exact_cognitive_state.is_some()
            || cp.sleep != alife_core::SleepState::awake_at(Tick::ZERO)
            || cp.pending_eligibility.is_some()
            || cp.pending_experience_transaction.is_some()
            || cp.memory.retained_learning.is_some()
            || cp.replay_journal_event_count != 0
            || !cp.tracked_objects.records.is_empty()
            || learned.source_organism_id == cp.organism_id,
        GameAppShellError::frontend("Breed checkpoint contains individual continuation state")
    );
    if let Some(origin) = &breed.origin {
        store.validate_promoted_banks(&breed.assets, cp, &learned)?;
        let referenced = cp.asset_references();
        bail_if!(
            origin.reset_policy != RESET_POLICY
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
                || learned.predictor.last_update().is_some(),
            GameAppShellError::frontend("Breed reset policy or payload mismatch")
        );
    }
    Ok(breed)
}

#[cfg(feature = "bevy-app")]
pub fn choices(root: &Path) -> Vec<BreedChoice> {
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
                badge: crate::tier_badge(breed.checkpoint.capacity_class_id),
                name: breed.name,
                path,
            })
        })
        .collect();
    breeds.sort_by(|l, r| l.name.cmp(&r.name).then_with(|| l.path.cmp(&r.path)));
    breeds
}

#[cfg(feature = "bevy-app")]
pub fn promote(
    runtime: &mut GpuLiveBrainRuntime,
    organism: OrganismId,
    name: &str,
    directory: &Path,
    archived: Option<Blake3Digest>,
) -> AppResult<()> {
    checked_name(name)?;
    bail_if!(
        !runtime.persistence_idle_for_shutdown(),
        GameAppShellError::frontend("Checkpoint publication is in progress")
    );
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
            .ok_or_else(|| GameAppShellError::frontend("A living adult is required"))?;
        if !supported_capacity_class_id(record.genome().foundation.brain_class_id) {
            return Err(GameAppShellError::frontend("Unsupported founder capacity"));
        }
        let checkpoint = runtime.checkpoint_brain(organism, &store)?;
        let record = runtime
            .world()
            .organism_registry()
            .get(organism)
            .ok_or_else(|| GameAppShellError::frontend("Missing living adult"))?;
        inspect_brain(record, &checkpoint.save_state, runtime.world().tick())?;
        (record.genome().clone(), checkpoint)
    };
    if source.save_state.organism_id != organism {
        return Err(GameAppShellError::frontend("The selected individual differs from the checkpoint owner"));
    }
    let mut assets = AssetManifest::empty();
    merge_gpu_checkpoint_manifest_entries(&mut assets, source.manifest_entries)?;
    require_consolidation(&source.save_state, &store.active_lifetime_bits(&assets, &source.save_state)?)?;
    let backend = runtime.new_staging_like_live()?;
    write_breed(name, directory, genome, &store, &assets, &source.save_state, backend)
}

#[cfg(feature = "bevy-app")]
fn inspect_brain(record: &WorldOrganismRecord, brain: &GpuBrainSaveState, tick: Tick) -> AppResult<()> {
    bail_if!(
        !record.lifecycle().is_alive() || !adult(record),
        GameAppShellError::frontend("A living adult or elder is required")
    );
    bail_if!(
        record.biochemistry().tick != tick
            || brain.checkpoint_tick != tick
            || brain.organism_id != record.organism_id()
            || brain.exact_cognitive_state.is_none()
            || brain.live_structural_topology.is_none()
            || brain.capacity_class_id != record.genome().foundation.brain_class_id
            || !supported_capacity_class_id(brain.capacity_class_id),
        GameAppShellError::frontend("Missing or mismatched adult GPU checkpoint")
    );
    bail_if!(
        !matches!(brain.sleep.phase, alife_core::SleepPhase::Awake | alife_core::SleepPhase::Waking)
            || brain.pending_eligibility.is_some()
            || brain.pending_experience_transaction.is_some()
            || brain.memory.retained_learning.is_some(),
        GameAppShellError::frontend(
            "Wait for a sealed awake checkpoint after pending learning and sleep have finished"
        )
    );
    Ok(())
}

#[cfg(feature = "bevy-app")]
fn require_consolidation(brain: &GpuBrainSaveState, bits: &[u32]) -> AppResult<()> {
    use alife_core::sleep::SleepTrigger;
    let nonzero = bits.iter().filter(|b| f32::from_bits(**b) != 0.).count();
    if brain.sleep.last_consolidated_cycle_id == 0 || brain.sleep.cycles_completed == 0 || nonzero == 0 {
        return Err(GameAppShellError::frontend("This adult needs a completed sleep cycle that retains learning."));
    }
    if matches!(brain.sleep.last_trigger, Some(SleepTrigger::ForcedRequest | SleepTrigger::RecoveryProtocol)) {
        return Err(GameAppShellError::frontend("A requested recovery cycle is diagnostic only"));
    }
    Ok(())
}

#[cfg(feature = "bevy-app")]
fn write_breed(
    name: &str,
    directory: &Path,
    genome: CreatureGenome,
    store: &GpuCheckpointAssetStore,
    assets: &AssetManifest,
    source: &GpuBrainSaveState,
    backend: GpuClosedLoopBackend,
) -> AppResult<()> {
    let name = checked_name(name)?;
    bail_if!(
        source.exact_cognitive_state.is_none()
            || !supported_capacity_class_id(source.capacity_class_id)
            || source.capacity_class_id != genome.foundation.brain_class_id,
        GameAppShellError::frontend("A compatible sealed GPU checkpoint is required")
    );
    let destination = GpuCheckpointAssetStore::new(directory)?;
    let persistent_id = OrganismId(if source.organism_id.raw() == 16_777_213 { 16_777_212 } else { 16_777_213 });
    let mut session = GpuAuthoritativeSession::new(backend, GpuSessionConsumerKind::Gameplay);
    let durable = store.promote_breed_into(&destination, &mut session, assets, source, persistent_id, 1, Tick::ZERO)?;
    let learned = durable
        .durable_cognitive_state
        .ok_or_else(|| GameAppShellError::frontend("Checkpoint has no durable cognitive state"))?;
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
    serde_json::to_writer(&file, &breed).map_err(|e| GameAppShellError::frontend(e.to_string()))?;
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

pub fn adult(record: &WorldOrganismRecord) -> bool {
    record.age_at(record.biochemistry().tick).is_ok_and(|age| is_adult_at(record.phenotype(), age))
}

#[cfg(feature = "bevy-app")]
fn archived_checkpoint(
    runtime: &GpuLiveBrainRuntime,
    manifest_digest: Blake3Digest,
    directory: &Path,
) -> AppResult<(CreatureGenome, alife_runtime::GpuBrainCheckpointWrite)> {
    let (library, run) =
        runtime.player_lineage_archive().ok_or_else(|| GameAppShellError::frontend("Lineage archive unavailable"))?;
    let manifest = library.load_manifest(manifest_digest)?;
    let (genome, digest) = archived_genome(library, run, &manifest)
        .ok_or_else(|| GameAppShellError::frontend("No eligible learned checkpoint was retained"))?;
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
        .ok_or_else(|| GameAppShellError::frontend("The archive has no durable GPU checkpoint"))?;
    if source.manifest_entries.len() != source.assets.len() {
        return Err(GameAppShellError::frontend("Archived checkpoint asset list is incomplete"));
    }
    for (entry, bytes) in source.manifest_entries.iter().zip(source.assets) {
        let path = directory.join(&entry.relative_path);
        fs::create_dir_all(path.parent().ok_or_else(|| GameAppShellError::frontend("Invalid archived asset path"))?)?;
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
pub struct ArchivedMember {
    pub digest: Blake3Digest,
    pub organism: OrganismId,
    pub genome: CreatureGenome,
    pub born: Tick,
}

#[cfg(feature = "bevy-app")]
pub fn archived(runtime: &GpuLiveBrainRuntime) -> Vec<ArchivedMember> {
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

pub fn stage(staged: &mut StagedCanonicalNewGame, breed: &Breed) -> AppResult<()> {
    let tier = breed.brain_scale_tier()?;
    let phenotype = breed.genome.express()?;
    bail_if!(
        staged.save.creatures.len() != staged.receipt.founders.len()
            || staged.save.creatures.len() != staged.world.organism_registry().len(),
        GameAppShellError::frontend("Incomplete New Game founder roster")
    );
    for summary in &mut staged.save.creatures {
        let receipt = staged
            .receipt
            .founders
            .iter_mut()
            .find(|r| r.organism_id == summary.organism_id)
            .ok_or_else(|| GameAppShellError::frontend("Missing New Game founder receipt"))?;
        summary.appearance = summary.appearance.with_body_phenotype(&phenotype.body);
        let record = WorldOrganismRecord::newborn(
            summary.organism_id,
            receipt.world_entity_id,
            breed.genome.clone(),
            phenotype.clone(),
            Tick::ZERO,
        )
        .map_err(|e| GameAppShellError::frontend(e.to_string()))?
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
pub fn restore(
    world: alife_world::HeadlessWorld,
    save: &mut alife_world::PortableSaveFile,
    newborn: &alife_world::PortableSaveFile,
    asset_root: &Path,
    breed_path: &Path,
    breed: &Breed,
    clone_backend: GpuClosedLoopBackend,
    restore_backend: GpuClosedLoopBackend,
) -> AppResult<GpuLiveBrainRuntime> {
    bail_if!(world.tick() != Tick::ZERO, GameAppShellError::frontend("A breed can only found a new game"));
    let store = GpuCheckpointAssetStore::new(asset_root)?;
    let mut session = GpuAuthoritativeSession::new(clone_backend, GpuSessionConsumerKind::Gameplay);
    let mut checkpoints = Vec::with_capacity(save.creatures.len());
    for creature in &save.creatures {
        let birth = newborn
            .creatures
            .iter()
            .find(|r| r.organism_id == creature.organism_id)
            .and_then(|r| r.gpu_brain.as_ref())
            .ok_or_else(|| GameAppShellError::frontend("New founder is missing its GPU checkpoint"))?;
        let cloned =
            birth_checkpoint(breed_path, breed, &store, &mut session, &newborn.assets, birth, save.deterministic_seed)?;
        merge_gpu_checkpoint_manifest_entries(&mut save.assets, cloned.manifest_entries)?;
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
) -> AppResult<alife_runtime::GpuBrainCheckpointWrite> {
    let source = GpuCheckpointAssetStore::new(
        path.parent().ok_or_else(|| GameAppShellError::frontend("Missing breed directory"))?,
    )?;
    let learned = source.read_durable_founder_state(&breed.assets, &breed.learned)?;
    let fresh = birth
        .exact_cognitive_state
        .as_ref()
        .ok_or_else(|| GameAppShellError::frontend("New founder is missing its canonical birth state"))?;
    let mut exact = store.read_exact_cognitive_state(birth_assets, fresh)?;
    bail_if!(
        birth.phenotype_hash != breed.checkpoint.phenotype_hash
            || birth.sensor_profile != breed.checkpoint.sensor_profile
            || birth.sleep != alife_core::SleepState::awake_at(birth.checkpoint_tick)
            || store.active_lifetime_bits(birth_assets, birth)?.iter().any(|&b| f32::from_bits(b) != 0.),
        GameAppShellError::frontend("Promoted brain does not match the selected founder genome at birth")
    );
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
    bail_if!(
        cloned.save_state.neuron_homeostasis.digest != birth.neuron_homeostasis.digest
            || cloned.save_state.active_weight_generation != birth.active_weight_generation
            || cloned.save_state.learning_transaction_generation != birth.learning_transaction_generation
            || cloned.save_state.replay_journal_cursor != birth.replay_journal_cursor
            || cloned.save_state.life_statistics != birth.life_statistics,
        GameAppShellError::frontend("Founder inherited non-newborn neural or life history")
    );
    exact.predictor = learned.predictor.for_promoted_founder();
    exact.dendritic_branches = learned.dendritic_branches;
    exact.structural_plasticity = learned.structural_plasticity.for_promoted_founder();
    exact.private_training_sampling = None;
    cloned.attach_exact_cognitive_state(store, &exact)?;
    Ok(cloned)
}
